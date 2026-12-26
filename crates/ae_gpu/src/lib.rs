//! Shared wgpu compute engine for the effects' GPU mode.
//!
//! The effects stay CPU SmartFX plug-ins (AE hands us CPU worlds);
//! the GPU is used as a private accelerator: upload, WGSL compute,
//! readback, all inside the CPU render call. `SmartRenderGpu` is
//! not used (AE's GPU worlds on Windows are DirectX / CUDA, while
//! this engine is wgpu on Vulkan, as in `cohdiffusion_ffi`).
//!
//! Policy:
//!
//! - One device per process, created lazily on the first eligible
//!   frame. No adapter, a software adapter (device type Cpu, slower
//!   than the CPU code it would replace) or a failed device request
//!   pins the process to the CPU.
//! - Access is serialised on one mutex (AE renders frames on several
//!   threads; the GPU queue is serial anyway).
//! - Every job runs inside out-of-memory and validation error scopes.
//!   Out of memory (a frame too large for the free VRAM) empties the
//!   buffer pool and sends that frame to the CPU; the device stays.
//! - Device loss, a readback that does not finish within
//!   [`POLL_TIMEOUT`], a validation error, an uncaptured error or a
//!   panic inside a job retire the device: that frame takes the CPU
//!   path, and after [`RECREATE_COOLDOWN`] a fresh device is created
//!   (at most [`MAX_RECREATIONS`] times per process, then the CPU for
//!   good). Each device carries its own "bad" flag, so a late callback
//!   from a retired device cannot condemn its successor. No GPU error
//!   ever reaches the host.
//! - Failures are appended to `%TEMP%\ae_gpu.log` (the host has no
//!   console).
//! - The environment variable [`NO_GPU_ENV`] (any value) disables
//!   the GPU for every effect: deterministic CPU output, used by the
//!   bit-exact parity gate (preview vs .aex).
//! - Frames at or below the caller's pixel threshold stay on the CPU.

use std::collections::HashMap;
use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub mod fx;
#[cfg(feature = "probe")]
mod probe;

pub use bytemuck;
pub use wgpu;

/// Environment kill switch for every effect's GPU mode.
pub const NO_GPU_ENV: &str = "ONMK_NO_GPU";

/// Below roughly 480x270 the upload / launch / readback overhead
/// outweighs the compute gain; a reasonable default threshold.
pub const DEFAULT_MIN_PIXELS: usize = 480 * 270;

/// Longest wait for a submitted job's readback. A longer stall (a
/// hung driver, TDR in progress) retires the device instead of
/// freezing the host's render thread.
pub const POLL_TIMEOUT: Duration = Duration::from_secs(60);

/// Pause after a retired device before a new one is created (lets a
/// driver reset finish; frames meanwhile render on the CPU).
pub const RECREATE_COOLDOWN: Duration = Duration::from_secs(5);

/// Devices created after the first, per process, before the engine
/// gives up and stays on the CPU.
pub const MAX_RECREATIONS: u32 = 3;

/// Validation failures in a row (no success between) after which the
/// engine stays on the CPU: a shader that keeps failing would
/// otherwise cost a device per frame.
const MAX_VALIDATION_STRIKES: u32 = 2;

/// Engine state behind the mutex.
struct Engine {
    gpu: Option<Gpu>,
    /// Never use the GPU again in this process.
    disabled: bool,
    /// At least one device was created (later ones count as re-creations).
    created: bool,
    recreations: u32,
    retired_at: Option<Instant>,
    validation_strikes: u32,
}

static ENGINE: Mutex<Engine> = Mutex::new(Engine {
    gpu: None,
    disabled: false,
    created: false,
    recreations: 0,
    retired_at: None,
    validation_strikes: 0,
});

fn lock_engine() -> std::sync::MutexGuard<'static, Engine> {
    // A panic never escapes while the lock is held (jobs run under
    // catch_unwind), but a poisoned lock must not disable the GPU.
    ENGINE.lock().unwrap_or_else(|e| e.into_inner())
}

fn killed() -> bool {
    std::env::var_os(NO_GPU_ENV).is_some()
}

/// Whether a software adapter may serve (only in builds for measuring).
fn software_allowed() -> bool {
    cfg!(feature = "probe") && std::env::var_os("ONMK_GPU_SOFTWARE").is_some()
}

/// Appends one line to `%TEMP%\ae_gpu.log` (best effort; the file is
/// restarted once it passes 1 MB).
fn log(msg: &str) {
    let path = std::env::temp_dir().join("ae_gpu.log");
    let append = std::fs::metadata(&path)
        .map(|m| m.len() < 1 << 20)
        .unwrap_or(true);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&path);
    if let Ok(mut f) = file {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let module = std::env::current_exe()
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        let _ = writeln!(f, "[{secs}] pid {} {module}: {msg}", std::process::id());
    }
}

impl Engine {
    /// The live device, creating or re-creating it when allowed.
    fn acquire(&mut self) -> Option<&mut Gpu> {
        if self.disabled {
            return None;
        }
        if self.gpu.as_ref().is_some_and(|g| g.is_bad()) {
            self.retire("device marked bad");
        }
        if self.gpu.is_none() {
            if self.created {
                if self.recreations >= MAX_RECREATIONS {
                    self.disabled = true;
                    log("re-creation limit reached; CPU for the rest of the session");
                    return None;
                }
                if self
                    .retired_at
                    .is_some_and(|t| t.elapsed() < RECREATE_COOLDOWN)
                {
                    return None;
                }
                self.recreations += 1;
            }
            match catch_unwind(Gpu::new).ok().flatten() {
                Some(gpu) if gpu.adapter_type != wgpu::DeviceType::Cpu || software_allowed() => {
                    if self.created {
                        log(&format!("device re-created on {}", gpu.adapter_name));
                    }
                    self.created = true;
                    self.gpu = Some(gpu);
                }
                Some(_) => {
                    self.disabled = true;
                    return None;
                }
                None => {
                    if self.created {
                        // A driver mid-reset may refuse; retry after the cooldown.
                        self.retired_at = Some(Instant::now());
                        log("device re-creation failed");
                    } else {
                        self.disabled = true;
                    }
                    return None;
                }
            }
        }
        self.gpu.as_mut()
    }

    /// Drops the device (its buffers and pipelines with it).
    fn retire(&mut self, why: &str) {
        if let Some(gpu) = self.gpu.take() {
            log(&format!("device on {} retired: {why}", gpu.adapter_name));
        }
        self.retired_at = Some(Instant::now());
    }
}

/// True when the GPU mode may engage in this process (an adapter
/// exists, it is hardware, the engine has not given up, no kill
/// switch). Creates the device on first call.
pub fn available() -> bool {
    !killed() && lock_engine().acquire().is_some()
}

/// Run `job` on the GPU when `pixels` exceeds `min_pixels` and the
/// engine is usable. `None` means "do it on the CPU": not eligible,
/// no device, a GPU failure, or the job itself returned `None`.
/// See the module docs for what a failure does to the device.
pub fn run<T>(
    pixels: usize,
    min_pixels: usize,
    job: impl FnOnce(&mut Gpu) -> Option<T>,
) -> Option<T> {
    if pixels <= min_pixels || killed() {
        return None;
    }
    let mut engine = lock_engine();
    let gpu = engine.acquire()?;
    let oom_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    #[cfg(feature = "probe")]
    gpu.probe.start();
    let result = catch_unwind(AssertUnwindSafe(|| job(gpu)));
    #[cfg(feature = "probe")]
    gpu.report_probe(pixels);
    // Scopes pop in reverse order of their pushes.
    let validation = pollster::block_on(validation_scope.pop());
    let oom = pollster::block_on(oom_scope.pop());
    let bad = gpu.is_bad();
    match (result, oom, validation) {
        (Err(_), _, _) => {
            engine.retire("panic inside a GPU job");
            None
        }
        _ if bad => {
            engine.retire("device lost, readback timeout or uncaptured error");
            None
        }
        // Out of memory first: it usually cascades into validation
        // errors on the buffers that could not be made.
        (Ok(_), Some(e), _) => {
            log(&format!(
                "out of memory (frame of {pixels} px to the CPU): {e}"
            ));
            gpu.pool.clear();
            None
        }
        (Ok(_), None, Some(e)) => {
            engine.validation_strikes += 1;
            if engine.validation_strikes >= MAX_VALIDATION_STRIKES {
                engine.disabled = true;
            }
            engine.retire(&format!("validation error: {e}"));
            None
        }
        (Ok(v), None, None) => {
            if v.is_some() {
                engine.validation_strikes = 0;
            }
            v
        }
    }
}

/// Most invocations of a one-dimensional `groups(n, 256)` dispatch.
const MAX_LINEAR: usize = 65_535 * 256;

/// What an effect records for one frame: `src` holds the straight
/// RGBA f32 input (row-major, tight); the result is the encoder with
/// the effect's passes and the buffer they leave the straight output
/// in. `None` sends the frame to the CPU.
pub type Recorded = Option<(wgpu::CommandEncoder, wgpu::Buffer)>;

fn eligible(gpu: &Gpu, n: usize) -> bool {
    n <= MAX_LINEAR && (n * 16) as u64 <= gpu.max_binding()
}

/// Runs `record` on a straight RGBA f32 image (the AE and float
/// hosts). `None` means "do it on the CPU".
pub fn filter(
    pixels: &[[f32; 4]],
    record: impl FnOnce(&mut Gpu, &wgpu::Buffer) -> Recorded,
) -> Option<Vec<[f32; 4]>> {
    run(pixels.len(), DEFAULT_MIN_PIXELS, |gpu| {
        if !eligible(gpu, pixels.len()) {
            return None;
        }
        let src = gpu.reuse_upload("frame.src", pixels);
        let (enc, out) = record(gpu, &src)?;
        gpu.finish_and_read_reusing("frame.read", enc, &out, pixels.len())
    })
}

const DECODE_BGRA8: &str = r#"
struct P { w: u32, h: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> px: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> U: P;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= U.w || g.y >= U.h) { return; }
    let i = g.y * U.w + g.x;
    let p = px[i];
    let a = f32(p >> 24u) / 255.0;
    let c = vec3<f32>(f32((p >> 16u) & 255u), f32((p >> 8u) & 255u), f32(p & 255u)) / 255.0;
    dst[i] = vec4<f32>(select(vec3<f32>(0.0), c / max(a, 1.0e-3), a > 0.0), a);
}
"#;

const ENCODE_BGRA8: &str = r#"
struct P { w: u32, h: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> px: array<u32>;
@group(0) @binding(2) var<uniform> U: P;
// clamp(v, 0, 1) * 255 rounded half up; NaN -> 0 (as `to_u8` on the CPU)
fn q(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) { return 0u; }
    return u32(clamp(v, 0.0, 1.0) * 255.0 + 0.5);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= U.w || g.y >= U.h) { return; }
    let i = g.y * U.w + g.x;
    let s = src[i];
    px[i] = (q(s.w) << 24u) | (q(s.x * s.w) << 16u) | (q(s.y * s.w) << 8u) | q(s.z * s.w);
}
"#;

/// Runs `record` on a premultiplied BGRA8 frame (YMM4) and writes the
/// result as BGRA8. The bytes go to the GPU as they are and the
/// conversions run there, so a frame moves 4 bytes per pixel each way
/// instead of 16. `false` means nothing was written: "do it on the
/// CPU".
///
/// # Safety
/// `input` / `output` must be valid for reads / writes of
/// `stride * (h - 1) + w * 4` bytes with their strides (each at least
/// `w * 4`) and unaliased by live references. They may be the same
/// buffer: the input is read completely before anything is written.
#[allow(clippy::too_many_arguments)]
pub unsafe fn filter_bgra8(
    input: *const u8,
    in_stride: usize,
    output: *mut u8,
    out_stride: usize,
    w: usize,
    h: usize,
    record: impl FnOnce(&mut Gpu, &wgpu::Buffer) -> Recorded,
) -> bool {
    let n = w * h;
    let row = w * 4;
    run(n, DEFAULT_MIN_PIXELS, |gpu| {
        if !eligible(gpu, n) {
            return None;
        }
        let packed = gpu.reuse("frame.bgra", (n * 4) as u64);
        if in_stride == row {
            // SAFETY: tight rows, so the frame is `n * 4` readable bytes.
            let bytes = unsafe { std::slice::from_raw_parts(input, n * 4) };
            gpu.queue.write_buffer(&packed, 0, bytes);
        } else {
            let mut tight = vec![0u8; n * 4];
            for (y, dst) in tight.chunks_exact_mut(row).enumerate() {
                // SAFETY: row `y` is inside the caller's buffer.
                dst.copy_from_slice(unsafe {
                    std::slice::from_raw_parts(input.add(y * in_stride), row)
                });
            }
            gpu.queue.write_buffer(&packed, 0, &tight);
        }
        let dims = gpu.uniform(&[w as u32, h as u32, 0, 0]);
        let grid = (groups(w, 16), groups(h, 16), 1);
        let src = gpu.reuse("frame.src", (n * 16) as u64);
        let mut decode = gpu.encoder();
        gpu.dispatch(&mut decode, DECODE_BGRA8, &[&packed, &src, &dims], grid);
        // Submitted first: `record` may submit encoders of its own.
        gpu.queue.submit([decode.finish()]);
        let (mut enc, out) = record(gpu, &src)?;
        gpu.dispatch(&mut enc, ENCODE_BGRA8, &[&out, &packed, &dims], grid);
        let done: Vec<u32> = gpu.finish_and_read_reusing("frame.read8", enc, &packed, n)?;
        Some(done)
    })
    .map(|done| {
        let bytes: &[u8] = bytemuck::cast_slice(&done);
        for (y, src) in bytes.chunks_exact(row).enumerate() {
            // SAFETY: row `y` is inside the caller's buffer, which `done`
            // does not overlap.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), output.add(y * out_stride), row) };
        }
    })
    .is_some()
}

/// The device, its queue and a pipeline cache keyed by shader source.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_type: wgpu::DeviceType,
    pub adapter_name: String,
    pipelines: HashMap<usize, wgpu::ComputePipeline>,
    pool: HashMap<&'static str, wgpu::Buffer>,
    /// Set by this device's loss / uncaptured-error callbacks and by
    /// a readback timeout.
    bad: Arc<AtomicBool>,
    #[cfg(feature = "probe")]
    probe: probe::Probe,
}

/// Threads for a host-side copy of `bytes`: one per 4 MiB, at most 8
/// (reading a whole layer back is memory-bound and a single thread
/// leaves most of the bandwidth unused: ~3 ms -> ~1 ms at 1080p).
fn copy_threads(bytes: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    (bytes / (4 << 20)).clamp(1, cores.min(8))
}

/// Copies `src` into `dst` (same length) in parallel.
fn read_in_parallel(dst: &mut [u8], src: &[u8]) {
    let threads = copy_threads(src.len());
    if threads == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let per = src.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let copies: Vec<_> = dst
            .chunks_mut(per)
            .zip(src.chunks(per))
            .map(|(d, s)| scope.spawn(move || d.copy_from_slice(s)))
            .collect();
        // The scope waits for the closures only. Join the threads too: the
        // host may unload the plug-in next (see `ae_plugin_kit::scoped`).
        let failed = copies.into_iter().filter_map(|t| t.join().err()).last();
        if let Some(e) = failed {
            std::panic::resume_unwind(e);
        }
    });
}

/// A pooled buffer of `have` bytes serves a request of `need` bytes
/// when it is large enough but not more than twice the size (so a
/// shrinking frame does not pin a huge buffer forever).
fn pool_fits(have: u64, need: u64) -> bool {
    have >= need && have <= need.saturating_mul(2)
}

impl Gpu {
    fn new() -> Option<Gpu> {
        // `Instance::new` panics when this build has no backend for the
        // target: the wgpu build is Vulkan-only, which macOS lacks.
        if wgpu::Instance::enabled_backend_features().is_empty() {
            return None;
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let info = adapter.get_info();
        let mut limits = wgpu::Limits::default();
        let al = adapter.limits();
        limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size;
        limits.max_buffer_size = al.max_buffer_size;
        limits.max_storage_buffers_per_shader_stage =
            al.max_storage_buffers_per_shader_stage.min(16);
        // Shared-memory FFTs (l0_gradient) hold a whole 4K row.
        limits.max_compute_workgroup_storage_size = al.max_compute_workgroup_storage_size;
        // ... and may use more threads per workgroup than the default 256.
        limits.max_compute_invocations_per_workgroup = al.max_compute_invocations_per_workgroup;
        limits.max_compute_workgroup_size_x = al.max_compute_workgroup_size_x;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ae_gpu"),
            #[cfg(not(feature = "probe"))]
            required_features: wgpu::Features::empty(),
            #[cfg(feature = "probe")]
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok()?;
        let bad = Arc::new(AtomicBool::new(false));
        let flag = bad.clone();
        device.set_device_lost_callback(move |reason, msg| {
            log(&format!("device lost ({reason:?}): {msg}"));
            flag.store(true, Ordering::SeqCst);
        });
        let flag = bad.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            log(&format!("uncaptured error: {e}"));
            flag.store(true, Ordering::SeqCst);
        }));
        Some(Gpu {
            #[cfg(feature = "probe")]
            probe: probe::Probe::new(&device, &queue, &info),
            device,
            queue,
            adapter_type: info.device_type,
            adapter_name: info.name,
            pipelines: HashMap::new(),
            pool: HashMap::new(),
            bad,
        })
    }

    fn is_bad(&self) -> bool {
        self.bad.load(Ordering::SeqCst)
    }

    /// Waits for the queue (at most [`POLL_TIMEOUT`]); a failure or a
    /// timeout marks the device bad.
    fn wait(&self) -> Option<()> {
        #[cfg(feature = "probe")]
        let _span = self.probe.span("wait");
        let r = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(POLL_TIMEOUT),
        });
        if let Err(e) = r {
            log(&format!("poll failed: {e}"));
            self.bad.store(true, Ordering::SeqCst);
            return None;
        }
        if self.is_bad() {
            return None;
        }
        Some(())
    }

    /// Largest storage buffer binding the device accepts, in bytes.
    pub fn max_binding(&self) -> u64 {
        self.device.limits().max_storage_buffer_binding_size
    }

    /// The compute pipeline for `source` (entry point `main`, layout
    /// derived from the shader), compiled once per process.
    pub fn pipeline(&mut self, source: &'static str) -> wgpu::ComputePipeline {
        let key = source.as_ptr() as usize;
        if let Some(p) = self.pipelines.get(&key) {
            return p.clone();
        }
        let source = wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        };
        // By default every turn of every loop also counts down a 64-bit
        // number, in case the loop never ends; in filters that is a large
        // part of the time.
        let checks = wgpu::ShaderRuntimeChecks {
            force_loop_bounding: false,
            ..Default::default()
        };
        // SAFETY: the shaders are this workspace's own and all their loops
        // count to a limit; the other checks stay on.
        let module = unsafe { self.device.create_shader_module_trusted(source, checks) };
        let p = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        self.pipelines.insert(key, p.clone());
        p
    }

    /// A storage buffer holding `data`.
    pub fn upload<T: bytemuck::Pod>(&self, data: &[T]) -> wgpu::Buffer {
        let bytes = std::mem::size_of_val(data).max(16) as u64;
        let b = self.storage(bytes);
        self.queue.write_buffer(&b, 0, bytemuck::cast_slice(data));
        b
    }

    /// An uninitialised (zeroed) storage buffer of `bytes`.
    pub fn storage(&self, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.max(16).next_multiple_of(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// A storage buffer of at least `bytes` kept under `name` and
    /// reused by later calls (no per-frame allocation or zero fill).
    /// It may be up to twice as large as asked; its contents are
    /// whatever the last user left there.
    pub fn reuse(&mut self, name: &'static str, bytes: u64) -> wgpu::Buffer {
        let size = bytes.max(16).next_multiple_of(4);
        if let Some(b) = self.pool.get(name) {
            if pool_fits(b.size(), size) {
                return b.clone();
            }
        }
        let b = self.storage(size);
        self.pool.insert(name, b.clone());
        b
    }

    /// [`Gpu::reuse`] filled with `data`.
    pub fn reuse_upload<T: bytemuck::Pod>(
        &mut self,
        name: &'static str,
        data: &[T],
    ) -> wgpu::Buffer {
        let b = self.reuse(name, std::mem::size_of_val(data) as u64);
        self.queue.write_buffer(&b, 0, bytemuck::cast_slice(data));
        b
    }

    /// [`Gpu::finish_and_read`] through a staging buffer kept under
    /// `name` instead of a fresh one.
    pub fn finish_and_read_reusing<T: bytemuck::Pod>(
        &mut self,
        name: &'static str,
        mut enc: wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        count: usize,
    ) -> Option<Vec<T>> {
        let bytes = (count * std::mem::size_of::<T>()) as u64;
        let size = bytes.max(16).next_multiple_of(4);
        let staging = match self.pool.get(name) {
            Some(b) if pool_fits(b.size(), size) => b.clone(),
            _ => {
                let b = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.pool.insert(name, b.clone());
                b
            }
        };
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let mut out: Vec<T> = bytemuck::allocation::zeroed_vec(count);
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        read_in_parallel(dst, &data);
        drop(data);
        staging.unmap();
        Some(out)
    }

    /// A uniform buffer holding `value` (padded to 16 bytes).
    pub fn uniform<T: bytemuck::Pod>(&self, value: &T) -> wgpu::Buffer {
        let bytes = bytemuck::bytes_of(value);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).next_multiple_of(16),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&b, 0, bytes);
        b
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }

    /// Encode one dispatch of `source` with `buffers` bound at
    /// group 0, bindings 0.. in order.
    #[cfg_attr(feature = "probe", track_caller)]
    pub fn dispatch(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        source: &'static str,
        buffers: &[&wgpu::Buffer],
        groups: (u32, u32, u32),
    ) {
        let pipeline = self.pipeline(source);
        let layout = pipeline.get_bind_group_layout(0);
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        });
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            #[cfg(not(feature = "probe"))]
            timestamp_writes: None,
            #[cfg(feature = "probe")]
            timestamp_writes: self.probe.pass(source),
        });
        cp.set_pipeline(&pipeline);
        cp.set_bind_group(0, &bg, &[]);
        cp.dispatch_workgroups(groups.0, groups.1, groups.2);
    }

    /// Submit `enc`, then copy `count` elements of `buf` back.
    pub fn finish_and_read<T: bytemuck::Pod>(
        &self,
        mut enc: wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        count: usize,
    ) -> Option<Vec<T>> {
        let bytes = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.max(16).next_multiple_of(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Some(out)
    }
}

/// Workgroup count for `n` invocations of size `size`.
pub fn groups(n: usize, size: u32) -> u32 {
    (n as u32).div_ceil(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine is process-global state, and one test breaks it on
    /// purpose: tests that use the GPU take turns.
    static ENGINE: Mutex<()> = Mutex::new(());

    fn engine() -> std::sync::MutexGuard<'static, ()> {
        ENGINE.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn pool_reuses_up_to_twice_the_size() {
        assert!(pool_fits(100, 100));
        assert!(pool_fits(200, 100));
        assert!(!pool_fits(201, 100));
        assert!(!pool_fits(99, 100));
    }

    /// An empty effect returns every 8-bit frame unchanged where the
    /// colour is a valid premultiplied one, and keeps row padding.
    #[test]
    fn bgra8_round_trip_is_exact() {
        let _turn = engine();
        if !available() {
            return;
        }
        let (w, h, pad) = (701usize, 503usize, 20usize);
        let stride = w * 4 + pad;
        let mut frame = vec![0xABu8; stride * (h - 1) + w * 4];
        for y in 0..h {
            for x in 0..w {
                let a = ((x * 7 + y) % 256) as u32;
                let c = |k: usize| (((x * k + y * 3) % 256) as u32 * a / 255) as u8;
                frame[y * stride + x * 4..][..4].copy_from_slice(&[c(1), c(5), c(11), a as u8]);
            }
        }
        let want = frame.clone();
        let p = frame.as_mut_ptr();
        // SAFETY: one live buffer of the stated size, reached only through `p`.
        let done = unsafe {
            filter_bgra8(p, stride, p, stride, w, h, |gpu, src| {
                Some((gpu.encoder(), src.clone()))
            })
        };
        assert!(done);
        assert_eq!(frame, want);
    }

    #[test]
    fn jobs_fall_back_and_the_device_recovers() {
        let _turn = engine();
        let read_back = |g: &mut Gpu| {
            let b = g.upload(&[1u32, 2, 3, 4]);
            let enc = g.encoder();
            g.finish_and_read::<u32>(enc, &b, 4)
        };
        // An ineligible frame always goes to the CPU.
        assert_eq!(run(10, 100, |_| Some(1)), None);
        if !available() {
            assert_eq!(run(1000, 0, read_back), None);
            return;
        }
        assert_eq!(run(1000, 0, read_back), Some(vec![1, 2, 3, 4]));
        // A validation error (a buffer beyond the device limit) sends
        // the frame to the CPU and retires the device...
        let invalid = run(1000, 0, |g| {
            let _b = g.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: g.device.limits().max_buffer_size.saturating_add(4) & !3,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            Some(0)
        });
        assert_eq!(invalid, None);
        // ...the next frame (inside the cooldown) stays on the CPU...
        assert_eq!(run(1000, 0, read_back), None);
        // ...and after the cooldown a fresh device takes over.
        std::thread::sleep(RECREATE_COOLDOWN + Duration::from_millis(200));
        assert_eq!(run(1000, 0, read_back), Some(vec![1, 2, 3, 4]));
    }
}
