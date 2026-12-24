//! GPU mode for CohDiffusion — FFI layer only.
//!
//! A wgpu compute port of the same pipeline `effect.rs`
//! computes on the CPU: structure tensor from the Rec. 709
//! luminance (Gaussian-smoothed gradients at `sigma`, outer
//! products averaged at `rho`), diffusion tensor from its
//! eigen decomposition, then the explicit CED scheme on the
//! premultiplied planes (forward differences, flux on
//! half-grid points, backward-difference divergence, [0, 1]
//! clamp per iteration), un-premultiply and mix in straight
//! space. The expression graph is identical; only the
//! arithmetic precision differs — f32 throughout, GPU
//! transcendentals — so the GPU result is NOT bit-identical
//! to the CPU render. Measured against the CPU reference
//! (the validated prototype this module is ported from,
//! `~/workspace/gpu_proto_cohdiffusion`, parity image
//! test01): max |Δ| 0.0018 LSB at 1080p defaults, RMSE
//! 7.4e-07, 8-bit output identical on every pixel; the
//! cranked case (500 iterations, dt 0.25, C 1e-4,
//! alpha 0.01) measured max |Δ| 0.0012 LSB. The user's
//! acceptance bound for this mode (2026-11-28) is max |Δ|
//! ≤ 1 % of full scale with the RMSE reported; the fixture
//! tests at the bottom of this file pin the measured values
//! against that bound.
//!
//! Placement: this module lives in the FFI crate, which the
//! AE plug-in crate never links — `cohdiffusion_plugin`
//! compiles `effect.rs` alone and contains no GPU code, so
//! the AE parity gate (preview vs .aex, bit-exact) cannot
//! be affected. Only `onmk_cohdiffusion_process` dispatches
//! here, under the policy below. The CPU core in
//! `effect.rs` is untouched and remains the reference.
//!
//! Dispatch policy (see [`render`]):
//!
//! - The GPU engages only when ALL of these hold: the frame
//!   is larger than [`GPU_MIN_PIXELS`], the settings are
//!   non-trivial (Iterations > 0 and Mix > 0 — the identity
//!   cases are free on the CPU and the CPU's identity is
//!   exact, HDR included), the environment override
//!   [`NO_GPU_ENV`] is not set, and lazy init found a
//!   dispatchable adapter.
//! - "Dispatchable" means a non-CPU device type (Discrete /
//!   Integrated / Other / VirtualGpu). A software adapter
//!   (llvmpipe, device type Cpu) still initialises the
//!   engine — the tolerance tests drive it directly — but
//!   auto-dispatch pins to the CPU: the software rasteriser
//!   is slower than the CPU path it would replace.
//! - Lazy init runs once per process. Any init failure
//!   pins the process to the CPU for the whole session;
//!   nothing is retried and no GPU error is ever surfaced
//!   to the host (the panic → −100 contract of
//!   `onmk_cohdiffusion_process` is a CPU-path contract
//!   and is unchanged).
//! - Device loss or an uncaptured GPU error poisons the
//!   engine: the in-flight frame is recomputed on the CPU
//!   and every later frame stays there.
//! - A frame whose buffers would exceed the device limits
//!   falls back to the CPU for that frame only (no pinning:
//!   a smaller later frame may still engage).
//! - Concurrent host calls are serialised on the engine
//!   mutex; the GPU queue is serial anyway.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ae_plugin_kit::image::{finite_or_zero, Image};
use bytemuck::{Pod, Zeroable};

use crate::effect::{self, Settings};

#[path = "../../cohdiffusion_plugin/src/shaders.rs"]
mod shaders;

/// Frames with at most this many pixels always take the
/// CPU path: below roughly 480x270 the upload / launch /
/// readback overhead outweighs the compute gain (the GPU
/// evaluation's guidance). 480x270 is also the FFI fixture
/// size, so the bit-exact FFI tests never engage the GPU
/// and stay deterministic on any machine.
pub const GPU_MIN_PIXELS: usize = 480 * 270;

/// Environment override: when set (to any value) the GPU
/// never engages and every frame takes the CPU path. For
/// debugging and for hosts that need deterministic output.
pub const NO_GPU_ENV: &str = "ONMK_COHDIFFUSION_NO_GPU";

/// Whether the GPU is switched off, for this effect or (with
/// `ONMK_NO_GPU`) for all of them.
pub fn disabled() -> bool {
    std::env::var_os(NO_GPU_ENV).is_some() || std::env::var_os("ONMK_NO_GPU").is_some()
}

/// Set by the device-lost callback and the uncaptured-error
/// handler: once true, the GPU is never used again in this
/// process.
static POISONED: AtomicBool = AtomicBool::new(false);

fn poisoned() -> bool {
    POISONED.load(Ordering::SeqCst)
}

struct Shared {
    engine: Mutex<Option<GpuEngine>>,
    adapter_type: Option<wgpu::DeviceType>,
    /// Init found an adapter auto-dispatch may use
    /// (any device type except Cpu / software).
    dispatchable: bool,
    env_disabled: bool,
}

static SHARED: OnceLock<Shared> = OnceLock::new();

fn shared() -> &'static Shared {
    SHARED.get_or_init(|| {
        if disabled() {
            return Shared {
                engine: Mutex::new(None),
                adapter_type: None,
                dispatchable: false,
                env_disabled: true,
            };
        }
        match GpuEngine::new() {
            Some(engine) => {
                let ty = engine.adapter_type;
                Shared {
                    dispatchable: ty != wgpu::DeviceType::Cpu,
                    adapter_type: Some(ty),
                    engine: Mutex::new(Some(engine)),
                    env_disabled: false,
                }
            }
            None => Shared {
                engine: Mutex::new(None),
                adapter_type: None,
                dispatchable: false,
                env_disabled: false,
            },
        }
    })
}

/// Session GPU state, exported as
/// `onmk_cohdiffusion_gpu_status`: 0 = CPU only (no
/// adapter, init failed, or the device was lost),
/// 1 = GPU ready on a hardware adapter (auto-dispatch
/// engages above [`GPU_MIN_PIXELS`]), 2 = GPU ready on a
/// software adapter (the engine works — the tests use it —
/// but auto-dispatch stays on the CPU), 3 = disabled by
/// the [`NO_GPU_ENV`] override. Calling this performs the
/// same one-time lazy initialisation a first render does.
pub fn gpu_status() -> i32 {
    let s = shared();
    if s.env_disabled {
        return 3;
    }
    if poisoned() {
        return 0;
    }
    match s.adapter_type {
        None => 0,
        Some(wgpu::DeviceType::Cpu) => 2,
        Some(_) => 1,
    }
}

/// The FFI's render entry: the GPU when the dispatch
/// policy allows it and the engine delivers, the CPU core
/// otherwise. Never fails and never panics on account of
/// the GPU — every GPU-side failure mode lands back on
/// `effect::render`.
pub fn render(settings: Settings, input: &Image) -> Image {
    if eligible(settings, input) {
        if let Some(img) = try_gpu(settings, input) {
            return img;
        }
    }
    effect::render(settings, input)
}

fn eligible(settings: Settings, input: &Image) -> bool {
    if disabled() || poisoned() {
        return false;
    }
    let s = settings.sanitized();
    if s.iterations == 0 || s.mix == 0.0 {
        return false;
    }
    input.width.saturating_mul(input.height) > GPU_MIN_PIXELS
}

fn try_gpu(settings: Settings, input: &Image) -> Option<Image> {
    let shared = shared();
    if !shared.dispatchable {
        return None;
    }
    let mut guard = shared.engine.lock().ok()?;
    let engine = guard.as_mut()?;
    let result = catch_unwind(AssertUnwindSafe(|| engine.render(settings, input)));
    match result {
        Ok(Some(img)) if !poisoned() => Some(img),
        _ => {
            // Device lost, GPU error or panic: this frame is
            // recomputed on the CPU by the caller, and the
            // session is pinned — the engine is dropped so
            // no later frame tries it again.
            *guard = None;
            None
        }
    }
}

/// The core's Gaussian kernel rule (scipy: radius
/// `int(4 * sigma + 0.5)`, `exp` weights normalised; a
/// sigma of at most 0.05 is the identity kernel), computed
/// in f64 exactly as `effect.rs` computes it and cast to
/// f32 for the shaders.
fn gaussian_kernel_f32(sigma: f64) -> Vec<f32> {
    if !sigma.is_finite() || sigma <= 0.05 {
        return vec![1.0];
    }
    let r = (4.0 * sigma + 0.5) as usize;
    let mut k: Vec<f64> = (0..=2 * r)
        .map(|i| {
            let d = i as f64 - r as f64;
            ae_detmath::exp(-d * d / (2.0 * sigma * sigma))
        })
        .collect();
    let sum: f64 = k.iter().sum();
    for v in &mut k {
        *v /= sum;
    }
    k.iter().map(|&v| v as f32).collect()
}

pub struct GpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
    adapter_type: wgpu::DeviceType,
    /// Adapter description for diagnostics (the tests log
    /// it; kept for host-side debugging).
    #[allow(dead_code)]
    adapter_name: String,
}

impl GpuEngine {
    /// Create the engine, or None when no adapter or
    /// device can be obtained. Never panics.
    pub fn new() -> Option<GpuEngine> {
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
        // Prefer a real adapter; fall back to any adapter
        // (on a GPU-less machine that is the software
        // rasteriser, which the tolerance tests exercise).
        let options = |force_fallback_adapter: bool| wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter,
            apply_limit_buckets: false,
        };
        let adapter = match pollster::block_on(instance.request_adapter(&options(false))) {
            Ok(a) => a,
            Err(_) => pollster::block_on(instance.request_adapter(&options(true))).ok()?,
        };
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cohdiffusion"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok()?;
        device.set_device_lost_callback(|reason, msg| {
            eprintln!("cohdiffusion gpu: device lost ({reason:?}): {msg}");
            POISONED.store(true, Ordering::SeqCst);
        });
        device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
            eprintln!("cohdiffusion gpu: uncaptured error: {e}");
            POISONED.store(true, Ordering::SeqCst);
        }));

        let mut pipelines = std::collections::HashMap::new();
        let shaders: [(&'static str, &str, &[bool]); 9] = [
            // (name, source, binding read_only flags; the
            // uniform is appended after the listed bindings)
            ("gray", shaders::GRAY.uniform, &[true, false]),
            ("blur_h", shaders::BLUR_H.uniform, &[true, false, true]),
            ("blur_v", shaders::BLUR_V.uniform, &[true, false, true]),
            ("gradient", shaders::GRADIENT.uniform, &[true, false, false]),
            (
                "products",
                shaders::PRODUCTS.uniform,
                &[true, true, false, false, false],
            ),
            (
                "tensor",
                shaders::TENSOR.uniform,
                &[true, true, true, false],
            ),
            ("premult", shaders::PREMULT.uniform, &[true, false]),
            ("step", shaders::STEP.uniform, &[true, true, false]),
            ("finalize", shaders::FINALIZE.uniform, &[true, true, false]),
        ];
        for (name, src, flags) in shaders {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let mut entries: Vec<wgpu::BindGroupLayoutEntry> = flags
                .iter()
                .enumerate()
                .map(|(i, ro)| {
                    let mut e = storage_layout(*ro);
                    e.binding = i as u32;
                    e
                })
                .collect();
            let mut ue = uniform_layout();
            ue.binding = flags.len() as u32;
            entries.push(ue);
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(name),
                entries: &entries,
            });
            let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            pipelines.insert(name, pipeline);
        }
        Some(GpuEngine {
            device,
            queue,
            pipelines,
            adapter_type: info.device_type,
            adapter_name: info.name,
        })
    }

    /// Render one frame on the GPU, mirroring
    /// `effect::render` (same sanitised input, same
    /// settings semantics). Returns None on any GPU-side
    /// failure — poisoned device, buffers beyond the
    /// device limits, readback failure — and for the
    /// identity settings (Iterations 0 / Mix 0), whose
    /// exact CPU result (HDR included) the GPU pipeline
    /// does not reproduce; the caller falls back to the
    /// CPU in all of these cases.
    pub fn render(&self, settings: Settings, input: &Image) -> Option<Image> {
        if poisoned() {
            return None;
        }
        let s = settings.sanitized();
        if s.iterations == 0 || s.mix == 0.0 {
            return None;
        }
        let (w, h) = (input.width, input.height);
        let n = w.checked_mul(h)?;
        let vec4_bytes = (n as u64).checked_mul(16)?;
        let limits = self.device.limits();
        if vec4_bytes > limits.max_storage_buffer_binding_size as u64
            || vec4_bytes > limits.max_buffer_size
            || n as u64 > limits.max_compute_workgroups_per_dimension as u64 * 256
        {
            return None;
        }
        // The sanitised straight base, the same values the
        // CPU core builds before its f64 pass.
        let base: Vec<[f32; 4]> = input
            .pixels
            .iter()
            .map(|p| {
                [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    finite_or_zero(p[3]),
                ]
            })
            .collect();
        let ctx = Ctx {
            w,
            h,
            iterations: s.iterations,
            dt: s.dt as f32,
            coh: s.coherence as f32,
            alp: s.min_diffusion as f32,
            mix: s.mix as f32,
            kern_sigma: gaussian_kernel_f32(s.sigma),
            kern_rho: gaussian_kernel_f32(s.rho),
        };
        let pixels = self.run_full(&base, &ctx)?;
        if poisoned() {
            return None;
        }
        Some(Image::new(w, h, pixels))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    r: u32,
    dt: f32,
    coh: f32,
    alp: f32,
    mix: f32,
    _pad: f32,
}

struct Ctx {
    w: usize,
    h: usize,
    iterations: i32,
    dt: f32,
    coh: f32,
    alp: f32,
    mix: f32,
    kern_sigma: Vec<f32>,
    kern_rho: Vec<f32>,
}

fn storage_layout(read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_layout() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

trait ThenWrite {
    fn then_write<T: Pod>(self, queue: &wgpu::Queue, data: &[T]) -> wgpu::Buffer;
}
impl ThenWrite for wgpu::Buffer {
    fn then_write<T: Pod>(self, queue: &wgpu::Queue, data: &[T]) -> wgpu::Buffer {
        queue.write_buffer(&self, 0, bytemuck::cast_slice(data));
        self
    }
}

impl GpuEngine {
    fn buf<T: Pod>(&self, data: &[T]) -> wgpu::Buffer {
        self.device
            .create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (data.len() * std::mem::size_of::<T>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
            .then_write(&self.queue, data)
    }

    fn buf_empty(&self, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn uniform(&self, p: &Params) -> wgpu::Buffer {
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&b, 0, bytemuck::bytes_of(p));
        b
    }

    /// Encode one compute pass: `buffers` in binding
    /// order, the uniform appended last.
    fn pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        name: &str,
        buffers: &[&wgpu::Buffer],
        uniform: &wgpu::Buffer,
        n: u32,
    ) {
        let pipeline = &self.pipelines[name];
        let layout = pipeline.get_bind_group_layout(0);
        let mut entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: buffers.len() as u32,
            resource: uniform.as_entire_binding(),
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &layout,
            entries: &entries,
        });
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(name),
            timestamp_writes: None,
        });
        cp.set_pipeline(pipeline);
        cp.set_bind_group(0, &bg, &[]);
        cp.dispatch_workgroups(n.div_ceil(256), 1, 1);
    }

    fn wait(&self) -> Option<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .ok()?;
        if poisoned() {
            return None;
        }
        Some(())
    }

    fn readback<T: Pod>(&self, buf: &wgpu::Buffer, count: usize) -> Option<Vec<T>> {
        let bytes = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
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

    fn blur(
        &self,
        enc: &mut wgpu::CommandEncoder,
        plane: &wgpu::Buffer,
        tmp: &wgpu::Buffer,
        kern: &wgpu::Buffer,
        r: u32,
        p: &Params,
        n: u32,
    ) {
        if r == 0 {
            return;
        }
        let mut pp = *p;
        pp.r = r;
        let u = self.uniform(&pp);
        self.pass(enc, "blur_h", &[plane, tmp, kern], &u, n);
        self.pass(enc, "blur_v", &[tmp, plane, kern], &u, n);
    }

    /// Build the tensor field on the GPU; returns the D
    /// buffer ([dxx, dxy, dyy, 0] per pixel).
    fn tensor_buffer(&self, base: &wgpu::Buffer, ctx: &Ctx) -> Option<wgpu::Buffer> {
        let (w, h) = (ctx.w as u32, ctx.h as u32);
        let n = w * h;
        let f32s = (n as u64) * 4;
        let vec4s = (n as u64) * 16;
        let gray = self.buf_empty(f32s);
        let tmp = self.buf_empty(f32s);
        let gx = self.buf_empty(f32s);
        let gy = self.buf_empty(f32s);
        let jxx = self.buf_empty(f32s);
        let jxy = self.buf_empty(f32s);
        let jyy = self.buf_empty(f32s);
        let d = self.buf_empty(vec4s);
        let ks = self.buf(&ctx.kern_sigma);
        let kr = self.buf(&ctx.kern_rho);
        let p = Params {
            w,
            h,
            r: 0,
            dt: ctx.dt,
            coh: ctx.coh,
            alp: ctx.alp,
            mix: ctx.mix,
            _pad: 0.0,
        };
        let u = self.uniform(&p);
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.pass(&mut enc, "gray", &[base, &gray], &u, n);
        self.blur(
            &mut enc,
            &gray,
            &tmp,
            &ks,
            (ctx.kern_sigma.len() / 2) as u32,
            &p,
            n,
        );
        self.pass(&mut enc, "gradient", &[&gray, &gx, &gy], &u, n);
        self.pass(&mut enc, "products", &[&gx, &gy, &jxx, &jxy, &jyy], &u, n);
        let rr = (ctx.kern_rho.len() / 2) as u32;
        self.blur(&mut enc, &jxx, &tmp, &kr, rr, &p, n);
        self.blur(&mut enc, &jxy, &tmp, &kr, rr, &p, n);
        self.blur(&mut enc, &jyy, &tmp, &kr, rr, &p, n);
        self.pass(&mut enc, "tensor", &[&jxx, &jxy, &jyy, &d], &u, n);
        self.queue.submit([enc.finish()]);
        self.wait()?;
        Some(d)
    }

    fn iterate_and_finish(
        &self,
        base: &wgpu::Buffer,
        d: &wgpu::Buffer,
        ctx: &Ctx,
    ) -> Option<Vec<[f32; 4]>> {
        let (w, h) = (ctx.w as u32, ctx.h as u32);
        let n = w * h;
        let vec4s = (n as u64) * 16;
        let ua = self.buf_empty(vec4s);
        let ub = self.buf_empty(vec4s);
        let out = self.buf_empty(vec4s);
        let p = Params {
            w,
            h,
            r: 0,
            dt: ctx.dt,
            coh: ctx.coh,
            alp: ctx.alp,
            mix: ctx.mix,
            _pad: 0.0,
        };
        let u = self.uniform(&p);
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.pass(&mut enc, "premult", &[base, &ua], &u, n);
        for i in 0..ctx.iterations {
            if i % 2 == 0 {
                self.pass(&mut enc, "step", &[&ua, d, &ub], &u, n);
            } else {
                self.pass(&mut enc, "step", &[&ub, d, &ua], &u, n);
            }
        }
        let last = if ctx.iterations % 2 == 0 { &ua } else { &ub };
        self.pass(&mut enc, "finalize", &[last, base, &out], &u, n);
        self.queue.submit([enc.finish()]);
        self.wait()?;
        self.readback::<[f32; 4]>(&out, n as usize)
    }

    fn run_full(&self, base_px: &[[f32; 4]], ctx: &Ctx) -> Option<Vec<[f32; 4]>> {
        let base = self.buf(base_px);
        let d = self.tensor_buffer(&base, ctx)?;
        self.iterate_and_finish(&base, &d, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The FFI fixture loader, duplicated from `lib.rs`'s
    /// tests: the parity images box-averaged 4x4 down to
    /// 480x270 (the wrapper's behaviour is size-independent;
    /// the 1080p parity itself is pinned by parity.py).
    fn fixture_small(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        let img =
            ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert!(
            img.pixels.iter().all(|p| p[3] == 1.0),
            "{name} fixture is opaque"
        );
        let (w, h) = (img.width / 4, img.height / 4);
        let mut pixels = vec![[0.0f32; 4]; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f64; 4];
                for dy in 0..4 {
                    for dx in 0..4 {
                        let p = img.pixels[(4 * y + dy) * img.width + (4 * x + dx)];
                        for (c, a) in acc.iter_mut().enumerate() {
                            *a += p[c] as f64;
                        }
                    }
                }
                pixels[y * w + x] = std::array::from_fn(|c| (acc[c] / 16.0) as f32);
            }
        }
        Image::new(w, h, pixels)
    }

    /// The settings the AE host delivers for an untouched
    /// effect (f32-widened defaults), ds = 1 — the same
    /// values `lib.rs`'s fixture test renders.
    fn host_defaults() -> Settings {
        Settings {
            iterations: 250,
            dt: 0.15000000596046448,
            coherence: 0.0010000000474974513,
            min_diffusion: 0.0010000000474974513,
            sigma: 1.0,
            rho: 4.0,
            mix: 1.0,
        }
    }

    /// The Round 7 boost's knobs, as in the FFI fixture
    /// test's cranked case.
    fn cranked() -> Settings {
        Settings {
            iterations: 500,
            dt: 0.25,
            coherence: 0.0001,
            min_diffusion: 0.01,
            ..host_defaults()
        }
    }

    /// GPU vs CPU tolerance on the FFI fixture size: the
    /// defaults on both parity images and the cranked case
    /// on test01, compared in straight space over all four
    /// channels. The acceptance bound is the user's
    /// (2026-11-28): max |Δ| ≤ 1 % of full scale; the
    /// measured values are printed (expect the prototype's
    /// ~0.002 LSB class: max |Δ| ≈ 7e-06 of full scale,
    /// RMSE ≈ 6e-07). On a machine with no GPU adapter at
    /// all the test skips cleanly; a software adapter
    /// (llvmpipe) is enough to run it.
    #[test]
    fn gpu_matches_cpu_within_one_percent_on_fixtures() {
        let Some(engine) = GpuEngine::new() else {
            eprintln!("no GPU adapter in this environment; skipping GPU tolerance test");
            return;
        };
        eprintln!(
            "gpu tolerance test adapter: {} ({:?})",
            engine.adapter_name, engine.adapter_type
        );
        let cases: [(&str, Settings); 3] = [
            ("test01_1920x1080.png", host_defaults()),
            ("test02_1920x1080.png", host_defaults()),
            ("test01_1920x1080.png", cranked()),
        ];
        for (idx, (name, settings)) in cases.iter().enumerate() {
            let img = fixture_small(name);
            let cpu = effect::render(*settings, &img);
            let gpu = engine
                .render(*settings, &img)
                .expect("GPU render failed although an adapter is available");
            let mut max_abs = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut count = 0usize;
            for (g, c) in gpu.pixels.iter().zip(&cpu.pixels) {
                for ch in 0..4 {
                    let d = (g[ch] - c[ch]) as f64;
                    max_abs = max_abs.max(d.abs());
                    sum_sq += d * d;
                    count += 1;
                }
            }
            let rmse = (sum_sq / count as f64).sqrt();
            eprintln!(
                "case {idx} ({name}, iterations {}): max |Δ| = {max_abs:.3e} of full scale \
                 ({:.4} LSB), RMSE = {rmse:.3e}",
                settings.iterations,
                max_abs * 255.0
            );
            assert!(
                max_abs <= 0.01,
                "case {idx}: max |Δ| {max_abs} exceeds 1% of full scale"
            );
        }
    }

    /// The dispatch threshold pins small frames to the CPU:
    /// a fixture-size frame (exactly `GPU_MIN_PIXELS`)
    /// rendered through the dispatching entry must equal
    /// the CPU render bit-for-bit, on any machine.
    #[test]
    fn fixture_size_frames_dispatch_to_cpu_bit_exact() {
        let img = fixture_small("test01_1920x1080.png");
        assert_eq!(img.width * img.height, GPU_MIN_PIXELS);
        let settings = host_defaults();
        let via_dispatch = render(settings, &img);
        let cpu = effect::render(settings, &img);
        assert_eq!(via_dispatch.pixels, cpu.pixels);
    }
}
