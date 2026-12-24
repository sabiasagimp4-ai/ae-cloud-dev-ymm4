//! GPU mode for CoolBlur — FFI layer only.
//!
//! A wgpu compute port of the same pipeline `effect.rs`
//! computes on the CPU, for the configuration the layered
//! FFT engine serves: premultiply + optional Linear Light
//! conversion, the focus (blur amount) map, the highlight
//! boost, the layered FFT blur itself (log-spaced radius
//! bins, elliptic disc kernels built exactly as the core
//! builds them, one forward transform per channel held
//! across all bins, per-bin kernel spectra, per-pixel hat
//! interpolation between bin layers), the inverse boost,
//! the inverse Linear Light conversion and the
//! un-premultiply. The expression graph is identical; only
//! the arithmetic precision differs — the CPU core's FFT
//! is f64 (`ae_l0::fft`), the GPU's is f32 complex, and the
//! transcendentals (sRGB pair, boost pow) are the GPU's
//! built-ins instead of `ae_detmath`'s f64 ones — so the
//! GPU result is NOT bit-identical to the CPU render. The
//! acceptance bound for this mode (the user's, 2026-11-28)
//! is max |Δ| ≤ 1 % of full scale against the CPU
//! reference with the RMSE reported; the measured values
//! are recorded in this crate's README and pinned by the
//! tests at the bottom of this file.
//!
//! Two structural differences from the CPU engine, both
//! value-preserving: the transform sizes are the next
//! powers of two at or above the core's 5-smooth sizes
//! (WGSL radix-2 instead of the shared mixed-radix plan;
//! the padding already exceeds the kernel support, so the
//! circular convolution agrees with the core's on every
//! cropped pixel), and the spectra are kept whole instead
//! of half (the core's r2c-style layout is a storage
//! optimisation, not part of the math).
//!
//! Placement: this module lives in the FFI crate, which
//! the AE plug-in crate never links — `coolblur_plugin`
//! compiles `effect.rs` alone and contains no GPU code, so
//! the AE parity gate (preview vs .aex, bit-exact) cannot
//! be affected. Only `onmk_coolblur_process` dispatches
//! here, under the policy below. The CPU core in
//! `effect.rs` is untouched and remains the reference.
//! The small helpers the engine needs from the core
//! (focus map, radius bins and brackets, disc kernels,
//! dispersion weights) are private to `effect.rs`, so
//! they are mirrored here on the host side in the same
//! f32 arithmetic — the same mirroring `gpu.rs` of
//! Track 82 does for its Gaussian kernel rule.
//!
//! Dispatch policy (see [`render`]):
//!
//! - The GPU engages only when ALL of these hold: the
//!   frame is larger than [`GPU_MIN_PIXELS`], the
//!   environment override [`NO_GPU_ENV`] is not set, lazy
//!   init found a dispatchable adapter, and the settings
//!   are a configuration this port implements (below).
//! - Implemented configurations: the layered FFT engine
//!   serves the frame (effective radius
//!   `max_radius * (1 + |dispersion|)` ≥ 8), Bokeh
//!   Emphasis is off (the emphasis layer is a Vogel disc
//!   gather, not part of this FFT port — v1 leaves it on
//!   the CPU), Show Focus Map is off (a trivial exact CPU
//!   case), and Focus Mode is not Depth Map: the FFI
//!   never receives a depth layer (the Depth Layer
//!   parameter has no slot — the wrapper calls the core's
//!   legacy `effect::render` entry), so Depth Map is the
//!   core's designed all-sharp fallback, which is exact
//!   and free on the CPU. Frames whose focus map is
//!   everywhere sharp, or whose top radius quantises to
//!   the identity bin alone, likewise stay on the CPU
//!   (the engine returns `None` for them).
//! - "Dispatchable" means a non-CPU device type (Discrete
//!   / Integrated / Other / VirtualGpu). A software
//!   adapter (llvmpipe, device type Cpu) still initialises
//!   the engine — the tolerance tests drive it directly —
//!   but auto-dispatch pins to the CPU: the software
//!   rasteriser is slower than the CPU path it would
//!   replace.
//! - Lazy init runs once per process. Any init failure
//!   pins the process to the CPU for the whole session;
//!   nothing is retried and no GPU error is ever surfaced
//!   to the host (the panic → −100 contract of
//!   `onmk_coolblur_process` is a CPU-path contract and
//!   is unchanged).
//! - Device loss or an uncaptured GPU error poisons the
//!   engine: the in-flight frame is recomputed on the CPU
//!   and every later frame stays there.
//! - A frame whose FFT buffers would exceed the device
//!   limits falls back to the CPU for that frame only (no
//!   pinning: a smaller later frame may still engage).
//! - Concurrent host calls are serialised on the engine
//!   mutex; the GPU queue is serial anyway.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ae_plugin_kit::image::Image;
use bytemuck::{Pod, Zeroable};

use crate::effect::{self, FocusMode, Settings};

/// Frames with at most this many pixels always take the
/// CPU path: below roughly 480x270 the upload / launch /
/// readback overhead outweighs the compute gain (the GPU
/// evaluation's guidance). 480x270 is also the size the
/// FFI GPU tests pin the dispatch boundary at, so a
/// fixture-size frame takes the CPU on any machine.
pub const GPU_MIN_PIXELS: usize = 480 * 270;

/// Environment override: when set (to any value) the GPU
/// never engages and every frame takes the CPU path. For
/// debugging and for hosts that need deterministic output.
pub const NO_GPU_ENV: &str = "ONMK_COOLBLUR_NO_GPU";

/// Whether the GPU is switched off, for this effect or (with
/// `ONMK_NO_GPU`) for all of them.
pub fn disabled() -> bool {
    std::env::var_os(NO_GPU_ENV).is_some() || std::env::var_os("ONMK_NO_GPU").is_some()
}

/// Opt-in: set (to any value) to let the GPU serve the frames it can.
/// It is slower than the CPU engine on the hardware measured so far.
pub const FORCE_GPU_ENV: &str = "ONMK_COOLBLUR_GPU";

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
/// `onmk_coolblur_gpu_status`: 0 = CPU only (no adapter,
/// init failed, or the device was lost), 1 = GPU ready on
/// a hardware adapter (auto-dispatch engages above
/// [`GPU_MIN_PIXELS`] for the implemented configurations),
/// 2 = GPU ready on a software adapter (the engine works
/// — the tests use it — but auto-dispatch stays on the
/// CPU), 3 = disabled by the [`NO_GPU_ENV`] override.
/// Calling this performs the same one-time lazy
/// initialisation a first render does.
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
    if eligible(&settings, input) {
        if let Some(img) = try_gpu(settings, input) {
            return img;
        }
    }
    effect::render(&settings, input)
}

fn clampf(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// The cheap dispatch gates (see the module docs). The
/// remaining gates — an everywhere-sharp focus map, a top
/// radius that quantises to the identity bin alone, FFT
/// buffers beyond the device limits — are decided inside
/// the engine, which returns `None` for them.
fn eligible(settings: &Settings, input: &Image) -> bool {
    // Measured on an RTX 3060 / i7-13700KF at 1080p (defaults): this
    // port 1130 ms, the CPU core's layered FFT 230 ms. The radix-2
    // passes cost more than they save, so the GPU is opt-in.
    if std::env::var_os(FORCE_GPU_ENV).is_none() {
        return false;
    }
    if disabled() || poisoned() {
        return false;
    }
    if settings.show_map {
        return false;
    }
    if settings.focus_mode == FocusMode::DepthMap {
        // No depth layer ever reaches the FFI, so this is
        // the core's all-sharp fallback: exact on the CPU.
        return false;
    }
    if clampf(settings.bokeh_emphasis, 0.0, 2.0) > 0.0 {
        // The emphasis layer is a Vogel gather, not part
        // of this FFT port.
        return false;
    }
    // The core's engine choice (`effective_radius` in
    // effect.rs): below 8 the disc gather serves the
    // frame and stays on the CPU.
    if settings.max_radius * (1.0 + settings.dispersion.abs()) < 8.0 {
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

// ---------------------------------------------------------------------
// Host-side mirrors of the core's private helpers (effect.rs).
// Same f32 arithmetic in the same order, so the values the GPU
// pipeline consumes (focus amounts, bins, brackets, kernels,
// weights) are the core's own; only the FFT and the
// transcendentals inside the shaders differ in precision.
// ---------------------------------------------------------------------

/// `Resolved::from` in effect.rs: per-frame values derived
/// from the settings once.
struct Resolved {
    zone_px: f32,
    angle_sin: f32,
    angle_cos: f32,
    srt: f32,
    bin_ratio: f32,
}

fn resolve(s: &Settings) -> Resolved {
    let theta = ae_detmath::to_radians(s.angle_deg as f64);
    let (sin, cos) = ae_detmath::sin_cos(theta);
    Resolved {
        zone_px: if s.focus_mode == FocusMode::Linear {
            s.focus_width * 0.5
        } else {
            s.focus_width
        },
        angle_sin: sin as f32,
        angle_cos: cos as f32,
        srt: clampf(s.anamorphic, 0.25, 4.0).sqrt(),
        bin_ratio: s.quality.bin_ratio(),
    }
}

/// `boost_gamma` in effect.rs.
fn boost_gamma(boost01: f32) -> f32 {
    1.0 + boost01 * 4.0
}

/// `compute_wnorm` in effect.rs: normalised tap-colour
/// weights, `wnorm[k][c]` = tap k's share of channel c.
fn compute_wnorm(tap_col: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut col = [[0.0f32; 3]; 3];
    let mut total = 0.0f32;
    for k in 0..3 {
        for c in 0..3 {
            col[k][c] = tap_col[k][c].max(0.0);
            total += col[k][c];
        }
    }
    if total < 1e-8 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let mut wnorm = [[0.0f32; 3]; 3];
    for c in 0..3 {
        let wc = col[0][c] + col[1][c] + col[2][c];
        if wc > 1e-8 {
            for k in 0..3 {
                wnorm[k][c] = col[k][c] / wc;
            }
        }
    }
    wnorm
}

/// `edge_weight` in effect.rs (the negative branch goes
/// through `ae_detmath::exp`, as the core's does).
fn edge_weight(edge: f32, rn: f32, rn2: f32) -> f32 {
    if edge >= 0.0 {
        1.0 - edge + edge * (0.15 + 0.85 * rn * rn2)
    } else {
        1.0 + edge - edge * ae_detmath::exp((-rn2 * 2.0) as f64) as f32
    }
}

/// `build_kernel` in effect.rs, transcribed: an elliptic
/// disc kernel of radii (rx, ry) into a px * py buffer, DC
/// at [0, 0] with circular shift. `None` for a degenerate
/// kernel (the core's `false`: the bin is the identity).
fn build_kernel(px: usize, py: usize, rx0: f32, ry0: f32, edge: f32) -> Option<Vec<f32>> {
    if rx0 < 0.5 && ry0 < 0.5 {
        return None;
    }
    let mut buf = vec![0.0f32; px * py];
    let rx = rx0.max(0.5);
    let ry = ry0.max(0.5);
    let irx = rx.ceil() as i32;
    let iry = ry.ceil() as i32;
    let aa_scale = rx.min(ry);
    let mut wsum = 0.0f64;
    for dy in -iry..=iry {
        for dx in -irx..=irx {
            let nx = dx as f32 / rx;
            let ny = dy as f32 / ry;
            let rn2 = nx * nx + ny * ny;
            if rn2 > 1.0 {
                continue;
            }
            let rn = rn2.sqrt();
            let aa = clampf((1.0 - rn) * aa_scale, 0.0, 1.0);
            let wgt = edge_weight(edge, rn, rn2) * aa;
            if wgt <= 0.0 {
                continue;
            }
            let bx = dx.rem_euclid(px as i32) as usize;
            let by = dy.rem_euclid(py as i32) as usize;
            buf[by * px + bx] += wgt;
            wsum += wgt as f64;
        }
    }
    if wsum <= 0.0 {
        return None;
    }
    let inv = (1.0 / wsum) as f32;
    for v in buf.iter_mut() {
        *v *= inv;
    }
    Some(buf)
}

/// `compute_bins` in effect.rs, transcribed: bin edge
/// radii, bins[0] = 0, bins[1] = 1, then geometric, the
/// last bin exactly `r_top`.
fn compute_bins(r_top: f32, bin_ratio: f32) -> Vec<f32> {
    let mut bins = vec![0.0f32];
    if r_top < 0.5 {
        return bins;
    }
    bins.push(1.0);
    while *bins.last().unwrap() < r_top {
        let back = *bins.last().unwrap();
        let next = back * bin_ratio;
        if next >= r_top * 0.9999 {
            if next / back < 1.05 && bins.len() >= 2 {
                *bins.last_mut().unwrap() = r_top;
            } else {
                bins.push(r_top);
            }
            break;
        }
        if next / back < 1.05 {
            bins.push(r_top);
            break;
        }
        bins.push(next);
    }
    bins
}

/// `focus_linear` in effect.rs.
#[allow(clippy::too_many_arguments)]
fn focus_linear(
    x: f32,
    y: f32,
    cx: f32,
    cy: f32,
    half_width: f32,
    feather: f32,
    sin: f32,
    cos: f32,
    invert: bool,
) -> f32 {
    let dx = x - cx;
    let dy = y - cy;
    let dist = (-sin * dx + cos * dy).abs();
    let f = if feather > 1e-6 { feather } else { 1e-6 };
    let amt = clampf((dist - half_width) / f, 0.0, 1.0);
    if invert {
        1.0 - amt
    } else {
        amt
    }
}

/// `focus_radial` in effect.rs.
fn focus_radial(x: f32, y: f32, cx: f32, cy: f32, radius: f32, feather: f32, invert: bool) -> f32 {
    let dx = x - cx;
    let dy = y - cy;
    let dist = (dx * dx + dy * dy).sqrt();
    let f = if feather > 1e-6 { feather } else { 1e-6 };
    let amt = clampf((dist - radius) / f, 0.0, 1.0);
    if invert {
        1.0 - amt
    } else {
        amt
    }
}

/// `build_focus_map` in effect.rs for the FFI's case: no
/// depth layer ever (Depth Map mode is gated to the CPU
/// before this runs, and would be all-zero anyway), the
/// buffer origin is (0, 0), so the centre is the settings'
/// focus centre unchanged.
fn build_focus_map(s: &Settings, r: &Resolved, w: usize, h: usize) -> Vec<f32> {
    let mut amount = vec![0.0f32; w * h];
    let (cx, cy) = s.focus_center;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            amount[i] = match s.focus_mode {
                FocusMode::Linear => focus_linear(
                    fx,
                    fy,
                    cx,
                    cy,
                    r.zone_px,
                    s.feather,
                    r.angle_sin,
                    r.angle_cos,
                    s.invert,
                ),
                FocusMode::Radial => focus_radial(fx, fy, cx, cy, r.zone_px, s.feather, s.invert),
                FocusMode::Uniform => {
                    if s.invert {
                        0.0
                    } else {
                        1.0
                    }
                }
                FocusMode::DepthMap => 0.0,
            };
        }
    }
    amount
}

/// One tap's bin bracket (`Bracket` in effect.rs):
/// interpolate between bins[k] (weight 1 - t) and
/// bins[k + 1] (weight t).
#[derive(Clone, Copy, Default)]
struct Bracket {
    k: i32,
    t: f32,
}

/// Everything the GPU pipeline needs that the core's
/// `fft_layered_blur` derives before its first transform:
/// the bins, the per-pixel brackets, the bin-usage flags
/// and the padded transform size (next powers of two at
/// or above the core's padded size — see the module
/// docs).
struct Prep {
    bins: Vec<f32>,
    /// Per bin: `false` when the bin's kernel is
    /// degenerate and the bin is the identity (bin 0
    /// always is).
    bin_identity: Vec<bool>,
    /// `bin_used[k * 4 + c]`: source channel c needs bin k.
    bin_used: Vec<bool>,
    /// Bins at least one pixel's bracket touches (bin 0
    /// always).
    bin_needed: Vec<bool>,
    kbuf: Vec<[u32; 4]>,
    tbuf: Vec<[f32; 4]>,
    pad_x: usize,
    pad_y: usize,
    px: usize,
    py: usize,
    gamma: f32,
    pivot: f32,
    boosted: bool,
    wnorm: [[f32; 3]; 3],
}

/// Derive the prep, mirroring `fft_layered_blur`'s setup
/// pass by pass. Returns `None` when the frame is
/// everywhere sharp or the top radius quantises to the
/// identity bin alone — both are exact, free CPU cases,
/// so the engine declines and the caller falls back.
fn prepare(s: &Settings, r: &Resolved, amount: &[f32], w: usize, h: usize) -> Option<Prep> {
    let n = w * h;
    let gamma = boost_gamma(clampf(s.hi_boost, 0.0, 1.0));
    let core_bin_ratio = r.bin_ratio;
    let bin_ratio = if core_bin_ratio > 1.01 {
        core_bin_ratio
    } else {
        1.4
    };
    let d = s.dispersion;
    let wnorm = compute_wnorm(&s.disperse_colors);

    // tap_affects[j][c]: tap j contributes to channel c.
    let mut tap_affects = [[false; 3]; 3];
    for j in 0..3 {
        for c in 0..3 {
            tap_affects[j][c] = wnorm[j][c] > 0.0;
        }
    }

    // Per-tap top radii and the overall top radius. The
    // core scans every pixel; each per-tap radius is
    // monotone in the pixel's amount (max_radius > 0
    // here), so the scan's result is this closed form in
    // the maximum amount — cross-checked against a
    // literal transcription of the scan in the tests.
    let max_amount = amount.iter().fold(0.0f32, |a, &v| a.max(v.max(0.0)));
    if max_amount <= 0.0 || s.max_radius <= 0.0 {
        return None;
    }
    let rg_top = max_amount * s.max_radius;
    let r_top_tap = [
        (rg_top * (1.0 - d)).max(0.0),
        rg_top,
        (rg_top * (1.0 + d)).max(0.0),
    ];
    let r_top = r_top_tap[0].max(r_top_tap[1]).max(r_top_tap[2]);

    let bins = compute_bins(r_top, bin_ratio);
    let kb = bins.len();
    if kb <= 1 {
        return None;
    }

    // Brackets per pixel (taps 0 inner, 1 mid, 2 outer,
    // 3 alpha) and the bin-usage flags, transcribed from
    // the core's sequential pass.
    let mut brackets: Vec<[Bracket; 4]> = vec![[Bracket::default(); 4]; n];
    let mut bin_needed = vec![false; kb];
    let mut tap_used_bin = vec![false; 4 * kb];
    bin_needed[0] = true;
    {
        let bracket_tap = |j: usize,
                           r: f32,
                           brackets: &mut [Bracket; 4],
                           bin_needed: &mut [bool],
                           tap_used_bin: &mut [bool]| {
            if kb <= 1 || r <= 0.0 {
                brackets[j] = Bracket { k: 0, t: 0.0 };
                return;
            }
            if r >= bins[kb - 1] {
                brackets[j] = Bracket {
                    k: kb as i32 - 2,
                    t: 1.0,
                };
                bin_needed[kb - 2] = true;
                bin_needed[kb - 1] = true;
                tap_used_bin[j * kb + kb - 2] = true;
                tap_used_bin[j * kb + kb - 1] = true;
                return;
            }
            let mut lo = 0usize;
            for k in 0..kb - 1 {
                if r >= bins[k] && r <= bins[k + 1] {
                    lo = k;
                    break;
                }
            }
            let span = bins[lo + 1] - bins[lo];
            let t = if span > 1e-12 {
                (r - bins[lo]) / span
            } else {
                0.0
            };
            brackets[j] = Bracket { k: lo as i32, t };
            bin_needed[lo] = true;
            bin_needed[lo + 1] = true;
            tap_used_bin[j * kb + lo] = true;
            tap_used_bin[j * kb + lo + 1] = true;
        };
        for i in 0..n {
            let rg = amount[i].max(0.0) * s.max_radius;
            let mut bk = brackets[i];
            bracket_tap(
                0,
                (rg * (1.0 - d)).max(0.0),
                &mut bk,
                &mut bin_needed,
                &mut tap_used_bin,
            );
            bracket_tap(1, rg, &mut bk, &mut bin_needed, &mut tap_used_bin);
            bracket_tap(
                2,
                (rg * (1.0 + d)).max(0.0),
                &mut bk,
                &mut bin_needed,
                &mut tap_used_bin,
            );
            bracket_tap(3, rg, &mut bk, &mut bin_needed, &mut tap_used_bin);
            brackets[i] = bk;
        }
    }

    // bin_used_by_srcch[k * 4 + c]: source channel c
    // needs bin k (the core's derivation, transcribed).
    let mut bin_used = vec![false; kb * 4];
    for c in 0..4 {
        bin_used[c] = true; // bin 0 (identity) always
    }
    for k in 0..kb {
        for c in 0..3 {
            for j in 0..3 {
                if tap_affects[j][c] && tap_used_bin[j * kb + k] {
                    bin_used[k * 4 + c] = true;
                }
            }
        }
        if tap_used_bin[3 * kb + k] {
            bin_used[k * 4 + 3] = true;
        }
    }

    // Padded FFT size (worst-case elliptic padding, the
    // core's rule), then the GPU's transform size: the
    // next power of two at or above the core's padded
    // extent (the core rounds further up to a 5-smooth
    // size; either way the padding exceeds the kernel
    // support, so the cropped convolution is the same).
    let pad_x = if r_top > 0.0 {
        (r_top / r.srt).ceil() as usize + 1
    } else {
        0
    };
    let pad_y = if r_top > 0.0 {
        (r_top * r.srt).ceil() as usize + 1
    } else {
        0
    };
    let px = (w + 2 * pad_x).next_power_of_two();
    let py = (h + 2 * pad_y).next_power_of_two();

    // Per-bin identity flags: bin 0 always; a bin whose
    // kernel is degenerate is the identity too (the
    // core's `identity` local). The kernels themselves
    // are built later, per bin, only when needed.
    let mut bin_identity = vec![false; kb];
    bin_identity[0] = true;
    for (k, flag) in bin_identity.iter_mut().enumerate().skip(1) {
        if !bin_needed[k] {
            continue;
        }
        *flag = build_kernel(px, py, bins[k] / r.srt, bins[k] * r.srt, s.bokeh_edge).is_none();
    }

    let mut kbuf = vec![[0u32; 4]; n];
    let mut tbuf = vec![[0.0f32; 4]; n];
    for (i, bk) in brackets.iter().enumerate() {
        for j in 0..4 {
            kbuf[i][j] = bk[j].k as u32;
            tbuf[i][j] = bk[j].t;
        }
    }

    Some(Prep {
        bins,
        bin_identity,
        bin_used,
        bin_needed,
        kbuf,
        tbuf,
        pad_x,
        pad_y,
        px,
        py,
        gamma,
        pivot: s.hi_thresh.max(0.05),
        boosted: gamma > 1.0001,
        wnorm,
    })
}

// ---------------------------------------------------------------------
// The engine.
// ---------------------------------------------------------------------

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
    /// device can be obtained. Never panics. (The wgpu
    /// build itself is Vulkan-only — see this crate's
    /// Cargo.toml — so `Backends::PRIMARY` resolves to
    /// Vulkan on every target.)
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
            label: Some("coolblur"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok()?;
        device.set_device_lost_callback(|reason, msg| {
            eprintln!("coolblur gpu: device lost ({reason:?}): {msg}");
            POISONED.store(true, Ordering::SeqCst);
        });
        device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
            eprintln!("coolblur gpu: uncaptured error: {e}");
            POISONED.store(true, Ordering::SeqCst);
        }));

        let mut pipelines = std::collections::HashMap::new();
        let shaders: [(&'static str, &str, &[bool]); 8] = [
            // (name, source, storage-binding read-only
            // flags; the uniform is appended after the
            // listed bindings)
            ("prestage", PRESTAGE, &[true, false, false]),
            ("pad", PAD, &[true, true, false]),
            ("real2cplx", REAL2CPLX, &[true, false]),
            ("bitrev", BITREV, &[true, false]),
            ("butterfly", BUTTERFLY, &[false]),
            ("multiply", MULTIPLY, &[true, true, false]),
            (
                "accumulate",
                ACCUMULATE,
                &[true, true, true, true, true, false],
            ),
            ("poststage", POSTSTAGE, &[true, true, true, true, false]),
        ];
        for (name, src, flags) in shaders {
            let full = format!("{COMMON}\n{src}");
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(full.into()),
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
    /// `effect::render` for the configurations
    /// [`eligible`] admits (no depth layer, as the FFI
    /// always renders). Returns None on any GPU-side
    /// failure — poisoned device, buffers beyond the
    /// device limits, readback failure — and for the
    /// configurations the CPU serves exactly (an
    /// everywhere-sharp focus map, an identity-only bin
    /// set); the caller falls back to the CPU in all of
    /// these cases.
    pub fn render(&self, settings: Settings, input: &Image) -> Option<Image> {
        if poisoned() {
            return None;
        }
        let (w, h) = (input.width, input.height);
        let n = w.checked_mul(h)?;
        let resolved = resolve(&settings);
        let amount = build_focus_map(&settings, &resolved, w, h);
        let prep = prepare(&settings, &resolved, &amount, w, h)?;
        let (px, py) = (prep.px, prep.py);
        let plane = (px as u64).checked_mul(py as u64)?;
        let plane_cplx_bytes = plane.checked_mul(8)?;
        let vec4_bytes = (n as u64).checked_mul(16)?;
        let limits = self.device.limits();
        if plane_cplx_bytes > limits.max_storage_buffer_binding_size as u64
            || plane_cplx_bytes > limits.max_buffer_size
            || vec4_bytes > limits.max_storage_buffer_binding_size as u64
            || plane > limits.max_compute_workgroups_per_dimension as u64 * 256
        {
            return None;
        }
        let pixels = self.run(&settings, &resolved, &prep, input)?;
        if poisoned() {
            return None;
        }
        Some(Image::new(w, h, pixels))
    }

    fn run(
        &self,
        settings: &Settings,
        resolved: &Resolved,
        prep: &Prep,
        input: &Image,
    ) -> Option<Vec<[f32; 4]>> {
        let (w, h) = (input.width, input.height);
        let n = w * h;
        let (px, py) = (prep.px, prep.py);
        let plane_bytes = (px * py * 8) as u64;
        let f32_bytes = (n * 4) as u64;
        let vec4_bytes = (n * 16) as u64;

        let input_buf = self.buf(&input.pixels);
        let srcbuf = self.buf_empty(vec4_bytes);
        let bsrcbuf = self.buf_empty(vec4_bytes);
        let scratch = self.buf_empty(plane_bytes);
        let prod = self.buf_empty(plane_bytes);
        let kern_spec = self.buf_empty(plane_bytes);
        let kbuf = self.buf(&prep.kbuf);
        let tbuf = self.buf(&prep.tbuf);
        let out_ch: [wgpu::Buffer; 4] = [
            self.buf_empty(f32_bytes),
            self.buf_empty(f32_bytes),
            self.buf_empty(f32_bytes),
            self.buf_empty(f32_bytes),
        ];
        let out_buf = self.buf_empty(vec4_bytes);

        let mut enc = self.device.create_command_encoder(&Default::default());

        // Pre-stage: premultiply, Linear Light, boost.
        let pre = PreParams {
            w: w as u32,
            h: h as u32,
            linear: settings.linear_light as u32,
            boosted: prep.boosted as u32,
            gamma: prep.gamma,
            pivot: prep.pivot,
            _p0: 0,
            _p1: 0,
        };
        let u = self.uniform(&pre);
        self.pass(
            &mut enc,
            "prestage",
            &[&input_buf, &srcbuf, &bsrcbuf],
            &u,
            n as u32,
        );

        // Forward transforms: RGB from the boosted image,
        // alpha from the un-boosted source (the core's
        // channel sources).
        let mut specs: Vec<wgpu::Buffer> = Vec::with_capacity(4);
        for c in 0..4u32 {
            let spec = self.buf_empty(plane_bytes);
            let pad = PadParams {
                w: w as u32,
                h: h as u32,
                px: px as u32,
                py: py as u32,
                pad_x: prep.pad_x as u32,
                pad_y: prep.pad_y as u32,
                channel: c,
                from_bsrc: (c < 3) as u32,
                edge_repeat: settings.edge_repeat as u32,
                _p: 0,
            };
            let u = self.uniform(&pad);
            self.pass(
                &mut enc,
                "pad",
                &[&srcbuf, &bsrcbuf, &spec],
                &u,
                (px * py) as u32,
            );
            self.fft2(&mut enc, &spec, &scratch, px, py, false);
            specs.push(spec);
        }

        // Bins ascending, channels per bin (the core's
        // accumulation order).
        let kb = prep.bins.len();
        for k in 0..kb {
            if !prep.bin_needed[k] {
                continue;
            }
            let identity = prep.bin_identity[k];
            if !identity {
                let kern = build_kernel(
                    px,
                    py,
                    prep.bins[k] / resolved.srt,
                    prep.bins[k] * resolved.srt,
                    settings.bokeh_edge,
                )?;
                let kern_buf = self.buf(&kern);
                let u = self.uniform(&CountParams {
                    count: (px * py) as u32,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                });
                self.pass(
                    &mut enc,
                    "real2cplx",
                    &[&kern_buf, &kern_spec],
                    &u,
                    (px * py) as u32,
                );
                self.fft2(&mut enc, &kern_spec, &scratch, px, py, false);
            }
            for c in 0..4usize {
                if !prep.bin_used[k * 4 + c] {
                    continue;
                }
                // The alpha channel accumulates its single
                // tap at weight 1 and never reads the colour
                // weights (wnorm has no column for it).
                let (w0, w1, w2) = if c < 3 {
                    (prep.wnorm[0][c], prep.wnorm[1][c], prep.wnorm[2][c])
                } else {
                    (0.0, 0.0, 0.0)
                };
                let acc = AccParams {
                    w: w as u32,
                    h: h as u32,
                    px: px as u32,
                    pad_x: prep.pad_x as u32,
                    pad_y: prep.pad_y as u32,
                    bin_k: k as u32,
                    channel: c as u32,
                    identity: identity as u32,
                    scale: 1.0 / (px * py) as f32,
                    w0,
                    w1,
                    w2,
                };
                let u = self.uniform(&acc);
                if identity {
                    self.pass(
                        &mut enc,
                        "accumulate",
                        &[&specs[c], &srcbuf, &bsrcbuf, &kbuf, &tbuf, &out_ch[c]],
                        &u,
                        n as u32,
                    );
                } else {
                    let mu = self.uniform(&CountParams {
                        count: (px * py) as u32,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    });
                    self.pass(
                        &mut enc,
                        "multiply",
                        &[&specs[c], &kern_spec, &prod],
                        &mu,
                        (px * py) as u32,
                    );
                    self.fft2(&mut enc, &prod, &scratch, px, py, true);
                    self.pass(
                        &mut enc,
                        "accumulate",
                        &[&prod, &srcbuf, &bsrcbuf, &kbuf, &tbuf, &out_ch[c]],
                        &u,
                        n as u32,
                    );
                }
            }
        }

        // Post-stage: un-boost, inverse Linear Light,
        // un-premultiply.
        let post = PostParams {
            w: w as u32,
            h: h as u32,
            linear: settings.linear_light as u32,
            boosted: prep.boosted as u32,
            gamma: prep.gamma,
            pivot: prep.pivot,
            _p0: 0,
            _p1: 0,
        };
        let u = self.uniform(&post);
        self.pass(
            &mut enc,
            "poststage",
            &[&out_ch[0], &out_ch[1], &out_ch[2], &out_ch[3], &out_buf],
            &u,
            n as u32,
        );

        self.queue.submit([enc.finish()]);
        self.wait()?;
        self.readback::<[f32; 4]>(&out_buf, n)
    }

    /// One 2-D FFT over a px * py complex plane (row-major),
    /// in `buf` on entry and on exit, `scratch` as the
    /// ping-pong partner. Forward is the core's convention
    /// (`X[k] = sum_j x[j] exp(-2 pi i j k / n)` per axis);
    /// the inverse uses the conjugate sign and is
    /// unnormalised (the caller applies 1 / (px * py), as
    /// the core's `Fft2::inverse` does). Radix-2 with a
    /// bit-reversal pass per axis; a length-1 axis is the
    /// identity (the bit-reversal pass degrades to a copy).
    fn fft2(
        &self,
        enc: &mut wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        scratch: &wgpu::Buffer,
        px: usize,
        py: usize,
        inverse: bool,
    ) {
        let sign = if inverse { 1.0f32 } else { -1.0f32 };
        let total = (px * py) as u32;
        // Rows (transform length px, transforms start every
        // px elements, stride 1): bit-reverse into scratch,
        // butterflies in scratch.
        let u = self.uniform(&BitrevParams {
            px: px as u32,
            py: py as u32,
            axis: 0,
            log2n: px.trailing_zeros(),
        });
        self.pass(enc, "bitrev", &[buf, scratch], &u, total);
        let mut len = 2usize;
        while len <= px {
            let u = self.uniform(&FlyParams {
                butterflies: total / 2,
                n: px as u32,
                base_step: px as u32,
                stride: 1,
                half_len: (len / 2) as u32,
                len: len as u32,
                sign,
                _p: 0,
            });
            self.pass(enc, "butterfly", &[scratch], &u, total / 2);
            len *= 2;
        }
        // Columns (transform length py, transforms start
        // every element, stride px): bit-reverse back into
        // buf, butterflies in buf.
        let u = self.uniform(&BitrevParams {
            px: px as u32,
            py: py as u32,
            axis: 1,
            log2n: py.trailing_zeros(),
        });
        self.pass(enc, "bitrev", &[scratch, buf], &u, total);
        let mut len = 2usize;
        while len <= py {
            let u = self.uniform(&FlyParams {
                butterflies: total / 2,
                n: py as u32,
                base_step: 1,
                stride: px as u32,
                half_len: (len / 2) as u32,
                len: len as u32,
                sign,
                _p: 0,
            });
            self.pass(enc, "butterfly", &[buf], &u, total / 2);
            len *= 2;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PreParams {
    w: u32,
    h: u32,
    linear: u32,
    boosted: u32,
    gamma: f32,
    pivot: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostParams {
    w: u32,
    h: u32,
    linear: u32,
    boosted: u32,
    gamma: f32,
    pivot: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PadParams {
    w: u32,
    h: u32,
    px: u32,
    py: u32,
    pad_x: u32,
    pad_y: u32,
    channel: u32,
    from_bsrc: u32,
    edge_repeat: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CountParams {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BitrevParams {
    px: u32,
    py: u32,
    axis: u32,
    log2n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlyParams {
    butterflies: u32,
    n: u32,
    base_step: u32,
    stride: u32,
    half_len: u32,
    len: u32,
    sign: f32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AccParams {
    w: u32,
    h: u32,
    px: u32,
    pad_x: u32,
    pad_y: u32,
    bin_k: u32,
    channel: u32,
    identity: u32,
    scale: f32,
    w0: f32,
    w1: f32,
    w2: f32,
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

    fn uniform<T: Pod>(&self, p: &T) -> wgpu::Buffer {
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: std::mem::size_of::<T>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&b, 0, bytemuck::bytes_of(p));
        b
    }

    /// Encode one compute pass: `buffers` in binding
    /// order, the uniform appended last; `threads` is the
    /// invocation count (the shaders bounds-check).
    fn pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        name: &str,
        buffers: &[&wgpu::Buffer],
        uniform: &wgpu::Buffer,
        threads: u32,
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
        cp.dispatch_workgroups(threads.div_ceil(256), 1, 1);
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
}

// ---------------------------------------------------------------------
// Shaders. The transcendentals (sRGB pair, boost pow) are
// the GPU's built-ins where the core uses ae_detmath's
// f64 ones — one of the two accepted precision
// differences (the other is the f32 FFT).
// ---------------------------------------------------------------------

const COMMON: &str = r#"
fn foz(v: f32) -> f32 {
    // finite_or_zero: NaN and the infinities have an
    // all-ones exponent.
    if ((bitcast<u32>(v) & 0x7fffffffu) >= 0x7f800000u) { return 0.0; }
    return v;
}
fn sanitize01(v: f32) -> f32 {
    // The core's sanitize(v, 0, 1, 0).
    return clamp(foz(v), 0.0, 1.0);
}
fn srgb_to_linear(v: f32) -> f32 {
    if (v <= 0.04045) { return v / 12.92; }
    return pow((v + 0.055) / 1.055, 2.4);
}
fn linear_to_srgb(l: f32) -> f32 {
    if (l <= 0.0031308) { return 12.92 * l; }
    return 1.055 * pow(l, 1.0 / 2.4) - 0.055;
}
fn apply_boost(v: f32, gamma: f32, pivot: f32) -> f32 {
    return pivot * pow(max(v, 0.0) / pivot, gamma);
}
fn unapply_boost(v: f32, gamma: f32, pivot: f32) -> f32 {
    return pivot * pow(max(v, 0.0) / pivot, 1.0 / gamma);
}
"#;

const PRESTAGE: &str = r#"
struct PreParams { w: u32, h: u32, linear: u32, boosted: u32, gamma: f32, pivot: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> inp: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bsrc: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> P: PreParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    let p = inp[i];
    let a = sanitize01(p.w);
    var px = vec4<f32>(foz(p.x) * a, foz(p.y) * a, foz(p.z) * a, a);
    if (P.linear != 0u) {
        if (px.w > 1e-6) {
            let inv = 1.0 / px.w;
            px = vec4<f32>(
                srgb_to_linear(px.x * inv) * px.w,
                srgb_to_linear(px.y * inv) * px.w,
                srgb_to_linear(px.z * inv) * px.w,
                px.w);
        } else {
            px = vec4<f32>(0.0, 0.0, 0.0, px.w);
        }
    }
    src[i] = px;
    var b = px;
    if (P.boosted != 0u) {
        b = vec4<f32>(
            apply_boost(px.x, P.gamma, P.pivot),
            apply_boost(px.y, P.gamma, P.pivot),
            apply_boost(px.z, P.gamma, P.pivot),
            px.w);
    }
    bsrc[i] = b;
}
"#;

const PAD: &str = r#"
struct PadParams { w: u32, h: u32, px: u32, py: u32, pad_x: u32, pad_y: u32, channel: u32, from_bsrc: u32, edge_repeat: u32, p: u32 };
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> bsrc: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outp: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> P: PadParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    if (idx >= P.px * P.py) { return; }
    let x = idx % P.px;
    let y = idx / P.px;
    var sx = i32(x) - i32(P.pad_x);
    var sy = i32(y) - i32(P.pad_y);
    var val = 0.0;
    var inside = true;
    if (P.edge_repeat != 0u) {
        sx = clamp(sx, 0, i32(P.w) - 1);
        sy = clamp(sy, 0, i32(P.h) - 1);
    } else if (sx < 0 || sx >= i32(P.w) || sy < 0 || sy >= i32(P.h)) {
        inside = false;
    }
    if (inside) {
        let si = u32(sy) * P.w + u32(sx);
        var s: vec4<f32>;
        if (P.from_bsrc != 0u) { s = bsrc[si]; } else { s = src[si]; }
        val = s[P.channel];
    }
    outp[idx] = vec2<f32>(val, 0.0);
}
"#;

const REAL2CPLX: &str = r#"
struct CountParams { count: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> P: CountParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.count) { return; }
    outp[i] = vec2<f32>(inp[i], 0.0);
}
"#;

const BITREV: &str = r#"
struct BitrevParams { px: u32, py: u32, axis: u32, log2n: u32 };
@group(0) @binding(0) var<storage, read> inp: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> outp: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> P: BitrevParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    if (idx >= P.px * P.py) { return; }
    var out_idx = idx;
    if (P.log2n > 0u) {
        let x = idx % P.px;
        let y = idx / P.px;
        if (P.axis == 0u) {
            out_idx = y * P.px + (reverseBits(x) >> (32u - P.log2n));
        } else {
            out_idx = (reverseBits(y) >> (32u - P.log2n)) * P.px + x;
        }
    }
    outp[out_idx] = inp[idx];
}
"#;

const BUTTERFLY: &str = r#"
struct FlyParams { butterflies: u32, n: u32, base_step: u32, stride: u32, half_len: u32, len: u32, sign: f32, p: u32 };
@group(0) @binding(0) var<storage, read_write> buf: array<vec2<f32>>;
@group(0) @binding(1) var<uniform> P: FlyParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = g.x;
    if (idx >= P.butterflies) { return; }
    let half_n = P.n / 2u;
    let m = idx / half_n;
    let t = idx % half_n;
    let k = t % P.half_len;
    let pos = (t / P.half_len) * P.len + k;
    let i1 = m * P.base_step + pos * P.stride;
    let i2 = i1 + P.half_len * P.stride;
    let ang = 6.283185307179586 * f32(k) / f32(P.len);
    let wgt = vec2<f32>(cos(ang), P.sign * sin(ang));
    let a = buf[i1];
    let b0 = buf[i2];
    let b = vec2<f32>(b0.x * wgt.x - b0.y * wgt.y, b0.x * wgt.y + b0.y * wgt.x);
    buf[i1] = a + b;
    buf[i2] = a - b;
}
"#;

const MULTIPLY: &str = r#"
struct CountParams { count: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> a: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> outp: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> P: CountParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.count) { return; }
    let x = a[i];
    let y = b[i];
    outp[i] = vec2<f32>(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}
"#;

const ACCUMULATE: &str = r#"
struct AccParams { w: u32, h: u32, px: u32, pad_x: u32, pad_y: u32, bin_k: u32, channel: u32, identity: u32, scale: f32, w0: f32, w1: f32, w2: f32 };
@group(0) @binding(0) var<storage, read> layer: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bsrc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> kbuf: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> tbuf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> dst: array<f32>;
@group(0) @binding(6) var<uniform> P: AccParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    var val = 0.0;
    if (P.identity != 0u) {
        if (P.channel == 3u) { val = src[i].w; } else { val = bsrc[i][P.channel]; }
    } else {
        let x = i % P.w;
        let y = i / P.w;
        val = layer[(y + P.pad_y) * P.px + (x + P.pad_x)].x * P.scale;
    }
    var acc = dst[i];
    let ks = kbuf[i];
    let ts = tbuf[i];
    if (P.channel == 3u) {
        if (ks.w == P.bin_k) { acc += (1.0 - ts.w) * val; }
        if (P.bin_k > 0u && ks.w == P.bin_k - 1u) { acc += ts.w * val; }
    } else {
        let ws = array<f32, 3>(P.w0, P.w1, P.w2);
        for (var j = 0u; j < 3u; j++) {
            let wgt = ws[j];
            if (wgt == 0.0) { continue; }
            if (ks[j] == P.bin_k) { acc += (1.0 - ts[j]) * wgt * val; }
            if (P.bin_k > 0u && ks[j] == P.bin_k - 1u) { acc += ts[j] * wgt * val; }
        }
    }
    dst[i] = acc;
}
"#;

const POSTSTAGE: &str = r#"
struct PostParams { w: u32, h: u32, linear: u32, boosted: u32, gamma: f32, pivot: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> ch0: array<f32>;
@group(0) @binding(1) var<storage, read> ch1: array<f32>;
@group(0) @binding(2) var<storage, read> ch2: array<f32>;
@group(0) @binding(3) var<storage, read> ch3: array<f32>;
@group(0) @binding(4) var<storage, read_write> outp: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> P: PostParams;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    var r = ch0[i];
    var gg = ch1[i];
    var b = ch2[i];
    let a = ch3[i];
    if (P.boosted != 0u) {
        r = unapply_boost(r, P.gamma, P.pivot);
        gg = unapply_boost(gg, P.gamma, P.pivot);
        b = unapply_boost(b, P.gamma, P.pivot);
    }
    if (P.linear != 0u) {
        if (a > 1e-6) {
            let inv = 1.0 / a;
            r = linear_to_srgb(r * inv) * a;
            gg = linear_to_srgb(gg * inv) * a;
            b = linear_to_srgb(b * inv) * a;
        } else {
            r = 0.0;
            gg = 0.0;
            b = 0.0;
        }
    }
    let a2 = clamp(foz(a), 0.0, 1.0);
    var res: vec4<f32>;
    if (a2 == 1.0) {
        res = vec4<f32>(foz(r), foz(gg), foz(b), 1.0);
    } else if (a2 <= 1e-6) {
        res = vec4<f32>(0.0, 0.0, 0.0, a2);
    } else {
        res = vec4<f32>(foz(r) / a2, foz(gg) / a2, foz(b) / a2, a2);
    }
    outp[i] = res;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect;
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

    fn fixture_full(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// The settings the FFI delivers for an untouched
    /// effect at the fixture size: the core defaults with
    /// the Focus Center materialised at the frame centre
    /// (the conversion `lib.rs`'s own tests pin at 1080p).
    fn host_defaults(w: usize, h: usize) -> Settings {
        Settings {
            focus_center: (w as f32 * 0.5, h as f32 * 0.5),
            ..Settings::default()
        }
    }

    /// The parity TOML's cranked case (`uniform_fft_r60`):
    /// Uniform focus at Max Radius 60 — the largest-radius,
    /// heaviest-FFT case in the TOML.
    fn cranked(w: usize, h: usize) -> Settings {
        Settings {
            focus_mode: FocusMode::Uniform,
            max_radius: 60.0,
            ..host_defaults(w, h)
        }
    }

    fn compare(case: &str, gpu: &Image, cpu: &Image) -> (f64, f64) {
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
        let psnr = if rmse > 0.0 {
            20.0 * (1.0f64 / rmse).log10()
        } else {
            f64::INFINITY
        };
        eprintln!(
            "{case}: max |Δ| = {max_abs:.3e} of full scale ({:.4} LSB), RMSE = {rmse:.3e}, \
             PSNR = {psnr:.1} dB",
            max_abs * 255.0
        );
        (max_abs, rmse)
    }

    /// GPU vs CPU tolerance on the FFI fixture size: the
    /// defaults on both parity images and the cranked case
    /// on test01, compared in straight space over all four
    /// channels. The acceptance bound is the user's
    /// (2026-11-28): max |Δ| ≤ 1 % of full scale. On a
    /// machine with no GPU adapter at all the test skips
    /// cleanly; a software adapter (llvmpipe) is enough to
    /// run it.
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
            ("test01_1920x1080.png", host_defaults(480, 270)),
            ("test02_1920x1080.png", host_defaults(480, 270)),
            ("test01_1920x1080.png", cranked(480, 270)),
        ];
        for (idx, (name, settings)) in cases.iter().enumerate() {
            let img = fixture_small(name);
            let cpu = effect::render(settings, &img);
            let gpu = engine
                .render(*settings, &img)
                .expect("GPU render failed although an adapter is available");
            let (max_abs, _) = compare(&format!("fixture case {idx} ({name})"), &gpu, &cpu);
            assert!(
                max_abs <= 0.01,
                "case {idx}: max |Δ| {max_abs} exceeds 1% of full scale"
            );
        }
    }

    /// The 1080p acceptance measurement (the protocol's
    /// defaults + cranked cases on both parity images,
    /// engine vs the CPU core — the FFI's output equals
    /// the core's bit-for-bit on the CPU path, as
    /// `lib.rs`'s fixture test pins). Ignored by default:
    /// on a software adapter a 1080p FFT pipeline takes
    /// minutes, and llvmpipe timing is meaningless anyway;
    /// run with `--ignored` to reproduce the figures in
    /// this crate's README.
    #[test]
    #[ignore]
    fn gpu_matches_cpu_within_one_percent_at_1080p() {
        let Some(engine) = GpuEngine::new() else {
            eprintln!("no GPU adapter in this environment; skipping GPU tolerance test");
            return;
        };
        eprintln!(
            "gpu 1080p adapter: {} ({:?})",
            engine.adapter_name, engine.adapter_type
        );
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture_full(name);
            for (label, settings) in [
                ("default", host_defaults(1920, 1080)),
                ("uniform_fft_r60", cranked(1920, 1080)),
            ] {
                let cpu = effect::render(&settings, &img);
                let gpu = engine
                    .render(settings, &img)
                    .expect("GPU render failed although an adapter is available");
                let (max_abs, _) = compare(&format!("1080p {label} ({name})"), &gpu, &cpu);
                assert!(
                    max_abs <= 0.01,
                    "{label} ({name}): max |Δ| {max_abs} exceeds 1% of full scale"
                );
            }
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
        let settings = host_defaults(480, 270);
        let via_dispatch = render(settings, &img);
        let cpu = effect::render(&settings, &img);
        assert_eq!(via_dispatch.pixels, cpu.pixels);
    }

    /// `prepare`'s closed form for the per-tap top radii
    /// (in the maximum amount) must reproduce the core's
    /// literal per-pixel scan — and therefore the same
    /// bins — for any amount map and dispersion.
    #[test]
    fn closed_form_bins_match_the_literal_scan() {
        // A deterministic pseudo-random amount map.
        let (w, h) = (64, 48);
        let mut state = 0x1234_5678u32;
        let mut amount = vec![0.0f32; w * h];
        for v in amount.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (state >> 8) as f32 / (1 << 24) as f32;
        }
        amount[0] = 1.0; // a fully-blurred pixel exists
        for dispersion in [-2.4f32, -0.24, 0.0, 0.075, 1.5, 3.0] {
            for max_radius in [8.0f32, 20.0, 60.0, 100.0] {
                let s = Settings {
                    dispersion,
                    max_radius,
                    ..Settings::default()
                };
                let r = resolve(&s);
                let prep = prepare(&s, &r, &amount, w, h).expect("prep");
                // The core's scan, transcribed literally.
                let d = dispersion;
                let mut r_top_tap = [0.0f32; 3];
                for &a in &amount {
                    let rg = a.max(0.0) * max_radius;
                    r_top_tap[0] = r_top_tap[0].max((rg * (1.0 - d)).max(0.0));
                    r_top_tap[1] = r_top_tap[1].max(rg);
                    r_top_tap[2] = r_top_tap[2].max((rg * (1.0 + d)).max(0.0));
                }
                let r_top = r_top_tap[0].max(r_top_tap[1]).max(r_top_tap[2]);
                let bin_ratio = if r.bin_ratio > 1.01 { r.bin_ratio } else { 1.4 };
                let want = compute_bins(r_top, bin_ratio);
                assert_eq!(
                    prep.bins, want,
                    "bins differ at dispersion {dispersion}, max_radius {max_radius}"
                );
            }
        }
    }
}
