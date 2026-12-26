//! Sa_fieldline core: the picture is combed along its own
//! contours. A direction field is built from the image's
//! edges (multi-scale gradient normals, spread over a
//! radius, normalised by whole-frame RMS statistics so the
//! field survives sparse material like text), then every
//! pixel walks BACKWARD along the field and re-samples the
//! picture — a flow displacement whose reach is gated by
//! how coherent and edge-like the local field is. On top
//! of that sit three optional passes driven by the same
//! field: a silhouette stretch (colour is picked up where
//! the edge strength is higher and propagated downhill,
//! gated by a confidence priority), a flow glow (a
//! highlight LIC along the field, screen-blended), and an
//! LIC line drawing (flow-aligned value noise integrated
//! along the field).
//!
//! Port of the author's own `Sa_FieldLine` (a YMM4 effect:
//! C# + Direct2D/HLSL). Unlike most tracks there is no C++
//! original and no test_math.cpp; the normative sources,
//! in order, are the shipped pipeline — `FieldLineProcessor.cs`
//! (constant computation, pass order, gating), the HLSL
//! shaders (per-pixel math), and `prototype/gpu_sim.py`
//! (the same pipeline as a NumPy reference). Where the
//! prototype and the shipped shaders disagree, the
//! shaders/processor win; every such patch is listed in
//! the track README. The verification standard is
//! therefore reference behaviour + property tests + look,
//! not bit-exactness against the YMM4 binary: the
//! original's statistics run through texture encodings
//! (its RMS values are computed on quantised intermediates)
//! that this port replaces with direct f64 statistics.
//!
//! Host-contract decisions, following the sibling ports:
//!
//! - The field depends on WHOLE-FRAME statistics (three
//!   global RMS values and a global mean), so SmartPreRender
//!   checks out the whole layer (margin = width + height)
//!   and `render_rect` runs the pipeline on the whole
//!   input and crops — a partial render is the crop of the
//!   full render bit for bit.
//! - No parameter is downsample-scaled inside the core:
//!   the host layer (lib.rs) scales the pixel lengths by
//!   the downsample factor, and everything the core sees
//!   is in buffer pixels — the original has no such
//!   concept (its graph is built per frame at frame size).
//! - The kit's images are STRAIGHT RGBA; the original
//!   works on premultiplied colour throughout (its luma is
//!   explicitly the premultiplied luma). The core decodes
//!   to premultiplied f64 at entry and encodes back at
//!   exit, exactly as Track 67 does.
//! - All field textures are read by bilinear point
//!   sampling at the half-resolution position
//!   `(p + 0.5) / 2 - 0.5` (the alignment the original's
//!   Scale(0.5) chain implies), never by materialising an
//!   upsampled copy.
//! - The value-noise hash is evaluated in f32, matching
//!   the original's float hash arithmetic bit for bit;
//!   the noise is continuous in its inputs, so the f64
//!   walk positions around it cost nothing measurable.
//! - Frames smaller than 4 px in either dimension pass
//!   through untouched (the original's own bypass).

use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::{for_each_row_chunk, for_each_row_range, new_rows};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// Constants (FieldLineProcessor.cs / FieldLineCommon.hlsli)

/// The field is built at 1/FIELD_DIV resolution.
pub const FIELD_DIV: f64 = 2.0;
/// Stretch propagation step granularity [px].
pub const STRETCH_STEP_PX: f64 = 1.5;
/// Advect (and glow) step granularity [px].
pub const STEP_PX: f64 = 1.25;
/// Edge octaves (cumulative blur sigmas BASE_SIGMA * 2^i).
pub const EDGE_OCTAVES: usize = 5;
/// Spread octaves (cumulative blur sigmas rq * 2^-j).
pub const SPREAD_OCTAVES: usize = 6;
/// Finest edge blur sigma.
pub const BASE_SIGMA: f64 = 1.1;
/// Walk direction alignment (how hard a walk turns toward
/// the local field direction each step).
pub const ALIGN: f64 = 0.65;
/// Edge magnitude normalisation gain (RMS multiplier).
pub const K_MAG: f64 = 3.50;
/// Spread phi normalisation gain.
pub const K_PHI: f64 = 1.95;
/// Attract gradient gain.
pub const K_GRAD: f64 = 0.30;
/// Coherence normalisation gain.
pub const K_COH: f64 = 3.10;
/// Curl gain denominator.
pub const K_CURL: f64 = 0.014;
/// Direction-turbulence gain denominator (FieldB res).
pub const K_TURB: f64 = 0.08;
/// Amp envelope falloff exponent base (env = phi_n^(0.35 + 1.3*FALLOFF)).
pub const FALLOFF: f64 = 0.9;
/// Amp final exponent.
pub const AMP_GAMMA: f64 = 0.85;
/// Priority region/mean blend weight.
pub const PRIO_W: f64 = 0.65;
/// Priority region gain.
pub const PRIO_K: f64 = 0.70;
/// Priority smoothing relative to the pick range.
pub const PRIO_SMOOTH: f64 = 1.0;
/// Stretch pick: own colour's starting weight.
pub const PICK_OWN: f64 = 0.02;
/// Stretch pick: phi-difference gain.
pub const PICK_GAIN: f64 = 6.0;
/// Stretch propagation: per-pass score decay base.
pub const TIE_BASE: f64 = 0.03;
/// Line noise: how strongly phi_n seeds the line density.
pub const SEED_EDGE: f64 = 0.7;

// ---------------------------------------------------------------------------
// Row passes

/// A function on rows, compiled for AVX2 as well and
/// dispatched at run time: the loops vectorise 4 or 8
/// wide, the IEEE operations stay the same.
macro_rules! simd_rows {
    ($(#[$meta:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        fn $name($($arg: $ty),*) {
            #[inline(always)]
            fn rows($($arg: $ty),*) $body
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $ty),*) {
                    rows($($arg),*)
                }
                // SAFETY: AVX2 availability was checked above.
                return unsafe { avx2($($arg),*) };
            }
            rows($($arg),*)
        }
    };
}

/// N new planes of `w` x `h` values, written row by row:
/// `f(y, rows)` must write every value of its N rows.
fn new_planes<T: Copy + Send, const N: usize>(
    w: usize,
    h: usize,
    workers: usize,
    f: impl Fn(usize, [&mut [T]; N]) + Sync,
) -> [Vec<T>; N] {
    struct Shared<T>(*mut T);
    // SAFETY: only used to hand out disjoint rows below.
    unsafe impl<T: Send> Sync for Shared<T> {}
    let mut planes: [Vec<T>; N] = std::array::from_fn(|_| Vec::with_capacity(w * h));
    let base = planes.each_mut().map(|p| Shared(p.as_mut_ptr()));
    for_each_row_range(h, workers, |range| {
        for y in range {
            // SAFETY: row y of each plane is inside its
            // capacity and visited once; the element types
            // are plain values and `f` only writes them.
            let rows = std::array::from_fn(|i| unsafe {
                std::slice::from_raw_parts_mut(base[i].0.add(y * w), w)
            });
            f(y, rows);
        }
    });
    for p in planes.iter_mut() {
        // SAFETY: every row was written.
        unsafe { p.set_len(w * h) };
    }
    planes
}

// ---------------------------------------------------------------------------
// Settings (host-converted values: percentages already
// divided by 100, lengths in buffer pixels)

/// Everything the render needs, in the original UI order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Flow displacement strength (fraction; the UI shows
    /// %, valid up to 1000% = 10.0, unclamped on read).
    pub strength: f64,
    /// Field spread radius [px], 1..4000.
    pub radius: f64,
    /// Walk length [px], 0..4000.
    pub flow_length: f64,
    /// Curl turn multiplier (fraction, floored at 0,
    /// no upper clamp on read).
    pub curvature: f64,
    /// Field rotation, -1..1 (× 90°).
    pub swirl: f64,
    /// Attraction toward higher edge strength, -1..1.
    pub attract: f64,
    /// Edge confidence threshold, 0..1.
    pub threshold: f64,
    /// Field smoothing, 0..1.
    pub smoothness: f64,
    /// Edge octave centre (detail), 0..1.
    pub detail: f64,
    /// Silhouette stretch amount, 0..1.
    pub stretch: f64,
    /// Stretch propagation gate, 0..1.
    pub gate: f64,
    /// Priority blur sigma [px], 0..256.
    pub stretch_width: f64,
    /// Stretch pick base distance [px], 0..128.
    pub pick: f64,
    /// Stretch direction rotation, -1..1 (× 90°).
    pub stretch_swirl: f64,
    /// Stretch score decay, 0..1.
    pub decay: f64,
    /// Priority jitter amount, 0..1.
    pub jitter: f64,
    /// LIC line drawing amount, 0..1.
    pub line_draw: f64,
    /// Line grain (noise cell) [px], 0.1..64.
    pub line_grain: f64,
    /// Line density multiplier, 0..10.
    pub line_density: f64,
    /// Flow glow amount, 0..4.
    pub glow: f64,
    /// Flow shading multiplier, -4..4.
    pub shade: f64,
    /// Per-channel walk-length chroma split, 0..1.
    pub chroma: f64,
    /// Blend back to the original, 0..1.
    pub preserve: f64,
    /// Walk step budget, 8..512.
    pub steps: i32,
}

impl Default for Settings {
    /// The original's parameter defaults (FieldLineEffect.cs).
    fn default() -> Self {
        Self {
            strength: 0.60,
            radius: 150.0,
            flow_length: 140.0,
            curvature: 1.0,
            swirl: 0.0,
            attract: 0.0,
            threshold: 0.10,
            smoothness: 0.40,
            detail: 0.50,
            stretch: 0.0,
            gate: 0.35,
            stretch_width: 0.0,
            pick: 4.0,
            stretch_swirl: 0.0,
            decay: 0.60,
            jitter: 0.0,
            line_draw: 0.0,
            line_grain: 1.4,
            line_density: 1.0,
            glow: 0.0,
            shade: 0.0,
            chroma: 0.0,
            preserve: 0.0,
            steps: 192,
        }
    }
}

impl Settings {
    /// The processor's read-time clamps (FieldLineProcessor.cs
    /// `Build`), applied to host-converted values; non-finite
    /// values fall back to the defaults (the kit's convention —
    /// the original's clamps would pass a NaN through).
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f64, lo: f64, hi: f64, fallback: f64| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            // Read unclamped in the original (only /100).
            strength: if self.strength.is_finite() {
                self.strength
            } else {
                d.strength
            },
            radius: keep(self.radius, 1.0, 4000.0, d.radius),
            flow_length: keep(self.flow_length, 0.0, 4000.0, d.flow_length),
            // Math.Max(x, 0): no upper clamp in the original.
            curvature: if self.curvature.is_finite() {
                self.curvature.max(0.0)
            } else {
                d.curvature
            },
            swirl: keep(self.swirl, -1.0, 1.0, d.swirl),
            attract: keep(self.attract, -1.0, 1.0, d.attract),
            threshold: keep(self.threshold, 0.0, 1.0, d.threshold),
            smoothness: keep(self.smoothness, 0.0, 1.0, d.smoothness),
            detail: keep(self.detail, 0.0, 1.0, d.detail),
            stretch: keep(self.stretch, 0.0, 1.0, d.stretch),
            gate: keep(self.gate, 0.0, 1.0, d.gate),
            stretch_width: keep(self.stretch_width, 0.0, 256.0, d.stretch_width),
            pick: keep(self.pick, 0.0, 128.0, d.pick),
            stretch_swirl: keep(self.stretch_swirl, -1.0, 1.0, d.stretch_swirl),
            decay: keep(self.decay, 0.0, 1.0, d.decay),
            jitter: keep(self.jitter, 0.0, 1.0, d.jitter),
            line_draw: keep(self.line_draw, 0.0, 1.0, d.line_draw),
            line_grain: keep(self.line_grain, 0.1, 64.0, d.line_grain),
            line_density: keep(self.line_density, 0.0, 10.0, d.line_density),
            glow: keep(self.glow, 0.0, 4.0, d.glow),
            shade: keep(self.shade, -4.0, 4.0, d.shade),
            chroma: keep(self.chroma, 0.0, 1.0, d.chroma),
            preserve: keep(self.preserve, 0.0, 1.0, d.preserve),
            steps: self.steps.clamp(8, 512),
        }
    }

    /// The input checkout margin: the whole layer,
    /// because the field is a whole-frame statistic. The
    /// kit grows the request by this single value on every
    /// side, so width + height guarantees the whole layer
    /// is inside whatever rect AE asks for; AE clips the
    /// request to the layer itself. Zero when no feature
    /// is on (the render then reduces to the post clamp,
    /// which needs only the local pixels).
    pub fn checkout_margin(&self, layer_w: i32, layer_h: i32) -> i32 {
        if self.any_feature_on(&Derived::new(self)) {
            layer_w.max(0) + layer_h.max(0)
        } else {
            0
        }
    }

    /// Whether any pass that needs the field can change a
    /// pixel. When nothing is on, the whole pipeline
    /// reduces to the post pass's final clamp, which
    /// `render_inner` applies directly.
    fn any_feature_on(&self, dv: &Derived) -> bool {
        self.strength >= 1e-5
            || self.shade.abs() >= 1e-5
            || dv.stretch_on
            || dv.glow_on
            || dv.line_on
    }
}

// ---------------------------------------------------------------------------
// Derived constants (the processor's Build() arithmetic)

/// Everything `FieldLineProcessor.Build` pre-computes from
/// the settings: octave weights, step counts, the stretch
/// tie/gate, the priority sigma. Pure function of the
/// (sanitized) settings — the worked example in the
/// original's YMM4_IMPLEMENTATION.md is pinned against
/// this by a unit test.
#[derive(Clone, Copy, Debug)]
pub struct Derived {
    /// Edge octave centre μ = (1 - detail) * 4.
    /// (Read by the worked-example test; the render itself
    /// only needs the weights it produced.)
    #[allow(dead_code)]
    pub mu: f64,
    /// Normalised edge octave weights.
    pub edge_weights: [f64; EDGE_OCTAVES],
    /// Edge blur sigma at the octave centre, 1.1 * 2^μ.
    /// (Same: pinned by tests, consumed via pick_range.)
    #[allow(dead_code)]
    pub edge_sigma: f64,
    /// Confidence knee width, 0.06 + 0.35 * (1 - threshold).
    pub knee: f64,
    /// Spread base radius at field resolution, max(radius/2, 0.35).
    pub rq: f64,
    /// Advect step count for the green (reference) walk.
    pub adv_steps: i32,
    /// Advect step length [px] = flow_length / adv_steps.
    pub adv_hstep: f64,
    /// Advect step count for the red walk (chroma).
    pub steps_r: i32,
    /// Advect step count for the blue walk (chroma).
    pub steps_b: i32,
    /// Stretch pick range [px] = max(pick, 2 * edge_sigma).
    pub pick_range: f64,
    /// Priority blur sigma [px] = pick_range * 0.5.
    pub prio_sigma: f64,
    /// Stretch pass enabled (amount > 1e-4 and flow > 0.5).
    pub stretch_on: bool,
    /// Stretch propagation pass count.
    pub st_steps: i32,
    /// Stretch propagation step length [px].
    pub st_step_px: f64,
    /// Stretch per-pass score decay.
    pub tie: f64,
    /// Stretch composite gate, gate - TIE_BASE * 0.5.
    pub gate_c: f64,
    /// Priority jitter noise cell [px] = max(flow * 0.08, 4).
    pub cell_jitter: f64,
    /// Glow pass enabled (amount > 1e-4).
    pub glow_on: bool,
    /// Glow walk step count.
    pub glow_steps: i32,
    /// Glow walk step length [px].
    pub glow_hstep: f64,
    /// Line pass enabled (amount > 1e-4).
    pub line_on: bool,
    /// Line walk step count (per direction).
    pub line_steps: i32,
    /// Line walk step length [px].
    pub line_hstep: f64,
}

/// `Math.Round` in the original is .NET's default:
/// round-half-to-even. Rust's `round_ties_even` matches;
/// plain `round` (half away from zero) would disagree on
/// exact .5 step counts.
fn round_even(x: f64) -> i32 {
    x.round_ties_even() as i32
}

impl Derived {
    /// From SANITIZED settings (callers sanitize first).
    pub fn new(s: &Settings) -> Self {
        let mu = (1.0 - s.detail) * (EDGE_OCTAVES as f64 - 1.0);
        let mut edge_weights = [0.0; EDGE_OCTAVES];
        let mut wsum = 0.0;
        for (i, w) in edge_weights.iter_mut().enumerate() {
            let d = i as f64 - mu;
            *w = ae_detmath::exp(-(d * d) / (2.0 * 0.95 * 0.95));
            wsum += *w;
        }
        for w in edge_weights.iter_mut() {
            *w /= wsum;
        }
        let edge_sigma = BASE_SIGMA * ae_detmath::pow(2.0, mu);

        let adv_steps = round_even(s.flow_length / STEP_PX).clamp(8, s.steps);
        let adv_hstep = s.flow_length / adv_steps as f64;
        let (steps_r, steps_b) = if s.chroma > 1e-4 {
            (
                round_even(adv_steps as f64 * (1.0 + 0.35 * s.chroma)).clamp(1, 512),
                round_even(adv_steps as f64 * (1.0 - 0.35 * s.chroma)).clamp(1, adv_steps),
            )
        } else {
            (adv_steps, adv_steps)
        };

        let pick_range = s.pick.max(2.0 * edge_sigma);
        let stretch_on = s.stretch > 1e-4 && s.flow_length > 0.5;
        let st_steps = round_even(s.flow_length / STRETCH_STEP_PX).clamp(8, s.steps.min(512));
        let st_step_px = s.flow_length / st_steps as f64;
        let tie = (TIE_BASE + s.decay * (1.0 - s.gate)) / st_steps as f64;

        let glow_total = s.flow_length * 2.2;
        let glow_steps = round_even(glow_total / STEP_PX).clamp(8, s.steps);
        let line_total = (s.flow_length * 1.8).max(34.0);
        let line_steps = round_even(line_total).clamp(8, (s.steps * 2).min(220));

        Self {
            mu,
            edge_weights,
            edge_sigma,
            knee: 0.06 + 0.35 * (1.0 - s.threshold),
            rq: (s.radius / FIELD_DIV).max(0.35),
            adv_steps,
            adv_hstep,
            steps_r,
            steps_b,
            pick_range,
            prio_sigma: PRIO_SMOOTH * pick_range * 0.5,
            stretch_on,
            st_steps,
            st_step_px,
            tie,
            gate_c: s.gate - TIE_BASE * 0.5,
            cell_jitter: (s.flow_length * 0.08).max(4.0),
            glow_on: s.glow > 1e-4,
            glow_steps,
            glow_hstep: glow_total / glow_steps as f64,
            line_on: s.line_draw > 1e-4,
            line_steps,
            line_hstep: line_total / line_steps as f64,
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar helpers

#[inline(always)]
fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

#[inline(always)]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// HLSL `smoothstep` (the confidence curve).
#[inline(always)]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = clamp01((x - e0) / (e1 - e0));
    t * t * (3.0 - 2.0 * t)
}

/// Rec.709 luma (the original's `saLuma`), applied to
/// premultiplied colour as stored — no transfer-function
/// conversion anywhere in the pipeline.
#[inline(always)]
fn luminance(r: f64, g: f64, b: f64) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// detmath pow with the pipeline's domain guard: every
/// base here is a clamped [0, 1] quantity, and 0^positive
/// is 0 (detmath's ln(0) path is not relied on).
fn pow_pos(x: f64, y: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else {
        ae_detmath::pow(x, y)
    }
}

/// `v` rotated by an angle given as (sin, cos).
#[inline(always)]
fn turned(v: (f64, f64), (s, c): (f64, f64)) -> (f64, f64) {
    (v.0 * c - v.1 * s, v.0 * s + v.1 * c)
}

// ---------------------------------------------------------------------------
// Value noise (the original's saHash / saValueNoise)
//
// Evaluated in f32 on purpose: the hash is a frac/dot
// scramble whose exact outputs are part of the look (the
// LIC line pattern and the priority jitter), and f32
// arithmetic is IEEE-deterministic on every platform, so
// the preview and the .aex produce the same noise — and
// the same noise as the f32 original at lattice points.

/// HLSL `frac`: x - floor(x) (NOT Rust's `fract`, which
/// truncates toward zero and differs for negatives).
#[inline(always)]
fn frac_hlsl(x: f32) -> f32 {
    x - x.floor()
}

/// The original's hash21: a frac scramble of the lattice
/// point, in [0, 1).
#[inline(always)]
fn hash21(px: f32, py: f32) -> f32 {
    let mut x = frac_hlsl(px * 0.1031);
    let mut y = frac_hlsl(py * 0.1030);
    let d = x * (y + 33.33) + y * (x + 33.33);
    x += d;
    y += d;
    frac_hlsl((x + y) * x)
}

/// Smooth value noise over the f32 hash lattice, [0, 1).
#[inline(always)]
pub fn value_noise(x: f32, y: f32) -> f32 {
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash21(ix, iy);
    let b = hash21(ix + 1.0, iy);
    let c = hash21(ix, iy + 1.0);
    let d = hash21(ix + 1.0, iy + 1.0);
    a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
}

/// The post pass's line noise: value noise re-centred by
/// its own standard deviation (0.19), seeded by the edge
/// strength phi_n so lines gather where the picture has
/// structure. Positions arrive in full-res pixels; the
/// division by the cell happens in f32, as in the shader.
#[cfg(test)]
fn line_noise(x: f64, y: f64, phi_n: f64, grain: f64) -> f64 {
    let cell = grain.max(0.6);
    let cell32 = cell as f32;
    let z = (value_noise((x as f32) / cell32, (y as f32) / cell32) as f64 - 0.5) / 0.19;
    let seed = pow_pos(clamp01(phi_n), 0.7);
    let z = z * ((1.0 - SEED_EDGE) + SEED_EDGE * (0.25 + 0.75 * seed));
    z * 0.5 + 0.5
}

// ---------------------------------------------------------------------------
// Sampling (index coordinates: pixel (i, j) centre at
// (i, j); bilinear with coordinates clamped to the frame,
// the original's saClampToRect + D2D bilinear fetch)

/// Bilinear weights for one sampling position, computed
/// once and applied to several planes (the walks sample
/// four field planes at the same position every step —
/// recomputing the mapping per plane was a measurable
/// share of the whole render).
struct Bilerp {
    i00: usize,
    i10: usize,
    i01: usize,
    i11: usize,
    w00: f64,
    w10: f64,
    w01: f64,
    w11: f64,
}

impl Bilerp {
    #[inline]
    fn at(w: usize, h: usize, x: f64, y: f64) -> Self {
        // Same in-frame fast path as sample1.
        let (cx, cy) = if x >= 0.0 && x <= (w - 1) as f64 && y >= 0.0 && y <= (h - 1) as f64 {
            (x, y)
        } else {
            (x.clamp(0.0, (w - 1) as f64), y.clamp(0.0, (h - 1) as f64))
        };
        // cx, cy are clamped to >= 0 (NaN: `as` gives 0 and
        // tx stays NaN, as floor did), so truncation IS the
        // floor — and unlike f64::floor it is one instruction
        // on baseline x86-64 (floor is a libm call there).
        let ix = cx as usize;
        let iy = cy as usize;
        let tx = cx - ix as f64;
        let ty = cy - iy as f64;
        let ix1 = (ix + 1).min(w - 1);
        let iy1 = (iy + 1).min(h - 1);
        Self {
            i00: iy * w + ix,
            i10: iy * w + ix1,
            i01: iy1 * w + ix,
            i11: iy1 * w + ix1,
            w00: (1.0 - tx) * (1.0 - ty),
            w10: tx * (1.0 - ty),
            w01: (1.0 - tx) * ty,
            w11: tx * ty,
        }
    }

    /// One f64 plane at the taps.
    #[inline]
    fn get(&self, p: &[f64]) -> f64 {
        p[self.i00] * self.w00
            + p[self.i10] * self.w10
            + p[self.i01] * self.w01
            + p[self.i11] * self.w11
    }

    /// The f32 walk texture at the taps, the weights
    /// rounded to f32: what the lane walks compute.
    #[cfg(test)]
    fn get32(&self, p: impl Fn(usize) -> f32) -> f32 {
        p(self.i00) * self.w00 as f32
            + p(self.i10) * self.w10 as f32
            + p(self.i01) * self.w01 as f32
            + p(self.i11) * self.w11 as f32
    }
}

/// Bilinear sample of an RGBA buffer at a continuous
/// position, coordinates clamped to the frame.
fn sample_rgba(p: &[[f64; 4]], w: usize, h: usize, x: f64, y: f64) -> [f64; 4] {
    let cx = x.clamp(0.0, (w - 1) as f64);
    let cy = y.clamp(0.0, (h - 1) as f64);
    // cx, cy are clamped to >= 0 (NaN: `as` gives 0 and
    // tx stays NaN, as floor did), so truncation IS the
    // floor — and unlike f64::floor it is one instruction
    // on baseline x86-64 (floor is a libm call there).
    let ix = cx as usize;
    let iy = cy as usize;
    let tx = cx - ix as f64;
    let ty = cy - iy as f64;
    let ix1 = (ix + 1).min(w - 1);
    let iy1 = (iy + 1).min(h - 1);
    let p00 = p[iy * w + ix];
    let p10 = p[iy * w + ix1];
    let p01 = p[iy1 * w + ix];
    let p11 = p[iy1 * w + ix1];
    let mut out = [0.0; 4];
    for ch in 0..4 {
        out[ch] = (p00[ch] * (1.0 - tx) + p10[ch] * tx) * (1.0 - ty)
            + (p01[ch] * (1.0 - tx) + p11[ch] * tx) * ty;
    }
    out
}

// ---------------------------------------------------------------------------
// Gaussian blur (separable, edge clamp; kernel radius
// rule = scipy's gaussian_filter truncate=4.0, which is
// what the reference prototype models D2D's blur with)

fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let r = (4.0 * sigma + 0.5) as usize;
    let mut k: Vec<f64> = (0..=2 * r)
        .map(|i| {
            let d = i as f64 - r as f64;
            ae_detmath::exp(-d * d / (2.0 * sigma * sigma))
        })
        .collect();
    let sum: f64 = k.iter().sum();
    for v in k.iter_mut() {
        *v /= sum;
    }
    k
}

/// Columns the vertical pass takes through all rows at a time.
const STRIP: usize = 32;

/// Separable Gaussian with replicated edges.
///
/// Both passes accumulate each output's taps in kernel
/// order starting from 0.0. The rows (and for the vertical
/// pass the strips of [`STRIP`] columns) are copied to a
/// buffer with the replicated edges first, so one kernel
/// does all positions of both passes, with the running sums
/// in registers and the sources one after the other in
/// memory.
fn blur_plane(src: &[f64], w: usize, h: usize, sigma: f64, workers: usize) -> Vec<f64> {
    if !sigma.is_finite() || sigma < 0.05 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let k = gaussian_kernel(sigma);
    let r = k.len() / 2;
    let horizontal = |y0: usize, rows: &mut [f64]| {
        let mut line = vec![0.0; w + 2 * r];
        for (y, out) in (y0..).zip(rows.chunks_exact_mut(w)) {
            let row = &src[y * w..(y + 1) * w];
            line[..r].fill(row[0]);
            line[r..r + w].copy_from_slice(row);
            line[r + w..].fill(row[w - 1]);
            convolve(&line, 1, &k, out);
        }
    };
    // SAFETY: `horizontal` writes every row it gets.
    let tmp: Vec<f64> = unsafe { new_rows(w * h, w, 16, workers, horizontal) };

    // Few high chunks: the 2r + 1 rows a window needs are
    // shared by the outputs below each other.
    let vertical = |y0: usize, rows: &mut [f64]| {
        let n = rows.len() / w;
        let mut strip = vec![0.0; (n + 2 * r) * STRIP];
        for x in (0..w).step_by(STRIP) {
            let cols = STRIP.min(w - x);
            for (i, line) in strip.chunks_exact_mut(STRIP).enumerate() {
                let y = (y0 + i).saturating_sub(r).min(h - 1);
                line[..cols].copy_from_slice(&tmp[y * w + x..][..cols]);
            }
            for (i, row) in rows.chunks_exact_mut(w).enumerate() {
                convolve(&strip[i * STRIP..], STRIP, &k, &mut row[x..x + cols]);
            }
        }
    };
    let chunk = h.div_ceil(workers.max(1) * 2).max(16);
    // SAFETY: `vertical` writes all strips of its rows.
    unsafe { new_rows(w * h, w, chunk, workers, vertical) }
}

/// `out[x] = 0.0 + k[0] * src[x] + k[1] * src[stride + x] + ..`,
/// summed in that order.
fn convolve(src: &[f64], stride: usize, k: &[f64], out: &mut [f64]) {
    assert!(k.is_empty() || src.len() >= (k.len() - 1) * stride + out.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present, the length was checked.
        return unsafe { avx2::convolve(src, stride, k, out) };
    }
    out.fill(0.0);
    for (i, &kv) in k.iter().enumerate() {
        for (o, v) in out.iter_mut().zip(&src[i * stride..]) {
            *o += kv * v;
        }
    }
}

/// The blur that takes a plane blurred by `prev` to
/// `target`, unless it is too small to matter.
fn chain_sigma(target: f64, prev: f64) -> Option<f64> {
    let add = ((target * target - prev * prev).max(0.0)).sqrt().min(250.0);
    (add >= 0.05).then_some(add)
}

/// One cumulative-chain step: blur `planes` (all the same
/// size) by the incremental sigma that takes the chain
/// from `prev` to `target`, with the processor's
/// SetBlurSigma clamp of 250 on the node sigma. Returns
/// the new chain sigma.
fn blur_chain_step(
    planes: &mut [Vec<f64>],
    w: usize,
    h: usize,
    target: f64,
    prev: f64,
    workers: usize,
) -> f64 {
    if let Some(add) = chain_sigma(target, prev) {
        // NOTE: a half-resolution round trip for the
        // large increments was tried and rejected. The
        // blur-level error is only ~1e-3, but the spread
        // planes feed a direction field that is
        // ill-conditioned wherever opposing edges cancel:
        // after normalisation, a 1e-3 perturbation of the
        // spread vector is an O(1) direction change, and
        // the cross-check's >1 LSB pixel share went from
        // 0.02% to 9-35%. The chain stays exact.
        for p in planes.iter_mut() {
            *p = blur_plane(p, w, h, add, workers);
        }
    }
    target
}

// ---------------------------------------------------------------------------
// Whole-frame statistics (the original's Scale(0.5)
// reduction chains: repeated 2x2 box halving, odd sizes
// truncated, until 1x1)

/// One 2x2 box-average halving (floor dimensions; a
/// dimension of 1 passes through).
fn halve(src: &[f64], w: usize, h: usize, workers: usize) -> (Vec<f64>, usize, usize) {
    let nw = if w >= 2 { w / 2 } else { 1 };
    let nh = if h >= 2 { h / 2 } else { 1 };
    if w < 2 || h < 2 {
        // A line: pairs, or the last value itself.
        let mut out = vec![0.0; nw * nh];
        for (i, o) in out.iter_mut().enumerate() {
            *o = if src.len() < 2 {
                src[0]
            } else {
                (0.0 + src[2 * i] + src[2 * i + 1]) / 2.0
            };
        }
        return (out, nw, nh);
    }
    let [out] = new_planes(
        nw,
        nh,
        if nw * nh < 32_768 { 1 } else { workers },
        |y, [row]| {
            let pair = &src[2 * y * w..(2 * y + 2) * w];
            halve_row(&pair[..w], &pair[w..], row);
        },
    );
    (out, nw, nh)
}

simd_rows! {
    /// The means of 2x2 blocks of two rows.
    fn halve_row(top: &[f64], bottom: &[f64], out: &mut [f64]) {
        let pairs = top.chunks_exact(2).zip(bottom.chunks_exact(2));
        for (o, (a, b)) in out.iter_mut().zip(pairs) {
            *o = (0.0 + a[0] + a[1] + b[0] + b[1]) / 4.0;
        }
    }
}

fn reduce_mean(src: &[f64], w: usize, h: usize, workers: usize) -> f64 {
    if w <= 1 && h <= 1 {
        return src[0];
    }
    let (mut cur, mut cw, mut ch) = halve(src, w, h, workers);
    while cw > 1 || ch > 1 {
        (cur, cw, ch) = halve(&cur, cw, ch, workers);
    }
    cur[0]
}

/// The root of the mean of `x^2`; of `x^2 + y^2` with a
/// second plane.
fn global_rms(x: &[f64], y: Option<&[f64]>, w: usize, h: usize, workers: usize) -> f64 {
    let [sq] = new_planes(w, h, workers, |r, [row]| {
        let at = r * w..(r + 1) * w;
        square_row(&x[at.clone()], y.map(|y| &y[at]), row);
    });
    reduce_mean(&sq, w, h, workers).max(0.0).sqrt()
}

simd_rows! {
    fn square_row(x: &[f64], y: Option<&[f64]>, out: &mut [f64]) {
        match y {
            Some(y) => {
                for ((o, a), b) in out.iter_mut().zip(x).zip(y) {
                    *o = a * a + b * b;
                }
            }
            None => {
                for (o, a) in out.iter_mut().zip(x) {
                    *o = a * a;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Decode / encode (the original works on premultiplied
// colour; the kit's images are straight — Track 67's
// decode/encode pair, unchanged)

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn sanitize(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Finite values first (NaN is 0); alpha clipped to
/// 0..1, colour kept raw (HDR survives).
#[inline(always)]
fn clean(p: [f32; 4]) -> [f32; 4] {
    [
        finite_or_zero(p[0]),
        finite_or_zero(p[1]),
        finite_or_zero(p[2]),
        sanitize(p[3], 0.0, 1.0, 0.0),
    ]
}

/// One input pixel as the render sees it: PREMULTIPLIED,
/// in f64. Multiplying by the (sanitized) alpha is exact
/// in f64 for f32 inputs, so a pass-through returns the
/// pixel bit for bit through [`encode`].
#[inline(always)]
fn decode_premul(p: [f32; 4]) -> [f64; 4] {
    let c = clean(p);
    let a = c[3] as f64;
    [c[0] as f64 * a, c[1] as f64 * a, c[2] as f64 * a, a]
}

/// Encode one composited (premultiplied) pixel back to
/// the kit's straight form. At alpha 0 the colour is
/// zero by construction.
#[inline(always)]
fn encode(p: [f64; 4]) -> [f32; 4] {
    if p[3] > 0.0 {
        [
            (p[0] / p[3]) as f32,
            (p[1] / p[3]) as f32,
            (p[2] / p[3]) as f32,
            p[3] as f32,
        ]
    } else {
        [0.0, 0.0, 0.0, p[3] as f32]
    }
}

/// Un-premultiply for the stretch transport (the
/// shader's saStraight): below alpha 1e-4 the colour is
/// unrecoverable and passes through as stored.
fn straight_of(px: [f64; 4]) -> [f64; 3] {
    if px[3] > 1e-4 {
        [px[0] / px[3], px[1] / px[3], px[2] / px[3]]
    } else {
        [px[0], px[1], px[2]]
    }
}

// ---------------------------------------------------------------------------
// The field (built at half resolution)

/// One texel of the walks' f32 field texture:
/// [dir.x, dir.y, flow, curl].
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct WalkTexel([f32; 4]);

/// The half-resolution field textures the full-resolution
/// passes sample: FieldA (unit direction, step gate,
/// curl), FieldB (amplitude envelope, normalised edge
/// strength, coherence resolution) and the radial
/// (downhill-of-phi_n) direction the stretch follows.
pub struct FieldSet {
    pub fw: usize,
    pub fh: usize,
    /// FieldA as f64: [dir.x, dir.y, flow, curl].
    a: [Vec<f64>; 4],
    /// FieldA as f32, for the walks (2026-11-28
    /// approximation round): the walks sample FieldA
    /// hundreds of millions of times per frame on a
    /// serial dependency chain, so they run on this
    /// half-width copy with f32 state throughout. The
    /// one-time starts and every other pass keep the f64
    /// planes. Stored [`padded`]: the right and lower
    /// neighbours of a texel are always `+ 1` and
    /// `+ (fw + 1)` away.
    w32: Vec<WalkTexel>,
    /// FieldB: [amp, phi_n, res].
    b: [Vec<f64>; 3],
    /// phi_n as f32, for the line trace's noise seed: the
    /// four texels of the cell that starts here, so that
    /// one load at the walk's own index gets them all.
    phi32: Vec<[f32; 4]>,
    /// Radial direction [x, y]; empty without stretch.
    r: [Vec<f64>; 2],
}

/// A texture with its last column and row repeated once.
fn padded<T: Copy + Send>(
    w: usize,
    h: usize,
    workers: usize,
    row: impl Fn(usize, &mut [T]) + Sync,
) -> Vec<T> {
    let [out] = new_planes(w + 1, h + 1, workers, |y, [out]| {
        row(y.min(h - 1), &mut out[..w]);
        out[w] = out[w - 1];
    });
    out
}

/// What the walks of some rows start with, per pixel.
struct Starts {
    /// The first row and the pixels of a row.
    y0: usize,
    w: usize,
    amp: Vec<f64>,
    res: Vec<f64>,
    dir: [Vec<f64>; 2],
}

impl Starts {
    /// The field at the pixels of `rows` rows from `y0`.
    fn new(fs: &FieldSet, w: usize, y0: usize, rows: usize) -> Self {
        let up = |p: &[f64]| {
            let mut out = vec![0.0; w * rows];
            for (y, out) in (y0..).zip(out.chunks_exact_mut(w)) {
                upsample_row(p, fs, y, out);
            }
            out
        };
        Self {
            y0,
            w,
            amp: up(&fs.b[0]),
            res: up(&fs.b[2]),
            dir: [up(&fs.a[0]), up(&fs.a[1])],
        }
    }

    /// The index of a pixel in the planes.
    #[inline(always)]
    fn at(&self, x: usize, y: usize) -> usize {
        (y - self.y0) * self.w + x
    }

    /// How far along its walk a pixel's colour is taken.
    #[inline(always)]
    fn pull(&self, s: &Settings, i: usize) -> f64 {
        s.strength * self.amp[i] * (0.55 + 0.45 * self.res[i])
    }
}

/// Which tiles of the frame lack a property, summed up so
/// that any rectangle takes one look at four corners.
struct TileMap {
    /// Tiles in the frame.
    cols: usize,
    rows: usize,
    /// `lacking[r * (cols + 1) + c]`: tiles above r, left of c.
    lacking: Vec<u32>,
}

/// Side of a [`TileMap`] tile.
const TILE: usize = 16;

impl TileMap {
    /// `lacks(y, tiles)` ors a non-zero value into the
    /// tiles of row y that have a pixel without the property.
    fn new(w: usize, h: usize, workers: usize, lacks: impl Fn(usize, &mut [u32]) + Sync) -> Self {
        let (cols, rows) = (w.div_ceil(TILE), h.div_ceil(TILE));
        let mut tiles = vec![0u32; cols * rows];
        for_each_row_chunk(&mut tiles, cols, workers, |r0, chunk| {
            for (r, row) in (r0..).zip(chunk.chunks_exact_mut(cols)) {
                for y in r * TILE..((r + 1) * TILE).min(h) {
                    lacks(y, row);
                }
            }
        });
        let mut lacking = vec![0; (cols + 1) * (rows + 1)];
        for r in 0..rows {
            let mut left = 0;
            for c in 0..cols {
                left += (tiles[r * cols + c] != 0) as u32;
                let above = lacking[r * (cols + 1) + c + 1];
                lacking[(r + 1) * (cols + 1) + c + 1] = above + left;
            }
        }
        Self {
            cols,
            rows,
            lacking,
        }
    }

    /// Whether every pixel in the rectangle (cut to the
    /// frame, as the samplers clamp) has the property.
    fn holds(&self, x: [f64; 2], y: [f64; 2]) -> bool {
        let tile = |v: f64, n: usize| (v.max(0.0) as usize / TILE).min(n - 1);
        let (l, r) = (tile(x[0], self.cols), tile(x[1], self.cols) + 1);
        let (t, b) = (tile(y[0], self.rows), tile(y[1], self.rows) + 1);
        let at = |r: usize, c: usize| self.lacking[r * (self.cols + 1) + c];
        at(b, r) + at(t, l) == at(t, r) + at(b, l)
    }
}

/// Upper bound of the length of `steps` walk steps: the
/// gate is at most 1, the directions are unit vectors
/// within a small fraction of the added percent. One more
/// texel for the bilinear neighbour.
fn reach(steps: usize, hstep: f64) -> f64 {
    steps as f64 * hstep * 1.01 + 2.0
}

/// Tiles where moving a pixel does not show: a walk that
/// cannot leave them need not be done. With `blank` only
/// transparent black counts, which stays exactly itself in
/// any blend; otherwise any single premultiplied colour (a
/// product of two f32, exact in f64) does: the blend is
/// within a few f64 ulps of it, and [`encode`] rounds the
/// quotient to the f32 it came from either way.
fn still_tiles(input: &Image, blank: bool, workers: usize) -> TileMap {
    let (w, h) = (input.width, input.height);
    let row_of = |y: usize| &input.pixels[y * w..(y + 1) * w];
    TileMap::new(w, h, workers, |y, tiles| {
        if blank {
            coloured_tiles(row_of(y), tiles);
        } else {
            uneven_tiles(row_of(y), row_of((y + 1).min(h - 1)), tiles);
        }
    })
}

simd_rows! {
    /// Tiles with a pixel that is not +0 in all channels
    /// once decoded.
    fn coloured_tiles(row: &[[f32; 4]], tiles: &mut [u32]) {
        for (tile, px) in tiles.iter_mut().zip(row.chunks(TILE)) {
            for p in px {
                let signs = (p[0].to_bits() | p[1].to_bits() | p[2].to_bits()) >> 31;
                *tile |= signs | (p[3] > 0.0) as u32;
            }
        }
    }
}

simd_rows! {
    /// Tiles with a pixel that differs from the one to its
    /// right or the one below.
    fn uneven_tiles(row: &[[f32; 4]], below: &[[f32; 4]], tiles: &mut [u32]) {
        let w = row.len();
        let differ = |a: &[f32; 4], b: &[f32; 4]| {
            (0..4).fold(0, |d, i| d | (a[i].to_bits() ^ b[i].to_bits()))
        };
        for (c, tile) in tiles.iter_mut().enumerate() {
            let at = c * TILE..((c + 1) * TILE).min(w);
            let right = &row[(at.start + 1).min(w)..(at.end + 1).min(w)];
            for (a, b) in row[at.clone()].iter().zip(right) {
                *tile |= differ(a, b);
            }
            for (a, b) in row[at.clone()].iter().zip(&below[at]) {
                *tile |= differ(a, b);
            }
        }
    }
}

/// [`Bilerp::get`] at every pixel of row y: the texels a
/// quarter left and right of a field column repeat with
/// the same weights.
fn upsample_row(p: &[f64], fs: &FieldSet, y: usize, out: &mut [f64]) {
    simd_rows! {
        fn inner(a: &[f64], b: &[f64], ty: f64, out: &mut [f64]) {
            let (left, right) = ((0.25, 0.75), (0.75, 0.25));
            let mix = |i: usize, (u, t): (f64, f64)| {
                a[i] * (u * (1.0 - ty))
                    + a[i + 1] * (t * (1.0 - ty))
                    + b[i] * (u * ty)
                    + b[i + 1] * (t * ty)
            };
            // Pixel 2 i + 1 is a quarter right of texel i,
            // pixel 2 i + 2 a quarter left of texel i + 1.
            for (i, o) in out.chunks_exact_mut(2).enumerate() {
                o[0] = mix(i, right);
                o[1] = mix(i, left);
            }
        }
    }
    let fw = fs.fw;
    let edge = |x: usize| fs.bilerp(x as f64, y as f64);
    let t = edge(0);
    let ty = {
        let gy = (y as f64 + 0.5) / FIELD_DIV - 0.5;
        let cy = gy.clamp(0.0, (fs.fh - 1) as f64);
        cy - (cy as usize) as f64
    };
    let (top, bottom) = (t.i00 / fw * fw, t.i01 / fw * fw);
    out[0] = t.get(p);
    let mid = 2 * (fw - 1);
    inner(
        &p[top..top + fw],
        &p[bottom..bottom + fw],
        ty,
        &mut out[1..1 + mid],
    );
    for (x, o) in out.iter_mut().enumerate().skip(1 + mid) {
        *o = edge(x).get(p);
    }
}

impl FieldSet {
    /// Bilinear weights for a FULL-resolution position in
    /// field coordinates: the Scale(0.5) alignment,
    /// (p + 0.5) / 2 - 0.5.
    fn bilerp(&self, x: f64, y: f64) -> Bilerp {
        Bilerp::at(
            self.fw,
            self.fh,
            (x + 0.5) / FIELD_DIV - 0.5,
            (y + 0.5) / FIELD_DIV - 0.5,
        )
    }

    #[cfg(test)]
    pub fn a_at(&self, x: f64, y: f64) -> [f64; 4] {
        let b = self.bilerp(x, y);
        self.a.each_ref().map(|p| b.get(p))
    }

    /// The walk step's field sample: the f32 textures.
    #[cfg(test)]
    pub fn a_at_walk(&self, x: f64, y: f64) -> [f32; 4] {
        let b = self.bilerp(x, y);
        std::array::from_fn(|c| b.get32(|i| self.w32[i + i / self.fw].0[c]))
    }

    pub fn amp_at(&self, x: f64, y: f64) -> f64 {
        self.bilerp(x, y).get(&self.b[0])
    }

    pub fn phi_at(&self, x: f64, y: f64) -> f64 {
        self.bilerp(x, y).get(&self.b[1])
    }

    /// The radial direction at a position (not
    /// renormalised, as the original's bilinear fetch).
    pub fn radial_at(&self, x: f64, y: f64) -> [f64; 2] {
        let b = self.bilerp(x, y);
        [b.get(&self.r[0]), b.get(&self.r[1])]
    }
}

/// The offset of a field gradient's samples: the step is
/// rounded through f32 first, the original's shader
/// constants carry it as a float.
fn grad_offset(step: f64) -> f64 {
    (step.max(1.0) as f32) as f64
}

/// Bilinear samples of a row at `x + r` for every x,
/// coordinates clamped to the row.
#[inline(always)]
fn shifted_row(p: &[f64], r: f64, out: &mut [f64]) {
    // `r` has 24 significant bits: x + r is exact, and its
    // fraction the same for every x.
    let base = r as isize - (r < 0.0 && r as isize as f64 != r) as isize;
    let t = r - base as f64;
    let w = p.len() as isize;
    let lo = (-base).clamp(0, w);
    let hi = (w - 1 - base).clamp(lo, w);
    let (lo, hi) = (lo as usize, hi as usize);
    out[..lo].fill(p[0]);
    out[hi..].fill(p[p.len() - 1]);
    if lo < hi {
        let from = (lo as isize + base) as usize;
        let (a, b) = (&p[from..from + hi - lo], &p[from + 1..from + 1 + hi - lo]);
        for ((o, a), b) in out[lo..hi].iter_mut().zip(a).zip(b) {
            *o = a * (1.0 - t) + b * t;
        }
    }
}

/// Bilinear samples of a plane at `y + r` for row y,
/// coordinates clamped to the plane.
#[inline(always)]
fn shifted_lines(p: &[f64], w: usize, h: usize, y: usize, r: f64, out: &mut [f64]) {
    let cy = (y as f64 + r).clamp(0.0, (h - 1) as f64);
    let iy = cy as usize;
    let t = cy - iy as f64;
    let below = (iy + 1).min(h - 1);
    let (a, b) = (&p[iy * w..(iy + 1) * w], &p[below * w..(below + 1) * w]);
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o = a * (1.0 - t) + b * t;
    }
}

simd_rows! {
    /// Row y of a field plane's x gradient: central
    /// differences at +/- r texels. `tmp` is scratch.
    fn grad_x(p: &[f64], w: usize, y: usize, r: f64, tmp: &mut [f64], out: &mut [f64]) {
        let row = &p[y * w..(y + 1) * w];
        shifted_row(row, r, out);
        shifted_row(row, -r, tmp);
        for (o, m) in out.iter_mut().zip(tmp.iter()) {
            *o = (*o - m) / (2.0 * r);
        }
    }
}

simd_rows! {
    /// Row y of a field plane's y gradient.
    fn grad_y(p: &[f64], w: usize, h: usize, y: usize, r: f64, tmp: &mut [f64], out: &mut [f64]) {
        shifted_lines(p, w, h, y, r, out);
        shifted_lines(p, w, h, y, -r, tmp);
        for (o, m) in out.iter_mut().zip(tmp.iter()) {
            *o = (*o - m) / (2.0 * r);
        }
    }
}

/// Upper bound on the render's thread count. The kit's
/// DEFAULT_MAX_WORKERS = 8 caps cheap full-frame effects,
/// but this one is dominated by pure per-pixel compute
/// (the walks) and long blur chains that scale with every
/// hardware thread: the target i7-13700KF has 24.
const MAX_WORKERS: usize = 64;

/// Thread count for rendering a `pixels`-pixel frame:
/// every hardware thread unless the frame is tiny. Even
/// the 480x270 FFI-fixture size is worth threading — a
/// line_glow walk is ~800 steps per pixel — while the
/// kit's element threshold (262,144) would keep it on one
/// thread.
fn workers_for_frame(pixels: usize) -> usize {
    if pixels < 4096 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_WORKERS)
    }
}

/// The full-resolution edges: per row of the frame, a row
/// each of the unit normal's x and y and of the magnitude.
struct Edges {
    rows: Vec<f64>,
    w: usize,
    /// What the magnitude is measured against.
    scale: f64,
}

/// The smoothstep knee of the confidence.
#[derive(Clone, Copy)]
struct Knee {
    e0: f64,
    e1: f64,
    scale: f64,
}

impl Edges {
    fn part(&self, y: usize, part: usize) -> &[f64] {
        &self.rows[(3 * y + part) * self.w..][..self.w]
    }

    fn knee(&self, s: &Settings, dv: &Derived) -> Knee {
        Knee {
            e0: s.threshold,
            e1: s.threshold + dv.knee,
            scale: self.scale,
        }
    }

    /// The full-resolution confidence and strength carrier
    /// `saturate(mag_n * 0.25) * conf`, for the priority.
    fn confidence(&self, s: &Settings, dv: &Derived, workers: usize) -> [Vec<f64>; 2] {
        let h = self.rows.len() / (3 * self.w);
        new_planes(self.w, h, workers, |y, [conf, mc]| {
            confidence_row(self.part(y, 2), self.knee(s, dv), conf, mc);
        })
    }
}

simd_rows! {
    fn confidence_row(mag: &[f64], knee: Knee, conf: &mut [f64], mc: &mut [f64]) {
        for ((m, c), mc) in mag.iter().zip(conf.iter_mut()).zip(mc.iter_mut()) {
            let mag_n = m / knee.scale;
            *c = smoothstep(knee.e0, knee.e1, mag_n);
            *mc = (mag_n * 0.25).clamp(0.0, 1.0) * *c;
        }
    }
}

simd_rows! {
    /// The weighted sums over the octaves of the scaled
    /// central differences, normalised, and of their
    /// magnitudes. `octaves` are the rows above, here and below
    /// of every octave; `gains` its (difference scale, weight).
    fn edge_row(
        octaves: &[[&[f64]; 3]; EDGE_OCTAVES],
        gains: &[(f64, f64); EDGE_OCTAVES],
        nx: &mut [f64],
        ny: &mut [f64],
        mag: &mut [f64],
    ) {
        let w = nx.len();
        let mut run = |x: usize, xm: usize, xp: usize| {
            let (mut gx, mut gy, mut m) = (0.0, 0.0, 0.0);
            for ([above, here, below], (esc, wi)) in octaves.iter().zip(gains) {
                let ex = esc * (here[xp] - here[xm]);
                let ey = esc * (below[x] - above[x]);
                gx += wi * ex;
                gy += wi * ey;
                m += wi * (ex * ex + ey * ey).sqrt();
            }
            let len = (gx * gx + gy * gy).sqrt();
            let some = len > 1e-12;
            nx[x] = if some { gx / len } else { 0.0 };
            ny[x] = if some { gy / len } else { 0.0 };
            mag[x] = m;
        };
        run(0, 0, 1.min(w - 1));
        for x in 1..w - 1 {
            run(x, x - 1, x + 1);
        }
        run(w - 1, w - 2, w - 1);
    }
}

simd_rows! {
    /// Two rows of edges to one half-resolution row of
    /// confidence * normal and confidence.
    fn spread_seed_row(
        top: [&[f64]; 3],
        bottom: [&[f64]; 3],
        knee: Knee,
        cnx: &mut [f64],
        cny: &mut [f64],
        conf: &mut [f64],
    ) {
        let n = cnx.len();
        let cut = |r: [&[f64]; 3], i: usize| r.map(|p| [p[2 * i], p[2 * i + 1]]);
        for i in 0..n {
            let (a, b) = (cut(top, i), cut(bottom, i));
            let (mut sx, mut sy, mut sc) = (0.0, 0.0, 0.0);
            for [nx, ny, mag] in [a, b] {
                for j in 0..2 {
                    let cf = smoothstep(knee.e0, knee.e1, mag[j] / knee.scale);
                    sx += cf * nx[j];
                    sy += cf * ny[j];
                    sc += cf;
                }
            }
            cnx[i] = sx / 4.0;
            cny[i] = sy / 4.0;
            conf[i] = sc / 4.0;
        }
    }
}

simd_rows! {
    /// `sum += weight * p`, divided by `total` if given.
    fn add_weighted(p: &[f64], weight: f64, total: Option<f64>, sum: &mut [f64]) {
        match total {
            Some(t) => {
                for (s, p) in sum.iter_mut().zip(p) {
                    *s = (*s + weight * p) / t;
                }
            }
            None => {
                for (s, p) in sum.iter_mut().zip(p) {
                    *s += weight * p;
                }
            }
        }
    }
}

simd_rows! {
    /// The raw direction: the spread normals over
    /// `scale`, plus `attract` times the gradient of phi.
    fn direction_row(
        spread: [&[f64]; 2],
        scale: f64,
        attract: Option<(f64, f64, [&[f64]; 2])>,
        vx: &mut [f64],
        vy: &mut [f64],
    ) {
        for (out, p) in [&mut *vx, &mut *vy].into_iter().zip(spread) {
            for (o, p) in out.iter_mut().zip(p) {
                *o = p / scale;
            }
        }
        if let Some((amount, gain, g)) = attract {
            for (out, g) in [vx, vy].into_iter().zip(g) {
                for (o, g) in out.iter_mut().zip(g) {
                    *o += amount * g * gain;
                }
            }
        }
    }
}

simd_rows! {
    /// A row of FieldA (and the coherence) from the
    /// smoothed direction and the two parts of its curl.
    fn field_a_row(
        vx: &[f64],
        vy: &[f64],
        dvy: &[f64],
        dvx: &[f64],
        coh_scale: f64,
        curl_step: f64,
        out: [&mut [f64]; 5],
    ) {
        let [dx, dy, flow, curl, coh] = out;
        let n = vx.len();
        let (vy, dvy, dvx) = (&vy[..n], &dvy[..n], &dvx[..n]);
        let (dx, dy, flow) = (&mut dx[..n], &mut dy[..n], &mut flow[..n]);
        let (curl, coh) = (&mut curl[..n], &mut coh[..n]);
        for i in 0..n {
            let amp = (vx[i] * vx[i] + vy[i] * vy[i]).sqrt();
            let c = clamp01(amp / coh_scale);
            coh[i] = c;
            let some = amp > 1e-8;
            dx[i] = if some { vx[i] / amp } else { 1.0 };
            dy[i] = if some { vy[i] / amp } else { 0.0 };
            flow[i] = 0.30 + 0.70 * c.sqrt();
            curl[i] = ((dvy[i] - dvx[i]) * curl_step / K_CURL).clamp(-3.0, 3.0);
        }
    }
}

simd_rows! {
    /// 1 / (1 + t^2) of the direction's turbulence.
    fn resolution_row(gx: [&[f64]; 2], gy: [&[f64]; 2], step: f64, res: &mut [f64]) {
        for (i, res) in res.iter_mut().enumerate() {
            let turb = ((gx[0][i] * gx[0][i] + gx[1][i] * gx[1][i]).sqrt()
                + (gy[0][i] * gy[0][i] + gy[1][i] * gy[1][i]).sqrt())
                * (step / K_TURB);
            let t = 0.85 * turb;
            *res = 1.0 / (1.0 + t * t);
        }
    }
}

/// Build the field from the frame's premultiplied luma.
/// Also returns the full-resolution edges, because the
/// priority pass reads the confidence at full resolution.
fn build_field(
    s: &Settings,
    dv: &Derived,
    luma: Vec<f64>,
    w: usize,
    h: usize,
    workers: usize,
) -> (FieldSet, Edges) {
    let fw = w / 2;
    let fh = h / 2;

    // ---- P1 Edge: cumulative Gaussian octaves of the
    // luma; Lindeberg-normalised central differences,
    // weighted by the detail-centred octave weights.
    // Accumulates (gx, gy, mag); the normal is the
    // normalised gradient (the shaders normalise here —
    // the prototype does not, and the shaders win).
    let mut octaves: Vec<Vec<f64>> = Vec::with_capacity(EDGE_OCTAVES);
    let mut gains = [(0.0, 0.0); EDGE_OCTAVES];
    let mut prev = 0.0;
    for (i, gain) in gains.iter_mut().enumerate() {
        let sigma_i = BASE_SIGMA * 2f64.powi(i as i32);
        let add = chain_sigma(sigma_i, prev).expect("the octaves double");
        let next = blur_plane(octaves.last().unwrap_or(&luma), w, h, add, workers);
        octaves.push(next);
        prev = sigma_i;
        *gain = (0.5 * sigma_i, dv.edge_weights[i]);
    }
    drop(luma);
    let edge_rows = |y0: usize, out: &mut [f64]| {
        for (y, out) in (y0..).zip(out.chunks_exact_mut(3 * w)) {
            let at = [y.saturating_sub(1), y, (y + 1).min(h - 1)];
            let rows = std::array::from_fn(|i| at.map(|y| &octaves[i][y * w..(y + 1) * w]));
            let (nx, rest) = out.split_at_mut(w);
            let (ny, mag) = rest.split_at_mut(w);
            edge_row(&rows, &gains, nx, ny, mag);
        }
    };
    let mut edges = Edges {
        // SAFETY: `edge_rows` writes its rows whole.
        rows: unsafe { new_rows(3 * w * h, 3 * w, 8, workers, edge_rows) },
        w,
        scale: 0.0,
    };
    drop(octaves);

    // ---- P2 Confidence: RMS-normalised magnitude through
    // a smoothstep knee; outputs conf*n, conf and the
    // strength carrier saturate(mag_n * 0.25) * conf.
    let [mag_q] = new_planes(fw, fh, workers, |y, [out]| {
        halve_row(edges.part(2 * y, 2), edges.part(2 * y + 1, 2), out);
    });
    edges.scale = (K_MAG * global_rms(&mag_q, None, fw, fh, workers)).max(1e-3);

    // ---- P3 Spread: the confidence texture halved, then
    // six cumulative blurs weighted by their nominal
    // sigmas (the weight is the clamped target sigma, as
    // in the shader — at the defaults all nominals exceed
    // the 0.35 floor, so the clamp is invisible there).
    let knee = edges.knee(s, dv);
    let mut planes = new_planes(fw, fh, workers, |y, [cnx, cny, conf]| {
        let parts = |y| [0, 1, 2].map(|p| edges.part(y, p));
        spread_seed_row(parts(2 * y), parts(2 * y + 1), knee, cnx, cny, conf);
    });
    let mut sums = [(); 3].map(|_| vec![0.0; fw * fh]);
    let (mut prev, mut wsum) = (0.0, 0.0);
    for j in (0..SPREAD_OCTAVES).rev() {
        let target = (dv.rq * 0.5f64.powi(j as i32)).max(0.35);
        prev = blur_chain_step(&mut planes, fw, fh, target, prev, workers);
        wsum += target;
        let total = (j == 0).then_some(wsum);
        for (sum, p) in sums.iter_mut().zip(&planes) {
            for_each_row_chunk(sum, fw, workers, |y0, rows| {
                add_weighted(&p[y0 * fw..][..rows.len()], target, total, rows);
            });
        }
    }
    drop(planes);
    let [svx, svy, phi] = sums;

    // ---- P4a FieldDir: spread normals normalised by the
    // phi RMS, plus attract (gradient of phi) and swirl,
    // clamped, then smoothed by the dir blur.
    let phi_scale = (K_PHI * global_rms(&phi, None, fw, fh, workers)).max(1e-4);
    let attract = (s.attract.abs() > 1e-4).then(|| {
        let gs = (s.radius * 0.16).max(2.5) / FIELD_DIV;
        (gs, (gs as f32) as f64 / (phi_scale * K_GRAD))
    });
    // The rotation is the same everywhere.
    let swirl =
        (s.swirl.abs() > 1e-4).then(|| ae_detmath::sin_cos(s.swirl * std::f64::consts::FRAC_PI_2));
    let [vx, vy] = new_planes(fw, fh, workers, |y, [vx, vy]| {
        let spread = [&svx[y * fw..(y + 1) * fw], &svy[y * fw..(y + 1) * fw]];
        let mut g = [Vec::new(), Vec::new()];
        let attract = attract.map(|(gs, gain)| {
            let r = grad_offset(gs);
            g = [vec![0.0; fw], vec![0.0; fw]];
            let mut tmp = vec![0.0; fw];
            grad_x(&phi, fw, y, r, &mut tmp, &mut g[0]);
            grad_y(&phi, fw, fh, y, r, &mut tmp, &mut g[1]);
            (s.attract, gain, [&g[0][..], &g[1][..]])
        });
        direction_row(spread, phi_scale, attract, vx, vy);
        for (vx, vy) in vx.iter_mut().zip(vy) {
            if let Some(turn) = swirl {
                (*vx, *vy) = turned((*vx, *vy), turn);
            }
            *vx = vx.clamp(-2.0, 2.0);
            *vy = vy.clamp(-2.0, 2.0);
        }
    });
    drop((svx, svy));
    let dir_sigma = ((0.6 + s.smoothness * (2.0 + 0.085 * s.radius)) / FIELD_DIV).min(250.0);
    let vx = blur_plane(&vx, fw, fh, dir_sigma, workers);
    let vy = blur_plane(&vy, fw, fh, dir_sigma, workers);

    // ---- P4b/P4c FieldA + FieldB from the smoothed v.
    let coh_scale = (K_COH * global_rms(&vx, Some(&vy), fw, fh, workers)).max(1e-4);
    let curl_step = (1.5f64.max(0.05 * s.radius)) / FIELD_DIV;
    let [dirx, diry, flow, curl, coh] = new_planes(fw, fh, workers, |y, out| {
        // Only one gradient component of each plane.
        let r = grad_offset(curl_step);
        let mut tmp = vec![0.0; 3 * fw];
        let (tmp, g) = tmp.split_at_mut(fw);
        let (dvy, dvx) = g.split_at_mut(fw);
        grad_x(&vy, fw, y, r, tmp, dvy);
        grad_y(&vx, fw, fh, y, r, tmp, dvx);
        let at = y * fw..(y + 1) * fw;
        field_a_row(
            &vx[at.clone()],
            &vy[at],
            dvy,
            dvx,
            coh_scale,
            curl_step,
            out,
        );
    });
    drop((vx, vy));
    let env_exp = 0.35 + 1.3 * FALLOFF;
    let turb_step = 1.2 / FIELD_DIV;
    let [amp, phi_n, res] = new_planes(fw, fh, workers, |y, [amp, phi_n, res]| {
        let at = y * fw..(y + 1) * fw;
        for (o, p) in phi_n.iter_mut().zip(&phi[at.clone()]) {
            *o = clamp01(p / phi_scale);
        }
        // Zeros stay zeros, there is nothing below: `pow_pos`.
        amp.copy_from_slice(phi_n);
        ae_detmath::x4::pow_slice(amp, env_exp);
        for (a, c) in amp.iter_mut().zip(&coh[at]) {
            *a = (0.10 + 0.90 * *a) * (0.35 + 0.65 * c);
        }
        ae_detmath::x4::pow_slice(amp, AMP_GAMMA);
        let r = grad_offset(turb_step);
        let mut tmp = vec![0.0; 5 * fw];
        let mut parts = tmp.chunks_exact_mut(fw);
        let [tmp, xx, xy, yx, yy] = std::array::from_fn(|_| parts.next().expect("five rows"));
        grad_x(&dirx, fw, y, r, tmp, xx);
        grad_y(&dirx, fw, fh, y, r, tmp, xy);
        grad_x(&diry, fw, y, r, tmp, yx);
        grad_y(&diry, fw, fh, y, r, tmp, yy);
        resolution_row([xx, xy], [yx, yy], turb_step, res);
    });
    drop((phi, coh));
    let mut phi_n = phi_n;

    // ---- P5 Radial: downhill of phi_n, optionally
    // swirl-rotated, normalised (zero where flat — the
    // shader returns the zero vector there).
    let r = if dv.stretch_on {
        let radial_step = (s.radius * 0.10).max(2.0) / FIELD_DIV;
        let swirl = (s.stretch_swirl.abs() > 1e-4)
            .then(|| ae_detmath::sin_cos(s.stretch_swirl * std::f64::consts::FRAC_PI_2));
        new_planes(fw, fh, workers, |y, [rx, ry]| {
            let r = grad_offset(radial_step);
            let mut tmp = vec![0.0; fw];
            grad_x(&phi_n, fw, y, r, &mut tmp, rx);
            grad_y(&phi_n, fw, fh, y, r, &mut tmp, ry);
            for (rx, ry) in rx.iter_mut().zip(ry) {
                let mut v = (-*rx, -*ry);
                if let Some(turn) = swirl {
                    v = turned(v, turn);
                }
                let len = (v.0 * v.0 + v.1 * v.1).sqrt();
                let some = len > 1e-8;
                *rx = if some { v.0 / len } else { 0.0 };
                *ry = if some { v.1 / len } else { 0.0 };
            }
        })
    } else {
        [Vec::new(), Vec::new()]
    };

    if dv.stretch_on {
        // The spare values of `pick_weights`.
        phi_n.resize(fw * (fh + 1) + 1, 0.0);
    }

    let w32 = padded(fw, fh, workers, |y, out: &mut [WalkTexel]| {
        let at = y * fw..(y + 1) * fw;
        let (dx, dy) = (&dirx[at.clone()], &diry[at.clone()]);
        let (fl, cu) = (&flow[at.clone()], &curl[at]);
        for (x, o) in out.iter_mut().enumerate() {
            *o = WalkTexel([dx[x] as f32, dy[x] as f32, fl[x] as f32, cu[x] as f32]);
        }
    });
    let phi32 = padded(fw, fh, workers, |y, out: &mut [[f32; 4]]| {
        let rows = [y, (y + 1).min(fh - 1)].map(|y| &phi_n[y * fw..(y + 1) * fw]);
        for (x, o) in out.iter_mut().enumerate() {
            let x1 = (x + 1).min(fw - 1);
            *o = [rows[0][x], rows[0][x1], rows[1][x], rows[1][x1]].map(|v| v as f32);
        }
    });
    (
        FieldSet {
            fw,
            fh,
            a: [dirx, diry, flow, curl],
            w32,
            b: [amp, phi_n, res],
            phi32,
            r,
        },
        edges,
    )
}

// ---------------------------------------------------------------------------
// Walks

/// atan for the walk, in f32 (the walks run on f32 state
/// since the 2026-11-28 approximation round): ONE
/// half-angle reduction (z = t / (1 + sqrt(1 + t^2)))
/// with the Taylor polynomial the reduced range allows.
/// The caller feeds cross/dot, whose magnitude is
/// unbounded (the angle approaches pi/2 as dot -> 0), so
/// |t| > 1 goes through the reciprocal identity
/// atan(t) = pi/2 - atan(1/t) first — its reduced
/// argument is 1/(|t| + sqrt(1+t^2)), reusing the same
/// sqrt. Either way the polynomial sees |z| <= tan(pi/8)
/// = 0.41421, where the first omitted term z^15/15 is
/// ~1.2e-7, times the 2x the reduction multiplies by:
/// < 2.5e-7 rad of polynomial error on the whole domain,
/// under the f32 rounding of the evaluation itself
/// (~1e-7 relative). The pre-2026-11-28 version ran TWO
/// reductions in f64 for < 3e-10 rad — precision the
/// output cannot express, paid for with a second
/// sqrt + divide on the walk's serial dependency chain.
/// Under the programme's 1% error policy (2026-11-28)
/// the error budget is judged at the final pixels
/// (unit-tested against ae_detmath; end-to-end error
/// measured in the track README). Both builds
/// (preview / .aex) run this same code, so parity is
/// unaffected.
#[inline]
fn atan_walk32(t: f32) -> f32 {
    // atan of the reduced argument, |z| <= tan(pi/8).
    #[inline]
    fn reduced(z: f32) -> f32 {
        let u = z * z;
        // atan(z) = z * (1 + u(-1/3 + u(1/5 + u(-1/7
        //     + u(1/9 + u(-1/11 + u/13))))))
        let p = 1.0
            + u * (-1.0 / 3.0
                + u * (1.0 / 5.0
                    + u * (-1.0 / 7.0 + u * (1.0 / 9.0 + u * (-1.0 / 11.0 + u * (1.0 / 13.0))))));
        2.0 * z * p
    }
    let s = (1.0 + t * t).sqrt();
    if t.abs() <= 1.0 {
        reduced(t / (1.0 + s))
    } else {
        // atan(1/|t|) with its reduced argument
        // (1/|t|) / (1 + sqrt(1 + 1/t^2)) = 1 / (|t| + s).
        let a = std::f32::consts::FRAC_PI_2 - reduced(1.0 / (t.abs() + s));
        if t < 0.0 {
            -a
        } else {
            a
        }
    }
}

/// sin/cos for the walk, f32, |x| <= 1.6: direct Taylor
/// polynomials (no range reduction — the walk's turn is
/// bounded by ALIGN * pi/2 plus the curl term, and the
/// caller falls back to ae_detmath outside the range).
/// The last term of each polynomial was dropped under
/// the 1% error policy (2026-11-28): the first omitted
/// terms are x^13/13! (sin, ~7e-8 at |x| = 1.6) and
/// x^14/14! (cos, ~8e-9), below the f32 rounding of the
/// evaluation (unit-tested against ae_detmath).
#[inline]
fn sin_cos_walk32(x: f32) -> (f32, f32) {
    let u = x * x;
    // sin(x) = x * (1 + u(-1/6 + u(1/120 + u(-1/5040
    //     + u(1/362880 - u/39916800)))))
    let s = 1.0
        + u * (-1.0 / 6.0
            + u * (1.0 / 120.0
                + u * (-1.0 / 5040.0 + u * (1.0 / 362880.0 - u * (1.0 / 39916800.0)))));
    // cos(x) = 1 + u(-1/2 + u(1/24 + u(-1/720
    //     + u(1/40320 + u(-1/3628800 + u/479001600)))))
    let c = 1.0
        + u * (-0.5
            + u * (1.0 / 24.0
                + u * (-1.0 / 720.0
                    + u * (1.0 / 40320.0 + u * (-1.0 / 3628800.0 + u * (1.0 / 479001600.0))))));
    (x * s, c)
}

/// One walk step's direction update, shared by every
/// walk in the pipeline, in f32: flip the field
/// direction to agree with the travel direction, turn
/// toward it by ALIGN * (signed angle) plus the curl
/// term, renormalise (fallback (1, 0) — the shaders'
/// saNorm2 default). After the flip the angle is in
/// [-pi/2, pi/2], so the angle itself is atan(cross/dot)
/// — no full atan2.
#[inline]
fn turn_dir32(d: (f32, f32), f: (f32, f32), curl: f32, hstep: f32, curvature: f32) -> (f32, f32) {
    let mut f = f;
    if f.0 * d.0 + f.1 * d.1 < 0.0 {
        f = (-f.0, -f.1);
    }
    let cross = d.0 * f.1 - d.1 * f.0;
    let dot = d.0 * f.0 + d.1 * f.1;
    let ang = if dot > 1e-6 {
        atan_walk32(cross / dot)
    } else if cross > 0.0 {
        std::f32::consts::FRAC_PI_2
    } else if cross < 0.0 {
        -std::f32::consts::FRAC_PI_2
    } else {
        0.0
    };
    let turn = ALIGN as f32 * ang + curvature * curl * hstep * 0.09;
    let (s, c) = if turn.abs() <= 1.6 {
        sin_cos_walk32(turn)
    } else {
        let (s64, c64) = ae_detmath::sin_cos(turn as f64);
        (s64 as f32, c64 as f32)
    };
    let nd = (d.0 * c - d.1 * s, d.0 * s + d.1 * c);
    let len2 = nd.0 * nd.0 + nd.1 * nd.1;
    let dev = len2 - 1.0;
    if dev.abs() <= 1e-2 {
        // nd is a unit vector rotated by a near-unit
        // (sin, cos) pair, so |nd| = 1 + O(1e-6) in f32
        // and the reciprocal length is 1/sqrt(len2)
        // = 1 - dev/2 + O(dev^2): this first-order
        // correction replaces a sqrt + divide on the
        // walk's serial chain (1% error policy,
        // 2026-11-28). The magnitude error does not
        // accumulate: each step's correction pulls the
        // length back toward 1, leaving only O(dev^2)
        // plus the (sin, cos) pair's fresh ~1e-6.
        let r = 1.0 - 0.5 * dev;
        (nd.0 * r, nd.1 * r)
    } else {
        let len = len2.sqrt();
        if len > 1e-8 {
            (nd.0 / len, nd.1 / len)
        } else {
            (1.0, 0.0)
        }
    }
}

/// Pixels walked together by advect (one lane each).
const AD_LANES: usize = 32;

/// [`advect_frame`] with every walk done.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn advect(
    s: &Settings,
    dv: &Derived,
    fs: &FieldSet,
    src: &[[f64; 4]],
    w: usize,
    h: usize,
    workers: usize,
    simd: bool,
) -> Vec<[f64; 4]> {
    let ctx = AdvCtx {
        s,
        dv,
        fs,
        src,
        w,
        h,
        simd,
        still: None,
    };
    advect_frame(&ctx, workers)
}

/// Everything an advect row reads.
struct AdvCtx<'a> {
    s: &'a Settings,
    dv: &'a Derived,
    fs: &'a FieldSet,
    src: &'a [[f64; 4]],
    w: usize,
    h: usize,
    /// Allow the AVX2 build (see [`Post::simd`]).
    simd: bool,
    /// Where walks can be left out.
    still: Option<TileMap>,
}

/// Rows whose walks a worker takes column by column: a
/// walk reads nearly the texels of the walk above it, which
/// are then still in the first-level cache.
const WALK_ROWS: usize = 16;

/// P6 Advect: walk backward along the field from each
/// pixel, re-sample the picture at the walk's end scaled
/// by the local amplitude gate. With chroma, the red and
/// blue channels are sampled from shorter/longer walks on
/// the SAME trajectory (the processor's per-channel step
/// counts — the prototype's single-walk capture points
/// are superseded). Shade re-lights by the amplitude
/// difference between the displaced and original points.
///
/// The walks sample the f32 field texture and keep their
/// direction state in f32 (2026-11-28 approximation
/// round; see turn_dir32), but positions accumulate in
/// f64: a direction error is pulled back toward the field
/// every step (the turn closes only ALIGN of the gap, so
/// errors decay), while a position error persists and
/// shifts every later sample — an f32 position (ulp 6e-5
/// px at 1080p) measurably diverged a handful of
/// near-singularity trajectories past the 1% output
/// budget, the f64 position does not. The per-pixel start
/// values and the finish stay f64 throughout.
///
/// AD_LANES pixels walk at a time: every lane performs
/// exactly the scalar walk's operations in the same order,
/// so the output is bit-identical to it, with and without
/// AVX2.
fn advect_frame(ctx: &AdvCtx, workers: usize) -> Vec<[f64; 4]> {
    let run = |y0: usize, out: &mut [[f64; 4]]| {
        let from = Starts::new(ctx.fs, ctx.w, y0, out.len() / ctx.w);
        advect_rows(ctx, &from, out);
    };
    // SAFETY: `advect_rows` writes every pixel of its rows.
    unsafe { new_rows(ctx.w * ctx.h, ctx.w, WALK_ROWS, workers, run) }
}

/// The advected rows that `from` belongs to.
fn advect_rows(ctx: &AdvCtx, from: &Starts, out: &mut [[f64; 4]]) {
    #[cfg(target_arch = "x86_64")]
    if ctx.simd && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was checked above.
        return unsafe { avx2::advect_rows(ctx, from, out) };
    }
    let w = ctx.w;
    for x0 in (0..w).step_by(AD_LANES) {
        let columns = x0..(x0 + AD_LANES).min(w);
        for (i, row) in out.chunks_exact_mut(w).enumerate() {
            let y = from.y0 + i;
            let out = &mut row[columns.clone()];
            if ctx.stays(from, columns.clone(), y) {
                out.copy_from_slice(&ctx.src[y * w..][columns.clone()]);
                continue;
            }
            advect_group(ctx, from, y, x0, out);
        }
    }
}

impl AdvCtx<'_> {
    /// Whether the colour of these pixels does not depend
    /// on where their walks end.
    fn stays(&self, from: &Starts, x: std::ops::Range<usize>, y: usize) -> bool {
        let Some(still) = &self.still else {
            return false;
        };
        let pull = (from.at(x.start, y)..from.at(x.end, y))
            .fold(0.0f64, |m, i| m.max(from.pull(self.s, i).abs()));
        let steps = self.dv.adv_steps.max(self.dv.steps_r) as usize;
        let r = pull * reach(steps, self.dv.adv_hstep) + 2.0;
        let (left, right, y) = (x.start as f64, x.end as f64, y as f64);
        still.holds([left - r, right + r], [y - r, y + r])
    }
}

/// The per-pixel finish: resample at the walk's end
/// (per-channel capture points with chroma), then the
/// shade re-light.
#[inline(always)]
fn advect_finish(
    ctx: &AdvCtx,
    p: (f64, f64),
    pg: (f64, f64),
    pr: (f64, f64),
    pb: (f64, f64),
    k: f64,
    amp0: f64,
) -> [f64; 4] {
    let AdvCtx {
        s, fs, src, w, h, ..
    } = *ctx;
    let sg = (p.0 + (pg.0 - p.0) * k, p.1 + (pg.1 - p.1) * k);
    let mut col = sample_rgba(src, w, h, sg.0, sg.1);
    if s.chroma > 1e-4 {
        let sr = (p.0 + (pr.0 - p.0) * k, p.1 + (pr.1 - p.1) * k);
        col[0] = sample_rgba(src, w, h, sr.0, sr.1)[0];
        let sb = (p.0 + (pb.0 - p.0) * k, p.1 + (pb.1 - p.1) * k);
        col[2] = sample_rgba(src, w, h, sb.0, sb.1)[2];
    }
    if s.shade.abs() > 1e-4 {
        shade(s, fs, sg, amp0, &mut col);
    }
    col
}

/// Shading by the envelope's difference between where the
/// colour comes from and where it goes.
#[inline(always)]
fn shade(s: &Settings, fs: &FieldSet, from: (f64, f64), amp0: f64, col: &mut [f64; 4]) {
    let a2 = fs.amp_at(from.0, from.1);
    let f = (1.0 + s.shade * 1.2 * (a2 - amp0)).max(0.0);
    col[0] *= f;
    col[1] *= f;
    col[2] *= f;
}

/// AD_LANES pixels from `x0` of row y, walked in lanes (the
/// row's last group is padded by repeating its last pixel;
/// lanes never interact).
fn advect_group(ctx: &AdvCtx, from: &Starts, y: usize, x0: usize, out: &mut [[f64; 4]]) {
    let AdvCtx { s, dv, fs, w, .. } = *ctx;
    let n_max = dv.adv_steps.max(dv.steps_r);
    let hstep32 = dv.adv_hstep as f32;
    let curvature32 = s.curvature as f32;
    let yf = y as f64;
    let mut px = [0.0f64; AD_LANES];
    let mut py = [yf; AD_LANES];
    let mut dx = [0.0f32; AD_LANES];
    let mut dy = [0.0f32; AD_LANES];
    let mut kk = [0.0; AD_LANES];
    let mut amps = [0.0; AD_LANES];
    for l in 0..AD_LANES {
        let x = (x0 + l).min(w - 1);
        let i = from.at(x, y);
        kk[l] = from.pull(s, i);
        amps[l] = from.amp[i];
        dx[l] = -(from.dir[0][i] as f32);
        dy[l] = -(from.dir[1][i] as f32);
        px[l] = x as f64;
    }
    let start = (px, py);
    let (mut pgx, mut pgy) = start;
    let (mut prx, mut pry) = start;
    let (mut pbx, mut pby) = start;
    for i in 0..n_max {
        let t = field_taps(fs, &px, &py);
        let a = fetch_walk(&fs.w32, &t);
        let mut fx = [0.0f32; AD_LANES];
        let mut fy = [0.0f32; AD_LANES];
        for l in 0..AD_LANES {
            fx[l] = -a[0][l];
            fy[l] = -a[1][l];
        }
        turn_lanes(&mut dx, &mut dy, &fx, &fy, &a[3], hstep32, curvature32);
        for l in 0..AD_LANES {
            let sl = dv.adv_hstep * a[2][l] as f64;
            px[l] += dx[l] as f64 * sl;
            py[l] += dy[l] as f64 * sl;
        }
        let n = i + 1;
        if n == dv.steps_b {
            (pbx, pby) = (px, py);
        }
        if n == dv.adv_steps {
            (pgx, pgy) = (px, py);
        }
        if n == dv.steps_r {
            (prx, pry) = (px, py);
        }
    }
    for (l, out) in out.iter_mut().enumerate() {
        *out = advect_finish(
            ctx,
            (start.0[l], yf),
            (pgx[l], pgy[l]),
            (prx[l], pry[l]),
            (pbx[l], pby[l]),
            kk[l],
            amps[l],
        );
    }
}

/// The post pass's walks (glow and LIC share the
/// trajectory): sample at the pixel (weight 1), then
/// `steps` taps along the signed field direction with
/// cosine falloff weights. Returns the weighted average
/// and the actually-walked length. The two signs are
/// walked in lockstep so their serial dependency chains
/// overlap (same reasoning as the advect interleave);
/// the interleave itself is result-neutral — each
/// direction performs the same operations in the same
/// order as walking it alone. The cosine
/// falloff depends only on (i, steps); the caller passes
/// the table it built once per render (post).
#[cfg(test)]
fn post_trace_pair(
    s: &Settings,
    fs: &FieldSet,
    p: (f64, f64),
    steps: i32,
    hstep: f64,
    weights: &[f64],
    sample: impl Fn((f64, f64)) -> [f64; 3],
) -> (([f64; 3], f64), ([f64; 3], f64)) {
    // The traces run their direction state and field
    // sampling in f32 against the f32 field texture,
    // like the advect walk; positions accumulate in f64
    // (see advect for why), and the sample callback and
    // the weighted accumulation stay f64.
    let hstep32 = hstep as f32;
    let curvature32 = s.curvature as f32;
    // The initial direction comes from the f64 field
    // (one sample per pixel); the steps then run on the
    // f32 walk state.
    let a0 = fs.a_at(p.0, p.1);
    let mut df = (a0[0] as f32, a0[1] as f32);
    let mut db = (-(a0[0] as f32), -(a0[1] as f32));
    let v0 = sample(p);
    let mut accf = v0;
    let mut accb = v0;
    let mut wsumf = 1.0;
    let mut wsumb = 1.0;
    let mut plenf = 0.0;
    let mut plenb = 0.0;
    let mut wpf = p;
    let mut wpb = p;
    for i in 0..steps {
        let wgt = weights[i as usize];
        let a = fs.a_at_walk(wpf.0, wpf.1);
        df = turn_dir32(df, (a[0], a[1]), a[3], hstep32, curvature32);
        let sl = hstep * a[2] as f64;
        wpf = (wpf.0 + df.0 as f64 * sl, wpf.1 + df.1 as f64 * sl);
        plenf += sl;
        let v = sample(wpf);
        accf[0] += v[0] * wgt;
        accf[1] += v[1] * wgt;
        accf[2] += v[2] * wgt;
        wsumf += wgt;

        let a = fs.a_at_walk(wpb.0, wpb.1);
        db = turn_dir32(db, (-a[0], -a[1]), a[3], hstep32, curvature32);
        let sl = hstep * a[2] as f64;
        wpb = (wpb.0 + db.0 as f64 * sl, wpb.1 + db.1 as f64 * sl);
        plenb += sl;
        let v = sample(wpb);
        accb[0] += v[0] * wgt;
        accb[1] += v[1] * wgt;
        accb[2] += v[2] * wgt;
        wsumb += wgt;
    }
    (
        ([accf[0] / wsumf, accf[1] / wsumf, accf[2] / wsumf], plenf),
        ([accb[0] / wsumb, accb[1] / wsumb, accb[2] / wsumb], plenb),
    )
}

// ---------------------------------------------------------------------------
// Priority + stretch (P7)

/// One row of [`priority`] before the jitter.
fn priority_row(conf: &[f64], a: &[f64], b: &[f64], mean: f64, out: &mut [f64]) {
    simd_rows! {
        fn shape(a: &[f64], b: &[f64], mean: f64, out: &mut [f64]) {
            for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                let region = a / b.max(1e-4);
                let st = region / mean.max(1e-4);
                *o *= 1.0 - PRIO_W + PRIO_W * clamp01(st * PRIO_K);
            }
        }
    }
    // The confidence is never negative: `pow_pos`.
    out.copy_from_slice(conf);
    ae_detmath::x4::pow_slice(out, 1.2);
    shape(a, b, mean, out);
}

simd_rows! {
    fn jitter_row(y: usize, cell: f32, amount: f64, row: &mut [f64]) {
        for (x, v) in row.iter_mut().enumerate() {
            let n = value_noise((x as f32) / cell, (y as f32) / cell) as f64;
            *v *= 1.0 - amount * n;
        }
    }
}

/// The stretch priority: confidence^1.2 shaped by how
/// much local (blurred) edge mass the pixel's region has
/// relative to the frame mean, optionally jittered by
/// value noise, then blurred by Stretch Width.
fn priority(
    s: &Settings,
    dv: &Derived,
    conf: &[f64],
    mc: &[f64],
    w: usize,
    h: usize,
    workers: usize,
) -> Vec<f64> {
    let blur_a = blur_plane(mc, w, h, dv.prio_sigma, workers);
    let blur_b = blur_plane(conf, w, h, dv.prio_sigma, workers);
    // Both reduction chains start with this halving.
    let mean = reduce_mean(mc, w, h, workers) / reduce_mean(conf, w, h, workers).max(1e-4);
    let [prio] = new_planes(w, h, workers, |y, [out]| {
        let at = y * w..(y + 1) * w;
        priority_row(
            &conf[at.clone()],
            &blur_a[at.clone()],
            &blur_b[at],
            mean,
            out,
        );
        if s.jitter > 1e-4 {
            jitter_row(y, dv.cell_jitter as f32, s.jitter, out);
        }
    });
    blur_plane(&prio, w, h, s.stretch_width, workers)
}

/// P7b/P7c: pick the colour from higher-phi positions
/// toward the edge, then propagate the winners downhill
/// along the radial direction, scores decaying by `tie`
/// per pass. The buffer is (straight RGB, score).
/// Propagation stops early when a pass changes nothing —
/// the pass operator is a pure function of the buffer, so
/// a fixed point stays fixed.
fn stretch(
    dv: &Derived,
    fs: &FieldSet,
    advected: &[[f64; 4]],
    prio: &[f64],
    w: usize,
    h: usize,
    workers: usize,
) -> Vec<Aligned> {
    let px = padded(w, h, workers, |y, out: &mut [Aligned]| {
        pick_row(dv, fs, advected, &prio[y * w..(y + 1) * w], w, h, y, out);
    });
    let taps = StretchTaps::new(dv, fs, w, h, workers);
    propagate(px, &taps, dv.tie, dv.st_steps, workers)
}

simd_rows! {
    /// `w0^2` of the pick's four samples for each pixel of a
    /// row: how much higher phi is at `dist[t]` upstream.
    /// `phi` has spare values behind its last row.
    fn pick_weights(
        phi: &[f64],
        fw: usize,
        fh: usize,
        y: usize,
        dist: [f64; 4],
        r: [&[f64]; 2],
        phi0: &[f64],
        out: &mut [[f64; 4]],
    ) {
        let n = out.len();
        let (rx, ry, phi0) = (&r[0][..n], &r[1][..n], &phi0[..n]);
        assert!(phi.len() > fw * (fh + 1));
        for (x, out) in out.iter_mut().enumerate() {
            for (o, dist) in out.iter_mut().zip(dist) {
                // `Bilerp::at`; a neighbour past the edge has
                // weight 0, whatever is stored there.
                let gx = (x as f64 - rx[x] * dist + 0.5) / FIELD_DIV - 0.5;
                let gy = (y as f64 - ry[x] * dist + 0.5) / FIELD_DIV - 0.5;
                let cx = gx.max(0.0).min((fw - 1) as f64);
                let cy = gy.max(0.0).min((fh - 1) as f64);
                // SAFETY: the coordinates are inside the
                // plane, and so are the next column and row
                // with the spare values.
                let (ix, iy, at) = unsafe {
                    let ix = cx.to_int_unchecked::<i32>();
                    let iy = cy.to_int_unchecked::<i32>();
                    (ix, iy, move |o: usize| {
                        *phi.get_unchecked(iy as usize * fw + ix as usize + o)
                    })
                };
                let (tx, ty) = (cx - ix as f64, cy - iy as f64);
                let v = at(0) * ((1.0 - tx) * (1.0 - ty))
                    + at(1) * (tx * (1.0 - ty))
                    + at(fw) * ((1.0 - tx) * ty)
                    + at(fw + 1) * (tx * ty);
                let w0 = clamp01((v - phi0[x]) * PICK_GAIN);
                *o = w0 * w0;
            }
        }
    }
}

/// Row y of the stretch buffer before the propagation: the
/// colour found upstream, and the priority.
#[allow(clippy::too_many_arguments)]
fn pick_row(
    dv: &Derived,
    fs: &FieldSet,
    advected: &[[f64; 4]],
    prio: &[f64],
    w: usize,
    h: usize,
    y: usize,
    out: &mut [Aligned],
) {
    let up = |p: &[f64]| {
        let mut row = vec![0.0; w];
        upsample_row(p, fs, y, &mut row);
        row
    };
    let (rx, ry, phi0) = (up(&fs.r[0]), up(&fs.r[1]), up(&fs.b[1]));
    let dist = [1.0, 2.0, 3.0, 4.0].map(|t| dv.pick_range * t * 0.25);
    let mut weights = vec![[0.0; 4]; w];
    pick_weights(
        &fs.b[1],
        fs.fw,
        fs.fh,
        y,
        dist,
        [&rx, &ry],
        &phi0,
        &mut weights,
    );
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was checked above.
        unsafe { avx2::pick_colors(advected, w, h, y, dist, [&rx, &ry], &weights, prio, out) };
        return;
    }
    for (x, out) in out.iter_mut().enumerate() {
        let own = straight_of(advected[y * w + x]);
        let mut acc = [own[0] * PICK_OWN, own[1] * PICK_OWN, own[2] * PICK_OWN];
        let mut wsum = PICK_OWN;
        for (wgt, dist) in weights[x].into_iter().zip(dist) {
            if wgt > 0.0 {
                let q = (x as f64 - rx[x] * dist, y as f64 - ry[x] * dist);
                let cs = straight_of(sample_rgba(advected, w, h, q.0, q.1));
                acc[0] += cs[0] * wgt;
                acc[1] += cs[1] * wgt;
                acc[2] += cs[2] * wgt;
                wsum += wgt;
            }
        }
        *out = Aligned([acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, prio[x]]);
    }
}

/// Colour and score where no vector straddles two cache
/// lines.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Aligned([f64; 4]);

/// Pixels next to each other that the propagation looks at
/// together: one bit of a mask.
const CELL: usize = 4;

/// Where each pixel pulls from in every propagation pass:
/// the radial field and the step are fixed, so the bilinear
/// taps are computed once, with sample_rgba's exact
/// arithmetic.
struct StretchTaps {
    w: usize,
    h: usize,
    /// The upper left texel, in the [`padded`] buffers.
    at: Vec<u32>,
    tx: Vec<f64>,
    ty: Vec<f64>,
    /// How many cells and rows away the farthest texel is.
    reach: [usize; 2],
}

impl StretchTaps {
    fn new(dv: &Derived, fs: &FieldSet, w: usize, h: usize, workers: usize) -> Self {
        // The positions first, cut to the frame.
        let [mut tx, mut ty] = new_planes(w, h, workers, |y, [tx, ty]| {
            upsample_row(&fs.r[0], fs, y, tx);
            upsample_row(&fs.r[1], fs, y, ty);
            tap_positions(y, dv.st_step_px, w, h, tx, ty);
        });
        let far = [0; 2].map(AtomicUsize::new);
        let [at] = new_planes(w, h, workers, |y, [at]| {
            let row = y * w..(y + 1) * w;
            let mut row_far = [0; 2];
            tap_texels(y, w + 1, &tx[row.clone()], &ty[row], at, &mut row_far);
            for (far, row_far) in far.iter().zip(row_far) {
                far.fetch_max(row_far as usize, Ordering::Relaxed);
            }
        });
        for t in [&mut tx, &mut ty] {
            for_each_row_chunk(t, w, workers, |_, rows| fractions(rows));
        }
        let [cols, rows] = far.map(AtomicUsize::into_inner);
        Self {
            w,
            h,
            at,
            tx,
            ty,
            reach: [cols.div_ceil(CELL), rows],
        }
    }
}

simd_rows! {
    /// Row y's radial directions to upstream positions.
    fn tap_positions(y: usize, step: f64, w: usize, h: usize, px: &mut [f64], py: &mut [f64]) {
        for (x, (px, py)) in px.iter_mut().zip(py).enumerate() {
            *px = (x as f64 - *px * step).max(0.0).min((w - 1) as f64);
            *py = (y as f64 - *py * step).max(0.0).min((h - 1) as f64);
        }
    }
}

simd_rows! {
    /// Row y's upper left texels, and how many columns and
    /// rows the farthest texel is away.
    fn tap_texels(
        y: usize,
        stride: usize,
        px: &[f64],
        py: &[f64],
        at: &mut [u32],
        far: &mut [i32; 2],
    ) {
        let y = y as i32;
        for (x, ((at, px), py)) in at.iter_mut().zip(px).zip(py).enumerate() {
            // SAFETY: the positions are inside the frame.
            let (ix, iy) =
                unsafe { (px.to_int_unchecked::<i32>(), py.to_int_unchecked::<i32>()) };
            *at = (iy * stride as i32 + ix) as u32;
            let x = x as i32;
            far[0] = far[0].max(x - ix).max(ix + 1 - x);
            far[1] = far[1].max(y - iy).max(iy + 1 - y);
        }
    }
}

simd_rows! {
    /// Positions (from 0 on) to their fractions.
    fn fractions(row: &mut [f64]) {
        for v in row {
            // SAFETY: a position in the frame.
            *v -= unsafe { v.to_int_unchecked::<i32>() } as f64;
        }
    }
}

/// The stretch buffer of the propagation: (straight) colour
/// and score per pixel, [`padded`].
///
/// Pass n reads side n % 2 and writes the other one. All
/// that differs between the two are the pixels the last
/// pass raised, so whoever writes at least those has a
/// whole new side.
struct Sides {
    px: [*mut Aligned; 2],
    /// Per side, row by row, the cells the pass that wrote
    /// the side raised pixels of.
    raised: [*mut u64; 2],
    /// `u64`s of a row of `raised`.
    words: usize,
}

// SAFETY: who may touch which rows when is up to `propagate`.
unsafe impl Sync for Sides {}

/// Widens the set bits by `by` places both ways.
fn widen(bits: &mut [u64], mut by: usize) {
    let mut have = 0;
    while by > 0 {
        // Runs of 2 have + 1 bits, shifted without a gap.
        let s = by.min(2 * have + 1).min(63);
        let mut below = 0;
        for i in 0..bits.len() {
            let above = bits.get(i + 1).copied().unwrap_or(0);
            let b = bits[i];
            bits[i] = b | b << s | below >> (64 - s) | b >> s | above << (64 - s);
            below = b;
        }
        have += s;
        by -= s;
    }
}

/// Up to `steps` propagation passes: a pixel takes over the
/// blend of its upstream taps where that one's decayed score
/// beats its own. The buffer comes and goes [`padded`].
///
/// All pixels of a pass see the previous pass. Where
/// nothing changed upstream in the previous pass the blend
/// is the one already compared then, so only cells near
/// a raised one are looked at.
///
/// A pass reads far more than the caches hold. So several
/// passes sweep over the frame together, each one `reach`
/// rows behind the one before: what it needs is computed
/// then, and what it overwrites is no longer needed.
fn propagate(
    start: Vec<Aligned>,
    taps: &StretchTaps,
    tie: f64,
    steps: i32,
    workers: usize,
) -> Vec<Aligned> {
    /// Passes per sweep.
    const SWEEP: usize = 16;
    /// Cells of a row that go through a sweep together.
    const BLOCK: usize = 128;
    let (h, reach, steps) = (taps.h, taps.reach[1], steps.max(0) as usize);
    let cells = taps.w.div_ceil(CELL);
    let words = cells.div_ceil(64);
    let blocks = cells.div_ceil(BLOCK);
    let mut px = [start, Vec::new()];
    px[1].reserve_exact(px[0].len());
    // As if pass 0 had raised all: pass 1 writes all.
    let mut raised = [!0, 0].map(|v| vec![v; words * h]);
    let sides = Sides {
        px: px.each_mut().map(|px| px.as_mut_ptr()),
        raised: raised.each_mut().map(|r| r.as_mut_ptr()),
        words,
    };
    // Every strand of rows is one worker's; at its ends each
    // pass stops `reach` rows earlier than the one before.
    // What is left out around them comes afterwards.
    let strands = if workers > 1 { (2 * workers).min(h) } else { 1 };
    let end = |n: usize| n * h / strands;
    let fit = match strands {
        1 => SWEEP,
        _ => SWEEP.min((h / strands).div_ceil(2 * reach)),
    };
    let mut done = 0;
    while done < steps {
        let passes = fit.min(steps - done);
        let changed = AtomicBool::new(false);
        // The part of a column of blocks pass i works on.
        let part = |block: usize, i: usize| {
            let late = i * taps.reach[0];
            let from = (block * BLOCK).saturating_sub(late);
            let to = ((block + 1) * BLOCK).saturating_sub(late);
            from..if block == blocks - 1 { cells } else { to }
        };
        let pull = |i: usize, y: usize, cells: std::ops::Range<usize>| {
            // SAFETY: the texels in reach are as pass
            // `done + i` needs them, and nobody reads these
            // cells on the side it writes (see above).
            let any = unsafe { pull_row(&sides, taps, tie, done + i, y, cells) };
            if any && i == passes - 1 {
                changed.store(true, Ordering::Relaxed);
            }
        };
        for_each_row_range(strands, workers, |range| {
            for (n, block) in range.flat_map(|n| (0..blocks).map(move |b| (n, b))) {
                let (first, last) = (end(n), end(n + 1));
                for front in first..last + reach * (passes - 1) {
                    for i in 0..passes {
                        let late = i * reach;
                        let from = if n == 0 { 0 } else { first + late };
                        let to = if n == strands - 1 { h } else { last - late };
                        if (from + late..to + late).contains(&front) {
                            pull(i, front - late, part(block, i));
                        }
                    }
                }
            }
        });
        for_each_row_range(strands - 1, workers, |range| {
            for (n, block) in range.flat_map(|n| (0..blocks).map(move |b| (n, b))) {
                let middle = end(n + 1);
                for i in 1..passes {
                    for y in middle - i * reach..middle + i * reach {
                        pull(i, y, part(block, i));
                    }
                }
            }
        });
        done += passes;
        if !changed.load(Ordering::Relaxed) {
            break;
        }
    }
    let [even, odd] = px;
    if done % 2 == 0 {
        return even;
    }
    let mut odd = odd;
    // SAFETY: the first pass wrote all of it.
    unsafe { odd.set_len(even.len()) };
    odd
}

/// Pass n for some cells of row y. Returns whether it raised
/// a pixel.
///
/// # Safety
/// The texels in reach must be on the side the pass reads as
/// the pass before left them, and nobody may use the cells
/// on the other side.
unsafe fn pull_row(
    sides: &Sides,
    taps: &StretchTaps,
    tie: f64,
    n: usize,
    y: usize,
    cells: std::ops::Range<usize>,
) -> bool {
    let (w, h) = (taps.w, taps.h);
    let [far_cells, far_rows] = taps.reach;
    let (from, to) = (n % 2, (n + 1) % 2);
    // The cells that pull from a raised one, or more.
    let first_word = cells.start.saturating_sub(far_cells) / 64;
    let words = first_word..(cells.end + far_cells).div_ceil(64).min(sides.words);
    // At most a block, what a sweep shifts it (the passes
    // together pull from 4000 pixels away), and the reach.
    let mut near = [0u64; 64];
    let near = &mut near[..words.len()];
    let mut any = 0;
    for y in y.saturating_sub(far_rows)..(y + far_rows + 1).min(h) {
        let before = sides.raised[from].add(y * sides.words + words.start);
        for (i, to) in near.iter_mut().enumerate() {
            *to |= *before.add(i);
            any |= *to;
        }
    }
    if any != 0 {
        widen(near, far_cells);
    }
    let row = y * w..(y + 1) * w;
    let first = y * (w + 1);
    let pull = Pull {
        px: sides.px[from],
        stride: w + 1,
        own: sides.px[from].add(first),
        to: sides.px[to].add(first),
        at: &taps.at[row.clone()],
        tx: &taps.tx[row.clone()],
        ty: &taps.ty[row],
        tie,
    };
    #[cfg(target_arch = "x86_64")]
    let simd = std::is_x86_feature_detected!("avx2");
    any = 0;
    for word in cells.start / 64..cells.end.div_ceil(64) {
        // Of the word only the bits of `cells`.
        let low = cells.start.saturating_sub(64 * word);
        let high = 64 - (cells.end - 64 * word).min(64);
        let ours = !0 << low & !0 >> high;
        let near = near[word - words.start] & ours;
        let out = &mut *sides.raised[to].add(y * sides.words + word);
        *out &= !ours;
        if near == 0 {
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if simd {
            let bits = avx2::pull_cells(&pull, 64 * word, near);
            *out |= bits;
            any |= bits;
            continue;
        }
        let bits = pull.cells(64 * word, near);
        *out |= bits;
        any |= bits;
    }
    // The last column and row have a copy.
    if cells.end * CELL >= w {
        *pull.to.add(w) = *pull.to.add(w - 1);
    }
    if y == h - 1 {
        let columns = cells.start * CELL..if cells.end * CELL >= w {
            w + 1
        } else {
            cells.end * CELL
        };
        let last = pull.to.add(columns.start);
        std::ptr::copy_nonoverlapping(last, last.add(w + 1), columns.len());
    }
    any != 0
}

/// A row to pull colours and scores for.
struct Pull<'a> {
    /// The side to read, and the row there and on the side
    /// to write.
    px: *const Aligned,
    stride: usize,
    own: *const Aligned,
    to: *mut Aligned,
    at: &'a [u32],
    tx: &'a [f64],
    ty: &'a [f64],
    tie: f64,
}

impl Pull<'_> {
    /// The columns of the cells from `first` on whose bits
    /// are set. Bits past the row's end have none.
    #[inline(always)]
    fn columns(
        &self,
        first: usize,
        mut bits: u64,
    ) -> impl Iterator<Item = (u32, std::ops::Range<usize>)> {
        let w = self.at.len();
        std::iter::from_fn(move || {
            let bit = bits.trailing_zeros();
            let x = (first + bit as usize) * CELL;
            if bits == 0 || x >= w {
                return None;
            }
            bits &= bits - 1;
            Some((bit, x..(x + CELL).min(w)))
        })
    }

    /// Writes the pixels of up to 64 cells; returns the
    /// cells with a raised one.
    ///
    /// # Safety
    /// See [`pull_row`].
    unsafe fn cells(&self, first: usize, bits: u64) -> u64 {
        let mut raised = 0;
        for (bit, columns) in self.columns(first, bits) {
            for x in columns {
                let p = self.px.add(self.at[x] as usize);
                let (p00, p10) = ((*p).0, (*p.add(1)).0);
                let (p01, p11) = ((*p.add(self.stride)).0, (*p.add(self.stride + 1)).0);
                let (tx, ty) = (self.tx[x], self.ty[x]);
                let mut up = [0.0; 4];
                for ch in 0..4 {
                    up[ch] = (p00[ch] * (1.0 - tx) + p10[ch] * tx) * (1.0 - ty)
                        + (p01[ch] * (1.0 - tx) + p11[ch] * tx) * ty;
                }
                up[3] -= self.tie;
                let own = (*self.own.add(x)).0;
                let beaten = up[3] > own[3];
                *self.to.add(x) = Aligned(if beaten { up } else { own });
                raised |= (beaten as u64) << bit;
            }
        }
        raised
    }
}

simd_rows! {
    /// P7d Composite: where the propagated score clears the
    /// gate, blend the (straight) stretch colour in and pull
    /// the alpha toward 1 — the original's blend, verbatim.
    fn composite(s: &Settings, dv: &Derived, stretch_buf: &[Aligned], advected: &mut [[f64; 4]]) {
        for (a, Aligned(st)) in advected.iter_mut().zip(stretch_buf) {
            let k = if st[3] >= dv.gate_c { s.stretch } else { 0.0 };
            *a = [
                lerp(a[0], st[0], k),
                lerp(a[1], st[1], k),
                lerp(a[2], st[2], k),
                lerp(a[3], 1.0, k),
            ];
        }
    }
}

// ---------------------------------------------------------------------------
// Post (P8)

// ---------------------------------------------------------------------------
// Lane-parallel post traces (2026-11-28 line_glow round)
//
// The post pass (glow + LIC line drawing) walks ~800
// steps per pixel at the original's constants and was
// ~96% of a line_glow render. The scalar walk was
// latency-bound (two interleaved serial chains per pixel)
// and spent most of each step in its f64 sample closures
// and libm calls (baseline x86-64 has no SSE4.1 `round`,
// so every `floor` was a function call).
//
// Here PT_PIX pixels are traced together, forward and
// backward, as PT_LANES independent lanes held in plain
// arrays and advanced in lockstep by simple per-lane
// loops. The `avx2` module has the same walks with
// intrinsics: its lanes perform the same IEEE operations
// (Rust never contracts to FMA), so the result does not
// depend on the CPU.
//
// Exactness split:
// - The TRAJECTORIES are bit-identical to the scalar
//   walk: the per-step field fetch uses Bilerp's exact
//   texel selection and weight arithmetic, and the turn
//   is turn_dir32's arithmetic operation for operation
//   (lanes needing its fallback branches are recomputed
//   by turn_dir32 itself). Positions and the walked
//   length stay f64.
// - The SAMPLES are approximated in f32 (they never feed
//   back into a trajectory, so there is no chaotic
//   amplification): glow reads an f32 copy of the
//   composite with f32 bilinear weights; the line noise
//   takes phi_n from an f32 copy (fetched with the
//   step's own taps), and its
//   phi_n^0.7 seed uses a polynomial pow (pow07_walk32,
//   ~3e-7 relative) instead of ae_detmath::pow; the
//   weighted sums accumulate in f32 and are divided by
//   the exact f64 weight total.

/// Pixels traced together by the post pass.
const PT_PIX: usize = 16;
/// Lanes per post group: each pixel forward and backward.
const PT_LANES: usize = 2 * PT_PIX;

/// Bilinear taps for L lanes: texel indices and weights,
/// with Bilerp::at's exact arithmetic (clamp to the
/// texture, floor, f64 weights; the walk rounds the
/// weights to f32 as the lanes' f32 state needs them).
struct Taps<const L: usize> {
    i00: [u32; L],
    i10: [u32; L],
    i01: [u32; L],
    i11: [u32; L],
    w00: [f32; L],
    w10: [f32; L],
    w01: [f32; L],
    w11: [f32; L],
}

/// Taps at texture-index coordinates (gx, gy) of a
/// w x h texture, stored [`padded`].
#[inline(always)]
fn taps_at<const L: usize>(w: usize, h: usize, gx: &[f64; L], gy: &[f64; L]) -> Taps<L> {
    let stride = w as i32 + 1;
    let wm1 = (w - 1) as f64;
    let hm1 = (h - 1) as f64;
    let wi = w as i32;
    let hi = h as i32;
    let mut t = Taps {
        i00: [0; L],
        i10: [0; L],
        i01: [0; L],
        i11: [0; L],
        w00: [0.0; L],
        w10: [0.0; L],
        w01: [0.0; L],
        w11: [0.0; L],
    };
    for l in 0..L {
        // Bilerp::at's clamp (the identity in frame), as
        // plain compare-selects so it vectorises (f64
        // max/min carry NaN rules that do not). NaN fails
        // the first test and becomes 0, where Bilerp::at
        // kept NaN and its `as usize` then made it 0 —
        // the same texel either way.
        let cx = if gx[l] > 0.0 { gx[l] } else { 0.0 };
        let cx = if cx < wm1 { cx } else { wm1 };
        let cy = if gy[l] > 0.0 { gy[l] } else { 0.0 };
        let cy = if cy < hm1 { cy } else { hm1 };
        // SAFETY: cx, cy are clamped to [0, w - 1] /
        // [0, h - 1] (NaN already mapped to 0), so finite
        // and in i32 range; for these non-negative values
        // truncation is the floor (the saturating `as`
        // would not vectorise).
        let ix: i32 = unsafe { cx.to_int_unchecked() };
        let iy: i32 = unsafe { cy.to_int_unchecked() };
        let tx = cx - ix as f64;
        let ty = cy - iy as f64;
        let ix1 = (ix + 1).min(wi - 1);
        let iy1 = (iy + 1).min(hi - 1);
        let r0 = iy * stride;
        let r1 = iy1 * stride;
        t.i00[l] = (r0 + ix) as u32;
        t.i10[l] = (r0 + ix1) as u32;
        t.i01[l] = (r1 + ix) as u32;
        t.i11[l] = (r1 + ix1) as u32;
        t.w00[l] = ((1.0 - tx) * (1.0 - ty)) as f32;
        t.w10[l] = (tx * (1.0 - ty)) as f32;
        t.w01[l] = ((1.0 - tx) * ty) as f32;
        t.w11[l] = (tx * ty) as f32;
    }
    t
}

/// Taps into the half-resolution field textures for
/// FULL-resolution positions (FieldSet::bilerp's
/// Scale(0.5) alignment).
#[inline(always)]
fn field_taps<const L: usize>(fs: &FieldSet, x: &[f64; L], y: &[f64; L]) -> Taps<L> {
    let mut gx = [0.0; L];
    let mut gy = [0.0; L];
    for l in 0..L {
        gx[l] = (x[l] + 0.5) / FIELD_DIV - 0.5;
        gy[l] = (y[l] + 0.5) / FIELD_DIV - 0.5;
    }
    taps_at(fs.fw, fs.fh, &gx, &gy)
}

/// The channels of the walk texture at L taps, blended
/// in the order of Bilerp::get.
#[inline(always)]
fn fetch_walk<const L: usize>(tex: &[WalkTexel], t: &Taps<L>) -> [[f32; L]; 4] {
    std::array::from_fn(|ch| fetch(t, |i| tex[i].0[ch]))
}

#[inline(always)]
fn fetch<const L: usize>(t: &Taps<L>, get: impl Fn(usize) -> f32) -> [f32; L] {
    std::array::from_fn(|l| {
        get(t.i00[l] as usize) * t.w00[l]
            + get(t.i10[l] as usize) * t.w10[l]
            + get(t.i01[l] as usize) * t.w01[l]
            + get(t.i11[l] as usize) * t.w11[l]
    })
}

/// turn_dir32 over L lanes: the same operations in the
/// same order, with its branches as selects. Lanes that
/// reach either of turn_dir32's fallbacks (|turn| > 1.6:
/// detmath sin/cos; renormalisation outside the
/// first-order window) are recomputed by turn_dir32
/// itself, so every lane's result is turn_dir32's.
#[inline(always)]
fn turn_lanes<const L: usize>(
    dx: &mut [f32; L],
    dy: &mut [f32; L],
    fx: &[f32; L],
    fy: &[f32; L],
    curl: &[f32; L],
    hstep: f32,
    curvature: f32,
) {
    let mut nx = [0.0f32; L];
    let mut ny = [0.0f32; L];
    let mut bad = [false; L];
    for l in 0..L {
        let (d0, d1) = (dx[l], dy[l]);
        let flip = fx[l] * d0 + fy[l] * d1 < 0.0;
        let f0 = if flip { -fx[l] } else { fx[l] };
        let f1 = if flip { -fy[l] } else { fy[l] };
        let cross = d0 * f1 - d1 * f0;
        let dot = d0 * f0 + d1 * f1;
        let side = if cross > 0.0 {
            std::f32::consts::FRAC_PI_2
        } else if cross < 0.0 {
            -std::f32::consts::FRAC_PI_2
        } else {
            0.0
        };
        let ang = if dot > 1e-6 {
            atan_walk32_lane(cross / dot)
        } else {
            side
        };
        let turn = ALIGN as f32 * ang + curvature * curl[l] * hstep * 0.09;
        let (s, c) = sin_cos_walk32(turn);
        let n0 = d0 * c - d1 * s;
        let n1 = d0 * s + d1 * c;
        let len2 = n0 * n0 + n1 * n1;
        let dev = len2 - 1.0;
        let r = 1.0 - 0.5 * dev;
        nx[l] = n0 * r;
        ny[l] = n1 * r;
        // `!(x <= k)` so NaN takes the scalar path too.
        bad[l] = !(turn.abs() <= 1.6) | !(dev.abs() <= 1e-2);
    }
    let mut any = false;
    for &b in &bad {
        any |= b;
    }
    if any {
        for l in 0..L {
            if bad[l] {
                (nx[l], ny[l]) =
                    turn_dir32((dx[l], dy[l]), (fx[l], fy[l]), curl[l], hstep, curvature);
            }
        }
    }
    *dx = nx;
    *dy = ny;
}

/// atan_walk32 without branches (selects): the |t| > 1
/// reciprocal branch and the sign are applied around ONE
/// reduced evaluation. Bit-identical to atan_walk32: for
/// |t| <= 1 it evaluated reduced(t / (1 + s)) on the
/// signed argument, and both the division and the odd
/// polynomial are exactly sign-symmetric in IEEE
/// arithmetic, so evaluating on |t| and restoring the
/// sign gives the same bits.
#[inline(always)]
fn atan_walk32_lane(t: f32) -> f32 {
    let ta = t.abs();
    let s = (1.0 + t * t).sqrt();
    let big = ta > 1.0;
    let num = if big { 1.0 } else { ta };
    let den = if big { ta + s } else { 1.0 + s };
    let z = num / den;
    let u = z * z;
    let p = 1.0
        + u * (-1.0 / 3.0
            + u * (1.0 / 5.0
                + u * (-1.0 / 7.0 + u * (1.0 / 9.0 + u * (-1.0 / 11.0 + u * (1.0 / 13.0))))));
    let r = 2.0 * z * p;
    let a = if big {
        std::f32::consts::FRAC_PI_2 - r
    } else {
        r
    };
    a.copysign(t)
}

/// x^0.7 for x in [0, 1] (the line noise's phi_n seed),
/// f32, branch-free: ln via the exponent split and the
/// atanh series on the mantissa reduced to
/// [sqrt(1/2), sqrt(2)), exp via Cody-Waite reduction and
/// a degree-6 polynomial. Measured against f64 pow:
/// absolute error < 2e-7, relative < 5e-7 for x >= 1e-3
/// and < 4e-6 down to 1e-20 (there the f32 rounding of
/// the log-domain argument, |0.7 ln x| ~ 32, dominates;
/// the values themselves are ~1e-14). 0 for x <= 0
/// (pow_pos's guard), and inputs under 1e-20 — whose
/// true result is below 1e-14 — return that tiny
/// number's power rather than reaching denormals.
#[inline(always)]
fn pow07_walk32(x: f32) -> f32 {
    const SQRT2: f32 = std::f32::consts::SQRT_2;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xs = x.max(1e-20);
    let bits = xs.to_bits() as i32;
    let e0 = (bits >> 23) - 127;
    let m0 = f32::from_bits(((bits & 0x007f_ffff) | 0x3f80_0000) as u32);
    let big = m0 > SQRT2;
    let m = if big { m0 * 0.5 } else { m0 };
    let e = if big { e0 + 1 } else { e0 };
    let sr = (m - 1.0) / (m + 1.0);
    let s2 = sr * sr;
    let ln_m = 2.0
        * sr
        * (1.0 + s2 * (1.0 / 3.0 + s2 * (1.0 / 5.0 + s2 * (1.0 / 7.0 + s2 * (1.0 / 9.0)))));
    let ef = e as f32;
    let y = 0.7 * (ef * LN2_HI + (ef * LN2_LO + ln_m));
    let n = (y * std::f32::consts::LOG2_E + 0.5).floor();
    let r = (y - n * LN2_HI) - n * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    // SAFETY: n = floor(y log2 e + 1/2) with y in
    // [0.7 ln 1e-20, 0] ~ [-32.3, 0], so n is a finite
    // integer in [-47, 0] (the saturating `as` costs a
    // compare-and-select chain per lane).
    let ni: i32 = unsafe { n.to_int_unchecked() };
    let scale = f32::from_bits(((ni + 127) << 23) as u32);
    if x > 0.0 {
        p * scale
    } else {
        0.0
    }
}

/// The line trace's sample (line_noise) in f32, with
/// phi_n given (fetched with the step's own field taps)
/// and `cell` = grain.max(0.6) rounded to f32, as
/// line_noise rounds it.
#[inline(always)]
fn line_noise32(x: f64, y: f64, phi_n: f32, cell: f32) -> f32 {
    let z = (value_noise((x as f32) / cell, (y as f32) / cell) - 0.5) / 0.19;
    let seed = pow07_walk32(phi_n.clamp(0.0, 1.0));
    let k = (1.0 - SEED_EDGE as f32) + SEED_EDGE as f32 * (0.25 + 0.75 * seed);
    (z * k) * 0.5 + 0.5
}

/// The glow trace's sample over L lanes: the highlight
/// (luma above 0.55, ramped over 0.45) of the composite,
/// bilinear at full resolution from its f32 copy.
#[inline(always)]
fn glow_sample<const L: usize>(
    img: &[[f32; 4]],
    w: usize,
    h: usize,
    x: &[f64; L],
    y: &[f64; L],
) -> [[f32; L]; 3] {
    let t = taps_at(w, h, x, y);
    let col: [[f32; L]; 3] = std::array::from_fn(|ch| fetch(&t, |i| img[i][ch]));
    let mut out = [[0.0f32; L]; 3];
    for l in 0..L {
        let lum = 0.2126 * col[0][l] + 0.7152 * col[1][l] + 0.0722 * col[2][l];
        let hl = ((lum - 0.55) / 0.45).clamp(0.0, 1.0);
        for ch in 0..3 {
            out[ch][l] = hl * col[ch][l];
        }
    }
    out
}

/// Per-trace constants shared by a render's groups.
struct TraceSpec {
    steps: usize,
    hstep: f64,
    /// The cosine falloff per step, rounded to f32.
    weights: Vec<f32>,
    /// 1 + the sum of the f64 weights, summed in
    /// post_trace_pair's order (the weighted average's
    /// exact denominator).
    wsum: f64,
}

impl TraceSpec {
    fn new(steps: i32, hstep: f64) -> Self {
        let w64: Vec<f64> = (0..steps)
            .map(|i| {
                0.5 + 0.5
                    * ae_detmath::sin_cos(std::f64::consts::PI * (i + 1) as f64 / steps as f64).1
            })
            .collect();
        let mut wsum = 1.0;
        for &v in &w64 {
            wsum += v;
        }
        Self {
            steps: steps.max(0) as usize,
            hstep,
            weights: w64.iter().map(|&v| v as f32).collect(),
            wsum,
        }
    }
}

/// The lanes' start state for a group: lane l traces
/// pixel l % PT_PIX, forward for l < PT_PIX and backward
/// above. The start direction comes from the f64 field
/// (one sample per pixel), as in post_trace_pair.
#[inline(always)]
fn trace_starts(
    from: &Starts,
    xs: &[usize; PT_PIX],
    y: usize,
) -> (
    [f64; PT_LANES],
    [f64; PT_LANES],
    [f32; PT_LANES],
    [f32; PT_LANES],
    [f32; PT_LANES],
) {
    let mut px = [0.0; PT_LANES];
    let mut py = [0.0; PT_LANES];
    let mut dx = [0.0f32; PT_LANES];
    let mut dy = [0.0f32; PT_LANES];
    let mut sign = [0.0f32; PT_LANES];
    for k in 0..PT_PIX {
        let x = xs[k];
        let i = from.at(x, y);
        let (ax, ay) = (from.dir[0][i] as f32, from.dir[1][i] as f32);
        px[k] = x as f64;
        py[k] = y as f64;
        dx[k] = ax;
        dy[k] = ay;
        sign[k] = 1.0;
        px[k + PT_PIX] = x as f64;
        py[k + PT_PIX] = y as f64;
        dx[k + PT_PIX] = -ax;
        dy[k + PT_PIX] = -ay;
        sign[k + PT_PIX] = -1.0;
    }
    (px, py, dx, dy, sign)
}

/// One walk step for all lanes: fetch the field at the
/// current positions, turn, advance (f64 positions).
/// Returns the fetched channels (the line trace reads
/// phi_n from them) and adds each step length to `plen`.
#[inline(always)]
fn trace_step(
    fs: &FieldSet,
    px: &mut [f64; PT_LANES],
    py: &mut [f64; PT_LANES],
    dx: &mut [f32; PT_LANES],
    dy: &mut [f32; PT_LANES],
    sign: &[f32; PT_LANES],
    plen: &mut [f64; PT_LANES],
    hstep: f64,
    curvature32: f32,
) {
    let t = field_taps(fs, px, py);
    let a = fetch_walk(&fs.w32, &t);
    let mut fx = [0.0f32; PT_LANES];
    let mut fy = [0.0f32; PT_LANES];
    for l in 0..PT_LANES {
        fx[l] = sign[l] * a[0][l];
        fy[l] = sign[l] * a[1][l];
    }
    turn_lanes(dx, dy, &fx, &fy, &a[3], hstep as f32, curvature32);
    for l in 0..PT_LANES {
        let sl = hstep * a[2][l] as f64;
        px[l] += dx[l] as f64 * sl;
        py[l] += dy[l] as f64 * sl;
        plen[l] += sl;
    }
}

/// Glow traces of PT_PIX pixels (row y, columns xs):
/// per pixel the forward and backward weighted averages.
#[inline(always)]
fn glow_group(
    fs: &FieldSet,
    from: &Starts,
    img: &[[f32; 4]],
    w: usize,
    h: usize,
    xs: &[usize; PT_PIX],
    y: usize,
    spec: &TraceSpec,
    curvature32: f32,
) -> [[[f64; 3]; 2]; PT_PIX] {
    let (mut px, mut py, mut dx, mut dy, sign) = trace_starts(from, xs, y);
    let mut plen = [0.0; PT_LANES];
    let mut acc = glow_sample(img, w, h, &px, &py);
    for i in 0..spec.steps {
        trace_step(
            fs,
            &mut px,
            &mut py,
            &mut dx,
            &mut dy,
            &sign,
            &mut plen,
            spec.hstep,
            curvature32,
        );
        let v = glow_sample(img, w, h, &px, &py);
        let wgt = spec.weights[i];
        for ch in 0..3 {
            for l in 0..PT_LANES {
                acc[ch][l] += v[ch][l] * wgt;
            }
        }
    }
    std::array::from_fn(|k| {
        let f = std::array::from_fn(|ch| acc[ch][k] as f64 / spec.wsum);
        let b = std::array::from_fn(|ch| acc[ch][k + PT_PIX] as f64 / spec.wsum);
        [f, b]
    })
}

/// LIC line traces of PT_PIX pixels: per pixel the
/// forward and backward (weighted average, walked
/// length). The sample at each position takes phi_n from
/// the same field fetch the next step turns with, so a
/// trace of n steps fetches the field n + 1 times.
#[inline(always)]
fn line_group(
    fs: &FieldSet,
    from: &Starts,
    xs: &[usize; PT_PIX],
    y: usize,
    spec: &TraceSpec,
    cell: f32,
    curvature32: f32,
) -> [[(f64, f64); 2]; PT_PIX] {
    let (mut px, mut py, mut dx, mut dy, sign) = trace_starts(from, xs, y);
    let mut plen = [0.0; PT_LANES];
    let mut acc = [0.0f32; PT_LANES];
    let hstep32 = spec.hstep as f32;
    let mut i = 0;
    loop {
        let t = field_taps(fs, &px, &py);
        let a = fetch_walk(&fs.w32, &t);
        let phi: [f32; PT_LANES] = std::array::from_fn(|l| {
            let q = fs.phi32[t.i00[l] as usize];
            q[0] * t.w00[l] + q[1] * t.w10[l] + q[2] * t.w01[l] + q[3] * t.w11[l]
        });
        let wgt = if i == 0 { 1.0 } else { spec.weights[i - 1] };
        for l in 0..PT_LANES {
            acc[l] += line_noise32(px[l], py[l], phi[l], cell) * wgt;
        }
        if i == spec.steps {
            break;
        }
        let mut fx = [0.0f32; PT_LANES];
        let mut fy = [0.0f32; PT_LANES];
        for l in 0..PT_LANES {
            fx[l] = sign[l] * a[0][l];
            fy[l] = sign[l] * a[1][l];
        }
        turn_lanes(&mut dx, &mut dy, &fx, &fy, &a[3], hstep32, curvature32);
        for l in 0..PT_LANES {
            let sl = spec.hstep * a[2][l] as f64;
            px[l] += dx[l] as f64 * sl;
            py[l] += dy[l] as f64 * sl;
            plen[l] += sl;
        }
        i += 1;
    }
    std::array::from_fn(|k| {
        [
            (acc[k] as f64 / spec.wsum, plen[k]),
            (acc[k + PT_PIX] as f64 / spec.wsum, plen[k + PT_PIX]),
        ]
    })
}

/// What the post pass reads besides its input: glow
/// (highlight LIC along the field, screen-blended), line
/// drawing (LIC of phi-seeded value noise), preserve, and
/// the final premultiply clamp.
struct Post<'a> {
    s: &'a Settings,
    fs: &'a FieldSet,
    /// The untouched premultiplied source.
    src: &'a [[f64; 4]],
    w: usize,
    h: usize,
    /// The traces' falloff tables and exact weight totals,
    /// built once per render; `None` where the pass is off.
    glow: Option<TraceSpec>,
    line: Option<TraceSpec>,
    /// The glow traces sample the composite through an f32
    /// copy (half the memory traffic of the f64 buffer),
    /// stored [`padded`].
    img32: Vec<[f32; 4]>,
    /// Where that copy is too dark to glow; a missing map
    /// skips nothing.
    dark: Option<TileMap>,
    curvature32: f32,
    cell32: f32,
    /// The line noise's hashes, where that saves work.
    lattice: Option<Lattice>,
    /// Allow the AVX2 build (false forces the baseline
    /// build; a test pins that both give the same pixels).
    simd: bool,
}

/// The hashes at the corners of every cell of the line
/// noise on the frame: left, right, and the same below.
struct Lattice {
    /// Cells per row.
    stride: usize,
    cells: Vec<[f32; 4]>,
}

/// Cells up to which the hashes are worked out in advance.
const LATTICE_MAX: usize = 3 << 20;

impl Lattice {
    /// `None` if the cells are too many.
    fn new(w: usize, h: usize, cell: f32, workers: usize) -> Option<Self> {
        // A position on the frame, divided, may round up.
        let [stride, rows] = [w, h].map(|n| (n as f64 / cell as f64) as usize + 2);
        (stride * rows <= LATTICE_MAX).then(|| {
            let [cells] = new_planes(stride, rows, workers, |y, [out]| {
                lattice_row(y as f32, out);
            });
            Self { stride, cells }
        })
    }
}

simd_rows! {
    fn lattice_row(y: f32, out: &mut [[f32; 4]]) {
        for (x, o) in out.iter_mut().enumerate() {
            let x = x as f32;
            *o = [
                hash21(x, y),
                hash21(x + 1.0, y),
                hash21(x, y + 1.0),
                hash21(x + 1.0, y + 1.0),
            ];
        }
    }
}

/// The traces of a row's pixels, forward and backward:
/// the glow averages, and the line's (average, length).
struct Traces {
    glow: Vec<[[f64; 3]; 2]>,
    line: Vec<[(f64, f64); 2]>,
}

impl<'a> Post<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        s: &'a Settings,
        dv: &Derived,
        fs: &'a FieldSet,
        input: &[[f64; 4]],
        src: &'a [[f64; 4]],
        w: usize,
        h: usize,
        workers: usize,
        simd: bool,
    ) -> Self {
        let img32 = if dv.glow_on {
            padded(w, h, workers, |y, out: &mut [[f32; 4]]| {
                for (o, p) in out.iter_mut().zip(&input[y * w..]) {
                    *o = [p[0] as f32, p[1] as f32, p[2] as f32, 0.0];
                }
            })
        } else {
            Vec::new()
        };
        let cell32 = s.line_grain.max(0.6) as f32;
        Self {
            s,
            fs,
            src,
            w,
            h,
            glow: dv
                .glow_on
                .then(|| TraceSpec::new(dv.glow_steps, dv.glow_hstep)),
            line: dv
                .line_on
                .then(|| TraceSpec::new(dv.line_steps, dv.line_hstep)),
            dark: dv.glow_on.then(|| {
                TileMap::new(w, h, workers, |y, tiles| {
                    bright_tiles(&img32[y * (w + 1)..][..w], tiles);
                })
            }),
            img32,
            curvature32: s.curvature as f32,
            cell32,
            lattice: dv
                .line_on
                .then(|| Lattice::new(w, h, cell32, workers))
                .flatten(),
            simd,
        }
    }

    /// The traces of the rows of `input`, those that `from`
    /// belongs to. AVX2 lanes perform the same IEEE
    /// operations as the baseline build (Rust never
    /// contracts to FMA), so the pixels are the same.
    fn traces(&self, from: &Starts, input: &[[f64; 4]]) -> Traces {
        let (w, h, curv, n) = (self.w, self.h, self.curvature32, input.len());
        let mut out = Traces {
            glow: vec![[[0.0; 3]; 2]; if self.glow.is_some() { n } else { 0 }],
            line: vec![[(0.0, 0.0); 2]; if self.line.is_some() { n } else { 0 }],
        };
        let src = &self.src[from.y0 * w..][..n];
        // Without alpha the final clamp leaves nothing of any
        // colour.
        let clear = |group: std::ops::Range<usize>| {
            let clear = |p: &[[f64; 4]]| p[group.clone()].iter().all(|p| p[3] <= 0.0);
            clear(input) && clear(src)
        };
        #[cfg(target_arch = "x86_64")]
        if self.simd && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was checked above.
            unsafe { avx2::traces(self, from, n / w, clear, &mut out) };
            return out;
        }
        for x0 in (0..w).step_by(PT_PIX) {
            for i0 in (x0..n).step_by(w) {
                let group = i0..i0 + PT_PIX.min(w - x0);
                if clear(group.clone()) {
                    continue;
                }
                let y = from.y0 + i0 / w;
                // The row's last group is padded by repeating
                // the last pixel (its lanes are computed and
                // discarded; lanes never interact).
                let xs: [usize; PT_PIX] = std::array::from_fn(|k| (x0 + k).min(w - 1));
                if let Some(spec) = &self.glow {
                    let g = glow_group(self.fs, from, &self.img32, w, h, &xs, y, spec, curv);
                    let out = &mut out.glow[group.clone()];
                    out.copy_from_slice(&g[..out.len()]);
                }
                if let Some(spec) = &self.line {
                    let l = line_group(self.fs, from, &xs, y, spec, self.cell32, curv);
                    let out = &mut out.line[group];
                    out.copy_from_slice(&l[..out.len()]);
                }
            }
        }
        out
    }

    fn traces_on(&self) -> bool {
        self.glow.is_some() || self.line.is_some()
    }

    /// The finished rows from `input`, the composite's
    /// rows from `y0` (of `from`, if there are traces).
    fn rows(&self, y0: usize, from: Option<&Starts>, input: &mut [[f64; 4]], out: &mut [[f32; 4]]) {
        if let (Some(from), true) = (from, self.traces_on()) {
            let traces = self.traces(from, input);
            light_rows(self.s, from, &traces, input);
        }
        finish_rows(self.s, input, &self.src[y0 * self.w..][..input.len()], out);
    }
}

simd_rows! {
    /// Tiles with a pixel that might add to a glow: the
    /// blend's luma stays below the knee of `glow_group`
    /// with a wide margin for the f32 roundings.
    fn bright_tiles(row: &[[f32; 4]], tiles: &mut [u32]) {
        for (tile, px) in tiles.iter_mut().zip(row.chunks(TILE)) {
            for p in px {
                let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                // A NaN fails the comparisons.
                let small = (p[0].abs() <= 64.0) & (p[1].abs() <= 64.0) & (p[2].abs() <= 64.0);
                *tile |= !(small & (lum <= 0.54)) as u32;
            }
        }
    }
}

simd_rows! {
    /// Glow screen and line modulation of each pixel, in f64.
    fn light_rows(s: &Settings, from: &Starts, traces: &Traces, row: &mut [[f64; 4]]) {
        let g_eff = s.line_grain.max(0.6);
        for (x, col) in row.iter_mut().enumerate() {
            let (amp0, res0) = (from.amp[x], from.res[x]);
            if let Some([gf, gb]) = traces.glow.get(x) {
                let gain = s.glow * 2.0 * amp0;
                for ch in 0..3 {
                    let g = 0.5 * (gf[ch] + gb[ch]) * gain;
                    col[ch] = 1.0 - (1.0 - clamp01(col[ch])) * (1.0 - clamp01(g));
                }
            }
            if let Some([(lf, lenf), (lb, lenb)]) = traces.line.get(x) {
                let lic = 0.5 * (lf + lb);
                let plen = 0.5 * (lenf + lenb);
                let sd = 0.5 * (g_eff / plen.max(g_eff)).sqrt() + 0.030;
                let tex = clamp01((lic - 0.5) / sd * 0.36 * s.line_density + 0.5);
                let t = (tex - 0.5) * (s.line_draw * amp0 * res0) * 1.7;
                for v in &mut col[..3] {
                    let base = clamp01(*v);
                    *v = (base + t * (0.35 + 0.65 * (1.0 - (2.0 * base - 1.0).abs()))).max(0.0);
                }
            }
        }
    }
}

simd_rows! {
    /// Preserve and the final clamp to the alpha, encoded.
    fn finish_rows(s: &Settings, input: &[[f64; 4]], src: &[[f64; 4]], out: &mut [[f32; 4]]) {
        for ((o, col), src) in out.iter_mut().zip(input).zip(src) {
            let mut col = *col;
            if s.preserve > 1e-4 {
                for ch in 0..4 {
                    col[ch] = lerp(col[ch], src[ch], s.preserve);
                }
            }
            let amax = col[3].max(0.0);
            for v in &mut col[..3] {
                *v = v.clamp(0.0, amax);
            }
            *o = encode(col);
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 kernels, designed in blood/effects/76_fieldline/fieldline.blood

/// The convolution and the walks with 256-bit vectors:
/// the operations of `convolve`, `turn_dir32`,
/// `Bilerp::at` and `line_noise32` in the same order, so
/// the same bits in every lane.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    // -- Convolution

    /// See [`super::convolve`].
    ///
    /// # Safety
    /// `src` must hold `(k.len() - 1) * stride + out.len()`
    /// values.
    #[target_feature(enable = "avx2")]
    pub unsafe fn convolve(src: &[f64], stride: usize, k: &[f64], out: &mut [f64]) {
        /// `N` vectors of outputs at `out`.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn block<const N: usize>(
            mut src: *const f64,
            stride: usize,
            k: &[f64],
            out: *mut f64,
        ) {
            let mut acc = [_mm256_setzero_pd(); N];
            for kv in k {
                let kv = _mm256_broadcast_sd(kv);
                for (i, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_add_pd(*a, _mm256_mul_pd(kv, _mm256_loadu_pd(src.add(4 * i))));
                }
                src = src.add(stride);
            }
            for (i, a) in acc.iter().enumerate() {
                _mm256_storeu_pd(out.add(4 * i), *a);
            }
        }
        let n = out.len();
        let (from, to) = (src.as_ptr(), out.as_mut_ptr());
        let mut x = 0;
        while x + 32 <= n {
            block::<8>(from.add(x), stride, k, to.add(x));
            x += 32;
        }
        while x + 4 <= n {
            block::<1>(from.add(x), stride, k, to.add(x));
            x += 4;
        }
        for (x, o) in out.iter_mut().enumerate().skip(x) {
            let mut acc = 0.0;
            for (i, kv) in k.iter().enumerate() {
                acc += kv * src[i * stride + x];
            }
            *o = acc;
        }
    }

    /// The colours of `pick_row`: `dist` are the distances of
    /// the samples along `r`, `weights` what they count.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub fn pick_colors(
        src: &[[f64; 4]],
        w: usize,
        h: usize,
        y: usize,
        dist: [f64; 4],
        r: [&[f64]; 2],
        weights: &[[f64; 4]],
        prio: &[f64],
        out: &mut [Aligned],
    ) {
        /// `straight_of`, with some value for the alpha.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn straight(px: __m256d) -> __m256d {
            let alpha = _mm256_permute4x64_pd::<0xff>(px);
            if _mm256_cvtsd_f64(alpha) > 1e-4 {
                _mm256_div_pd(px, alpha)
            } else {
                px
            }
        }
        for (x, out) in out.iter_mut().enumerate() {
            let own = straight(rgba(&src[y * w + x]));
            let mut acc = _mm256_mul_pd(own, pd(PICK_OWN));
            let mut wsum = PICK_OWN;
            for (wgt, dist) in weights[x].into_iter().zip(dist) {
                if wgt > 0.0 {
                    let q = (x as f64 - r[0][x] * dist, y as f64 - r[1][x] * dist);
                    let c = straight(sample(src, w, h, q.0, q.1));
                    acc = _mm256_add_pd(acc, _mm256_mul_pd(c, pd(wgt)));
                    wsum += wgt;
                }
            }
            let c = _mm256_div_pd(acc, pd(wsum));
            let c = _mm256_blend_pd::<0b1000>(c, pd(prio[x]));
            // SAFETY: four values.
            unsafe { _mm256_storeu_pd(out.0.as_mut_ptr(), c) };
        }
    }

    /// See [`Pull::cells`].
    ///
    /// # Safety
    /// See [`super::pull_row`].
    #[target_feature(enable = "avx2")]
    pub unsafe fn pull_cells(p: &Pull, first: usize, bits: u64) -> u64 {
        let one = pd(1.0);
        let tie = _mm256_setr_pd(0.0, 0.0, 0.0, p.tie);
        let mix = |a, b, u, t| _mm256_add_pd(_mm256_mul_pd(a, u), _mm256_mul_pd(b, t));
        let mut raised = 0;
        for (bit, columns) in p.columns(first, bits) {
            let mut any = _mm256_setzero_pd();
            for x in columns {
                let from = p.px.add(*p.at.get_unchecked(x) as usize);
                let px = |off: usize| _mm256_loadu_pd(from.add(off).cast());
                let (tx, ty) = (pd(*p.tx.get_unchecked(x)), pd(*p.ty.get_unchecked(x)));
                let (ux, uy) = (_mm256_sub_pd(one, tx), _mm256_sub_pd(one, ty));
                let up = mix(
                    mix(px(0), px(1), ux, tx),
                    mix(px(p.stride), px(p.stride + 1), ux, tx),
                    uy,
                    ty,
                );
                let up = _mm256_sub_pd(up, tie);
                let own = _mm256_loadu_pd(p.own.add(x).cast());
                // The score's comparison for all of the pixel.
                let beaten = _mm256_cmp_pd::<_CMP_GT_OQ>(up, own);
                let beaten = _mm256_permute4x64_pd::<0xff>(beaten);
                any = _mm256_or_pd(any, beaten);
                _mm256_storeu_pd(p.to.add(x).cast(), _mm256_blendv_pd(own, up, beaten));
            }
            raised |= ((_mm256_movemask_pd(any) != 0) as u64) << bit;
        }
        raised
    }

    /// Eight copies of a constant.
    #[repr(C, align(32))]
    struct All([f32; 8]);
    /// Four copies of a constant.
    #[repr(C, align(32))]
    struct AllD([f64; 4]);

    /// The constants of a walk step. As memory operands
    /// they cost no instruction; written as literals the
    /// compiler broadcasts each of them first, a tenth of
    /// the step. `walk_constants` hides where they are from.
    /// Some are scaled by a power of two, see [`Walk`].
    struct Constants {
        sign: All,
        one: All,
        two: All,
        quarter_pi: All,
        align: All,
        bend: All,
        atan: [All; 7],
        sin: [All; 6],
        cos: [All; 7],
        min_dot: All,
        quarter_d: AllD,
        half_d: AllD,
        one_d: AllD,
        /// For rounding down, see `Herd::locate`.
        to_integer_d: AllD,
        to_middle_d: AllD,
    }

    /// Where a f64 has no more bits for fractions.
    const TWO_52: f64 = 4_503_599_627_370_496.0;

    static CONSTANTS: Constants = {
        const fn all(v: f32) -> All {
            All([v; 8])
        }
        Constants {
            sign: all(-0.0),
            one: all(1.0),
            two: all(2.0),
            quarter_pi: all(std::f32::consts::FRAC_PI_4),
            align: all(2.0 * ALIGN as f32),
            bend: all(0.09),
            atan: [
                all(1.0 / 13.0),
                all(-1.0 / 11.0),
                all(1.0 / 9.0),
                all(-1.0 / 7.0),
                all(1.0 / 5.0),
                all(-1.0 / 3.0),
                all(1.0),
            ],
            sin: [
                all(0.5 / 39916800.0),
                all(0.5 / 362880.0),
                all(-0.5 / 5040.0),
                all(0.5 / 120.0),
                all(-0.5 / 6.0),
                all(0.5),
            ],
            cos: [
                all(0.5 / 479001600.0),
                all(-0.5 / 3628800.0),
                all(0.5 / 40320.0),
                all(-0.5 / 720.0),
                all(0.5 / 24.0),
                all(-0.25),
                all(0.5),
            ],
            min_dot: all(2e-6),
            quarter_d: AllD([0.25; 4]),
            half_d: AllD([0.5; 4]),
            one_d: AllD([1.0; 4]),
            to_integer_d: AllD([TWO_52 - 1.0; 4]),
            to_middle_d: AllD([TWO_52 - 0.5; 4]),
        }
    };

    fn walk_constants() -> &'static Constants {
        std::hint::black_box(&CONSTANTS)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn k(v: &'static All) -> __m256 {
        // SAFETY: eight aligned values.
        unsafe { _mm256_load_ps(v.0.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn kd(v: &'static AllD) -> __m256d {
        // SAFETY: four aligned values.
        unsafe { _mm256_load_pd(v.0.as_ptr()) }
    }

    // -- Textures of four f32 per texel, stored [`padded`]

    #[inline]
    #[target_feature(enable = "avx2")]
    fn pd(v: f64) -> __m256d {
        _mm256_set1_pd(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn ps(v: f32) -> __m256 {
        _mm256_set1_ps(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn mul(a: __m256, b: __m256) -> __m256 {
        _mm256_mul_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn add(a: __m256, b: __m256) -> __m256 {
        _mm256_add_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sub(a: __m256, b: __m256) -> __m256 {
        _mm256_sub_ps(a, b)
    }

    /// Eight f64 as two vectors.
    type Wide = [__m256d; 2];

    /// The upper left texel per lane, and the four weights.
    #[derive(Clone, Copy)]
    struct Taps8 {
        /// Bytes from the first texel plus `INDEX_BITS`.
        at: [u64; 8],
        w: [__m256; 4],
    }

    impl Taps8 {
        /// The upper left texel of a lane, given `rebased`
        /// texels.
        #[inline(always)]
        fn texel(&self, texels: *const f32, lane: usize) -> *const f32 {
            texels.wrapping_byte_add(self.at[lane] as usize)
        }

        /// Four lanes from lane `4 * half` on: the fractions,
        /// one minus them, and the bits of 2^48 + index.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn set(&mut self, half: usize, t: [__m256d; 2], u: [__m256d; 2], index: __m256d) {
            let weight = |a, b| _mm256_cvtpd_ps(_mm256_mul_pd(a, b));
            let w = [
                weight(u[0], u[1]),
                weight(t[0], u[1]),
                weight(u[0], t[1]),
                weight(t[0], t[1]),
            ];
            // SAFETY: four values each from 4 `half` on.
            unsafe {
                let at = self.at.as_mut_ptr().add(4 * half);
                _mm256_storeu_si256(at.cast(), _mm256_castpd_si256(index));
                for (to, w) in self.w.iter_mut().zip(w) {
                    _mm_storeu_ps((to as *mut __m256).cast::<f32>().add(4 * half), w);
                }
            }
        }
    }

    /// Beside 2^48 the low mantissa bits of a f64 count
    /// sixteenths: the bytes to texel n for 2^48 + n.
    const INDEX_BASE: f64 = 281_474_976_710_656.0;
    const INDEX_BITS: u64 = INDEX_BASE.to_bits();

    /// Where to add [`Taps8::at`] to.
    fn rebased<T>(texels: &[T]) -> *const f32 {
        const { assert!(size_of::<T>() == 16) };
        texels
            .as_ptr()
            .cast::<f32>()
            .wrapping_byte_sub(INDEX_BITS as usize)
    }

    #[derive(Clone, Copy)]
    struct Texture {
        /// See `rebased`.
        texels: *const f32,
        /// Texels per stored row.
        stride: usize,
        stride_d: __m256d,
        right: __m256d,
        bottom: __m256d,
        /// `INDEX_BASE`, less the index of half a texel to
        /// the right and below.
        from_middle: __m256d,
    }

    impl Texture {
        #[target_feature(enable = "avx2")]
        fn new<T>(texels: &[T], w: usize, h: usize) -> Self {
            assert!(texels.len() == (w + 1) * (h + 1));
            Self {
                texels: rebased(texels),
                stride: w + 1,
                stride_d: pd((w + 1) as f64),
                right: pd((w - 1) as f64),
                bottom: pd((h - 1) as f64),
                from_middle: pd(INDEX_BASE - 0.5 * (w + 2) as f64),
            }
        }

        /// Half of `taps_at` for eight positions in texels.
        /// `INSIDE` promises that none is off the texture.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn taps<const INSIDE: bool>(&self, half: usize, x: __m256d, y: __m256d, out: &mut Taps8) {
            // The first operand's NaN gives the second one.
            let clamp = |v, hi| {
                if INSIDE {
                    v
                } else {
                    _mm256_min_pd(_mm256_max_pd(v, _mm256_setzero_pd()), hi)
                }
            };
            let (cx, cy) = (clamp(x, self.right), clamp(y, self.bottom));
            let (fx, fy) = (_mm256_floor_pd(cx), _mm256_floor_pd(cy));
            let (tx, ty) = (_mm256_sub_pd(cx, fx), _mm256_sub_pd(cy, fy));
            let (ux, uy) = (_mm256_sub_pd(pd(1.0), tx), _mm256_sub_pd(pd(1.0), ty));
            let index = _mm256_add_pd(_mm256_mul_pd(fy, self.stride_d), fx);
            out.set(
                half,
                [tx, ty],
                [ux, uy],
                _mm256_add_pd(index, pd(INDEX_BASE)),
            );
        }

        /// The four channels at eight taps, summed in the
        /// order of `fetch`.
        ///
        /// # Safety
        /// `t` must come from this texture's `taps`, and the
        /// texels must still be there.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn fetch(&self, t: &Taps8) -> [__m256; 4] {
            // Lane j in the lower half, lane j + 4 in the upper.
            macro_rules! lane {
                ($j:literal, $pick:literal) => {{
                    let [a, b] = [$j, $j + 4].map(|l| t.texel(self.texels, l));
                    let corner = |i: usize| {
                        let i = 4 * i;
                        let lo = _mm256_castps128_ps256(_mm_loadu_ps(a.add(i)));
                        _mm256_insertf128_ps::<1>(lo, _mm_loadu_ps(b.add(i)))
                    };
                    let w = |c: usize| _mm256_permute_ps::<$pick>(t.w[c]);
                    let v = add(mul(corner(0), w(0)), mul(corner(1), w(1)));
                    let v = add(v, mul(corner(self.stride), w(2)));
                    add(v, mul(corner(self.stride + 1), w(3)))
                }};
            }
            transpose([
                lane!(0, 0x00),
                lane!(1, 0x55),
                lane!(2, 0xaa),
                lane!(3, 0xff),
            ])
        }
    }

    /// Rows and columns of the two 4 x 4 matrices.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose(r: [__m256; 4]) -> [__m256; 4] {
        let (a, b) = (
            _mm256_unpacklo_ps(r[0], r[1]),
            _mm256_unpackhi_ps(r[0], r[1]),
        );
        let (c, d) = (
            _mm256_unpacklo_ps(r[2], r[3]),
            _mm256_unpackhi_ps(r[2], r[3]),
        );
        [
            _mm256_shuffle_ps::<0x44>(a, c),
            _mm256_shuffle_ps::<0xee>(a, c),
            _mm256_shuffle_ps::<0x44>(b, d),
            _mm256_shuffle_ps::<0xee>(b, d),
        ]
    }

    /// `FieldSet::phi32` at the taps of the walk texture.
    ///
    /// # Safety
    /// `phi` must be `rebased` texels and `t` taps of a
    /// texture of the same size.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fetch_phi(phi: *const f32, t: &Taps8) -> __m256 {
        let two = |j: usize| {
            let cell = |l: usize| _mm_loadu_ps(t.texel(phi, l));
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(cell(j)), cell(j + 4))
        };
        let [v00, v10, v01, v11] = transpose([two(0), two(1), two(2), two(3)]);
        let v = add(mul(v00, t.w[0]), mul(v10, t.w[1]));
        add(add(v, mul(v01, t.w[2])), mul(v11, t.w[3]))
    }

    // -- Walks

    /// Eight walks: half the positions (texels of the field,
    /// but for its offset), twice the directions. Scaled by
    /// powers of two everything rounds as unscaled, and the
    /// factors 0.5 and 2 in the original's formulas go into
    /// constants.
    #[derive(Clone, Copy)]
    struct Walk {
        x: Wide,
        y: Wide,
        dx: __m256,
        dy: __m256,
    }

    impl Walk {
        /// From the pixels of a block; `back` walks against
        /// the field.
        #[target_feature(enable = "avx2")]
        fn new(from: &Starts, block: Block, back: bool) -> Self {
            let xs = block.columns(from.w);
            let x = xs.map(|x| 0.5 * x as f64);
            let sign = if back { -2.0f32 } else { 2.0 };
            let first = from.at(0, block.y);
            let d = from
                .dir
                .each_ref()
                .map(|d| xs.map(|x| sign * d[first + x] as f32));
            // SAFETY: eight values each.
            unsafe {
                Self {
                    x: [
                        _mm256_loadu_pd(x.as_ptr()),
                        _mm256_loadu_pd(x.as_ptr().add(4)),
                    ],
                    y: [pd(0.5 * block.y as f64); 2],
                    dx: _mm256_loadu_ps(d[0].as_ptr()),
                    dy: _mm256_loadu_ps(d[1].as_ptr()),
                }
            }
        }

        /// The positions in pixels.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn pixels(&self) -> [Wide; 2] {
            // Not `map`: its nested closures stay calls.
            let double = |p: &Wide| [_mm256_add_pd(p[0], p[0]), _mm256_add_pd(p[1], p[1])];
            [double(&self.x), double(&self.y)]
        }
    }

    /// Eight pixels of a row whose walks share a vector.
    #[derive(Clone, Copy, Default)]
    struct Block {
        x: usize,
        y: usize,
    }

    impl Block {
        /// Past the end of the row the last pixel repeats.
        fn columns(self, w: usize) -> [usize; 8] {
            std::array::from_fn(|l| (self.x + l).min(w - 1))
        }
    }

    /// Hands blocks to `run` as many at a time as fit; the
    /// last ones are made up with repetitions.
    struct Queue<const N: usize> {
        blocks: [Block; N],
        n: usize,
    }

    impl<const N: usize> Queue<N> {
        fn new() -> Self {
            Self {
                blocks: [Block::default(); N],
                n: 0,
            }
        }

        fn push(&mut self, block: Block, run: impl FnOnce(&[Block; N])) {
            self.blocks[self.n] = block;
            self.n += 1;
            if self.n == N {
                self.n = 0;
                run(&self.blocks);
            }
        }

        fn finish(mut self, run: impl FnOnce(&[Block; N])) {
            if self.n > 0 {
                let last = self.blocks[self.n - 1];
                self.blocks[self.n..].fill(last);
                run(&self.blocks);
            }
        }
    }

    /// Vectors walking together.
    const GROUPS: usize = 8;
    /// Steps between two looks at where the walks are.
    const LEG: usize = 16;

    /// The walks that go together, and what the parts of a
    /// step hand on.
    ///
    /// A step is one chain of some fifty dependent
    /// operations, much longer than what a CPU looks ahead.
    /// So each part of it is done for all walks before the
    /// next one: the others fill the waits of each.
    #[repr(C, align(64))]
    struct Herd {
        walks: [Walk; GROUPS],
        taps: [Taps8; GROUPS],
        /// The field at the walks' positions.
        f: [[__m256; 4]; GROUPS],
        /// Field and direction: the products along and
        /// across, and their quotient.
        along: [__m256; GROUPS],
        tan: [__m256; GROUPS],
        reduced: [__m256; GROUPS],
        bend: [__m256; GROUPS],
        turn: [__m256; GROUPS],
        sin: [__m256; GROUPS],
        cos: [__m256; GROUPS],
        /// The next directions.
        new: [[__m256; 2]; GROUPS],
        /// Which walks go against the field.
        back: [bool; GROUPS],
    }

    impl Herd {
        #[target_feature(enable = "avx2")]
        fn new(walks: [Walk; GROUPS], back: [bool; GROUPS]) -> Self {
            let zero = [_mm256_setzero_ps(); GROUPS];
            let taps = Taps8 {
                at: [0; 8],
                w: [_mm256_setzero_ps(); 4],
            };
            Self {
                walks,
                taps: [taps; GROUPS],
                f: [[_mm256_setzero_ps(); 4]; GROUPS],
                along: zero,
                tan: zero,
                reduced: zero,
                bend: zero,
                turn: zero,
                sin: zero,
                cos: zero,
                new: [[_mm256_setzero_ps(); 2]; GROUPS],
                back,
            }
        }

        /// The lowest and the highest x and y of the walks,
        /// in pixels.
        #[target_feature(enable = "avx2")]
        fn extent(&self) -> [[f64; 2]; 2] {
            let walks = &self.walks;
            let range = |of: fn(&Walk) -> &Wide| {
                let mut low = of(&walks[0])[0];
                let mut high = low;
                for v in walks.iter().flat_map(of) {
                    low = _mm256_min_pd(low, *v);
                    high = _mm256_max_pd(high, *v);
                }
                let (low, high) = (doubles(&[low; 2]), doubles(&[high; 2]));
                [
                    2.0 * low.into_iter().fold(f64::MAX, f64::min),
                    2.0 * high.into_iter().fold(f64::MIN, f64::max),
                ]
            };
            [range(|w| &w.x), range(|w| &w.y)]
        }

        /// Whether `steps` more steps stay on a frame of this
        /// size and its field without clamping.
        #[target_feature(enable = "avx2")]
        fn inside(&self, size: (usize, usize), steps: usize, hstep: f64) -> bool {
            let r = reach(steps, hstep) + 2.0;
            let [x, y] = self.extent();
            // Two pixels are one texel.
            let on = |v: [f64; 2], n: usize| v[0] >= r && v[1] + r <= (n - n % 2) as f64;
            on(x, size.0) && on(y, size.1)
        }

        /// The taps into the field textures.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn locate<const INSIDE: bool>(&mut self, c: &'static Constants, field: &Texture) {
            // The texel is (p + 0.5) / 2 - 0.5.
            const { assert!(FIELD_DIV == 2.0) };
            for (walk, taps) in self.walks.iter().zip(&mut self.taps) {
                for i in 0..2 {
                    let [x, y] = [walk.x[i], walk.y[i]];
                    let (x, y) = (
                        _mm256_add_pd(x, kd(&c.quarter_d)),
                        _mm256_add_pd(y, kd(&c.quarter_d)),
                    );
                    if !INSIDE {
                        let half = kd(&c.half_d);
                        let (x, y) = (_mm256_sub_pd(x, half), _mm256_sub_pd(y, half));
                        field.taps::<INSIDE>(i, x, y, taps);
                        continue;
                    }
                    // `v` is half a texel more than the texel,
                    // from 1 on. One less, and then rounded to
                    // an integer, is the texel's floor; on a
                    // texel it may be the one before with all
                    // weight on its neighbour, the same value.
                    let split = |v: __m256d| {
                        let floor = _mm256_add_pd(v, kd(&c.to_integer_d));
                        let middle = _mm256_sub_pd(floor, kd(&c.to_middle_d));
                        let t = _mm256_sub_pd(v, middle);
                        (middle, t, _mm256_sub_pd(kd(&c.one_d), t))
                    };
                    let (mx, tx, ux) = split(x);
                    let (my, ty, uy) = split(y);
                    let index = _mm256_add_pd(_mm256_mul_pd(my, field.stride_d), mx);
                    let index = _mm256_add_pd(index, field.from_middle);
                    taps.set(i, [tx, ty], [ux, uy], index);
                }
            }
        }

        /// The field at the taps, and how the directions lie
        /// to it.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn read(&mut self, field: &Texture) {
            for g in 0..GROUPS {
                // SAFETY: the taps are the field's.
                self.f[g] = unsafe { field.fetch(&self.taps[g]) };
                let (f, walk) = (&self.f[g], &self.walks[g]);
                let along = add(mul(f[0], walk.dx), mul(f[1], walk.dy));
                let across = sub(mul(walk.dx, f[1]), mul(walk.dy, f[0]));
                self.along[g] = along;
                self.tan[g] = _mm256_div_ps(across, along);
            }
        }

        /// `turn_lanes`. The field is turned to agree with
        /// the travel direction, whichever way it (or the
        /// walk) points: only the sign of the quotient.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn turn(&mut self, p: &Pace) {
            /// Vectors a polynomial is evaluated for at once.
            const N: usize = 4;
            let c = p.constants;
            let sign = ps(-0.0);
            // atan_walk32_lane of |tan|, whose two cases are
            // a minimum and a maximum here
            for g in 0..GROUPS {
                let one = k(&c.one);
                let t = _mm256_andnot_ps(sign, self.tan[g]);
                let s = _mm256_sqrt_ps(add(one, mul(t, t)));
                self.reduced[g] =
                    _mm256_div_ps(_mm256_min_ps(t, one), add(_mm256_max_ps(t, one), s));
                let curl = self.f[g][3];
                self.bend[g] = mul(mul(mul(p.curvature, curl), p.length32), k(&c.bend));
            }
            for g in (0..GROUPS).step_by(N) {
                let z: [__m256; N] = std::array::from_fn(|i| self.reduced[g + i]);
                let mut u = z;
                for u in &mut u {
                    *u = mul(*u, *u);
                }
                let mut q = [k(&c.atan[0]); N];
                for c in &c.atan[1..] {
                    for i in 0..N {
                        q[i] = add(mul(q[i], u[i]), k(c));
                    }
                }
                for i in 0..N {
                    let tan = self.tan[g + i];
                    let r = mul(z[i], q[i]);
                    // Half the angle: r, or beyond 1
                    // pi / 4 - r, then the sign.
                    let big = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_andnot_ps(sign, tan), k(&c.one));
                    let a = sub(r, _mm256_and_ps(big, k(&c.quarter_pi)));
                    let angle = _mm256_or_ps(_mm256_andnot_ps(sign, a), _mm256_and_ps(tan, sign));
                    self.turn[g + i] = add(mul(angle, k(&c.align)), self.bend[g + i]);
                }
            }
            // Half of sin_cos_walk32, for the directions are
            // twice what they should be.
            for g in (0..GROUPS).step_by(N) {
                let t: [__m256; N] = std::array::from_fn(|i| self.turn[g + i]);
                let mut u = t;
                for u in &mut u {
                    *u = mul(*u, *u);
                }
                let mut s = u;
                for s in &mut s {
                    *s = sub(k(&c.sin[1]), mul(*s, k(&c.sin[0])));
                }
                let mut cos = [k(&c.cos[0]); N];
                for i in 0..N {
                    cos[i] = add(mul(cos[i], u[i]), k(&c.cos[1]));
                }
                for n in 2..6 {
                    for i in 0..N {
                        s[i] = add(mul(s[i], u[i]), k(&c.sin[n]));
                    }
                    for i in 0..N {
                        cos[i] = add(mul(cos[i], u[i]), k(&c.cos[n]));
                    }
                }
                for i in 0..N {
                    self.sin[g + i] = mul(t[i], s[i]);
                    self.cos[g + i] = add(mul(cos[i], u[i]), k(&c.cos[6]));
                }
            }
            let mut good = [_mm256_setzero_ps(); GROUPS];
            let mut all = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for g in 0..GROUPS {
                let (d0, d1) = (self.walks[g].dx, self.walks[g].dy);
                let (s, cos) = (self.sin[g], self.cos[g]);
                let n0 = sub(mul(d0, cos), mul(d1, s));
                let n1 = add(mul(d0, s), mul(d1, cos));
                let dev = sub(add(mul(n0, n0), mul(n1, n1)), k(&c.one));
                let r = sub(k(&c.two), dev);
                self.new[g] = [mul(n0, r), mul(n1, r)];
                // Lanes for turn_dir32's other branches (NaN
                // fails every comparison).
                let dot = _mm256_andnot_ps(sign, self.along[g]);
                good[g] = _mm256_cmp_ps::<_CMP_GT_OQ>(dot, k(&c.min_dot));
                if p.careful {
                    let le =
                        |v, k: f32| _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_andnot_ps(sign, v), ps(k));
                    let short = _mm256_and_ps(le(self.turn[g], 1.6), le(dev, 1e-2));
                    good[g] = _mm256_and_ps(good[g], short);
                }
                all = _mm256_and_ps(all, good[g]);
            }
            if _mm256_movemask_ps(all) != 0xff {
                self.repair(&good, p);
            }
        }

        /// The new directions with the lanes not in `good`
        /// recomputed by `turn_dir32`.
        #[cold]
        #[inline(never)]
        #[target_feature(enable = "avx2")]
        fn repair(&mut self, good: &[__m256; GROUPS], p: &Pace) {
            let [hstep, curvature] = [p.length32, p.curvature].map(|v| floats(v)[0]);
            for g in 0..GROUPS {
                let good = _mm256_movemask_ps(good[g]);
                let mut new = self.new[g].map(|v| floats(v));
                let old = [self.walks[g].dx, self.walks[g].dy].map(|v| floats(v));
                let sign = if self.back[g] { -1.0 } else { 1.0 };
                let [fx, fy, _, curl] = self.f[g].map(|v| floats(v));
                for l in (0..8).filter(|l| good >> l & 1 == 0) {
                    let (x, y) = turn_dir32(
                        (0.5 * old[0][l], 0.5 * old[1][l]),
                        (sign * fx[l], sign * fy[l]),
                        curl[l],
                        hstep,
                        curvature,
                    );
                    (new[0][l], new[1][l]) = (2.0 * x, 2.0 * y);
                }
                // SAFETY: eight values each.
                self.new[g] = new.map(|v| unsafe { _mm256_loadu_ps(v.as_ptr()) });
            }
        }

        /// The step along the new directions. `lengths` gets
        /// quarters of the step lengths.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn advance(&mut self, p: &Pace, mut lengths: impl FnMut(usize, usize, __m256d)) {
            for (g, walk) in self.walks.iter_mut().enumerate() {
                let new = &self.new[g];
                for i in 0..2 {
                    // Widened from memory: from a register it
                    // takes a shuffle more.
                    let half = |v: &__m256| {
                        // SAFETY: half i of the vector.
                        unsafe {
                            let v = (v as *const __m256).cast::<f32>().add(4 * i);
                            _mm256_cvtps_pd(_mm_loadu_ps(v))
                        }
                    };
                    let l = _mm256_mul_pd(half(&self.f[g][2]), p.length);
                    walk.x[i] = _mm256_add_pd(walk.x[i], _mm256_mul_pd(half(&new[0]), l));
                    walk.y[i] = _mm256_add_pd(walk.y[i], _mm256_mul_pd(half(&new[1]), l));
                    lengths(g, i, l);
                }
                [walk.dx, walk.dy] = *new;
            }
        }

        /// A step from the taps on.
        #[target_feature(enable = "avx2")]
        fn step(&mut self, field: &Texture, p: &Pace) {
            self.read(field);
            self.turn(p);
            self.advance(p, |_, _, _| {});
        }
    }

    /// What the steps of a walk have in common.
    struct Pace {
        constants: &'static Constants,
        /// A quarter of the length: for half the position
        /// by twice the direction.
        length: __m256d,
        length32: __m256,
        curvature: __m256,
        /// Look for turns too sharp for the polynomials, and
        /// directions too far from unit length for the short
        /// normalisation.
        careful: bool,
    }

    impl Pace {
        #[target_feature(enable = "avx2")]
        fn new(hstep: f64, curvature: f32) -> Self {
            Self {
                constants: walk_constants(),
                length: pd(0.25 * hstep),
                length32: ps(hstep as f32),
                curvature: ps(curvature),
                careful: true,
            }
        }

        /// After the first step. The directions are of unit
        /// length then, and each step leaves an error far
        /// below the bound: the square of the last one and
        /// the polynomials' few 1e-7. The turn is limited by
        /// the angle's pi / 2 and the curl's 3.
        #[target_feature(enable = "avx2")]
        fn settle(&mut self) {
            let [curvature, length] = [self.curvature, self.length32].map(|v| floats(v)[0]);
            let turn = ALIGN * 1.58 + (curvature * length).abs() as f64 * 3.01 * 0.09;
            self.careful = turn > 1.59;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn floats(v: __m256) -> [f32; 8] {
        let mut a = [0.0; 8];
        // SAFETY: eight values.
        unsafe { _mm256_storeu_ps(a.as_mut_ptr(), v) };
        a
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn doubles(v: &Wide) -> [f64; 8] {
        let mut a = [0.0; 8];
        // SAFETY: eight values.
        unsafe {
            _mm256_storeu_pd(a.as_mut_ptr(), v[0]);
            _mm256_storeu_pd(a.as_mut_ptr().add(4), v[1]);
        }
        a
    }

    /// See [`super::advect_rows`].
    #[target_feature(enable = "avx2")]
    pub fn advect_rows(ctx: &AdvCtx, from: &Starts, out: &mut [[f64; 4]]) {
        let w = ctx.w;
        let mut queue = Queue::<GROUPS>::new();
        for x0 in (0..w).step_by(8 * GROUPS) {
            for (y, row) in (from.y0..).zip(0..out.len() / w) {
                for x in (x0..(x0 + 8 * GROUPS).min(w)).step_by(8) {
                    let columns = x..(x + 8).min(w);
                    if ctx.stays(from, columns.clone(), y) {
                        out[row * w..][columns.clone()].copy_from_slice(&ctx.src[y * w..][columns]);
                    } else {
                        queue.push(Block { x, y }, |b| advect_blocks(ctx, from, b, out));
                    }
                }
            }
        }
        queue.finish(|b| advect_blocks(ctx, from, b, out));
    }

    /// See [`super::advect_group`].
    #[target_feature(enable = "avx2")]
    fn advect_blocks(ctx: &AdvCtx, from: &Starts, blocks: &[Block; GROUPS], out: &mut [[f64; 4]]) {
        let AdvCtx {
            s,
            dv,
            fs,
            src,
            w,
            h,
            ..
        } = *ctx;
        let sample = |x, y| {
            let mut px = [0.0; 4];
            // SAFETY: four values.
            unsafe { _mm256_storeu_pd(px.as_mut_ptr(), sample(src, w, h, x, y)) };
            px
        };
        let mut walks = [Walk::new(from, blocks[0], true); GROUPS];
        for (walk, block) in walks.iter_mut().zip(blocks) {
            *walk = Walk::new(from, *block, true);
        }
        let (mut green, mut red, mut blue) = (walks, walks, walks);
        // Steps of length 0 end where they start.
        if dv.adv_hstep > 0.0 {
            let mut herd = Herd::new(walks, [true; GROUPS]);
            advect_walk(ctx, &mut herd, [&mut blue, &mut green, &mut red]);
        }
        for (g, block) in blocks.iter().enumerate() {
            let i = from.at(block.x, block.y);
            let xs = block.columns(w);
            let n = 8.min(w - block.x);
            let out = &mut out[i..i + n];
            let pull: [f64; 8] = std::array::from_fn(|l| from.pull(s, i + l.min(n - 1)));
            let start = (xs.map(|x| x as f64), [block.y as f64; 8]);
            let ends = |walks: &[Walk; GROUPS]| {
                let toward = |a: &[f64; 8], b: [f64; 8]| -> [f64; 8] {
                    std::array::from_fn(|l| a[l] + (b[l] - a[l]) * pull[l])
                };
                let [x, y] = walks[g].pixels();
                (toward(&start.0, doubles(&x)), toward(&start.1, doubles(&y)))
            };
            let at = ends(&green);
            for (l, out) in out.iter_mut().enumerate() {
                *out = sample(at.0[l], at.1[l]);
            }
            if s.chroma > 1e-4 {
                let (red, blue) = (ends(&red), ends(&blue));
                for (l, out) in out.iter_mut().enumerate() {
                    out[0] = sample(red.0[l], red.1[l])[0];
                    out[2] = sample(blue.0[l], blue.1[l])[2];
                }
            }
            if s.shade.abs() > 1e-4 {
                for (l, out) in out.iter_mut().enumerate() {
                    shade(s, fs, (at.0[l], at.1[l]), from.amp[i + l], out);
                }
            }
        }
    }

    /// The walks to their ends for blue, green and red.
    #[target_feature(enable = "avx2")]
    fn advect_walk(ctx: &AdvCtx, herd: &mut Herd, ends: [&mut [Walk; GROUPS]; 3]) {
        let AdvCtx {
            s, dv, fs, w, h, ..
        } = *ctx;
        let field = Texture::new(&fs.w32, fs.fw, fs.fh);
        let mut pace = Pace::new(dv.adv_hstep, s.curvature as f32);
        let c = pace.constants;
        let mut n = 0;
        // In ascending order.
        for (steps, end) in [dv.steps_b, dv.adv_steps, dv.steps_r].into_iter().zip(ends) {
            let steps = steps as usize;
            while n < steps {
                let leg = LEG.min(steps - n);
                let inside = herd.inside((w, h), leg, dv.adv_hstep);
                for _ in 0..leg {
                    if inside {
                        herd.locate::<true>(c, &field);
                    } else {
                        herd.locate::<false>(c, &field);
                    }
                    herd.step(&field, &pace);
                    if pace.careful && n == 0 {
                        pace.settle();
                    }
                    n += 1;
                }
            }
            *end = herd.walks;
        }
    }

    /// `sample_rgba`
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sample(src: &[[f64; 4]], w: usize, h: usize, x: f64, y: f64) -> __m256d {
        let cx = x.clamp(0.0, (w - 1) as f64);
        let cy = y.clamp(0.0, (h - 1) as f64);
        let (ix, iy) = (cx as usize, cy as usize);
        let (tx, ty) = (cx - ix as f64, cy - iy as f64);
        let right = (ix + 1).min(w - 1);
        let (upper, lower) = (iy * w, (iy + 1).min(h - 1) * w);
        let px = |i: usize| rgba(&src[i]);
        let mix =
            |a, b, t: f64| _mm256_add_pd(_mm256_mul_pd(a, pd(1.0 - t)), _mm256_mul_pd(b, pd(t)));
        mix(
            mix(px(upper + ix), px(upper + right), tx),
            mix(px(lower + ix), px(lower + right), tx),
            ty,
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rgba(px: &[f64; 4]) -> __m256d {
        // SAFETY: four values.
        unsafe { _mm256_loadu_pd(px.as_ptr()) }
    }

    // -- Samples along the traces

    /// `frac_hlsl`
    #[inline]
    #[target_feature(enable = "avx2")]
    fn frac(v: __m256) -> __m256 {
        sub(v, _mm256_floor_ps(v))
    }

    /// `value_noise` between the corners of a cell.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn blend(corners: [__m256; 4], ux: __m256, uy: __m256) -> __m256 {
        let [a, b, c, d] = corners;
        let v = add(add(a, mul(sub(b, a), ux)), mul(sub(c, a), uy));
        add(v, mul(mul(add(sub(sub(a, b), c), d), ux), uy))
    }

    /// `hash21` at the four corners of a cell, whose hashes
    /// share their first halves.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn corners(ix: __m256, iy: __m256) -> [__m256; 4] {
        let one = ps(1.0);
        let half = |v, k| {
            let v = frac(mul(v, k));
            (v, add(v, ps(33.33)))
        };
        let (x0, x1) = (half(ix, ps(0.1031)), half(add(ix, one), ps(0.1031)));
        let (y0, y1) = (half(iy, ps(0.1030)), half(add(iy, one), ps(0.1030)));
        let hash = |(x, xs): (__m256, __m256), (y, ys): (__m256, __m256)| {
            let d = add(mul(x, ys), mul(y, xs));
            let (x, y) = (add(x, d), add(y, d));
            frac(mul(add(x, y), x))
        };
        [hash(x0, y0), hash(x1, y0), hash(x0, y1), hash(x1, y1)]
    }

    /// `pow07_walk32`
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pow07<const N: usize>(x: [__m256; N]) -> [__m256; N] {
        let one = ps(1.0);
        let zero = [_mm256_setzero_ps(); N];
        let (mut e, mut sr, mut s2) = (zero, zero, zero);
        for i in 0..N {
            let bits = _mm256_castps_si256(_mm256_max_ps(x[i], ps(1e-20)));
            let m = _mm256_or_si256(
                _mm256_and_si256(bits, _mm256_set1_epi32(0x007f_ffff)),
                _mm256_set1_epi32(0x3f80_0000),
            );
            let m = _mm256_castsi256_ps(m);
            let big = _mm256_cmp_ps::<_CMP_GT_OQ>(m, ps(std::f32::consts::SQRT_2));
            // Half of it there: one less in the exponent.
            let less = _mm256_and_si256(_mm256_castps_si256(big), _mm256_set1_epi32(1 << 23));
            let m = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_castps_si256(m), less));
            let exponent = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                _mm256_srai_epi32::<23>(bits),
                _mm256_set1_epi32(127),
            ));
            e[i] = add(exponent, _mm256_and_ps(big, one));
            sr[i] = _mm256_div_ps(sub(m, one), add(m, one));
        }
        for i in 0..N {
            s2[i] = mul(sr[i], sr[i]);
        }
        let mut p = [ps(1.0 / 9.0); N];
        for c in [1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0] {
            for i in 0..N {
                p[i] = add(ps(c), mul(s2[i], p[i]));
            }
        }
        let (hi, lo) = (ps(0.693_145_75), ps(1.428_606_8e-6));
        let (mut n, mut r) = (zero, zero);
        for i in 0..N {
            let ln_m = mul(mul(ps(2.0), sr[i]), p[i]);
            let y = mul(ps(0.7), add(mul(e[i], hi), add(mul(e[i], lo), ln_m)));
            n[i] = _mm256_floor_ps(add(mul(y, ps(std::f32::consts::LOG2_E)), ps(0.5)));
            r[i] = sub(sub(y, mul(n[i], hi)), mul(n[i], lo));
        }
        let mut p = [ps(1.0 / 720.0); N];
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            for i in 0..N {
                p[i] = add(ps(c), mul(r[i], p[i]));
            }
        }
        for i in 0..N {
            let scale = _mm256_slli_epi32::<23>(_mm256_add_epi32(
                _mm256_cvttps_epi32(n[i]),
                _mm256_set1_epi32(127),
            ));
            let some = _mm256_cmp_ps::<_CMP_GT_OQ>(x[i], _mm256_setzero_ps());
            p[i] = _mm256_and_ps(mul(p[i], _mm256_castsi256_ps(scale)), some);
        }
        p
    }

    /// `line_noise32` for a herd, in parts for the same
    /// reason as the steps.
    struct Noise<'a> {
        /// Half a cell: the positions are halved already.
        cell: f32,
        lattice: Option<&'a Lattice>,
        /// phi_n
        phi: [__m256; GROUPS],
        /// The cells, and the smoothed way into them.
        ix: [__m256; GROUPS],
        iy: [__m256; GROUPS],
        ux: [__m256; GROUPS],
        uy: [__m256; GROUPS],
        value: [__m256; GROUPS],
    }

    impl<'a> Noise<'a> {
        #[target_feature(enable = "avx2")]
        fn new(cell: f32, lattice: Option<&'a Lattice>) -> Self {
            let zero = [_mm256_setzero_ps(); GROUPS];
            Self {
                cell: 0.5 * cell,
                lattice,
                phi: zero,
                ix: zero,
                iy: zero,
                ux: zero,
                uy: zero,
                value: zero,
            }
        }

        /// Adds the weighted noise at the herd to `acc`.
        ///
        /// # Safety
        /// As for `fetch_phi`; `inside` promises that the
        /// herd is on the frame.
        #[target_feature(enable = "avx2")]
        unsafe fn sample(
            &mut self,
            herd: &Herd,
            inside: bool,
            phi: *const f32,
            weight: f32,
            acc: &mut [__m256; GROUPS],
        ) {
            self.fetch(herd, phi);
            self.split(herd);
            match self.lattice {
                Some(lattice) if inside => self.look_up(lattice),
                _ => {
                    for g in 0..GROUPS {
                        let at = corners(self.ix[g], self.iy[g]);
                        self.value[g] = blend(at, self.ux[g], self.uy[g]);
                    }
                }
            }
            self.mix(weight, acc);
        }

        /// phi_n at the taps.
        ///
        /// # Safety
        /// As for `fetch_phi`.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn fetch(&mut self, herd: &Herd, phi: *const f32) {
            for (phi8, taps) in self.phi.iter_mut().zip(&herd.taps) {
                *phi8 = unit(fetch_phi(phi, taps));
            }
        }

        /// The cells the walks are in.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn split(&mut self, herd: &Herd) {
            let cell = ps(self.cell);
            for (g, walk) in herd.walks.iter().enumerate() {
                let split = |v: &Wide| {
                    let v = _mm256_div_ps(narrow(v), cell);
                    let floor = _mm256_floor_ps(v);
                    let f = sub(v, floor);
                    (floor, mul(mul(f, f), sub(ps(3.0), mul(ps(2.0), f))))
                };
                (self.ix[g], self.ux[g]) = split(&walk.x);
                (self.iy[g], self.uy[g]) = split(&walk.y);
            }
        }

        /// The values and phi to the noise, weighted.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn mix(&self, weight: f32, acc: &mut [__m256; GROUPS]) {
            const EDGE: f32 = SEED_EDGE as f32;
            const N: usize = 8;
            for g in (0..GROUPS).step_by(N) {
                let seed = pow07::<N>(std::array::from_fn(|i| self.phi[g + i]));
                for (g, seed) in (g..).zip(seed) {
                    let z = _mm256_div_ps(sub(self.value[g], ps(0.5)), ps(0.19));
                    let k = add(
                        ps(1.0 - EDGE),
                        mul(ps(EDGE), add(ps(0.25), mul(ps(0.75), seed))),
                    );
                    let n = add(mul(mul(z, k), ps(0.5)), ps(0.5));
                    acc[g] = add(acc[g], mul(n, ps(weight)));
                }
            }
        }

        /// The noise values from hashes worked out before.
        ///
        /// # Safety
        /// The cells must be on the lattice.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn look_up(&mut self, lattice: &Lattice) {
            // From 2^22 on the mantissa counts halves: twice
            // the index, times 8 the bytes.
            const BASE: f32 = 4_194_304.0;
            const { assert!(LATTICE_MAX < BASE as usize) };
            let cells = lattice
                .cells
                .as_ptr()
                .cast::<f32>()
                .wrapping_byte_sub(8 * BASE.to_bits() as usize);
            let stride = ps(lattice.stride as f32);
            let mut at = [[0u32; 8]; GROUPS];
            for (g, at) in at.iter_mut().enumerate() {
                let i = add(add(mul(self.iy[g], stride), self.ix[g]), ps(BASE));
                _mm256_storeu_ps(at.as_mut_ptr().cast(), i);
            }
            for (g, at) in at.iter().enumerate() {
                let two = |j: usize| {
                    let cell = |l: usize| _mm_loadu_ps(cells.wrapping_byte_add(8 * at[l] as usize));
                    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(cell(j)), cell(j + 4))
                };
                let at = transpose([two(0), two(1), two(2), two(3)]);
                self.value[g] = blend(at, self.ux[g], self.uy[g]);
            }
        }
    }

    /// `v` clamped to 0..1; `v` is not NaN, and the sign of
    /// a zero does not matter.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn unit(v: __m256) -> __m256 {
        _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), ps(1.0))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn narrow(v: &Wide) -> __m256 {
        _mm256_set_m128(_mm256_cvtpd_ps(v[1]), _mm256_cvtpd_ps(v[0]))
    }

    /// Blocks that are traced together: the first half of a
    /// herd walks forward from them, the second backward.
    const PAIRS: usize = GROUPS / 2;

    #[target_feature(enable = "avx2")]
    fn both_ways(from: &Starts, blocks: &[Block; PAIRS]) -> Herd {
        let mut walks = [Walk::new(from, blocks[0], false); GROUPS];
        for (g, walk) in walks.iter_mut().enumerate() {
            *walk = Walk::new(from, blocks[g % PAIRS], g >= PAIRS);
        }
        Herd::new(walks, std::array::from_fn(|g| g >= PAIRS))
    }

    /// See [`Post::traces`].
    #[target_feature(enable = "avx2")]
    pub fn traces(
        post: &Post,
        from: &Starts,
        rows: usize,
        clear: impl Fn(std::ops::Range<usize>) -> bool,
        out: &mut Traces,
    ) {
        let w = post.w;
        let mut queue = Queue::<PAIRS>::new();
        let mut run = |blocks: &[Block; PAIRS]| {
            if let Some(spec) = &post.glow {
                glow(post, spec, from, blocks, &mut out.glow);
            }
            if let Some(spec) = &post.line {
                line(post, spec, from, blocks, &mut out.line);
            }
        };
        for x0 in (0..w).step_by(8 * PAIRS) {
            for y in from.y0..from.y0 + rows {
                for x in (x0..(x0 + 8 * PAIRS).min(w)).step_by(8) {
                    let i = from.at(x, y);
                    if !clear(i..i + 8.min(w - x)) {
                        queue.push(Block { x, y }, &mut run);
                    }
                }
            }
        }
        queue.finish(&mut run);
    }

    /// Writes the results of the lanes of a pair's forward
    /// and backward walks to their pixels.
    fn scatter<T>(
        from: &Starts,
        blocks: &[Block; PAIRS],
        out: &mut [[T; 2]],
        lane: impl Fn(usize, usize) -> T,
    ) {
        for (g, block) in blocks.iter().enumerate() {
            let i = from.at(block.x, block.y);
            for (l, o) in out[i..i + 8.min(from.w - block.x)].iter_mut().enumerate() {
                *o = [lane(g, l), lane(g + PAIRS, l)];
            }
        }
    }

    /// Whether everything within `steps` more steps of the
    /// walks is too dark to glow.
    #[target_feature(enable = "avx2")]
    fn dark(post: &Post, herd: &Herd, steps: usize, hstep: f64) -> bool {
        let Some(map) = &post.dark else {
            return false;
        };
        let r = reach(steps, hstep);
        let [x, y] = herd.extent().map(|[low, high]| [low - r, high + r]);
        map.holds(x, y)
    }

    /// See [`glow_group`].
    #[target_feature(enable = "avx2")]
    fn glow(
        post: &Post,
        spec: &TraceSpec,
        from: &Starts,
        blocks: &[Block; PAIRS],
        out: &mut [[[f64; 3]; 2]],
    ) {
        /// Steps between two looks at the tile map.
        const LOOK: usize = 8;
        let fs = post.fs;
        let field = Texture::new(&fs.w32, fs.fw, fs.fh);
        let img = Texture::new(&post.img32, post.w, post.h);
        let mut herd = both_ways(from, blocks);
        let mut pace = Pace::new(spec.hstep, post.curvature32);
        let c = pace.constants;
        let mut acc = [[_mm256_setzero_ps(); 3]; GROUPS];
        let mut unlit = false;
        let mut inside = false;
        for i in 0..=spec.steps {
            if i % LOOK == 0 {
                // A dark sample adds a zero.
                if dark(post, &herd, spec.steps - i, spec.hstep) {
                    break;
                }
                unlit = dark(post, &herd, LOOK, spec.hstep);
                inside = herd.inside((post.w, post.h), LOOK, spec.hstep);
            }
            if !unlit {
                // The first sample has weight 1.
                let weight = if i == 0 { 1.0 } else { spec.weights[i - 1] };
                if inside {
                    highlights::<true>(&mut herd, &img, weight, &mut acc);
                } else {
                    highlights::<false>(&mut herd, &img, weight, &mut acc);
                }
            }
            if i < spec.steps {
                if inside {
                    herd.locate::<true>(c, &field);
                } else {
                    herd.locate::<false>(c, &field);
                }
                herd.step(&field, &pace);
                if i == 0 {
                    pace.settle();
                }
            }
        }
        let acc = acc.map(|a| a.map(|v| floats(v)));
        scatter(from, blocks, out, |g, l| {
            acc[g].each_ref().map(|ch| ch[l] as f64 / spec.wsum)
        });
    }

    /// `glow_sample` at the walks, weighted, added to `acc`.
    #[target_feature(enable = "avx2")]
    fn highlights<const INSIDE: bool>(
        herd: &mut Herd,
        img: &Texture,
        weight: f32,
        acc: &mut [[__m256; 3]; GROUPS],
    ) {
        for (walk, taps) in herd.walks.iter().zip(&mut herd.taps) {
            let [x, y] = walk.pixels();
            for i in 0..2 {
                img.taps::<INSIDE>(i, x[i], y[i], taps);
            }
        }
        let weight = ps(weight);
        for (acc, taps) in acc.iter_mut().zip(&herd.taps) {
            // SAFETY: the taps are the picture's.
            let col = unsafe { img.fetch(taps) };
            let lum = add(
                add(mul(ps(0.2126), col[0]), mul(ps(0.7152), col[1])),
                mul(ps(0.0722), col[2]),
            );
            let light = unit(_mm256_div_ps(sub(lum, ps(0.55)), ps(0.45)));
            for (acc, col) in acc.iter_mut().zip(col) {
                *acc = add(*acc, mul(mul(light, col), weight));
            }
        }
    }

    /// See [`line_group`].
    #[target_feature(enable = "avx2")]
    fn line(
        post: &Post,
        spec: &TraceSpec,
        from: &Starts,
        blocks: &[Block; PAIRS],
        out: &mut [[(f64, f64); 2]],
    ) {
        let fs = post.fs;
        let field = Texture::new(&fs.w32, fs.fw, fs.fh);
        assert!(fs.phi32.len() == fs.w32.len());
        let mut herd = both_ways(from, blocks);
        let mut noise = Noise::new(post.cell32, post.lattice.as_ref());
        let mut pace = Pace::new(spec.hstep, post.curvature32);
        let c = pace.constants;
        let mut acc = [_mm256_setzero_ps(); GROUPS];
        let mut lengths = [[_mm256_setzero_pd(); 2]; GROUPS];
        let mut inside = false;
        for i in 0..=spec.steps {
            if i % LEG == 0 {
                inside = herd.inside((post.w, post.h), LEG, spec.hstep);
            }
            if inside {
                herd.locate::<true>(c, &field);
            } else {
                herd.locate::<false>(c, &field);
            }
            let weight = if i == 0 { 1.0 } else { spec.weights[i - 1] };
            // SAFETY: the taps are the field's, and the two
            // textures are the same size.
            unsafe { noise.sample(&herd, inside, rebased(&fs.phi32), weight, &mut acc) };
            if i < spec.steps {
                herd.read(&field);
                herd.turn(&pace);
                herd.advance(&pace, |g, half, l| {
                    lengths[g][half] = _mm256_add_pd(lengths[g][half], l);
                });
                if i == 0 {
                    pace.settle();
                }
            }
        }
        let acc = acc.map(|a| floats(a));
        let lengths = lengths.each_ref().map(|l| doubles(l).map(|l| 4.0 * l));
        scatter(from, blocks, out, |g, l| {
            (acc[g][l] as f64 / spec.wsum, lengths[g][l])
        });
    }
}

// ---------------------------------------------------------------------------
// Render entry points

/// Render the whole frame.
pub fn render(settings: Settings, input: &Image) -> Image {
    render_rect_inner(
        settings,
        input,
        (0, 0),
        (0, 0),
        input.width,
        input.height,
        workers_for_frame(input.width * input.height),
    )
}

#[cfg(test)]
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    render_rect_inner(
        settings,
        input,
        (0, 0),
        (0, 0),
        input.width,
        input.height,
        workers,
    )
}

/// Render an `out_w` x `out_h` output whose top-left
/// pixel sits at `output_origin` in layer coordinates,
/// reading `input` whose top-left pixel sits at
/// `input_origin`. The input must be the WHOLE layer (the
/// plug-in's checkout margin guarantees it): the pipeline
/// runs over the entire input and the result is cropped,
/// so a partial render equals the crop of the full render
/// bit for bit.
pub fn render_rect(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    out_w: usize,
    out_h: usize,
) -> Image {
    render_rect_inner(
        settings,
        input,
        input_origin,
        output_origin,
        out_w,
        out_h,
        // The pipeline covers the whole input (the crop
        // comes after), so the thread count follows its
        // size, not the output rect's.
        workers_for_frame(input.width * input.height),
    )
}

/// The whole frame, at least 4 px in both dimensions.
fn render_full(s: &Settings, input: &Image, workers: usize) -> Vec<[f32; 4]> {
    let (w, h) = (input.width, input.height);
    let dv = Derived::new(s);
    let decode = |y0: usize, rows: &mut [[f64; 4]]| {
        decode_rows(&input.pixels[y0 * w..][..rows.len()], rows);
    };
    // SAFETY: `decode` writes every pixel of its rows.
    let src: Vec<[f64; 4]> = unsafe { new_rows(w * h, w, 16, workers, decode) };
    let frame = |rows: &(dyn Fn(usize, &mut [[f32; 4]]) + Sync)| {
        // SAFETY: both uses write all of their rows, in
        // `finish_rows`.
        unsafe { new_rows(w * h, w, WALK_ROWS, workers, rows) }
    };
    if !s.any_feature_on(&dv) {
        // Nothing can move or repaint a pixel: advect
        // early-outs, the stretch/glow/line passes are
        // off, preserve lerps the source with itself.
        // Only the post pass's final clamp remains.
        let s = Settings {
            preserve: 0.0,
            ..*s
        };
        return frame(&|y0, out| {
            let rows = &src[y0 * w..][..out.len()];
            finish_rows(&s, rows, rows, out);
        });
    }
    let luma = |y0: usize, rows: &mut [f64]| {
        luma_rows(&src[y0 * w..][..rows.len()], rows);
    };
    // SAFETY: `luma` writes every value of its rows.
    let luma = unsafe { new_rows(w * h, w, 16, workers, luma) };
    let (fs, edges) = build_field(s, &dv, luma, w, h, workers);

    let moved = s.strength >= 1e-5 || s.shade.abs() >= 1e-5;
    // What follows the walks is linear, or not there.
    let plain = !dv.stretch_on && !dv.glow_on && !dv.line_on && s.shade.abs() <= 1e-4;
    let ctx = AdvCtx {
        s,
        dv: &dv,
        fs: &fs,
        src: &src,
        w,
        h,
        simd: true,
        still: moved.then(|| still_tiles(input, !plain, workers)),
    };
    let comp = if dv.stretch_on || dv.glow_on {
        let mut comp = if moved {
            advect_frame(&ctx, workers)
        } else {
            src.clone()
        };
        if dv.stretch_on {
            let [conf, mc] = edges.confidence(s, &dv, workers);
            drop(edges);
            let prio = priority(s, &dv, &conf, &mc, w, h, workers);
            drop((conf, mc));
            let st = stretch(&dv, &fs, &comp, &prio, w, h, workers);
            for_each_row_chunk(&mut comp, w, workers, |y0, rows| {
                for (y, row) in (y0..).zip(rows.chunks_exact_mut(w)) {
                    composite(s, &dv, &st[y * (w + 1)..][..w], row);
                }
            });
        }
        Some(comp)
    } else {
        // No later pass looks at other pixels than its own:
        // from the walks to the finished frame in one go.
        None
    };
    let post = Post::new(
        s,
        &dv,
        &fs,
        comp.as_deref().unwrap_or(&[]),
        &src,
        w,
        h,
        workers,
        true,
    );
    frame(&|y0, out| {
        let at = y0 * w..y0 * w + out.len();
        let walks = comp.is_none() && moved;
        let from = (walks || post.traces_on()).then(|| Starts::new(&fs, w, y0, out.len() / w));
        let mut rows = match (&comp, &from) {
            (Some(comp), _) => comp[at].to_vec(),
            (None, Some(from)) if walks => {
                let mut rows = vec![[0.0; 4]; out.len()];
                advect_rows(&ctx, from, &mut rows);
                rows
            }
            _ => src[at].to_vec(),
        };
        post.rows(y0, from.as_ref(), &mut rows, out);
    })
}

simd_rows! {
    fn decode_rows(input: &[[f32; 4]], out: &mut [[f64; 4]]) {
        for (o, p) in out.iter_mut().zip(input) {
            *o = decode_premul(*p);
        }
    }
}

simd_rows! {
    fn luma_rows(src: &[[f64; 4]], out: &mut [f64]) {
        for (o, px) in out.iter_mut().zip(src) {
            *o = luminance(px[0], px[1], px[2]);
        }
    }
}

fn render_rect_inner(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    out_w: usize,
    out_h: usize,
    workers: usize,
) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if out_w == 0 || out_h == 0 {
        return Image::new(out_w, out_h, vec![[0.0; 4]; out_w * out_h]);
    }
    // The original's bypass: frames under 4 px in either
    // dimension pass through (its statistics graph is not
    // built for them). The crop below still applies.
    let full = if w < 4 || h < 4 {
        input.clone()
    } else {
        Image::new(w, h, render_full(&s, input, workers))
    };
    if (out_w, out_h) == (w, h) && input_origin == output_origin {
        return full;
    }

    // Crop the requested rect out of the full render.
    let mut out = Image::new(out_w, out_h, vec![[0.0; 4]; out_w * out_h]);
    for oy in 0..out_h {
        for ox in 0..out_w {
            let lx = output_origin.0 + ox as i32 - input_origin.0;
            let ly = output_origin.1 + oy as i32 - input_origin.1;
            if lx >= 0 && ly >= 0 && (lx as usize) < full.width && (ly as usize) < full.height {
                out.pixels[oy * out_w + ox] = full.pixels[ly as usize * full.width + lx as usize];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tests (run through the preview crate — the plugin
// crate's own test build fails on Linux in the upstream
// after-effects crate, the known repo constraint)

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, px: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push(px(x, y));
            }
        }
        Image::new(w, h, pixels)
    }

    fn busy_image(w: usize, h: usize) -> Image {
        image(w, h, |x, y| {
            let dx = x as f32 - w as f32 * 0.4;
            let dy = y as f32 - h as f32 * 0.55;
            let disc = if dx * dx + dy * dy < 15.0 * 15.0 {
                0.9
            } else {
                0.1
            };
            [
                disc,
                (x as f32 / w as f32) * 0.8,
                (y as f32 / h as f32) * 0.8,
                1.0,
            ]
        })
    }

    fn everything_on() -> Settings {
        Settings {
            strength: 0.8,
            swirl: 0.3,
            attract: -0.4,
            stretch: 0.7,
            gate: 0.15,
            stretch_width: 5.0,
            pick: 9.0,
            decay: 0.4,
            jitter: 0.5,
            line_draw: 0.6,
            glow: 0.5,
            shade: -0.5,
            chroma: 0.7,
            ..Settings::default()
        }
    }

    #[test]
    fn defaults_match_the_original_ui() {
        let d = Settings::default();
        assert_eq!(d.strength, 0.60);
        assert_eq!(d.radius, 150.0);
        assert_eq!(d.flow_length, 140.0);
        assert_eq!(d.curvature, 1.0);
        assert_eq!(d.swirl, 0.0);
        assert_eq!(d.attract, 0.0);
        assert_eq!(d.threshold, 0.10);
        assert_eq!(d.smoothness, 0.40);
        assert_eq!(d.detail, 0.50);
        assert_eq!(d.stretch, 0.0);
        assert_eq!(d.gate, 0.35);
        assert_eq!(d.stretch_width, 0.0);
        assert_eq!(d.pick, 4.0);
        assert_eq!(d.stretch_swirl, 0.0);
        assert_eq!(d.decay, 0.60);
        assert_eq!(d.jitter, 0.0);
        assert_eq!(d.line_draw, 0.0);
        assert_eq!(d.line_grain, 1.4);
        assert_eq!(d.line_density, 1.0);
        assert_eq!(d.glow, 0.0);
        assert_eq!(d.shade, 0.0);
        assert_eq!(d.chroma, 0.0);
        assert_eq!(d.preserve, 0.0);
        assert_eq!(d.steps, 192);
    }

    #[test]
    fn derived_matches_the_documented_worked_example() {
        // YMM4_IMPLEMENTATION.md's worked example: FlowLength
        // 170, Gate 0.6, Decay 0.75, DetailScale 0.3, Pick 4,
        // Steps 192, Radius 150.
        let s = Settings {
            flow_length: 170.0,
            gate: 0.6,
            decay: 0.75,
            detail: 0.3,
            pick: 4.0,
            ..Settings::default()
        }
        .sanitized();
        let dv = Derived::new(&s);
        assert!((dv.mu - 2.8).abs() < 1e-12);
        assert!((dv.edge_sigma - 7.66084).abs() < 1e-4, "{}", dv.edge_sigma);
        assert!((dv.pick_range - 15.3217).abs() < 1e-3, "{}", dv.pick_range);
        assert!((dv.prio_sigma - 7.66084).abs() < 1e-4, "{}", dv.prio_sigma);
        assert_eq!(dv.st_steps, 113);
        assert!((dv.st_step_px - 1.50442).abs() < 1e-4, "{}", dv.st_step_px);
        assert!((dv.tie - 0.00292035).abs() < 1e-7, "{}", dv.tie);
        assert!((dv.gate_c - 0.585).abs() < 1e-12);
        assert!((dv.cell_jitter - 13.6).abs() < 1e-9);
    }

    #[test]
    fn step_counts_and_chroma_splits() {
        let s = Settings::default().sanitized();
        let dv = Derived::new(&s);
        // 140 / 1.25 = 112 exactly; hstep comes back to 1.25.
        assert_eq!(dv.adv_steps, 112);
        assert!((dv.adv_hstep - 1.25).abs() < 1e-12);
        assert_eq!(dv.steps_r, 112);
        assert_eq!(dv.steps_b, 112);

        let s = Settings {
            chroma: 1.0,
            ..Settings::default()
        }
        .sanitized();
        let dv = Derived::new(&s);
        assert_eq!(dv.steps_r, 151); // round(112 * 1.35)
        assert_eq!(dv.steps_b, 73); // round(112 * 0.65)

        // The step budget clamps the walk, and hstep follows
        // the CLAMPED count (the processor recomputes it).
        let s = Settings {
            steps: 8,
            ..Settings::default()
        }
        .sanitized();
        let dv = Derived::new(&s);
        assert_eq!(dv.adv_steps, 8);
        assert!((dv.adv_hstep - 140.0 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn walk_trig_matches_detmath_within_its_error_bound() {
        // atan_walk32 against detmath atan2 on the walk's
        // domain (dot >= 0), dense grid. cross/dot is
        // unbounded as dot -> 0, so sweep wide magnitudes
        // as well as [-1, 1].
        let mut worst = 0.0f64;
        for i in 0..=2000 {
            let a = -1.0 + i as f64 / 1000.0; // cross/dot in [-1, 1]
            let want = ae_detmath::atan2(a, 1.0);
            let got = atan_walk32(a as f32) as f64;
            worst = worst.max((want - got).abs());
        }
        for i in 0..=2000 {
            let a = -100.0 + i as f64 / 10.0; // cross/dot in [-100, 100]
            let want = ae_detmath::atan2(a, 1.0);
            let got = atan_walk32(a as f32) as f64;
            worst = worst.max((want - got).abs());
        }
        // Bounds relaxed 2026-11-28 under the 1% error
        // policy, twice over: the f64 original was pinned
        // at 5e-9 (two half-angle reductions, full
        // polynomials); the walk then moved to one
        // reduction (~2.5e-7 rad analytic) and finally to
        // f32 state, whose rounding alone is ~1e-7
        // relative. 5e-6 leaves an order of margin over
        // both while staying ~2000x below the output
        // budget.
        assert!(worst < 5e-6, "atan_walk32 worst error {worst}");
        // sin_cos_walk32 against detmath on [-1.6, 1.6].
        let mut worst = 0.0f64;
        for i in 0..=3200 {
            let x = -1.6 + i as f64 / 1000.0;
            let (ws, wc) = ae_detmath::sin_cos(x);
            let (gs, gc) = sin_cos_walk32(x as f32);
            worst = worst
                .max((ws - gs as f64).abs())
                .max((wc - gc as f64).abs());
        }
        assert!(worst < 5e-6, "sin_cos_walk32 worst error {worst}");
    }

    #[test]
    fn lane_walk_math_is_the_scalar_walk_math_bit_for_bit() {
        // atan_walk32_lane == atan_walk32 on a dense sweep
        // of both branches, signs and zero.
        for i in -40000..=40000 {
            let t = i as f32 * 0.0025; // [-100, 100]
            assert_eq!(
                atan_walk32_lane(t).to_bits(),
                atan_walk32(t).to_bits(),
                "atan at {t}"
            );
        }
        for t in [0.0f32, -0.0, 1.0, -1.0, 1e-30, -1e-30, 3e7, -3e7] {
            assert_eq!(atan_walk32_lane(t).to_bits(), atan_walk32(t).to_bits());
        }
        // turn_lanes == turn_dir32 per lane, including the
        // perpendicular / antiparallel / zero-field cases
        // and both fallbacks (large curl => |turn| > 1.6).
        let mut state = 0x2545_f491u32;
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for round in 0..2000 {
            let mut dx = [0.0f32; 16];
            let mut dy = [0.0f32; 16];
            let mut fx = [0.0f32; 16];
            let mut fy = [0.0f32; 16];
            let mut curl = [0.0f32; 16];
            for l in 0..16 {
                let a = rnd() * 3.2;
                (dx[l], dy[l]) = (a.cos(), a.sin());
                let b = rnd() * 3.2;
                (fx[l], fy[l]) = (b.cos() * (0.5 + rnd().abs()), b.sin());
                curl[l] = rnd() * if round % 7 == 0 { 400.0 } else { 3.0 };
            }
            (dx[0], dy[0]) = (1.0, 0.0);
            (fx[0], fy[0]) = (0.0, 1.0); // dot == 0
            (fx[1], fy[1]) = (-dx[1], -dy[1]); // antiparallel
            (fx[2], fy[2]) = (0.0, 0.0); // zero field
            let want: Vec<(f32, f32)> = (0..16)
                .map(|l| turn_dir32((dx[l], dy[l]), (fx[l], fy[l]), curl[l], 1.6, 1.0))
                .collect();
            turn_lanes(&mut dx, &mut dy, &fx, &fy, &curl, 1.6, 1.0);
            for l in 0..16 {
                assert_eq!(
                    dx[l].to_bits(),
                    want[l].0.to_bits(),
                    "round {round} lane {l}"
                );
                assert_eq!(
                    dy[l].to_bits(),
                    want[l].1.to_bits(),
                    "round {round} lane {l}"
                );
            }
        }
    }

    #[test]
    fn pow07_matches_pow_within_its_error_bound() {
        assert_eq!(pow07_walk32(0.0), 0.0);
        assert_eq!(pow07_walk32(-0.5), 0.0);
        // (worst absolute, worst relative on x >= 1e-3,
        // worst relative overall)
        let mut worst = (0.0f64, 0.0f64, 0.0f64);
        let mut check = |x: f32| {
            let want = (x as f64).powf(0.7);
            let got = pow07_walk32(x) as f64;
            let rel = ((got - want) / want).abs();
            worst.0 = worst.0.max((got - want).abs());
            if x >= 1e-3 {
                worst.1 = worst.1.max(rel);
            }
            worst.2 = worst.2.max(rel);
        };
        for i in 1..=100_000 {
            check(i as f32 / 100_000.0);
        }
        for i in 0..=2000 {
            check(10f32.powf(-19.9 + i as f32 * 0.00995));
        }
        assert!(
            worst.0 < 4e-7,
            "pow07_walk32 worst absolute error {}",
            worst.0
        );
        assert!(
            worst.1 < 1e-6,
            "pow07_walk32 worst relative error {}",
            worst.1
        );
        assert!(
            worst.2 < 5e-6,
            "pow07_walk32 worst relative error {}",
            worst.2
        );
    }

    /// Field and premultiplied source of busy_image under
    /// everything_on, for the post-pass tests.
    fn post_fixture(w: usize, h: usize) -> (Settings, Derived, FieldSet, Vec<[f64; 4]>) {
        let img = busy_image(w, h);
        let s = everything_on().sanitized();
        let dv = Derived::new(&s);
        assert!(dv.glow_on && dv.line_on);
        let src: Vec<[f64; 4]> = img.pixels.iter().map(|&p| decode_premul(p)).collect();
        let luma: Vec<f64> = src.iter().map(|p| luminance(p[0], p[1], p[2])).collect();
        let (fs, _) = build_field(&s, &dv, luma, w, h, 1);
        (s, dv, fs, src)
    }

    #[test]
    fn post_lane_traces_follow_the_scalar_trajectories() {
        // The lane traces' trajectories are bit-identical
        // to post_trace_pair's — the walked lengths, a pure
        // function of the trajectory, match exactly — and
        // the f32 samples stay within a tight bound of the
        // scalar f64 samples.
        let (w, h) = (72, 54);
        let (s, dv, fs, src) = post_fixture(w, h);
        let img32 = Post::new(&s, &dv, &fs, &src, &src, w, h, 1, false).img32;
        let from = Starts::new(&fs, w, 0, h);
        let glow = TraceSpec::new(dv.glow_steps, dv.glow_hstep);
        let line = TraceSpec::new(dv.line_steps, dv.line_hstep);
        let weights = |steps: i32| -> Vec<f64> {
            (0..steps)
                .map(|i| {
                    let a = std::f64::consts::PI * (i + 1) as f64 / steps as f64;
                    0.5 + 0.5 * ae_detmath::sin_cos(a).1
                })
                .collect()
        };
        let (gw, lw) = (weights(dv.glow_steps), weights(dv.line_steps));
        let cell32 = s.line_grain.max(0.6) as f32;
        let curv = s.curvature as f32;
        let (mut worst_glow, mut worst_line) = (0.0f64, 0.0f64);
        for y in (0..h).step_by(5) {
            for x0 in (0..w).step_by(PT_PIX) {
                let xs: [usize; PT_PIX] = std::array::from_fn(|k| (x0 + k).min(w - 1));
                let yf = y as f64;
                let g = glow_group(&fs, &from, &img32, w, h, &xs, y, &glow, curv);
                let l = line_group(&fs, &from, &xs, y, &line, cell32, curv);
                for k in 0..PT_PIX {
                    let p = (xs[k] as f64, yf);
                    let gs = |wp: (f64, f64)| -> [f64; 3] {
                        let c = sample_rgba(&src, w, h, wp.0, wp.1);
                        let hl = clamp01((luminance(c[0], c[1], c[2]) - 0.55) / 0.45);
                        [hl * c[0], hl * c[1], hl * c[2]]
                    };
                    let ((gf, _), (gb, _)) =
                        post_trace_pair(&s, &fs, p, dv.glow_steps, dv.glow_hstep, &gw, gs);
                    for ch in 0..3 {
                        worst_glow = worst_glow
                            .max((gf[ch] - g[k][0][ch]).abs())
                            .max((gb[ch] - g[k][1][ch]).abs());
                    }
                    let ls = |wp: (f64, f64)| -> [f64; 3] {
                        let n = line_noise(wp.0, wp.1, fs.phi_at(wp.0, wp.1), s.line_grain);
                        [n, n, n]
                    };
                    let ((lf, lenf), (lb, lenb)) =
                        post_trace_pair(&s, &fs, p, dv.line_steps, dv.line_hstep, &lw, ls);
                    assert_eq!(lenf.to_bits(), l[k][0].1.to_bits(), "fwd length at {p:?}");
                    assert_eq!(lenb.to_bits(), l[k][1].1.to_bits(), "bwd length at {p:?}");
                    worst_line = worst_line
                        .max((lf[0] - l[k][0].0).abs())
                        .max((lb[0] - l[k][1].0).abs());
                }
            }
        }
        // The output budget is 1e-2; the line average
        // reaches the output through a gain of ~5.
        assert!(worst_glow < 2e-6, "glow average worst diff {worst_glow}");
        assert!(worst_line < 2e-5, "line average worst diff {worst_line}");
    }

    /// Text-like shapes on transparency, with flat areas of
    /// several alphas, some noise and some light.
    fn patchwork(w: usize, h: usize) -> Image {
        image(w, h, |x, y| {
            let n = hash21(x as f32, y as f32);
            match (x / 37 + 2 * (y / 41)) % 6 {
                0 | 3 => [0.0, 0.0, 0.0, 0.0],
                1 => [0.3, 0.1, 0.77, 0.35],
                2 => [n, 0.9, 1.0 - n, 1.0],
                4 => [1.0, 0.2, 0.05, 1.0],
                _ => [0.2 * n, 0.1, 0.0, n],
            }
        })
    }

    #[test]
    fn left_out_walks_and_samples_do_not_show() {
        let (w, h) = (300, 170);
        let img = patchwork(w, h);
        let src: Vec<[f64; 4]> = img.pixels.iter().map(|p| decode_premul(*p)).collect();
        let luma: Vec<f64> = src.iter().map(|p| luminance(p[0], p[1], p[2])).collect();
        for (strength, glow, blank) in [(0.6, 0.0, false), (2.0, 0.0, false), (0.6, 1.0, true)] {
            let s = Settings {
                strength,
                glow,
                radius: 20.0,
                flow_length: 24.0,
                chroma: 0.5,
                ..Settings::default()
            }
            .sanitized();
            let dv = Derived::new(&s);
            let (fs, _) = build_field(&s, &dv, luma.clone(), w, h, 1);
            let run = |skip: bool, simd: bool| {
                let ctx = AdvCtx {
                    s: &s,
                    dv: &dv,
                    fs: &fs,
                    src: &src,
                    w,
                    h,
                    simd,
                    still: skip.then(|| still_tiles(&img, blank, 1)),
                };
                if let Some(still) = &ctx.still {
                    let kept = still.lacking.last().expect("not empty");
                    assert!((*kept as usize) < still.cols * still.rows);
                }
                let comp = advect_frame(&ctx, 1);
                let mut post = Post::new(&s, &dv, &fs, &comp, &src, w, h, 1, simd);
                if !skip {
                    post.dark = None;
                }
                let from = Starts::new(&fs, w, 0, h);
                let mut out = vec![[0.0f32; 4]; w * h];
                post.rows(0, Some(&from), &mut comp.clone(), &mut out);
                out
            };
            let plain = run(false, false);
            for simd in [false, true] {
                for (a, b) in run(true, simd).iter().zip(&plain) {
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn stretch_tiles_follow_whole_passes() {
        for (w, h, flow_length, steps) in [
            (211, 97, 60.0, 192.0),
            (133, 150, 600.0, 32.0),
            (9, 200, 90.0, 64.0),
        ] {
            let img = patchwork(w, h);
            let src: Vec<[f64; 4]> = img.pixels.iter().map(|p| decode_premul(*p)).collect();
            let luma: Vec<f64> = src.iter().map(|p| luminance(p[0], p[1], p[2])).collect();
            let s = Settings {
                stretch: 1.0,
                flow_length,
                steps: steps as i32,
                radius: 40.0,
                stretch_swirl: 0.3,
                ..Settings::default()
            }
            .sanitized();
            let dv = Derived::new(&s);
            let (fs, edges) = build_field(&s, &dv, luma, w, h, 1);
            let [conf, mc] = edges.confidence(&s, &dv, 1);
            let prio = priority(&s, &dv, &conf, &mc, w, h, 1);
            // Every pixel in every pass.
            let mut cur = vec![Aligned([0.0; 4]); w * h];
            for (y, row) in cur.chunks_exact_mut(w).enumerate() {
                pick_row(&dv, &fs, &src, &prio[y * w..][..w], w, h, y, row);
            }
            let mut cur: Vec<[f64; 4]> = cur.into_iter().map(|px| px.0).collect();
            for _ in 0..dv.st_steps {
                let next = |i: usize| {
                    let (x, y) = ((i % w) as f64, (i / w) as f64);
                    let r = fs.radial_at(x, y).map(|r| r * dv.st_step_px);
                    let mut up = sample_rgba(&cur, w, h, x - r[0], y - r[1]);
                    up[3] -= dv.tie;
                    if up[3] > cur[i][3] {
                        up
                    } else {
                        cur[i]
                    }
                };
                cur = (0..w * h).map(next).collect();
            }
            for workers in [1, 5] {
                let t = stretch(&dv, &fs, &src, &prio, w, h, workers);
                for (i, a) in cur.iter().enumerate() {
                    let b = t[i / w * (w + 1) + i % w].0;
                    assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "{i} of {w}x{h}");
                }
            }
        }
    }

    /// The post pass over a composite that is the source.
    #[allow(clippy::too_many_arguments)]
    fn post(
        s: &Settings,
        dv: &Derived,
        fs: &FieldSet,
        src: &[[f64; 4]],
        w: usize,
        h: usize,
        workers: usize,
        simd: bool,
    ) -> Vec<[f32; 4]> {
        let post = Post::new(s, dv, fs, src, src, w, h, workers, simd);
        let run = |y0: usize, out: &mut [[f32; 4]]| {
            let from = Starts::new(fs, w, y0, out.len() / w);
            let mut rows = src[y0 * w..][..out.len()].to_vec();
            post.rows(y0, Some(&from), &mut rows, out);
        };
        // SAFETY: `rows` writes them all.
        unsafe { new_rows(w * h, w, 5, workers, run) }
    }

    #[test]
    fn post_simd_and_baseline_builds_agree_bit_for_bit() {
        let (w, h) = (61, 47); // odd width: padded last group
        let (s, dv, fs, src) = post_fixture(w, h);
        let fast = post(&s, &dv, &fs, &src, w, h, 2, true);
        let base = post(&s, &dv, &fs, &src, w, h, 1, false);
        for (a, b) in fast.iter().zip(&base) {
            for ch in 0..4 {
                assert_eq!(a[ch].to_bits(), b[ch].to_bits());
            }
        }
    }

    #[test]
    fn advect_simd_and_baseline_builds_agree_bit_for_bit() {
        // everything_on has chroma (three capture points)
        // and shade; the odd width pads the last group.
        let (w, h) = (61, 47);
        let (s, dv, fs, src) = post_fixture(w, h);
        assert!(dv.steps_r != dv.adv_steps && dv.steps_b != dv.adv_steps);
        let fast = advect(&s, &dv, &fs, &src, w, h, 2, true);
        let base = advect(&s, &dv, &fs, &src, w, h, 1, false);
        for (a, b) in fast.iter().zip(&base) {
            for ch in 0..4 {
                assert_eq!(a[ch].to_bits(), b[ch].to_bits());
            }
        }
    }

    #[test]
    fn round_even_matches_dotnet() {
        assert_eq!(round_even(2.5), 2);
        assert_eq!(round_even(3.5), 4);
        assert_eq!(round_even(112.5), 112);
        assert_eq!(round_even(113.5), 114);
        assert_eq!(round_even(0.4), 0);
        assert_eq!(round_even(-2.5), -2);
    }

    #[test]
    fn sanitized_applies_the_processor_clamps() {
        let s = Settings {
            radius: 1e9,
            curvature: -5.0,
            steps: 9999,
            strength: f64::NAN,
            line_grain: 0.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.radius, 4000.0);
        assert_eq!(s.curvature, 0.0);
        assert_eq!(s.steps, 512);
        assert_eq!(s.strength, Settings::default().strength);
        assert_eq!(s.line_grain, 0.1);
    }

    #[test]
    fn noise_lattice_points_and_range() {
        // Value noise interpolates the hash lattice: at
        // integer coordinates it IS the hash.
        for (x, y) in [(0.0f32, 0.0f32), (3.0, 5.0), (17.0, 11.0), (101.0, 57.0)] {
            assert_eq!(value_noise(x, y), hash21(x, y));
            let v = value_noise(x, y);
            assert!((0.0..1.0).contains(&v), "{v}");
        }
        // Interior points stay in range too.
        let mut x = 0.13f32;
        while x < 40.0 {
            let v = value_noise(x, x * 1.7 + 0.31);
            assert!((0.0..1.0).contains(&v), "{v}");
            x += 0.37;
        }
    }

    #[test]
    fn flat_image_is_unchanged_at_defaults() {
        // No edges -> no confidence -> the walk samples a
        // constant colour field; every tap returns the same
        // pixel, so the frame passes through bit for bit.
        let img = image(48, 32, |_, _| [0.3, 0.5, 0.7, 1.0]);
        let out = render(Settings::default(), &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn identity_settings_return_the_input() {
        let img = image(40, 30, |x, y| [x as f32 / 40.0, y as f32 / 30.0, 0.25, 1.0]);
        let s = Settings {
            strength: 0.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn tiny_frames_pass_through() {
        let img = busy_image(3, 3);
        let out = render(everything_on(), &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn edge_field_points_across_the_edge() {
        // Left half black, right half white: the field must
        // ignite on the boundary (high confidence, amplitude
        // and a direction across the edge) and stay quiet
        // far away.
        let (w, h) = (64usize, 48usize);
        let luma: Vec<f64> = (0..w * h)
            .map(|i| if (i % w) < w / 2 { 0.0 } else { 1.0 })
            .collect();
        let s = Settings::default().sanitized();
        let dv = Derived::new(&s);
        let (fs, edges) = build_field(&s, &dv, luma, w, h, 1);
        let [conf, _] = edges.confidence(&s, &dv, 1);
        let mid = h / 2;
        let boundary = (w / 2) as f64;
        assert!(
            conf[mid * w + w / 2] > 0.5,
            "conf {}",
            conf[mid * w + w / 2]
        );
        assert!(conf[mid * w + 2] < 0.05, "conf {}", conf[mid * w + 2]);
        let a = fs.a_at(boundary, mid as f64);
        assert!(a[0] > 0.8, "dir {a:?}");
        assert!(a[1].abs() < 0.3, "dir {a:?}");
        let amp_edge = fs.amp_at(boundary, mid as f64);
        let amp_flat = fs.amp_at(2.0, mid as f64);
        assert!(amp_edge > amp_flat, "{amp_edge} vs {amp_flat}");
        assert!(fs.phi_at(boundary, mid as f64) > 0.5);
    }

    #[test]
    fn stretch_pulls_colour_outward_from_the_silhouette() {
        // White disc on black, strength 0 (no advection):
        // the stretch alone must paint the disc's colour
        // outward along the radial direction, gated by the
        // propagated priority — and leave pixels beyond the
        // propagation reach (one FlowLength) black.
        let (w, h) = (240usize, 240usize);
        let img = image(w, h, |x, y| {
            let dx = x as f32 - 120.0;
            let dy = y as f32 - 120.0;
            let v = if dx * dx + dy * dy < 12.0 * 12.0 {
                1.0
            } else {
                0.0
            };
            [v, v, v, 1.0]
        });
        let s = Settings {
            strength: 0.0,
            stretch: 1.0,
            gate: 0.0,
            flow_length: 60.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        let near = out.pixels[120 * w + 140]; // 20 px from centre, outside the disc
        assert!(near[0] > 0.3, "near {near:?}");
        // 105 px from the centre: past the confidence
        // region (~25 px for this hard edge) plus the 60 px
        // propagation reach, so its score never leaves zero
        // and its own pick sees only black. (A pixel INSIDE
        // the reach does get painted — with the edge-blend
        // colour from where phi peaks: the ring itself,
        // since the pick sources colour uphill in phi.)
        let far = out.pixels[120 * w + 225];
        assert!(far[0] < 0.05, "far {far:?}");
        let inside = out.pixels[120 * w + 120];
        assert!(inside[0] > 0.9, "inside {inside:?}");
    }

    #[test]
    fn region_matches_the_full_frame() {
        let img = busy_image(72, 54);
        let s = everything_on();
        let full = render(s, &img);
        let part = render_rect(s, &img, (0, 0), (13, 9), 30, 22);
        for y in 0..22 {
            for x in 0..30 {
                assert_eq!(
                    part.pixels[y * 30 + x],
                    full.pixels[(9 + y) * 72 + (13 + x)],
                    "at {x},{y}"
                );
            }
        }
    }

    #[test]
    fn worker_count_does_not_change_the_picture() {
        let img = busy_image(72, 54);
        let s = everything_on();
        let one = render_with_workers(s, &img, 1);
        let many = render_with_workers(s, &img, 4);
        assert_eq!(one.pixels, many.pixels);
    }

    #[test]
    fn nan_and_hdr_inputs_stay_finite() {
        let img = image(24, 18, |x, y| match (x, y) {
            (0, 0) => [f32::NAN, 0.0, 0.0, 1.0],
            (1, 0) => [f32::INFINITY, 2.0, -1.0, 1.0],
            (2, 0) => [0.5, 0.5, 0.5, 0.0],
            (3, 0) => [4.0, 4.0, 4.0, 0.5],
            _ => [0.2, 0.4, 0.6, 1.0],
        });
        let out = render(everything_on(), &img);
        for px in &out.pixels {
            for v in px {
                assert!(v.is_finite(), "{px:?}");
            }
        }
    }

    #[test]
    fn defaults_actually_move_the_picture() {
        // The showcase property: at defaults the effect is
        // NOT an identity — edges comb visibly.
        let img = busy_image(96, 72);
        let out = render(Settings::default(), &img);
        let mut changed = 0usize;
        for (a, b) in img.pixels.iter().zip(out.pixels.iter()) {
            if a != b {
                changed += 1;
            }
        }
        assert!(changed > 500, "only {changed} pixels changed");
    }
}
