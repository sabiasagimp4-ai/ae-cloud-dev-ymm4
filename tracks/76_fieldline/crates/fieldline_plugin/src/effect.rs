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
use ae_plugin_kit::parallel::for_each_row_chunk;
use std::sync::atomic::{AtomicBool, Ordering};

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

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// HLSL `smoothstep` (the confidence curve).
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = clamp01((x - e0) / (e1 - e0));
    t * t * (3.0 - 2.0 * t)
}

/// Rec.709 luma (the original's `saLuma`), applied to
/// premultiplied colour as stored — no transfer-function
/// conversion anywhere in the pipeline.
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

/// Rotate a 2-vector by `ang` radians (detmath sin/cos).
fn rotate(v: (f64, f64), ang: f64) -> (f64, f64) {
    let (s, c) = ae_detmath::sin_cos(ang);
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
fn frac_hlsl(x: f32) -> f32 {
    x - x.floor()
}

/// The original's hash21: a frac scramble of the lattice
/// point, in [0, 1).
fn hash21(px: f32, py: f32) -> f32 {
    let mut x = frac_hlsl(px * 0.1031);
    let mut y = frac_hlsl(py * 0.1030);
    let d = x * (y + 33.33) + y * (x + 33.33);
    x += d;
    y += d;
    frac_hlsl((x + y) * x)
}

/// Smooth value noise over the f32 hash lattice, [0, 1).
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

/// Bilinear sample of a single plane at a continuous
/// position, coordinates clamped to the frame.
fn sample1(p: &[f64], w: usize, h: usize, x: f64, y: f64) -> f64 {
    // The clamp is the identity for in-frame positions
    // (the overwhelming majority); NaN fails the range
    // test and takes the clamped path, as before.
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
    let v00 = p[iy * w + ix];
    let v10 = p[iy * w + ix1];
    let v01 = p[iy1 * w + ix];
    let v11 = p[iy1 * w + ix1];
    (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
}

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

    /// One channel of an interleaved texture (the field
    /// textures are stored interleaved so the four texels
    /// a walk step reads share cache lines).
    fn get_ch<const N: usize>(&self, p: &[[f64; N]], ch: usize) -> f64 {
        p[self.i00][ch] * self.w00
            + p[self.i10][ch] * self.w10
            + p[self.i01][ch] * self.w01
            + p[self.i11][ch] * self.w11
    }

    /// All four channels of an interleaved RGBA texture.
    /// Fetches the four texels once (the per-channel form
    /// re-indexed the texture for every channel); the
    /// per-channel sums keep get_ch's exact order.
    fn get4(&self, p: &[[f64; 4]]) -> [f64; 4] {
        let t00 = p[self.i00];
        let t10 = p[self.i10];
        let t01 = p[self.i01];
        let t11 = p[self.i11];
        [
            t00[0] * self.w00 + t10[0] * self.w10 + t01[0] * self.w01 + t11[0] * self.w11,
            t00[1] * self.w00 + t10[1] * self.w10 + t01[1] * self.w01 + t11[1] * self.w11,
            t00[2] * self.w00 + t10[2] * self.w10 + t01[2] * self.w01 + t11[2] * self.w11,
            t00[3] * self.w00 + t10[3] * self.w10 + t01[3] * self.w01 + t11[3] * self.w11,
        ]
    }
}

impl Bilerp {
    /// The walks' hybrid sample: this Bilerp's texel
    /// selection (computed from the f64 walk position)
    /// and weights — cast to f32 only at the end — over
    /// the f32 field texture. The walks' first f32
    /// version quantised the sample POSITION to f32
    /// (ulp ~1e-4 px at frame scale), and that positional
    /// jitter — not the f32 values — was what flipped
    /// near-singularity trajectories past the output
    /// budget: at a singularity core the direction field
    /// rotates within a texel, so reading it from a
    /// shifted position is a categorical change, while a
    /// ~3e-8 weight rounding is a smooth value
    /// perturbation of the same size as the texels' own
    /// f32 quantisation. Selecting texels in f64 and
    /// rounding only the weights keeps the jitter out
    /// and the texture half-width.
    #[inline]
    fn get4_walk(&self, p: &[WalkTexel]) -> [f32; 4] {
        let (w00, w10, w01, w11) = (
            self.w00 as f32,
            self.w10 as f32,
            self.w01 as f32,
            self.w11 as f32,
        );
        let t00 = p[self.i00].0;
        let t10 = p[self.i10].0;
        let t01 = p[self.i01].0;
        let t11 = p[self.i11].0;
        [
            t00[0] * w00 + t10[0] * w10 + t01[0] * w01 + t11[0] * w11,
            t00[1] * w00 + t10[1] * w10 + t01[1] * w01 + t11[1] * w11,
            t00[2] * w00 + t10[2] * w10 + t01[2] * w01 + t11[2] * w11,
            t00[3] * w00 + t10[3] * w10 + t01[3] * w01 + t11[3] * w11,
        ]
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

/// Blur one plane. Sigma below 0.05 (or non-finite) is the
/// identity, matching the reference's model of a zero
/// D2D blur sigma.
fn blur_plane(src: &[f64], w: usize, h: usize, sigma: f64, workers: usize) -> Vec<f64> {
    if !sigma.is_finite() || sigma < 0.05 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let k = gaussian_kernel(sigma);
    let r = k.len() / 2;

    // Both passes accumulate each output's taps in kernel
    // order starting from 0.0, exactly as the original
    // per-pixel loops did; the tap loop is hoisted outside
    // the pixel loop so every tap is a sequential sweep
    // over a row (the vertical pass previously re-read the
    // intermediate column-strided, once per output pixel).
    // Static contiguous chunks on purpose: each thread's
    // vertical pass then slides one window of 2r + 1
    // source rows down its own chunk (row reuse from its
    // cache). Dynamically claimed small blocks were
    // measured 25% slower for the field build — every
    // block re-reads its whole window.
    let mut tmp = vec![0.0; src.len()];
    for_each_row_chunk(&mut tmp, w, workers, |y0, chunk| {
        blur_h_rows_dispatch(src, chunk, y0, w, &k, r)
    });

    let mut out = vec![0.0; src.len()];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        blur_v_rows_dispatch(&tmp, chunk, y0, w, h, &k, r)
    });
    out
}

/// Rows processed together by the vertical blur pass.
const BLUR_V_BLOCK: usize = 8;

/// The horizontal pass over the rows of `chunk` (first row
/// y0), compiled for AVX2 when available: the tap loops
/// are plain f64 multiply-adds, so 4-wide lanes give the
/// same IEEE results as the baseline build's 2-wide ones.
fn blur_h_rows_dispatch(src: &[f64], chunk: &mut [f64], y0: usize, w: usize, k: &[f64], r: usize) {
    #[inline(always)]
    fn rows(src: &[f64], chunk: &mut [f64], y0: usize, w: usize, k: &[f64], r: usize) {
        for (row, out_row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + row;
            blur_row(&src[y * w..(y + 1) * w], out_row, k, r);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(src: &[f64], chunk: &mut [f64], y0: usize, w: usize, k: &[f64], r: usize) {
            rows(src, chunk, y0, w, k, r)
        }
        // SAFETY: AVX2 availability was checked above.
        return unsafe { avx2(src, chunk, y0, w, k, r) };
    }
    rows(src, chunk, y0, w, k, r)
}

/// The vertical pass over the rows of `chunk` (first row
/// y0) from the horizontally blurred `tmp`, AVX2 when
/// available. Output rows go in blocks of BLUR_V_BLOCK
/// with the tap loop outside the block, so consecutive
/// taps of the block's rows read overlapping source rows
/// from cache instead of streaming all 2r + 1 source rows
/// from memory once per output row. Every output still
/// accumulates its taps in kernel order starting from
/// 0.0, so the result is bit-identical.
fn blur_v_rows_dispatch(
    tmp: &[f64],
    chunk: &mut [f64],
    y0: usize,
    w: usize,
    h: usize,
    k: &[f64],
    r: usize,
) {
    #[inline(always)]
    fn rows(tmp: &[f64], chunk: &mut [f64], y0: usize, w: usize, h: usize, k: &[f64], r: usize) {
        for (blk, block) in chunk.chunks_mut(BLUR_V_BLOCK * w).enumerate() {
            let yb = y0 + blk * BLUR_V_BLOCK;
            for (ki, &kv) in k.iter().enumerate() {
                for (row, out_row) in block.chunks_mut(w).enumerate() {
                    let y = yb + row;
                    let sy =
                        (y as isize + ki as isize - r as isize).clamp(0, h as isize - 1) as usize;
                    let src_row = &tmp[sy * w..(sy + 1) * w];
                    for x in 0..w {
                        out_row[x] += kv * src_row[x];
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(
            tmp: &[f64],
            chunk: &mut [f64],
            y0: usize,
            w: usize,
            h: usize,
            k: &[f64],
            r: usize,
        ) {
            rows(tmp, chunk, y0, w, h, k, r)
        }
        // SAFETY: AVX2 availability was checked above.
        return unsafe { avx2(tmp, chunk, y0, w, h, k, r) };
    }
    rows(tmp, chunk, y0, w, h, k, r)
}

/// One row of the horizontal blur pass, tap-major: for
/// each tap, the pixels it reaches read the source row
/// shifted by the tap offset; the border segments (where
/// the shifted index would leave the row) read the edge
/// texel, matching the per-tap clamp of the original.
#[inline(always)]
fn blur_row(src_row: &[f64], out_row: &mut [f64], k: &[f64], r: usize) {
    let w = src_row.len();
    for (ki, &kv) in k.iter().enumerate() {
        let d = ki as isize - r as isize;
        if d < 0 {
            let left = (-d as usize).min(w);
            let edge = src_row[0];
            for x in 0..left {
                out_row[x] += kv * edge;
            }
            for x in left..w {
                out_row[x] += kv * src_row[(x as isize + d) as usize];
            }
        } else if d > 0 {
            let main = w.saturating_sub(d as usize);
            for x in 0..main {
                out_row[x] += kv * src_row[x + d as usize];
            }
            let edge = src_row[w - 1];
            for x in main..w {
                out_row[x] += kv * edge;
            }
        } else {
            for x in 0..w {
                out_row[x] += kv * src_row[x];
            }
        }
    }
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
    let add = ((target * target - prev * prev).max(0.0)).sqrt().min(250.0);
    if add >= 0.05 {
        // NOTE: a half-resolution round trip for the
        // large increments was tried and rejected. The
        // blur-level error is only ~1e-3, but the spread
        // planes feed a direction field that is
        // ill-conditioned wherever opposing edges cancel:
        // after normalisation, a 1e-3 perturbation of the
        // spread vector is an O(1) direction change, and
        // the cross-check's >1 LSB pixel share went from
        // 0.02% to 9-35%. The chain stays exact.
        // Several planes blur concurrently, splitting the
        // workers between them: each small-plane blur alone
        // is dominated by its fixed per-pass cost. Every
        // plane's result is independent of its worker count.
        if planes.len() > 1 && workers >= 2 * planes.len() {
            let per = workers / planes.len();
            ae_plugin_kit::scoped::scope(|scope| {
                for p in planes.iter_mut() {
                    scope.spawn(move || {
                        let blurred = blur_plane(p, w, h, add, per);
                        *p = blurred;
                    });
                }
            });
        } else {
            for p in planes.iter_mut() {
                let blurred = blur_plane(p, w, h, add, workers);
                *p = blurred;
            }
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
fn halve(src: &[f64], w: usize, h: usize) -> (Vec<f64>, usize, usize) {
    let nw = if w >= 2 { w / 2 } else { 1 };
    let nh = if h >= 2 { h / 2 } else { 1 };
    let fx = if w >= 2 { 2 } else { 1 };
    let fy = if h >= 2 { 2 } else { 1 };
    let mut out = vec![0.0; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let mut acc = 0.0;
            for dy in 0..fy {
                for dx in 0..fx {
                    acc += src[(y * fy + dy) * w + (x * fx + dx)];
                }
            }
            out[y * nw + x] = acc / (fx * fy) as f64;
        }
    }
    (out, nw, nh)
}

/// The reduction chain's final 1x1 value: the (truncation
/// semantics included) mean of the plane.
fn reduce_mean(src: &[f64], w: usize, h: usize) -> f64 {
    let mut cur = src.to_vec();
    let (mut cw, mut ch) = (w, h);
    while cw > 1 || ch > 1 {
        let (next, nw, nh) = halve(&cur, cw, ch);
        cur = next;
        cw = nw;
        ch = nh;
    }
    cur[0]
}

/// Global RMS of a plane, the original's saRms: the
/// reduction chain over (x^2, 1) read back as sqrt(R/G).
fn global_rms(src: &[f64], w: usize, h: usize) -> f64 {
    let sq: Vec<f64> = src.iter().map(|v| v * v).collect();
    reduce_mean(&sq, w, h).max(0.0).sqrt()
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
fn decode_premul(p: [f32; 4]) -> [f64; 4] {
    let c = clean(p);
    let a = c[3] as f64;
    [c[0] as f64 * a, c[1] as f64 * a, c[2] as f64 * a, a]
}

/// Encode one composited (premultiplied) pixel back to
/// the kit's straight form. At alpha 0 the colour is
/// zero by construction.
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
/// [dir.x, dir.y, flow, curl, phi_n, 0, 0, 0]. Padded to
/// 32 bytes and aligned so a texel never straddles a
/// cache line (two horizontally adjacent texels share
/// one line half the time).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(32))]
struct WalkTexel([f32; 8]);

/// The half-resolution field textures the full-resolution
/// passes sample: FieldA (unit direction, step gate,
/// curl), FieldB (amplitude envelope, normalised edge
/// strength, coherence resolution) and the radial
/// (downhill-of-phi_n) direction the stretch follows.
pub struct FieldSet {
    pub fw: usize,
    pub fh: usize,
    /// FieldA interleaved: [dir.x, dir.y, flow, curl].
    a: Vec<[f64; 4]>,
    /// FieldA as f32, for the walks (2026-11-28
    /// approximation round): the walks sample FieldA
    /// hundreds of millions of times per frame on a
    /// serial dependency chain, so they run on this
    /// half-width copy with f32 state throughout. The
    /// one-time starts (a_amp_res_at) and every other
    /// pass keep the f64 texture. Since the 2026-11-28
    /// line_glow round each texel also carries phi_n
    /// (FieldB's normalised edge strength) so the line
    /// trace's per-step noise seed comes out of the
    /// same four texel fetches as the step's direction.
    w32: Vec<WalkTexel>,
    /// FieldB interleaved: [amp, phi_n, res].
    b: Vec<[f64; 3]>,
    /// Radial direction interleaved: [x, y].
    r: Vec<[f64; 2]>,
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

    /// FieldA at a full-resolution position:
    /// [dir.x, dir.y, flow, curl].
    pub fn a_at(&self, x: f64, y: f64) -> [f64; 4] {
        self.bilerp(x, y).get4(&self.a)
    }

    /// The walks' per-step FieldA sample: texel
    /// selection in f64 at the f64 walk position, blend
    /// in f32 over the f32 texture (see
    /// Bilerp::get4_walk for why the position is not
    /// quantised).
    #[inline]
    pub fn a_at_walk(&self, x: f64, y: f64) -> [f32; 4] {
        self.bilerp(x, y).get4_walk(&self.w32)
    }

    /// FieldA plus FieldB amplitude/resolution at one
    /// full-resolution position, sharing one set of
    /// bilinear weights (the advect pass reads all three
    /// at its start point; the values are the same ones
    /// a_at and amp_res_at return separately).
    pub fn a_amp_res_at(&self, x: f64, y: f64) -> ([f64; 4], f64, f64) {
        let b = self.bilerp(x, y);
        (b.get4(&self.a), b.get_ch(&self.b, 0), b.get_ch(&self.b, 2))
    }

    /// FieldB amplitude and resolution at a
    /// full-resolution position, weights shared.
    pub fn amp_res_at(&self, x: f64, y: f64) -> (f64, f64) {
        let b = self.bilerp(x, y);
        (b.get_ch(&self.b, 0), b.get_ch(&self.b, 2))
    }

    /// FieldB amplitude at a full-resolution position.
    pub fn amp_at(&self, x: f64, y: f64) -> f64 {
        self.bilerp(x, y).get_ch(&self.b, 0)
    }

    /// FieldB normalised edge strength at a full-resolution position.
    pub fn phi_at(&self, x: f64, y: f64) -> f64 {
        self.bilerp(x, y).get_ch(&self.b, 1)
    }

    /// The radial direction at a full-resolution position,
    /// as stored (bilinear of unit vectors is not itself
    /// renormalised — the shaders use the sampled value
    /// as-is, and so does the stretch).
    pub fn radial_at(&self, x: f64, y: f64) -> [f64; 2] {
        let b = self.bilerp(x, y);
        [b.get_ch(&self.r, 0), b.get_ch(&self.r, 1)]
    }
}

/// Gradient of a field plane at field-resolution index
/// coordinates, central differences at +/- r texels. The
/// step is rounded through f32 first: the original's
/// shader constants carry it as a float.
fn grad_at(p: &[f64], w: usize, h: usize, x: usize, y: usize, step: f64) -> (f64, f64) {
    let r = (step.max(1.0) as f32) as f64;
    let (fx, fy) = (x as f64, y as f64);
    let gx = (sample1(p, w, h, fx + r, fy) - sample1(p, w, h, fx - r, fy)) / (2.0 * r);
    let gy = (sample1(p, w, h, fx, fy + r) - sample1(p, w, h, fx, fy - r)) / (2.0 * r);
    (gx, gy)
}

/// The x component of grad_at alone, with identical
/// arithmetic (the curl in P4b reads only this component
/// of vy's gradient; the discarded y component cost two
/// bilinear samples per pixel).
fn grad_x_at(p: &[f64], w: usize, h: usize, x: usize, y: usize, step: f64) -> f64 {
    let r = (step.max(1.0) as f32) as f64;
    let (fx, fy) = (x as f64, y as f64);
    (sample1(p, w, h, fx + r, fy) - sample1(p, w, h, fx - r, fy)) / (2.0 * r)
}

/// The y component of grad_at alone, with identical
/// arithmetic (the curl in P4b reads only this component
/// of vx's gradient).
fn grad_y_at(p: &[f64], w: usize, h: usize, x: usize, y: usize, step: f64) -> f64 {
    let r = (step.max(1.0) as f32) as f64;
    let (fx, fy) = (x as f64, y as f64);
    (sample1(p, w, h, fx, fy + r) - sample1(p, w, h, fx, fy - r)) / (2.0 * r)
}

/// Spawn one scoped thread per pre-split chunk, passing
/// the chunk and its ordinal. Used to parallelise the
/// field build's per-pixel stages, whose outputs are
/// several separate planes at once (for_each_row_chunk
/// drives a single buffer). Every such stage's per-pixel
/// math is a pure function of shared read-only inputs, so
/// the result is identical for any worker count.
fn spawn_chunks<T: Send>(items: Vec<T>, f: impl Fn(T, usize) + Sync) {
    ae_plugin_kit::scoped::scope(|scope| {
        let f = &f;
        for (idx, item) in items.into_iter().enumerate() {
            scope.spawn(move || f(item, idx));
        }
    });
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

/// Run `f(y, row)` over every row of `out` (`row_len`
/// elements per row) on up to `workers` threads that
/// claim rows one at a time from a shared queue. The
/// walks' cost per row varies by an order of magnitude
/// (flow gating, frame edges) and the target CPU mixes
/// fast and slow cores, so static contiguous chunks
/// (for_each_row_chunk) leave threads idle at the end.
/// Each row is a pure function of shared read-only
/// inputs, so the result is identical for any worker
/// count and any claim order.
fn for_each_row_dynamic<T: Send>(
    out: &mut [T],
    row_len: usize,
    workers: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if out.is_empty() || row_len == 0 {
        return;
    }
    let rows: Vec<(usize, &mut [T])> = out.chunks_mut(row_len).enumerate().collect();
    let n = rows.len();
    if workers <= 1 || n <= 1 {
        for (y, row) in rows {
            f(y, row);
        }
        return;
    }
    let queue = std::sync::Mutex::new(rows.into_iter());
    ae_plugin_kit::scoped::scope(|scope| {
        for _ in 0..workers.min(n) {
            scope.spawn(|| loop {
                let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                match next {
                    Some((y, row)) => f(y, row),
                    None => break,
                }
            });
        }
    });
}

/// Build the field from the frame's premultiplied luma.
/// Also returns the full-resolution confidence texture
/// (conf*n in RG, conf, mag_n*conf in A — kept as separate
/// planes) because the priority pass reads it at full
/// resolution.
fn build_field(
    s: &Settings,
    dv: &Derived,
    luma: &[f64],
    w: usize,
    h: usize,
    workers: usize,
) -> (FieldSet, Vec<f64>, Vec<f64>) {
    let fw = w / 2;
    let fh = h / 2;
    let npix = w * h;

    // ---- P1 Edge: cumulative Gaussian octaves of the
    // luma; Lindeberg-normalised central differences,
    // weighted by the detail-centred octave weights.
    // Accumulates (gx, gy, mag); the normal is the
    // normalised gradient (the shaders normalise here —
    // the prototype does not, and the shaders win).
    let mut acc = vec![[0.0f64; 3]; npix];
    {
        let mut cur = luma.to_vec();
        let mut prev = 0.0;
        for i in 0..EDGE_OCTAVES {
            let sigma_i = BASE_SIGMA * 2f64.powi(i as i32);
            prev = blur_chain_step(std::slice::from_mut(&mut cur), w, h, sigma_i, prev, workers);
            let wi = dv.edge_weights[i];
            let esc = 0.5 * sigma_i;
            for_each_row_chunk(&mut acc, w, workers, |y0, chunk| {
                for (row, out_row) in chunk.chunks_mut(w).enumerate() {
                    let y = y0 + row;
                    let ym = if y == 0 { 0 } else { y - 1 };
                    let yp = (y + 1).min(h - 1);
                    for x in 0..w {
                        let xm = if x == 0 { 0 } else { x - 1 };
                        let xp = (x + 1).min(w - 1);
                        let ex = esc * (cur[y * w + xp] - cur[y * w + xm]);
                        let ey = esc * (cur[yp * w + x] - cur[ym * w + x]);
                        let a = &mut out_row[x];
                        a[0] += wi * ex;
                        a[1] += wi * ey;
                        a[2] += wi * (ex * ex + ey * ey).sqrt();
                    }
                }
            });
        }
    }

    // ---- P2 Confidence: RMS-normalised magnitude through
    // a smoothstep knee; outputs conf*n, conf and the
    // strength carrier saturate(mag_n * 0.25) * conf.
    let (mag_q, _, _) = {
        let mag: Vec<f64> = acc.iter().map(|a| a[2]).collect();
        halve(&mag, w, h)
    };
    let mag_scale = (K_MAG * global_rms(&mag_q, fw, fh)).max(1e-3);
    let mut cnx = vec![0.0; npix];
    let mut cny = vec![0.0; npix];
    let mut conf = vec![0.0; npix];
    let mut mc = vec![0.0; npix];
    {
        // Per-pixel independent; row-chunked across the
        // four output planes (was a single-threaded sweep
        // over the whole frame).
        let rows_per = h.div_ceil(workers.max(1)).max(1);
        let n = rows_per * w;
        let items: Vec<(&mut [f64], &mut [f64], &mut [f64], &mut [f64])> = cnx
            .chunks_mut(n)
            .zip(cny.chunks_mut(n))
            .zip(conf.chunks_mut(n))
            .zip(mc.chunks_mut(n))
            .map(|(((a, b), c), d)| (a, b, c, d))
            .collect();
        spawn_chunks(items, |(a, b, c, d), idx| {
            let base = idx * n;
            for j in 0..a.len() {
                let i = base + j;
                let (gx, gy, mag) = (acc[i][0], acc[i][1], acc[i][2]);
                let len = (gx * gx + gy * gy).sqrt();
                let (nx, ny) = if len > 1e-12 {
                    (gx / len, gy / len)
                } else {
                    (0.0, 0.0)
                };
                let mag_n = mag / mag_scale;
                let cf = smoothstep(s.threshold, s.threshold + dv.knee, mag_n);
                a[j] = cf * nx;
                b[j] = cf * ny;
                c[j] = cf;
                d[j] = (mag_n * 0.25).clamp(0.0, 1.0) * cf;
            }
        });
    }

    // ---- P3 Spread: the confidence texture halved, then
    // six cumulative blurs weighted by their nominal
    // sigmas (the weight is the clamped target sigma, as
    // in the shader — at the defaults all nominals exceed
    // the 0.35 floor, so the clamp is invisible there).
    let (sp0x, _, _) = halve(&cnx, w, h);
    let (sp0y, _, _) = halve(&cny, w, h);
    let (sp0p, _, _) = halve(&conf, w, h);
    let (svx, svy, phi) = {
        let mut planes = vec![sp0x, sp0y, sp0p];
        let mut sums = vec![vec![0.0; fw * fh], vec![0.0; fw * fh], vec![0.0; fw * fh]];
        let mut prev = 0.0;
        let mut wsum = 0.0;
        for j in (0..SPREAD_OCTAVES).rev() {
            let nominal = dv.rq * 0.5f64.powi(j as i32);
            let target = nominal.max(0.35);
            prev = blur_chain_step(&mut planes, fw, fh, target, prev, workers);
            wsum += target;
            for c in 0..3 {
                for i in 0..fw * fh {
                    sums[c][i] += target * planes[c][i];
                }
            }
        }
        for c in 0..3 {
            for v in sums[c].iter_mut() {
                *v /= wsum;
            }
        }
        let [a, b, c] = <[Vec<f64>; 3]>::try_from(sums).ok().unwrap();
        (a, b, c)
    };

    // ---- P4a FieldDir: spread normals normalised by the
    // phi RMS, plus attract (gradient of phi) and swirl,
    // clamped, then smoothed by the dir blur.
    let phi_scale = (K_PHI * global_rms(&phi, fw, fh)).max(1e-4);
    let mut vx: Vec<f64> = svx.iter().map(|v| v / phi_scale).collect();
    let mut vy: Vec<f64> = svy.iter().map(|v| v / phi_scale).collect();
    if s.attract.abs() > 1e-4 {
        let gs = (s.radius * 0.16).max(2.5) / FIELD_DIV;
        let gain = (gs as f32) as f64 / (phi_scale * K_GRAD);
        for y in 0..fh {
            for x in 0..fw {
                let g = grad_at(&phi, fw, fh, x, y, gs);
                let i = y * fw + x;
                vx[i] += s.attract * g.0 * gain;
                vy[i] += s.attract * g.1 * gain;
            }
        }
    }
    if s.swirl.abs() > 1e-4 {
        let ang = s.swirl * std::f64::consts::FRAC_PI_2;
        for i in 0..fw * fh {
            let v = rotate((vx[i], vy[i]), ang);
            vx[i] = v.0;
            vy[i] = v.1;
        }
    }
    for i in 0..fw * fh {
        vx[i] = vx[i].clamp(-2.0, 2.0);
        vy[i] = vy[i].clamp(-2.0, 2.0);
    }
    let dir_sigma = ((0.6 + s.smoothness * (2.0 + 0.085 * s.radius)) / FIELD_DIV).min(250.0);
    vx = blur_plane(&vx, fw, fh, dir_sigma, workers);
    vy = blur_plane(&vy, fw, fh, dir_sigma, workers);

    // ---- P4b/P4c FieldA + FieldB from the smoothed v.
    let coh_scale = {
        let sp2: Vec<f64> = vx
            .iter()
            .zip(vy.iter())
            .map(|(a, b)| a * a + b * b)
            .collect();
        (K_COH * reduce_mean(&sp2, fw, fh).max(0.0).sqrt()).max(1e-4)
    };
    let mut a_dirx = vec![0.0; fw * fh];
    let mut a_diry = vec![0.0; fw * fh];
    let mut a_flow = vec![0.0; fw * fh];
    let mut a_curl = vec![0.0; fw * fh];
    let mut coh = vec![0.0; fw * fh];
    let curl_step = (1.5f64.max(0.05 * s.radius)) / FIELD_DIV;
    {
        // Per-pixel independent; row-chunked across the
        // five output planes (was single-threaded). The
        // curl reads only one gradient component of each
        // plane, so the discarded components are no longer
        // computed (grad_x_at / grad_y_at keep the kept
        // component's arithmetic identical).
        let rows_per = fh.div_ceil(workers.max(1)).max(1);
        let n = rows_per * fw;
        let vxs: &[f64] = &vx;
        let vys: &[f64] = &vy;
        let items: Vec<(&mut [f64], &mut [f64], &mut [f64], &mut [f64], &mut [f64])> = a_dirx
            .chunks_mut(n)
            .zip(a_diry.chunks_mut(n))
            .zip(a_flow.chunks_mut(n))
            .zip(a_curl.chunks_mut(n))
            .zip(coh.chunks_mut(n))
            .map(|((((a, b), c), d), e)| (a, b, c, d, e))
            .collect();
        spawn_chunks(items, |(dx, dy, fl, cu, co), idx| {
            let base = idx * n;
            for j in 0..dx.len() {
                let i = base + j;
                let x = i % fw;
                let y = i / fw;
                let amp_raw = (vxs[i] * vxs[i] + vys[i] * vys[i]).sqrt();
                let c = clamp01(amp_raw / coh_scale);
                co[j] = c;
                let (ddx, ddy) = if amp_raw > 1e-8 {
                    (vxs[i] / amp_raw, vys[i] / amp_raw)
                } else {
                    (1.0, 0.0)
                };
                dx[j] = ddx;
                dy[j] = ddy;
                fl[j] = 0.30 + 0.70 * c.sqrt();
                let dvy = grad_x_at(vys, fw, fh, x, y, curl_step);
                let dvx = grad_y_at(vxs, fw, fh, x, y, curl_step);
                cu[j] = ((dvy - dvx) * curl_step / K_CURL).clamp(-3.0, 3.0);
            }
        });
    }
    let mut b_amp = vec![0.0; fw * fh];
    let mut b_phi = vec![0.0; fw * fh];
    let mut b_res = vec![0.0; fw * fh];
    let env_exp = 0.35 + 1.3 * FALLOFF;
    let turb_step = 1.2 / FIELD_DIV;
    {
        // Per-pixel independent; row-chunked across the
        // three output planes (was single-threaded).
        let rows_per = fh.div_ceil(workers.max(1)).max(1);
        let n = rows_per * fw;
        let phis: &[f64] = &phi;
        let cohs: &[f64] = &coh;
        let dirxs: &[f64] = &a_dirx;
        let dirys: &[f64] = &a_diry;
        let items: Vec<(&mut [f64], &mut [f64], &mut [f64])> = b_amp
            .chunks_mut(n)
            .zip(b_phi.chunks_mut(n))
            .zip(b_res.chunks_mut(n))
            .map(|((a, b), c)| (a, b, c))
            .collect();
        spawn_chunks(items, |(amp, ph, res), idx| {
            let base = idx * n;
            for j in 0..amp.len() {
                let i = base + j;
                let x = i % fw;
                let y = i / fw;
                let phi_n = clamp01(phis[i] / phi_scale);
                ph[j] = phi_n;
                let env = pow_pos(phi_n, env_exp);
                amp[j] = pow_pos((0.10 + 0.90 * env) * (0.35 + 0.65 * cohs[i]), AMP_GAMMA);
                let gx = grad_at(dirxs, fw, fh, x, y, turb_step);
                let gy = grad_at(dirys, fw, fh, x, y, turb_step);
                let turb = ((gx.0 * gx.0 + gx.1 * gx.1).sqrt()
                    + (gy.0 * gy.0 + gy.1 * gy.1).sqrt())
                    * (turb_step / K_TURB);
                let t = 0.85 * turb;
                res[j] = 1.0 / (1.0 + t * t);
            }
        });
    }

    // ---- P5 Radial: downhill of phi_n, optionally
    // swirl-rotated, normalised (zero where flat — the
    // shader returns the zero vector there).
    let mut r_x = vec![0.0; fw * fh];
    let mut r_y = vec![0.0; fw * fh];
    let radial_step = (s.radius * 0.10).max(2.0) / FIELD_DIV;
    {
        // Per-pixel independent; row-chunked across the
        // two output planes (was single-threaded). Pixels
        // whose gradient is flat keep the planes' initial
        // 0.0, as before.
        let rows_per = fh.div_ceil(workers.max(1)).max(1);
        let n = rows_per * fw;
        let bphis: &[f64] = &b_phi;
        let items: Vec<(&mut [f64], &mut [f64])> = r_x
            .chunks_mut(n)
            .zip(r_y.chunks_mut(n))
            .map(|(a, b)| (a, b))
            .collect();
        spawn_chunks(items, |(rx, ry), idx| {
            let base = idx * n;
            for j in 0..rx.len() {
                let i = base + j;
                let x = i % fw;
                let y = i / fw;
                let g = grad_at(bphis, fw, fh, x, y, radial_step);
                let mut v = (-g.0, -g.1);
                if s.stretch_swirl.abs() > 1e-4 {
                    v = rotate(v, s.stretch_swirl * std::f64::consts::FRAC_PI_2);
                }
                let len = (v.0 * v.0 + v.1 * v.1).sqrt();
                if len > 1e-8 {
                    rx[j] = v.0 / len;
                    ry[j] = v.1 / len;
                }
            }
        });
    }

    // Pack the field textures interleaved for the walks.
    let a: Vec<[f64; 4]> = (0..fw * fh)
        .map(|i| [a_dirx[i], a_diry[i], a_flow[i], a_curl[i]])
        .collect();
    let w32: Vec<WalkTexel> = (0..fw * fh)
        .map(|i| {
            let t = a[i];
            WalkTexel([
                t[0] as f32,
                t[1] as f32,
                t[2] as f32,
                t[3] as f32,
                b_phi[i] as f32,
                0.0,
                0.0,
                0.0,
            ])
        })
        .collect();
    let b: Vec<[f64; 3]> = (0..fw * fh)
        .map(|i| [b_amp[i], b_phi[i], b_res[i]])
        .collect();
    let r: Vec<[f64; 2]> = (0..fw * fh).map(|i| [r_x[i], r_y[i]]).collect();
    (
        FieldSet {
            fw,
            fh,
            a,
            w32,
            b,
            r,
        },
        conf,
        mc,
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
const AD_LANES: usize = 16;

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
/// Since the line_glow round the walks run AD_LANES
/// pixels at a time on the post pass's lane machinery
/// (field_taps / fetch_walk / turn_lanes, AVX2 behind a
/// runtime check): every lane performs exactly the scalar
/// walk's operations in the same order, so the output is
/// bit-identical to the scalar (and the earlier
/// 12-way interleaved) walk.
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
    if s.strength < 1e-5 && s.shade.abs() < 1e-5 {
        return src.to_vec();
    }
    let ctx = AdvCtx {
        s,
        dv,
        fs,
        src,
        w,
        h,
        simd,
    };
    let mut out = vec![[0.0; 4]; w * h];
    for_each_row_dynamic(&mut out, w, workers, |y, out_row| {
        advect_row_dispatch(&ctx, y, out_row)
    });
    out
}

/// Everything an advect row reads.
struct AdvCtx<'a> {
    s: &'a Settings,
    dv: &'a Derived,
    fs: &'a FieldSet,
    src: &'a [[f64; 4]],
    w: usize,
    h: usize,
    /// Allow the AVX2 build (see PostCtx::simd).
    simd: bool,
}

/// advect_row compiled for AVX2 when available (same
/// pixels either way; see post_row_dispatch).
fn advect_row_dispatch(ctx: &AdvCtx, y: usize, out_row: &mut [[f64; 4]]) {
    #[cfg(target_arch = "x86_64")]
    if ctx.simd && std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(ctx: &AdvCtx, y: usize, out_row: &mut [[f64; 4]]) {
            advect_row::<true>(ctx, y, out_row)
        }
        // SAFETY: AVX2 availability was checked above.
        return unsafe { avx2(ctx, y, out_row) };
    }
    advect_row::<false>(ctx, y, out_row)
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
        let a2 = fs.amp_at(sg.0, sg.1);
        let f = (1.0 + s.shade * 1.2 * (a2 - amp0)).max(0.0);
        col[0] *= f;
        col[1] *= f;
        col[2] *= f;
    }
    col
}

/// One output row of advect: groups of AD_LANES pixels
/// walked in lanes (the row's last group is padded by
/// repeating its last pixel; lanes never interact).
#[inline(always)]
fn advect_row<const AVX: bool>(ctx: &AdvCtx, y: usize, out_row: &mut [[f64; 4]]) {
    let AdvCtx { s, dv, fs, w, .. } = *ctx;
    let n_max = dv.adv_steps.max(dv.steps_r);
    let hstep32 = dv.adv_hstep as f32;
    let curvature32 = s.curvature as f32;
    let yf = y as f64;
    let mut x0 = 0;
    while x0 < w {
        let mut px = [0.0f64; AD_LANES];
        let mut py = [yf; AD_LANES];
        let mut dx = [0.0f32; AD_LANES];
        let mut dy = [0.0f32; AD_LANES];
        let mut kk = [0.0; AD_LANES];
        let mut amps = [0.0; AD_LANES];
        for l in 0..AD_LANES {
            let x = (x0 + l).min(w - 1) as f64;
            let (a0, amp0, res0) = fs.a_amp_res_at(x, yf);
            kk[l] = s.strength * amp0 * (0.55 + 0.45 * res0);
            amps[l] = amp0;
            dx[l] = -(a0[0] as f32);
            dy[l] = -(a0[1] as f32);
            px[l] = x;
        }
        let start = (px, py);
        let (mut pgx, mut pgy) = start;
        let (mut prx, mut pry) = start;
        let (mut pbx, mut pby) = start;
        for i in 0..n_max {
            let t = field_taps(fs, &px, &py);
            let a: [[f32; AD_LANES]; 4] = fetch_walk::<AD_LANES, 4, AVX>(&fs.w32, &t);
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
        for l in 0..AD_LANES.min(w - x0) {
            out_row[x0 + l] = advect_finish(
                ctx,
                (start.0[l], yf),
                (pgx[l], pgy[l]),
                (prx[l], pry[l]),
                (pbx[l], pby[l]),
                kk[l],
                amps[l],
            );
        }
        x0 += AD_LANES;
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
    let (mc_q, _, _) = halve(mc, w, h);
    let (conf_q, _, _) = halve(conf, w, h);
    let mean = reduce_mean(&mc_q, w / 2, h / 2) / reduce_mean(&conf_q, w / 2, h / 2).max(1e-4);
    let mut prio = vec![0.0; w * h];
    for i in 0..w * h {
        let region = blur_a[i] / blur_b[i].max(1e-4);
        let st = region / mean.max(1e-4);
        prio[i] = pow_pos(conf[i], 1.2) * (1.0 - PRIO_W + PRIO_W * clamp01(st * PRIO_K));
    }
    if s.jitter > 1e-4 {
        let cell = dv.cell_jitter as f32;
        for y in 0..h {
            for x in 0..w {
                let n = value_noise((x as f32) / cell, (y as f32) / cell) as f64;
                prio[y * w + x] *= 1.0 - s.jitter * n;
            }
        }
    }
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
) -> Vec<[f64; 4]> {
    let mut cur = vec![[0.0; 4]; w * h];
    for_each_row_chunk(&mut cur, w, workers, |y0, chunk| {
        for (row, out_row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + row;
            for x in 0..w {
                let i = y * w + x;
                let p = (x as f64, y as f64);
                let rv = fs.radial_at(p.0, p.1);
                let phi0 = fs.phi_at(p.0, p.1);
                let own = straight_of(advected[i]);
                let mut acc = [own[0] * PICK_OWN, own[1] * PICK_OWN, own[2] * PICK_OWN];
                let mut wsum = PICK_OWN;
                for t in 1..=4 {
                    let dist = dv.pick_range * t as f64 * 0.25;
                    let q = (p.0 - rv[0] * dist, p.1 - rv[1] * dist);
                    let w0 = clamp01((fs.phi_at(q.0, q.1) - phi0) * PICK_GAIN);
                    let wgt = w0 * w0;
                    if wgt > 0.0 {
                        let cs = straight_of(sample_rgba(advected, w, h, q.0, q.1));
                        acc[0] += cs[0] * wgt;
                        acc[1] += cs[1] * wgt;
                        acc[2] += cs[2] * wgt;
                        wsum += wgt;
                    }
                }
                out_row[x] = [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, prio[i]];
            }
        }
    });

    // The propagation reads, for every pixel, the same
    // upstream position in every pass (the radial field
    // and the step are fixed), so its bilinear taps are
    // computed once here with sample_rgba's exact
    // arithmetic and each pass only gathers and blends.
    let taps: Vec<StretchTap> = {
        let mut taps = vec![StretchTap::default(); w * h];
        for_each_row_chunk(&mut taps, w, workers, |y0, chunk| {
            for (row, out_row) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + row;
                for (x, tap) in out_row.iter_mut().enumerate() {
                    let rv = fs.radial_at(x as f64, y as f64);
                    *tap = StretchTap::at(
                        w,
                        h,
                        x as f64 - rv[0] * dv.st_step_px,
                        y as f64 - rv[1] * dv.st_step_px,
                    );
                }
            }
        });
        taps
    };
    let mut nxt = vec![[0.0; 4]; w * h];
    for _pass in 0..dv.st_steps {
        let changed = AtomicBool::new(false);
        {
            let changed_ref = &changed;
            let (cur_ref, taps_ref) = (&cur, &taps);
            for_each_row_chunk(&mut nxt, w, workers, |y0, chunk| {
                if stretch_rows_dispatch(cur_ref, taps_ref, dv.tie, y0 * w, chunk) {
                    changed_ref.store(true, Ordering::Relaxed);
                }
            });
        }
        std::mem::swap(&mut cur, &mut nxt);
        if !changed.load(Ordering::Relaxed) {
            break;
        }
    }
    cur
}

/// One stretch pixel's upstream bilinear taps: the four
/// texel indices and the fractions, exactly as
/// sample_rgba derives them from the position.
#[derive(Clone, Copy, Default)]
struct StretchTap {
    i00: u32,
    i10: u32,
    i01: u32,
    i11: u32,
    tx: f64,
    ty: f64,
}

impl StretchTap {
    fn at(w: usize, h: usize, x: f64, y: f64) -> Self {
        let cx = x.clamp(0.0, (w - 1) as f64);
        let cy = y.clamp(0.0, (h - 1) as f64);
        // Clamped to >= 0: truncation is the floor (see
        // sample_rgba).
        let ix = cx as usize;
        let iy = cy as usize;
        let ix1 = (ix + 1).min(w - 1);
        let iy1 = (iy + 1).min(h - 1);
        Self {
            i00: (iy * w + ix) as u32,
            i10: (iy * w + ix1) as u32,
            i01: (iy1 * w + ix) as u32,
            i11: (iy1 * w + ix1) as u32,
            tx: cx - ix as f64,
            ty: cy - iy as f64,
        }
    }
}

/// One stretch propagation pass over the pixels of
/// `chunk` (first pixel index `base`): pull the upstream
/// colour/score (sample_rgba's blend over the precomputed
/// taps), keep it where its decayed score beats the
/// pixel's own. Returns whether any pixel changed. AVX2
/// build when available (same IEEE operations).
fn stretch_rows_dispatch(
    cur: &[[f64; 4]],
    taps: &[StretchTap],
    tie: f64,
    base: usize,
    chunk: &mut [[f64; 4]],
) -> bool {
    #[inline(always)]
    fn rows(
        cur: &[[f64; 4]],
        taps: &[StretchTap],
        tie: f64,
        base: usize,
        chunk: &mut [[f64; 4]],
    ) -> bool {
        let mut changed = false;
        for (j, out) in chunk.iter_mut().enumerate() {
            let i = base + j;
            let t = taps[i];
            let (p00, p10, p01, p11) = (
                cur[t.i00 as usize],
                cur[t.i10 as usize],
                cur[t.i01 as usize],
                cur[t.i11 as usize],
            );
            let mut up = [0.0; 4];
            for ch in 0..4 {
                up[ch] = (p00[ch] * (1.0 - t.tx) + p10[ch] * t.tx) * (1.0 - t.ty)
                    + (p01[ch] * (1.0 - t.tx) + p11[ch] * t.tx) * t.ty;
            }
            let s2 = up[3] - tie;
            if s2 > cur[i][3] {
                *out = [up[0], up[1], up[2], s2];
                changed = true;
            } else {
                *out = cur[i];
            }
        }
        changed
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(
            cur: &[[f64; 4]],
            taps: &[StretchTap],
            tie: f64,
            base: usize,
            chunk: &mut [[f64; 4]],
        ) -> bool {
            rows(cur, taps, tie, base, chunk)
        }
        // SAFETY: AVX2 availability was checked above.
        return unsafe { avx2(cur, taps, tie, base, chunk) };
    }
    rows(cur, taps, tie, base, chunk)
}

/// P7d Composite: where the propagated score clears the
/// gate, blend the (straight) stretch colour in and pull
/// the alpha toward 1 — the original's blend, verbatim.
fn composite(
    s: &Settings,
    dv: &Derived,
    advected: &[[f64; 4]],
    stretch_buf: &[[f64; 4]],
) -> Vec<[f64; 4]> {
    if !dv.stretch_on {
        return advected.to_vec();
    }
    advected
        .iter()
        .zip(stretch_buf.iter())
        .map(|(a, st)| {
            let k = if st[3] >= dv.gate_c { s.stretch } else { 0.0 };
            [
                lerp(a[0], st[0], k),
                lerp(a[1], st[1], k),
                lerp(a[2], st[2], k),
                lerp(a[3], 1.0, k),
            ]
        })
        .collect()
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
// loops. The loops are branch-free (selects) so LLVM
// vectorises them, and the whole row runs inside the
// kit's `with_avx2` dispatcher. AVX2 lanes perform the
// same IEEE operations as the scalar build (Rust never
// contracts to FMA), so the result does not depend on
// the CPU.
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
//   takes phi_n from the walk texture's f32 channel
//   (fetched with the step's own taps), and its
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
/// weights to f32 exactly as Bilerp::get4_walk does).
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
/// w x h texture.
#[inline(always)]
fn taps_at<const L: usize>(w: usize, h: usize, gx: &[f64; L], gy: &[f64; L]) -> Taps<L> {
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
        let r0 = iy * wi;
        let r1 = iy1 * wi;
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

/// The first C channels of the walk texture at L taps,
/// blended in Bilerp::get4_walk's order. With AVX (only
/// instantiated inside the AVX2 dispatch targets) the
/// texels are read as whole 32-byte vectors and the
/// blended lanes transposed to channel vectors — the same
/// IEEE operations in the same order, so the same bits.
#[inline(always)]
fn fetch_walk<const L: usize, const C: usize, const AVX: bool>(
    tex: &[WalkTexel],
    t: &Taps<L>,
) -> [[f32; L]; C] {
    #[cfg(target_arch = "x86_64")]
    if AVX && L % 8 == 0 && C <= 8 {
        // SAFETY: AVX = true is only instantiated from the
        // `#[target_feature(enable = "avx2")]` dispatch
        // targets, which run after a runtime AVX2 check.
        return unsafe { fetch_walk_avx2::<L, C>(tex, t) };
    }
    let mut out = [[0.0f32; L]; C];
    for l in 0..L {
        debug_assert!((t.i11[l] as usize) < tex.len());
        // SAFETY: taps_at clamps every coordinate into
        // the texture, so all four indices are in range
        // (checked above in debug builds).
        let (a, b, c, d) = unsafe {
            (
                &tex.get_unchecked(t.i00[l] as usize).0,
                &tex.get_unchecked(t.i10[l] as usize).0,
                &tex.get_unchecked(t.i01[l] as usize).0,
                &tex.get_unchecked(t.i11[l] as usize).0,
            )
        };
        for ch in 0..C {
            out[ch][l] = a[ch] * t.w00[l] + b[ch] * t.w10[l] + c[ch] * t.w01[l] + d[ch] * t.w11[l];
        }
    }
    out
}

/// fetch_walk's AVX2 form: per lane, four aligned 32-byte
/// texel loads blended as ((a*w00 + b*w10) + c*w01) +
/// d*w11 on all eight channels at once (fetch_walk's
/// scalar order), then an 8x8 transpose per block of
/// eight lanes (pure data movement).
///
/// # Safety
/// The CPU must support AVX2. Deliberately not a
/// `#[target_feature]` function (those cannot be
/// `#[inline(always)]`, and as a call it returned its
/// lanes through memory): it is always inlined into the
/// `#[target_feature(enable = "avx2")]` dispatch targets,
/// where the intrinsics then inline too.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fetch_walk_avx2<const L: usize, const C: usize>(
    tex: &[WalkTexel],
    t: &Taps<L>,
) -> [[f32; L]; C] {
    use std::arch::x86_64::*;
    let mut out = [[0.0f32; L]; C];
    let base = tex.as_ptr() as *const f32;
    for blk in 0..L / 8 {
        let mut r = [_mm256_setzero_ps(); 8];
        for (j, rj) in r.iter_mut().enumerate() {
            let l = blk * 8 + j;
            debug_assert!((t.i11[l] as usize) < tex.len());
            // SAFETY: taps_at clamps every index into the
            // texture; WalkTexel is 32-byte aligned, so each
            // texel is one aligned 8-float load.
            unsafe {
                let a = _mm256_load_ps(base.add(t.i00[l] as usize * 8));
                let b = _mm256_load_ps(base.add(t.i10[l] as usize * 8));
                let c = _mm256_load_ps(base.add(t.i01[l] as usize * 8));
                let d = _mm256_load_ps(base.add(t.i11[l] as usize * 8));
                let ab = _mm256_add_ps(
                    _mm256_mul_ps(a, _mm256_set1_ps(t.w00[l])),
                    _mm256_mul_ps(b, _mm256_set1_ps(t.w10[l])),
                );
                let abc = _mm256_add_ps(ab, _mm256_mul_ps(c, _mm256_set1_ps(t.w01[l])));
                *rj = _mm256_add_ps(abc, _mm256_mul_ps(d, _mm256_set1_ps(t.w11[l])));
            }
        }
        // 8x8 transpose: row j = lane j's channels ->
        // column k = channel k over the block's lanes.
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        let cols = [
            _mm256_permute2f128_ps::<0x20>(u0, u4),
            _mm256_permute2f128_ps::<0x20>(u1, u5),
            _mm256_permute2f128_ps::<0x20>(u2, u6),
            _mm256_permute2f128_ps::<0x20>(u3, u7),
            _mm256_permute2f128_ps::<0x31>(u0, u4),
            _mm256_permute2f128_ps::<0x31>(u1, u5),
            _mm256_permute2f128_ps::<0x31>(u2, u6),
            _mm256_permute2f128_ps::<0x31>(u3, u7),
        ];
        for ch in 0..C {
            // SAFETY: out[ch] has L >= (blk + 1) * 8 floats.
            unsafe { _mm256_storeu_ps(out[ch].as_mut_ptr().add(blk * 8), cols[ch]) };
        }
    }
    out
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
fn glow_sample<const L: usize, const AVX: bool>(
    img: &[[f32; 4]],
    w: usize,
    h: usize,
    x: &[f64; L],
    y: &[f64; L],
) -> [[f32; L]; 3] {
    let t = taps_at(w, h, x, y);
    let col = fetch_rgb::<L, AVX>(img, &t);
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

/// The RGB channels of an RGBA f32 image at L taps, as
/// channel vectors, blended in fetch_walk's order. The
/// AVX form loads each texel as one 16-byte vector and
/// transposes (same operations, same bits).
#[inline(always)]
fn fetch_rgb<const L: usize, const AVX: bool>(img: &[[f32; 4]], t: &Taps<L>) -> [[f32; L]; 3] {
    #[cfg(target_arch = "x86_64")]
    if AVX && L % 8 == 0 {
        // SAFETY: AVX = true is only instantiated from the
        // AVX2 dispatch targets (runtime-checked).
        return unsafe { fetch_rgb_avx2::<L>(img, t) };
    }
    let mut out = [[0.0f32; L]; 3];
    for l in 0..L {
        debug_assert!((t.i11[l] as usize) < img.len());
        // SAFETY: taps_at clamps into the image.
        let (a, b, c, d) = unsafe {
            (
                img.get_unchecked(t.i00[l] as usize),
                img.get_unchecked(t.i10[l] as usize),
                img.get_unchecked(t.i01[l] as usize),
                img.get_unchecked(t.i11[l] as usize),
            )
        };
        for ch in 0..3 {
            out[ch][l] = a[ch] * t.w00[l] + b[ch] * t.w10[l] + c[ch] * t.w01[l] + d[ch] * t.w11[l];
        }
    }
    out
}

/// fetch_rgb's AVX2 form: four unaligned 16-byte loads
/// per lane blended on all four channels, lanes j and
/// j + 4 paired into one 256-bit row, then a 4x4
/// transpose within each 128-bit half.
///
/// # Safety
/// The CPU must support AVX2 (see fetch_walk_avx2 for why
/// this is an inlined plain `unsafe fn`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fetch_rgb_avx2<const L: usize>(img: &[[f32; 4]], t: &Taps<L>) -> [[f32; L]; 3] {
    use std::arch::x86_64::*;
    let mut out = [[0.0f32; L]; 3];
    let base = img.as_ptr() as *const f32;
    for blk in 0..L / 8 {
        let mut r = [_mm_setzero_ps(); 8];
        for (j, rj) in r.iter_mut().enumerate() {
            let l = blk * 8 + j;
            debug_assert!((t.i11[l] as usize) < img.len());
            // SAFETY: taps_at clamps every index into the
            // image; each texel is 4 floats.
            unsafe {
                let a = _mm_loadu_ps(base.add(t.i00[l] as usize * 4));
                let b = _mm_loadu_ps(base.add(t.i10[l] as usize * 4));
                let c = _mm_loadu_ps(base.add(t.i01[l] as usize * 4));
                let d = _mm_loadu_ps(base.add(t.i11[l] as usize * 4));
                let ab = _mm_add_ps(
                    _mm_mul_ps(a, _mm_set1_ps(t.w00[l])),
                    _mm_mul_ps(b, _mm_set1_ps(t.w10[l])),
                );
                let abc = _mm_add_ps(ab, _mm_mul_ps(c, _mm_set1_ps(t.w01[l])));
                *rj = _mm_add_ps(abc, _mm_mul_ps(d, _mm_set1_ps(t.w11[l])));
            }
        }
        // Row k holds lane k (low half) and lane k + 4
        // (high half); transposing 4x4 per half gives
        // channel c over lanes 0-3 | 4-7.
        let r0 = _mm256_set_m128(r[4], r[0]);
        let r1 = _mm256_set_m128(r[5], r[1]);
        let r2 = _mm256_set_m128(r[6], r[2]);
        let r3 = _mm256_set_m128(r[7], r[3]);
        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);
        let cols = [
            _mm256_shuffle_ps::<0x44>(t0, t2),
            _mm256_shuffle_ps::<0xEE>(t0, t2),
            _mm256_shuffle_ps::<0x44>(t1, t3),
        ];
        for (ch, col) in cols.iter().enumerate() {
            // SAFETY: out[ch] has L >= (blk + 1) * 8 floats.
            unsafe { _mm256_storeu_ps(out[ch].as_mut_ptr().add(blk * 8), *col) };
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
    fs: &FieldSet,
    xs: &[f64; PT_PIX],
    y: f64,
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
        let a0 = fs.a_at(xs[k], y);
        let (ax, ay) = (a0[0] as f32, a0[1] as f32);
        px[k] = xs[k];
        py[k] = y;
        dx[k] = ax;
        dy[k] = ay;
        sign[k] = 1.0;
        px[k + PT_PIX] = xs[k];
        py[k + PT_PIX] = y;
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
fn trace_step<const AVX: bool>(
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
    let a: [[f32; PT_LANES]; 4] = fetch_walk::<PT_LANES, 4, AVX>(&fs.w32, &t);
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
fn glow_group<const AVX: bool>(
    fs: &FieldSet,
    img: &[[f32; 4]],
    w: usize,
    h: usize,
    xs: &[f64; PT_PIX],
    y: f64,
    spec: &TraceSpec,
    curvature32: f32,
) -> [([f64; 3], [f64; 3]); PT_PIX] {
    let (mut px, mut py, mut dx, mut dy, sign) = trace_starts(fs, xs, y);
    let mut plen = [0.0; PT_LANES];
    let mut acc = glow_sample::<PT_LANES, AVX>(img, w, h, &px, &py);
    for i in 0..spec.steps {
        trace_step::<AVX>(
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
        let v = glow_sample::<PT_LANES, AVX>(img, w, h, &px, &py);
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
        (f, b)
    })
}

/// LIC line traces of PT_PIX pixels: per pixel the
/// forward and backward (weighted average, walked
/// length). The sample at each position takes phi_n from
/// the same field fetch the next step turns with, so a
/// trace of n steps fetches the field n + 1 times.
#[inline(always)]
fn line_group<const AVX: bool>(
    fs: &FieldSet,
    xs: &[f64; PT_PIX],
    y: f64,
    spec: &TraceSpec,
    cell: f32,
    curvature32: f32,
) -> [((f64, f64), (f64, f64)); PT_PIX] {
    let (mut px, mut py, mut dx, mut dy, sign) = trace_starts(fs, xs, y);
    let mut plen = [0.0; PT_LANES];
    let mut acc = [0.0f32; PT_LANES];
    let hstep32 = spec.hstep as f32;
    let mut i = 0;
    loop {
        let t = field_taps(fs, &px, &py);
        let a: [[f32; PT_LANES]; 5] = fetch_walk::<PT_LANES, 5, AVX>(&fs.w32, &t);
        let wgt = if i == 0 { 1.0 } else { spec.weights[i - 1] };
        for l in 0..PT_LANES {
            acc[l] += line_noise32(px[l], py[l], a[4][l], cell) * wgt;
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
        (
            (acc[k] as f64 / spec.wsum, plen[k]),
            (acc[k + PT_PIX] as f64 / spec.wsum, plen[k + PT_PIX]),
        )
    })
}

/// Glow (highlight LIC along the field, screen-blended),
/// line drawing (LIC of phi-seeded value noise), preserve,
/// and the final premultiply clamp. Reads `input` (the
/// composite output) and the untouched premultiplied
/// source; writes a fresh buffer.
fn post(
    s: &Settings,
    dv: &Derived,
    fs: &FieldSet,
    input: &[[f64; 4]],
    src: &[[f64; 4]],
    w: usize,
    h: usize,
    workers: usize,
    simd: bool,
) -> Vec<[f64; 4]> {
    // The traces' falloff tables and exact weight totals,
    // built once per render.
    let glow = dv
        .glow_on
        .then(|| TraceSpec::new(dv.glow_steps, dv.glow_hstep));
    let line = dv
        .line_on
        .then(|| TraceSpec::new(dv.line_steps, dv.line_hstep));
    // The glow traces sample the composite through an f32
    // copy (half the memory traffic of the f64 buffer).
    let img32: Vec<[f32; 4]> = if dv.glow_on {
        input
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32, 0.0])
            .collect()
    } else {
        Vec::new()
    };
    let curvature32 = s.curvature as f32;
    let grain = s.line_grain;
    let cell32 = grain.max(0.6) as f32;
    let ctx = PostCtx {
        s,
        fs,
        input,
        src,
        w,
        h,
        glow: glow.as_ref(),
        line: line.as_ref(),
        img32: &img32,
        curvature32,
        grain,
        cell32,
        simd,
    };
    let mut out = vec![[0.0; 4]; w * h];
    for_each_row_dynamic(&mut out, w, workers, |y, out_row| {
        post_row_dispatch(&ctx, y, out_row)
    });
    out
}

/// Everything a post row reads.
struct PostCtx<'a> {
    s: &'a Settings,
    fs: &'a FieldSet,
    input: &'a [[f64; 4]],
    src: &'a [[f64; 4]],
    w: usize,
    h: usize,
    glow: Option<&'a TraceSpec>,
    line: Option<&'a TraceSpec>,
    img32: &'a [[f32; 4]],
    curvature32: f32,
    grain: f64,
    cell32: f32,
    /// Allow the AVX2 build (false forces the baseline
    /// build; a test pins that both give the same pixels).
    simd: bool,
}

/// Run post_row compiled for AVX2 when the CPU has it
/// (the lane loops vectorise 8-wide and `floor` becomes
/// one instruction instead of a libm call), else the
/// baseline build. Same IEEE operations either way
/// (no FMA contraction in Rust), so the same pixels.
fn post_row_dispatch(ctx: &PostCtx, y: usize, out_row: &mut [[f64; 4]]) {
    #[cfg(target_arch = "x86_64")]
    if ctx.simd && std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(ctx: &PostCtx, y: usize, out_row: &mut [[f64; 4]]) {
            post_row::<true>(ctx, y, out_row)
        }
        // SAFETY: AVX2 availability was checked above.
        return unsafe { avx2(ctx, y, out_row) };
    }
    post_row::<false>(ctx, y, out_row)
}

/// One output row of the post pass: groups of PT_PIX
/// pixels traced in lanes, then each pixel's glow screen,
/// line modulation, preserve and final clamp in f64.
#[inline(always)]
fn post_row<const AVX: bool>(ctx: &PostCtx, y: usize, out_row: &mut [[f64; 4]]) {
    let PostCtx {
        s,
        fs,
        input,
        src,
        w,
        h,
        glow,
        line,
        img32,
        curvature32,
        grain,
        cell32,
        simd: _,
    } = *ctx;
    let yf = y as f64;
    let mut x0 = 0;
    while x0 < w {
        // The row's last group is padded by
        // repeating the last pixel (its lanes are
        // computed and discarded; lanes never
        // interact).
        let xs: [f64; PT_PIX] = std::array::from_fn(|k| (x0 + k).min(w - 1) as f64);
        let glow_res =
            glow.map(|spec| glow_group::<AVX>(fs, img32, w, h, &xs, yf, spec, curvature32));
        let line_res = line.map(|spec| line_group::<AVX>(fs, &xs, yf, spec, cell32, curvature32));
        for k in 0..PT_PIX.min(w - x0) {
            let x = x0 + k;
            let i = y * w + x;
            let p = (x as f64, yf);
            let mut col = input[i];
            let (amp0, res0) = fs.amp_res_at(p.0, p.1);

            if let Some(g) = &glow_res {
                let (gf, gb) = g[k];
                let gain = s.glow * 2.0 * amp0;
                for ch in 0..3 {
                    let g = 0.5 * (gf[ch] + gb[ch]) * gain;
                    col[ch] = 1.0 - (1.0 - clamp01(col[ch])) * (1.0 - clamp01(g));
                }
            }

            if let Some(l) = &line_res {
                let ((lf, lenf), (lb, lenb)) = l[k];
                let lic = 0.5 * (lf + lb);
                let plen = 0.5 * (lenf + lenb);
                let g_eff = grain.max(0.6);
                let sd = 0.5 * (g_eff / plen.max(g_eff)).sqrt() + 0.030;
                let tex = clamp01((lic - 0.5) / sd * 0.36 * s.line_density + 0.5);
                let t = (tex - 0.5) * (s.line_draw * amp0 * res0) * 1.7;
                for ch in 0..3 {
                    let base = clamp01(col[ch]);
                    col[ch] =
                        (base + t * (0.35 + 0.65 * (1.0 - (2.0 * base - 1.0).abs()))).max(0.0);
                }
            }

            if s.preserve > 1e-4 {
                for ch in 0..4 {
                    col[ch] = lerp(col[ch], src[i][ch], s.preserve);
                }
            }
            let amax = col[3].max(0.0);
            for ch in 0..3 {
                col[ch] = col[ch].clamp(0.0, amax);
            }
            out_row[x] = col;
        }
        x0 += PT_PIX;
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
    let full: Image = if w < 4 || h < 4 {
        input.clone()
    } else {
        let dv = Derived::new(&s);
        let src: Vec<[f64; 4]> = input.pixels.iter().map(|&p| decode_premul(p)).collect();
        let premul = if !s.any_feature_on(&dv) {
            // Nothing can move or repaint a pixel: advect
            // early-outs, the stretch/glow/line passes are
            // off, preserve lerps the source with itself.
            // Only the post pass's final clamp remains.
            src.iter()
                .map(|&px| {
                    let amax = px[3].max(0.0);
                    [
                        px[0].clamp(0.0, amax),
                        px[1].clamp(0.0, amax),
                        px[2].clamp(0.0, amax),
                        px[3],
                    ]
                })
                .collect::<Vec<[f64; 4]>>()
        } else {
            let luma: Vec<f64> = src
                .iter()
                .map(|px| luminance(px[0], px[1], px[2]))
                .collect();
            let (fs, conf, mc) = build_field(&s, &dv, &luma, w, h, workers);
            let adv = advect(&s, &dv, &fs, &src, w, h, workers, true);
            let comp = if dv.stretch_on {
                let prio = priority(&s, &dv, &conf, &mc, w, h, workers);
                let st = stretch(&dv, &fs, &adv, &prio, w, h, workers);
                composite(&s, &dv, &adv, &st)
            } else {
                adv
            };
            post(&s, &dv, &fs, &comp, &src, w, h, workers, true)
        };
        let pixels: Vec<[f32; 4]> = premul.iter().map(|&p| encode(p)).collect();
        Image::new(w, h, pixels)
    };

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
        let (fs, _, _) = build_field(&s, &dv, &luma, w, h, 1);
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
        let img32: Vec<[f32; 4]> = src
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32, 0.0])
            .collect();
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
                let xs: [f64; PT_PIX] = std::array::from_fn(|k| (x0 + k).min(w - 1) as f64);
                let yf = y as f64;
                let g = glow_group::<false>(&fs, &img32, w, h, &xs, yf, &glow, curv);
                let l = line_group::<false>(&fs, &xs, yf, &line, cell32, curv);
                for k in 0..PT_PIX {
                    let p = (xs[k], yf);
                    let gs = |wp: (f64, f64)| -> [f64; 3] {
                        let c = sample_rgba(&src, w, h, wp.0, wp.1);
                        let hl = clamp01((luminance(c[0], c[1], c[2]) - 0.55) / 0.45);
                        [hl * c[0], hl * c[1], hl * c[2]]
                    };
                    let ((gf, _), (gb, _)) =
                        post_trace_pair(&s, &fs, p, dv.glow_steps, dv.glow_hstep, &gw, gs);
                    for ch in 0..3 {
                        worst_glow = worst_glow
                            .max((gf[ch] - g[k].0[ch]).abs())
                            .max((gb[ch] - g[k].1[ch]).abs());
                    }
                    let ls = |wp: (f64, f64)| -> [f64; 3] {
                        let n = line_noise(wp.0, wp.1, fs.phi_at(wp.0, wp.1), s.line_grain);
                        [n, n, n]
                    };
                    let ((lf, lenf), (lb, lenb)) =
                        post_trace_pair(&s, &fs, p, dv.line_steps, dv.line_hstep, &lw, ls);
                    assert_eq!(lenf.to_bits(), l[k].0 .1.to_bits(), "fwd length at {p:?}");
                    assert_eq!(lenb.to_bits(), l[k].1 .1.to_bits(), "bwd length at {p:?}");
                    worst_line = worst_line
                        .max((lf[0] - l[k].0 .0).abs())
                        .max((lb[0] - l[k].1 .0).abs());
                }
            }
        }
        // The output budget is 1e-2; the line average
        // reaches the output through a gain of ~5.
        assert!(worst_glow < 2e-6, "glow average worst diff {worst_glow}");
        assert!(worst_line < 2e-5, "line average worst diff {worst_line}");
    }

    #[test]
    fn post_simd_and_baseline_builds_agree_bit_for_bit() {
        let (w, h) = (61, 47); // odd width: padded last group
        let (s, dv, fs, src) = post_fixture(w, h);
        let fast = post(&s, &dv, &fs, &src, &src, w, h, 2, true);
        let base = post(&s, &dv, &fs, &src, &src, w, h, 1, false);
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
        let (fs, conf, _mc) = build_field(&s, &dv, &luma, w, h, 1);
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
