//! DisplaceEdge ("mirage edge"): contours are displaced like
//! liquid glass — pixels near an edge are swept along a
//! divergence-free curl-noise flow blended with the edge's own
//! outward direction, the displaced position is re-sampled
//! through a spectral dispersion sweep (an S_DistortChroma-style
//! prism fringe), and an iridescent thin-film glint rides the
//! rim. Flat areas and weak contours stay put. A faithful Rust
//! port of the author's own `Sa_displacedge` (YMM4, C# + HLSL),
//! whose NumPy reference (`prototype/preview.py`) encodes the
//! same formulas.
//!
//! Source of truth, per the survey brief: the production HLSL
//! (`ymm/Shaders/EdgeGradient.hlsl`, `FlowDisplace.hlsl`,
//! `Common.hlsli`) and the C# host wiring (`SaDisplacedgeEffect`
//! / `SaDisplacedgeProcessor` / `SpectralTable.cs`). Where the
//! Python reference and the HLSL differ, the HLSL wins:
//!
//! - **Time is frame-based.** The C# host passes the frame
//!   number as `time`; `animTime = frame * FlowSpeed + Phase`
//!   (Phase in frame-equivalent units), and the rates are the
//!   shader's `0.015` (swirl drift) / `0.05` (glint phase). The
//!   Python preview's `--time` is *seconds* with rates
//!   0.35 / 1.3 — a different unit system, not used here. In AE
//!   the frame is `round`-free `current_time / time_step`
//!   (floored, `div_euclid`), the repo's common rule for
//!   time-using effects, so a frame always renders the same
//!   pixels: no wall clock anywhere.
//! - **Edge taps evaluate OKLab L per tap** from the bilinearly
//!   sampled (premultiplied) colour, as the shader's
//!   `SampleLevel` + `OkLabL` does — not from an interpolated
//!   L plane (the Python prototype's separable shortcut).
//! - **Degenerate vectors follow the shader's guards**: the
//!   recovered field divides only when the blurred alpha weight
//!   exceeds 1e-5, the edge normal only when the magnitude
//!   exceeds 1e-5, and a flow whose length is at most 1e-5 is
//!   exactly zero (the Python `max(1e-6, len)` denominator can
//!   invent a direction there).
//! - The **field blur** is the reference's triple box blur
//!   (three box passes per axis at `r = round(sigma / sqrt(3))`,
//!   edge-replicated, fixed divisor), as the brief prescribes
//!   for the Rust ports — the production D2D GaussianBlur is
//!   the one deliberate substitution, made on the reference
//!   side. The packed field `(gx*a, gy*a, mag*a, a)` makes the
//!   plain box average an alpha-weighted average once divided
//!   by the blurred alpha, exactly the shader's trick.
//!
//! Sampling of the source for the dispersion sweep is
//! premultiplied (as the D2D original receives it) with the
//! S_DistortChroma reflected border. Output alpha is the centre
//! pixel's alpha in Composite mode (it never moves); the two
//! debug modes write alpha 1, as the shader returns.
//!
//! Host independent (straight, normalized RGBA) so it can be
//! unit tested and previewed without After Effects. Input
//! values are made finite first (NaN is 0, per the repo's alpha
//! contract). The composite clamps to 0..1 at the very end
//! (`saturate(rgb + glint)` in the shader), so HDR inputs land
//! in 0..1 exactly as in the original; the host-level identity
//! bypass (Composite with no dispersion-or-strength and no
//! glint) returns the sanitized input untouched, as the C#
//! side's graph bypass does.
//!
//! A partial render computes the whole layer and crops it (the
//! plug-in asks AE for the whole layer), so it is bit-identical
//! to the full render by construction. All distances are in
//! rendered pixels, not scaled by the host's downsampling.
//!
//! Determinism: sin/cos, pow and exp go through `ae_detmath`
//! (no libm), so the preview and the .aex agree bit for bit.
//! Everything else is f32 arithmetic in a fixed order (the tap
//! accumulation follows the reference's order), and every
//! output pixel is computed independently of the row chunking.
//! The one cross-implementation caveat is the noise hash
//! (`frac(sin(dot) * 43758.5453)`): the f32 argument is bit-
//! identical to the reference's, but `sin` itself is only
//! guaranteed to the last bit or so across implementations —
//! the same GPU-vs-CPU caveat the original lives with.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Detection Scale in pixels.
pub const MIN_DETECTION_SCALE: f32 = 0.0;
/// Largest Detection Scale.
pub const MAX_DETECTION_SCALE: f32 = 32.0;
/// Smallest Threshold (0..255 UI units).
pub const MIN_THRESHOLD: f32 = 0.0;
/// Largest Threshold.
pub const MAX_THRESHOLD: f32 = 255.0;
/// Smallest Contrast.
pub const MIN_CONTRAST: f32 = 0.01;
/// Largest Contrast.
pub const MAX_CONTRAST: f32 = 16.0;
/// Smallest Radius (field blur sigma) in pixels.
pub const MIN_RADIUS: f32 = 0.0;
/// Largest Radius.
pub const MAX_RADIUS: f32 = 512.0;
/// Smallest Strength in pixels.
pub const MIN_STRENGTH: f32 = 0.0;
/// Largest Strength.
pub const MAX_STRENGTH: f32 = 2000.0;

/// The slider's range end for Strength (larger values can be typed in).
pub const SLIDER_MAX_STRENGTH: f32 = 400.0;
/// Smallest Turbulence as a fraction.
pub const MIN_TURBULENCE: f32 = 0.0;
/// Largest Turbulence.
pub const MAX_TURBULENCE: f32 = 1.0;
/// Smallest Turbulence Detail (fBm octaves).
pub const MIN_DETAIL: u32 = 1;
/// Largest Turbulence Detail.
pub const MAX_DETAIL: u32 = 8;
/// Smallest Swirl Size in pixels.
pub const MIN_NOISE_SCALE: f32 = 8.0;
/// Largest Swirl Size.
pub const MAX_NOISE_SCALE: f32 = 4000.0;
/// Smallest Flow Speed as a multiplier (AE slider percent / 100).
pub const MIN_FLOW_SPEED: f32 = 0.0;
/// Largest Flow Speed.
pub const MAX_FLOW_SPEED: f32 = 100.0;
/// Smallest Dispersion as a fraction (AE slider percent / 100).
pub const MIN_DISPERSION: f32 = 0.0;
/// Largest Dispersion.
pub const MAX_DISPERSION: f32 = 32.0;
/// Smallest Dispersion Steps.
pub const MIN_STEPS: u32 = 3;
/// Largest Dispersion Steps.
pub const MAX_STEPS: u32 = 128;
/// Smallest Warp Red / Warp Blue as a fraction.
pub const MIN_WARP: f32 = -8.0;
/// Largest Warp Red / Warp Blue.
pub const MAX_WARP: f32 = 8.0;
/// Smallest Warp Rotation / Light Angle in degrees.
pub const MIN_ANGLE: f32 = -180.0;
/// Largest Warp Rotation / Light Angle.
pub const MAX_ANGLE: f32 = 180.0;
/// Smallest Iridescence as a fraction.
pub const MIN_IRIDESCENCE: f32 = 0.0;
/// Largest Iridescence.
pub const MAX_IRIDESCENCE: f32 = 1.0;
/// Smallest Seed.
pub const MIN_SEED: i32 = -4096;
/// Largest Seed.
pub const MAX_SEED: i32 = 4096;
/// Smallest Phase (frame-equivalent units).
pub const MIN_PHASE: i32 = -10000;
/// Largest Phase.
pub const MAX_PHASE: i32 = 10000;

/// The shader's field-recovery guard: at or below this blurred
/// alpha weight the average gradient / magnitude are zero.
pub const WEIGHT_EPSILON: f32 = 1e-5;

/// The shader's direction guard: at or below this length a
/// vector has no direction (edge normal, curl direction, flow).
pub const LENGTH_EPSILON: f32 = 1e-5;

/// Below this, dispersion / iridescence are treated as absent
/// (the originals' `1e-5` switches).
pub const EFFECT_EPSILON: f32 = 1e-5;

/// What the plug-in outputs. Discriminants are the 1-based AE
/// popup values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    /// The effect itself.
    Composite = 1,
    /// Debug view: flow direction (R = x, G = y) and mask (B).
    Flow = 2,
    /// Debug view: the strength mask as gray.
    Mask = 3,
}

impl OutputMode {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 3] = ["Composite", "Flow Direction", "Strength Mask"];

    /// The default popup value.
    pub const DEFAULT: Self = OutputMode::Composite;

    /// From a 1-based AE popup value; anything else is Composite.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => OutputMode::Flow,
            3 => OutputMode::Mask,
            _ => OutputMode::Composite,
        }
    }
}

/// The dispersion sweep's sampling quality. Discriminants are
/// the 1-based AE popup values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingQuality {
    /// Every step is a tap (up to 128).
    Standard = 1,
    /// Weights are redistributed onto at most 8 taps, keeping
    /// each channel's total and first moment (the original's
    /// fast mode).
    Fast = 2,
}

impl SamplingQuality {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 2] = ["Standard", "Fast"];

    /// The default popup value.
    pub const DEFAULT: Self = SamplingQuality::Standard;

    /// From a 1-based AE popup value; anything else is Standard.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => SamplingQuality::Fast,
            _ => SamplingQuality::Standard,
        }
    }

    /// Whether the fast (at most 8 taps) table is built.
    pub fn is_fast(self) -> bool {
        self == SamplingQuality::Fast
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Scharr tap spacing in pixels.
    pub detection_scale: f32,
    /// Edge cutoff in 0..255 UI units (cutoff = value/255*0.12).
    pub threshold: f32,
    /// Mask gamma (applied as pow(mask, 1/contrast)).
    pub contrast: f32,
    /// Spread of the blurred gradient field (Gaussian sigma the
    /// triple box approximates) in pixels.
    pub radius: f32,
    /// Maximum displacement in pixels.
    pub strength: f32,
    /// Blend from edge-normal flow (0) to curl swirl (1).
    pub turbulence: f32,
    /// fBm octaves of the curl noise.
    pub turbulence_detail: u32,
    /// Pixels per noise unit (larger = larger swirls).
    pub noise_scale: f32,
    /// Animation rate multiplier (AE slider percent / 100).
    pub flow_speed: f32,
    /// Chroma amount around the flow displacement (percent / 100).
    pub dispersion: f32,
    /// Taps swept across the dispersion spread.
    pub dispersion_steps: u32,
    /// Red-end warp ratio (percent / 100).
    pub warp_red: f32,
    /// Blue-end warp ratio (percent / 100).
    pub warp_blue: f32,
    /// Rotation of the chroma direction against the edge
    /// gradient, in degrees.
    pub warp_rotation_deg: f32,
    /// Iridescent glint strength as a fraction.
    pub iridescence: f32,
    /// Direction the glint favours, in degrees.
    pub light_angle_deg: f32,
    /// Swirl pattern seed (a spatial offset, not a phase).
    pub seed: i32,
    /// Animation start offset in frame-equivalent units.
    pub phase: i32,
    /// Composite / debug output selection.
    pub output_mode: OutputMode,
    /// Standard / fast dispersion sampling.
    pub sampling_quality: SamplingQuality,
    /// Current frame (layer time / frame duration, floored).
    /// Supplied by the host glue; 0 in the preview unless set.
    pub frame: i64,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        Self {
            detection_scale: 1.5,
            threshold: 40.0,
            contrast: 1.0,
            radius: 48.0,
            strength: 46.0,
            turbulence: 0.6,
            turbulence_detail: 4,
            noise_scale: 220.0,
            flow_speed: 1.0,
            dispersion: 0.35,
            dispersion_steps: 16,
            warp_red: 0.5,
            warp_blue: 1.0,
            warp_rotation_deg: 0.0,
            iridescence: 0.55,
            light_angle_deg: 55.0,
            seed: 0,
            phase: 0,
            output_mode: OutputMode::DEFAULT,
            sampling_quality: SamplingQuality::DEFAULT,
            frame: 0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to
    /// the defaults.
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            detection_scale: keep(
                self.detection_scale,
                MIN_DETECTION_SCALE,
                MAX_DETECTION_SCALE,
                d.detection_scale,
            ),
            threshold: keep(self.threshold, MIN_THRESHOLD, MAX_THRESHOLD, d.threshold),
            contrast: keep(self.contrast, MIN_CONTRAST, MAX_CONTRAST, d.contrast),
            radius: keep(self.radius, MIN_RADIUS, MAX_RADIUS, d.radius),
            strength: keep(self.strength, MIN_STRENGTH, MAX_STRENGTH, d.strength),
            turbulence: keep(
                self.turbulence,
                MIN_TURBULENCE,
                MAX_TURBULENCE,
                d.turbulence,
            ),
            turbulence_detail: self.turbulence_detail.clamp(MIN_DETAIL, MAX_DETAIL),
            noise_scale: keep(
                self.noise_scale,
                MIN_NOISE_SCALE,
                MAX_NOISE_SCALE,
                d.noise_scale,
            ),
            flow_speed: keep(
                self.flow_speed,
                MIN_FLOW_SPEED,
                MAX_FLOW_SPEED,
                d.flow_speed,
            ),
            dispersion: keep(
                self.dispersion,
                MIN_DISPERSION,
                MAX_DISPERSION,
                d.dispersion,
            ),
            dispersion_steps: self.dispersion_steps.clamp(MIN_STEPS, MAX_STEPS),
            warp_red: keep(self.warp_red, MIN_WARP, MAX_WARP, d.warp_red),
            warp_blue: keep(self.warp_blue, MIN_WARP, MAX_WARP, d.warp_blue),
            warp_rotation_deg: keep(
                self.warp_rotation_deg,
                MIN_ANGLE,
                MAX_ANGLE,
                d.warp_rotation_deg,
            ),
            iridescence: keep(
                self.iridescence,
                MIN_IRIDESCENCE,
                MAX_IRIDESCENCE,
                d.iridescence,
            ),
            light_angle_deg: keep(
                self.light_angle_deg,
                MIN_ANGLE,
                MAX_ANGLE,
                d.light_angle_deg,
            ),
            seed: self.seed.clamp(MIN_SEED, MAX_SEED),
            phase: self.phase.clamp(MIN_PHASE, MAX_PHASE),
            output_mode: self.output_mode,
            sampling_quality: self.sampling_quality,
            frame: self.frame,
        }
    }

    /// `animTime = frame * flowSpeed + phase`, in the C# host's
    /// f32 arithmetic (the frame is cast to f32 there too).
    pub fn anim_time(&self) -> f32 {
        self.frame as f32 * self.flow_speed + self.phase as f32
    }

    /// The C# side's graph bypass (and the Python preview's
    /// early return): a Composite with nothing to displace and
    /// no glint is exactly the input.
    pub fn is_identity(&self) -> bool {
        self.output_mode == OutputMode::Composite
            && self.iridescence <= EFFECT_EPSILON
            && (self.strength <= 0.0 || self.dispersion <= EFFECT_EPSILON)
    }
}

// ---------------------------------------------------------------------------
// Colour (Common.hlsli: DecodeSrgb / OkLabL)

/// Deterministic `pow(v, 1/3)` for the non-negative LMS sums
/// (the shader's `pow(max(dot, 0), 1/3)`).
fn cbrt_nonneg(v: f32) -> f32 {
    ae_detmath::pow(v.max(0.0) as f64, 1.0 / 3.0) as f32
}

/// sRGB decode of one channel (the input is already clamped
/// to 0..1 by the caller, as the shader's `saturate` does).
fn srgb_decode(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ae_detmath::pow(((c + 0.055) / 1.055) as f64, 2.4) as f32
    }
}

/// OKLab L of a linear-sRGB colour (the shader's L-only
/// shortcut, the original's constants).
fn oklab_l(lin: [f32; 3]) -> f32 {
    let l = cbrt_nonneg(0.4122214708 * lin[0] + 0.5363325363 * lin[1] + 0.0514459929 * lin[2]);
    let m = cbrt_nonneg(0.2119034982 * lin[0] + 0.6806995451 * lin[1] + 0.1073969566 * lin[2]);
    let s = cbrt_nonneg(0.0883024619 * lin[0] + 0.2817188376 * lin[1] + 0.6299787005 * lin[2]);
    0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
}

// ---------------------------------------------------------------------------
// Sampling (premultiplied, as the D2D original receives its input)

/// One texel converted to premultiplied form; coordinates
/// clamp to the frame edge.
fn fetch_premul(px: &[[f32; 4]], w: usize, h: usize, xi: i32, yi: i32) -> [f32; 4] {
    let x = xi.clamp(0, w as i32 - 1) as usize;
    let y = yi.clamp(0, h as i32 - 1) as usize;
    let p = px[y * w + x];
    [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]]
}

/// Bilinear sample of the premultiplied frame; integer
/// coordinates are texel centres.
fn sample_premul(px: &[[f32; 4]], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let (x0i, y0i) = (x0 as i32, y0 as i32);
    let c00 = fetch_premul(px, w, h, x0i, y0i);
    let c10 = fetch_premul(px, w, h, x0i + 1, y0i);
    let c01 = fetch_premul(px, w, h, x0i, y0i + 1);
    let c11 = fetch_premul(px, w, h, x0i + 1, y0i + 1);
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let top = c00[i] * (1.0 - fx) + c10[i] * fx;
        let bottom = c01[i] * (1.0 - fx) + c11[i] * fx;
        out[i] = top * (1.0 - fy) + bottom * fy;
    }
    out
}

/// Premultiplied -> straight RGB. A sample whose alpha is 0
/// has no colour: rgb is 0 (the shader's `a > 0 ? c.rgb / a : 0`,
/// with `a` saturated first).
fn unpremul_rgb(c: [f32; 4]) -> [f32; 3] {
    let a = c[3].clamp(0.0, 1.0);
    if a > 0.0 {
        [c[0] / a, c[1] / a, c[2] / a]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// OKLab L of one premultiplied edge tap: unpremultiply,
/// saturate per channel, decode, project (the shader's
/// `a > 0 ? OkLabL(DecodeSrgb(saturate(c.rgb / a))) : 0`).
fn tap_luma(c: [f32; 4]) -> f32 {
    let a = c[3].clamp(0.0, 1.0);
    if a <= 0.0 {
        return 0.0;
    }
    oklab_l([
        srgb_decode((c[0] / a).clamp(0.0, 1.0)),
        srgb_decode((c[1] / a).clamp(0.0, 1.0)),
        srgb_decode((c[2] / a).clamp(0.0, 1.0)),
    ])
}

/// Fold a coordinate into `[0, extent - 1]` by reflection
/// (the S_DistortChroma border both originals use): period
/// `2 * (extent - 1)`, mirrored at both ends.
fn reflect_coord(coord: f32, extent: usize) -> f32 {
    if extent <= 1 {
        return 0.0;
    }
    let span = (extent - 1) as f32;
    let period = 2.0 * span;
    let folded = coord - period * (coord / period).floor();
    folded.min(period - folded)
}

/// Bilinear sample of the premultiplied frame at a position
/// reflected into the frame (the dispersion sweep's sampler).
fn sample_premul_reflect(px: &[[f32; 4]], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    sample_premul(px, w, h, reflect_coord(x, w), reflect_coord(y, h))
}

// ---------------------------------------------------------------------------
// Edge field (EdgeGradient.hlsl) and its blur

/// Scharr kernels (the shader's, indexed `[j + 1][i + 1]`).
const SCHARR_X: [[f32; 3]; 3] = [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]];
/// Scharr Y.
const SCHARR_Y: [[f32; 3]; 3] = [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]];

/// The packed edge field `(gx*a, gy*a, mag*a, a)`: Scharr on
/// OKLab L at `step`-pixel tap offsets (the centre tap is
/// skipped, as in the shader), divided by 16, weighted by the
/// centre alpha so the following plain box blur averages in
/// alpha-weighted form.
fn edge_field(clean: &Image, step: f32, workers: usize) -> Vec<[f32; 4]> {
    let (w, h) = (clean.width, clean.height);
    let px = &clean.pixels;
    // One edge tap: the luma of the bilinear sample at the
    // clamped tap position (the shader's tap, verbatim).
    let tap = |fx: f32, fy: f32| {
        let sx = fx.clamp(0.0, (w - 1) as f32);
        let sy = fy.clamp(0.0, (h - 1) as f32);
        tap_luma(sample_premul(px, w, h, sx, sy))
    };
    // When 2 * step is a whole number k, the +step tap of pixel
    // x - k sits at the very same (bit-identical) coordinate as
    // the -step tap of pixel x, so the eight taps per pixel come
    // from three cached planes:
    //   pp(x, y) = tap(x + s, y + s), zp(x, y) = tap(x, y + s),
    //   pz(x, y) = tap(x + s, y).
    // Lookups that would fall outside the planes are evaluated
    // directly. Tap order and accumulation are unchanged.
    let k2 = 2.0 * step;
    let k = k2 as usize;
    let cached = step >= 0.5 && k2.fract() == 0.0 && k2 < 1.0e6 && w * h > 0;
    let planes = if cached {
        let mut pl = vec![[0.0f32; 3]; w * h];
        par_rows(&mut pl, w, 8, workers, |y0, chunk| {
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let y = (y0 + dy) as f32;
                for (x, cell) in row.iter_mut().enumerate() {
                    let x = x as f32;
                    *cell = [tap(x + step, y + step), tap(x, y + step), tap(x + step, y)];
                }
            }
        });
        Some(pl)
    } else {
        None
    };
    let mut field = vec![[0.0f32; 4]; w * h];
    par_rows(&mut field, w, 8, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, cell) in row.iter_mut().enumerate() {
                let mut gx = 0.0f32;
                let mut gy = 0.0f32;
                for j in -1i32..=1 {
                    for i in -1i32..=1 {
                        if i == 0 && j == 0 {
                            continue;
                        }
                        let direct = || tap(x as f32 + i as f32 * step, y as f32 + j as f32 * step);
                        let l = match &planes {
                            None => direct(),
                            Some(pl) => {
                                // Pixel whose +step tap is this one,
                                // and which plane holds it.
                                let (cx, cy, plane) = if j != 0 {
                                    let cy = if j == 1 { Some(y) } else { y.checked_sub(k) };
                                    let cx = if i == -1 { x.checked_sub(k) } else { Some(x) };
                                    (cx, cy, if i == 0 { 1 } else { 0 })
                                } else {
                                    let cx = if i == 1 { Some(x) } else { x.checked_sub(k) };
                                    (cx, Some(y), 2)
                                };
                                match (cx, cy) {
                                    (Some(cx), Some(cy)) => pl[cy * w + cx][plane],
                                    _ => direct(),
                                }
                            }
                        };
                        gx += SCHARR_X[(j + 1) as usize][(i + 1) as usize] * l;
                        gy += SCHARR_Y[(j + 1) as usize][(i + 1) as usize] * l;
                    }
                }
                gx /= 16.0;
                gy /= 16.0;
                let mag = (gx * gx + gy * gy).sqrt();
                let a = px[y * w + x][3].clamp(0.0, 1.0);
                *cell = [gx * a, gy * a, mag * a, a];
            }
        }
    });
    field
}

/// One horizontal box pass (edge-replicated, fixed divisor
/// `2r + 1`, f32 prefix sums) — the reference blur's pass.
fn box_pass_h(field: &[[f32; 4]], out: &mut [[f32; 4]], w: usize, r: i32, workers: usize) {
    let ru = r as usize;
    for_each_row_chunk(out, w, workers, |y0, chunk| {
        let mut csum = vec![[0.0f32; 4]; w + 2 * ru + 1];
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let base = (y0 + dy) * w;
            for k in 0..(w + 2 * ru) {
                let xi = (k as i32 - r).clamp(0, w as i32 - 1) as usize;
                let v = field[base + xi];
                for c in 0..4 {
                    csum[k + 1][c] = csum[k][c] + v[c];
                }
            }
            let n = (2 * ru + 1) as f32;
            for x in 0..w {
                let hi = csum[x + 2 * ru + 1];
                let lo = csum[x];
                for c in 0..4 {
                    row[x][c] = (hi[c] - lo[c]) / n;
                }
            }
        }
    });
}

/// One vertical box pass, in column blocks so the prefix sums
/// stay cache-resident. (The AoHue kit blur's fixed-divisor
/// sibling, with edge replication instead of its
/// valid-weight normalisation — a different edge behaviour,
/// kept in-track like AoHue's own; see the track README.)
fn box_pass_v(
    field: &[[f32; 4]],
    out: &mut [[f32; 4]],
    w: usize,
    h: usize,
    r: i32,
    workers: usize,
) {
    /// Raw output pointer shared by the column bands; every
    /// band writes only its own columns.
    #[derive(Clone, Copy)]
    struct OutPtr(*mut [f32; 4]);
    unsafe impl Send for OutPtr {}
    unsafe impl Sync for OutPtr {}
    impl OutPtr {
        fn get(self) -> *mut [f32; 4] {
            self.0
        }
    }

    let ru = r as usize;
    let block = w.min(16);
    let blocks: Vec<usize> = (0..w).step_by(block.max(1)).collect();
    let out_len = out.len();
    let optr = OutPtr(out.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let run = || {
        let mut csum = vec![[0.0f32; 4]; (h + 2 * ru + 1) * block];
        loop {
            let bi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(&x0) = blocks.get(bi) else { break };
            let count = block.min(w - x0);
            for k in 0..(h + 2 * ru) {
                let yi = (k as i32 - r).clamp(0, h as i32 - 1) as usize;
                for c in 0..count {
                    let v = field[yi * w + x0 + c];
                    let dst = (k + 1) * block + c;
                    let src = k * block + c;
                    for ch in 0..4 {
                        csum[dst][ch] = csum[src][ch] + v[ch];
                    }
                }
            }
            let n = (2 * ru + 1) as f32;
            for y in 0..h {
                for c in 0..count {
                    let hi = csum[(y + 2 * ru + 1) * block + c];
                    let lo = csum[y * block + c];
                    let idx = y * w + x0 + c;
                    debug_assert!(idx < out_len);
                    // SAFETY: idx < out.len(), and column x0 + c
                    // belongs to this block only, so no two
                    // threads write the same element.
                    let o = unsafe { &mut *optr.get().add(idx) };
                    for ch in 0..4 {
                        o[ch] = (hi[ch] - lo[ch]) / n;
                    }
                }
            }
        }
    };
    let threads = workers.clamp(1, blocks.len().max(1));
    if threads == 1 {
        run();
    } else {
        ae_plugin_kit::scoped::scope(|scope| {
            for _ in 1..threads {
                scope.spawn(&run);
            }
            run();
        });
    }
}

/// The reference's triple box blur: three box passes per axis
/// at `r = round(sigma / sqrt(3))`, vertical first, so the
/// cascade approximates a Gaussian of sigma `sigma`. Radius 0
/// (or a rounded r of 0) leaves the field untouched, exactly
/// like the reference.
fn blur_field(field: &mut Vec<[f32; 4]>, w: usize, h: usize, sigma: f32, workers: usize) {
    if sigma <= 0.0 {
        return;
    }
    let r = (sigma as f64 / 3.0f64.sqrt()).round() as i32;
    if r <= 0 {
        return;
    }
    let mut scratch = vec![[0.0f32; 4]; w * h];
    for _ in 0..3 {
        box_pass_v(field, &mut scratch, w, h, r, workers);
        box_pass_h(&scratch, field, w, r, workers);
    }
}

// ---------------------------------------------------------------------------
// Curl noise (Common.hlsli: Hash21 / ValueNoiseGradient / FbmGradient)

/// The classic `frac(sin(dot) * 43758.5453)` hash. The f32
/// argument is formed exactly as the reference forms it; only
/// `sin` itself comes from `ae_detmath` (f64-accurate), so the
/// hash can differ from another implementation's by an ulp of
/// the product — the original's own GPU/CPU caveat.
pub(crate) fn hash2(x: f32, y: f32) -> f32 {
    let arg = x * 127.1 + y * 311.7;
    let s = ae_detmath::sin_cos(arg as f64).0 as f32;
    let v = s * 43758.5453123;
    v - v.floor()
}

/// Analytic gradient of smoothstep-interpolated value noise
/// (the shader's closed form).
fn value_noise_gradient(px: f32, py: f32) -> [f32; 2] {
    let ix = px.floor();
    let iy = py.floor();
    let fx = px - ix;
    let fy = py - iy;
    let a = hash2(ix, iy);
    let b = hash2(ix + 1.0, iy);
    let c = hash2(ix, iy + 1.0);
    let d = hash2(ix + 1.0, iy + 1.0);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let dux = 6.0 * fx * (1.0 - fx);
    let duy = 6.0 * fy * (1.0 - fy);
    let x0 = a + (b - a) * ux;
    let x1 = c + (d - c) * ux;
    [((1.0 - uy) * (b - a) + uy * (d - c)) * dux, (x1 - x0) * duy]
}

/// Value-noise value at a point (test-only: the finite-
/// difference oracle for the analytic gradient).
#[cfg(test)]
fn value_noise(px: f32, py: f32) -> f32 {
    let ix = px.floor();
    let iy = py.floor();
    let fx = px - ix;
    let fy = py - iy;
    let a = hash2(ix, iy);
    let b = hash2(ix + 1.0, iy);
    let c = hash2(ix, iy + 1.0);
    let d = hash2(ix + 1.0, iy + 1.0);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let x0 = a + (b - a) * ux;
    let x1 = c + (d - c) * ux;
    x0 + (x1 - x0) * uy
}

/// Analytic gradient of rotated-octave fBm: each octave's
/// sampling point and the frame the gradient is expressed in
/// rotate by `(x, y) -> (0.8x + 0.6y, -0.6x + 0.8y)`, the
/// frequency grows by 2.03 and the amplitude halves.
fn fbm_gradient(px: f32, py: f32, octaves: u32) -> [f32; 2] {
    let mut grad = [0.0f32; 2];
    let (mut qx, mut qy) = (px, py);
    let (mut axx, mut axy) = (1.0f32, 0.0f32);
    let (mut ayx, mut ayy) = (0.0f32, 1.0f32);
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    for _ in 0..octaves.clamp(1, 8) {
        let g = value_noise_gradient(qx * freq, qy * freq);
        let gx = g[0] * freq;
        let gy = g[1] * freq;
        grad[0] += amp * (gx * axx + gy * axy);
        grad[1] += amp * (gx * ayx + gy * ayy);
        let (nqx, nqy) = (0.8 * qx + 0.6 * qy, -0.6 * qx + 0.8 * qy);
        qx = nqx;
        qy = nqy;
        let (naxx, naxy) = (0.8 * axx + 0.6 * axy, -0.6 * axx + 0.8 * axy);
        axx = naxx;
        axy = naxy;
        let (nayx, nayy) = (0.8 * ayx + 0.6 * ayy, -0.6 * ayx + 0.8 * ayy);
        ayx = nayx;
        ayy = nayy;
        freq *= 2.03;
        amp *= 0.5;
    }
    grad
}

/// fBm value (test-only oracle companion).
#[cfg(test)]
fn fbm_value(px: f32, py: f32, octaves: u32) -> f32 {
    let (mut qx, mut qy) = (px, py);
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut sum = 0.0f32;
    for _ in 0..octaves.clamp(1, 8) {
        sum += amp * value_noise(qx * freq, qy * freq);
        let (nqx, nqy) = (0.8 * qx + 0.6 * qy, -0.6 * qx + 0.8 * qy);
        qx = nqx;
        qy = nqy;
        freq *= 2.03;
        amp *= 0.5;
    }
    sum
}

/// Divergence-free swirl: the perpendicular of the fBm
/// gradient, `curl = (grad.y, -grad.x)`.
fn curl_noise(px: f32, py: f32, octaves: u32) -> [f32; 2] {
    let g = fbm_gradient(px, py, octaves);
    [g[1], -g[0]]
}

// ---------------------------------------------------------------------------
// Spectral dispersion table (SpectralTable.cs)

/// One spectral tap: `[r, g, b, position]` with position in
/// -1..1 (blue end -1, red end 1).
pub type SpectralTap = [f32; 4];

/// The original's Gaussian spectrum weight at `t` in 0..1:
/// three Gaussians (sigma 0.35) centred at 0.85 / 0.5 / 0.15,
/// normalised per channel so each channel's total over the
/// `steps` taps is 1. Evaluated in f64, as the C# table builder
/// does (and the reference's normalisation sums, also f64).
fn spectrum_weight(t: f64, steps: u32) -> [f64; 3] {
    fn gauss(t: f64, centre: f64) -> f64 {
        let d = (t - centre) / 0.35;
        (-0.5 * d * d).exp()
    }
    let mut sums = [0.0f64; 3];
    for i in 0..steps {
        let ti = if steps == 1 {
            0.5
        } else {
            i as f64 / (steps - 1) as f64
        };
        sums[0] += gauss(ti, 0.85);
        sums[1] += gauss(ti, 0.5);
        sums[2] += gauss(ti, 0.15);
    }
    [
        gauss(t, 0.85) / sums[0],
        gauss(t, 0.5) / sums[1],
        gauss(t, 0.15) / sums[2],
    ]
}

/// Condense a standard table onto at most 8 taps: each tap's
/// mass moves to the nearest kept node (ties to the lower
/// one), then every channel's first moment is restored by
/// shifting mass between adjacent kept nodes (the C# original
/// works in f64 throughout; the positions stay the kept
/// nodes' original positions).
fn condense_fast(table: &[SpectralTap]) -> Vec<SpectralTap> {
    if table.len() <= 8 {
        return table.to_vec();
    }
    let n = table.len();
    let kept: Vec<usize> = (0..8).map(|i| i * (n - 1) / 7).collect();
    let positions: Vec<f64> = kept.iter().map(|&i| table[i][3] as f64).collect();
    let mut mass = [[0.0f64; 3]; 8];
    for (idx, tap) in table.iter().enumerate() {
        let mut best = 0usize;
        let mut best_distance = f64::MAX;
        for (k, &ki) in kept.iter().enumerate() {
            let distance = (idx as i64 - ki as i64).abs();
            if (distance as f64) < best_distance {
                best_distance = distance as f64;
                best = k;
            }
        }
        for c in 0..3 {
            mass[best][c] += tap[c] as f64;
        }
    }
    // Restore each channel's first moment by shifting mass
    // between adjacent kept nodes (positions are ascending).
    let mut target = [0.0f64; 3];
    for tap in table {
        for c in 0..3 {
            target[c] += tap[c] as f64 * tap[3] as f64;
        }
    }
    for c in 0..3 {
        let total: f64 = (0..8).map(|k| mass[k][c]).sum();
        if total <= 0.0 {
            continue;
        }
        let mut moment: f64 = (0..8).map(|k| mass[k][c] * positions[k]).sum();
        for k in 0..7 {
            let gap = positions[k + 1] - positions[k];
            if gap <= 0.0 {
                continue;
            }
            let want = target[c] - moment;
            if want > 0.0 {
                let shift = want.min(mass[k][c] * gap) / gap;
                mass[k][c] -= shift;
                mass[k + 1][c] += shift;
                moment += shift * gap;
            } else if want < 0.0 {
                let shift = (-want).min(mass[k + 1][c] * gap) / gap;
                mass[k + 1][c] -= shift;
                mass[k][c] += shift;
                moment -= shift * gap;
            }
        }
    }
    (0..8)
        .map(|k| {
            [
                mass[k][0] as f32,
                mass[k][1] as f32,
                mass[k][2] as f32,
                positions[k] as f32,
            ]
        })
        .collect()
}

/// The tap table for `steps` steps (positions linspace -1..1),
/// condensed to at most 8 taps in fast mode.
pub fn spectral_table(steps: u32, fast: bool) -> Vec<SpectralTap> {
    let steps = steps.max(1);
    let mut table: Vec<SpectralTap> = (0..steps)
        .map(|i| {
            let t = if steps == 1 {
                0.5
            } else {
                i as f64 / (steps - 1) as f64
            };
            let wgt = spectrum_weight(t, steps);
            let position = if steps == 1 {
                0.0
            } else {
                2.0 * i as f64 / (steps - 1) as f64 - 1.0
            };
            [wgt[0] as f32, wgt[1] as f32, wgt[2] as f32, position as f32]
        })
        .collect();
    if fast {
        table = condense_fast(&table);
    }
    table
}

// ---------------------------------------------------------------------------
// Render

/// IQ's cosine palette (the shader's `IridescentPalette`):
/// `0.5 + 0.5 * cos(2pi * (t + (0, 0.33, 0.67)))`.
fn iridescent_palette(t: f32) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for (c, offset) in [0.0f64, 0.33, 0.67].into_iter().enumerate() {
        let cos = ae_detmath::sin_cos(std::f64::consts::TAU * (t as f64 + offset)).1;
        out[c] = 0.5 + 0.5 * cos as f32;
    }
    out
}

/// Sanitized input: non-finite rgb becomes 0, alpha is
/// sanitized into 0..1 (the repo's alpha contract).
fn clean_image(input: &Image, workers: usize) -> Image {
    let mut pixels = input.pixels.clone();
    for_each_row_chunk(&mut pixels, input.width.max(1), workers, |_, chunk| {
        for p in chunk.iter_mut() {
            *p = [
                finite_or_zero(p[0]),
                finite_or_zero(p[1]),
                finite_or_zero(p[2]),
                sanitize(p[3], 0.0, 1.0, 0.0),
            ];
        }
    });
    Image::new(input.width, input.height, pixels)
}

/// The per-pixel flow ingredients: the edge normal, the flow
/// direction, and the raw curl (the glint's phase reads
/// `curl.x`). The curl is evaluated only when the blend or the
/// glint can use it, as in the shader; an unused curl direction
/// defaults to `(1, 0)` there, which the blend then picks up
/// at full Turbulence exactly as the original does.
fn flow_at(
    s: &Settings,
    grad: [f32; 2],
    mag: f32,
    x: usize,
    y: usize,
    anim_time: f32,
) -> ([f32; 2], [f32; 2], [f32; 2]) {
    let inv_mag = if mag > LENGTH_EPSILON { 1.0 / mag } else { 0.0 };
    let normal = [grad[0] * inv_mag, grad[1] * inv_mag];
    let turb = s.turbulence;
    let need_curl = turb > EFFECT_EPSILON
        || (s.output_mode == OutputMode::Composite && s.iridescence > EFFECT_EPSILON);
    let mut curl = [0.0f32; 2];
    let mut curl_dir = [1.0f32, 0.0];
    if need_curl {
        let scale = s.noise_scale.max(1.0);
        let seed_offset = s.seed as f32 * 17.0;
        let mut cx = x as f32 / scale + seed_offset;
        let cy = y as f32 / scale + seed_offset;
        cx += anim_time * 0.015;
        curl = curl_noise(cx, cy, s.turbulence_detail);
        let len = (curl[0] * curl[0] + curl[1] * curl[1]).sqrt();
        if len > LENGTH_EPSILON {
            curl_dir = [curl[0] / len, curl[1] / len];
        }
    }
    let raw = [
        normal[0] * (1.0 - turb) + curl_dir[0] * turb,
        normal[1] * (1.0 - turb) + curl_dir[1] * turb,
    ];
    let len = (raw[0] * raw[0] + raw[1] * raw[1]).sqrt();
    let flow = if len > LENGTH_EPSILON {
        [raw[0] / len, raw[1] / len]
    } else {
        [0.0, 0.0]
    };
    (normal, flow, curl)
}

/// The same render with AVX2: the operations of the functions above, in
/// their order, for eight pixels at a time. Designed in
/// `blood/effects/34_displaceedge/displaceedge.blood`.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use ae_detmath::x4::avx2 as x4;
    use ae_plugin_kit::parallel::{new_rows, par_map};
    use std::arch::x86_64::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[inline]
    #[target_feature(enable = "avx2")]
    fn set(v: f32) -> __m256 {
        _mm256_set1_ps(v)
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

    #[inline]
    #[target_feature(enable = "avx2")]
    fn mul(a: __m256, b: __m256) -> __m256 {
        _mm256_mul_ps(a, b)
    }

    /// `clamp(0, 1)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp(v: __m256) -> __m256 {
        _mm256_min_ps(set(1.0), _mm256_max_ps(_mm256_setzero_ps(), v))
    }

    /// `a > b ? v : 0`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn if_above(a: __m256, b: f32, v: __m256) -> __m256 {
        _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(a, set(b)), v)
    }

    /// `f` of eight values computed in f64.
    #[inline(always)]
    fn in_f64(v: __m256, f: impl Fn(__m256d) -> __m256d) -> __m256 {
        // SAFETY: only called where AVX2 is enabled.
        unsafe {
            let lo = f(_mm256_cvtps_pd(_mm256_castps256_ps128(v)));
            let hi = f(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)));
            _mm256_set_m128(_mm256_cvtpd_ps(hi), _mm256_cvtpd_ps(lo))
        }
    }

    /// `f` of eight values, rounded to f32, for an `f` with a relative error
    /// far below `margin`. Where the margin leaves the rounding open (or
    /// `odd` is set) all eight come from `pow(v, y)`, so the result is
    /// always that of [`ae_detmath::pow`].
    #[inline(always)]
    fn rounded_pow(
        v: __m256,
        odd: __m256,
        margin: f64,
        y: f64,
        f: impl Fn(__m256d, bool) -> __m256d,
    ) -> __m256 {
        // SAFETY: only called where AVX2 is enabled.
        unsafe {
            let less = _mm256_set1_pd(1.0 - margin);
            let more = _mm256_set1_pd(1.0 + margin);
            let a = f(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), false);
            let b = f(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)), true);
            let round = |k: __m256d| {
                let lo = _mm256_cvtpd_ps(_mm256_mul_pd(a, k));
                _mm256_set_m128(_mm256_cvtpd_ps(_mm256_mul_pd(b, k)), lo)
            };
            let (l, m) = (round(less), round(more));
            let open = _mm256_or_ps(odd, _mm256_cmp_ps::<_CMP_NEQ_UQ>(l, m));
            if _mm256_movemask_ps(open) != 0 {
                return exact_pow(v, y);
            }
            l
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn exact_pow(v: __m256, y: f64) -> __m256 {
        in_f64(v, |v| x4::pow(v, y))
    }

    /// `x^(-1/N)` to about f32 precision, from the exponent bits and two
    /// cubic steps, and its halves in f64.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn inverse_root<const N: i32>(x: __m256, magic: i32) -> (__m256d, __m256d) {
        let n = N as f32;
        let bits = _mm256_cvtepi32_ps(_mm256_castps_si256(x));
        let part = _mm256_cvtps_epi32(mul(bits, set(1.0 / n)));
        let mut w = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(magic), part));
        for _ in 0..2 {
            let mut v = x;
            for _ in 0..N {
                v = mul(v, w);
            }
            let r = sub(set(1.0), v);
            let c = mul(r, add(set(1.0 / n), mul(r, set((n + 1.0) / (2.0 * n * n)))));
            w = add(w, mul(w, c));
        }
        (
            _mm256_cvtps_pd(_mm256_castps256_ps128(w)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(w)),
        )
    }

    /// One Newton step for `w = x^(-1/N)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn refine<const N: i32>(x: __m256d, w: __m256d) -> __m256d {
        let mut v = x;
        for _ in 0..N {
            v = _mm256_mul_pd(v, w);
        }
        let r = _mm256_sub_pd(_mm256_set1_pd(1.0), v);
        let c = _mm256_mul_pd(r, _mm256_set1_pd(1.0 / N as f64));
        _mm256_add_pd(w, _mm256_mul_pd(w, c))
    }

    /// [`cbrt_nonneg`], as `x * (x^(-1/3))^2`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn cbrt(x: __m256) -> __m256 {
        let x = _mm256_max_ps(x, _mm256_setzero_ps());
        // The exponent bits of subnormal numbers say nothing.
        let odd = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_LT_OQ>(x, set(f32::MIN_POSITIVE)),
            _mm256_cmp_ps::<_CMP_NEQ_OQ>(x, _mm256_setzero_ps()),
        );
        let (w0, w1) = inverse_root::<3>(x, 0x54a2_fa8c);
        rounded_pow(x, odd, 1e-12, 1.0 / 3.0, |x, high| {
            let w = refine::<3>(x, if high { w1 } else { w0 });
            _mm256_mul_pd(x, _mm256_mul_pd(w, w))
        })
    }

    /// [`srgb_decode`]; the power is `z^3 * (z^(-1/5))^3`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn decode(c: __m256) -> __m256 {
        let z = _mm256_div_ps(add(c, set(0.055)), set(1.055));
        let (w0, w1) = inverse_root::<5>(z, 0x4c2f_0000);
        let curve = rounded_pow(z, _mm256_setzero_ps(), 2e-12, 2.4, |z, high| {
            let w = refine::<5>(z, if high { w1 } else { w0 });
            let v = _mm256_mul_pd(z, w);
            _mm256_mul_pd(_mm256_mul_pd(v, v), v)
        });
        let line = _mm256_div_ps(c, set(12.92));
        _mm256_blendv_ps(curve, line, _mm256_cmp_ps::<_CMP_LE_OQ>(c, set(0.04045)))
    }

    /// `pow(v, 8)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn pow8(v: __m256) -> __m256 {
        rounded_pow(v, _mm256_setzero_ps(), 1e-13, 8.0, |v, _| {
            let v = _mm256_mul_pd(v, v);
            let v = _mm256_mul_pd(v, v);
            _mm256_mul_pd(v, v)
        })
    }

    /// Rows of four pairs `(pixel i, pixel i + 4)` to components and back.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn to_planes(p: [__m256; 4]) -> [__m256; 4] {
        let (l, m) = (
            _mm256_unpacklo_ps(p[0], p[1]),
            _mm256_unpacklo_ps(p[2], p[3]),
        );
        let (n, o) = (
            _mm256_unpackhi_ps(p[0], p[1]),
            _mm256_unpackhi_ps(p[2], p[3]),
        );
        [
            _mm256_shuffle_ps::<0x44>(l, m),
            _mm256_shuffle_ps::<0xee>(l, m),
            _mm256_shuffle_ps::<0x44>(n, o),
            _mm256_shuffle_ps::<0xee>(n, o),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn to_pairs(c: [__m256; 4]) -> [__m256; 4] {
        let (l, m) = (
            _mm256_unpacklo_ps(c[0], c[1]),
            _mm256_unpacklo_ps(c[2], c[3]),
        );
        let (n, o) = (
            _mm256_unpackhi_ps(c[0], c[1]),
            _mm256_unpackhi_ps(c[2], c[3]),
        );
        [
            _mm256_shuffle_ps::<0x44>(l, m),
            _mm256_shuffle_ps::<0xee>(l, m),
            _mm256_shuffle_ps::<0x44>(n, o),
            _mm256_shuffle_ps::<0xee>(n, o),
        ]
    }

    /// The pixels at `a` and `b`.
    ///
    /// # Safety
    /// Both must be readable.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pair(a: *const [f32; 4], b: *const [f32; 4]) -> __m256 {
        _mm256_loadu2_m128(b.cast(), a.cast())
    }

    /// Every lane of `v` repeated for the four components of its pixel.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn per_pixel(v: __m256) -> [__m256; 4] {
        [
            _mm256_shuffle_ps::<0x00>(v, v),
            _mm256_shuffle_ps::<0x55>(v, v),
            _mm256_shuffle_ps::<0xaa>(v, v),
            _mm256_shuffle_ps::<0xff>(v, v),
        ]
    }

    /// Eight rows of eight values to columns.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose(v: [__m256; 8]) -> [__m256; 8] {
        let near = to_planes([v[0], v[1], v[2], v[3]]);
        let far = to_planes([v[4], v[5], v[6], v[7]]);
        let mut out = [_mm256_setzero_ps(); 8];
        for i in 0..4 {
            out[i] = _mm256_permute2f128_ps::<0x20>(near[i], far[i]);
            out[i + 4] = _mm256_permute2f128_ps::<0x31>(near[i], far[i]);
        }
        out
    }

    // -----------------------------------------------------------------------
    // Edge field

    /// Positions along x where a row is sampled.
    struct Columns {
        x0: Vec<usize>,
        x1: Vec<usize>,
        fx: Vec<f32>,
    }

    impl Columns {
        /// The first `n` of `at(0..)`, filled up to a multiple of eight.
        fn new(n: usize, w: usize, at: impl Fn(usize) -> f32) -> Columns {
            let mut c = Columns {
                x0: vec![],
                x1: vec![],
                fx: vec![],
            };
            for i in 0..n.next_multiple_of(8) {
                let x = at(i.min(n - 1)).clamp(0.0, (w - 1) as f32);
                let x0 = x.floor();
                c.x0.push(x0 as usize);
                c.x1.push((x0 as usize + 1).min(w - 1));
                c.fx.push(x - x0);
            }
            c
        }
    }

    /// [`edge_field`]'s taps, organised so that each distinct sample is
    /// computed once: for the usual steps, multiples of 1/2, the taps lie on
    /// few distinct rows and columns.
    struct Edges<'a> {
        premul: &'a [[f32; 4]],
        w: usize,
        h: usize,
        step: f32,
        /// Rows of lumas kept per entry of `columns`, by twice their y;
        /// `None` if each row's taps have positions of their own.
        kept: Option<usize>,
        columns: Vec<Columns>,
        /// For the taps left, above and right of a pixel: which columns, and
        /// where in the row of lumas pixel 0's is.
        taps: [(usize, usize); 3],
        /// Length of a row of lumas, with its ends repeated.
        long: usize,
        margin: usize,
    }

    /// Rows computed so far, per entry of `Edges::columns`.
    struct EdgeCache {
        lumas: Vec<f32>,
        luma_tags: Vec<usize>,
        /// Source rows interpolated along x, by components.
        rows: Vec<f32>,
        row_tags: Vec<usize>,
        per_columns: usize,
    }

    impl<'a> Edges<'a> {
        fn new(premul: &'a [[f32; 4]], w: usize, h: usize, step: f32) -> Edges<'a> {
            let k2 = 2.0 * step;
            let k = k2 as usize;
            let kept = (k2.fract() == 0.0).then_some(2 * k + 2);
            let margin = if kept.is_some() { k + 8 } else { 0 };
            let whole = || Columns::new(w, w, |x| x as f32);
            let (columns, taps) = match kept {
                None => (
                    vec![
                        Columns::new(w, w, |x| x as f32 - step),
                        whole(),
                        Columns::new(w, w, |x| x as f32 + step),
                    ],
                    [(0, 0), (1, 0), (2, 0)],
                ),
                Some(_) if k % 2 == 0 => (
                    vec![whole()],
                    [(0, margin - k / 2), (0, margin), (0, margin + k / 2)],
                ),
                Some(_) => (
                    vec![Columns::new(w + 1, w, |x| x as f32 - 0.5), whole()],
                    [
                        (0, margin + 1 - k.div_ceil(2)),
                        (1, margin),
                        (0, margin + k.div_ceil(2)),
                    ],
                ),
            };
            Edges {
                premul,
                w,
                h,
                step,
                kept,
                columns,
                taps,
                long: (w + 1).next_multiple_of(8) + 2 * margin + 8,
                margin,
            }
        }

        fn cache(&self) -> EdgeCache {
            let slots = self.columns.len() * self.kept.unwrap_or(3);
            let per_columns = 2 * self.step.ceil() as usize + 4;
            let rows = self.columns.len() * per_columns;
            EdgeCache {
                lumas: vec![0.0; slots * self.long],
                luma_tags: vec![usize::MAX; slots],
                rows: vec![0.0; rows * 4 * (self.w + 1).next_multiple_of(8)],
                row_tags: vec![usize::MAX; rows],
                per_columns,
            }
        }

        /// Row `y` of the source at the columns `c`; its place in `rows`.
        #[target_feature(enable = "avx2")]
        fn source_row(&self, cache: &mut EdgeCache, c: usize, y: usize) -> usize {
            let long = (self.w + 1).next_multiple_of(8);
            let slot = c * cache.per_columns + y % cache.per_columns;
            let at = slot * 4 * long;
            if cache.row_tags[slot] == y {
                return at;
            }
            cache.row_tags[slot] = y;
            let src = &self.premul[y * self.w..][..self.w];
            let cols = &self.columns[c];
            let out = &mut cache.rows[at..][..4 * long];
            for (i, fx) in cols.fx.chunks_exact(8).enumerate() {
                let (x0, x1) = (&cols.x0[8 * i..][..8], &cols.x1[8 * i..][..8]);
                // SAFETY: the columns are below `w`, and `out` has four
                // rows of `long` values.
                unsafe {
                    let fx = _mm256_loadu_ps(fx.as_ptr());
                    let (f, g) = (per_pixel(fx), per_pixel(sub(set(1.0), fx)));
                    let mut p = [_mm256_setzero_ps(); 4];
                    for j in 0..4 {
                        let at =
                            |x: &[usize]| pair(src.as_ptr().add(x[j]), src.as_ptr().add(x[j + 4]));
                        p[j] = add(mul(at(x0), g[j]), mul(at(x1), f[j]));
                    }
                    for (c, v) in to_planes(p).into_iter().enumerate() {
                        _mm256_storeu_ps(out.as_mut_ptr().add(c * long + 8 * i), v);
                    }
                }
            }
            at
        }

        /// The lumas at the columns `c` of the row `at(j)` from `y`; their
        /// place in `lumas`.
        #[target_feature(enable = "avx2")]
        fn luma_row<const OPAQUE: bool>(
            &self,
            cache: &mut EdgeCache,
            c: usize,
            y: usize,
            j: i32,
        ) -> usize {
            let sy = (y as f32 + j as f32 * self.step).clamp(0.0, (self.h - 1) as f32);
            let slot = match self.kept {
                Some(n) => {
                    let tag = (2.0 * sy) as usize;
                    let slot = c * n + tag % n;
                    if cache.luma_tags[slot] == tag {
                        return slot * self.long;
                    }
                    cache.luma_tags[slot] = tag;
                    slot
                }
                None => 3 * c + (j + 1) as usize,
            };
            let y0 = sy.floor();
            let fy = set(sy - y0);
            let gy = sub(set(1.0), fy);
            let y0 = y0 as usize;
            let top = self.source_row(cache, c, y0);
            let bottom = self.source_row(cache, c, (y0 + 1).min(self.h - 1));
            let long = (self.w + 1).next_multiple_of(8);
            let (top, bottom) = (
                &cache.rows[top..][..4 * long],
                &cache.rows[bottom..][..4 * long],
            );
            let line = &mut cache.lumas[slot * self.long..][..self.long];
            let n = self.columns[c].fx.len();
            for x in (0..n).step_by(8) {
                // SAFETY: `x + 8 <= n <= long`, and `line` is longer.
                unsafe {
                    let comp = |c: usize| {
                        let t = _mm256_loadu_ps(top.as_ptr().add(c * long + x));
                        let b = _mm256_loadu_ps(bottom.as_ptr().add(c * long + x));
                        add(mul(t, gy), mul(b, fy))
                    };
                    let mut rgb = [comp(0), comp(1), comp(2)];
                    let mut shown = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
                    if !OPAQUE {
                        let a = clamp(comp(3));
                        shown = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
                        let a = _mm256_blendv_ps(set(1.0), a, shown);
                        rgb = rgb.map(|c| _mm256_div_ps(c, a));
                    }
                    let l = _mm256_and_ps(oklab(rgb.map(|c| decode(clamp(c)))), shown);
                    _mm256_storeu_ps(line.as_mut_ptr().add(self.margin + x), l);
                }
            }
            let (first, last) = (line[self.margin], line[self.margin + n - 1]);
            line[..self.margin].fill(first);
            line[self.margin + n..].fill(last);
            slot * self.long
        }

        /// Rows of the field from `y0` on; each has a line of `stride`
        /// values for gx, gy, mag and, unless the frame is opaque, alpha.
        #[target_feature(enable = "avx2")]
        fn rows<const OPAQUE: bool>(&self, y0: usize, out: &mut [f32], stride: usize) {
            let mut cache = self.cache();
            let row_len = stride * if OPAQUE { 3 } else { 4 };
            for (dy, out) in out.chunks_exact_mut(row_len).enumerate() {
                let y = y0 + dy;
                let mut at = [[0usize; 3]; 3];
                for j in 0..3 {
                    for i in 0..3 {
                        if i != 1 || j != 1 {
                            let (c, first) = self.taps[i];
                            let row = self.luma_row::<OPAQUE>(&mut cache, c, y, j as i32 - 1);
                            at[j][i] = row + first;
                        }
                    }
                }
                let alpha = &self.premul[y * self.w..][..self.w];
                for x in (0..self.w).step_by(8) {
                    // SAFETY: the rows of lumas reach 8 values beyond the
                    // furthest tap, those of `out` are multiples of 8 long.
                    unsafe {
                        let l = |j: usize, i: usize| {
                            debug_assert!(at[j][i] + x + 8 <= cache.lumas.len());
                            _mm256_loadu_ps(cache.lumas.as_ptr().add(at[j][i] + x))
                        };
                        let k = |v: f32, l: __m256| mul(set(v), l);
                        let zero = _mm256_setzero_ps();
                        // Without the terms that add 0.
                        let (a, b, c) = (l(0, 0), l(0, 1), l(0, 2));
                        let (d, e) = (l(1, 0), l(1, 2));
                        let (f, g, h) = (l(2, 0), l(2, 1), l(2, 2));
                        let mut gx = add(add(zero, k(-3.0, a)), k(3.0, c));
                        gx = add(add(gx, k(-10.0, d)), k(10.0, e));
                        gx = add(add(gx, k(-3.0, f)), k(3.0, h));
                        let mut gy = add(add(add(zero, k(-3.0, a)), k(-10.0, b)), k(-3.0, c));
                        gy = add(add(add(gy, k(3.0, f)), k(10.0, g)), k(3.0, h));
                        let gx = mul(gx, set(1.0 / 16.0));
                        let gy = mul(gy, set(1.0 / 16.0));
                        let mag = _mm256_sqrt_ps(add(mul(gx, gx), mul(gy, gy)));
                        let mut put = |c: usize, v: __m256| {
                            _mm256_storeu_ps(out.as_mut_ptr().add(c * stride + x), v)
                        };
                        if OPAQUE {
                            put(0, gx);
                            put(1, gy);
                            put(2, mag);
                        } else {
                            let mut a = [0.0f32; 8];
                            for (a, p) in a.iter_mut().zip(&alpha[x..]) {
                                *a = p[3];
                            }
                            let a = clamp(_mm256_loadu_ps(a.as_ptr()));
                            put(0, mul(gx, a));
                            put(1, mul(gy, a));
                            put(2, mul(mag, a));
                            put(3, a);
                        }
                    }
                }
            }
        }
    }

    /// [`oklab_l`].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn oklab(lin: [__m256; 3]) -> __m256 {
        let dot = |a: f32, b: f32, c: f32| {
            let v = add(mul(set(a), lin[0]), mul(set(b), lin[1]));
            add(v, mul(set(c), lin[2]))
        };
        let l = cbrt(dot(0.4122214708, 0.5363325363, 0.0514459929));
        let m = cbrt(dot(0.2119034982, 0.6806995451, 0.1073969566));
        let s = cbrt(dot(0.0883024619, 0.2817188376, 0.6299787005));
        let v = add(mul(set(0.2104542553), l), mul(set(0.7936177850), m));
        sub(v, mul(set(0.0040720468), s))
    }

    // -----------------------------------------------------------------------
    // Box blur

    /// Values per row in one task of the vertical pass.
    const BAND: usize = 256;

    /// [`box_pass_v`] of `n` columns in place. The sums between the ends of
    /// the box are all that is kept of the columns, in `ring`.
    ///
    /// # Safety
    /// `p` points to `h` rows of `n` values (a multiple of 8), `stride`
    /// apart, that nobody else uses.
    #[target_feature(enable = "avx2")]
    unsafe fn box_v(p: *mut f32, stride: usize, n: usize, h: usize, r: usize, ring: &mut [f32]) {
        let rows = 2 * r + 2;
        assert!(ring.len() >= rows * n && n % 8 == 0);
        ring[..n].fill(0.0);
        let ring = ring.as_mut_ptr();
        let size = _mm256_set1_ps((2 * r + 1) as f32);
        for k in 0..h + 2 * r {
            let src = p.add(k.saturating_sub(r).min(h - 1) * stride);
            let last = ring.add(k % rows * n);
            let next = ring.add((k + 1) % rows * n);
            // The box of row k - 2r is complete.
            let row = k
                .checked_sub(2 * r)
                .map(|y| (p.add(y * stride), y % rows * n));
            for x in (0..n).step_by(8) {
                let v = _mm256_loadu_ps(src.add(x));
                let sum = add(_mm256_loadu_ps(last.add(x)), v);
                if let Some((out, first)) = row {
                    let first = _mm256_loadu_ps(ring.add(first + x));
                    let mean = _mm256_div_ps(sub(sum, first), size);
                    _mm256_storeu_ps(out.add(x), mean);
                }
                _mm256_storeu_ps(next.add(x), sum);
            }
        }
    }

    /// [`box_pass_h`] of up to eight rows `from`, `count` lines of `stride`
    /// values each, to `to`.
    ///
    /// # Safety
    /// `from` and `to` point to such rows, `row_len` apart; `to` may be
    /// `from`.
    #[target_feature(enable = "avx2")]
    unsafe fn box_h(
        from: *const f32,
        to: *mut f32,
        rows: usize,
        row_len: usize,
        lines: usize,
        w: usize,
        r: usize,
        sums: &mut Vec<__m256>,
    ) {
        let stride = w.next_multiple_of(8);
        let size = _mm256_set1_ps((2 * r + 1) as f32);
        sums.clear();
        sums.resize(stride + 2 * r + 1, _mm256_setzero_ps());
        for line in 0..lines {
            let mut sum = _mm256_setzero_ps();
            let mut k = 0;
            let mut push = |v: __m256, times: usize| {
                for _ in 0..times {
                    sum = add(sum, v);
                    k += 1;
                    sums[k] = sum;
                }
            };
            for x in (0..w).step_by(8) {
                let mut v = [_mm256_setzero_ps(); 8];
                for (i, v) in v.iter_mut().enumerate().take(rows) {
                    *v = _mm256_loadu_ps(from.add(i * row_len + line * stride + x));
                }
                let v = transpose(v);
                if x == 0 {
                    push(v[0], r);
                }
                let n = (w - x).min(8);
                for v in &v[..n] {
                    push(*v, 1);
                }
                if x + 8 >= w {
                    push(v[n - 1], r + stride - w);
                }
            }
            for x in (0..w).step_by(8) {
                let (lo, hi) = (&sums[x..x + 8], &sums[x + 2 * r + 1..][..8]);
                let mut v = [_mm256_setzero_ps(); 8];
                for i in 0..8 {
                    v[i] = _mm256_div_ps(sub(hi[i], lo[i]), size);
                }
                for (i, v) in transpose(v).into_iter().enumerate().take(rows) {
                    _mm256_storeu_ps(to.add(i * row_len + line * stride + x), v);
                }
            }
        }
    }

    /// The field, `f` of its rows being computed when they are needed: the
    /// last horizontal pass is left to the caller.
    fn blur(field: &mut [f32], w: usize, h: usize, lines: usize, r: usize, workers: usize) {
        #[derive(Clone, Copy)]
        struct Shared(*mut f32);
        // SAFETY: the tasks below use disjoint columns.
        unsafe impl Send for Shared {}
        unsafe impl Sync for Shared {}
        impl Shared {
            fn at(&self, i: usize) -> *mut f32 {
                // SAFETY: `i` is a column of the field.
                unsafe { self.0.add(i) }
            }
        }
        let row_len = field.len() / h;
        for pass in 0..3 {
            let shared = Shared(field.as_mut_ptr());
            par_map(row_len.div_ceil(BAND), workers, |band| {
                let x = band * BAND;
                let n = BAND.min(row_len - x);
                let mut ring = vec![0.0f32; (2 * r + 2) * n];
                // SAFETY: AVX2 is present; the bands are disjoint.
                unsafe { box_v(shared.at(x), row_len, n, h, r, &mut ring) };
            });
            if pass < 2 {
                par_rows(field, row_len, 8, workers, |_, rows| {
                    let p = rows.as_mut_ptr();
                    let n = rows.len() / row_len;
                    // SAFETY: AVX2 is present; `rows` are `n` whole rows.
                    unsafe { box_h(p, p, n, row_len, lines, w, r, &mut Vec::new()) };
                });
            }
        }
    }

    // -----------------------------------------------------------------------
    // Curl noise

    /// [`hash2`].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn hash(x: __m256, y: __m256) -> __m256 {
        let arg = add(mul(x, set(127.1)), mul(y, set(311.7)));
        let s = in_f64(arg, |v| x4::sin_cos(v).0);
        let v = mul(s, set(43758.5453123));
        sub(v, _mm256_floor_ps(v))
    }

    /// One octave of [`fbm_gradient`].
    struct Octave {
        freq: f32,
        amp: f32,
        ax: [f32; 2],
        ay: [f32; 2],
        /// The hashes at the four corners of every cell the frame touches,
        /// unless there are more cells than pixels.
        cells: Option<Cells>,
    }

    struct Cells {
        x: i32,
        y: i32,
        columns: i32,
        rows: i32,
        corners: Vec<[f32; 4]>,
    }

    impl Cells {
        /// The cells between `lo` and `hi`.
        fn new(lo: [f64; 2], hi: [f64; 2], most: usize, workers: usize) -> Option<Cells> {
            // Beyond this an f32 has no room for every corner; the slack is
            // for the rounding of the positions.
            let far = lo.iter().chain(&hi).fold(0.0f64, |m, v| m.max(v.abs()));
            if far > 4.0e6 {
                return None;
            }
            let slack = 2.0 + far * 4e-6;
            let [x, y] = lo.map(|v| (v - slack).floor() as i32);
            let [x1, y1] = hi.map(|v| (v + slack).floor() as i32);
            let (columns, rows) = ((x1 - x + 1) as usize, (y1 - y + 1) as usize);
            if columns * rows > most {
                return None;
            }
            // SAFETY: AVX2 is present and every cell is written.
            let corners = unsafe {
                new_rows(columns * rows, columns, 8, workers, |j0, cells| {
                    for (j, cells) in cells.chunks_exact_mut(columns).enumerate() {
                        fill_cells(x, y + (j0 + j) as i32, cells);
                    }
                })
            };
            Some(Cells {
                x,
                y,
                columns: columns as i32,
                rows: rows as i32,
                corners,
            })
        }
    }

    #[target_feature(enable = "avx2")]
    fn fill_cells(x: i32, y: i32, cells: &mut [[f32; 4]]) {
        let steps = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (i, cells) in cells.chunks_mut(8).enumerate() {
            let x = _mm256_add_epi32(_mm256_set1_epi32(x + 8 * i as i32), steps);
            let (x, y) = (_mm256_cvtepi32_ps(x), set(y as f32));
            let (x1, y1) = (add(x, set(1.0)), add(y, set(1.0)));
            let corners = [hash(x, y), hash(x1, y), hash(x, y1), hash(x1, y1)];
            write_pixels(to_pairs(corners), cells);
        }
    }

    /// Up to eight pixels from the pairs `(i, i + 4)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn write_pixels(p: [__m256; 4], out: &mut [[f32; 4]]) {
        let v = [
            _mm256_permute2f128_ps::<0x20>(p[0], p[1]),
            _mm256_permute2f128_ps::<0x20>(p[2], p[3]),
            _mm256_permute2f128_ps::<0x31>(p[0], p[1]),
            _mm256_permute2f128_ps::<0x31>(p[2], p[3]),
        ];
        let mut all = [[0.0f32; 4]; 8];
        let whole = out.len() == 8;
        let to = if whole { &mut *out } else { &mut all[..] };
        for (i, v) in v.into_iter().enumerate() {
            // SAFETY: two of the eight pixels.
            unsafe { _mm256_storeu_ps(to.as_mut_ptr().add(2 * i).cast(), v) };
        }
        if !whole {
            out.copy_from_slice(&all[..out.len()]);
        }
    }

    impl Octave {
        /// [`value_noise_gradient`].
        #[inline]
        #[target_feature(enable = "avx2")]
        fn gradient(&self, px: __m256, py: __m256) -> [__m256; 2] {
            let one = set(1.0);
            let (ix, iy) = (_mm256_floor_ps(px), _mm256_floor_ps(py));
            let (fx, fy) = (sub(px, ix), sub(py, iy));
            let [a, b, c, d] = match &self.cells {
                None => {
                    let (x1, y1) = (add(ix, one), add(iy, one));
                    [hash(ix, iy), hash(x1, iy), hash(ix, y1), hash(x1, y1)]
                }
                Some(t) => {
                    let place = |v: __m256, first: i32, n: i32| {
                        let v = _mm256_sub_epi32(_mm256_cvttps_epi32(v), _mm256_set1_epi32(first));
                        let v = _mm256_max_epi32(v, _mm256_setzero_si256());
                        _mm256_min_epi32(v, _mm256_set1_epi32(n - 1))
                    };
                    let row =
                        _mm256_mullo_epi32(place(iy, t.y, t.rows), _mm256_set1_epi32(t.columns));
                    let at = lanes(_mm256_add_epi32(row, place(ix, t.x, t.columns)));
                    let p = t.corners.as_ptr();
                    // SAFETY: `place` keeps to the table.
                    let two = |i: usize| unsafe {
                        pair(p.add(at[i] as usize), p.add(at[i + 4] as usize))
                    };
                    to_planes([two(0), two(1), two(2), two(3)])
                }
            };
            let smooth = |f: __m256| mul(mul(f, f), sub(set(3.0), mul(set(2.0), f)));
            let slope = |f: __m256| mul(mul(set(6.0), f), sub(one, f));
            let (ux, uy) = (smooth(fx), smooth(fy));
            let (ba, dc) = (sub(b, a), sub(d, c));
            let x0 = add(a, mul(ba, ux));
            let x1 = add(c, mul(dc, ux));
            let gx = add(mul(sub(one, uy), ba), mul(uy, dc));
            [mul(gx, slope(fx)), mul(sub(x1, x0), slope(fy))]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn lanes(v: __m256i) -> [i32; 8] {
        let mut out = [0i32; 8];
        // SAFETY: eight values.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), v) };
        out
    }

    // -----------------------------------------------------------------------
    // Render

    struct Scene<'a> {
        s: &'a Settings,
        input: &'a [[f32; 4]],
        premul: &'a [[f32; 4]],
        w: usize,
        h: usize,
        /// `flow_at` needs the curl.
        curl: bool,
        noise_scale: f32,
        seed_offset: f32,
        anim_time: f32,
        octaves: Vec<Octave>,
        cutoff: f32,
        inv_contrast: f32,
        warp: [f32; 2],
        light: [f32; 2],
        /// The sweep's weights, and how far along the chroma direction.
        taps: Vec<([f32; 4], f32)>,
    }

    /// The octaves' frames and hashes for a frame of `w * h`.
    fn octaves(s: &Settings, w: usize, h: usize, workers: usize) -> Vec<Octave> {
        let scale = s.noise_scale.max(1.0) as f64;
        let seed = s.seed as f64 * 17.0;
        let (x0, y0) = (seed + s.anim_time() as f64 * 0.015, seed);
        let (x1, y1) = (x0 + (w - 1) as f64 / scale, y0 + (h - 1) as f64 / scale);
        let mut corners = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]];
        let (mut ax, mut ay) = ([1.0f32, 0.0], [0.0f32, 1.0]);
        let (mut amp, mut freq) = (0.5f32, 1.0f32);
        let mut all = Vec::new();
        for _ in 0..s.turbulence_detail.clamp(1, 8) {
            let end = |pick: fn(f64, f64) -> f64| {
                let [a, b, c, d] = corners;
                [0, 1].map(|i| pick(pick(a[i], b[i]), pick(c[i], d[i])) * freq as f64)
            };
            all.push(Octave {
                freq,
                amp,
                ax,
                ay,
                cells: Cells::new(end(f64::min), end(f64::max), (w * h).max(256), workers),
            });
            corners = corners.map(|[x, y]| [0.8 * x + 0.6 * y, -0.6 * x + 0.8 * y]);
            let turn = |[x, y]: [f32; 2]| [0.8 * x + 0.6 * y, -0.6 * x + 0.8 * y];
            (ax, ay) = (turn(ax), turn(ay));
            freq *= 2.03;
            amp *= 0.5;
        }
        all
    }

    /// `v / |v|`, or `short` for a length up to the epsilon.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn unit(v: [__m256; 2], short: [__m256; 2]) -> [__m256; 2] {
        let len = _mm256_sqrt_ps(add(mul(v[0], v[0]), mul(v[1], v[1])));
        let long = _mm256_cmp_ps::<_CMP_GT_OQ>(len, set(LENGTH_EPSILON));
        [
            _mm256_blendv_ps(short[0], _mm256_div_ps(v[0], len), long),
            _mm256_blendv_ps(short[1], _mm256_div_ps(v[1], len), long),
        ]
    }

    /// [`reflect_coord`].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn reflect(v: __m256, extent: usize) -> __m256 {
        if extent <= 1 {
            return _mm256_setzero_ps();
        }
        let period = set(2.0 * (extent - 1) as f32);
        let turns = _mm256_floor_ps(_mm256_div_ps(v, period));
        let folded = sub(v, mul(period, turns));
        _mm256_min_ps(folded, sub(period, folded))
    }

    impl Scene<'_> {
        /// [`flow_at`]: the normal, the flow and the raw curl's x.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn flow(
            &self,
            grad: [__m256; 2],
            mag: __m256,
            x: __m256,
            y: __m256,
        ) -> ([__m256; 2], [__m256; 2], __m256) {
            let (zero, one) = (_mm256_setzero_ps(), set(1.0));
            let inv_mag = if_above(mag, LENGTH_EPSILON, _mm256_div_ps(one, mag));
            let normal = grad.map(|g| mul(g, inv_mag));
            let turb = set(self.s.turbulence);
            let mut curl = [zero; 2];
            let mut dir = [one, zero];
            if self.curl {
                let scale = set(self.noise_scale);
                let offset = set(self.seed_offset);
                let mut qx = add(_mm256_div_ps(x, scale), offset);
                let mut qy = add(_mm256_div_ps(y, scale), offset);
                qx = add(qx, set(self.anim_time * 0.015));
                let mut sum = [zero; 2];
                for o in &self.octaves {
                    let freq = set(o.freq);
                    let g = o.gradient(mul(qx, freq), mul(qy, freq));
                    let (gx, gy) = (mul(g[0], freq), mul(g[1], freq));
                    for (sum, a) in sum.iter_mut().zip([o.ax, o.ay]) {
                        let v = add(mul(gx, set(a[0])), mul(gy, set(a[1])));
                        *sum = add(*sum, mul(set(o.amp), v));
                    }
                    (qx, qy) = (
                        add(mul(set(0.8), qx), mul(set(0.6), qy)),
                        add(mul(set(-0.6), qx), mul(set(0.8), qy)),
                    );
                }
                curl = [sum[1], _mm256_xor_ps(sum[0], set(-0.0))];
                dir = unit(curl, dir);
            }
            let rest = sub(one, turb);
            let raw = [0, 1].map(|i| add(mul(normal[i], rest), mul(dir[i], turb)));
            (normal, unit(raw, [zero; 2]), curl[0])
        }

        /// The dispersion sweep, as pixel pairs `(i, i + 4)`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn sweep<const OPAQUE: bool>(&self, base: [__m256; 2], chroma: [__m256; 2]) -> [__m256; 4] {
            let (w, h) = (self.w, self.h);
            let zero = _mm256_setzero_ps();
            let one = set(1.0);
            let ends = [set((w - 1) as f32), set((h - 1) as f32)];
            let mut sum = [zero; 4];
            for (weights, far) in &self.taps {
                // SAFETY: four values.
                let weights = unsafe { _mm256_broadcast_ps(&*weights.as_ptr().cast()) };
                let far = set(*far);
                let mut x = add(base[0], mul(chroma[0], far));
                let mut y = add(base[1], mul(chroma[1], far));
                let inside = |v: __m256, end: __m256| {
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_GE_OQ>(v, zero),
                        _mm256_cmp_ps::<_CMP_LT_OQ>(v, end),
                    )
                };
                let inside = _mm256_and_ps(inside(x, ends[0]), inside(y, ends[1]));
                // Usually all lie before the last row and column, and
                // `reflect` would return them as they are.
                let easy = _mm256_movemask_ps(inside) == 0xff;
                if !easy {
                    (x, y) = (reflect(x, w), reflect(y, h));
                }
                let (x0, y0) = (_mm256_floor_ps(x), _mm256_floor_ps(y));
                let (fx, fy) = (sub(x, x0), sub(y, y0));
                let (f, g) = (per_pixel(fx), per_pixel(sub(one, fx)));
                let (v, u) = (per_pixel(fy), per_pixel(sub(one, fy)));
                let (x0, y0) = (_mm256_cvttps_epi32(x0), _mm256_cvttps_epi32(y0));
                let at = |x: __m256i, y: __m256i| {
                    lanes(_mm256_add_epi32(
                        _mm256_mullo_epi32(y, _mm256_set1_epi32(w as i32)),
                        x,
                    ))
                };
                let p = self.premul.as_ptr();
                let mut tap = |i: usize, [a, b, c, d]: [__m256; 4]| {
                    let top = add(mul(a, g[i]), mul(b, f[i]));
                    let bottom = add(mul(c, g[i]), mul(d, f[i]));
                    let mut rgb = add(mul(top, u[i]), mul(bottom, v[i]));
                    if !OPAQUE {
                        let a = clamp(_mm256_shuffle_ps::<0xff>(rgb, rgb));
                        rgb = if_above(a, 0.0, _mm256_div_ps(rgb, a));
                    }
                    sum[i] = add(sum[i], mul(rgb, weights));
                };
                if easy {
                    let at = at(x0, y0);
                    for i in 0..4 {
                        let (j, k) = (at[i] as usize, at[i + 4] as usize);
                        // SAFETY: neither is in the last row or column.
                        let two = |o: usize| unsafe { pair(p.add(j + o), p.add(k + o)) };
                        tap(i, [two(0), two(1), two(w), two(w + 1)]);
                    }
                } else {
                    let within = |v: __m256i, n: usize| {
                        let v = _mm256_max_epi32(v, _mm256_setzero_si256());
                        _mm256_min_epi32(v, _mm256_set1_epi32(n as i32 - 1))
                    };
                    let next = |v: __m256i| _mm256_add_epi32(v, _mm256_set1_epi32(1));
                    let (x1, y1) = (within(next(x0), w), within(next(y0), h));
                    let (x0, y0) = (within(x0, w), within(y0, h));
                    let at = [at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1)];
                    for i in 0..4 {
                        // SAFETY: `within` keeps them inside.
                        tap(
                            i,
                            at.map(|at| unsafe {
                                pair(p.add(at[i] as usize), p.add(at[i + 4] as usize))
                            }),
                        );
                    }
                }
            }
            sum
        }

        /// Output row `y` from its row of the blurred field.
        #[target_feature(enable = "avx2")]
        fn row<const OPAQUE: bool>(&self, y: usize, field: &[f32], out: &mut [[f32; 4]]) {
            let s = self.s;
            let (zero, one) = (_mm256_setzero_ps(), set(1.0));
            let steps = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
            let stride = self.w.next_multiple_of(8);
            assert!(field.len() >= stride * if OPAQUE { 3 } else { 4 });
            let src = &self.input[y * self.w..][..self.w];
            for (i, out) in out.chunks_mut(8).enumerate() {
                let x0 = 8 * i;
                // SAFETY: the lines of the field are `stride` long.
                let line =
                    |c: usize| unsafe { _mm256_loadu_ps(field.as_ptr().add(c * stride + x0)) };
                let mut grad = [line(0), line(1)];
                let mut mag = line(2);
                if !OPAQUE {
                    let a = line(3);
                    let over = |v| if_above(a, WEIGHT_EPSILON, _mm256_div_ps(v, a));
                    (grad, mag) = (grad.map(over), over(mag));
                }
                let m = _mm256_div_ps(sub(mag, set(self.cutoff)), set(0.05));
                // `pow(m, 1)` is `m`, without the sign of a zero.
                let mut m = add(clamp(m), zero);
                if self.inv_contrast != 1.0 {
                    m = in_f64(m, |v| x4::pow(v, self.inv_contrast as f64));
                }
                let edge = _mm256_cmp_ps::<_CMP_GT_OQ>(m, zero);
                let (px, py) = (add(set(x0 as f32), steps), set(y as f32));
                match s.output_mode {
                    OutputMode::Mask => write_pixels(to_pairs([m, m, m, one]), out),
                    OutputMode::Flow => {
                        let half = set(0.5);
                        let mut to = [half, half, zero, one];
                        if _mm256_movemask_ps(edge) != 0 {
                            let (_, flow, _) = self.flow(grad, mag, px, py);
                            for c in 0..2 {
                                let v = add(half, mul(mul(half, flow[c]), m));
                                to[c] = _mm256_blendv_ps(half, v, edge);
                            }
                            to[2] = _mm256_and_ps(m, edge);
                        }
                        write_pixels(to_pairs(to), out);
                    }
                    OutputMode::Composite => {
                        let mut last = [[0.0f32; 4]; 8];
                        let eight = if out.len() == 8 {
                            &src[x0..x0 + 8]
                        } else {
                            last[..out.len()].copy_from_slice(&src[x0..]);
                            &last[..]
                        };
                        let mut centre = [zero; 4];
                        for (i, c) in centre.iter_mut().enumerate() {
                            // SAFETY: eight pixels.
                            *c = unsafe { pair(&eight[i], &eight[i + 4]) };
                            if !OPAQUE {
                                *c = cleaned(*c);
                            }
                        }
                        let alpha = to_planes(centre)[3];
                        let shown = _mm256_cmp_ps::<_CMP_GT_OQ>(alpha, zero);
                        let on = _mm256_and_ps(edge, shown);
                        if _mm256_movemask_ps(on) != 0 {
                            let new = self.composite::<OPAQUE>(grad, mag, m, on, px, py, centre);
                            for ((c, n), on) in centre.iter_mut().zip(new).zip(per_pixel(on)) {
                                // The alpha stays.
                                let n = _mm256_blend_ps::<0x88>(clamp(n), *c);
                                *c = _mm256_blendv_ps(*c, n, on);
                            }
                        }
                        write_pixels(centre, out);
                    }
                }
            }
        }

        /// The displaced colour with its glint for the pixels `on`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn composite<const OPAQUE: bool>(
            &self,
            grad: [__m256; 2],
            mag: __m256,
            m: __m256,
            on: __m256,
            x: __m256,
            y: __m256,
            centre: [__m256; 4],
        ) -> [__m256; 4] {
            let s = self.s;
            let (normal, flow, curl_x) = self.flow(grad, mag, x, y);
            let mut rgb = centre;
            if !self.taps.is_empty() {
                let far = set(s.strength);
                // Pixels that are off sample the first one.
                let on = |v: __m256| _mm256_and_ps(v, on);
                let base = [
                    on(add(x, mul(mul(flow[0], far), m))),
                    on(add(y, mul(mul(flow[1], far), m))),
                ];
                let [cos, sin] = self.warp.map(|v| set(v));
                let far = mul(far, m);
                let chroma = [
                    on(mul(sub(mul(normal[0], cos), mul(normal[1], sin)), far)),
                    on(mul(add(mul(normal[0], sin), mul(normal[1], cos)), far)),
                ];
                rgb = self.sweep::<OPAQUE>(base, chroma);
            }
            if s.iridescence > EFFECT_EPSILON {
                let half = set(0.5);
                let [lx, ly] = self.light.map(|v| set(v));
                let ndotl = add(mul(normal[0], lx), mul(normal[1], ly));
                let spec = pow8(clamp(add(mul(ndotl, half), half)));
                let phase = add(mul(mag, set(10.0)), set(self.anim_time * 0.05));
                let phase = add(phase, mul(curl_x, set(0.6)));
                let k = mul(mul(spec, m), set(s.iridescence));
                let mut planes = to_planes(rgb);
                for (c, offset) in [0.0f64, 0.33, 0.67].into_iter().enumerate() {
                    // `iridescent_palette`.
                    let cos = in_f64(phase, |t| {
                        let turns = _mm256_add_pd(t, _mm256_set1_pd(offset));
                        x4::sin_cos(_mm256_mul_pd(_mm256_set1_pd(std::f64::consts::TAU), turns)).1
                    });
                    let pal = add(half, mul(half, cos));
                    planes[c] = add(planes[c], mul(pal, k));
                }
                rgb = to_pairs(planes);
            }
            rgb
        }
    }

    /// [`clean_image`] of two pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn cleaned(p: __m256) -> __m256 {
        let abs = _mm256_andnot_ps(set(-0.0), p);
        let p = _mm256_and_ps(p, _mm256_cmp_ps::<_CMP_LT_OQ>(abs, set(f32::INFINITY)));
        _mm256_blend_ps::<0x88>(p, clamp(p))
    }

    /// Whether all pixels are opaque with finite colour, and whether the
    /// colours are moderate: no sum of them can overflow.
    #[target_feature(enable = "avx2")]
    fn inspect(px: &[[f32; 4]]) -> (bool, bool) {
        let (mut simple, mut tame) = (true, true);
        for p in px {
            let top = p[0].abs().max(p[1].abs()).max(p[2].abs());
            let finite = (p[0].abs() < f32::INFINITY)
                & (p[1].abs() < f32::INFINITY)
                & (p[2].abs() < f32::INFINITY);
            simple &= (p[3] == 1.0) & finite;
            tame &= !finite | (top <= 1e15);
        }
        (simple, tame)
    }

    /// The frame, or `None` if it has to be left to the scalar version.
    pub fn render(s: &Settings, input: &Image, workers: usize) -> Option<Image> {
        let (w, h) = (input.width, input.height);
        if !ae_detmath::x4::available() || w.max(h) > 1 << 20 || w * h > 1 << 28 {
            return None;
        }
        let src = &input.pixels[..];
        let (veiled, wild) = (AtomicBool::new(false), AtomicBool::new(false));
        let rows = h.div_ceil(16);
        par_map(rows, workers, |i| {
            let from = i * 16 * w;
            // SAFETY: AVX2 is present.
            let (simple, tame) = unsafe { inspect(&src[from..(from + 16 * w).min(w * h)]) };
            veiled.fetch_or(!simple, Ordering::Relaxed);
            wild.fetch_or(!tame, Ordering::Relaxed);
        });
        if wild.into_inner() {
            return None;
        }
        let pixels = if veiled.into_inner() {
            // SAFETY: AVX2 is present and every pixel is written.
            let premul = unsafe {
                new_rows(w * h, w, 16, workers, |y0, rows| {
                    premultiply(&src[y0 * w..], rows);
                })
            };
            frame::<false>(s, src, &premul, w, h, workers)
        } else {
            // Premultiplied by 1, the frame is itself.
            frame::<true>(s, src, src, w, h, workers)
        };
        Some(Image::new(w, h, pixels))
    }

    /// The cleaned pixels times their alpha.
    #[target_feature(enable = "avx2")]
    fn premultiply(src: &[[f32; 4]], out: &mut [[f32; 4]]) {
        for (o, p) in out.iter_mut().zip(src) {
            // SAFETY: a pixel each.
            unsafe {
                let p = cleaned(_mm256_castps128_ps256(_mm_loadu_ps(p.as_ptr())));
                let p = _mm256_castps256_ps128(p);
                let a = _mm_shuffle_ps::<0xff>(p, p);
                _mm_storeu_ps(o.as_mut_ptr(), _mm_blend_ps::<8>(_mm_mul_ps(p, a), p));
            }
        }
    }

    fn frame<const OPAQUE: bool>(
        s: &Settings,
        input: &[[f32; 4]],
        premul: &[[f32; 4]],
        w: usize,
        h: usize,
        workers: usize,
    ) -> Vec<[f32; 4]> {
        let stride = w.next_multiple_of(8);
        let lines = if OPAQUE { 3 } else { 4 };
        let row_len = lines * stride;
        let edges = Edges::new(premul, w, h, s.detection_scale);
        // A block of rows computes the lumas above it again.
        let block = 64.max(8 * s.detection_scale.ceil() as usize);
        // SAFETY: AVX2 is present and every value is written.
        let mut field = unsafe {
            new_rows(h * row_len, row_len, block, workers, |y0, rows| {
                edges.rows::<OPAQUE>(y0, rows, stride);
            })
        };
        let r = (s.radius.max(0.0) as f64 / 3.0f64.sqrt()).round() as usize;
        if r > 0 {
            blur(&mut field, w, h, lines, r, workers);
        }

        let curl = s.turbulence > EFFECT_EPSILON
            || (s.output_mode == OutputMode::Composite && s.iridescence > EFFECT_EPSILON);
        let wanted = curl && s.output_mode != OutputMode::Mask;
        let turn = |deg: f32| {
            let (sin, cos) = ae_detmath::sin_cos(ae_detmath::to_radians(deg as f64));
            [cos as f32, sin as f32]
        };
        let mut taps = Vec::new();
        if s.dispersion > EFFECT_EPSILON && s.strength > 0.0 {
            let dispersion = s.dispersion.clamp(0.0, MAX_DISPERSION);
            for tap in spectral_table(s.dispersion_steps, s.sampling_quality.is_fast()) {
                let t = (0.5 + 0.5 * tap[3]).clamp(0.0, 1.0);
                let signed_warp = (1.0 - t) * (-s.warp_blue) + t * s.warp_red;
                taps.push((tap, dispersion * signed_warp));
            }
        }
        let scene = Scene {
            s,
            input,
            premul,
            w,
            h,
            curl,
            noise_scale: s.noise_scale.max(1.0),
            seed_offset: s.seed as f32 * 17.0,
            anim_time: s.anim_time(),
            octaves: if wanted {
                octaves(s, w, h, workers)
            } else {
                vec![]
            },
            cutoff: s.threshold / 255.0 * 0.12,
            inv_contrast: 1.0 / s.contrast.max(0.01),
            warp: turn(s.warp_rotation_deg),
            light: turn(s.light_angle_deg),
            taps,
        };
        // SAFETY: AVX2 is present and every pixel is written.
        unsafe {
            new_rows(w * h, w, 8, workers, |y0, rows| {
                let n = rows.len() / w;
                let from = &field[y0 * row_len..][..n * row_len];
                let mut blurred = Vec::new();
                let from = if r > 0 {
                    blurred.resize(n * row_len, 0.0f32);
                    let to = blurred.as_mut_ptr();
                    box_h(from.as_ptr(), to, n, row_len, lines, w, r, &mut Vec::new());
                    &blurred[..]
                } else {
                    from
                };
                for (dy, row) in rows.chunks_exact_mut(w).enumerate() {
                    scene.row::<OPAQUE>(y0 + dy, &from[dy * row_len..][..row_len], row);
                }
            })
        }
    }
}

/// Render the whole layer with an explicit worker budget
/// (tests use this to prove the output does not depend on it).
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    if s.is_identity() {
        return clean_image(input, workers);
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = avx2::render(&s, input, workers) {
        return out;
    }
    render_scalar(&s, input, workers)
}

/// [`render_with_workers`] without vector instructions, for the machines
/// (and extreme values) the vector version leaves out, and its reference.
fn render_scalar(s: &Settings, input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    let clean = clean_image(input, workers);
    // Edge field, blurred; recover the average gradient and
    // magnitude by dividing out the blurred alpha weight.
    let mut field = edge_field(&clean, s.detection_scale, workers);
    blur_field(&mut field, w, h, s.radius, workers);
    let n = w * h;
    // Per pixel: (grad.x, grad.y, mag, mask).
    let cutoff = s.threshold / 255.0 * 0.12;
    let inv_contrast = 1.0 / s.contrast.max(0.01);
    let mut gm = vec![[0.0f32; 4]; n];
    par_rows(&mut gm, w, 16, workers, |y0, chunk| {
        for (o, f) in chunk.iter_mut().zip(&field[y0 * w..]) {
            let (mut grad, mut mag) = ([0.0f32; 2], 0.0f32);
            if f[3] > WEIGHT_EPSILON {
                grad = [f[0] / f[3], f[1] / f[3]];
                mag = f[2] / f[3];
            }
            let m = ((mag - cutoff) / 0.05).clamp(0.0, 1.0);
            let mask = ae_detmath::pow(m as f64, inv_contrast as f64) as f32;
            *o = [grad[0], grad[1], mag, mask];
        }
    });
    drop(field);

    let table = spectral_table(s.dispersion_steps, s.sampling_quality.is_fast());
    let anim_time = s.anim_time();
    let (sin_r, cos_r) = ae_detmath::sin_cos(ae_detmath::to_radians(s.warp_rotation_deg as f64));
    let (warp_cos, warp_sin) = (cos_r as f32, sin_r as f32);
    let (sin_l, cos_l) = ae_detmath::sin_cos(ae_detmath::to_radians(s.light_angle_deg as f64));
    let light = [cos_l as f32, sin_l as f32];
    let dispersion = s.dispersion.clamp(0.0, MAX_DISPERSION);
    let sweep = s.dispersion > EFFECT_EPSILON && s.strength > 0.0;
    let px = &clean.pixels;

    let mut out = vec![[0.0f32; 4]; n];
    par_rows(&mut out, w, 4, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, cell) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let centre = px[i];
                let [gx, gy, mag_i, m] = gm[i];
                *cell = match s.output_mode {
                    OutputMode::Mask => [m, m, m, 1.0],
                    OutputMode::Flow => {
                        if m <= 0.0 {
                            [0.5, 0.5, 0.0, 1.0]
                        } else {
                            let (_, flow, _) = flow_at(s, [gx, gy], mag_i, x, y, anim_time);
                            [0.5 + 0.5 * flow[0] * m, 0.5 + 0.5 * flow[1] * m, m, 1.0]
                        }
                    }
                    OutputMode::Composite => {
                        if m <= 0.0 || centre[3] <= 0.0 {
                            centre
                        } else {
                            let (normal, flow, curl) = flow_at(s, [gx, gy], mag_i, x, y, anim_time);
                            let disp = [flow[0] * s.strength * m, flow[1] * s.strength * m];
                            let base = [x as f32 + disp[0], y as f32 + disp[1]];
                            let mut rgb = if !sweep {
                                [centre[0], centre[1], centre[2]]
                            } else {
                                let chroma_dir = [
                                    normal[0] * warp_cos - normal[1] * warp_sin,
                                    normal[0] * warp_sin + normal[1] * warp_cos,
                                ];
                                let chroma = [
                                    chroma_dir[0] * (s.strength * m),
                                    chroma_dir[1] * (s.strength * m),
                                ];
                                let mut sum = [0.0f32; 3];
                                for tap in &table {
                                    let t = (0.5 + 0.5 * tap[3]).clamp(0.0, 1.0);
                                    let signed_warp = (1.0 - t) * (-s.warp_blue) + t * s.warp_red;
                                    let pos = [
                                        base[0] + chroma[0] * (dispersion * signed_warp),
                                        base[1] + chroma[1] * (dispersion * signed_warp),
                                    ];
                                    let tap_rgb = unpremul_rgb(sample_premul_reflect(
                                        px, w, h, pos[0], pos[1],
                                    ));
                                    sum[0] += tap_rgb[0] * tap[0];
                                    sum[1] += tap_rgb[1] * tap[1];
                                    sum[2] += tap_rgb[2] * tap[2];
                                }
                                sum
                            };
                            if s.iridescence > EFFECT_EPSILON {
                                let ndotl = ((normal[0] * light[0] + normal[1] * light[1]) * 0.5
                                    + 0.5)
                                    .clamp(0.0, 1.0);
                                let spec = ae_detmath::pow(ndotl as f64, 8.0) as f32;
                                let phase = mag_i * 10.0 + anim_time * 0.05 + curl[0] * 0.6;
                                let pal = iridescent_palette(phase);
                                let k = spec * m * s.iridescence;
                                rgb = [
                                    rgb[0] + pal[0] * k,
                                    rgb[1] + pal[1] * k,
                                    rgb[2] + pal[2] * k,
                                ];
                            }
                            [
                                rgb[0].clamp(0.0, 1.0),
                                rgb[1].clamp(0.0, 1.0),
                                rgb[2].clamp(0.0, 1.0),
                                centre[3],
                            ]
                        }
                    }
                };
            }
        }
    });
    Image::new(w, h, out)
}

/// Render the whole layer.
pub fn render(settings: Settings, input: &Image) -> Image {
    // Per-pixel compute dominates (the spectral sweep), so every
    // hardware thread helps; the output is worker-count independent.
    let workers = workers_for(
        input.pixels.len(),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    )
    .max(
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(32),
    );
    let workers = if input.pixels.len() < DEFAULT_MIN_ELEMENTS {
        1
    } else {
        workers
    };
    render_with_workers(settings, input, workers)
}

/// Render only `region` (in layer coordinates). The effect
/// reads the whole layer, so this renders it fully and crops;
/// the result is bit-identical to the same pixels of the full
/// render.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every f32 from 0 to a little over 1, or each 9973rd.
    #[cfg(target_arch = "x86_64")]
    fn roots_match(stride: usize) {
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2")]
        unsafe fn check(first: u32) {
            let all: [f32; 8] = std::array::from_fn(|i| f32::from_bits(first + i as u32));
            let v = _mm256_loadu_ps(all.as_ptr());
            let pow = |v: __m256, y: f64| {
                let half =
                    |v: __m128| _mm256_cvtpd_ps(ae_detmath::x4::avx2::pow(_mm256_cvtps_pd(v), y));
                let hi = half(_mm256_extractf128_ps::<1>(v));
                _mm256_set_m128(hi, half(_mm256_castps256_ps128(v)))
            };
            let z = _mm256_div_ps(
                _mm256_add_ps(v, _mm256_set1_ps(0.055)),
                _mm256_set1_ps(1.055),
            );
            let line = _mm256_div_ps(v, _mm256_set1_ps(12.92));
            let low = _mm256_cmp_ps::<_CMP_LE_OQ>(v, _mm256_set1_ps(0.04045));
            let decoded = _mm256_blendv_ps(pow(z, 2.4), line, low);
            for (name, got, want) in [
                ("cbrt", avx2::cbrt(v), pow(v, 1.0 / 3.0)),
                ("decode", avx2::decode(v), decoded),
                ("pow8", avx2::pow8(v), pow(v, 8.0)),
            ] {
                let same = _mm256_cmpeq_epi32(_mm256_castps_si256(got), _mm256_castps_si256(want));
                assert_eq!(_mm256_movemask_epi8(same), -1, "{name} from {:?}", all[0]);
            }
        }

        if !ae_detmath::x4::available() {
            return;
        }
        let last = 1.01f32.to_bits() / 8;
        ae_plugin_kit::parallel::for_each_row_range(last as usize / stride, 16, |range| {
            for i in range {
                // SAFETY: AVX2 is present.
                unsafe { check((i * stride * 8) as u32) };
            }
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_powers_round_like_detmath() {
        roots_match(9973);
    }

    /// The proof for the margins of `rounded_pow`: all arguments.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "about a minute"]
    fn fast_powers_round_like_detmath_for_every_argument() {
        roots_match(1);
    }

    /// The vector version gives the bits of the scalar one.
    #[test]
    fn vector_render_matches_scalar() {
        let noise = |x: usize, y: usize, c: usize| {
            ((x * 73 + y * 179 + c * 283 + x * y * 7) % 256) as f32 / 255.0
        };
        for (w, h) in [(1, 1), (2, 1), (7, 5), (45, 37)] {
            for opaque in [true, false] {
                let pixels = (0..w * h)
                    .map(|i| {
                        let (x, y) = (i % w, i / w);
                        let a = noise(y, x, 3);
                        let a = if a < 0.3 { 0.0 } else { a };
                        let a = if opaque { 1.0 } else { a };
                        [noise(x, y, 0), noise(x, y, 1), noise(x, y, 2), a]
                    })
                    .collect();
                let img = Image::new(w, h, pixels);
                for (i, detection_scale) in [0.0, 0.5, 1.0, 1.5, 1.3, 32.0].into_iter().enumerate()
                {
                    let s = Settings {
                        detection_scale,
                        threshold: 5.0,
                        radius: [3.0, 0.0, 100.0][i % 3],
                        contrast: [1.0, 2.0][i % 2],
                        noise_scale: [220.0, 8.0][i % 2],
                        turbulence_detail: 8,
                        seed: [0, 4096][i / 3],
                        ..Settings::default()
                    };
                    for output_mode in [OutputMode::Composite, OutputMode::Flow, OutputMode::Mask] {
                        let s = Settings { output_mode, ..s }.sanitized();
                        let got = render_with_workers(s, &img, 2);
                        let want = render_scalar(&s, &img, 2);
                        for (i, (g, w)) in got.pixels.iter().zip(&want.pixels).enumerate() {
                            assert_eq!(g.map(f32::to_bits), w.map(f32::to_bits), "{s:?} {i}");
                        }
                    }
                }
            }
        }
    }

    fn settings() -> Settings {
        Settings::default()
    }

    /// A hard vertical step: dark gray left, light gray right.
    fn step_image(w: usize, h: usize) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for _y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 { 0.25 } else { 0.75 };
                pixels.push([v, v, v, 1.0]);
            }
        }
        Image::new(w, h, pixels)
    }

    /// A colourful image with a hard edge and varied alpha.
    fn varied_image(w: usize, h: usize) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let a = [0.0, 0.25, 0.5, 1.0][(x + y) % 4];
                pixels.push([
                    x as f32 / w as f32,
                    if x < w / 2 { 0.9 } else { 0.1 },
                    y as f32 / h as f32,
                    a,
                ]);
            }
        }
        Image::new(w, h, pixels)
    }

    #[test]
    fn defaults_are_the_originals() {
        let d = Settings::default();
        assert_eq!(d.detection_scale, 1.5);
        assert_eq!(d.threshold, 40.0);
        assert_eq!(d.contrast, 1.0);
        assert_eq!(d.radius, 48.0);
        assert_eq!(d.strength, 46.0);
        assert_eq!(d.turbulence, 0.6);
        assert_eq!(d.turbulence_detail, 4);
        assert_eq!(d.noise_scale, 220.0);
        assert_eq!(d.flow_speed, 1.0);
        assert_eq!(d.dispersion, 0.35);
        assert_eq!(d.dispersion_steps, 16);
        assert_eq!(d.warp_red, 0.5);
        assert_eq!(d.warp_blue, 1.0);
        assert_eq!(d.warp_rotation_deg, 0.0);
        assert_eq!(d.iridescence, 0.55);
        assert_eq!(d.light_angle_deg, 55.0);
        assert_eq!(d.seed, 0);
        assert_eq!(d.phase, 0);
        assert_eq!(d.output_mode, OutputMode::Composite);
        assert_eq!(d.sampling_quality, SamplingQuality::Standard);
        assert_eq!(d.frame, 0);
        assert_eq!(
            OutputMode::LABELS,
            ["Composite", "Flow Direction", "Strength Mask"]
        );
        assert_eq!(SamplingQuality::LABELS, ["Standard", "Fast"]);
        assert_eq!(OutputMode::from_popup(2), OutputMode::Flow);
        assert_eq!(OutputMode::from_popup(3), OutputMode::Mask);
        assert_eq!(OutputMode::from_popup(99), OutputMode::Composite);
        assert_eq!(SamplingQuality::from_popup(2), SamplingQuality::Fast);
        assert_eq!(SamplingQuality::from_popup(0), SamplingQuality::Standard);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            detection_scale: f32::NAN,
            threshold: 999.0,
            contrast: 0.0,
            radius: -3.0,
            strength: f32::INFINITY,
            turbulence: 4.0,
            turbulence_detail: 0,
            noise_scale: 1.0,
            flow_speed: -1.0,
            dispersion: 999.0,
            dispersion_steps: 1000,
            warp_red: -99.0,
            warp_blue: f32::NEG_INFINITY,
            warp_rotation_deg: 720.0,
            iridescence: -0.5,
            light_angle_deg: f32::NAN,
            seed: 99999,
            phase: -99999,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.detection_scale, 1.5);
        assert_eq!(s.threshold, 255.0);
        assert_eq!(s.contrast, MIN_CONTRAST);
        assert_eq!(s.radius, 0.0);
        assert_eq!(s.strength, 46.0);
        assert_eq!(s.turbulence, 1.0);
        assert_eq!(s.turbulence_detail, 1);
        assert_eq!(s.noise_scale, MIN_NOISE_SCALE);
        assert_eq!(s.flow_speed, 0.0);
        assert_eq!(s.dispersion, MAX_DISPERSION);
        assert_eq!(s.dispersion_steps, 128);
        assert_eq!(s.warp_red, -8.0);
        assert_eq!(s.warp_blue, 1.0);
        assert_eq!(s.warp_rotation_deg, 180.0);
        assert_eq!(s.iridescence, 0.0);
        assert_eq!(s.light_angle_deg, 55.0);
        assert_eq!(s.seed, 4096);
        assert_eq!(s.phase, -10000);
    }

    #[test]
    fn anim_time_is_frame_times_speed_plus_phase() {
        let s = Settings {
            frame: 30,
            flow_speed: 0.5,
            phase: -4,
            ..Settings::default()
        };
        assert_eq!(s.anim_time(), 11.0);
    }

    #[test]
    fn identity_bypass_returns_the_sanitized_input() {
        // Dispersion 0 and no glint: the C# graph bypass. RGB
        // at alpha 0 and HDR values pass through; NaN becomes 0.
        let mut img = varied_image(24, 16);
        img.pixels[0] = [f32::NAN, 2.0, -1.0, 0.0];
        let s = Settings {
            dispersion: 0.0,
            iridescence: 0.0,
            ..settings()
        };
        assert!(s.sanitized().is_identity());
        let out = render(s, &img);
        let mut expected = img.pixels.clone();
        expected[0] = [0.0, 2.0, -1.0, 0.0];
        assert_eq!(out.pixels, expected);
    }

    #[test]
    fn no_displacement_is_identity_through_the_pipeline() {
        // Strength 0 is the host bypass too (the C# side checks
        // Strength <= 0), on any image.
        let img = varied_image(24, 16);
        let s = Settings {
            strength: 0.0,
            iridescence: 0.0,
            ..settings()
        };
        assert!(s.sanitized().is_identity());
        assert_eq!(render(s, &img).pixels, img.pixels);
        // Through the pipeline itself (no bypass): a flat image
        // has no edges, so the mask is zero everywhere and every
        // pixel returns its centre even with dispersion on.
        let flat = Image::new(24, 16, vec![[0.3, 0.6, 0.45, 0.8]; 24 * 16]);
        let s = Settings {
            iridescence: 0.0,
            ..settings()
        };
        assert!(!s.sanitized().is_identity());
        assert_eq!(render(s, &flat).pixels, flat.pixels);
    }

    #[test]
    fn flat_images_are_unchanged_at_defaults() {
        for fill in [[0.3, 0.5, 0.7, 1.0], [0.8, 0.2, 0.4, 0.6]] {
            let img = Image::new(32, 24, vec![fill; 32 * 24]);
            assert_eq!(render(settings(), &img).pixels, img.pixels);
        }
    }

    #[test]
    fn mask_mode_shows_the_mask() {
        let flat = Image::new(16, 16, vec![[0.4, 0.4, 0.4, 1.0]; 16 * 16]);
        let s = Settings {
            output_mode: OutputMode::Mask,
            ..settings()
        };
        let out = render(s, &flat);
        assert!(out.pixels.iter().all(|&p| p == [0.0, 0.0, 0.0, 1.0]));

        let img = step_image(96, 48);
        let s = Settings {
            output_mode: OutputMode::Mask,
            radius: 4.0,
            ..settings()
        };
        let out = render(s, &img);
        let mid = 24 * 96;
        assert_eq!(out.pixels[mid][0], 0.0, "far left has no edge");
        assert_eq!(out.pixels[mid + 95][0], 0.0, "far right has no edge");
        assert!(
            out.pixels[mid + 48][0] > 0.5,
            "the step itself is masked: {}",
            out.pixels[mid + 48][0]
        );
        assert!(out.pixels.iter().all(|p| p[3] == 1.0));
    }

    #[test]
    fn flow_mode_is_neutral_without_edges() {
        let flat = Image::new(16, 16, vec![[0.4, 0.6, 0.2, 1.0]; 16 * 16]);
        let s = Settings {
            output_mode: OutputMode::Flow,
            ..settings()
        };
        let out = render(s, &flat);
        assert!(out.pixels.iter().all(|&p| p == [0.5, 0.5, 0.0, 1.0]));
    }

    #[test]
    fn frame_is_deterministic_and_drives_the_animation() {
        // A radius suited to the small test image (at the
        // default 48 the blurred magnitude of a lone step
        // dilutes below the cutoff — the reference does the
        // same; defaults are tuned for full-size frames).
        let base_settings = Settings {
            radius: 8.0,
            ..settings()
        };
        let img = step_image(96, 64);
        let at = |frame: i64, extra: Settings| Settings { frame, ..extra };
        let base = render(at(0, base_settings), &img);
        assert_eq!(render(at(0, base_settings), &img).pixels, base.pixels);
        // One frame later the swirl and the glint have moved.
        assert_ne!(render(at(1, base_settings), &img).pixels, base.pixels);
        // Flow Speed 0 freezes time completely.
        let frozen = Settings {
            flow_speed: 0.0,
            ..base_settings
        };
        assert_eq!(
            render(at(7, frozen), &img).pixels,
            render(at(0, frozen), &img).pixels
        );
        // Phase is frame-equivalent: phase 3 at frame 0 is
        // frame 3 at phase 0.
        let phased = Settings {
            phase: 3,
            ..base_settings
        };
        assert_eq!(
            render(at(0, phased), &img).pixels,
            render(at(3, base_settings), &img).pixels
        );
        // With no turbulence and no glint the frame never
        // enters the picture at all.
        let still = Settings {
            turbulence: 0.0,
            iridescence: 0.0,
            ..base_settings
        };
        assert_eq!(
            render(at(9, still), &img).pixels,
            render(at(0, still), &img).pixels
        );
    }

    #[test]
    fn alpha_is_preserved_in_composite() {
        let img = varied_image(40, 30);
        let out = render(settings(), &img);
        for (o, i) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(o[3], i[3]);
        }
    }

    #[test]
    fn partial_render_equals_full_render() {
        let img = varied_image(48, 36);
        let s = settings();
        let full = render(s, &img);
        let region = Region {
            x: 7,
            y: 5,
            width: 24,
            height: 19,
        };
        let part = render_region(s, &img, region);
        assert_eq!((part.width, part.height), (24, 19));
        for y in 0..part.height {
            for x in 0..part.width {
                assert_eq!(
                    part.pixels[y * part.width + x],
                    full.pixels[(region.y + y) * img.width + region.x + x]
                );
            }
        }
    }

    #[test]
    fn same_for_every_worker_count() {
        let img = varied_image(80, 50);
        let s = settings();
        let one = render_with_workers(s, &img, 1);
        let many = render_with_workers(s, &img, 4);
        assert_eq!(one.pixels, many.pixels);
        assert_eq!(render(s, &img).pixels, one.pixels);
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let mut img = varied_image(24, 16);
        img.pixels[3] = [f32::NAN, f32::INFINITY, 5.0, 1.0];
        img.pixels[7] = [-2.0, 0.5, f32::NEG_INFINITY, 0.5];
        img.pixels[11] = [0.2, 0.4, 0.6, f32::NAN];
        let out = render(settings(), &img);
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "non-finite output {p:?}");
            assert!((0.0..=1.0).contains(&p[3]));
        }
    }

    #[test]
    fn detection_scale_zero_finds_no_edges_and_maxima_stay_finite() {
        let img = step_image(240, 120);
        let out = render(
            Settings {
                detection_scale: 0.0,
                ..settings()
            },
            &img,
        );
        assert_eq!(out, img);
        let s = Settings {
            strength: MAX_STRENGTH,
            flow_speed: MAX_FLOW_SPEED,
            dispersion: MAX_DISPERSION,
            dispersion_steps: MAX_STEPS,
            frame: 7,
            ..settings()
        };
        assert!(render(s, &varied_image(48, 32))
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = varied_image(1920, 1080);
        for s in [
            settings(),
            Settings {
                strength: MAX_STRENGTH,
                dispersion: MAX_DISPERSION,
                dispersion_steps: MAX_STEPS,
                ..settings()
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!(
                "ZZ strength {} disp {} steps {} {:.0}ms",
                s.strength,
                s.dispersion,
                s.dispersion_steps,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    }

    #[test]
    fn edges_move_and_flats_do_not() {
        let img = step_image(240, 120);
        let s = Settings {
            radius: 12.0,
            ..settings()
        };
        let out = render(s, &img);
        // Far from the step the mask is zero: bit-exact input.
        for &(x, y) in &[
            (4usize, 4usize),
            (4, 115),
            (235, 4),
            (235, 115),
            (30, 60),
            (209, 60),
        ] {
            assert_eq!(
                out.pixels[y * 240 + x],
                img.pixels[y * 240 + x],
                "at ({x}, {y})"
            );
        }
        // At the step the pixels are displaced: the row's
        // midpoint neighbourhood differs from the input.
        let row = 60 * 240;
        assert!((110..130).any(|x| out.pixels[row + x] != img.pixels[row + x]));
    }

    #[test]
    fn dispersion_frings_a_gray_step() {
        // No turbulence, no glint: pure normal flow + sweep.
        // A gray step must pick up colour separation.
        let img = step_image(96, 48);
        let s = Settings {
            turbulence: 0.0,
            iridescence: 0.0,
            radius: 4.0,
            strength: 60.0,
            dispersion: 1.0,
            ..settings()
        };
        let out = render(s, &img);
        let fringed = out
            .pixels
            .iter()
            .any(|p| (p[0] - p[2]).abs() > 0.02 && p[3] == 1.0);
        assert!(fringed, "expected an R/B split near the step");
    }

    #[test]
    fn seed_changes_the_pattern() {
        let img = step_image(64, 48);
        let base = Settings {
            radius: 8.0,
            ..settings()
        };
        let a = render(base, &img);
        let b = render(Settings { seed: 5, ..base }, &img);
        assert_ne!(a.pixels, b.pixels);
    }

    #[test]
    fn reflect_coord_folds() {
        assert_eq!(reflect_coord(0.0, 100), 0.0);
        assert_eq!(reflect_coord(-0.5, 100), 0.5);
        assert_eq!(reflect_coord(99.5, 100), 98.5);
        assert_eq!(reflect_coord(100.0, 100), 98.0);
        assert_eq!(reflect_coord(-100.0, 100), 98.0);
        assert_eq!(reflect_coord(123.0, 1), 0.0);
    }

    #[test]
    fn hash_is_in_range_and_deterministic() {
        for i in -20..20 {
            for j in -20..20 {
                let v = hash2(i as f32, j as f32);
                assert!((0.0..1.0).contains(&v), "hash {v} out of range");
                assert_eq!(v, hash2(i as f32, j as f32));
            }
        }
        assert_ne!(hash2(3.0, 4.0), hash2(4.0, 3.0));
    }

    #[test]
    fn analytic_gradient_matches_finite_differences() {
        // The upstream's structural test: the closed-form fBm
        // gradient is the gradient of the fBm. The probe step
        // scales with the finest octave's frequency (its cells
        // are 1/freq wide; a fixed step would straddle several
        // cells at 8 octaves and measure nothing).
        for &(octaves, eps, tol) in &[
            (1u32, 0.002f32, 0.002f32),
            (4, 0.00024, 0.003),
            (8, 0.0000142, 0.02),
        ] {
            let mut worst = 0.0f32;
            for &(x, y) in &[(0.3f32, 0.7f32), (2.25, -1.5), (-3.75, 4.125), (10.5, 8.25)] {
                let g = fbm_gradient(x, y, octaves);
                let dx =
                    (fbm_value(x + eps, y, octaves) - fbm_value(x - eps, y, octaves)) / (2.0 * eps);
                let dy =
                    (fbm_value(x, y + eps, octaves) - fbm_value(x, y - eps, octaves)) / (2.0 * eps);
                worst = worst.max((g[0] - dx).abs()).max((g[1] - dy).abs());
            }
            assert!(worst < tol, "octaves {octaves}: gradient mismatch {worst}");
        }
    }

    #[test]
    fn curl_field_is_divergence_free() {
        // div(curl) = d2f/dydx - d2f/dxdy = 0 up to f32 noise.
        let eps = 0.002f32;
        for &(x, y) in &[(0.4f32, 1.2f32), (3.3, -2.2), (-5.5, 0.75)] {
            let dcx_dx =
                (curl_noise(x + eps, y, 4)[0] - curl_noise(x - eps, y, 4)[0]) / (2.0 * eps);
            let dcy_dy =
                (curl_noise(x, y + eps, 4)[1] - curl_noise(x, y - eps, 4)[1]) / (2.0 * eps);
            assert!(
                (dcx_dx + dcy_dy).abs() < 0.02,
                "divergence {} at ({x}, {y})",
                dcx_dx + dcy_dy
            );
        }
    }

    #[test]
    fn octave_count_changes_the_field() {
        assert_ne!(fbm_gradient(1.25, 2.5, 1), fbm_gradient(1.25, 2.5, 4));
    }

    #[test]
    fn spectral_tables_keep_mass_and_moments() {
        for &steps in &[3u32, 5, 16, 33, 128] {
            let table = spectral_table(steps, false);
            assert_eq!(table.len(), steps as usize);
            assert_eq!(table[0][3], -1.0);
            assert_eq!(table[table.len() - 1][3], 1.0);
            for c in 0..3 {
                let sum: f32 = table.iter().map(|t| t[c]).sum();
                assert!(
                    (sum - 1.0).abs() < 1e-5,
                    "steps {steps} channel {c} sum {sum}"
                );
            }
            let fast = spectral_table(steps, true);
            assert!(fast.len() <= 8);
            for c in 0..3 {
                let sum: f32 = fast.iter().map(|t| t[c]).sum();
                let moment: f32 = fast.iter().map(|t| t[c] * t[3]).sum();
                let want: f32 = table.iter().map(|t| t[c] * t[3]).sum();
                assert!(
                    (sum - 1.0).abs() < 1e-5,
                    "fast steps {steps} channel {c} sum {sum}"
                );
                assert!(
                    (moment - want).abs() < 1e-4,
                    "fast steps {steps} channel {c} moment {moment} vs {want}"
                );
            }
        }
    }

    #[test]
    fn spectral_peaks_run_blue_green_red() {
        let t0 = spectrum_weight(0.0, 16);
        assert!(t0[2] > t0[1] && t0[1] > t0[0], "blue end: {t0:?}");
        let tm = spectrum_weight(0.5, 16);
        assert!(tm[1] > tm[0] && tm[1] > tm[2], "middle: {tm:?}");
        let t1 = spectrum_weight(1.0, 16);
        assert!(t1[0] > t1[1] && t1[1] > t1[2], "red end: {t1:?}");
    }
}
