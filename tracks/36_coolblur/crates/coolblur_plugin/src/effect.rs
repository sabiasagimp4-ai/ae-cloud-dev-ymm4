//! CoolBlur — spectral-dispersion lens blur, host independent.
//!
//! A port of the author's own `cool_blur` (C++ After Effects
//! plug-in; core `CoolBlur_Core.h` + `CoolBlur_FFT.h`), with the
//! bokeh emphasis that only exists in the YMM4 port (`Sa_coolblur`,
//! HLSL `Gather.hlsl`) folded in. R, G and B are blurred at three
//! different radii (inner / mid / outer taps, mixed per channel
//! through the selectable dispersion colours), so an in-focus area
//! stays clean while defocused areas fringe like a real lens. The
//! focus (blur amount 0..1) comes from a linear band, a radial
//! disc, a depth layer, or is uniform.
//!
//! Pipeline, exactly as the original:
//!   1. straight input -> premultiplied; with Linear Light on,
//!      un-premultiply, sRGB -> linear, re-premultiply (the
//!      original's `ReadWorld`).
//!   2. focus map from the mode (depth = Rec. 709 luma of the
//!      premultiplied depth layer, resampled by normalized
//!      coordinates when the sizes differ).
//!   3. highlight pivot-power boost (gamma = 1 + boost * 4),
//!      then the blur engine, then the inverse boost. Un-blurred
//!      pixels are mathematically restored.
//!   4. the engine is chosen by the effective radius
//!      (`max_radius * (1 + |dispersion|)`): below 8 px the exact /
//!      Vogel disc gather, at or above it the FFT layer engine
//!      (log-spaced radius bins, per-pixel hat interpolation).
//!   5. bokeh emphasis (YMM4 only in the original): a highlight
//!      layer — per-pixel highlight isolation blurred at the mid
//!      radius — is screen-composited over the result. At 0 the
//!      render is the AE original's, bit for bit in structure.
//!   6. inverse Linear Light, un-premultiply.
//!
//! Determinism: no randomness anywhere (the original's explicit
//! spec). Every transcendental goes through `ae_detmath` (f64),
//! so the native preview and the .aex agree bit for bit and the
//! result does not depend on the worker count: rows / columns /
//! pixels are partitioned, never accumulated across threads.
//!
//! FFT sharing: the transforms are `ae_l0::fft::Fft` — the
//! deterministic FFT the L0 track already ships — driven by a
//! small 2-D r2c-style engine here (the analogue of the original's
//! `CoolBlur_FFT.h` around pocketfft). `ae_l0::RealFft2` itself
//! does not fit: it is f64, exposes only whole-plane filtering by
//! a real even multiplier, and re-transforms the plane on every
//! call, while this engine must hold the four channel spectra
//! once and reuse them across ~10–20 radius bins. The 1-D plan is
//! the shared part; the layer engine stays with the track, as in
//! the original's layout.

#[path = "gather.rs"]
mod gather;
#[path = "layer_fft.rs"]
mod layer_fft;
#[path = "pointwise.rs"]
mod pointwise;
use gather::{gather_row, Field, Shape, TapCache, ZeroSat};
use layer_fft::{
    par_for, Buffer, Job, Padded, Quadrant, Rfft2, Sample, SyncPtr, Wanted, CHUNK, ROWS,
};
use pointwise::{Decoder, Encoder, SharpTable, Tap};

use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::{finite_or_zero, sanitize, Image};
use ae_plugin_kit::parallel::{new_rows, par_map, par_rows, workers_for, DEFAULT_MIN_ELEMENTS};
use ae_plugin_kit::simd::with_avx2;

/// Worker cap of a render. The kit's default (8) leaves two thirds of
/// a 24-thread desktop CPU idle on this whole-frame effect, and YMM4
/// renders one frame at a time; every parallel pass here claims items
/// dynamically (balanced over hybrid P/E cores), so under AE Multi-Frame
/// Rendering the extra threads only time-share the cores MFR already uses.
const MAX_WORKERS: usize = 32;

// ---------------------------------------------------------------------
// Deterministic transcendentals (ae_detmath, f64 — the repo rule that
// a native preview matches the .aex bit for bit).
// ---------------------------------------------------------------------

fn pow_det(x: f32, y: f32) -> f32 {
    ae_detmath::pow(x as f64, y as f64) as f32
}

fn exp_det(x: f32) -> f32 {
    ae_detmath::exp(x as f64) as f32
}

fn sin_cos_det(x: f32) -> (f32, f32) {
    let (s, c) = ae_detmath::sin_cos(x as f64);
    (s as f32, c as f32)
}

// ---------------------------------------------------------------------
// Small helpers, transcribed from CoolBlur_Core.h.
// ---------------------------------------------------------------------

fn clampf(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn clampi(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn clamp01(v: f32) -> f32 {
    clampf(v, 0.0, 1.0)
}

/// Rec. 709 luma (the original's `luma709`).
fn luma709(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// sRGB -> linear (IEC 61966-2-1), the original's pair: valid for
/// negative and HDR inputs too (the power branch only ever sees
/// positive arguments). The kit's `imaging` pair clips negatives
/// in the inverse; this local pair is the original's, unclipped,
/// so the round trip is the identity on every value.
fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        pow_det((v + 0.055) / 1.055, 2.4)
    }
}

fn linear_to_srgb(l: f32) -> f32 {
    if l <= 0.0031308 {
        12.92 * l
    } else {
        1.055 * pow_det(l, 1.0 / 2.4) - 0.055
    }
}

/// Planes of `w`-wide rows that `f(y, rows)` writes completely, in parallel.
///
/// # Safety
/// `f` must write every element it is given and read none before that.
unsafe fn new_planes<const N: usize>(
    w: usize,
    h: usize,
    workers: usize,
    f: impl Fn(usize, [&mut [f32]; N]) + Sync,
) -> [Vec<f32>; N] {
    let mut planes: [Vec<f32>; N] = std::array::from_fn(|_| Vec::with_capacity(w * h));
    let p = planes.each_mut().map(|v| SyncPtr(v.as_mut_ptr()));
    for_rows(h, workers, |y| {
        // SAFETY: row y of every plane belongs to this call only.
        f(y, p.map(|p| unsafe { p.slice(y * w, w) }))
    });
    planes.iter_mut().for_each(|v| v.set_len(w * h));
    planes
}

/// `f(y)` for every row, in parallel.
fn for_rows(h: usize, workers: usize, f: impl Fn(usize) + Sync) {
    par_for(
        h.div_ceil(ROWS_PER_ITEM),
        workers,
        || (),
        |_, item| {
            let y = item * ROWS_PER_ITEM;
            (y..(y + ROWS_PER_ITEM).min(h)).for_each(&f);
        },
    );
}

/// Rows per parallel item of the per-pixel passes.
const ROWS_PER_ITEM: usize = 8;

/// Pixels of a row that are looked up in the [`SharpTable`] together.
const PIECE: usize = 64;

// ---------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------

/// Focus Mode popup (1-based, the original's order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusMode {
    Linear = 1,
    Radial,
    DepthMap,
    Uniform,
}

impl FocusMode {
    pub const LABELS: [&str; 4] = ["Linear", "Radial", "Depth Map", "Uniform"];
    pub const DEFAULT: Self = Self::Linear;

    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::Radial,
            3 => Self::DepthMap,
            4 => Self::Uniform,
            _ => Self::Linear,
        }
    }
}

/// Quality popup: the FFT bin ratio (and the Vogel count of the
/// bokeh-emphasis highlight gather, as on the original's GPU path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Fast = 1,
    Balanced,
    High,
}

impl Quality {
    pub const LABELS: [&str; 3] = ["Fast", "Balanced", "High"];
    pub const DEFAULT: Self = Self::Balanced;

    pub fn from_popup(v: i32) -> Self {
        match v {
            1 => Self::Fast,
            3 => Self::High,
            _ => Self::Balanced,
        }
    }

    /// FFT layer bin ratio: Fast 1.6 / Balanced 1.4 / High 1.25.
    pub fn bin_ratio(&self) -> f32 {
        match self {
            Self::Fast => 1.6,
            Self::Balanced => 1.4,
            Self::High => 1.25,
        }
    }

    /// Vogel sample count of the emphasis highlight gather.
    pub fn vogel_count(&self) -> usize {
        match self {
            Self::Fast => 128,
            Self::Balanced => 256,
            Self::High => 512,
        }
    }
}

pub const MIN_FOCUS_WIDTH: f32 = 0.0;
pub const MAX_FOCUS_WIDTH: f32 = 4000.0;
pub const MIN_FEATHER: f32 = 0.0;
pub const MAX_FEATHER: f32 = 2000.0;
pub const MIN_MAX_RADIUS: f32 = 0.0;
pub const MAX_MAX_RADIUS: f32 = 400.0;

/// The slider's range end for Max Radius (larger values can be typed in).
pub const SLIDER_MAX_MAX_RADIUS: f32 = 100.0;
pub const MIN_BOKEH_EDGE: f32 = -100.0;
pub const MAX_BOKEH_EDGE: f32 = 100.0;
pub const MIN_HI_BOOST: f32 = 0.0;
pub const MAX_HI_BOOST: f32 = 100.0;
pub const MIN_HI_THRESH: f32 = 0.05;
pub const MAX_HI_THRESH: f32 = 1.0;
pub const MIN_BOKEH_EMPHASIS: f32 = 0.0;
pub const MAX_BOKEH_EMPHASIS: f32 = 200.0;
/// Dispersion slider: valid -1000..1000, slider range -200..200,
/// internally x0.003 (so 333 == dispersion 1.0, the inner tap
/// fully sharp).
pub const MIN_DISPERSION: f32 = -1000.0;
pub const MAX_DISPERSION: f32 = 1000.0;
pub const SLIDER_MIN_DISPERSION: f32 = -200.0;
pub const SLIDER_MAX_DISPERSION: f32 = 200.0;
pub const DISPERSION_SCALE: f32 = 0.003;
pub const MIN_ANAMORPHIC: f32 = 0.5;
pub const MAX_ANAMORPHIC: f32 = 2.0;

/// Effect settings, post-conversion (the plug-in's `settings()`
/// and the preview's `parse_settings` produce exactly this):
/// percentages already divided, dispersion already scaled,
/// distances already in rendered (buffer) pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub focus_mode: FocusMode,
    /// Focus centre, layer pixels (the point parameter's value).
    pub focus_center: (f32, f32),
    /// Linear: band width / Radial: sharp disc radius, px.
    pub focus_width: f32,
    pub feather: f32,
    /// Linear band angle, degrees (AE angle parameter).
    pub angle_deg: f32,
    pub invert: bool,
    pub focus_distance: f32,
    pub focus_range: f32,
    pub depth_feather: f32,
    pub max_radius: f32,
    /// -1..1 (the -100..100 slider / 100).
    pub bokeh_edge: f32,
    /// 0..1 (the 0..100 slider / 100).
    pub hi_boost: f32,
    /// Boost pivot luminance, 0.05..1.
    pub hi_thresh: f32,
    /// 0..2 (the YMM4 0..200 % slider / 100). 0 = off.
    pub bokeh_emphasis: f32,
    /// Effective dispersion (slider x 0.003), -3..3.
    pub dispersion: f32,
    pub anamorphic: f32,
    pub show_map: bool,
    pub quality: Quality,
    /// Dispersion colours, inner / mid / outer, 0..1 per channel.
    pub disperse_colors: [[f32; 3]; 3],
    pub edge_repeat: bool,
    pub linear_light: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            focus_mode: FocusMode::DEFAULT,
            focus_center: (0.0, 0.0),
            focus_width: 200.0,
            feather: 300.0,
            angle_deg: 0.0,
            invert: false,
            focus_distance: 0.5,
            focus_range: 0.1,
            depth_feather: 0.2,
            max_radius: 20.0,
            bokeh_edge: 0.0,
            hi_boost: 0.30,
            hi_thresh: 0.8,
            bokeh_emphasis: 0.0,
            dispersion: 25.0 * DISPERSION_SCALE,
            anamorphic: 1.0,
            show_map: false,
            quality: Quality::DEFAULT,
            disperse_colors: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            edge_repeat: true,
            linear_light: true,
        }
    }
}

/// Per-frame values derived from `Settings` once (the original
/// computes them inside its core calls; hoisting them changes no
/// value).
#[derive(Clone, Copy)]
struct Resolved {
    /// Linear: half band width / Radial: radius (the original's
    /// `zone_px`: linear halves the width parameter).
    zone_px: f32,
    angle_sin: f32,
    angle_cos: f32,
    /// sqrt(clamp(anamorphic, 0.25, 4)) — the gather/FFT axis split.
    srt: f32,
    bin_ratio: f32,
}

impl Resolved {
    fn from(s: &Settings) -> Self {
        let theta = ae_detmath::to_radians(s.angle_deg as f64);
        let (sin, cos) = ae_detmath::sin_cos(theta);
        Self {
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
}

/// The blur engines' shared parameter block (the original's
/// `BlurParams`, minus the focus fields): one for the main render,
/// a derived one (no boost, no dispersion, identity colours) for
/// the bokeh-emphasis highlight layer.
#[derive(Clone, Copy)]
struct Core {
    max_radius: f32,
    bokeh_edge: f32,
    dispersion: f32,
    srt: f32,
    edge_repeat: bool,
    bin_ratio: f32,
    gamma: f32,
    pivot: f32,
    boosted: bool,
    wnorm: [[f32; 3]; 3],
}

impl Core {
    fn from_settings(s: &Settings, r: &Resolved) -> Self {
        let gamma = boost_gamma(clampf(s.hi_boost, 0.0, 1.0));
        Self {
            max_radius: s.max_radius,
            bokeh_edge: s.bokeh_edge,
            dispersion: s.dispersion,
            srt: r.srt,
            edge_repeat: s.edge_repeat,
            bin_ratio: r.bin_ratio,
            gamma,
            pivot: s.hi_thresh.max(0.05),
            boosted: gamma > 1.0001,
            wnorm: compute_wnorm(&s.disperse_colors),
        }
    }

    fn boost(&self) -> Option<Boost> {
        self.boosted.then_some(Boost {
            gamma: self.gamma,
            pivot: self.pivot,
        })
    }

    /// The inner, mid and outer tap.
    fn taps(&self) -> [Tap; 3] {
        let d = self.dispersion;
        [Some(1.0 - d), None, Some(1.0 + d)].map(|scale| Tap {
            max: self.max_radius,
            scale,
        })
    }

    /// The highlight layer's core: a plain disc blur of the
    /// (already boosted, already isolated) highlight image at the
    /// mid radius — no boost of its own, no dispersion split,
    /// identity tap colours.
    fn highlight(&self) -> Self {
        Self {
            dispersion: 0.0,
            gamma: 1.0,
            boosted: false,
            wnorm: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ..*self
        }
    }
}

// ---------------------------------------------------------------------
// Focus maps (CoolBlur_Core.h): blur amount 0 (sharp) .. 1 (max).
// ---------------------------------------------------------------------

/// Linear band through (cx, cy); the axis runs along the angle
/// (0 = horizontal band).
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

fn focus_depth(
    d: f32,
    focus_distance: f32,
    focus_range: f32,
    depth_feather: f32,
    invert: bool,
) -> f32 {
    let f = if depth_feather > 1e-6 {
        depth_feather
    } else {
        1e-6
    };
    let amt = clampf(
        ((d - focus_distance).abs() - focus_range * 0.5) / f,
        0.0,
        1.0,
    );
    if invert {
        1.0 - amt
    } else {
        amt
    }
}

/// The per-pixel blur amount over the input buffer, and its maximum. `center`
/// is the focus centre in buffer coordinates (layer value minus the
/// buffer's origin). Depth mode without a depth map is all-sharp,
/// the original's unset-layer behaviour.
fn build_focus_map(
    s: &Settings,
    r: &Resolved,
    w: usize,
    h: usize,
    (cx, cy): (f32, f32),
    depth: Option<&[f32]>,
    workers: usize,
) -> (Vec<f32>, f32) {
    let row = |y: usize, row: &mut [f32]| {
        // Below 2^15 pixels: the narrow counter converts eight at a time.
        let xs = (0..w as i32).map(|x| x as f32 + 0.5);
        let fy = y as f32 + 0.5;
        let (zone, feather, invert) = (r.zone_px, s.feather, s.invert);
        match s.focus_mode {
            FocusMode::Linear => {
                let (sin, cos) = (r.angle_sin, r.angle_cos);
                for (o, x) in row.iter_mut().zip(xs) {
                    *o = focus_linear(x, fy, cx, cy, zone, feather, sin, cos, invert);
                }
            }
            FocusMode::Radial => {
                for (o, x) in row.iter_mut().zip(xs) {
                    *o = focus_radial(x, fy, cx, cy, zone, feather, invert);
                }
            }
            FocusMode::Uniform => row.fill(if invert { 0.0 } else { 1.0 }),
            FocusMode::DepthMap => match depth {
                None => row.fill(0.0),
                Some(d) => {
                    for (o, &d) in row.iter_mut().zip(&d[y * w..]) {
                        let (at, range) = (s.focus_distance, s.focus_range);
                        *o = focus_depth(d, at, range, s.depth_feather, invert);
                    }
                }
            },
        }
        // Eight running maxima, so that it vectorises.
        let mut top = [0.0f32; 8];
        for v in row.chunks(8) {
            for (t, &v) in top.iter_mut().zip(v) {
                *t = if v > *t { v } else { *t };
            }
        }
        top.iter().fold(0.0f32, |m, &v| m.max(v))
    };
    let top = std::sync::Mutex::new(0.0f32);
    // SAFETY: `row` writes the whole row.
    let [amount] = unsafe {
        new_planes(w, h, workers, |y, [out]| {
            let v = with_avx2(|| row(y, out));
            let mut top = top.lock().unwrap_or_else(|e| e.into_inner());
            *top = top.max(v);
        })
    };
    let top = top.into_inner().unwrap_or_else(|e| e.into_inner());
    (amount, top)
}

// ---------------------------------------------------------------------
// Highlight boost: pivot-pow, exactly invertible on un-blurred
// pixels (CoolBlur_Core.h).
// ---------------------------------------------------------------------

fn boost_gamma(boost01: f32) -> f32 {
    1.0 + boost01 * 4.0
}

fn apply_boost(v: f32, gamma: f32, pivot: f32) -> f32 {
    pivot * pow_det(v.max(0.0) / pivot, gamma)
}

/// The highlight boost of a render.
#[derive(Clone, Copy)]
struct Boost {
    gamma: f32,
    pivot: f32,
}

impl Boost {
    fn apply(&self, v: f32) -> f32 {
        apply_boost(v, self.gamma, self.pivot)
    }
}

fn unapply_boost(v: f32, gamma: f32, pivot: f32) -> f32 {
    pivot * pow_det(v.max(0.0) / pivot, 1.0 / gamma)
}

// ---------------------------------------------------------------------
// Dispersion colour weights (CoolBlur_Core.h compute_wnorm).
// ---------------------------------------------------------------------

/// Normalised tap-colour weights: `wnorm[k][c]` is tap k's share
/// of output channel c. Negative weights clamp to 0; an all-zero
/// colour set falls back to the identity RGB mapping; a channel
/// no tap feeds stays zero (the channel renders black, as in the
/// original).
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

// ---------------------------------------------------------------------
// Edge weight shaping, shared by the gather and the FFT kernel
// (CoolBlur_Core.h edge_weight): -1 soft .. 0 flat .. +1 ring.
// rn is the normalized radius, rn2 its square.
// ---------------------------------------------------------------------

fn edge_weight(edge: f32, rn: f32, rn2: f32) -> f32 {
    if edge >= 0.0 {
        1.0 - edge + edge * (0.15 + 0.85 * rn * rn2)
    } else {
        1.0 + edge - edge * exp_det(-rn2 * 2.0)
    }
}

// ---------------------------------------------------------------------
// Vogel (golden-angle) disc sample patterns (CoolBlur_Core.h).
// A fixed-count deterministic point set on the unit disc, zero-
// meaned (centroid subtracted) so the kernel stays symmetric and
// never shifts the image; rn / rn2 keep the pre-centering radius
// (the weight-shape coordinate).
// ---------------------------------------------------------------------

#[derive(Clone, Copy)]
struct VogelSample {
    u: f32,
    v: f32,
    rn: f32,
    rn2: f32,
}

fn vogel_pattern(n: usize) -> Vec<VogelSample> {
    let golden = 2.399_963_2_f32; // golden angle, rad
    let mut s: Vec<VogelSample> = Vec::with_capacity(n);
    let (mut mu, mut mv) = (0.0f32, 0.0f32);
    for i in 0..n {
        let rn = ((i as f32 + 0.5) / n as f32).sqrt();
        let th = i as f32 * golden;
        let (sin, cos) = sin_cos_det(th);
        s.push(VogelSample {
            u: rn * cos,
            v: rn * sin,
            rn,
            rn2: 0.0,
        });
        mu += s[i].u;
        mv += s[i].v;
    }
    mu /= n as f32;
    mv /= n as f32;
    for smp in &mut s {
        smp.u -= mu;
        smp.v -= mv;
        smp.rn2 = smp.rn * smp.rn;
    }
    s
}

/// One Vogel sample with its (pixel-independent) edge weight.
#[derive(Clone, Copy)]
struct WeightedSample {
    u: f32,
    v: f32,
    wgt: f32,
}

/// The four tiers the original precomputes (64 / 128 / 256 / 512),
/// with the edge weights of the render's Bokeh Edge folded in: the
/// weight of a Vogel sample does not depend on the pixel, so it is
/// computed once per render. Samples with a non-positive weight are
/// dropped (the original's `continue`), and `wsum` is the weight sum
/// in sample order — the same additions the original repeats per
/// pixel, so the same bits.
struct Patterns {
    tiers: [Vec<WeightedSample>; 4],
    wsum: [f32; 4],
}

impl Patterns {
    fn new(edge: f32) -> Self {
        let tier = |n: usize| -> (Vec<WeightedSample>, f32) {
            let mut wsum = 0.0f32;
            let s = vogel_pattern(n)
                .into_iter()
                .filter_map(|smp| {
                    let wgt = edge_weight(edge, smp.rn, smp.rn2);
                    if wgt <= 0.0 {
                        return None;
                    }
                    wsum += wgt;
                    Some(WeightedSample {
                        u: smp.u,
                        v: smp.v,
                        wgt,
                    })
                })
                .collect();
            (s, wsum)
        };
        let (t0, s0) = tier(64);
        let (t1, s1) = tier(128);
        let (t2, s2) = tier(256);
        let (t3, s3) = tier(512);
        Self {
            tiers: [t0, t1, t2, t3],
            wsum: [s0, s1, s2, s3],
        }
    }

    /// The smallest tier holding at least `n` samples (the
    /// original's `vogel_pattern` selection).
    fn get(&self, n: usize) -> (&[WeightedSample], f32) {
        let i = if n <= 64 {
            0
        } else if n <= 128 {
            1
        } else if n <= 256 {
            2
        } else {
            3
        };
        (&self.tiers[i], self.wsum[i])
    }
}

// ---------------------------------------------------------------------
// The blur dispatch (CoolBlur_Core.h spectral_blur): the FFT layer
// engine at effective radius >= 8, the gather below it.
// ---------------------------------------------------------------------

/// Effective radius that selects the engine.
fn effective_radius(core: &Core) -> f32 {
    core.max_radius * (1.0 + core.dispersion.abs())
}

/// The gather engine: per-pixel three-tap gather of the planes `src` (boosted
/// colour, plain alpha). Each tap gathers all the channels it feeds in one
/// pass; the per-channel mix (taps ascending) is the original's. Pixels with
/// no blur amount may get anything. Without `want_alpha` the alpha is left
/// out; `zeros` enables the zero-footprint early-out.
#[allow(clippy::too_many_arguments)]
fn gather_blur(
    src: [&[f32]; 4],
    amount: &[f32],
    (w, h): (usize, usize),
    core: &Core,
    patterns: &Patterns,
    samples: Option<usize>,
    want_alpha: bool,
    zeros: Option<&ZeroSat>,
    workers: usize,
) -> [Vec<f32>; 4] {
    let taps = core.taps();
    let widest = (0..3).map(|k| taps[k].radius(1.0)).fold(0.0, f32::max);
    let reach = (widest / core.srt, widest * core.srt);
    let field = Field::new(src, (w, h), core.edge_repeat, reach, workers);
    let shape = Shape {
        srt: core.srt,
        edge: core.bokeh_edge,
        patterns,
        samples,
    };
    // An opaque picture stays opaque: every disc sums its weights once more,
    // and divides by that sum.
    let opaque = want_alpha && core.edge_repeat && src[3].iter().all(|&a| a == 1.0);
    let want_alpha = want_alpha && !opaque;
    // Without dispersion the three taps are one.
    let groups: &[&[usize]] = if core.dispersion == 0.0 {
        &[&[1, 0, 2]]
    } else {
        &[&[0], &[1], &[2]]
    };
    let feeds = |k: usize, c: usize| {
        if c == 3 {
            k == 1 && want_alpha
        } else {
            core.wnorm[k][c] != 0.0
        }
    };
    let channels: Vec<Vec<usize>> = groups
        .iter()
        .map(|g| (0..4).filter(|&c| g.iter().any(|&k| feeds(k, c))).collect())
        .collect();
    struct Rows {
        radius: Vec<f32>,
        gathered: [[Vec<f32>; 4]; 3],
        caches: [TapCache; 3],
    }
    let rows = || Rows {
        radius: vec![0.0; w],
        gathered: std::array::from_fn(|_| std::array::from_fn(|_| vec![0.0; w])),
        caches: Default::default(),
    };
    let row = |s: &mut Rows, y: usize, out: [&mut [f32]; 4]| {
        let amount = &amount[y * w..(y + 1) * w];
        if amount.iter().all(|&a| a <= 0.0) {
            out.into_iter().for_each(|o| o.fill(0.0));
            return;
        }
        for (i, group) in groups.iter().enumerate() {
            let tap = taps[group[0]];
            for (r, &a) in s.radius.iter_mut().zip(amount) {
                *r = if a > 0.0 { tap.radius(a) } else { -1.0 };
            }
            let (cache, to) = (&mut s.caches[i], &mut s.gathered[i]);
            gather_row(&field, y, &s.radius, &shape, &channels[i], zeros, cache, to);
        }
        with_avx2(|| {
            for (c, out) in out.into_iter().enumerate() {
                out.fill(if c == 3 && opaque { 1.0 } else { 0.0 });
                for k in (0..3).filter(|&k| feeds(k, c)) {
                    let g = &s.gathered[if groups.len() == 1 { 0 } else { k }][c];
                    if c == 3 {
                        out.copy_from_slice(g);
                        continue;
                    }
                    let wgt = core.wnorm[k][c];
                    out.iter_mut().zip(g).for_each(|(o, &g)| *o += wgt * g);
                }
            }
        });
    };
    let mut out: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(w * h));
    let p = out.each_mut().map(|v| SyncPtr(v.as_mut_ptr()));
    par_for(h.div_ceil(ROWS_PER_ITEM), workers, rows, |s, item| {
        for y in item * ROWS_PER_ITEM..((item + 1) * ROWS_PER_ITEM).min(h) {
            // SAFETY: row y belongs to this item only.
            row(s, y, p.map(|p| unsafe { p.slice(y * w, w) }));
        }
    });
    // SAFETY: `row` writes every channel of the row.
    out.iter_mut().for_each(|v| unsafe { v.set_len(w * h) });
    out
}

// ---------------------------------------------------------------------
// FFT layer engine (CoolBlur_FFT.h): radii are quantised into
// log-spaced bins; the whole image is convolved once per bin; each
// pixel hat-interpolates between the two bins bracketing its own
// radius, per tap. Bin 0 is the identity.
// ---------------------------------------------------------------------

/// Smallest N >= n that factors as 2^a * 3^b * 5^c (the original's
/// `fft_good_size`, transcribed; a test pins it against a brute-
/// force search).
fn fft_good_size(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut best = 1usize;
    while best < n {
        best *= 2;
    }
    let mut a = 1usize;
    while a <= best {
        let mut b = a;
        while b <= best {
            let mut c = b;
            while c <= best {
                if c >= n && c < best {
                    best = c;
                }
                if c > best || c / 5 > best {
                    break;
                }
                c *= 5;
            }
            if b > best || b / 3 > best {
                break;
            }
            b *= 3;
        }
        if a > best || a / 2 > best {
            break;
        }
        a *= 2;
    }
    best
}

/// Bin edge radii: bins[0] = 0, bins[1] = 1, then geometric by
/// `bin_ratio`, the last bin exactly `r_top` (the original's
/// `compute_bins`, including its close-bin merge rules).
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

/// One quadrant of the elliptic disc kernel of radii (rx, ry), with
/// the same edge weight + AA rim as the gather, normalised over the
/// whole disc: `quad[dy][dx]` for dy in 0..=iry, dx in 0..=irx (the
/// disc is even in x and in y — the weight depends on rn only).
/// `None` for a degenerate kernel (the caller treats it as the
/// identity). The normalisation reproduces the original
/// `build_kernel`: an f64 sum over the full disc in raster order,
/// then one f32 multiply by its reciprocal.
struct DiscKernel {
    irx: usize,
    iry: usize,
    quad: Vec<Vec<f32>>,
}

fn disc_kernel(rx0: f32, ry0: f32, edge: f32) -> Option<DiscKernel> {
    if rx0 < 0.5 && ry0 < 0.5 {
        return None;
    }
    let rx = rx0.max(0.5);
    let ry = ry0.max(0.5);
    let irx = rx.ceil() as i32;
    let iry = ry.ceil() as i32;
    let aa_scale = rx.min(ry);
    let weight = |dx: i32, dy: i32| -> f32 {
        let nx = dx as f32 / rx;
        let ny = dy as f32 / ry;
        let rn2 = nx * nx + ny * ny;
        if rn2 > 1.0 {
            return 0.0;
        }
        let rn = rn2.sqrt();
        let aa = clampf((1.0 - rn) * aa_scale, 0.0, 1.0);
        let wgt = edge_weight(edge, rn, rn2) * aa;
        if wgt <= 0.0 {
            0.0
        } else {
            wgt
        }
    };
    let mut quad: Vec<Vec<f32>> = (0..=iry)
        .map(|dy| (0..=irx).map(|dx| weight(dx, dy)).collect())
        .collect();
    let mut wsum = 0.0f64;
    for dy in -iry..=iry {
        for dx in -irx..=irx {
            let v = quad[dy.unsigned_abs() as usize][dx.unsigned_abs() as usize];
            if v > 0.0 {
                wsum += v as f64;
            }
        }
    }
    if wsum <= 0.0 {
        return None;
    }
    let inv = (1.0 / wsum) as f32;
    for row in quad.iter_mut() {
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    Some(DiscKernel {
        irx: irx as usize,
        iry: iry as usize,
        quad,
    })
}

impl DiscKernel {
    /// Summed-area table of the full (normalised) kernel, f64,
    /// `(2 iry + 2) x (2 irx + 2)`: `sat[i][j]` is the sum over
    /// dy < i - iry, dx < j - irx.
    fn sat(&self) -> Vec<f64> {
        let (nx, ny) = (2 * self.irx + 1, 2 * self.iry + 1);
        let sw = nx + 1;
        let mut s = vec![0.0f64; (ny + 1) * sw];
        for i in 0..ny {
            let dy = (i as i32 - self.iry as i32).unsigned_abs() as usize;
            let mut run = 0.0f64;
            for j in 0..nx {
                let dx = (j as i32 - self.irx as i32).unsigned_abs() as usize;
                run += self.quad[dy][dx] as f64;
                s[(i + 1) * sw + j + 1] = s[i * sw + j + 1] + run;
            }
        }
        s
    }

    /// `a0` times the share of the kernel that lies inside the frame, for the
    /// pixels of row `y`; `s` is [`Self::sat`].
    fn inside(&self, s: &[f64], a0: f32, y: usize, h: usize, row: &mut [f32]) {
        let sw = 2 * self.irx + 2;
        let (irx, iry) = (self.irx as i64, self.iry as i64);
        let (y, h, w) = (y as i64, h as i64, row.len() as i64);
        let i0 = ((-iry).max(-y) + iry) as usize;
        let i1 = (iry.min(h - 1 - y) + iry + 1) as usize;
        let at = |x: i64| {
            let j0 = ((-irx).max(-x) + irx) as usize;
            let j1 = (irx.min(w - 1 - x) + irx + 1) as usize;
            let cov = s[i1 * sw + j1] - s[i0 * sw + j1] - s[i1 * sw + j0] + s[i0 * sw + j0];
            (a0 as f64 * cov) as f32
        };
        // All pixels a kernel's width away from both sides see the same.
        let (left, right) = (irx.min(w), (w - irx).max(irx.min(w)));
        for x in (0..left).chain(right..w) {
            row[x as usize] = at(x);
        }
        if left < right {
            row[left as usize..right as usize].fill(at(left));
        }
    }
}

/// One tap's bin bracket (the original's linear search): interpolate
/// between bins[k] (weight 1 - t) and bins[k + 1] (weight t).
fn bracket(r: f32, bins: &[f32]) -> (usize, f32) {
    let kb = bins.len();
    if kb <= 1 || r <= 0.0 {
        return (0, 0.0);
    }
    if r >= bins[kb - 1] {
        return (kb - 2, 1.0);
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
    (lo, t)
}

/// Bin-usage bit (bins past 63 are always treated as used).
fn has_bin(mask: u64, k: usize) -> bool {
    k >= 64 || (mask >> k) & 1 == 1
}

fn bin_bit(k: usize) -> u64 {
    if k >= 64 {
        0
    } else {
        1u64 << k
    }
}

/// What the FFT engine wants to know about its input.
#[derive(Clone, Copy)]
struct Facts {
    /// The largest blur amount.
    top: f32,
    /// The alpha of every pixel, if it is one value.
    alpha: Option<f32>,
    /// No infinity (the boost can overflow) and no NaN.
    finite: bool,
    /// All colours within +-16.
    small: bool,
}

/// The layered FFT engine (the original's `fft_layered_blur`): batched real
/// 2-D transforms; kernel spectra built directly from the disc's taps; each
/// bin's inverse fused with the multiply, the crop and the accumulation;
/// only the rows (and bins) some pixel actually weights are transformed
/// back; a constant input alpha is blurred analytically. Replaces `planes`
/// (boosted colour, plain alpha) by their blur.
///
/// Precision policy of the layer transforms. An FFT convolution's
/// rounding noise is spread over the whole frame at about
/// `eps * max|value|` (f32: ~1e-7 of the brightest pixel). The
/// highlight boost's inverse `p (v / p)^(1 / gamma)` has an infinite
/// slope at 0, so with the boost on that noise floor turns into
/// visible lifts in the shadows (measured: up to 2.3 LSB at the
/// default boost on a dark synthetic frame, far more at boost 100) —
/// those frames transform in f64, the original's precision. Without
/// the boost the output map's steepest slope is the sRGB toe (12.92),
/// so f32 stays below 1e-4 for colour values up to 16 and is used.
fn fft_layered_blur(
    planes: &mut [Vec<f32>; 4],
    facts: Facts,
    amount: &[f32],
    size: (usize, usize),
    core: &Core,
    workers: usize,
) {
    if !core.boosted && facts.small {
        fft_layered_impl::<f32>(planes, facts, amount, size, core, workers)
    } else {
        fft_layered_impl::<f64>(planes, facts, amount, size, core, workers)
    }
}

fn fft_layered_impl<T: Sample>(
    planes: &mut [Vec<f32>; 4],
    facts: Facts,
    amount: &[f32],
    (w, h): (usize, usize),
    core: &Core,
    workers: usize,
) {
    let bin_ratio = if core.bin_ratio > 1.01 {
        core.bin_ratio
    } else {
        1.4
    };
    // Every tap's radius grows with the amount.
    let taps = core.taps();
    let r_top = taps.iter().map(|t| t.radius(facts.top)).fold(0.0, f32::max);
    let bins = compute_bins(r_top, bin_ratio);
    let kb = bins.len();
    let amount_row = |y: usize| &amount[y * w..(y + 1) * w];

    // (tap, weight) pairs per output channel; alpha is the mid tap
    // at weight 1, no colour decomposition.
    let tap_ids: [Vec<usize>; 4] = std::array::from_fn(|c| {
        if c == 3 {
            vec![1]
        } else {
            (0..3).filter(|&j| core.wnorm[j][c] != 0.0).collect()
        }
    });
    let chan_taps: [Vec<(Tap, f32)>; 4] = std::array::from_fn(|c| {
        let weight = |j: usize| if c == 3 { 1.0 } else { core.wnorm[j][c] };
        tap_ids[c].iter().map(|&j| (taps[j], weight(j))).collect()
    });

    // The bins carrying a non-zero hat weight in each chunk of each row, per
    // tap and per channel, and in each row per channel.
    let chunks = w.div_ceil(CHUNK);
    let tap_chunks: Vec<[u64; 3]> = {
        let used: [bool; 3] = std::array::from_fn(|j| tap_ids.iter().any(|t| t.contains(&j)));
        let mut all = vec![[0; 3]; h * chunks];
        par_rows(&mut all, chunks, ROWS_PER_ITEM, workers, |first, rows| {
            for (i, row) in rows.chunks_exact_mut(chunks).enumerate() {
                for (masks, amount) in row.iter_mut().zip(amount_row(first + i).chunks(CHUNK)) {
                    for j in (0..3).filter(|&j| used[j]) {
                        masks[j] = pointwise::used_bins(amount, taps[j], &bins);
                    }
                }
            }
        });
        all
    };
    let chan_chunks: [Vec<u64>; 4] = std::array::from_fn(|c| {
        let used = |masks: &[u64; 3]| tap_ids[c].iter().fold(0, |m, &j| m | masks[j]);
        tap_chunks.iter().map(used).collect()
    });
    let chan_rows: [Vec<u64>; 4] = std::array::from_fn(|c| {
        let row = |row: &[u64]| row.iter().fold(0, |m, &v| m | v);
        chan_chunks[c].chunks_exact(chunks).map(row).collect()
    });
    let chan_bins: [u64; 4] = std::array::from_fn(|c| chan_rows[c].iter().fold(0, |m, &v| m | v));
    let chan_needs = |c: usize, k: usize| !tap_ids[c].is_empty() && has_bin(chan_bins[c], k);

    // Alpha: a constant input alpha a0 needs no transform — with
    // Edge Repeat the blurred plane is a0 everywhere (the kernel is
    // normalised); with zero padding it is a0 times the kernel mass
    // inside the frame, a summed-area lookup.
    let flat_alpha = facts.alpha.filter(|_| core.edge_repeat);
    let fft_chan = |c: usize| c < 3 || facts.alpha.is_none();

    // Padded FFT size (worst-case elliptic padding), as the original.
    let pad = |r: f32| {
        if r_top > 0.0 {
            r.ceil() as usize + 1
        } else {
            0
        }
    };
    let (pad_x, pad_y) = (pad(r_top / core.srt), pad(r_top * core.srt));
    let px = fft_good_size(w + 2 * pad_x);
    let py = fft_good_size(h + 2 * pad_y);

    // Which bins are real kernels (a degenerate kernel is the
    // identity, as is bin 0).
    let kernels: Vec<Option<DiscKernel>> = par_map(kb, workers, |k| {
        if k == 0 || !(0..4).any(|c| chan_needs(c, k)) {
            return None;
        }
        let rk = bins[k];
        disc_kernel(rk / core.srt, rk * core.srt, core.bokeh_edge)
    });
    let transformed: [bool; 4] = std::array::from_fn(|c| {
        fft_chan(c) && (1..kb).any(|k| kernels[k].is_some() && chan_needs(c, k))
    });
    let fft = transformed
        .contains(&true)
        .then(|| Rfft2::<T>::new(px, py, facts.finite));

    // Forward-transform each channel once.
    let spectra: [_; 4] = std::array::from_fn(|c| {
        fft.as_ref().filter(|_| transformed[c]).map(|fft| {
            let src = Padded {
                plane: &planes[c],
                w,
                h,
                pad_x,
                pad_y,
                repeat: core.edge_repeat,
            };
            fft.forward(src, workers)
        })
    });

    // Accumulate the output channels bin by bin. Bin 0 is the picture itself:
    // its planes become the sums. A copy is only needed if a later bin's
    // kernel is degenerate.
    let identity_again = (1..kb).any(|k| kernels[k].is_none() && (0..4).any(|c| chan_needs(c, k)));
    let originals = identity_again.then(|| planes.clone());
    let sums = planes.each_mut().map(|p| SyncPtr::new(p));
    par_for(
        h.div_ceil(ROWS_PER_ITEM),
        workers,
        || vec![0.0f32; w],
        |sum, item| {
            for y in item * ROWS_PER_ITEM..((item + 1) * ROWS_PER_ITEM).min(h) {
                for c in 0..4 {
                    // SAFETY: row y of channel c belongs to this item.
                    let row = unsafe { sums[c].slice(y * w, w) };
                    if let (3, Some(a0)) = (c, flat_alpha) {
                        pointwise::accumulate_constant(row, a0, amount_row(y), &bins, taps[1]);
                        continue;
                    }
                    sum.fill(0.0);
                    if chan_needs(c, 0) && has_bin(chan_rows[c][y], 0) {
                        pointwise::accumulate(sum, row, amount_row(y), 0, &bins, &chan_taps[c]);
                    }
                    row.copy_from_slice(sum);
                }
            }
        },
    );
    let mut stores = [const { Buffer::<T>::EMPTY }; 4];
    if let Some(fft) = &fft {
        // For the largest layer; memory that is not used costs nothing.
        for c in (0..4).filter(|&c| transformed[c]) {
            stores[c].room(fft.columns_len(h));
        }
    }
    for k in 1..kb {
        let need: Vec<usize> = (0..4)
            .filter(|&c| chan_needs(c, k) && !(c == 3 && flat_alpha.is_some()))
            .collect();
        let kernel = kernels[k].as_ref();
        let add = |c: usize, y: usize, x: usize, layer: &[f32]| {
            let n = layer.len().min(w - x);
            // SAFETY: a row of a channel is only touched by one item at a
            // time.
            let sum = unsafe { sums[c].slice(y * w + x, n) };
            let amount = &amount_row(y)[x..x + n];
            pointwise::accumulate(sum, &layer[..n], amount, k, &bins, &chan_taps[c]);
        };
        // Channels whose layer needs no transform: identity bins (the source
        // plane), and the constant alpha.
        let direct = |c: usize| kernel.is_none() || !fft_chan(c);
        if need.iter().any(|&c| direct(c)) {
            let mass = kernel.map(|kd| (kd, kd.sat()));
            par_for(
                h.div_ceil(ROWS_PER_ITEM),
                workers,
                || vec![0.0f32; w],
                |row, item| {
                    for y in item * ROWS_PER_ITEM..((item + 1) * ROWS_PER_ITEM).min(h) {
                        for &c in need.iter().filter(|&&c| direct(c)) {
                            if !has_bin(chan_rows[c][y], k) {
                                continue;
                            }
                            match (&mass, &originals) {
                                (Some((kd, sat)), _) => {
                                    let a0 = facts.alpha.expect("else it is transformed");
                                    kd.inside(sat, a0, y, h, row);
                                    add(c, y, 0, row);
                                }
                                (None, Some(o)) => add(c, y, 0, &o[c][y * w..(y + 1) * w]),
                                (None, None) => unreachable!("copied above"),
                            }
                        }
                    }
                },
            );
        }
        // Transformed channels.
        let (Some(fft), Some(kd)) = (&fft, kernel) else {
            continue;
        };
        let channels: Vec<usize> = need.into_iter().filter(|&c| fft_chan(c)).collect();
        let wanted: Vec<Wanted> = channels
            .iter()
            .map(|&c| {
                let used = (0..h).filter(|&y| has_bin(chan_rows[c][y], k));
                fft.wanted(used.map(|y| y + pad_y).collect())
            })
            .collect();
        // The column pass writes every sample that the row pass reads.
        let jobs: Vec<Job<T>> = channels
            .iter()
            .zip(&wanted)
            .map(|(&c, wanted)| Job {
                spectrum: spectra[c].as_ref().expect("transformed above"),
                wanted,
                out: SyncPtr(stores[c].room(fft.columns_len(wanted.rows.len()))),
            })
            .collect();
        let quad = Quadrant::new(&kd.quad);
        par_for(
            fft.col_items(),
            workers,
            || fft.scratch(),
            |s, item| fft.filter_cols(&quad, item, &jobs, s),
        );
        let items: Vec<(usize, usize)> = (0..jobs.len())
            .flat_map(|j| (0..wanted[j].rows.len().div_ceil(ROWS)).map(move |i| (j, i)))
            .collect();
        par_for(
            items.len(),
            workers,
            || fft.scratch(),
            |s, item| {
                let (j, item) = items[item];
                let rows = &wanted[j].rows;
                // SAFETY: written by the column pass.
                let cols = unsafe { jobs[j].out.slice(0, fft.columns_len(rows.len())) };
                let c = channels[j];
                fft.inverse_rows(
                    cols,
                    rows.len(),
                    item,
                    (pad_x, w),
                    s,
                    |p, i| {
                        // A weight of 0 does show where the layer overflowed.
                        !facts.small || has_bin(chan_chunks[c][(rows[p] - pad_y) * chunks + i], k)
                    },
                    |p, x, layer| add(c, rows[p] - pad_y, x, layer),
                );
            },
        );
    }
}

// ---------------------------------------------------------------------
// Depth map: Rec. 709 luma of the premultiplied depth pixel, in
// output-buffer coordinates.
// ---------------------------------------------------------------------

/// `depth` is the depth layer's straight image; `rel` is
/// (input origin - depth origin), the offset of the depth image's
/// pixel (0, 0) in input-buffer coordinates. When the depth image
/// covers the same region (the plug-in path) pixels align by that
/// offset and clamp; when its size differs (a differently sized
/// map) the original's normalized-coordinate mapping applies:
/// sx = (int)(x * dW / W).
fn build_depth_luma(depth: &Image, rel: (i32, i32), w: usize, h: usize) -> Vec<f32> {
    let dw = depth.width;
    let dh = depth.height;
    let premul_luma = |x: usize, y: usize| -> f32 {
        let p = depth.pixels[y * dw + x];
        let a = sanitize(p[3], 0.0, 1.0, 0.0);
        luma709(
            finite_or_zero(p[0]) * a,
            finite_or_zero(p[1]) * a,
            finite_or_zero(p[2]) * a,
        )
    };
    let same_size = dw == w && dh == h;
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = if same_size {
                (
                    clampi(x as i32 - rel.0, 0, dw as i32 - 1) as usize,
                    clampi(y as i32 - rel.1, 0, dh as i32 - 1) as usize,
                )
            } else {
                (
                    clampi((x as f32 * dw as f32 / w as f32) as i32, 0, dw as i32 - 1) as usize,
                    clampi((y as f32 * dh as f32 / h as f32) as i32, 0, dh as i32 - 1) as usize,
                )
            };
            out[y * w + x] = premul_luma(sx, sy);
        }
    }
    out
}

// ---------------------------------------------------------------------
// Bokeh emphasis (YMM4 `Sa_coolblur` only): the highlight layer.
// ---------------------------------------------------------------------

/// The share of a boosted linear pixel that counts as highlight; the colour
/// of a pixel without alpha does not (see `pointwise::isolate`).
#[inline(always)]
fn isolate_mask(r: f32, g: f32, b: f32, a: f32, pivot: f32) -> f32 {
    let lum = luma709(r / a, g / a, b / a);
    let start = pivot.max(0.05);
    let mask = clamp01((lum - start) / (1.0 - start).max(0.05));
    mask * mask * (3.0 - 2.0 * mask)
}

// ---------------------------------------------------------------------
// The render entry points.
// ---------------------------------------------------------------------

/// `linear_to_srgb(unapply_boost(v))` with one `pow` instead of two
/// above the sRGB toe: `1.055 (p (v/p)^(1/g))^(1/2.4) - 0.055 =
/// 1.055 p^(1/2.4) (v/p)^(1/(2.4 g)) - 0.055`. Same function, f32
/// rounding apart (~1e-7). Used on opaque pixels of the FFT path
/// without emphasis, where the un-boosted value is not needed.
#[derive(Clone, Copy)]
struct FusedEncode {
    gamma: f32,
    pivot: f32,
    /// Boosted value of the sRGB toe end (0.0031308 linear).
    v_toe: f32,
    k: f32,
    e: f32,
}

impl FusedEncode {
    fn new(gamma: f32, pivot: f32) -> Self {
        Self {
            gamma,
            pivot,
            v_toe: apply_boost(0.0031308, gamma, pivot),
            k: 1.055 * pow_det(pivot, 1.0 / 2.4),
            e: (1.0 / (2.4 * gamma as f64)) as f32,
        }
    }

    fn encode(&self, v: f32) -> f32 {
        let v = finite_or_zero(v);
        if v <= self.v_toe {
            linear_to_srgb(unapply_boost(v, self.gamma, self.pivot))
        } else {
            self.k * pow_det(v / self.pivot, self.e) - 0.055
        }
    }
}

/// Premultiplied pixel -> straight output pixel (the original's
/// un-premultiply: alpha 1 exact, alpha <= 1e-6 has no colour).
fn to_straight(rgb: [f32; 3], a: f32) -> [f32; 4] {
    let a = clamp01(finite_or_zero(a));
    let [r, g, b] = rgb.map(|v| {
        if a <= 1e-6 {
            0.0
        } else if a == 1.0 {
            finite_or_zero(v)
        } else {
            finite_or_zero(v) / a
        }
    });
    [r, g, b, a]
}

/// Render the whole input buffer. `depth` is the depth layer's
/// image with `depth_rel` = (input origin - depth origin);
/// `origin` is the input buffer's origin in layer coordinates
/// (the focus centre is a layer-space value).
pub fn render_with_depth(
    s: &Settings,
    input: &Image,
    depth: Option<(&Image, (i32, i32))>,
    origin: (i32, i32),
) -> Image {
    render_with_workers(
        s,
        input,
        depth,
        origin,
        workers_for(input.pixels.len(), DEFAULT_MIN_ELEMENTS, MAX_WORKERS),
    )
}

pub fn render(s: &Settings, input: &Image) -> Image {
    render_with_depth(s, input, None, (0, 0))
}

pub fn render_with_workers(
    s: &Settings,
    input: &Image,
    depth: Option<(&Image, (i32, i32))>,
    origin: (i32, i32),
    workers: usize,
) -> Image {
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return Image::new(w, h, Vec::new());
    }
    let resolved = Resolved::from(s);

    // 1. Focus map.
    let depth_luma = depth.map(|(img, rel)| build_depth_luma(img, rel, w, h));
    let center = (
        s.focus_center.0 - origin.0 as f32,
        s.focus_center.1 - origin.1 as f32,
    );
    let core = Core::from_settings(s, &resolved);
    // No disc covers more than its own pixel: as good as in focus everywhere.
    let idle = effective_radius(&core) < 8.0 && core.max_radius < 0.5;
    let (amount, top) = if idle && !s.show_map {
        (vec![0.0; w * h], 0.0)
    } else {
        build_focus_map(s, &resolved, w, h, center, depth_luma.as_deref(), workers)
    };

    if s.show_map {
        // SAFETY: every pixel is written.
        let pixels = unsafe {
            new_rows(w * h, w, ROWS_PER_ITEM, workers, |first, out| {
                let src = input.pixels[first * w..].iter().zip(&amount[first * w..]);
                with_avx2(|| {
                    for (o, (p, &a)) in out.iter_mut().zip(src) {
                        *o = [a, a, a, sanitize(p[3], 0.0, 1.0, 0.0)];
                    }
                })
            })
        };
        return Image::new(w, h, pixels);
    }

    let sharp = sharp_table(s, &core);
    if top == 0.0 {
        if let Some(image) = sharp_image(input, &sharp, workers) {
            return image;
        }
    }
    blur(s, &core, input, &amount, top, Some(&sharp), workers)
}

/// What an opaque 8-bit pixel becomes where the blur amount is 0: such a
/// pixel depends on nothing but itself.
fn sharp_table(s: &Settings, core: &Core) -> SharpTable {
    let grey = |k: usize| {
        let v = k as f32 / 255.0;
        [v, v, v, 1.0]
    };
    let greys = Image::new(256, 1, (0..256).map(grey).collect());
    let done = blur(s, core, &greys, &[0.0; 256], 0.0, None, 1);
    SharpTable::new(&done.pixels)
}

/// The render without any blur; `None` if a pixel is not in the table.
fn sharp_image(input: &Image, sharp: &SharpTable, workers: usize) -> Option<Image> {
    let (w, h) = (input.width, input.height);
    let known = std::sync::atomic::AtomicBool::new(true);
    // SAFETY: every pixel is written, or none is used.
    let pixels = unsafe {
        new_rows(w * h, w, ROWS_PER_ITEM, workers, |first, out| {
            let relaxed = std::sync::atomic::Ordering::Relaxed;
            let src = &input.pixels[first * w..][..out.len()];
            if known.load(relaxed) && !sharp.row(src, out) {
                known.store(false, relaxed);
            }
        })
    };
    known.into_inner().then(|| Image::new(w, h, pixels))
}

/// The render for given blur amounts, of which `top` is the largest.
fn blur(
    s: &Settings,
    core: &Core,
    input: &Image,
    amount: &[f32],
    top: f32,
    sharp: Option<&SharpTable>,
    workers: usize,
) -> Image {
    let (w, h) = (input.width, input.height);
    let strength = clampf(s.bokeh_emphasis, 0.0, 2.0);
    let emphasis_on = strength > 0.0 && s.max_radius >= 0.5;
    let by_fft = effective_radius(core) >= 8.0;
    // Where nothing is out of focus there is nothing to gather.
    let by_gather = !by_fft && core.max_radius >= 0.5 && top > 0.0;
    let light_on = emphasis_on && top > 0.0;

    // 2. Straight -> premultiplied, then Linear Light conversion, then the
    // highlight boost. The FFT engine works on the boosted colours alone; the
    // gather also needs the plain ones, for the pixels in focus.
    let decoder = Decoder::new(s.linear_light, core.boost());
    let a0 = sanitize(input.pixels[0][3], 0.0, 1.0, 0.0);
    let facts = std::sync::Mutex::new(Facts {
        top,
        alpha: Some(a0),
        finite: true,
        small: true,
    });
    let pixels = |y: usize| &input.pixels[y * w..(y + 1) * w];
    // `base` is boosted for the FFT engine, else plain.
    let (base, boosted, alpha);
    if core.boosted && by_gather {
        // SAFETY: the decoder writes every value.
        let [r, g, b, r2, g2, b2, a] = unsafe {
            new_planes(w, h, workers, |y, [r, g, b, r2, g2, b2, a]| {
                decoder.row(pixels(y), Some([r, g, b]), Some([r2, g2, b2]), a);
            })
        };
        (base, boosted, alpha) = ([r, g, b], Some([r2, g2, b2]), a);
    } else {
        // SAFETY: as above.
        let [r, g, b, a] = unsafe {
            new_planes(w, h, workers, |y, [r, g, b, a]| {
                if !by_fft {
                    decoder.row(pixels(y), Some([r, g, b]), None, a);
                    return;
                }
                decoder.row(pixels(y), None, Some([&mut *r, &mut *g, &mut *b]), a);
                let row = pointwise::facts([r, g, b], a, a0);
                let mut all = facts.lock().unwrap_or_else(|e| e.into_inner());
                all.finite &= row.finite;
                all.small &= row.small;
                all.alpha = all.alpha.and(row.alpha);
            })
        };
        (base, boosted, alpha) = ([r, g, b], None, a);
    }
    // What both blurs read.
    let [r, g, b] = boosted.as_ref().unwrap_or(&base).each_ref().map(|p| &p[..]);
    let patterns = Patterns::new(core.bokeh_edge);

    // 3. Bokeh emphasis: isolate the highlights of the boosted image and
    // blur them at the mid radius. Skipped entirely at 0, where the
    // render is the AE original's.
    let light = light_on.then(|| {
        // SAFETY: the whole row is written.
        let [r, g, b] = unsafe {
            new_planes(w, h, workers, |y, out| {
                let row = y * w..(y + 1) * w;
                let src = [r, g, b].map(|p| &p[row.clone()]);
                pointwise::isolate(src, &alpha[row], core.pivot, out);
            })
        };
        // Footprints that see no highlight are exactly zero.
        let zeros = ZeroSat::new([&r, &g, &b], w, h, workers);
        gather_blur(
            [&r, &g, &b, &[]],
            amount,
            (w, h),
            &core.highlight(),
            &patterns,
            Some(s.quality.vogel_count()),
            false,
            Some(&zeros),
            workers,
        )
    });

    // 4. The blur.
    let gathered = by_gather.then(|| {
        gather_blur(
            [r, g, b, &alpha],
            amount,
            (w, h),
            core,
            &patterns,
            None,
            true,
            None,
            workers,
        )
    });
    let [r, g, b] = base;
    let mut planes = [r, g, b, alpha];
    if by_fft {
        let facts = facts.into_inner().unwrap_or_else(|e| e.into_inner());
        fft_layered_blur(&mut planes, facts, amount, (w, h), core, workers);
    }

    // 5. Undo the boost, screen the highlights over the straight colours
    // (Gather.hlsl's enhanced composite), inverse Linear Light,
    // un-premultiply.
    let left = core.boost().filter(|_| by_fft);
    let encoder = Encoder {
        linear: s.linear_light,
        boost: left.filter(|_| !emphasis_on),
        fused: (s.linear_light && left.is_some() && !emphasis_on)
            .then(|| FusedEncode::new(core.gamma, core.pivot)),
    };
    let finish = |row: std::ops::Range<usize>, tmp: &mut [Vec<f32>; 7], out: &mut [[f32; 4]]| {
        let mut tmp = tmp.each_mut().map(|t| &mut t[..row.len()]);
        if gathered.is_none() && light.is_none() && encoder.boost.is_some() == left.is_some() {
            let [r, g, b, a] = planes.each_ref().map(|p| &p[row.clone()]);
            encoder.row([r, g, b], a, out);
            return;
        }
        let amount = &amount[row.clone()];
        let (rgb, rest) = tmp.split_at_mut(3);
        let (alpha, other) = rest.split_at_mut(1);
        let alpha = &mut *alpha[0];
        for c in 0..3 {
            rgb[c].copy_from_slice(&planes[c][row.clone()]);
            if let Some(b) = left {
                pointwise::unboost(rgb[c], b);
            }
        }
        alpha.copy_from_slice(&planes[3][row.clone()]);
        // A blurred row without the boost.
        let load = |src: &[Vec<f32>; 4], c: usize, to: &mut [f32]| {
            to.copy_from_slice(&src[c][row.clone()]);
            if let (Some(b), true) = (core.boost(), c < 3) {
                pointwise::unboost(to, b);
            }
        };
        if amount.iter().any(|&a| a > 0.0) {
            if let Some(blur) = &gathered {
                let all = rgb.iter_mut().map(|v| &mut **v).chain([&mut *alpha]);
                for (c, to) in all.enumerate() {
                    load(blur, c, other[0]);
                    pointwise::replace_blurred(to, other[0], amount);
                }
            }
            if let Some(light) = &light {
                for (c, to) in other.iter_mut().enumerate() {
                    load(light, c, to);
                }
                let light = [&*other[0], &*other[1], &*other[2]];
                let [r, g, b] = rgb else { unreachable!() };
                pointwise::screen([r, g, b], alpha, light, amount, strength);
            }
        }
        encoder.row([&*rgb[0], &*rgb[1], &*rgb[2]], alpha, out);
    };
    // SAFETY: every row is written.
    let pixels = unsafe {
        new_rows(w * h, w, ROWS_PER_ITEM, workers, |first, out| {
            let mut tmp: [Vec<f32>; 7] = std::array::from_fn(|_| vec![0.0; w]);
            for (i, out) in out.chunks_exact_mut(w).enumerate() {
                let at = (first + i) * w;
                // The pieces without a table entry, joined.
                let mut from = 0;
                for x in (0..w).step_by(PIECE) {
                    let end = (x + PIECE).min(w);
                    let piece = at + x..at + end;
                    if sharp.is_some_and(|t| {
                        amount[piece.clone()].iter().all(|&a| a == 0.0)
                            && t.row(&input.pixels[piece], &mut out[x..end])
                    }) {
                        if from < x {
                            finish(at + from..at + x, &mut tmp, &mut out[from..x]);
                        }
                        from = end;
                    }
                }
                if from < w {
                    finish(at + from..at + w, &mut tmp, &mut out[from..]);
                }
            }
        })
    };
    Image::new(w, h, pixels)
}

/// Render `region` of the input buffer (the plug-in's tiled
/// smart render): a CoolBlur render is a whole-frame operation,
/// so this renders the full buffer and crops — the region is
/// exactly a crop of the full render.
pub fn render_region(
    s: &Settings,
    input: &Image,
    depth: Option<(&Image, (i32, i32))>,
    origin: (i32, i32),
    region: Region,
) -> Image {
    let full = render_with_depth(s, input, depth, origin);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push(f(x, y));
            }
        }
        Image::new(w, h, pixels)
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = busy(1920, 1080);
        for r in [20.0f32, 100.0, 200.0, 400.0] {
            for disp in [25.0 * DISPERSION_SCALE, MAX_DISPERSION * DISPERSION_SCALE] {
                let s = Settings {
                    max_radius: r,
                    dispersion: disp,
                    focus_width: 0.0,
                    feather: 0.0,
                    ..Settings::default()
                };
                let t = std::time::Instant::now();
                let out = render(&s, &img);
                assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
                eprintln!(
                    "ZZ radius {r} disp {disp} {:.0}ms",
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }

    /// A busy deterministic test image: gradient, sharp colour
    /// blocks, noise, a translucent band and a transparent patch.
    fn busy(w: usize, h: usize) -> Image {
        image(w, h, |x, y| {
            let n = ((x * 73856093) ^ (y * 19349663)) as f32;
            let noise = (n % 997.0) / 997.0;
            let mut px = [
                x as f32 / w as f32,
                y as f32 / h as f32,
                if (x / 8 + y / 8) % 2 == 0 { 0.9 } else { 0.1 },
                1.0,
            ];
            px[0] = (px[0] + noise * 0.2).min(1.5);
            if y > h * 2 / 3 {
                px[3] = 0.5;
            }
            if x < 6 && y < 6 {
                px = [0.0, 0.0, 0.0, 0.0];
            }
            px
        })
    }

    fn assert_close(a: &Image, b: &Image, eps: f32) {
        assert_eq!(a.pixels.len(), b.pixels.len());
        for (i, (p, q)) in a.pixels.iter().zip(b.pixels.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    (p[c] - q[c]).abs() <= eps,
                    "pixel {i} channel {c}: {} vs {}",
                    p[c],
                    q[c]
                );
            }
        }
    }

    #[test]
    fn defaults_match_the_original() {
        let s = Settings::default();
        assert_eq!(s.focus_mode, FocusMode::Linear);
        assert_eq!(s.focus_width, 200.0);
        assert_eq!(s.feather, 300.0);
        assert_eq!(s.max_radius, 20.0);
        assert_eq!(s.hi_boost, 0.30);
        assert_eq!(s.hi_thresh, 0.8);
        assert_eq!(s.dispersion, 0.075);
        assert_eq!(s.anamorphic, 1.0);
        assert_eq!(s.quality, Quality::Balanced);
        assert!(s.edge_repeat);
        assert!(s.linear_light);
        assert_eq!(s.bokeh_emphasis, 0.0);
    }

    #[test]
    fn identity_at_zero_radius() {
        let img = busy(48, 32);
        let s = Settings {
            max_radius: 0.0,
            ..Settings::default()
        };
        let out = render(&s, &img);
        assert_close(&out, &img, 1e-6);
    }

    #[test]
    fn identity_when_nowhere_blurred() {
        // Uniform + Invert -> amount 0 everywhere.
        let img = busy(48, 32);
        let s = Settings {
            focus_mode: FocusMode::Uniform,
            invert: true,
            max_radius: 40.0,
            ..Settings::default()
        };
        let out = render(&s, &img);
        assert_close(&out, &img, 1e-6);
    }

    #[test]
    fn flat_field_is_preserved_by_both_engines() {
        let flat = image(64, 48, |_, _| [0.2, 0.5, 0.8, 1.0]);
        for (radius, label) in [(4.0, "gather"), (30.0, "fft")] {
            for emphasis in [0.0, 1.0] {
                let s = Settings {
                    focus_mode: FocusMode::Uniform,
                    max_radius: radius,
                    bokeh_emphasis: emphasis,
                    ..Settings::default()
                };
                let out = render(&s, &flat);
                assert_close(&out, &flat, 2e-5);
                let _ = label;
            }
        }
    }

    #[test]
    fn missing_depth_layer_is_all_sharp() {
        let img = busy(48, 32);
        let s = Settings {
            focus_mode: FocusMode::DepthMap,
            max_radius: 30.0,
            ..Settings::default()
        };
        let out = render(&s, &img);
        assert_close(&out, &img, 1e-6);
    }

    #[test]
    fn depth_map_blurs_only_the_far_side() {
        // Sharp vertical edge; depth left = focus (0), right = 1.
        let img = image(64, 32, |x, _| {
            if x < 32 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            }
        });
        let depth = image(64, 32, |x, _| {
            if x < 32 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            }
        });
        let s = Settings {
            focus_mode: FocusMode::DepthMap,
            focus_distance: 0.0,
            focus_range: 0.0,
            depth_feather: 0.05,
            max_radius: 12.0,
            hi_boost: 0.0,
            dispersion: 0.0,
            ..Settings::default()
        };
        let out = render_with_depth(&s, &img, Some((&depth, (0, 0))), (0, 0));
        // Deep inside the sharp side the edge is untouched.
        assert!(out.pixels[16 * 64 + 8][0] < 0.01);
        assert!(out.pixels[16 * 64 + 24][0] < 0.05);
        // Deep inside the blurred side the edge has spread.
        let mid = out.pixels[16 * 64 + 40][0];
        assert!(mid > 0.2 && mid < 0.98, "blurred side mid = {mid}");
    }

    #[test]
    fn worker_count_does_not_change_the_result() {
        let img = busy(96, 72);
        let s = Settings {
            focus_mode: FocusMode::Uniform,
            max_radius: 24.0,
            bokeh_emphasis: 0.8,
            ..Settings::default()
        };
        let one = render_with_workers(&s, &img, None, (0, 0), 1);
        for w in [2, 3, 8] {
            let many = render_with_workers(&s, &img, None, (0, 0), w);
            assert_eq!(one.pixels, many.pixels, "workers {w}");
        }
    }

    #[test]
    fn region_is_a_crop_of_the_full_render() {
        let img = busy(64, 48);
        let s = Settings {
            focus_mode: FocusMode::Radial,
            focus_center: (32.0, 24.0),
            focus_width: 10.0,
            feather: 20.0,
            max_radius: 14.0,
            ..Settings::default()
        };
        let full = render(&s, &img);
        let region = Region {
            x: 10,
            y: 8,
            width: 30,
            height: 20,
        };
        let part = render_region(&s, &img, None, (0, 0), region);
        for y in 0..20 {
            for x in 0..30 {
                assert_eq!(part.pixels[y * 30 + x], full.pixels[(8 + y) * 64 + 10 + x]);
            }
        }
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let img = image(32, 24, |x, y| {
            if x == 3 && y == 3 {
                [f32::NAN, f32::INFINITY, -2.0, 1.0]
            } else if x > 20 {
                [5.0, 3.0, 2.0, 0.7]
            } else {
                [x as f32 / 32.0, y as f32 / 24.0, 0.5, 1.0]
            }
        });
        let s = Settings {
            focus_mode: FocusMode::Uniform,
            max_radius: 16.0,
            bokeh_emphasis: 1.5,
            ..Settings::default()
        };
        let out = render(&s, &img);
        for p in &out.pixels {
            for c in 0..4 {
                assert!(p[c].is_finite(), "non-finite output {p:?}");
            }
            assert!((0.0..=1.0).contains(&p[3]));
        }
    }

    #[test]
    fn show_map_is_the_amount() {
        let img = busy(32, 16);
        let s = Settings {
            focus_mode: FocusMode::Uniform,
            show_map: true,
            ..Settings::default()
        };
        let out = render(&s, &img);
        for p in &out.pixels {
            assert_eq!(*p, [1.0, 1.0, 1.0, p[3]]);
        }
    }

    #[test]
    fn emphasis_only_brightens() {
        // A bright spot on a dark field: the screen composite can
        // only raise the result.
        let img = image(64, 48, |x, y| {
            if (28..36).contains(&x) && (20..28).contains(&y) {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.05, 0.05, 0.05, 1.0]
            }
        });
        let base = Settings {
            focus_mode: FocusMode::Uniform,
            max_radius: 10.0,
            ..Settings::default()
        };
        let plain = render(&base, &img);
        let emph = render(
            &Settings {
                bokeh_emphasis: 2.0,
                ..base
            },
            &img,
        );
        let mut raised = false;
        for (p, q) in plain.pixels.iter().zip(emph.pixels.iter()) {
            for c in 0..3 {
                assert!(q[c] >= p[c] - 1e-6, "emphasis darkened: {p:?} -> {q:?}");
            }
            if q[0] > p[0] + 0.01 {
                raised = true;
            }
        }
        assert!(raised, "emphasis changed nothing");
    }

    #[test]
    fn bins_end_exactly_at_the_top_radius() {
        for (top, ratio) in [(20.0, 1.4), (100.0, 1.25), (8.0, 1.6), (137.0, 1.4)] {
            let bins = compute_bins(top, ratio);
            assert_eq!(bins[0], 0.0);
            assert_eq!(bins[1], 1.0);
            assert_eq!(*bins.last().unwrap(), top);
            for pair in bins.windows(2) {
                assert!(pair[1] > pair[0], "bins not increasing: {bins:?}");
            }
        }
        assert_eq!(compute_bins(0.2, 1.4), vec![0.0]);
    }

    #[test]
    fn good_size_matches_brute_force() {
        fn is_smooth(mut n: usize) -> bool {
            for p in [2, 3, 5] {
                while n % p == 0 {
                    n /= p;
                }
            }
            n == 1
        }
        for n in 1..700 {
            let g = fft_good_size(n);
            assert!(g >= n && is_smooth(g), "fft_good_size({n}) = {g}");
            for m in n..g {
                assert!(!is_smooth(m), "smaller smooth {m} < {g} for {n}");
            }
        }
    }

    /// The f32 and f64 layer engines agree (the f32 one is only
    /// used without the highlight boost).
    #[test]
    fn f32_and_f64_layer_engines_agree() {
        let (w, h) = (96, 72);
        let img = busy(w, h);
        let decoder = Decoder::new(false, None);
        // SAFETY: the decoder writes every value.
        let planes = unsafe {
            new_planes(w, h, 1, |y, [r, g, b, a]| {
                decoder.row(&img.pixels[y * w..(y + 1) * w], Some([r, g, b]), None, a);
            })
        };
        let amount: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 / 95.0).collect();
        let facts = Facts {
            top: 1.0,
            alpha: None,
            finite: true,
            small: true,
        };
        for edge_repeat in [true, false] {
            let s = Settings {
                hi_boost: 0.0,
                max_radius: 12.0,
                dispersion: 0.3,
                edge_repeat,
                ..Settings::default()
            };
            let core = Core::from_settings(&s, &Resolved::from(&s));
            let (mut a, mut b) = (planes.clone(), planes.clone());
            fft_layered_impl::<f32>(&mut a, facts, &amount, (w, h), &core, 2);
            fft_layered_impl::<f64>(&mut b, facts, &amount, (w, h), &core, 3);
            for (p, q) in a.iter().flatten().zip(b.iter().flatten()) {
                assert!((p - q).abs() < 2e-5, "{p} vs {q}");
            }
        }
    }

    /// A constant alpha is blurred analytically (identity with Edge
    /// Repeat, a summed-area kernel mass without); the transformed
    /// path on an almost-constant alpha must agree.
    #[test]
    fn constant_alpha_shortcut_matches_the_transform() {
        let (w, h) = (80, 60);
        let base = image(w, h, |x, y| {
            [x as f32 / w as f32, y as f32 / h as f32, 0.4, 0.6]
        });
        let mut nudged = base.clone();
        nudged.pixels[w * 30 + 40][3] = 0.6 + 1e-6;
        for edge_repeat in [true, false] {
            let s = Settings {
                focus_mode: FocusMode::Radial,
                focus_center: (40.0, 30.0),
                focus_width: 5.0,
                feather: 30.0,
                max_radius: 14.0,
                edge_repeat,
                ..Settings::default()
            };
            assert_close(&render(&s, &base), &render(&s, &nudged), 1e-4);
        }
    }

    #[test]
    fn wnorm_fallbacks() {
        // All-zero colours -> identity.
        assert_eq!(
            compute_wnorm(&[[0.0; 3]; 3]),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        );
        // A channel no tap feeds stays zero; fed channels sum to 1.
        let w = compute_wnorm(&[[1.0, 0.0, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]]);
        assert_eq!(w[0][1] + w[1][1] + w[2][1], 0.0);
        assert!((w[0][0] + w[1][0] + w[2][0] - 1.0).abs() < 1e-7);
        assert!((w[0][2] + w[1][2] + w[2][2] - 1.0).abs() < 1e-7);
        // Negatives clamp.
        let w = compute_wnorm(&[[-1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        assert_eq!(w[0], [0.0, 1.0, 0.0]);
    }
}
