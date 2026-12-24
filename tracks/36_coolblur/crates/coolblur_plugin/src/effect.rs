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

#[path = "layer_fft.rs"]
mod layer_fft;
use layer_fft::{par_for, par_rows, with_pool, Rfft2, Sample, SyncPtr};

use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::{finite_or_zero, sanitize, Image};
use ae_plugin_kit::parallel::{workers_for, DEFAULT_MIN_ELEMENTS};

/// Worker cap of a render. The kit's default (8) leaves two thirds of
/// a 24-thread desktop CPU idle on this whole-frame effect, and YMM4
/// renders one frame at a time; every parallel pass here claims items
/// dynamically (balanced over hybrid P/E cores) and spawns scoped
/// threads that end with the pass, so under AE Multi-Frame Rendering
/// the extra threads only time-share the cores MFR already uses.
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

/// `srgb_to_linear` memoised on the value grids hosts deliver: AE
/// 8 bpc (`k / 255`), AE 16 bpc (`k / 32768`) and 16-bit PNG
/// (`k / 65535`). A value that is exactly on a grid reads the table
/// entry computed by `srgb_to_linear` itself — the same bits — and
/// anything else (32 bpc, un-premultiplied edges) is computed.
fn srgb_to_linear_px(v: f32) -> f32 {
    use std::sync::OnceLock;
    static LUTS: [OnceLock<Vec<f32>>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    const SCALES: [f32; 3] = [255.0, 32768.0, 65535.0];
    if (0.0..=1.0).contains(&v) {
        for (lut, &scale) in LUTS.iter().zip(SCALES.iter()) {
            let k = (v * scale + 0.5) as usize;
            if (k as f32 / scale).to_bits() == v.to_bits() {
                let t = lut.get_or_init(|| {
                    (0..=scale as usize)
                        .map(|k| srgb_to_linear(k as f32 / scale))
                        .collect()
                });
                return t[k];
            }
        }
    }
    srgb_to_linear(v)
}

fn linear_to_srgb(l: f32) -> f32 {
    if l <= 0.0031308 {
        12.92 * l
    } else {
        1.055 * pow_det(l, 1.0 / 2.4) - 0.055
    }
}

/// One premultiplied pixel (the original's `FPix`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FPix {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

impl FPix {
    #[cfg(test)]
    fn ch(&self, c: usize) -> f32 {
        match c {
            0 => self.r,
            1 => self.g,
            2 => self.b,
            _ => self.a,
        }
    }
}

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
    /// FFT engine only: leave opaque output pixels boosted, for the
    /// fused un-boost + sRGB encode of the write-out (`FusedEncode`).
    defer_unboost: bool,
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
            defer_unboost: false,
        }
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

/// The per-pixel blur amount over the input buffer. `center` is
/// the focus centre in buffer coordinates (layer value minus the
/// buffer's origin). Depth mode without a depth map is all-sharp,
/// the original's unset-layer behaviour.
fn build_focus_map(
    s: &Settings,
    r: &Resolved,
    w: usize,
    h: usize,
    center: (f32, f32),
    depth: Option<&[f32]>,
    workers: usize,
) -> Vec<f32> {
    let mut amount = vec![0.0f32; w * h];
    par_rows(
        &mut amount,
        w.max(1),
        ROWS_PER_ITEM,
        workers,
        |first_row, chunk| {
            for (ry, row) in chunk.chunks_exact_mut(w).enumerate() {
                let y = first_row + ry;
                for (x, out) in row.iter_mut().enumerate() {
                    let i = y * w + x;
                    let fx = x as f32 + 0.5;
                    let fy = y as f32 + 0.5;
                    *out = match s.focus_mode {
                        FocusMode::Linear => focus_linear(
                            fx,
                            fy,
                            center.0,
                            center.1,
                            r.zone_px,
                            s.feather,
                            r.angle_sin,
                            r.angle_cos,
                            s.invert,
                        ),
                        FocusMode::Radial => {
                            focus_radial(fx, fy, center.0, center.1, r.zone_px, s.feather, s.invert)
                        }
                        FocusMode::Uniform => {
                            if s.invert {
                                0.0
                            } else {
                                1.0
                            }
                        }
                        FocusMode::DepthMap => depth.map_or(0.0, |d| {
                            focus_depth(
                                d[i],
                                s.focus_distance,
                                s.focus_range,
                                s.depth_feather,
                                s.invert,
                            )
                        }),
                    };
                }
            }
        },
    );
    amount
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

/// `apply_boost` memoised in a small direct-mapped table (one per
/// parallel item): an 8-bit source has 256 distinct linear values per
/// channel, so nearly every call is a table hit. A hit returns the
/// value `apply_boost` computed for exactly those input bits — the
/// same bits as calling it.
struct BoostMemo {
    gamma: f32,
    pivot: f32,
    keys: [u32; 1024],
    vals: [f32; 1024],
}

impl BoostMemo {
    fn new(gamma: f32, pivot: f32) -> Self {
        // u32::MAX is a NaN pattern; inputs are finite.
        Self {
            gamma,
            pivot,
            keys: [u32::MAX; 1024],
            vals: [0.0; 1024],
        }
    }

    #[inline]
    fn get(&mut self, v: f32) -> f32 {
        let b = v.to_bits();
        let i = ((b ^ (b >> 11) ^ (b >> 21)) & 1023) as usize;
        if self.keys[i] == b {
            return self.vals[i];
        }
        let r = apply_boost(v, self.gamma, self.pivot);
        self.keys[i] = b;
        self.vals[i] = r;
        r
    }

    fn pix(&mut self, p: &FPix) -> FPix {
        FPix {
            r: self.get(p.r),
            g: self.get(p.g),
            b: self.get(p.b),
            a: p.a,
        }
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
// The disc gather (CoolBlur_Core.h gather_channel + bilinear_channel),
// fused over channels: the tap positions, weights and bilinear
// fractions are shared, so they are computed once per tap for every
// channel that needs the same radius. Each channel's arithmetic is
// exactly the original's per-channel expression sequence, so the bits
// are the same as gathering the channels one by one.
// ---------------------------------------------------------------------

/// floor() for |x| < 2^31 without the libm call (the baseline x86-64
/// target has no rounding instruction); exact.
#[inline(always)]
fn floor_i32(x: f32) -> i32 {
    let t = x as i32;
    if (t as f32) > x {
        t - 1
    } else {
        t
    }
}

/// ceil() for small positive values, exact (see `floor_i32`).
#[inline(always)]
fn ceil_i32(x: f32) -> i32 {
    let t = x as i32;
    if (t as f32) < x {
        t + 1
    } else {
        t
    }
}

#[inline(always)]
fn pix4(p: &FPix) -> [f32; 4] {
    [p.r, p.g, p.b, p.a]
}

/// The exact path's tap list for one (rx, ry, edge), per worker.
#[derive(Default)]
struct TapCache {
    key: (u32, u32, u32),
    taps: Vec<(i32, i32, f32)>,
    wsum: f32,
}

/// Elliptic disc gather with edge-shaped weights, normalized by
/// their own sum (a constant image is exactly preserved), for every
/// channel `c` with `mask[c]`. Small radii use the exact O(r^2) tap
/// loop; larger radii use a fixed-count Vogel spiral with bilinear
/// taps. `n_override` forces the Vogel count (the bokeh-emphasis
/// highlight gather, whose HLSL original always uses the quality
/// tier). Unmasked channels return 0.
#[allow(clippy::too_many_arguments)]
fn gather_multi(
    img: &[FPix],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    radius: f32,
    srt: f32,
    edge: f32,
    mask: [bool; 4],
    edge_repeat: bool,
    patterns: &Patterns,
    n_override: Option<usize>,
    cache: &mut TapCache,
) -> [f32; 4] {
    let self_v = pix4(&img[y * w + x]);
    if radius < 0.5 {
        return self_v;
    }
    let mut rx = radius / srt;
    let mut ry = radius * srt;
    if rx < 0.5 {
        rx = 0.5;
    }
    if ry < 0.5 {
        ry = 0.5;
    }
    let irx = ceil_i32(rx);
    let iry = ceil_i32(ry);
    let (wi, hi) = (w as i32, h as i32);
    let mut acc = [0.0f32; 4];

    // Small-radius exact path. The tap list (offsets and weights in
    // the original's raster order, non-positive weights dropped) and
    // its weight sum depend only on (rx, ry, edge), so they are cached
    // per worker and reused while the radius repeats (along a row of
    // a Linear band at angle 0, over a whole Uniform frame) — the same
    // values in the same order, hence the same bits.
    if (2 * irx + 1) as usize * (2 * iry + 1) as usize <= 169 {
        if cache.key != (rx.to_bits(), ry.to_bits(), edge.to_bits()) {
            cache.key = (rx.to_bits(), ry.to_bits(), edge.to_bits());
            cache.taps.clear();
            cache.wsum = 0.0;
            let aa_scale = rx.min(ry);
            let nxs: Vec<f32> = (-irx..=irx).map(|dx| dx as f32 / rx).collect();
            for dy in -iry..=iry {
                let ny = dy as f32 / ry;
                for dx in -irx..=irx {
                    let nx = nxs[(dx + irx) as usize];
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
                    cache.taps.push((dx, dy, wgt));
                    cache.wsum += wgt;
                }
            }
        }
        let interior =
            x as i32 >= irx && y as i32 >= iry && (x as i32) + irx < wi && (y as i32) + iry < hi;
        for &(dx, dy, wgt) in &cache.taps {
            let xx = x as i32 + dx;
            let yy = y as i32 + dy;
            let val = if interior {
                pix4(&img[yy as usize * w + xx as usize])
            } else if edge_repeat {
                let xxc = clampi(xx, 0, wi - 1);
                let yyc = clampi(yy, 0, hi - 1);
                pix4(&img[yyc as usize * w + xxc as usize])
            } else if xx < 0 || xx >= wi || yy < 0 || yy >= hi {
                [0.0; 4] // out of bounds = 0; the weight still counts (fade)
            } else {
                pix4(&img[yy as usize * w + xx as usize])
            };
            // All four lanes unconditionally; unmasked lanes are
            // discarded below.
            for c in 0..4 {
                acc[c] += val[c] * wgt;
            }
        }
        let wsum = cache.wsum;
        return std::array::from_fn(|c| {
            if !mask[c] {
                0.0
            } else if wsum > 0.0 {
                acc[c] / wsum
            } else {
                self_v[c]
            }
        });
    }

    // Large-radius sampled path: Vogel spiral, density by radius.
    let n = n_override.unwrap_or(if radius <= 16.0 {
        64
    } else if radius <= 40.0 {
        128
    } else {
        256
    });
    let (pat, wsum) = patterns.get(n);
    let cx = x as f32 + 0.5;
    let cy = y as f32 + 0.5;
    let fetch = |xi: i32, yi: i32| -> [f32; 4] {
        if edge_repeat {
            let xi = clampi(xi, 0, wi - 1);
            let yi = clampi(yi, 0, hi - 1);
            pix4(&img[yi as usize * w + xi as usize])
        } else if xi < 0 || xi >= wi || yi < 0 || yi >= hi {
            [0.0; 4]
        } else {
            pix4(&img[yi as usize * w + xi as usize])
        }
    };
    // Interior: every bilinear corner is in the frame, no clamping.
    let reach_x = ceil_i32(rx * 1.01) + 2;
    let reach_y = ceil_i32(ry * 1.01) + 2;
    let interior = x as i32 >= reach_x
        && y as i32 >= reach_y
        && (x as i32) + reach_x < wi
        && (y as i32) + reach_y < hi;
    for smp in pat {
        let wgt = smp.wgt;
        let gx = (cx + smp.u * rx) - 0.5;
        let gy = (cy + smp.v * ry) - 0.5;
        let x0 = floor_i32(gx);
        let y0 = floor_i32(gy);
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;
        let (a, b, c, d) = if interior {
            let i = y0 as usize * w + x0 as usize;
            (
                pix4(&img[i]),
                pix4(&img[i + 1]),
                pix4(&img[i + w]),
                pix4(&img[i + w + 1]),
            )
        } else {
            (
                fetch(x0, y0),
                fetch(x0 + 1, y0),
                fetch(x0, y0 + 1),
                fetch(x0 + 1, y0 + 1),
            )
        };
        for ch in 0..4 {
            if mask[ch] {
                let top = a[ch] + (b[ch] - a[ch]) * tx;
                let bot = c[ch] + (d[ch] - c[ch]) * tx;
                acc[ch] += (top + (bot - top) * ty) * wgt;
            }
        }
    }
    std::array::from_fn(|c| {
        if !mask[c] {
            0.0
        } else if wsum > 0.0 {
            acc[c] / wsum
        } else {
            self_v[c]
        }
    })
}

/// Summed-area count of the pixels with a non-zero R, G or B — the
/// highlight gather's early-out: a gather whose whole footprint box
/// reads zeros is exactly zero.
struct ZeroSat {
    w1: usize,
    s: Vec<u32>,
}

impl ZeroSat {
    fn new(img: &[FPix], w: usize, h: usize) -> Self {
        let w1 = w + 1;
        let mut s = vec![0u32; (h + 1) * w1];
        for y in 0..h {
            let mut run = 0u32;
            for x in 0..w {
                let p = &img[y * w + x];
                run += (p.r != 0.0 || p.g != 0.0 || p.b != 0.0) as u32;
                s[(y + 1) * w1 + x + 1] = s[y * w1 + x + 1] + run;
            }
        }
        Self { w1, s }
    }

    /// True when the box of half-sizes (bx, by) around (x, y),
    /// clipped to the frame, holds no non-zero pixel.
    fn empty(&self, x: usize, y: usize, bx: i32, by: i32, w: usize, h: usize) -> bool {
        let x0 = (x as i32 - bx).max(0) as usize;
        let y0 = (y as i32 - by).max(0) as usize;
        let x1 = ((x as i32 + bx + 1) as usize).min(w);
        let y1 = ((y as i32 + by + 1) as usize).min(h);
        let s = &self.s;
        let w1 = self.w1;
        s[y1 * w1 + x1] + s[y0 * w1 + x0] == s[y0 * w1 + x1] + s[y1 * w1 + x0]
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

#[allow(clippy::too_many_arguments)]
fn spectral_blur(
    src: &[FPix],
    amount: &[f32],
    w: usize,
    h: usize,
    core: &Core,
    patterns: &Patterns,
    vogel_override: Option<usize>,
    workers: usize,
) -> Vec<FPix> {
    if effective_radius(core) >= 8.0 {
        fft_layered_blur(src, amount, w, h, core, workers)
    } else {
        gather_blur(
            src,
            amount,
            w,
            h,
            core,
            patterns,
            vogel_override,
            true,
            None,
            workers,
        )
    }
}

/// The gather engine: boost -> per-pixel three-tap gather ->
/// un-boost. Pixels with no blur amount (or a sub-half-pixel max
/// radius) copy the input exactly, as in the original. Each tap
/// gathers all the colour channels it feeds in one fused pass; the
/// per-channel mix (taps ascending) is the original's. With
/// `want_alpha` false the alpha gather is skipped (alpha 0 is
/// returned for blurred pixels); `zeros` enables the zero-footprint
/// early-out.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn gather_blur(
    src: &[FPix],
    amount: &[f32],
    w: usize,
    h: usize,
    core: &Core,
    patterns: &Patterns,
    vogel_override: Option<usize>,
    want_alpha: bool,
    zeros: Option<&ZeroSat>,
    workers: usize,
) -> Vec<FPix> {
    let mut bsrc_store = Vec::new();
    if core.boosted {
        bsrc_store = vec![FPix::default(); w * h];
        par_rows(
            &mut bsrc_store,
            w.max(1),
            ROWS_PER_ITEM,
            workers,
            |first_row, chunk| {
                let o = first_row * w;
                let len = chunk.len();
                let mut memo = BoostMemo::new(core.gamma, core.pivot);
                for (d, p) in chunk.iter_mut().zip(&src[o..o + len]) {
                    *d = memo.pix(p);
                }
            },
        );
    }
    let bsrc: &[FPix] = if core.boosted { &bsrc_store } else { src };
    // Channel masks per tap: tap k feeds channel c when wnorm[k][c] != 0.
    let tap_mask: [[bool; 4]; 3] =
        std::array::from_fn(|k| std::array::from_fn(|c| c < 3 && core.wnorm[k][c] != 0.0));
    // Alpha (mid tap, un-boosted source) fuses into tap 1 when the
    // source is not boosted (the same image).
    let alpha_fused = want_alpha && !core.boosted;
    let mut out = vec![FPix::default(); w * h];
    let pout = SyncPtr::new(&mut out);
    par_for(
        h.div_ceil(ROWS_PER_ITEM),
        workers,
        || -> [TapCache; 4] { std::array::from_fn(|_| TapCache::default()) },
        |caches, item| {
            let y0 = item * ROWS_PER_ITEM;
            let y1 = (y0 + ROWS_PER_ITEM).min(h);
            // SAFETY: rows y0..y1 belong to this item.
            let rows = unsafe { pout.slice(y0 * w, (y1 - y0) * w) };
            for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = y0 + r;
                for (x, o) in row.iter_mut().enumerate() {
                    let i = y * w + x;
                    let amt = amount[i];
                    if amt <= 0.0 || core.max_radius < 0.5 {
                        *o = src[i];
                        continue;
                    }
                    let radius = amt * core.max_radius;
                    let rtap = [
                        (radius * (1.0 - core.dispersion)).max(0.0),
                        radius,
                        (radius * (1.0 + core.dispersion)).max(0.0),
                    ];
                    if let Some(z) = zeros {
                        let rmax = rtap[0].max(rtap[1]).max(rtap[2]);
                        let bx = ceil_i32((rmax / core.srt).max(0.5) * 1.01) + 2;
                        let by = ceil_i32((rmax * core.srt).max(0.5) * 1.01) + 2;
                        if !want_alpha && z.empty(x, y, bx, by, w, h) {
                            *o = FPix::default();
                            continue;
                        }
                    }
                    // One gather per distinct tap radius: taps with the
                    // same radius (all three without dispersion, as in
                    // the emphasis highlight layer) share one fused pass.
                    let tap_mask_of = |m: usize| {
                        let mut mm = tap_mask[m];
                        if m == 1 && alpha_fused {
                            mm[3] = true;
                        }
                        mm
                    };
                    let mut g = [[0.0f32; 4]; 3];
                    let mut done = [false; 3];
                    for k in 0..3 {
                        if done[k] {
                            continue;
                        }
                        let mut mask = tap_mask_of(k);
                        let mut members = [false; 3];
                        members[k] = true;
                        for k2 in k + 1..3 {
                            if rtap[k2].to_bits() == rtap[k].to_bits() {
                                let m2 = tap_mask_of(k2);
                                for c in 0..4 {
                                    mask[c] |= m2[c];
                                }
                                members[k2] = true;
                                done[k2] = true;
                            }
                        }
                        if mask != [false; 4] {
                            let res = gather_multi(
                                bsrc,
                                w,
                                h,
                                x,
                                y,
                                rtap[k],
                                core.srt,
                                core.bokeh_edge,
                                mask,
                                core.edge_repeat,
                                patterns,
                                vogel_override,
                                &mut caches[k],
                            );
                            for m in 0..3 {
                                if members[m] {
                                    g[m] = res;
                                }
                            }
                        }
                    }
                    let mut rgb = [0.0f32; 3];
                    for (c, v) in rgb.iter_mut().enumerate() {
                        let mut val = 0.0f32;
                        for k in 0..3 {
                            let wgt = core.wnorm[k][c];
                            if wgt == 0.0 {
                                continue;
                            }
                            val += wgt * g[k][c];
                        }
                        *v = val;
                    }
                    // Alpha: mid tap, no colour decomposition, from
                    // the un-boosted source.
                    let a = if !want_alpha {
                        0.0
                    } else if alpha_fused {
                        g[1][3]
                    } else {
                        gather_multi(
                            src,
                            w,
                            h,
                            x,
                            y,
                            rtap[1],
                            core.srt,
                            core.bokeh_edge,
                            [false, false, false, true],
                            core.edge_repeat,
                            patterns,
                            vogel_override,
                            &mut caches[3],
                        )[3]
                    };
                    let (mut r, mut g, mut b) = (rgb[0], rgb[1], rgb[2]);
                    if core.boosted {
                        r = unapply_boost(r, core.gamma, core.pivot);
                        g = unapply_boost(g, core.gamma, core.pivot);
                        b = unapply_boost(b, core.gamma, core.pivot);
                    }
                    *o = FPix { r, g, b, a };
                }
            }
        },
    );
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

/// Rows per parallel item of the per-pixel passes.
const ROWS_PER_ITEM: usize = 8;

/// Accumulate one bin's layer row into an output row: for each
/// (tap, colour weight) of the channel, the hat weight of this bin
/// ((1 - t) at the lower bracket bin, t at the upper). Per-pixel
/// order (bins ascending, taps ascending) matches the original.
#[allow(clippy::too_many_arguments)]
fn accumulate_row<V: Sample>(
    dst: &mut [f32],
    vals: &[V],
    row_off: usize,
    bin: usize,
    taps: &[(usize, f32)],
    tk: &[Vec<u8>; 3],
    tt: &[Vec<f32>; 3],
) {
    let w = dst.len();
    let vals = &vals[..w];
    for &(j, wgt) in taps {
        let ks = &tk[j][row_off..row_off + w];
        let ts = &tt[j][row_off..row_off + w];
        for x in 0..w {
            let k = ks[x] as usize;
            let f = if k == bin {
                1.0 - ts[x]
            } else if k + 1 == bin {
                ts[x]
            } else {
                continue;
            };
            dst[x] += f * wgt * vals[x].to_f32();
        }
    }
}

/// The layered FFT engine (the original's `fft_layered_blur`,
/// restructured for speed — see PERF_REPORT.md): f32 batched real
/// 2-D transforms; kernel spectra built directly from the disc's
/// taps; each bin's inverse fused with the multiply, the crop and
/// the accumulation; only the rows (and bins) some pixel actually
/// weights are transformed back; a constant input alpha is blurred
/// analytically.
fn fft_layered_blur(
    src: &[FPix],
    amount: &[f32],
    w: usize,
    h: usize,
    core: &Core,
    workers: usize,
) -> Vec<FPix> {
    if fft_f32_is_safe(src, core) {
        fft_layered_impl::<f32>(src, amount, w, h, core, workers)
    } else {
        fft_layered_impl::<f64>(src, amount, w, h, core, workers)
    }
}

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
fn fft_f32_is_safe(src: &[FPix], core: &Core) -> bool {
    if core.boosted {
        return false;
    }
    src.iter()
        .all(|p| p.r.abs() <= 16.0 && p.g.abs() <= 16.0 && p.b.abs() <= 16.0)
}

#[allow(clippy::needless_range_loop)]
fn fft_layered_impl<T: Sample>(
    src: &[FPix],
    amount: &[f32],
    w: usize,
    h: usize,
    core: &Core,
    workers: usize,
) -> Vec<FPix> {
    let n = w * h;
    let bin_ratio = if core.bin_ratio > 1.01 {
        core.bin_ratio
    } else {
        1.4
    };
    let d = core.dispersion;
    let tap_radii = |i: usize| -> [f32; 3] {
        let rg = amount[i].max(0.0) * core.max_radius;
        [(rg * (1.0 - d)).max(0.0), rg, (rg * (1.0 + d)).max(0.0)]
    };

    // Channel planes: boosted RGB, un-boosted alpha.
    let mut planes: [Vec<f32>; 4] = [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    {
        let ptrs = planes.each_mut().map(|p| SyncPtr::new(p));
        par_for(
            h.div_ceil(ROWS_PER_ITEM),
            workers,
            || (),
            |_, item| {
                let y0 = item * ROWS_PER_ITEM;
                let y1 = (y0 + ROWS_PER_ITEM).min(h);
                let (o, len) = (y0 * w, (y1 - y0) * w);
                // SAFETY: rows y0..y1 belong to this item.
                let dst = ptrs.map(|p| unsafe { p.slice(o, len) });
                let mut memo = BoostMemo::new(core.gamma, core.pivot);
                for (i, p) in src[o..o + len].iter().enumerate() {
                    let (r, g, b) = if core.boosted {
                        (memo.get(p.r), memo.get(p.g), memo.get(p.b))
                    } else {
                        (p.r, p.g, p.b)
                    };
                    dst[0][i] = r;
                    dst[1][i] = g;
                    dst[2][i] = b;
                    dst[3][i] = p.a;
                }
            },
        );
    }

    // Per-tap top radii and the overall top radius (max is exact
    // in any order, so a parallel reduction gives the same value),
    // and whether the input alpha is one constant.
    let a0 = planes[3][0];
    let blocks = h.div_ceil(ROWS_PER_ITEM);
    let mut block_stats = vec![([0.0f32; 3], true); blocks];
    {
        let pb = SyncPtr::new(&mut block_stats);
        par_for(
            blocks,
            workers,
            || (),
            |_, item| {
                let o0 = item * ROWS_PER_ITEM * w;
                let o1 = ((item + 1) * ROWS_PER_ITEM).min(h) * w;
                let mut top = [0.0f32; 3];
                for i in o0..o1 {
                    let r = tap_radii(i);
                    for j in 0..3 {
                        top[j] = top[j].max(r[j]);
                    }
                }
                let same = planes[3][o0..o1]
                    .iter()
                    .all(|&a| a.to_bits() == a0.to_bits());
                // SAFETY: entry `item` belongs to this item.
                unsafe { pb.slice(item, 1)[0] = (top, same) };
            },
        );
    }
    let mut r_top_tap = [0.0f32; 3];
    for (top, _) in &block_stats {
        for j in 0..3 {
            r_top_tap[j] = r_top_tap[j].max(top[j]);
        }
    }
    let alpha_const = block_stats.iter().all(|&(_, same)| same);
    let r_top = r_top_tap[0].max(r_top_tap[1]).max(r_top_tap[2]);
    let bins = compute_bins(r_top, bin_ratio);
    let kb = bins.len();

    // Brackets per pixel and tap (taps 0 inner, 1 mid, 2 outer; the
    // alpha tap is the mid tap's radius, so it shares its bracket),
    // and per-row masks of the bins carrying a non-zero hat weight.
    let mut tk: [Vec<u8>; 3] = [vec![0; n], vec![0; n], vec![0; n]];
    let mut tt: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut row_mask: [Vec<u64>; 3] = [vec![0; h], vec![0; h], vec![0; h]];
    {
        let pk = tk.each_mut().map(|v| SyncPtr::new(v));
        let pt = tt.each_mut().map(|v| SyncPtr::new(v));
        let pm = row_mask.each_mut().map(|v| SyncPtr::new(v));
        let bins = &bins;
        par_for(
            h.div_ceil(ROWS_PER_ITEM),
            workers,
            || (),
            |_, item| {
                let y0 = item * ROWS_PER_ITEM;
                let y1 = (y0 + ROWS_PER_ITEM).min(h);
                for y in y0..y1 {
                    // SAFETY: row y belongs to this item.
                    let ks = pk.map(|p| unsafe { p.slice(y * w, w) });
                    let ts = pt.map(|p| unsafe { p.slice(y * w, w) });
                    let mut masks = [0u64; 3];
                    for x in 0..w {
                        let r = tap_radii(y * w + x);
                        for j in 0..3 {
                            let (k, t) = bracket(r[j], bins);
                            ks[j][x] = k.min(255) as u8;
                            ts[j][x] = t;
                            if 1.0 - t != 0.0 {
                                masks[j] |= bin_bit(k);
                            }
                            if t != 0.0 {
                                masks[j] |= bin_bit(k + 1);
                            }
                        }
                    }
                    for j in 0..3 {
                        unsafe { pm[j].slice(y, 1)[0] = masks[j] };
                    }
                }
            },
        );
    }

    // (tap, weight) pairs per output channel; alpha is the mid tap
    // at weight 1, no colour decomposition.
    let chan_taps: [Vec<(usize, f32)>; 4] = std::array::from_fn(|c| {
        if c == 3 {
            vec![(1, 1.0)]
        } else {
            (0..3)
                .filter(|&j| core.wnorm[j][c] != 0.0)
                .map(|j| (j, core.wnorm[j][c]))
                .collect()
        }
    });
    let chan_rows: [Vec<u64>; 4] = std::array::from_fn(|c| {
        (0..h)
            .map(|y| {
                chan_taps[c]
                    .iter()
                    .fold(0u64, |m, &(j, _)| m | row_mask[j][y])
            })
            .collect()
    });
    let chan_bins: [u64; 4] = std::array::from_fn(|c| chan_rows[c].iter().fold(0, |m, &v| m | v));
    let chan_needs = |c: usize, k: usize| -> bool {
        !chan_taps[c].is_empty() && (k >= 64 || has_bin(chan_bins[c], k))
    };

    // Alpha: a constant input alpha a0 needs no transform — with
    // Edge Repeat the blurred plane is a0 everywhere (the kernel is
    // normalised); with zero padding it is a0 times the kernel mass
    // inside the frame, a summed-area lookup.

    // Padded FFT size (worst-case elliptic padding), as the original.
    let pad_x = if r_top > 0.0 {
        (r_top / core.srt).ceil() as usize + 1
    } else {
        0
    };
    let pad_y = if r_top > 0.0 {
        (r_top * core.srt).ceil() as usize + 1
    } else {
        0
    };
    let px = fft_good_size(w + 2 * pad_x);
    let py = fft_good_size(h + 2 * pad_y);

    // Which bins are real kernels (a degenerate kernel is the
    // identity, as is bin 0).
    let kernels: Vec<Option<DiscKernel>> = (0..kb)
        .map(|k| {
            if k == 0 || !(0..4).any(|c| chan_needs(c, k)) {
                None
            } else {
                let rk = bins[k];
                disc_kernel(rk / core.srt, rk * core.srt, core.bokeh_edge)
            }
        })
        .collect();
    let fft_chan = |c: usize| c < 3 || !alpha_const;
    let any_fft =
        (0..kb).any(|k| kernels[k].is_some() && (0..4).any(|c| fft_chan(c) && chan_needs(c, k)));
    let fft = if any_fft {
        Some(Rfft2::<T>::new(px, py))
    } else {
        None
    };

    // Forward-transform each channel once.
    let mut spectra: [Option<layer_fft::Spectrum<T>>; 4] = [None, None, None, None];
    if let Some(fft) = &fft {
        let xmap: Vec<Option<usize>> = (0..px)
            .map(|x| {
                let sx = x as i32 - pad_x as i32;
                if core.edge_repeat {
                    Some(clampi(sx, 0, w as i32 - 1) as usize)
                } else if (0..w as i32).contains(&sx) {
                    Some(sx as usize)
                } else {
                    None
                }
            })
            .collect();
        for c in 0..4 {
            if !fft_chan(c) || !(1..kb).any(|k| kernels[k].is_some() && chan_needs(c, k)) {
                continue;
            }
            let plane = &planes[c];
            spectra[c] = Some(fft.forward(
                |y, buf| {
                    let sy = y as i32 - pad_y as i32;
                    let sy = if core.edge_repeat {
                        clampi(sy, 0, h as i32 - 1)
                    } else {
                        sy
                    };
                    if !(0..h as i32).contains(&sy) {
                        buf.fill(T::ZERO);
                        return;
                    }
                    let srow = &plane[sy as usize * w..(sy as usize + 1) * w];
                    for (b, m) in buf.iter_mut().zip(xmap.iter()) {
                        *b = T::from_f32(m.map_or(0.0, |sx| srow[sx]));
                    }
                },
                workers,
            ));
        }
    }

    // Accumulate the output channels bin by bin.
    let mut out_ch: [Vec<f32>; 4] = [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let out_ptr = out_ch.each_mut().map(|v| SyncPtr::new(v));
    let mut t_store: [(Vec<T>, Vec<T>); 4] = std::array::from_fn(|_| (Vec::new(), Vec::new()));
    for k in 0..kb {
        let need: Vec<usize> = (0..4).filter(|&c| chan_needs(c, k)).collect();
        if need.is_empty() {
            continue;
        }
        let kern = kernels[k].as_ref();
        // Channels whose layer is a direct pass over rows: identity
        // bins (the source plane), and the constant alpha.
        let direct: Vec<usize> = need
            .iter()
            .copied()
            .filter(|&c| kern.is_none() || !fft_chan(c))
            .collect();
        if !direct.is_empty() {
            let sat = match (kern, alpha_const && !core.edge_repeat) {
                (Some(kd), true) => Some(kd.sat()),
                _ => None,
            };
            let (tk, tt) = (&tk, &tt);
            par_for(
                h.div_ceil(ROWS_PER_ITEM),
                workers,
                || vec![0.0f32; w],
                |vals, item| {
                    let y0 = item * ROWS_PER_ITEM;
                    let y1 = (y0 + ROWS_PER_ITEM).min(h);
                    for y in y0..y1 {
                        for &c in &direct {
                            if !has_bin(chan_rows[c][y], k) {
                                continue;
                            }
                            let row: &[f32] = match kern {
                                None => &planes[c][y * w..(y + 1) * w],
                                Some(kd) => {
                                    // Constant alpha, not transformed.
                                    match &sat {
                                        None => vals.fill(a0),
                                        Some(s) => {
                                            let sw = 2 * kd.irx + 2;
                                            let (irx, iry) = (kd.irx as i64, kd.iry as i64);
                                            let i0 = ((-iry).max(-(y as i64)) + iry) as usize;
                                            let i1 = (iry.min(h as i64 - 1 - y as i64) + iry + 1)
                                                as usize;
                                            for (x, v) in vals.iter_mut().enumerate() {
                                                let j0 = ((-irx).max(-(x as i64)) + irx) as usize;
                                                let j1 =
                                                    (irx.min(w as i64 - 1 - x as i64) + irx + 1)
                                                        as usize;
                                                let cov = s[i1 * sw + j1]
                                                    - s[i0 * sw + j1]
                                                    - s[i1 * sw + j0]
                                                    + s[i0 * sw + j0];
                                                *v = (a0 as f64 * cov) as f32;
                                            }
                                        }
                                    }
                                    vals
                                }
                            };
                            // SAFETY: row y of channel c belongs to this item.
                            let dst = unsafe { out_ptr[c].slice(y * w, w) };
                            accumulate_row(dst, row, y * w, k, &chan_taps[c], tk, tt);
                        }
                    }
                },
            );
        }
        // Transformed channels.
        let (Some(fft), Some(kd)) = (&fft, kern) else {
            continue;
        };
        let fch: Vec<usize> = need.iter().copied().filter(|&c| fft_chan(c)).collect();
        if fch.is_empty() {
            continue;
        }
        let kspec = fft.kernel_spectrum(&kd.quad, workers);
        let hw = fft.hw;
        let rows: Vec<Vec<usize>> = fch
            .iter()
            .map(|&c| {
                (0..h)
                    .filter(|&y| has_bin(chan_rows[c][y], k))
                    .map(|y| y + pad_y)
                    .collect()
            })
            .collect();
        // Compact column-pass output per channel, reused across bins
        // (every row read back is written first).
        for (ci, &c) in fch.iter().enumerate() {
            let need = rows[ci].len() * hw;
            if t_store[c].0.len() < need {
                t_store[c].0.resize(need, T::ZERO);
                t_store[c].1.resize(need, T::ZERO);
            }
        }
        let t_ptrs: Vec<(SyncPtr<T>, SyncPtr<T>)> = fch
            .iter()
            .map(|&c| {
                (
                    SyncPtr::new(&mut t_store[c].0),
                    SyncPtr::new(&mut t_store[c].1),
                )
            })
            .collect();
        let nstrips = fft.strips(hw);
        par_for(
            fch.len() * nstrips,
            workers,
            || fft.scratch(),
            |s, item| {
                let (ci, strip) = (item / nstrips, item % nstrips);
                let spec = spectra[fch[ci]].as_ref().expect("channel spectrum");
                fft.inverse_cols_strip(
                    spec,
                    &kspec,
                    strip,
                    &rows[ci],
                    t_ptrs[ci].0,
                    t_ptrs[ci].1,
                    s,
                );
            },
        );
        let items: Vec<usize> = rows.iter().map(|r| fft.row_items(r.len())).collect();
        let total: usize = items.iter().sum();
        let (tk, tt) = (&tk, &tt);
        let t_planes: Vec<(&[T], &[T])> = fch
            .iter()
            .map(|&c| (&t_store[c].0[..], &t_store[c].1[..]))
            .collect();
        let t_planes = &t_planes;
        par_for(
            total,
            workers,
            || fft.scratch(),
            |s, mut item| {
                let mut ci = 0;
                while item >= items[ci] {
                    item -= items[ci];
                    ci += 1;
                }
                let c = fch[ci];
                let (tr, ti) = &t_planes[ci];
                let rows_c = &rows[ci];
                fft.inverse_rows_item(tr, ti, rows_c.len(), item, s, |p, row| {
                    let y = rows_c[p] - pad_y;
                    // SAFETY: each compact row (an image row) is handed to
                    // exactly one item.
                    let dst = unsafe { out_ptr[c].slice(y * w, w) };
                    accumulate_row(dst, &row[pad_x..pad_x + w], y * w, k, &chan_taps[c], tk, tt);
                });
            },
        );
    }

    // Un-boost and write out.
    let mut out = vec![FPix::default(); n];
    par_rows(&mut out, w, ROWS_PER_ITEM, workers, |first_row, chunk| {
        let o = first_row * w;
        for (i, p) in chunk.iter_mut().enumerate() {
            let j = o + i;
            let (mut r, mut g, mut b) = (out_ch[0][j], out_ch[1][j], out_ch[2][j]);
            if core.boosted && !(core.defer_unboost && out_ch[3][j] == 1.0) {
                r = unapply_boost(r, core.gamma, core.pivot);
                g = unapply_boost(g, core.gamma, core.pivot);
                b = unapply_boost(b, core.gamma, core.pivot);
            }
            *p = FPix {
                r,
                g,
                b,
                a: out_ch[3][j],
            };
        }
    });
    out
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

/// isolateHighlight (Gather.hlsl): the premultiplied colour,
/// masked to the highlights above the boost pivot by a smoothstep
/// of the straight luminance. Input is the boosted linear image,
/// exactly as on the YMM4 path (its boost runs before the gather).
fn isolate_highlight(p: &FPix, pivot: f32) -> FPix {
    if p.a <= 1e-6 {
        return FPix::default();
    }
    let lum = luma709(p.r / p.a, p.g / p.a, p.b / p.a);
    let start = pivot.max(0.05);
    let mut mask = clamp01((lum - start) / (1.0 - start).max(0.05));
    mask = mask * mask * (3.0 - 2.0 * mask);
    FPix {
        r: p.r * mask,
        g: p.g * mask,
        b: p.b * mask,
        a: p.a,
    }
}

// ---------------------------------------------------------------------
// The render entry points.
// ---------------------------------------------------------------------

/// `linear_to_srgb(unapply_boost(v))` with one `pow` instead of two
/// above the sRGB toe: `1.055 (p (v/p)^(1/g))^(1/2.4) - 0.055 =
/// 1.055 p^(1/2.4) (v/p)^(1/(2.4 g)) - 0.055`. Same function, f32
/// rounding apart (~1e-7). Used on opaque pixels of the FFT path
/// without emphasis, where the un-boosted value is not needed.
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

/// Straight input pixel -> sanitised premultiplied FPix.
fn to_premul(p: &[f32; 4]) -> FPix {
    let a = sanitize(p[3], 0.0, 1.0, 0.0);
    FPix {
        r: finite_or_zero(p[0]) * a,
        g: finite_or_zero(p[1]) * a,
        b: finite_or_zero(p[2]) * a,
        a,
    }
}

/// Premultiplied FPix -> straight output pixel (the original's
/// un-premultiply: alpha 1 exact, alpha <= 1e-6 has no colour).
fn to_straight(p: &FPix) -> [f32; 4] {
    let a = clamp01(finite_or_zero(p.a));
    if a == 1.0 {
        return [
            finite_or_zero(p.r),
            finite_or_zero(p.g),
            finite_or_zero(p.b),
            1.0,
        ];
    }
    if a <= 1e-6 {
        return [0.0, 0.0, 0.0, a];
    }
    [
        finite_or_zero(p.r) / a,
        finite_or_zero(p.g) / a,
        finite_or_zero(p.b) / a,
        a,
    ]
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
    // One worker pool for the whole render (see layer_fft::with_pool).
    with_pool(workers, || render_pooled(s, input, depth, origin, workers))
}

fn render_pooled(
    s: &Settings,
    input: &Image,
    depth: Option<(&Image, (i32, i32))>,
    origin: (i32, i32),
    workers: usize,
) -> Image {
    let (w, h) = (input.width, input.height);
    let n = w * h;
    let resolved = Resolved::from(s);

    // 1. Straight -> premultiplied, then Linear Light conversion
    // (row-parallel: every pixel is independent).
    let mut src: Vec<FPix> = vec![FPix::default(); n];
    par_rows(
        &mut src,
        w.max(1),
        ROWS_PER_ITEM,
        workers,
        |first_row, chunk| {
            let o = first_row * w;
            let len = chunk.len();
            for (p, ip) in chunk.iter_mut().zip(&input.pixels[o..o + len]) {
                *p = to_premul(ip);
                if s.linear_light {
                    if p.a > 1e-6 {
                        let inv = 1.0 / p.a;
                        p.r = srgb_to_linear_px(p.r * inv) * p.a;
                        p.g = srgb_to_linear_px(p.g * inv) * p.a;
                        p.b = srgb_to_linear_px(p.b * inv) * p.a;
                    } else {
                        p.r = 0.0;
                        p.g = 0.0;
                        p.b = 0.0;
                    }
                }
            }
        },
    );

    // 2. Focus map.
    let depth_luma = depth.map(|(img, rel)| build_depth_luma(img, rel, w, h));
    let center = (
        s.focus_center.0 - origin.0 as f32,
        s.focus_center.1 - origin.1 as f32,
    );
    let amount = build_focus_map(s, &resolved, w, h, center, depth_luma.as_deref(), workers);

    if s.show_map {
        let pixels = input
            .pixels
            .iter()
            .zip(amount.iter())
            .map(|(p, &a)| [a, a, a, sanitize(p[3], 0.0, 1.0, 0.0)])
            .collect();
        return Image::new(w, h, pixels);
    }

    // 3-4. The blur.
    let mut core = Core::from_settings(s, &resolved);
    let strength = clampf(s.bokeh_emphasis, 0.0, 2.0);
    let emphasis_on = strength > 0.0 && s.max_radius >= 0.5;
    let fused = (s.linear_light && core.boosted && !emphasis_on && effective_radius(&core) >= 8.0)
        .then(|| FusedEncode::new(core.gamma, core.pivot));
    core.defer_unboost = fused.is_some();
    let patterns = Patterns::new(core.bokeh_edge);
    let mut out = spectral_blur(&src, &amount, w, h, &core, &patterns, None, workers);

    // 5. Bokeh emphasis: isolate the highlights of the boosted
    // image, blur them at the mid radius, un-boost, and screen
    // the straight colours over the result (Gather.hlsl's
    // enhanced composite). Skipped entirely at 0, where the
    // render is the AE original's.
    if emphasis_on {
        // Highlight isolation of the boosted image (row-parallel).
        let mut highlight_img = vec![FPix::default(); n];
        par_rows(
            &mut highlight_img,
            w.max(1),
            ROWS_PER_ITEM,
            workers,
            |first_row, chunk| {
                let o = first_row * w;
                let len = chunk.len();
                let mut memo = BoostMemo::new(core.gamma, core.pivot);
                for (d, p) in chunk.iter_mut().zip(&src[o..o + len]) {
                    let bp = if core.boosted { memo.pix(p) } else { *p };
                    *d = isolate_highlight(&bp, core.pivot);
                }
            },
        );
        let hcore = core.highlight();
        // The layer's alpha is never read, so its gather is skipped;
        // footprints that see no highlight are exactly zero.
        let zeros = ZeroSat::new(&highlight_img, w, h);
        let layer = gather_blur(
            &highlight_img,
            &amount,
            w,
            h,
            &hcore,
            &patterns,
            Some(s.quality.vogel_count()),
            false,
            Some(&zeros),
            workers,
        );
        par_rows(
            &mut out,
            w.max(1),
            ROWS_PER_ITEM,
            workers,
            |first_row, chunk| {
                let o0 = first_row * w;
                for (j, op) in chunk.iter_mut().enumerate() {
                    let i = o0 + j;
                    if amount[i] <= 0.0 {
                        continue;
                    }
                    let a = op.a;
                    if a <= 1e-6 {
                        *op = FPix {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        };
                        continue;
                    }
                    let mut lp = layer[i];
                    if core.boosted {
                        lp.r = unapply_boost(lp.r, core.gamma, core.pivot);
                        lp.g = unapply_boost(lp.g, core.gamma, core.pivot);
                        lp.b = unapply_boost(lp.b, core.gamma, core.pivot);
                    }
                    let inv = 1.0 / a;
                    let base = [op.r * inv, op.g * inv, op.b * inv];
                    let bok = [
                        clamp01(lp.r * strength * inv),
                        clamp01(lp.g * strength * inv),
                        clamp01(lp.b * strength * inv),
                    ];
                    op.r = (1.0 - (1.0 - base[0]) * (1.0 - bok[0])) * a;
                    op.g = (1.0 - (1.0 - base[1]) * (1.0 - bok[1])) * a;
                    op.b = (1.0 - (1.0 - base[2]) * (1.0 - bok[2])) * a;
                }
            },
        );
    }

    // 6. Inverse Linear Light, then un-premultiply (row-parallel).
    let mut pixels = vec![[0.0f32; 4]; n];
    par_rows(
        &mut pixels,
        w.max(1),
        ROWS_PER_ITEM,
        workers,
        |first_row, chunk| {
            let o = first_row * w;
            let len = chunk.len();
            for (op, p) in chunk.iter_mut().zip(&out[o..o + len]) {
                let mut p = *p;
                if let (Some(f), true) = (&fused, p.a == 1.0) {
                    // Still boosted (deferred by the FFT engine).
                    *op = [f.encode(p.r), f.encode(p.g), f.encode(p.b), 1.0];
                    continue;
                }
                if s.linear_light {
                    if p.a > 1e-6 {
                        let inv = 1.0 / p.a;
                        p.r = linear_to_srgb(p.r * inv) * p.a;
                        p.g = linear_to_srgb(p.g * inv) * p.a;
                        p.b = linear_to_srgb(p.b * inv) * p.a;
                    } else {
                        p.r = 0.0;
                        p.g = 0.0;
                        p.b = 0.0;
                    }
                }
                *op = to_straight(&p);
            }
        },
    );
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
        let img = busy(96, 72);
        let src: Vec<FPix> = img.pixels.iter().map(to_premul).collect();
        let amount: Vec<f32> = (0..96 * 72).map(|i| (i % 96) as f32 / 95.0).collect();
        for edge_repeat in [true, false] {
            let s = Settings {
                hi_boost: 0.0,
                max_radius: 12.0,
                dispersion: 0.3,
                edge_repeat,
                ..Settings::default()
            };
            let core = Core::from_settings(&s, &Resolved::from(&s));
            assert!(fft_f32_is_safe(&src, &core));
            let a = fft_layered_impl::<f32>(&src, &amount, 96, 72, &core, 2);
            let b = fft_layered_impl::<f64>(&src, &amount, 96, 72, &core, 3);
            for (p, q) in a.iter().zip(&b) {
                for c in 0..4 {
                    assert!((p.ch(c) - q.ch(c)).abs() < 2e-5, "{p:?} vs {q:?}");
                }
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
