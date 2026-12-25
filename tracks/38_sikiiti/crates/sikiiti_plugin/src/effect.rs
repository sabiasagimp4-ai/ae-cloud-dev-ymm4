//! Sikiiti: binarize the whole frame by one of 15 per-pixel
//! metrics — a pixel whose metric reaches the Threshold becomes
//! opaque white, every other pixel becomes transparent black
//! (RGB and alpha are both binary). A faithful Rust port of the
//! author's own `Sa_sikiiti` (After Effects, C++
//! `ColorThreshold.cpp` + `ColorMetrics.cpp`; the canonical copy
//! is the performance-optimized one in `Sa_Plugins/projects/
//! Sa_sikiiti/`, whose formulas are identical to the standalone
//! repo's — only the integer fast paths and the Lab lookup cache
//! differ, and those are bit-equal to the normalized formulas).
//!
//! The metric is `ColorThreshold_ComputeMetric`, transcribed
//! formula for formula, in f64 exactly as the C++ computes it
//! ([`compute_metric`] is that reference). Rendering decides on
//! an f32 fast path instead (see `decide_fast`): same formulas in
//! f32, Lab read from lookup tables, Distance decided on squared
//! distances -- decisions can differ from the f64 reference only
//! for pixels within ~1e-6 of the threshold, the same licence the
//! original's own optimized fast paths take.
//!
//! - the decision is `metric >= threshold` (the C++ float path;
//!   its integer fast paths are the same comparison rewritten to
//!   avoid the division — for Distance, squared distances against
//!   `(1 - threshold)^2 * 3 * max^2`, which is the same boundary),
//!   flipped by Invert.
//! - Hue keeps the original's discontinuity: hue is a circular
//!   quantity cut at red, so red hues sit at both 0 and 1. That
//!   is the original's behaviour, not a bug to fix.
//! - Lightness (Lab) linearizes sRGB with the standard broken
//!   line (0.04045 boundary, exponent 2.4), takes Y with the
//!   0.2126729 / 0.7151522 / 0.0721750 row, and applies the CIE
//!   f(t) with epsilon = 216/24389 and kappa = 24389/27.
//!
//! Host independent (straight, normalized RGBA) so it can be unit
//! tested and previewed without After Effects. Input values are
//! made finite first (NaN is 0, per the repo's alpha contract);
//! the colour itself is otherwise fed to the metric raw, so HDR
//! values behave as the formulas say (a luminance above 1 simply
//! passes every threshold).
//!
//! Differences from the C++ original, by design of this repo:
//! the original reads AE's buffers directly and supports only
//! 8/16 bpc (32 bpc float was deliberately left out upstream
//! because it needs SmartFX); this port follows the repo's alpha
//! contract — straight RGBA at every depth, 32 bpc included —
//! and judges the metric on the straight colour. The output
//! values are the original's: kept = all channels max, dropped
//! = all channels 0.
//!
//! The effect is pixel-independent (the original declares
//! PF_OutFlag_PIX_INDEPENDENT), so a partial render is a crop of
//! the whole result by construction.
//!
//! Determinism: the only transcendentals are the sRGB
//! linearization's `pow` (through `ae_detmath`) and the Lab cube
//! root (`ae_color::cbrt`, a fixed Newton iteration); the lookup
//! tables are built from those same formulas, and all remaining
//! arithmetic runs in a fixed order, so the preview and the .aex
//! agree bit for bit, and every output pixel is computed
//! independently of the row chunking.

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::from_bgra8;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Threshold as a fraction (the AE slider's 0 %).
pub const MIN_THRESHOLD: f32 = 0.0;
/// Largest Threshold as a fraction (the AE slider's 100 %).
pub const MAX_THRESHOLD: f32 = 1.0;

/// The 15 metrics, in the original popup's order. Discriminants
/// are the 1-based AE popup values (the C++ `ThresholdMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Alpha = 1,
    Luminance = 2,
    Red = 3,
    Green = 4,
    Blue = 5,
    RgbAverage = 6,
    RgbMax = 7,
    RgbMin = 8,
    Saturation = 9,
    Hue = 10,
    ValueHsv = 11,
    LightnessHsl = 12,
    LightnessLab = 13,
    Chroma = 14,
    DistanceFromColor = 15,
}

impl Mode {
    /// Popup labels in AE order (popup values are 1-based); the
    /// original's `COLORTHRESHOLD_MODE_CHOICES`, verbatim.
    pub const LABELS: [&'static str; 15] = [
        "Alpha",
        "Luminance",
        "Red",
        "Green",
        "Blue",
        "RGB Average",
        "RGB Max",
        "RGB Min",
        "Saturation",
        "Hue",
        "Value (HSV)",
        "Lightness (HSL)",
        "Lightness (Lab)",
        "Chroma",
        "Distance from Color",
    ];

    /// The default popup value. The original starts at Alpha
    /// (`CTMode_ALPHA`), which turns every opaque image solid
    /// white; Luminance shows a black-and-white picture at once.
    pub const DEFAULT: Self = Mode::Luminance;

    /// From a 1-based AE popup value; anything else is the default.
    pub fn from_popup(value: i32) -> Self {
        match value {
            1 => Mode::Alpha,
            2 => Mode::Luminance,
            3 => Mode::Red,
            4 => Mode::Green,
            5 => Mode::Blue,
            6 => Mode::RgbAverage,
            7 => Mode::RgbMax,
            8 => Mode::RgbMin,
            9 => Mode::Saturation,
            10 => Mode::Hue,
            11 => Mode::ValueHsv,
            12 => Mode::LightnessHsl,
            13 => Mode::LightnessLab,
            14 => Mode::Chroma,
            15 => Mode::DistanceFromColor,
            _ => Mode::DEFAULT,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Which metric judges each pixel.
    pub mode: Mode,
    /// The threshold as a fraction (AE slider percent / 100).
    pub threshold: f32,
    /// The reference colour of Distance from Color, straight RGB
    /// in 0..1. Unused by the other modes.
    pub target: [f32; 3],
    /// Flip the decision.
    pub invert: bool,
}

impl Default for Settings {
    /// The original's parameter defaults (Threshold 50 %, Target
    /// Color white, Invert off), but for the Mode: see
    /// [`Mode::DEFAULT`].
    fn default() -> Self {
        Self {
            mode: Mode::DEFAULT,
            threshold: 0.5,
            target: [1.0, 1.0, 1.0],
            invert: false,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to
    /// the defaults.
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        Self {
            mode: self.mode,
            threshold: sanitize(self.threshold, MIN_THRESHOLD, MAX_THRESHOLD, d.threshold),
            target: [
                sanitize(self.target[0], 0.0, 1.0, d.target[0]),
                sanitize(self.target[1], 0.0, 1.0, d.target[1]),
                sanitize(self.target[2], 0.0, 1.0, d.target[2]),
            ],
            invert: self.invert,
        }
    }
}

// ---------------------------------------------------------------------------
// The metric (ColorMetrics.cpp, transcribed)

fn clamp01(value: f64) -> f64 {
    value.max(0.0).min(1.0)
}

/// The sRGB electro-optical transfer function, as the C++ has it.
fn srgb_to_linear(value: f64) -> f64 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ae_detmath::pow((value + 0.055) / 1.055, 2.4)
    }
}

/// CIE L* / 100 of a linear-RGB colour (the C++'s
/// `LabLightnessLinear`).
fn lab_lightness_linear(red: f64, green: f64, blue: f64) -> f64 {
    let y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue;
    const EPSILON: f64 = 216.0 / 24389.0;
    const KAPPA: f64 = 24389.0 / 27.0;
    let f = if y > EPSILON {
        ae_color::cbrt(y)
    } else {
        (KAPPA * y + 16.0) / 116.0
    };
    clamp01((116.0 * f - 16.0) / 100.0)
}

/// `ColorThreshold_ComputeMetric`: the pixel's quantity under
/// `mode`, normalized to 0..1 (Hue and Lab are mapped into that
/// range inside, as in the original). All inputs are normalized
/// stored values; the arithmetic is f64, as in the C++.
pub fn compute_metric(mode: Mode, r: f64, g: f64, b: f64, a: f64, target: [f64; 3]) -> f64 {
    let max_rgb = r.max(g).max(b);
    let min_rgb = r.min(g).min(b);
    match mode {
        Mode::Alpha => a,
        Mode::Luminance => 0.2126 * r + 0.7152 * g + 0.0722 * b,
        Mode::Red => r,
        Mode::Green => g,
        Mode::Blue => b,
        Mode::RgbAverage => (r + g + b) / 3.0,
        Mode::RgbMax => max_rgb,
        Mode::RgbMin => min_rgb,
        Mode::Saturation => {
            if max_rgb == 0.0 {
                0.0
            } else {
                (max_rgb - min_rgb) / max_rgb
            }
        }
        Mode::Hue => {
            let delta = max_rgb - min_rgb;
            if delta == 0.0 {
                return 0.0;
            }
            let mut hue = if max_rgb == r {
                let h = (g - b) / delta;
                if h < 0.0 {
                    h + 6.0
                } else {
                    h
                }
            } else if max_rgb == g {
                (b - r) / delta + 2.0
            } else {
                (r - g) / delta + 4.0
            };
            hue /= 6.0;
            hue
        }
        Mode::ValueHsv => max_rgb,
        Mode::LightnessHsl => (max_rgb + min_rgb) / 2.0,
        Mode::LightnessLab => {
            lab_lightness_linear(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))
        }
        Mode::Chroma => max_rgb - min_rgb,
        Mode::DistanceFromColor => {
            let dr = r - target[0];
            let dg = g - target[1];
            let db = b - target[2];
            let distance = (dr * dr + dg * dg + db * db).sqrt();
            clamp01(1.0 - distance / 3.0f64.sqrt())
        }
    }
}

/// The per-pixel decision (the C++'s `ColorThreshold_Decide`):
/// keep when the metric reaches the threshold, flipped by Invert.
pub fn decide(settings: &Settings, r: f64, g: f64, b: f64, a: f64) -> bool {
    let target = [
        settings.target[0] as f64,
        settings.target[1] as f64,
        settings.target[2] as f64,
    ];
    let keep = compute_metric(settings.mode, r, g, b, a, target) >= settings.threshold as f64;
    keep != settings.invert
}

// ---------------------------------------------------------------------------
// Fast decision path (rendering)
//
// `compute_metric` above stays the f64 reference, transcribed from
// the C++ formula for formula. Rendering decides with the f32 path
// below instead, for speed:
//
// - Every mode's arithmetic is redone in f32. The decision can only
//   differ from the f64 reference for pixels whose metric sits
//   within ~1e-6 of the threshold -- the same order of deviation
//   the original's own integer fast paths accept.
// - Lightness (Lab) reads the sRGB linearization and the CIE f
//   curve from lookup tables with linear interpolation (the
//   original's optimized build likewise cached Lab lookups). The
//   tables span [0, 4] so HDR highlights stay fast; inputs beyond
//   them take the exact f64 formulas, so behaviour is unchanged.
//   Worst-case metric error is ~2e-6.
// - Distance from Color compares squared distances against
//   3 * (1 - threshold)^2, the same boundary without the square
//   root (again mirroring the original's integer path).

/// The Lab lookup tables span [0, LAB_LUT_MAX] -- past 1.0, so
/// ordinary HDR highlights stay on the fast path too -- with
/// LAB_LUT_STEPS intervals (one step is 1/1024; both curves are
/// smooth enough that the interpolation error stays ~1e-6, and a
/// 16 KiB table stays cache-resident, which a finer one does not).
const LAB_LUT_MAX: f32 = 4.0;
const LAB_LUT_STEPS: usize = 4096;

/// sRGB -> linear for inputs in [0, LAB_LUT_MAX], from the exact
/// formula.
fn srgb_lut() -> &'static [f32; LAB_LUT_STEPS + 1] {
    static LUT: std::sync::OnceLock<[f32; LAB_LUT_STEPS + 1]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        core::array::from_fn(|i| {
            srgb_to_linear(i as f64 * LAB_LUT_MAX as f64 / LAB_LUT_STEPS as f64) as f32
        })
    })
}

/// CIE L* / 100 for Y in [0, LAB_LUT_MAX], from the exact formula.
fn lab_lstar_lut() -> &'static [f32; LAB_LUT_STEPS + 1] {
    static LUT: std::sync::OnceLock<[f32; LAB_LUT_STEPS + 1]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        core::array::from_fn(|i| {
            let y = i as f64 * LAB_LUT_MAX as f64 / LAB_LUT_STEPS as f64;
            const EPSILON: f64 = 216.0 / 24389.0;
            const KAPPA: f64 = 24389.0 / 27.0;
            let f = if y > EPSILON {
                ae_color::cbrt(y)
            } else {
                (KAPPA * y + 16.0) / 116.0
            };
            clamp01((116.0 * f - 16.0) / 100.0) as f32
        })
    })
}

/// Linear-interpolated table read; `x` must be in [0, LAB_LUT_MAX].
#[inline(always)]
fn lut_lookup(lut: &[f32; LAB_LUT_STEPS + 1], x: f32) -> f32 {
    let pos = x * (LAB_LUT_STEPS as f32 / LAB_LUT_MAX);
    let idx = (pos as usize).min(LAB_LUT_STEPS - 1);
    let frac = pos - idx as f32;
    lut[idx] + (lut[idx + 1] - lut[idx]) * frac
}

#[inline(always)]
fn srgb_to_linear_fast(lut: &[f32; LAB_LUT_STEPS + 1], value: f32) -> f32 {
    if value <= 0.04045 {
        // The exact formula's linear segment (also covers every
        // negative input): a division, no table needed.
        (value as f64 / 12.92) as f32
    } else if value <= LAB_LUT_MAX {
        lut_lookup(lut, value)
    } else {
        srgb_to_linear(value as f64) as f32
    }
}

/// The two Lab lookup tables, fetched once per render (not per
/// pixel -- the OnceLock access is not free at 2M pixels a frame).
type LabLuts = (
    &'static [f32; LAB_LUT_STEPS + 1],
    &'static [f32; LAB_LUT_STEPS + 1],
);

#[inline(always)]
fn lab_lightness_fast(luts: LabLuts, r: f32, g: f32, b: f32) -> f32 {
    let y = 0.2126729 * srgb_to_linear_fast(luts.0, r)
        + 0.7151522 * srgb_to_linear_fast(luts.0, g)
        + 0.0721750 * srgb_to_linear_fast(luts.0, b);
    if (0.0..=LAB_LUT_MAX).contains(&y) {
        lut_lookup(luts.1, y)
    } else {
        lab_lightness_linear(
            srgb_to_linear(r as f64),
            srgb_to_linear(g as f64),
            srgb_to_linear(b as f64),
        ) as f32
    }
}

/// The f32 counterpart of [`compute_metric`] (Distance from Color
/// excluded; it is decided from the squared distance instead).
#[inline(always)]
fn compute_metric_fast(
    mode: Mode,
    luts: LabLuts,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    target: [f32; 3],
) -> f32 {
    let max_rgb = r.max(g).max(b);
    let min_rgb = r.min(g).min(b);
    match mode {
        Mode::Alpha => a,
        Mode::Luminance => 0.2126 * r + 0.7152 * g + 0.0722 * b,
        Mode::Red => r,
        Mode::Green => g,
        Mode::Blue => b,
        Mode::RgbAverage => (r + g + b) / 3.0,
        Mode::RgbMax => max_rgb,
        Mode::RgbMin => min_rgb,
        Mode::Saturation => {
            if max_rgb == 0.0 {
                0.0
            } else {
                (max_rgb - min_rgb) / max_rgb
            }
        }
        Mode::Hue => {
            let delta = max_rgb - min_rgb;
            if delta == 0.0 {
                return 0.0;
            }
            let hue = if max_rgb == r {
                let h = (g - b) / delta;
                if h < 0.0 {
                    h + 6.0
                } else {
                    h
                }
            } else if max_rgb == g {
                (b - r) / delta + 2.0
            } else {
                (r - g) / delta + 4.0
            };
            hue / 6.0
        }
        Mode::ValueHsv => max_rgb,
        Mode::LightnessHsl => (max_rgb + min_rgb) / 2.0,
        Mode::LightnessLab => lab_lightness_fast(luts, r, g, b),
        Mode::Chroma => max_rgb - min_rgb,
        Mode::DistanceFromColor => {
            // Unreachable in the render path (decided from the
            // squared distance); kept formula-true for completeness.
            let dr = r - target[0];
            let dg = g - target[1];
            let db = b - target[2];
            let distance = (dr * dr + dg * dg + db * db).sqrt();
            (1.0 - distance / 3.0f32.sqrt()).clamp(0.0, 1.0)
        }
    }
}

/// The fast counterpart of [`decide`], used by the render loop.
#[inline(always)]
fn decide_fast(settings: &Settings, luts: LabLuts, r: f32, g: f32, b: f32, a: f32) -> bool {
    let threshold = settings.threshold;
    let keep = if settings.mode == Mode::DistanceFromColor {
        if threshold <= 0.0 {
            // The clamped metric is always >= 0.
            true
        } else {
            let dr = r - settings.target[0];
            let dg = g - settings.target[1];
            let db = b - settings.target[2];
            let bound = 1.0 - threshold;
            dr * dr + dg * dg + db * db <= 3.0 * bound * bound
        }
    } else {
        compute_metric_fast(settings.mode, luts, r, g, b, a, settings.target) >= threshold
    };
    keep != settings.invert
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, workers)
}

/// `region` of the result. The effect is pixel-independent, so
/// this is the same pixels as [`render`], cropped.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    let judge = Judge::new(settings);
    // SAFETY: `row` writes every pixel of its row.
    let out = unsafe {
        new_rows(w * h, w, 32, workers, |y0, rows| {
            for (dy, row) in rows.chunks_exact_mut(w).enumerate() {
                judge.row(&input.pixels[(y0 + dy) * w..][..w], row);
            }
        })
    };
    Image::new(w, h, out)
}

/// [`render`] of a premultiplied BGRA8 frame (`stride` bytes per row)
/// straight into another one: the bytes of decoding, rendering and
/// encoding it with `ae_plugin_kit::host_pixels`, without the images in
/// between.
pub fn render_bgra8(
    settings: Settings,
    (input, in_stride): (&[u8], usize),
    (out, out_stride): (&mut [u8], usize),
    width: usize,
    height: usize,
) {
    let judge = Judge::new(settings);
    let workers = workers_for(width * height, 65_536, DEFAULT_MAX_WORKERS);
    par_rows(out, out_stride, 32, workers, |y0, rows| {
        for (y, row) in (y0..height).zip(rows.chunks_mut(out_stride)) {
            judge.row_bgra8(&input[y * in_stride..][..width * 4], &mut row[..width * 4]);
        }
    });
}

/// The settings prepared for rows of pixels.
struct Judge {
    settings: Settings,
    luts: LabLuts,
    lab: LabBytes,
}

/// Lightness (Lab) of opaque 8-bit pixels.
struct LabBytes {
    /// Each byte's share of the luminance Y, for R, G and B.
    light: [[f32; 256]; 3],
    /// A pixel below the first Y surely fails, one from the second on
    /// surely passes; in between the curve has to be read.
    band: [f32; 2],
}

impl LabBytes {
    fn new(luts: LabLuts, threshold: f32) -> Self {
        let step = LAB_LUT_MAX / LAB_LUT_STEPS as f32;
        // The margin covers the rounding of the interpolation.
        let fails = |i: usize| luts.1[i].max(luts.1[i + 1]) * 1.00001 < threshold;
        let passes = |i: usize| luts.1[i].min(luts.1[i + 1]) * 0.99999 >= threshold;
        let lo = (0..LAB_LUT_STEPS).find(|&i| !fails(i));
        let hi = (0..LAB_LUT_STEPS).rfind(|&i| !passes(i));
        Self {
            light: [0.2126729, 0.7151522, 0.0721750].map(|w| {
                std::array::from_fn(|c| w * srgb_to_linear_fast(luts.0, c as f32 / 255.0))
            }),
            band: [
                lo.unwrap_or(LAB_LUT_STEPS) as f32 * step,
                hi.map_or(0, |i| i + 1) as f32 * step,
            ],
        }
    }
}

impl Judge {
    fn new(settings: Settings) -> Self {
        let s = settings.sanitized();
        let luts: LabLuts = (srgb_lut(), lab_lstar_lut());
        Self {
            settings: s,
            luts,
            lab: LabBytes::new(luts, s.threshold),
        }
    }

    /// Finite values first (NaN is 0); alpha clipped to 0..1, colour
    /// kept raw (the formulas define what HDR means, as in the
    /// original's float path). The decision itself runs on the f32 fast
    /// path (see [`decide_fast`]).
    fn keeps(&self, p: [f32; 4]) -> bool {
        decide_fast(
            &self.settings,
            self.luts,
            finite_or_zero(p[0]),
            finite_or_zero(p[1]),
            finite_or_zero(p[2]),
            sanitize(p[3], 0.0, 1.0, 0.0),
        )
    }

    fn row(&self, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        #[cfg(target_arch = "x86_64")]
        if self.settings.mode != Mode::LightnessLab && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { avx2::row(self, src, dst) };
        }
        self.row_scalar(src, dst);
    }

    fn row_scalar(&self, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        for (d, p) in dst.iter_mut().zip(src) {
            *d = [if self.keeps(*p) { 1.0 } else { 0.0 }; 4];
        }
    }

    fn row_bgra8(&self, src: &[u8], dst: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { avx2::row_bgra8(self, src, dst) };
        }
        self.row_bgra8_scalar(src, dst);
    }

    fn row_bgra8_scalar(&self, src: &[u8], dst: &mut [u8]) {
        for (d, p) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let keep = self.keeps(from_bgra8([p[0], p[1], p[2], p[3]]));
            d.fill(if keep { 255 } else { 0 });
        }
    }
}

/// Eight pixels per step, designed in `blood/effects/38_sikiiti/sikiiti.blood`;
/// the arithmetic per pixel is that of `from_bgra8` and [`decide_fast`].
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{lut_lookup, Judge, Mode, Settings};
    use std::arch::x86_64::*;

    /// R, G, B and A of eight pixels.
    type Px = [__m256; 4];

    /// `c / 255` of bytes: rounding `c / 256 + c * (1 / 255 - 1 / 256)`,
    /// whose first term is exact, gives the quotient for every byte (tested).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn unit(c: __m256i) -> __m256 {
        let c = _mm256_cvtepi32_ps(c);
        _mm256_add_ps(
            _mm256_mul_ps(c, _mm256_set1_ps(1.0 / 256.0)),
            _mm256_mul_ps(c, _mm256_set1_ps((1.0f64 / 255.0 - 1.0 / 256.0) as f32)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn decode(px: __m256i, opaque: bool) -> Px {
        let byte = _mm256_set1_epi32(255);
        let rgb = [
            unit(_mm256_and_si256(_mm256_srli_epi32::<16>(px), byte)),
            unit(_mm256_and_si256(_mm256_srli_epi32::<8>(px), byte)),
            unit(_mm256_and_si256(px, byte)),
        ];
        if opaque {
            return [rgb[0], rgb[1], rgb[2], _mm256_set1_ps(1.0)];
        }
        let a = unit(_mm256_srli_epi32::<24>(px));
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
        let [r, g, b] = rgb.map(|c| _mm256_and_ps(_mm256_div_ps(c, a), some));
        [r, g, b, a]
    }

    /// Eight pixels, R G B A R G B A .. to planes, and back.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn planes(p: [__m256; 4]) -> Px {
        // Pixels 0 4 | 1 5 | 2 6 | 3 7 in registers of two.
        let (lo01, hi01) = (
            _mm256_unpacklo_ps(p[0], p[1]),
            _mm256_unpackhi_ps(p[0], p[1]),
        );
        let (lo23, hi23) = (
            _mm256_unpacklo_ps(p[2], p[3]),
            _mm256_unpackhi_ps(p[2], p[3]),
        );
        [
            _mm256_shuffle_ps::<0x44>(lo01, lo23),
            _mm256_shuffle_ps::<0xee>(lo01, lo23),
            _mm256_shuffle_ps::<0x44>(hi01, hi23),
            _mm256_shuffle_ps::<0xee>(hi01, hi23),
        ]
    }

    /// Runs `f(x, pixels at x..x + 8)` over a row; a short tail goes through
    /// a buffer.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn map_bgra8(src: &[u8], dst: &mut [u8], f: impl Fn(usize, __m256i) -> __m256i) {
        assert_eq!(src.len(), dst.len());
        let mut tail = [0u8; 32];
        for i in (0..src.len()).step_by(32) {
            let left = (src.len() - i).min(32);
            // SAFETY: `left` bytes are inside both slices, 32 in `tail`.
            unsafe {
                let mut from = src.as_ptr().add(i);
                if left < 32 {
                    tail[..left].copy_from_slice(&src[i..]);
                    from = tail.as_ptr();
                }
                let v = f(i / 4, _mm256_loadu_si256(from.cast()));
                if left == 32 {
                    _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), v);
                } else {
                    _mm256_storeu_si256(tail.as_mut_ptr().cast(), v);
                    dst[i..].copy_from_slice(&tail[..left]);
                }
            }
        }
    }

    /// Runs `$row::<MODE>` for the settings' mode: one loop per mode, with
    /// only that mode's arithmetic in it.
    macro_rules! per_mode {
        ($mode:expr, $row:ident $args:tt) => {
            match $mode {
                Mode::Alpha => $row::<{ Mode::Alpha as i32 }> $args,
                Mode::Luminance => $row::<{ Mode::Luminance as i32 }> $args,
                Mode::Red => $row::<{ Mode::Red as i32 }> $args,
                Mode::Green => $row::<{ Mode::Green as i32 }> $args,
                Mode::Blue => $row::<{ Mode::Blue as i32 }> $args,
                Mode::RgbAverage => $row::<{ Mode::RgbAverage as i32 }> $args,
                Mode::RgbMax | Mode::ValueHsv => $row::<{ Mode::RgbMax as i32 }> $args,
                Mode::RgbMin => $row::<{ Mode::RgbMin as i32 }> $args,
                Mode::Saturation => $row::<{ Mode::Saturation as i32 }> $args,
                Mode::Hue => $row::<{ Mode::Hue as i32 }> $args,
                Mode::LightnessHsl => $row::<{ Mode::LightnessHsl as i32 }> $args,
                Mode::Chroma => $row::<{ Mode::Chroma as i32 }> $args,
                Mode::DistanceFromColor => $row::<{ Mode::DistanceFromColor as i32 }> $args,
                Mode::LightnessLab => unreachable!("has its own rows"),
            }
        };
    }

    /// [`super::decide_fast`] of finite pixels, as a mask.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn decide<const MODE: i32>(s: &Settings, [r, g, b, a]: Px) -> __m256 {
        let num = |v: f32| _mm256_set1_ps(v);
        let zero = _mm256_setzero_ps();
        let invert = _mm256_castsi256_ps(_mm256_set1_epi32(-(s.invert as i32)));
        let threshold = num(s.threshold);
        if MODE == Mode::DistanceFromColor as i32 {
            // The clamped metric always reaches a threshold of 0.
            let bound = if s.threshold <= 0.0 {
                f32::INFINITY
            } else {
                3.0 * (1.0 - s.threshold) * (1.0 - s.threshold)
            };
            let square = |c: __m256, target: f32| {
                let d = _mm256_sub_ps(c, num(target));
                _mm256_mul_ps(d, d)
            };
            let [tr, tg, tb] = s.target;
            let d = _mm256_add_ps(_mm256_add_ps(square(r, tr), square(g, tg)), square(b, tb));
            // Not "greater" also holds for a square that overflowed.
            let keep = _mm256_cmp_ps::<_CMP_NGT_UQ>(d, num(bound));
            return _mm256_xor_ps(keep, invert);
        }
        let max = _mm256_max_ps(_mm256_max_ps(r, g), b);
        let min = _mm256_min_ps(_mm256_min_ps(r, g), b);
        let same = |x: __m256, y: __m256| _mm256_cmp_ps::<_CMP_EQ_OQ>(x, y);
        let metric = if MODE == Mode::Alpha as i32 {
            a
        } else if MODE == Mode::Luminance as i32 {
            let rg = _mm256_add_ps(_mm256_mul_ps(num(0.2126), r), _mm256_mul_ps(num(0.7152), g));
            _mm256_add_ps(rg, _mm256_mul_ps(num(0.0722), b))
        } else if MODE == Mode::Red as i32 {
            r
        } else if MODE == Mode::Green as i32 {
            g
        } else if MODE == Mode::Blue as i32 {
            b
        } else if MODE == Mode::RgbAverage as i32 {
            _mm256_div_ps(_mm256_add_ps(_mm256_add_ps(r, g), b), num(3.0))
        } else if MODE == Mode::RgbMax as i32 {
            max
        } else if MODE == Mode::RgbMin as i32 {
            min
        } else if MODE == Mode::Saturation as i32 {
            let v = _mm256_div_ps(_mm256_sub_ps(max, min), max);
            _mm256_andnot_ps(same(max, zero), v)
        } else if MODE == Mode::Hue as i32 {
            // One division for the three sectors.
            let delta = _mm256_sub_ps(max, min);
            let (red, green) = (same(max, r), same(max, g));
            let pick = |x: __m256, y: __m256, z: __m256| {
                _mm256_blendv_ps(_mm256_blendv_ps(z, y, green), x, red)
            };
            let side = pick(
                _mm256_sub_ps(g, b),
                _mm256_sub_ps(b, r),
                _mm256_sub_ps(r, g),
            );
            let h = _mm256_div_ps(side, delta);
            let below = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(h, zero), num(6.0));
            let h = _mm256_add_ps(h, pick(below, num(2.0), num(4.0)));
            _mm256_andnot_ps(same(delta, zero), _mm256_div_ps(h, num(6.0)))
        } else if MODE == Mode::LightnessHsl as i32 {
            _mm256_div_ps(_mm256_add_ps(max, min), num(2.0))
        } else {
            _mm256_sub_ps(max, min)
        };
        _mm256_xor_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(metric, threshold), invert)
    }

    #[target_feature(enable = "avx2")]
    pub fn row_bgra8(j: &Judge, src: &[u8], dst: &mut [u8]) {
        if j.settings.mode == Mode::LightnessLab {
            return lab(j, src, dst);
        }
        per_mode!(j.settings.mode, bytes(&j.settings, src, dst));
    }

    #[target_feature(enable = "avx2")]
    fn bytes<const MODE: i32>(s: &Settings, src: &[u8], dst: &mut [u8]) {
        let alpha = _mm256_set1_epi32(0xff00_0000u32 as i32);
        map_bgra8(src, dst, |_, px| {
            _mm256_castps_si256(if _mm256_testc_si256(px, alpha) == 1 {
                decide::<MODE>(s, decode(px, true))
            } else {
                decide::<MODE>(s, decode(px, false))
            })
        });
    }

    /// Lightness (Lab): opaque pixels need three table reads, the others
    /// take the pixel formula.
    #[target_feature(enable = "avx2")]
    fn lab(j: &Judge, src: &[u8], dst: &mut [u8]) {
        let alpha = _mm256_set1_epi32(0xff00_0000u32 as i32);
        let invert = _mm256_set1_epi32(-(j.settings.invert as i32));
        let ([red, green, blue], [lo, hi]) = (&j.lab.light, j.lab.band);
        for (s, d) in src.chunks(32).zip(dst.chunks_mut(32)) {
            if s.len() < 32 {
                return j.row_bgra8_scalar(s, d);
            }
            // SAFETY: `s` and `d` have 32 bytes, `y` eight floats.
            unsafe {
                let px = _mm256_loadu_si256(s.as_ptr().cast());
                if _mm256_testc_si256(px, alpha) == 0 {
                    j.row_bgra8_scalar(s, d);
                    continue;
                }
                let y: [f32; 8] = std::array::from_fn(|i| {
                    let p = &s[4 * i..][..3];
                    red[p[2] as usize] + green[p[1] as usize] + blue[p[0] as usize]
                });
                let v = _mm256_loadu_ps(y.as_ptr());
                let mut keep = _mm256_cmp_ps::<_CMP_GE_OQ>(v, _mm256_set1_ps(hi));
                let maybe = _mm256_cmp_ps::<_CMP_GE_OQ>(v, _mm256_set1_ps(lo));
                if _mm256_testc_ps(keep, maybe) == 0 {
                    let exact = y.map(|y| {
                        let keep = lut_lookup(j.luts.1, y) >= j.settings.threshold;
                        -(keep as i32)
                    });
                    keep = _mm256_loadu_ps(exact.as_ptr().cast());
                }
                let out = _mm256_xor_si256(_mm256_castps_si256(keep), invert);
                _mm256_storeu_si256(d.as_mut_ptr().cast(), out);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub fn row(j: &Judge, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        per_mode!(j.settings.mode, floats(&j.settings, src, dst));
    }

    #[target_feature(enable = "avx2")]
    fn floats<const MODE: i32>(s: &Settings, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        let one = _mm256_set1_ps(1.0);
        let finite = |v: __m256| {
            let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
            _mm256_and_ps(
                v,
                _mm256_cmp_ps::<_CMP_LT_OQ>(abs, _mm256_set1_ps(f32::INFINITY)),
            )
        };
        let mut from = [[0.0f32; 4]; 8];
        for (src, dst) in src.chunks(8).zip(dst.chunks_mut(8)) {
            let mut p = src.as_ptr();
            if src.len() < 8 {
                from[..src.len()].copy_from_slice(src);
                p = from.as_ptr();
            }
            // SAFETY: eight pixels at `p`.
            let two =
                |i: usize| unsafe { _mm256_loadu2_m128(p.add(i + 4).cast(), p.add(i).cast()) };
            let [r, g, b, a] = planes([two(0), two(1), two(2), two(3)]).map(finite);
            let a = _mm256_min_ps(one, _mm256_max_ps(_mm256_setzero_ps(), a));
            let keep = _mm256_movemask_ps(decide::<MODE>(s, [r, g, b, a]));
            for (i, d) in dst.iter_mut().enumerate() {
                *d = [(keep >> i & 1) as f32; 4];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                px.push(f(x, y));
            }
        }
        Image::new(w, h, px)
    }

    fn metric(mode: Mode, rgb: [f64; 3], a: f64, target: [f64; 3]) -> f64 {
        compute_metric(mode, rgb[0], rgb[1], rgb[2], a, target)
    }

    #[test]
    fn defaults_are_the_originals_except_the_mode() {
        let d = Settings::default();
        // The original starts at Alpha, which turns every opaque image
        // solid white.
        assert_eq!(d.mode, Mode::Luminance);
        assert_eq!(d.threshold, 0.5);
        assert_eq!(d.target, [1.0, 1.0, 1.0]);
        assert!(!d.invert);
        assert_eq!(
            Mode::LABELS,
            [
                "Alpha",
                "Luminance",
                "Red",
                "Green",
                "Blue",
                "RGB Average",
                "RGB Max",
                "RGB Min",
                "Saturation",
                "Hue",
                "Value (HSV)",
                "Lightness (HSL)",
                "Lightness (Lab)",
                "Chroma",
                "Distance from Color"
            ]
        );
        for value in 1..=15 {
            // Saved projects store this number: the meaning is fixed.
            assert_eq!(Mode::from_popup(value) as i32, value);
        }
        assert_eq!(Mode::from_popup(1), Mode::Alpha);
        assert_eq!(Mode::from_popup(13), Mode::LightnessLab);
        assert_eq!(Mode::from_popup(15), Mode::DistanceFromColor);
        assert_eq!(Mode::from_popup(0), Mode::DEFAULT);
        assert_eq!(Mode::from_popup(99), Mode::DEFAULT);
    }

    #[test]
    fn metric_spot_values() {
        let white = [1.0, 1.0, 1.0];
        // Pure red, target white.
        let red = [1.0, 0.0, 0.0];
        assert_eq!(metric(Mode::Alpha, red, 0.25, white), 0.25);
        assert!((metric(Mode::Luminance, red, 1.0, white) - 0.2126).abs() < 1e-12);
        assert_eq!(metric(Mode::Red, red, 1.0, white), 1.0);
        assert_eq!(metric(Mode::Green, red, 1.0, white), 0.0);
        assert!((metric(Mode::RgbAverage, red, 1.0, white) - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(metric(Mode::RgbMax, red, 1.0, white), 1.0);
        assert_eq!(metric(Mode::RgbMin, red, 1.0, white), 0.0);
        assert_eq!(metric(Mode::Saturation, red, 1.0, white), 1.0);
        assert_eq!(metric(Mode::Hue, red, 1.0, white), 0.0);
        assert_eq!(metric(Mode::ValueHsv, red, 1.0, white), 1.0);
        assert_eq!(metric(Mode::LightnessHsl, red, 1.0, white), 0.5);
        assert_eq!(metric(Mode::Chroma, red, 1.0, white), 1.0);
        // sRGB red has L* = 53.2408 (independently known CIE value).
        assert!((metric(Mode::LightnessLab, red, 1.0, white) - 0.532_408).abs() < 1e-4);
        // Distance from white to red: 1 - sqrt(2)/sqrt(3).
        assert!(
            (metric(Mode::DistanceFromColor, red, 1.0, white)
                - (1.0 - 2.0f64.sqrt() / 3.0f64.sqrt()))
            .abs()
                < 1e-12
        );
        // Green and blue hues are 1/3 and 2/3.
        assert!((metric(Mode::Hue, [0.0, 1.0, 0.0], 1.0, white) - 1.0 / 3.0).abs() < 1e-12);
        assert!((metric(Mode::Hue, [0.0, 0.0, 1.0], 1.0, white) - 2.0 / 3.0).abs() < 1e-12);
        // Hue wraps at red (the original's cut): a red with a
        // blue lean sits just below 1, not just above 0.
        let h = metric(Mode::Hue, [1.0, 0.0, 0.5], 1.0, white);
        assert!((h - 11.0 / 12.0).abs() < 1e-12, "{h}");
        // Achromatic colours: hue and saturation are 0, chroma 0.
        let gray = [0.4, 0.4, 0.4];
        assert_eq!(metric(Mode::Hue, gray, 1.0, white), 0.0);
        assert_eq!(metric(Mode::Saturation, gray, 1.0, white), 0.0);
        assert_eq!(metric(Mode::Chroma, gray, 1.0, white), 0.0);
        assert_eq!(metric(Mode::LightnessHsl, gray, 1.0, white), 0.4);
        // Black: saturation is defined as 0 (max == 0 branch),
        // Lab is 0, distance from white is 0.
        let black = [0.0, 0.0, 0.0];
        assert_eq!(metric(Mode::Saturation, black, 1.0, white), 0.0);
        assert_eq!(metric(Mode::LightnessLab, black, 1.0, white), 0.0);
        assert_eq!(metric(Mode::DistanceFromColor, black, 1.0, white), 0.0);
        // White: Lab is 1, distance from itself is 1.
        assert!((metric(Mode::LightnessLab, white, 1.0, white) - 1.0).abs() < 1e-9);
        assert_eq!(metric(Mode::DistanceFromColor, white, 1.0, white), 1.0);
        // 50 % gray: L* = 53.389 (from the CIE formula itself,
        // evaluated in Python at full precision).
        let mid = [0.5, 0.5, 0.5];
        assert!((metric(Mode::LightnessLab, mid, 1.0, white) - 0.533_89).abs() < 1e-3);
    }

    #[test]
    fn threshold_boundary_is_inclusive() {
        // The C++ float path decides `metric >= threshold`.
        let img = image(3, 1, |x, _| match x {
            0 => [0.5, 0.0, 0.0, 1.0],
            1 => [0.4999, 0.0, 0.0, 1.0],
            _ => [0.5001, 0.0, 0.0, 1.0],
        });
        let s = Settings {
            mode: Mode::Red,
            threshold: 0.5,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_eq!(out.pixels[0], [1.0, 1.0, 1.0, 1.0]); // exactly at: kept
        assert_eq!(out.pixels[1], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out.pixels[2], [1.0, 1.0, 1.0, 1.0]);
        // Threshold 0 keeps everything, even a metric of exactly
        // 0 (the original's Saturation fast path has the same
        // `threshold <= 0` edge for black pixels).
        let black = image(1, 1, |_, _| [0.0, 0.0, 0.0, 0.0]);
        for mode in [
            Mode::Alpha,
            Mode::Saturation,
            Mode::Hue,
            Mode::DistanceFromColor,
        ] {
            let out = render(
                Settings {
                    mode,
                    threshold: 0.0,
                    ..Settings::default()
                },
                &black,
            );
            assert_eq!(out.pixels[0], [1.0, 1.0, 1.0, 1.0], "{mode:?}");
        }
        // Threshold 1 keeps only a metric of exactly 1: the
        // target colour itself in Distance mode, full alpha in
        // Alpha mode.
        let img = image(2, 1, |x, _| {
            if x == 0 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.999, 1.0, 1.0, 0.999]
            }
        });
        for mode in [Mode::Alpha, Mode::DistanceFromColor] {
            let out = render(
                Settings {
                    mode,
                    threshold: 1.0,
                    ..Settings::default()
                },
                &img,
            );
            assert_eq!(out.pixels[0], [1.0, 1.0, 1.0, 1.0], "{mode:?}");
            assert_eq!(out.pixels[1], [0.0, 0.0, 0.0, 0.0], "{mode:?}");
        }
        // Invert flips the decision, boundary included.
        let img = image(2, 1, |x, _| {
            if x == 0 {
                [0.5, 0.0, 0.0, 1.0]
            } else {
                [0.4, 0.0, 0.0, 1.0]
            }
        });
        let out = render(
            Settings {
                mode: Mode::Red,
                threshold: 0.5,
                invert: true,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out.pixels[0], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out.pixels[1], [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn output_is_always_binary_white_or_transparent_black() {
        let img = image(29, 17, |x, y| {
            [
                ((x * 7 + y * 3) % 13) as f32 / 12.0,
                x as f32 / 28.0,
                y as f32 / 16.0,
                ((x + y) % 5) as f32 * 0.25,
            ]
        });
        for value in 1..=15 {
            let mode = Mode::from_popup(value);
            for threshold in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let out = render(
                    Settings {
                        mode,
                        threshold,
                        target: [0.2, 0.5, 0.9],
                        ..Settings::default()
                    },
                    &img,
                );
                for p in &out.pixels {
                    assert!(
                        *p == [1.0, 1.0, 1.0, 1.0] || *p == [0.0, 0.0, 0.0, 0.0],
                        "{mode:?} @{threshold}: {p:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_default_splits_an_opaque_image() {
        let img = image(256, 1, |x, _| {
            let v = x as f32 / 255.0;
            [v, v, v, 1.0]
        });
        let white = |s| {
            let out = render(s, &img);
            out.pixels.iter().filter(|p| p[3] == 1.0).count()
        };
        // 128/255 is the first gray at or above 50 %.
        assert_eq!(white(Settings::default()), 128);
        assert_eq!(
            white(Settings {
                mode: Mode::Alpha,
                ..Settings::default()
            }),
            256
        );
    }

    #[test]
    fn alpha_mode_reads_alpha_only() {
        // Same alpha ramp, different colours: the outputs agree.
        let ramp = |rgb: [f32; 3]| image(9, 1, |x, _| [rgb[0], rgb[1], rgb[2], x as f32 / 8.0]);
        let s = Settings {
            mode: Mode::Alpha,
            ..Settings::default()
        };
        assert_eq!(
            render(s, &ramp([1.0, 0.0, 0.0])),
            render(s, &ramp([0.0, 0.3, 0.9]))
        );
        // Alpha exactly at the threshold is kept.
        let out = render(s, &ramp([0.0, 0.0, 0.0]));
        assert_eq!(out.pixels[4], [1.0, 1.0, 1.0, 1.0]); // a = 0.5
        assert_eq!(out.pixels[3], [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn worker_invariance_and_region_crop() {
        let img = image(41, 23, |x, y| {
            [
                ((x * 5 + y * 11) % 17) as f32 / 16.0,
                ((x + y * 2) % 9) as f32 / 8.0,
                ((x * 3 + y) % 7) as f32 / 6.0,
                ((x + y) % 4) as f32 / 3.0,
            ]
        });
        let s = Settings {
            mode: Mode::LightnessLab,
            threshold: 0.45,
            ..Settings::default()
        };
        let one = render_with_workers(s, &img, 1);
        let many = render_with_workers(s, &img, 8);
        assert_eq!(one, many);
        let region = Region {
            x: 5,
            y: 3,
            width: 20,
            height: 12,
        };
        let cropped = render_region(s, &img, region);
        assert_eq!(cropped, one.crop(region));
    }

    #[test]
    fn hdr_and_nonfinite_inputs_stay_finite_and_binary() {
        let img = image(4, 1, |x, _| match x {
            0 => [f32::NAN, 0.5, 0.5, 1.0],
            1 => [f32::INFINITY, 0.0, 0.0, 1.0],
            2 => [2.0, 2.0, 2.0, 1.0],
            _ => [0.1, 0.1, 0.1, f32::NAN],
        });
        for value in 1..=15 {
            let mode = Mode::from_popup(value);
            let out = render(
                Settings {
                    mode,
                    threshold: 0.5,
                    ..Settings::default()
                },
                &img,
            );
            for p in &out.pixels {
                assert!(p.iter().all(|v| v.is_finite()), "{mode:?}: {p:?}");
                assert!(*p == [1.0; 4] || *p == [0.0; 4], "{mode:?}: {p:?}");
            }
        }
        // NaN red counts as 0 in Red mode; the HDR pixel's
        // luminance (2.0) passes; NaN alpha counts as 0.
        let out = render(
            Settings {
                mode: Mode::Red,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out.pixels[0], [0.0; 4]);
        assert_eq!(out.pixels[1], [0.0; 4]); // +Inf is 0 per the contract
        let out = render(
            Settings {
                mode: Mode::Luminance,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out.pixels[2], [1.0; 4]);
        let out = render(
            Settings {
                mode: Mode::Alpha,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out.pixels[3], [0.0; 4]);
    }

    #[test]
    fn fast_path_agrees_with_f64_reference() {
        // Deterministic pseudo-random pixels, including HDR and
        // negative values. Wherever the fast path's decision
        // differs from the f64 reference, the exact metric must sit
        // within 1e-3 of the threshold (in practice ~1e-6).
        let mut state: u32 = 0x2545_0001;
        let mut next = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1 << 24) as f32) * 2.4 - 0.4
        };
        for value in 1..=15 {
            let mode = Mode::from_popup(value);
            for threshold in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
                let settings = Settings {
                    mode,
                    threshold,
                    target: [0.9, 0.3, 0.6],
                    invert: false,
                };
                for _ in 0..4000 {
                    let (r, g, b, a) = (next(), next(), next(), next().clamp(0.0, 1.0));
                    let exact = decide(&settings, r as f64, g as f64, b as f64, a as f64);
                    let fast = decide_fast(&settings, (srgb_lut(), lab_lstar_lut()), r, g, b, a);
                    if exact != fast {
                        let m = compute_metric(
                            mode,
                            r as f64,
                            g as f64,
                            b as f64,
                            a as f64,
                            [0.9, 0.3, 0.6],
                        );
                        assert!(
                            (m - threshold as f64).abs() < 1e-3,
                            "{mode:?} @{threshold}: metric {m} decided differently"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            threshold: 7.0,
            target: [f32::NAN, -1.0, 2.0],
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.threshold, MAX_THRESHOLD);
        assert_eq!(s.target, [1.0, 0.0, 1.0]);
        let s = Settings {
            threshold: f32::NAN,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.threshold, 0.5);
    }

    #[test]
    fn fast_rows_equal_the_pixel_formula_for_any_value() {
        let odd = [
            f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
            -0.0,
            0.0,
            1e-7,
            3e30,
            -2.0,
            1.0,
        ];
        let src: Vec<[f32; 4]> = (0..1003usize)
            .map(|i| {
                std::array::from_fn(|c| match (i * 7 + c * 3) % 13 {
                    k @ 0..=8 if i % 3 == 0 => odd[k],
                    _ => (i * 13 + c * 101) as f32 % 1021.0 / 900.0,
                })
            })
            .collect();
        // All 256 values of a channel, greys, and groups without, with
        // some and with full alpha.
        let bytes: Vec<u8> = (0..48_012usize)
            .map(|i| match (i / 32 % 5, i % 4) {
                (0..=1, 3) => 255,
                (2, 3) => 0,
                (1, _) => (i / 160) as u8,
                _ => (i * 31 + i / 251) as u8,
            })
            .collect();
        for mode in (1..=15).map(Mode::from_popup) {
            for threshold in [0.0, 0.004, 0.33, 0.5, 0.9, 1.0] {
                for invert in [false, true] {
                    let target = [0.2, 1.0, 0.6];
                    let s = Settings {
                        mode,
                        threshold,
                        target,
                        invert,
                    };
                    let judge = Judge::new(s);
                    let (mut a, mut b) = (vec![[9.0; 4]; src.len()], vec![[0.0; 4]; src.len()]);
                    judge.row(&src, &mut a);
                    judge.row_scalar(&src, &mut b);
                    assert_eq!(a, b, "{s:?}");
                    let (mut a, mut b) = (vec![9; bytes.len()], vec![0; bytes.len()]);
                    judge.row_bgra8(&bytes, &mut a);
                    judge.row_bgra8_scalar(&bytes, &mut b);
                    assert_eq!(a, b, "{s:?}");
                }
            }
        }
    }
}
