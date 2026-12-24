//! AoHue: an illustration-style pseudo ambient occlusion — wherever
//! line art / contours are dense, the local colour's OKLab chroma is
//! lifted, on the theory that lines gather where a surface dents.
//! No depth or geometry is estimated; flat regions pass through
//! unchanged. A faithful Rust port of the author's own `Sa_aohue`
//! (After Effects, C++ `src/core.h` + `src/Sa_aohue.cpp`), current
//! release, which is the Line Art pipeline only (the old MoGe-2 /
//! Depth Anything paths were removed upstream and are not revived).
//! Host independent (straight, normalized RGBA) so it can be unit
//! tested and previewed without After Effects.
//!
//! The pipeline, step for step as in `core.h`:
//! - the field: OKLab `L` of the input (decoded per `RGB Encoding`;
//!   sRGB mode clamps the straight colour to 0..1 first, Linear
//!   mode feeds it raw), plus a validity plane = the pixel alpha.
//! - line detection: `dog = disc(1.0) - disc(1.6)`, two exact
//!   anti-aliased disc averages (validity-weighted, edge pixels
//!   replicated), binarized at `Line Threshold * 0.03` (`Invert
//!   Lines` picks the gradient's sign). **Quirk kept on purpose:**
//!   the radius-1 disc degenerates to the centre tap alone (its
//!   neighbours get AA weight 0), so this is a fixed 3x3 high-pass
//!   `L - pillbox(1.6)`, not a real DoG — upstream
//!   `docs/KNOWN_ISSUES.md` 1-1 measured it, and "fixing" it would
//!   change the look.
//! - the cavity: the binary mask blurred by three valid-weighted
//!   box passes per axis at `r = max(1, round(Radius / sqrt(3)))`
//!   (prefix sums, window truncated at the edges — a different
//!   boundary rule from the disc stage, also kept), then a gamma
//!   `mask^(1 / Contrast)`. **Quirk kept:** the integer rounding
//!   makes Radius 1..2.59 all produce the same blur (KNOWN_ISSUES
//!   2-1).
//! - composite: per pixel, the OKLab chroma gain is binary-searched
//!   (always 12 iterations, so the applied gain lands a hair below
//!   the `1 + Amount * mask` target — KNOWN_ISSUES 3-3, kept) for
//!   the largest gain whose result stays in gamut; pixels outside
//!   the SDR gamut, with alpha 0, or with mask 0 pass through
//!   verbatim. `Output Mode` can instead show the mask itself
//!   (`Lines`) or its inverse (`Lines Inverted`).
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN
//! is 0; alpha clipped to 0..1). The alpha doubles as the validity
//! plane, exactly as the original builds it from the premultiplied
//! source's alpha. Colour is not clipped.
//!
//! A partial render computes the whole layer and crops it (the
//! plug-in asks AE for the whole layer), so it is bit-identical to
//! the full render by construction. Radius is in rendered pixels
//! and is not scaled by the host's downsampling (the original does
//! not scale it either — KNOWN_ISSUES 2-6).
//!
//! Determinism: transcendentals go through `ae_detmath` (cbrt as
//! `pow_signed(x, 1/3)`, the gamma as `pow`) and the shared sRGB
//! pair in `ae_plugin_kit::imaging` (also `ae_detmath` based), so
//! the preview and the .aex agree bit for bit. Everything else is
//! f32 arithmetic in a fixed order: the box passes accumulate
//! prefix sums in the original's order, and every parallel stage
//! computes each output element independently of the chunking.

// The OKLab constants are quoted verbatim from the original C++
// (their decimal digits exceed f32 precision on purpose), and the
// popup label tables follow the other tracks' `'static` style.
#![allow(
    clippy::needless_range_loop,
    clippy::excessive_precision,
    clippy::redundant_static_lifetimes
)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::{linear_to_srgb, srgb_to_linear};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Amount (the AE slider's valid range is 0..400 %).
pub const MIN_AMOUNT: f32 = 0.0;

/// Largest Amount.
pub const MAX_AMOUNT: f32 = 10.0;

/// Smallest Radius in pixels (the cavity blur spread).
pub const MIN_RADIUS: f32 = 0.0;

/// Largest Radius.
pub const MAX_RADIUS: f32 = 512.0;

/// Smallest Contrast (the cavity gamma is `1 / Contrast`).
pub const MIN_CONTRAST: f32 = 0.1;

/// Largest Contrast.
pub const MAX_CONTRAST: f32 = 10.0;

/// The slider's range end for Contrast (larger values can be typed in).
pub const SLIDER_MAX_CONTRAST: f32 = 4.0;

/// The `Line Threshold` slider (0..100 %) maps to a DoG cutoff of
/// `fraction * LINE_THRESHOLD_SCALE` (0..0.03 in the original).
pub const LINE_THRESHOLD_SCALE: f32 = 0.03;

/// Gamut binary-search iterations in the composite (the original
/// always runs all 12, even when the target gain is in gamut).
pub const GAMUT_SEARCH_STEPS: usize = 12;

/// What the plug-in outputs. Discriminants are the 1-based AE
/// popup values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    /// The chroma-boosted image.
    Composite = 1,
    /// The cavity mask itself, inverted (white where there are no
    /// lines) — the original's debug view.
    Lines = 2,
    /// The cavity mask itself.
    LinesInverted = 3,
}

impl OutputMode {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 3] = ["Composite", "Lines", "Lines Inverted"];

    /// The default popup value.
    pub const DEFAULT: Self = OutputMode::Composite;

    /// From a 1-based AE popup value; anything else is the default.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => OutputMode::Lines,
            3 => OutputMode::LinesInverted,
            _ => OutputMode::Composite,
        }
    }
}

/// RGB Encoding popup labels in AE order (1 = sRGB, 2 = Linear sRGB).
pub const ENCODING_LABELS: [&'static str; 2] = ["sRGB", "Linear sRGB"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Chroma gain scale as a fraction (AE slider percent / 100):
    /// the target gain is `1 + amount * mask`.
    pub amount: f32,
    /// Cavity blur spread in pixels.
    pub radius: f32,
    /// Cavity gamma divisor: the mask is raised to `1 / contrast`.
    pub contrast: f32,
    /// Composite / Lines / Lines Inverted.
    pub output_mode: OutputMode,
    /// Detect the bright side of a gradient instead of the dark
    /// side.
    pub invert_lines: bool,
    /// Line Threshold as a fraction (AE slider percent / 100); the
    /// DoG cutoff is `line_threshold * 0.03`.
    pub line_threshold: f32,
    /// RGB Encoding: false = sRGB (decode before OKLab, encode
    /// after), true = Linear sRGB (the stored values are linear).
    pub linear: bool,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        Self {
            amount: 1.0,
            radius: 24.0,
            contrast: 1.0,
            output_mode: OutputMode::Composite,
            invert_lines: false,
            line_threshold: 0.5,
            linear: false,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to the
    /// defaults.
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
            amount: keep(self.amount, MIN_AMOUNT, MAX_AMOUNT, d.amount),
            radius: keep(self.radius, MIN_RADIUS, MAX_RADIUS, d.radius),
            contrast: keep(self.contrast, MIN_CONTRAST, MAX_CONTRAST, d.contrast),
            output_mode: self.output_mode,
            invert_lines: self.invert_lines,
            line_threshold: keep(self.line_threshold, 0.0, 1.0, d.line_threshold),
            linear: self.linear,
        }
    }
}

// ---------------------------------------------------------------------------
// Colour (core.h: unit / toLab / fromLab / gamut / chroma)

/// The original's `unit`: clamp to 0..1, non-finite is 0.
fn unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Deterministic cube root (the original's `std::cbrt`): the odd
/// extension of `ae_detmath::pow`, so negative LMS values (from
/// out-of-gamut linear colours) keep their sign.
fn cbrt(v: f32) -> f32 {
    ae_detmath::pow_signed(v as f64, 1.0 / 3.0) as f32
}

/// Linear sRGB -> OKLab (the original's constants).
fn to_lab(c: [f32; 3]) -> [f32; 3] {
    let l = cbrt(0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2]);
    let m = cbrt(0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2]);
    let s = cbrt(0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2]);
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

/// OKLab -> linear sRGB (the original's constants).
fn from_lab(c: [f32; 3]) -> [f32; 3] {
    let l = c[0] + 0.3963377774 * c[1] + 0.2158037573 * c[2];
    let m = c[0] - 0.1055613458 * c[1] - 0.0638541728 * c[2];
    let s = c[0] - 0.0894841775 * c[1] - 1.2914855480 * c[2];
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

/// All channels inside 0..1 (NaN fails, as in the original).
fn gamut(rgb: [f32; 3]) -> bool {
    rgb.iter().all(|&v| (0.0..=1.0).contains(&v))
}

/// The original's `chroma`: scale the OKLab a/b by the largest
/// gain up to `1 + amount * mask` whose result stays in the SDR
/// gamut, found by binary search. HDR, negative and otherwise
/// out-of-gamut colours are preserved verbatim.
fn chroma(rgb: [f32; 3], mask: f32, amount: f32, linear: bool) -> [f32; 3] {
    if amount <= 0.0 || mask <= 0.0 || !gamut(rgb) {
        return rgb;
    }
    let c = if linear {
        rgb
    } else {
        [
            srgb_to_linear(rgb[0]),
            srgb_to_linear(rgb[1]),
            srgb_to_linear(rgb[2]),
        ]
    };
    let lab = to_lab(c);
    let (mut lo, mut hi) = (1.0f32, 1.0 + amount * mask);
    for _ in 0..GAMUT_SEARCH_STEPS {
        let g = (lo + hi) * 0.5;
        let q = from_lab([lab[0], lab[1] * g, lab[2] * g]);
        if gamut(q) {
            lo = g;
        } else {
            hi = g;
        }
    }
    if lo == 1.0 {
        return rgb;
    }
    let c = from_lab([lab[0], lab[1] * lo, lab[2] * lo]);
    if linear {
        c
    } else {
        [
            linear_to_srgb(c[0]),
            linear_to_srgb(c[1]),
            linear_to_srgb(c[2]),
        ]
    }
}

// ---------------------------------------------------------------------------
// Line detection + cavity blur (core.h: discKernel / discAt /
// boxPassInto / fastBlurInPlace / lineArt)

#[derive(Clone, Copy, Debug)]
pub(crate) struct DiscTap {
    pub(crate) dx: i32,
    pub(crate) dy: i32,
    pub(crate) weight: f32,
}

/// The original's exact anti-aliased disc kernel: a tap survives
/// where the unit-disc coverage `(1 - sqrt(rn2)) * radius` is
/// positive. For radius 1.0 only the centre tap survives — the
/// documented degeneracy, kept.
pub(crate) fn disc_kernel(radius: f32) -> Vec<DiscTap> {
    let mut taps = Vec::new();
    let ir = radius.ceil() as i32;
    for dy in -ir..=ir {
        for dx in -ir..=ir {
            let rn2 = (dx * dx + dy * dy) as f32 / (radius * radius);
            if rn2 > 1.0 {
                continue;
            }
            let aa = ((1.0 - rn2.sqrt()) * radius).clamp(0.0, 1.0);
            if aa <= 0.0 {
                continue;
            }
            taps.push(DiscTap { dx, dy, weight: aa });
        }
    }
    taps
}

/// Validity-weighted disc average at one pixel; taps clamp to the
/// frame edge (edge pixels replicate). Falls back to the pixel
/// itself when no tap carries validity.
fn disc_at(
    v: &[f32],
    valid: &[f32],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    taps: &[DiscTap],
) -> f32 {
    let (mut acc, mut wsum) = (0.0f32, 0.0f32);
    for tap in taps {
        let xx = (x as i32 + tap.dx).clamp(0, w as i32 - 1) as usize;
        let yy = (y as i32 + tap.dy).clamp(0, h as i32 - 1) as usize;
        let j = yy * w + xx;
        let wgt = tap.weight * valid[j];
        acc += v[j] * wgt;
        wsum += wgt;
    }
    if wsum > 0.0 {
        acc / wsum
    } else {
        v[y * w + x]
    }
}

/// One horizontal axis of the valid-weighted box average, via
/// prefix sums in the original's order: O(w) per row regardless of
/// radius. The window truncates at the edges and the weights
/// renormalize (unlike the disc stage, which replicates edges).
fn box_pass_h(
    v: &[f32],
    valid: &[f32],
    out: &mut [f32],
    w: usize,
    h: usize,
    r: i32,
    workers: usize,
) {
    let _ = h;
    for_each_row_chunk(out, w, workers, |y0, chunk| {
        let mut sum_v = vec![0.0f32; w + 1];
        let mut sum_w = vec![0.0f32; w + 1];
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            let base = y * w;
            sum_v[0] = 0.0;
            sum_w[0] = 0.0;
            for x in 0..w {
                let idx = base + x;
                sum_v[x + 1] = sum_v[x] + v[idx] * valid[idx];
                sum_w[x + 1] = sum_w[x] + valid[idx];
            }
            for x in 0..w {
                let lo = (x as i32 - r).max(0) as usize;
                let hi = (x as i32 + r).min(w as i32 - 1) as usize;
                let wsum = sum_w[hi + 1] - sum_w[lo];
                row[x] = if wsum > 0.0 {
                    (sum_v[hi + 1] - sum_v[lo]) / wsum
                } else {
                    v[base + x]
                };
            }
        }
    });
}

/// The vertical axis, in column blocks of 16 as in the original.
/// Each column's prefix sum runs top to bottom in a fixed order,
/// so the result does not depend on the block layout.
fn box_pass_v(v: &[f32], valid: &[f32], out: &mut [f32], w: usize, h: usize, r: i32) {
    let block = w.min(16);
    let mut sum_v = vec![0.0f32; (h + 1) * block];
    let mut sum_w = vec![0.0f32; (h + 1) * block];
    for x0 in (0..w).step_by(block) {
        let count = block.min(w - x0);
        for c in 0..count {
            sum_v[c] = 0.0;
            sum_w[c] = 0.0;
        }
        for y in 0..h {
            let prev = y * block;
            let next = prev + block;
            let base = y * w + x0;
            for c in 0..count {
                sum_v[next + c] = sum_v[prev + c] + v[base + c] * valid[base + c];
                sum_w[next + c] = sum_w[prev + c] + valid[base + c];
            }
        }
        for y in 0..h {
            let lo = (y as i32 - r).max(0) as usize;
            let hi = (y as i32 + r).min(h as i32 - 1) as usize;
            let low = lo * block;
            let high = (hi + 1) * block;
            let base = y * w + x0;
            for c in 0..count {
                let wsum = sum_w[high + c] - sum_w[low + c];
                out[base + c] = if wsum > 0.0 {
                    (sum_v[high + c] - sum_v[low + c]) / wsum
                } else {
                    v[base + c]
                };
            }
        }
    }
}

/// Three box-average passes (H+V each) at the quantized radius
/// `r = max(1, round(radius / sqrt(3)))` — the quantization is the
/// original's, kept (KNOWN_ISSUES 2-1).
fn fast_blur_in_place(
    v: &mut [f32],
    valid: &[f32],
    w: usize,
    h: usize,
    radius: f32,
    workers: usize,
) {
    if radius < 0.5 {
        return;
    }
    let r = ((radius / 3.0f32.sqrt()).round() as i32).max(1);
    let mut scratch = vec![0.0f32; v.len()];
    for _ in 0..3 {
        box_pass_h(v, valid, &mut scratch, w, h, r, workers);
        box_pass_v(&scratch, valid, v, w, h, r);
    }
}

/// The cavity mask: binarized disc difference, blurred, gamma'd.
/// `l` is the OKLab L field, `valid` the validity (alpha) plane.
fn line_art(
    l: &[f32],
    valid: &[f32],
    w: usize,
    h: usize,
    s: &Settings,
    workers: usize,
) -> Vec<f32> {
    let threshold = s.line_threshold.clamp(0.0, 1.0) * LINE_THRESHOLD_SCALE;
    let small = disc_kernel(1.0);
    let large = disc_kernel(1.6);
    let mut line = vec![0.0f32; w * h];
    for_each_row_chunk(&mut line, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, cell) in row.iter_mut().enumerate() {
                let dog =
                    disc_at(l, valid, w, h, x, y, &small) - disc_at(l, valid, w, h, x, y, &large);
                let is_line = if s.invert_lines {
                    dog > threshold
                } else {
                    dog < -threshold
                };
                *cell = if is_line && valid[y * w + x] > 0.0 {
                    1.0
                } else {
                    0.0
                };
            }
        }
    });
    fast_blur_in_place(&mut line, valid, w, h, s.radius, workers);
    let exponent = 1.0 / s.contrast.max(0.1);
    for v in line.iter_mut() {
        *v = ae_detmath::pow(unit(*v) as f64, exponent as f64) as f32;
    }
    line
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

/// `region` of the result. The whole input is rendered and cropped:
/// equal to the same pixels of [`render`].
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let mut clean_pixels = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut clean_pixels, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let src = &input.pixels[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (cell, p) in row.iter_mut().zip(src) {
                *cell = [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    sanitize(p[3], 0.0, 1.0, 0.0),
                ];
            }
        }
    });
    let clean = Image::new(w, h, clean_pixels);
    // Composite at Amount = 0 is already an exact copy; the
    // original bypasses before building any field.
    if s.output_mode == OutputMode::Composite && s.amount == 0.0 {
        return clean;
    }

    // The L / validity fields. Validity is the (sanitized) alpha,
    // as the original builds it from the source alpha. In sRGB mode
    // the straight colour is clamped to 0..1 before decoding; in
    // Linear mode it feeds OKLab raw.
    let mut l_field = vec![0.0f32; w * h];
    for_each_row_chunk(&mut l_field, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let src = &clean.pixels[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (cell, p) in row.iter_mut().zip(src) {
                let c = if s.linear {
                    [p[0], p[1], p[2]]
                } else {
                    [
                        srgb_to_linear(unit(p[0])),
                        srgb_to_linear(unit(p[1])),
                        srgb_to_linear(unit(p[2])),
                    ]
                };
                *cell = unit(to_lab(c)[0]);
            }
        }
    });
    let valid: Vec<f32> = clean.pixels.iter().map(|p| unit(p[3])).collect();
    let mask = line_art(&l_field, &valid, w, h, &s, workers);

    let mut out = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            let src = &clean.pixels[y * w..(y + 1) * w];
            for (x, (cell, p)) in row.iter_mut().zip(src).enumerate() {
                let i = y * w + x;
                let rgb = match s.output_mode {
                    OutputMode::Composite => {
                        let m = mask[i];
                        if s.amount == 0.0 || p[3] <= 0.0 || m == 0.0 {
                            [p[0], p[1], p[2]]
                        } else {
                            chroma([p[0], p[1], p[2]], m, s.amount, s.linear)
                        }
                    }
                    OutputMode::Lines => {
                        let v = 1.0 - mask[i];
                        [v, v, v]
                    }
                    OutputMode::LinesInverted => {
                        let v = mask[i];
                        [v, v, v]
                    }
                };
                *cell = [rgb[0], rgb[1], rgb[2], p[3]];
            }
        }
    });
    Image::new(w, h, out)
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

    /// A dark 1px vertical line on a mid-gray field.
    fn lined(w: usize, h: usize) -> Image {
        image(w, h, |x, _| {
            if x == w / 2 {
                [0.1, 0.1, 0.1, 1.0]
            } else {
                [0.5, 0.5, 0.5, 1.0]
            }
        })
    }

    #[test]
    fn defaults_are_the_originals() {
        let d = Settings::default();
        assert_eq!(d.amount, 1.0);
        assert_eq!(d.radius, 24.0);
        assert_eq!(d.contrast, 1.0);
        assert_eq!(d.output_mode, OutputMode::Composite);
        assert!(!d.invert_lines);
        assert_eq!(d.line_threshold, 0.5);
        assert!(!d.linear);
        assert_eq!(OutputMode::LABELS, ["Composite", "Lines", "Lines Inverted"]);
        assert_eq!(OutputMode::from_popup(1), OutputMode::Composite);
        assert_eq!(OutputMode::from_popup(2), OutputMode::Lines);
        assert_eq!(OutputMode::from_popup(3), OutputMode::LinesInverted);
        assert_eq!(OutputMode::from_popup(0), OutputMode::DEFAULT);
        assert_eq!(OutputMode::from_popup(9), OutputMode::DEFAULT);
        assert_eq!(ENCODING_LABELS, ["sRGB", "Linear sRGB"]);
        assert_eq!(LINE_THRESHOLD_SCALE, 0.03);
        assert_eq!(GAMUT_SEARCH_STEPS, 12);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            amount: 99.0,
            radius: 9999.0,
            contrast: 0.0,
            line_threshold: -1.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.amount, MAX_AMOUNT);
        assert_eq!(s.radius, MAX_RADIUS);
        assert_eq!(s.contrast, MIN_CONTRAST);
        assert_eq!(s.line_threshold, 0.0);
        let s = Settings {
            amount: f32::NAN,
            radius: f32::INFINITY,
            contrast: f32::NAN,
            line_threshold: f32::NEG_INFINITY,
            ..Settings::default()
        }
        .sanitized();
        let d = Settings::default();
        assert_eq!(s.amount, d.amount);
        assert_eq!(s.radius, d.radius);
        assert_eq!(s.contrast, d.contrast);
        assert_eq!(s.line_threshold, d.line_threshold);
    }

    #[test]
    fn radius_one_disc_is_the_centre_tap_only() {
        // KNOWN_ISSUES 1-1: the radius-1 kernel degenerates to the
        // identity. The radius-1.6 kernel is the 9-tap pillbox:
        // centre 1, edges 0.6, corners ~0.185787.
        let small = disc_kernel(1.0);
        assert_eq!(small.len(), 1);
        assert_eq!((small[0].dx, small[0].dy), (0, 0));
        assert_eq!(small[0].weight, 1.0);
        let large = disc_kernel(1.6);
        assert_eq!(large.len(), 9);
        let weight = |dx: i32, dy: i32| {
            large
                .iter()
                .find(|t| t.dx == dx && t.dy == dy)
                .map(|t| t.weight)
        };
        assert_eq!(weight(0, 0), Some(1.0));
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            assert!((weight(dx, dy).unwrap() - 0.6).abs() < 1e-6, "{dx},{dy}");
        }
        for (dx, dy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
            assert!(
                (weight(dx, dy).unwrap() - 0.185787).abs() < 1e-5,
                "{dx},{dy}"
            );
        }
        let sum: f32 = large.iter().map(|t| t.weight).sum();
        assert!((sum - 4.143).abs() < 1e-3, "sum {sum}");
        // And the small disc really is the identity on any field.
        let v: Vec<f32> = (0..25).map(|i| i as f32 / 24.0).collect();
        let valid = vec![1.0f32; 25];
        for y in 0..5 {
            for x in 0..5 {
                assert_eq!(disc_at(&v, &valid, 5, 5, x, y, &small), v[y * 5 + x]);
            }
        }
    }

    #[test]
    fn amount_zero_is_the_identity() {
        let img = image(23, 17, |x, y| {
            [
                x as f32 / 22.0,
                y as f32 / 16.0,
                0.37,
                0.25 + (x % 4) as f32 * 0.25,
            ]
        });
        let out = render(
            Settings {
                amount: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn flat_image_is_the_identity_in_composite() {
        // No gradients -> no lines -> mask 0 everywhere -> the
        // composite passes every pixel through, at any settings.
        let img = image(37, 29, |_, _| [0.3, 0.55, 0.8, 0.6]);
        for s in [
            Settings::default(),
            Settings {
                amount: MAX_AMOUNT,
                radius: MAX_RADIUS,
                contrast: MAX_CONTRAST,
                line_threshold: 0.0,
                ..Settings::default()
            },
            Settings {
                invert_lines: true,
                linear: true,
                ..Settings::default()
            },
        ] {
            assert_eq!(render(s, &img), img, "{s:?}");
        }
        // Black and white flats too.
        for v in [0.0f32, 1.0] {
            let img = image(15, 11, |_, _| [v, v, v, 1.0]);
            assert_eq!(render(Settings::default(), &img), img);
        }
    }

    #[test]
    fn gray_pixels_never_change() {
        // Zero OKLab chroma stays zero chroma at any gain: a busy
        // grayscale image comes through the composite unchanged
        // (to float dust in the a/b components).
        let img = image(41, 31, |x, y| {
            let v = ((x * 31 + y * 17) % 23) as f32 / 22.0;
            [v, v, v, 1.0]
        });
        let out = render(
            Settings {
                amount: MAX_AMOUNT,
                ..Settings::default()
            },
            &img,
        );
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            for c in 0..3 {
                // The a/b dust of a gray (~1e-7 in Lab) amplified
                // by the gain: observed up to ~2e-6, far below an
                // 8-bit step (3.9e-3).
                assert!((p[c] - q[c]).abs() < 5e-6, "{p:?} vs {q:?}");
            }
            assert_eq!(p[3], q[3]);
        }
    }

    #[test]
    fn hue_is_preserved_and_chroma_grows_near_lines() {
        // Saturated colour with a dark line every 4 px: the mask
        // is strong across the whole frame, so chroma must grow
        // while the OKLab hue direction (a : b ratio) and L stay
        // put.
        let (w, h) = (64, 48);
        let img = image(w, h, |x, _| {
            if x % 4 == 3 {
                [0.05, 0.05, 0.05, 1.0]
            } else {
                [0.85, 0.3, 0.15, 1.0]
            }
        });
        let out = render(Settings::default(), &img);
        let lab_of = |p: [f32; 4]| {
            to_lab([
                srgb_to_linear(p[0]),
                srgb_to_linear(p[1]),
                srgb_to_linear(p[2]),
            ])
        };
        let chroma_of = |p: [f32; 4]| {
            let lab = lab_of(p);
            (lab[1] * lab[1] + lab[2] * lab[2]).sqrt()
        };
        let before = chroma_of(img.pixels[24 * w + 30]);
        let after = chroma_of(out.pixels[24 * w + 30]);
        assert!(after > before + 0.01, "near lines: {before} -> {after}");
        // Hue direction and lightness preserved where it applied.
        let lab_in = lab_of(img.pixels[24 * w + 30]);
        let lab_out = lab_of(out.pixels[24 * w + 30]);
        let ratio_in = lab_in[1] / lab_in[2];
        let ratio_out = lab_out[1] / lab_out[2];
        assert!(
            (ratio_out - ratio_in).abs() < 0.02 * ratio_in.abs(),
            "hue ratio {ratio_in} -> {ratio_out}"
        );
        assert!((lab_out[0] - lab_in[0]).abs() < 0.01, "L must stay");
        // With a small Radius the mask dies a few pixels from a
        // single line: a distant pixel is bit-identical.
        let single = image(w, h, |x, _| {
            if x == w / 2 {
                [0.05, 0.05, 0.05, 1.0]
            } else {
                [0.85, 0.3, 0.15, 1.0]
            }
        });
        let out = render(
            Settings {
                radius: 4.0,
                ..Settings::default()
            },
            &single,
        );
        assert_eq!(out.pixels[24 * w + 2], single.pixels[24 * w + 2]);
    }

    #[test]
    fn lines_modes_show_the_mask() {
        let (w, h) = (48, 32);
        let img = lined(w, h);
        // A small Radius keeps the mask local: it peaks at the
        // line (the blurred single column, ~0.15) and is exactly 0
        // beyond the blur's reach.
        let small = Settings {
            radius: 4.0,
            ..Settings::default()
        };
        let lines = render(
            Settings {
                output_mode: OutputMode::Lines,
                ..small
            },
            &img,
        );
        let inv = render(
            Settings {
                output_mode: OutputMode::LinesInverted,
                ..small
            },
            &img,
        );
        for i in 0..w * h {
            let a = lines.pixels[i];
            let b = inv.pixels[i];
            // Gray, complementary, alpha untouched.
            assert_eq!(a[0], a[1]);
            assert_eq!(a[1], a[2]);
            assert!((a[0] + b[0] - 1.0).abs() < 1e-6, "{a:?} {b:?}");
            assert_eq!(a[3], 1.0);
        }
        let at_line = inv.pixels[16 * w + w / 2][0];
        let far = inv.pixels[16 * w + 2][0];
        assert!(at_line > 0.1, "at the line: {at_line}");
        assert_eq!(far, 0.0, "beyond the blur's reach");
        // A flat image has no lines: Lines is all white, Lines
        // Inverted all black.
        let flat = image(16, 16, |_, _| [0.4, 0.4, 0.4, 1.0]);
        let l = render(
            Settings {
                output_mode: OutputMode::Lines,
                ..Settings::default()
            },
            &flat,
        );
        assert!(l.pixels.iter().all(|p| p[0] == 1.0));
        let li = render(
            Settings {
                output_mode: OutputMode::LinesInverted,
                ..Settings::default()
            },
            &flat,
        );
        assert!(li.pixels.iter().all(|p| p[0] == 0.0));
    }

    #[test]
    fn invert_lines_flips_the_detected_side() {
        // A step edge: dark left, bright right. The default
        // detector fires on the dark side of the step (L below its
        // pillbox average); Invert Lines fires on the bright side.
        let (w, h) = (48, 32);
        let img = image(w, h, |x, _| {
            if x < w / 2 {
                [0.15, 0.15, 0.15, 1.0]
            } else {
                [0.85, 0.85, 0.85, 1.0]
            }
        });
        let mask_of = |invert: bool| {
            render(
                Settings {
                    output_mode: OutputMode::LinesInverted,
                    invert_lines: invert,
                    radius: 1.0,
                    ..Settings::default()
                },
                &img,
            )
        };
        let dark_side = mask_of(false);
        let bright_side = mask_of(true);
        let y = 16 * w;
        assert!(
            dark_side.pixels[y + w / 2 - 1][0] > bright_side.pixels[y + w / 2 - 1][0],
            "dark side of the step"
        );
        assert!(
            bright_side.pixels[y + w / 2 + 1][0] > dark_side.pixels[y + w / 2 + 1][0],
            "bright side of the step"
        );
    }

    #[test]
    fn radius_quantization_plateau() {
        // KNOWN_ISSUES 2-1: Radius 1..2.59 quantize to the same box
        // radius, so the outputs are bit-identical; 2.6 differs.
        let img = lined(48, 32);
        let at = |radius: f32| {
            render(
                Settings {
                    output_mode: OutputMode::LinesInverted,
                    radius,
                    ..Settings::default()
                },
                &img,
            )
        };
        assert_eq!(at(1.0), at(2.0));
        assert_eq!(at(1.0), at(2.5));
        assert_ne!(at(1.0), at(2.6));
    }

    #[test]
    fn out_of_gamut_and_zero_alpha_pass_through() {
        // HDR / negative colours are outside the SDR gamut model:
        // the composite preserves them verbatim even under a mask.
        // (Use a lined image so the mask is nonzero at the line.)
        let (w, h) = (48, 32);
        let mut img = lined(w, h);
        for y in 0..h {
            img.pixels[y * w + w / 2] = [2.0, 0.5, 0.5, 1.0];
            img.pixels[y * w + w / 2 + 1] = [0.5, -0.25, 0.5, 1.0];
            img.pixels[y * w + 4] = [0.9, 0.2, 0.2, 0.0];
        }
        let out = render(
            Settings {
                amount: MAX_AMOUNT,
                ..Settings::default()
            },
            &img,
        );
        for y in 0..h {
            assert_eq!(out.pixels[y * w + w / 2], [2.0, 0.5, 0.5, 1.0]);
            assert_eq!(out.pixels[y * w + w / 2 + 1], [0.5, -0.25, 0.5, 1.0]);
            assert_eq!(out.pixels[y * w + 4], [0.9, 0.2, 0.2, 0.0]);
        }
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = if (x * y) % 7 == 0 { 1.0 } else { 0.2 };
            [v, 0.4, 0.9, ((x + y) % 5) as f32 * 0.25]
        });
        for mode in [
            OutputMode::Composite,
            OutputMode::Lines,
            OutputMode::LinesInverted,
        ] {
            let out = render(
                Settings {
                    output_mode: mode,
                    ..Settings::default()
                },
                &img,
            );
            for (p, q) in out.pixels.iter().zip(&img.pixels) {
                assert_eq!(p[3], q[3], "{mode:?}");
            }
        }
    }

    #[test]
    fn partial_alpha_weights_neighbours() {
        // A fully transparent half contributes no validity: the
        // line detector sees only the opaque half, and the
        // transparent half's mask stays 0 (its own flag needs
        // valid > 0), so Lines Inverted is black there even though
        // the opaque half has a line.
        let (w, h) = (48, 32);
        let img = image(w, h, |x, _| {
            if x < w / 2 {
                if x == w / 4 {
                    [0.1, 0.1, 0.1, 1.0]
                } else {
                    [0.5, 0.5, 0.5, 1.0]
                }
            } else {
                [0.5, 0.5, 0.5, 0.0]
            }
        });
        let out = render(
            Settings {
                output_mode: OutputMode::LinesInverted,
                radius: 1.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(out.pixels[16 * w + w / 4][0] > 0.2, "line in opaque half");
        assert!(
            out.pixels[16 * w + 3 * w / 4][0] == 0.0,
            "transparent half has no lines"
        );
    }

    #[test]
    fn partial_render_equals_full_render() {
        let img = image(50, 40, |x, y| {
            [
                (x * y % 17) as f32 / 16.0,
                x as f32 / 49.0,
                y as f32 / 39.0,
                1.0,
            ]
        });
        let s = Settings::default();
        let full = render(s, &img);
        for r in [
            Region {
                x: 0,
                y: 0,
                width: 50,
                height: 40,
            },
            Region {
                x: 10,
                y: 5,
                width: 20,
                height: 30,
            },
            Region {
                x: 45,
                y: 35,
                width: 5,
                height: 5,
            },
        ] {
            assert_eq!(render_region(s, &img, r), full.crop(r));
        }
    }

    #[test]
    fn same_for_every_worker_count() {
        let img = image(61, 43, |x, y| {
            let v = ((x as f32 * 0.37).sin() * 0.5 + 0.5) * (y as f32 / 42.0);
            [v, 1.0 - v, 0.5, 1.0]
        });
        let s = Settings::default();
        let one = render_with_workers(s, &img, 1);
        for workers in [2, 3, 8] {
            assert_eq!(render_with_workers(s, &img, workers), one, "{workers}");
        }
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let img = image(16, 16, |x, y| match (x + y) % 4 {
            0 => [f32::NAN, 2.0, -1.0, 1.0],
            1 => [f32::INFINITY, 0.5, 1e9, f32::NAN],
            2 => [8.0, 8.0, 8.0, 1.0],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 0.5],
        });
        let out = render(Settings::default(), &img);
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
            assert!((0.0..=1.0).contains(&p[3]), "{p:?}");
        }
    }

    #[test]
    fn oklab_roundtrip_is_tight() {
        // to_lab ∘ from_lab ≈ identity on in-gamut linear colours
        // (the composite's gain-1 shortcut relies on it).
        for rgb in [
            [0.0f32, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.8, 0.2, 0.1],
            [0.05, 0.4, 0.9],
            [0.25, 0.25, 0.25],
        ] {
            let back = from_lab(to_lab(rgb));
            for c in 0..3 {
                assert!((back[c] - rgb[c]).abs() < 1e-5, "{rgb:?} -> {back:?}");
            }
        }
        // Gray has (numerically) zero chroma.
        let lab = to_lab([0.3, 0.3, 0.3]);
        assert!(lab[1].abs() < 1e-6 && lab[2].abs() < 1e-6, "{lab:?}");
    }
}
