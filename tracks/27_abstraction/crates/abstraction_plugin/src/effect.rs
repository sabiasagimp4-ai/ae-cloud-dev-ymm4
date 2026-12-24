//! Abstraction: the cartoon pipeline of Winnemöller, Olsen & Gooch,
//! "Real-Time Video Abstraction" (SIGGRAPH 2006): flatten the image
//! with iterated bilateral filtering, band the tones with a soft
//! (tanh-shaped) quantization, and multiply dark DoG edge lines over
//! the result. Host independent (straight, normalized RGBA) so it can
//! be unit tested and previewed without After Effects.
//!
//! The pipeline is the Python prototype's (`paper_effects_round2.py`,
//! `eff_abstraction`), which quantizes each channel with a different
//! step count (R 8 / G 6 / B 4), so the bands misalign between
//! channels and the band boundaries pick up coloured fringes:
//! - flatten: 3 passes of a self-guided bilateral filter (radius 4,
//!   spatial sigma 3.0, range sigma 0.15), one channel at a time;
//! - quantize: per channel, `(floor(x * steps) + 0.5 + 0.5 * tanh(
//!   (frac(x * steps) - 0.5) * 6)) / steps`;
//! - edges: a Difference of Gaussians of the input luminance
//!   (sigma 2 minus sigma 4, gain 9, clipped to 0..1), multiplied in
//!   as `(1 - Edge * edge)`.
//!
//! Parameter defaults are the prototype's constants, so the default
//! render is the prototype's look, with one deliberate exception:
//! the DoG stage is widened and gained up (sigma 2 / 4, gain 9
//! instead of the prototype's sigma 1 / 2, gain 6), tuned in the
//! looks loop toward the user's target image (see `DOG_GAIN`).
//! Differences from the prototype: the DoG Gaussians are truncated
//! at 3 sigma + 1 (the repository's convention,
//! `tracks/10_ostromoukhov_dither`) instead of scipy's 4 sigma,
//! which shortens the kernels' far tails (renormalized); and the
//! transcendentals are `ae_detmath` (no libm): the tanh is
//! evaluated in f64 and rounded to f32, and the bilateral range
//! weights are read from a look-up table built from
//! `ae_detmath::exp` and interpolated in f32 (the 2026-11-28
//! approximation round, under the user's ~1%-of-full-scale error
//! policy; see the bilateral section's notes). Both are far below
//! one 8-bit level.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN
//! is 0; alpha clipped to 0..1). Colour is not clipped: the soft
//! quantization is defined for any finite input, so HDR values keep
//! their (banded) magnitude.
//!
//! A partial render computes the whole layer and crops it (the
//! plug-in asks AE for the whole layer), so it is bit-identical to
//! the full render by construction. Sigmas and the bilateral radius
//! are in rendered pixels and are not scaled by the host's
//! downsampling. Every output pixel is computed independently with
//! a fixed accumulation order, so the result does not depend on the
//! worker count.

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::{blur_plane, gaussian_kernel};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Largest Smooth (bilateral passes).
pub const MAX_SMOOTH: u32 = 10;

/// The slider's range end for Smooth (larger values can be typed in).
pub const SLIDER_MAX_SMOOTH: u32 = 5;

/// Smallest Quantize (step-count multiplier).
pub const MIN_QUANTIZE: f32 = 0.25;

/// Largest Quantize (step-count multiplier).
pub const MAX_QUANTIZE: f32 = 8.0;

/// The slider's range end for Quantize (larger values can be typed in).
pub const SLIDER_MAX_QUANTIZE: f32 = 2.0;

/// Largest Edge (DoG line strength).
pub const MAX_EDGE: f32 = 1.5;

/// Bilateral window radius in pixels (the prototype's `radius=4`,
/// a 9x9 window).
pub const BILATERAL_RADIUS: i32 = 4;

/// Bilateral spatial sigma (the prototype's `sigma_s=3.0`).
pub const BILATERAL_SIGMA_S: f64 = 3.0;

/// Bilateral range sigma (the prototype's `sigma_r=0.15`).
pub const BILATERAL_SIGMA_R: f64 = 0.15;

/// Soft-quantization steps per channel at Quantize = 1 (the
/// prototype's `(8, 6, 4)`).
pub const QUANTIZE_STEPS: [f32; 3] = [8.0, 6.0, 4.0];

/// Steepness of the quantization's tanh (the prototype's `phi=6.0`).
pub const QUANTIZE_PHI: f64 = 6.0;

/// Narrow DoG sigma. The prototype's is 1.0; the looks loop widened
/// the pair to 2.0 / 4.0 toward the user's target image (see
/// `DOG_GAIN`).
pub const DOG_SIGMA_NARROW: f64 = 2.0;

/// Wide DoG sigma. The prototype's is 2.0; widened to 4.0 with the
/// narrow one (see `DOG_GAIN`).
pub const DOG_SIGMA_WIDE: f64 = 4.0;

/// DoG gain before the 0..1 clip, and the story of the DoG tuning:
/// the prototype's edge stage is `gauss(gray, 1) - gauss(gray, 2)`
/// at gain 6. The user's target image (`user_pick_abstraction_B.jpg`)
/// has the same strong lines as the prototype but visibly darker,
/// denser mid-strength lines (hair strands, curtain folds, wall
/// hatching) — the signature of a *wider* DoG, which answers soft
/// shading ramps the narrow pair barely sees, while step edges
/// saturate either way. Raising the gain (tried: 8) or Edge (tried:
/// 1.0 / 1.5) instead darkened the strong lines far past the target.
/// The widened pair (2 / 4) at gain 9 reproduces the target's line
/// luminance almost exactly (measured on animeB: strong-line pixels
/// 0.296 vs the target's 0.295, mid-strength 0.391 vs 0.390, where
/// the prototype's constants give 0.301 / 0.430).
pub const DOG_GAIN: f32 = 9.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Bilateral flattening passes (the prototype's 3).
    pub smooth: u32,
    /// Multiplier on the per-channel step counts (1 = the
    /// prototype's 8 / 6 / 4).
    pub quantize: f32,
    /// DoG line strength (the prototype's 0.7).
    pub edge: f32,
    /// Blend with the input, as a fraction (1 = the full effect).
    pub mix: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            smooth: 3,
            quantize: 1.0,
            edge: 0.7,
            mix: 1.0,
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
            smooth: self.smooth.min(MAX_SMOOTH),
            quantize: keep(self.quantize, MIN_QUANTIZE, MAX_QUANTIZE, d.quantize),
            edge: keep(self.edge, 0.0, MAX_EDGE, d.edge),
            mix: keep(self.mix, 0.0, 1.0, d.mix),
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic transcendentals (ae_detmath, no libm)

/// Hyperbolic tangent from `ae_detmath::exp`:
/// `tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)`. The soft quantization
/// only ever passes `|x| < 3`, where this is perfectly conditioned.
fn tanh_det(x: f64) -> f64 {
    let e = ae_detmath::exp(2.0 * x);
    (e - 1.0) / (e + 1.0)
}

/// The prototype's `soft_quantize`: a staircase whose steps are
/// smoothed by a tanh, so band boundaries are soft instead of hard.
/// Exact fixed points at `(k + 0.5) / steps`.
fn soft_quantize(x: f32, steps: f32) -> f32 {
    let scaled = x * steps;
    let fl = scaled.floor();
    let frac = scaled - fl;
    let t = tanh_det((frac as f64 - 0.5) * QUANTIZE_PHI) as f32;
    (fl + 0.5 + 0.5 * t) / steps
}

// ---------------------------------------------------------------------------
// Bilateral flattening (the prototype's shift-based joint bilateral,
// self-guided: guide == the channel being filtered)
//
// Optimisation notes (2026-11-27, all bit-preserving; the reference
// test below pins the output to the original formulation): the tap
// loop reads the nine window rows through pre-sliced rows and skips
// the per-tap edge clamp for interior pixels, and a neighbour equal
// to the centre skips the range exp (exp(0) is exactly 1). A memo
// table for the range weight was tried and rejected on measurement:
// the arguments repeat heavily (99.9% of first-pass taps, ~82% in
// later passes at 960x540), but on the build VM a random probe into
// a table big enough to hold the working set costs more than the
// ~10 ns the deterministic exp takes in situ, at every table size
// from 2^11 to 2^20 entries and on anime content as well as the
// parity photo (up to 58% slower). Revisit only on hardware whose
// memory latency is known to beat that trade-off.
//
// Approximation round (2026-11-28, under the user's relaxed accuracy
// policy: approximations allowed within ~1% of full scale): the
// per-tap range weight no longer calls `ae_detmath::exp`. It reads a
// small look-up table of exp(-t) over t = d^2 * range_scale in
// [0, RANGE_LUT_T_MAX] with linear interpolation, all in f32. This
// is a different trade from the rejected memo table: the table is
// tiny (1025 f32 entries, L1-resident), indexed by arithmetic rather
// than by hashing the argument, and interpolation keeps the weight's
// relative error at ~3e-5 (the interpolation error of exp over one
// segment is h^2/8 with h = 16/1024), three orders under the budget.
// Beyond t = 16 the exact weight is below 1.2e-7, under the f32
// accumulation's resolution against a weight sum that is >= 1, so
// the table's last value stands in for the whole tail. The reference
// test below now pins the output to the original formulation within
// a stated tolerance instead of bit for bit.

/// Range-weight LUT: number of interpolation segments over
/// [0, RANGE_LUT_T_MAX] (the table has one more entry than this).
const RANGE_LUT_STEPS: usize = 1024;

/// Range-weight LUT: the largest tabulated t = d^2 * range_scale.
/// exp(-16) ~= 1.1e-7; larger t clamps to the last entry.
const RANGE_LUT_T_MAX: f32 = 16.0;

/// The range-weight table for one bilateral pass, built from
/// `ae_detmath::exp` (1025 evaluations per pass, against ~168M taps
/// at 1080p: the build cost is noise). Entry i is exp(-i * h) with
/// h = RANGE_LUT_T_MAX / RANGE_LUT_STEPS, as f32.
fn range_weight_lut() -> [f32; RANGE_LUT_STEPS + 1] {
    let h = RANGE_LUT_T_MAX as f64 / RANGE_LUT_STEPS as f64;
    let mut lut = [0.0f32; RANGE_LUT_STEPS + 1];
    for (i, e) in lut.iter_mut().enumerate() {
        *e = ae_detmath::exp(-(i as f64 * h)) as f32;
    }
    lut
}

/// The bilateral range weight exp(-d^2 * range_scale) for a sample
/// `d` away from the centre, from the LUT with linear interpolation.
/// At d == 0 the interpolation lands exactly on entry 0, so a flat
/// neighbourhood still gets weight exactly 1.
#[inline(always)]
fn range_weight(lut: &[f32; RANGE_LUT_STEPS + 1], d: f32) -> f32 {
    // The table coordinate of t = d^2 * range_scale, with the two
    // constant factors folded into one (both are compile-time
    // constants, so this is a single multiply per tap).
    let xscale = (1.0 / (2.0 * BILATERAL_SIGMA_R * BILATERAL_SIGMA_R)) as f32
        * (RANGE_LUT_STEPS as f32 / RANGE_LUT_T_MAX);
    let x = (d * d * xscale).min(RANGE_LUT_STEPS as f32);
    let i = (x as usize).min(RANGE_LUT_STEPS - 1);
    let f = x - i as f32;
    lut[i] + (lut[i + 1] - lut[i]) * f
}

/// The per-pixel tap loop of [`bilateral_into`], in the original
/// accumulation order (window rows top to bottom, left to right
/// within a row). The two arms differ only in how a tap reads its
/// sample: `clamp` resolves the edge clamp per tap, `direct` reads
/// an interior window whose indices are known to be in bounds. The
/// range weight comes from the LUT (see the approximation note
/// above), so a tap's weight differs from the direct
/// `ae_detmath::exp` evaluation by the LUT's interpolation error
/// (~3e-5 relative at most).
macro_rules! bilateral_pixel {
    ($rows:expr, $ws:expr, $lut:expr, $center:expr, $x:expr, clamp) => {{
        let mut acc = 0.0f32;
        let mut wsum = 0.0f32;
        for oy in 0..9usize {
            let srow = $rows[oy];
            let wsrow = &$ws[oy * 9..oy * 9 + 9];
            for ox in 0..9usize {
                let sx = ($x as i32 + ox as i32 - BILATERAL_RADIUS).clamp(0, srow.len() as i32 - 1)
                    as usize;
                let v = srow[sx];
                let weight = wsrow[ox] * range_weight($lut, v - $center);
                acc += weight * v;
                wsum += weight;
            }
        }
        acc / wsum.max(1e-9)
    }};
    ($rows:expr, $ws:expr, $lut:expr, $center:expr, $x:expr, direct) => {{
        let mut acc = 0.0f32;
        let mut wsum = 0.0f32;
        for oy in 0..9usize {
            let srow = $rows[oy];
            let wsrow = &$ws[oy * 9..oy * 9 + 9];
            for ox in 0..9usize {
                let v = srow[$x + ox - BILATERAL_RADIUS as usize];
                let weight = wsrow[ox] * range_weight($lut, v - $center);
                acc += weight * v;
                wsum += weight;
            }
        }
        acc / wsum.max(1e-9)
    }};
}

/// One bilateral pass over a single channel plane, written into
/// `out` (ping-ponged with the source by the caller). The window is
/// clamped to the edge (the prototype's `np.pad(..., mode='edge')`).
fn bilateral_into(src: &[f32], out: &mut [f32], w: usize, h: usize, workers: usize) {
    let r = BILATERAL_RADIUS;
    // Spatial weights, fixed for the whole pass.
    let mut ws = [0.0f32; ((2 * BILATERAL_RADIUS + 1) * (2 * BILATERAL_RADIUS + 1)) as usize];
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = (dx * dx + dy * dy) as f64;
            ws[((dy + r) * (2 * r + 1) + (dx + r)) as usize] =
                ae_detmath::exp(-d2 / (2.0 * BILATERAL_SIGMA_S * BILATERAL_SIGMA_S)) as f32;
        }
    }
    let lut = range_weight_lut();
    for_each_row_chunk(out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            // The nine (edge-clamped) source rows of this output row.
            let mut rows = [&[][..]; 9];
            for oy in -r..=r {
                let sy = (y as i32 + oy).clamp(0, h as i32 - 1) as usize;
                rows[(oy + r) as usize] = &src[sy * w..sy * w + w];
            }
            let interior_y = y as i32 >= r && y as i32 + r < h as i32;
            if interior_y && w > (2 * r) as usize {
                let ru = r as usize;
                for x in 0..ru {
                    let center = rows[ru][x];
                    row[x] = bilateral_pixel!(rows, ws, &lut, center, x, clamp);
                }
                for x in ru..w - ru {
                    let center = rows[ru][x];
                    row[x] = bilateral_pixel!(rows, ws, &lut, center, x, direct);
                }
                for x in w - ru..w {
                    let center = rows[ru][x];
                    row[x] = bilateral_pixel!(rows, ws, &lut, center, x, clamp);
                }
            } else {
                for x in 0..w {
                    let center = rows[r as usize][x];
                    row[x] = bilateral_pixel!(rows, ws, &lut, center, x, clamp);
                }
            }
        }
    });
}

/// One bilateral pass over a single channel plane. The window is
/// clamped to the edge (the prototype's `np.pad(..., mode='edge')`).
/// Allocating convenience wrapper around [`bilateral_into`], kept
/// for the unit tests.
#[cfg(test)]
fn bilateral_plane(src: &[f32], w: usize, h: usize, workers: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    bilateral_into(src, &mut out, w, h, workers);
    out
}

// ---------------------------------------------------------------------------
// Gaussian blur (the repository's kernel convention, as in track 15)

/// Separable Gaussian blur of a single channel plane.
fn gaussian_blur(f: &[f32], w: usize, h: usize, sigma: f64, workers: usize) -> Vec<f32> {
    blur_plane(f, w, h, &gaussian_kernel(sigma), workers)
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
    // Every stage from here on is elementwise or row-partitioned, so
    // the row-chunk parallelism cannot change any pixel's value.
    let mut clean_pixels = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut clean_pixels, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let src_row = &input.pixels[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (dst, p) in row.iter_mut().zip(src_row.iter()) {
                *dst = [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    sanitize(p[3], 0.0, 1.0, 0.0),
                ];
            }
        }
    });
    let clean = Image::new(w, h, clean_pixels);
    // Mix at zero is the identity, exactly.
    if s.mix == 0.0 {
        return clean;
    }
    // Split into channel planes and flatten each with `smooth`
    // self-guided bilateral passes (all three channels read the same
    // previous state, as in the prototype's np.stack).
    let mut planes: [Vec<f32>; 3] = [vec![0.0; w * h], vec![0.0; w * h], vec![0.0; w * h]];
    for (c, plane) in planes.iter_mut().enumerate() {
        for_each_row_chunk(plane, w, workers, |y0, chunk| {
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let src_row = &clean.pixels[(y0 + dy) * w..(y0 + dy + 1) * w];
                for (dst, p) in row.iter_mut().zip(src_row.iter()) {
                    *dst = p[c];
                }
            }
        });
    }
    // Ping-pong with a scratch plane instead of allocating a fresh
    // output plane per pass.
    let mut scratch = vec![0.0f32; w * h];
    for _ in 0..s.smooth {
        for plane in planes.iter_mut() {
            bilateral_into(plane, &mut scratch, w, h, workers);
            std::mem::swap(plane, &mut scratch);
        }
    }
    // Soft quantization, per channel (the 8 / 6 / 4 misalignment is
    // the point of the effect).
    for (c, plane) in planes.iter_mut().enumerate() {
        let steps = QUANTIZE_STEPS[c] * s.quantize;
        for_each_row_chunk(plane, w, workers, |_, chunk| {
            for v in chunk.iter_mut() {
                *v = soft_quantize(*v, steps);
            }
        });
    }
    // DoG edge lines from the *input* luminance (the prototype reads
    // the original image, not the flattened one). Skipped entirely
    // when Edge is 0: the multiplier would be 1 everywhere.
    let edge_map: Vec<f32> = if s.edge > 0.0 {
        let mut gray = vec![0.0f32; w * h];
        for_each_row_chunk(&mut gray, w, workers, |y0, chunk| {
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let src_row = &clean.pixels[(y0 + dy) * w..(y0 + dy + 1) * w];
                for (dst, p) in row.iter_mut().zip(src_row.iter()) {
                    *dst = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                }
            }
        });
        let narrow = gaussian_blur(&gray, w, h, DOG_SIGMA_NARROW, workers);
        let wide = gaussian_blur(&gray, w, h, DOG_SIGMA_WIDE, workers);
        let mut edge_map = vec![0.0f32; w * h];
        for_each_row_chunk(&mut edge_map, w, workers, |y0, chunk| {
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let i0 = (y0 + dy) * w;
                for (j, dst) in row.iter_mut().enumerate() {
                    let i = i0 + j;
                    *dst = (-(narrow[i] - wide[i]) * DOG_GAIN).clamp(0.0, 1.0);
                }
            }
        });
        edge_map
    } else {
        vec![0.0; w * h]
    };
    // Composite: lines multiply the quantized colour, then Mix
    // blends the result with the (sanitized) input.
    let m = s.mix;
    let mut pixels = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut pixels, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let i0 = (y0 + dy) * w;
            for (j, dst) in row.iter_mut().enumerate() {
                let i = i0 + j;
                let line = 1.0 - s.edge * edge_map[i];
                let src = clean.pixels[i];
                *dst = [
                    src[0] * (1.0 - m) + planes[0][i] * line * m,
                    src[1] * (1.0 - m) + planes[1][i] * line * m,
                    src[2] * (1.0 - m) + planes[2][i] * line * m,
                    src[3],
                ];
            }
        }
    });
    Image::new(w, h, pixels)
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

    /// Tones that are exact fixed points of the default soft
    /// quantization in every channel ((k + 0.5) / steps).
    const DARK: [f32; 3] = [1.5 / 8.0, 1.5 / 6.0, 1.5 / 4.0];
    const LIGHT: [f32; 3] = [5.5 / 8.0, 4.5 / 6.0, 3.5 / 4.0];

    /// Left half DARK, right half LIGHT, opaque.
    fn step_image(w: usize, h: usize) -> Image {
        image(w, h, |x, _| {
            let c = if x < w / 2 { DARK } else { LIGHT };
            [c[0], c[1], c[2], 1.0]
        })
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.smooth, 3);
        assert_eq!(d.quantize, 1.0);
        assert_eq!(d.edge, 0.7);
        assert_eq!(d.mix, 1.0);
        assert_eq!(BILATERAL_RADIUS, 4);
        assert_eq!(BILATERAL_SIGMA_S, 3.0);
        assert_eq!(BILATERAL_SIGMA_R, 0.15);
        assert_eq!(QUANTIZE_STEPS, [8.0, 6.0, 4.0]);
        assert_eq!(QUANTIZE_PHI, 6.0);
        // Not the prototype's sigma 1 / 2 at gain 6: widened and
        // gained in the looks loop toward the user's target image
        // (see the constants' documentation).
        assert_eq!(DOG_SIGMA_NARROW, 2.0);
        assert_eq!(DOG_SIGMA_WIDE, 4.0);
        assert_eq!(DOG_GAIN, 9.0);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            smooth: 99,
            quantize: 99.0,
            edge: -1.0,
            mix: 2.0,
        }
        .sanitized();
        assert_eq!(s.smooth, MAX_SMOOTH);
        assert_eq!(s.quantize, MAX_QUANTIZE);
        assert_eq!(s.edge, 0.0);
        assert_eq!(s.mix, 1.0);
        let s = Settings {
            smooth: 2,
            quantize: 0.0,
            edge: f32::NAN,
            mix: f32::INFINITY,
        }
        .sanitized();
        assert_eq!(s.smooth, 2);
        assert_eq!(s.quantize, MIN_QUANTIZE);
        assert_eq!(s.edge, Settings::default().edge);
        assert_eq!(s.mix, Settings::default().mix);
    }

    #[test]
    fn mix_zero_is_the_identity() {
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
                mix: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn soft_quantize_fixed_points_and_bands() {
        for steps in QUANTIZE_STEPS {
            // (k + 0.5) / steps is returned exactly (tanh(0) == 0).
            for k in 0..steps as i32 {
                let x = (k as f32 + 0.5) / steps;
                assert_eq!(soft_quantize(x, steps), x, "steps {steps} k {k}");
            }
            // Monotone non-decreasing, and never far from the input:
            // the band centres attract, the worst deviation is at the
            // band edges and stays under 0.31 / steps.
            let mut prev = f32::NEG_INFINITY;
            for i in 0..=100 {
                let x = i as f32 / 100.0;
                let q = soft_quantize(x, steps);
                assert!(q >= prev, "steps {steps} x {x}");
                assert!((q - x).abs() < 0.31 / steps, "steps {steps} x {x} q {q}");
                prev = q;
            }
        }
        // More steps (Quantize up) tracks the input more closely.
        let err = |steps: f32| {
            (0..=200)
                .map(|i| {
                    let x = i as f32 / 200.0;
                    (soft_quantize(x, steps) - x).abs()
                })
                .fold(0.0f32, f32::max)
        };
        assert!(err(16.0) < err(8.0));
        assert!(err(8.0) < err(2.0));
    }

    #[test]
    fn bilateral_keeps_flat_fields_and_hard_edges() {
        // A flat plane comes back unchanged.
        let flat = vec![0.42f32; 15 * 11];
        let out = bilateral_plane(&flat, 15, 11, 1);
        for v in &out {
            assert!((v - 0.42).abs() < 1e-6, "{v}");
        }
        // A hard 0 -> 1 step survives: the range weight across the
        // step is exp(-1 / (2 * 0.15^2)) ~ 2e-10, so the dark side
        // stays dark and the light side stays light.
        let (w, h) = (24, 9);
        let step: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 0.0 } else { 1.0 })
            .collect();
        let out = bilateral_plane(&step, w, h, 1);
        for y in 0..h {
            assert!(
                out[y * w + w / 2 - 1] < 1e-5,
                "dark side {} ",
                out[y * w + w / 2 - 1]
            );
            assert!(
                out[y * w + w / 2] > 1.0 - 1e-5,
                "light side {}",
                out[y * w + w / 2]
            );
        }
    }

    /// The original bilateral pass, written out plainly: per-tap
    /// edge clamping and a direct `ae_detmath::exp` per tap. Until
    /// 2026-11-27 the optimised `bilateral_plane` had to agree with
    /// it bit for bit; under the user's relaxed accuracy policy
    /// (2026-11-28, ~1% of full scale) the LUT range weight only has
    /// to agree within the tolerance asserted below.
    fn bilateral_reference(src: &[f32], w: usize, h: usize) -> Vec<f32> {
        let r = BILATERAL_RADIUS;
        let mut ws = [0.0f32; 81];
        for dy in -r..=r {
            for dx in -r..=r {
                let d2 = (dx * dx + dy * dy) as f64;
                ws[((dy + r) * (2 * r + 1) + (dx + r)) as usize] =
                    ae_detmath::exp(-d2 / (2.0 * BILATERAL_SIGMA_S * BILATERAL_SIGMA_S)) as f32;
            }
        }
        let range_scale = 1.0 / (2.0 * BILATERAL_SIGMA_R * BILATERAL_SIGMA_R);
        let mut out = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let center = src[y * w + x];
                let mut acc = 0.0f32;
                let mut wsum = 0.0f32;
                for oy in -r..=r {
                    let sy = (y as i32 + oy).clamp(0, h as i32 - 1) as usize;
                    for ox in -r..=r {
                        let sx = (x as i32 + ox).clamp(0, w as i32 - 1) as usize;
                        let v = src[sy * w + sx];
                        let d = (v - center) as f64;
                        let weight = ws[((oy + r) * (2 * r + 1) + (ox + r)) as usize]
                            * (ae_detmath::exp(-d * d * range_scale) as f32);
                        acc += weight * v;
                        wsum += weight;
                    }
                }
                out[y * w + x] = acc / wsum.max(1e-9);
            }
        }
        out
    }

    #[test]
    fn bilateral_matches_the_reference_within_tolerance() {
        // Deterministic pseudo-random planes (a fixed LCG), mixing
        // smooth ramps, repeated values (the d == 0 case and the
        // memo table), 8-bit-like steps, negatives and HDR values.
        //
        // Policy change (2026-11-28): this test used to assert bit
        // equality against the reference. The bilateral's range
        // weight now comes from an interpolating LUT (see the
        // approximation note at `range_weight_lut`), so the assert
        // is a tolerance: 1e-3 absolute (~0.26 of an 8-bit level,
        // 0.1% of full scale — a tenth of the programme's 1%
        // budget). The bound the LUT design predicts for one pass
        // is the plane's value range (~8 here) times the weight's
        // ~3e-5 relative interpolation error, ~2.5e-4; the asserted
        // 1e-3 leaves 4x headroom over that and over the deviation
        // measured on the parity images (max 0.0013 after 9 passes
        // at 1080p defaults/strong).
        const TOL: f32 = 1e-3;
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for (w, h) in [(37usize, 23usize), (64, 48), (9, 9), (13, 5), (200, 3)] {
            let plane: Vec<f32> = (0..w * h)
                .map(|i| {
                    let n = next();
                    match n % 5 {
                        0 => (n % 256) as f32 / 255.0,
                        1 => (i % w) as f32 / w as f32,
                        2 => ((n >> 8) % 1000) as f32 / 1000.0 * 8.0 - 2.0,
                        3 => 0.42,
                        _ => (n % 64) as f32 / 64.0,
                    }
                })
                .collect();
            let want = bilateral_reference(&plane, w, h);
            for workers in [1, 2, 4] {
                let got = bilateral_plane(&plane, w, h, workers);
                let max_dev = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_dev <= TOL,
                    "w={w} h={h} workers={workers}: max deviation {max_dev} > {TOL}"
                );
            }
        }
    }

    #[test]
    fn smooth_flattens_low_contrast_detail() {
        // A 1-pixel checkerboard of two close tones (difference well
        // under the range sigma, so the bilateral mixes them freely).
        // By symmetry every interior pixel converges to the same
        // value, so the output range collapses. The interior window
        // stays 14 px from the border, beyond the flattening's reach
        // (3 passes x radius 4 = 12), where edge clamping would break
        // the symmetry.
        let (w, h) = (64, 48);
        let img = image(w, h, |x, y| {
            let v = if (x + y) % 2 == 0 { 0.40 } else { 0.45 };
            [v, v, v, 1.0]
        });
        let range = |out: &Image| {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for y in 14..h - 14 {
                for x in 14..w - 14 {
                    let v = out.pixels[y * w + x][0];
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            hi - lo
        };
        let base = Settings {
            edge: 0.0,
            ..Settings::default()
        };
        let r0 = range(&render(Settings { smooth: 0, ..base }, &img));
        let r3 = range(&render(Settings { smooth: 3, ..base }, &img));
        assert!(r0 > 0.05, "unflattened range {r0}");
        assert!(r3 < r0 * 0.25, "flattened range {r3} vs {r0}");
    }

    #[test]
    fn edge_zero_draws_no_lines() {
        // Both tones are exact quantization fixed points and Smooth
        // is off, so with Edge = 0 the render is the input, exactly:
        // nothing darkens the boundary.
        let img = step_image(40, 20);
        let out = render(
            Settings {
                smooth: 0,
                edge: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
        // With Edge at full strength the dark side of the boundary
        // is multiplied down hard.
        let out = render(
            Settings {
                smooth: 0,
                edge: MAX_EDGE,
                ..Settings::default()
            },
            &img,
        );
        let boundary = out.pixels[10 * 40 + 19];
        assert!(boundary[0] < DARK[0] * 0.8, "{boundary:?}");
        assert!(boundary[1] < DARK[1] * 0.8, "{boundary:?}");
        // Far from the boundary nothing changes (within the blur
        // kernels' float noise in flat fields, ~1e-7).
        for (i, tone) in [(2usize, DARK), (38usize, LIGHT)] {
            let p = out.pixels[10 * 40 + i];
            for c in 0..3 {
                assert!((p[c] - tone[c]).abs() < 1e-5, "{p:?} vs {tone:?}");
            }
            assert_eq!(p[3], 1.0);
        }
    }

    #[test]
    fn flat_image_has_no_lines_at_any_setting() {
        // A flat field has no DoG response, so even maximum Edge
        // draws nothing; the bilateral passes and the quantization
        // (a fixed point) also leave it alone, up to float noise in
        // the bilateral's weighted average.
        let img = image(19, 13, |_, _| [DARK[0], DARK[1], DARK[2], 1.0]);
        let out = render(
            Settings {
                smooth: MAX_SMOOTH,
                edge: MAX_EDGE,
                ..Settings::default()
            },
            &img,
        );
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            for c in 0..3 {
                assert!((p[c] - q[c]).abs() < 1e-5, "{p:?} vs {q:?}");
            }
            assert_eq!(p[3], q[3]);
        }
    }

    #[test]
    fn smooth_zero_and_quantize_extremes_stay_finite() {
        let img = image(31, 21, |x, y| {
            [x as f32 / 30.0, y as f32 / 20.0, (x + y) as f32 / 50.0, 1.0]
        });
        for quantize in [MIN_QUANTIZE, MAX_QUANTIZE] {
            let out = render(
                Settings {
                    smooth: 0,
                    quantize,
                    ..Settings::default()
                },
                &img,
            );
            for p in &out.pixels {
                assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
            }
            // Quantization actually bites at both ends of the range.
            assert_ne!(out, img);
        }
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = if (x * y) % 7 == 0 { 1.0 } else { 0.2 };
            [v, v, v, ((x + y) % 5) as f32 * 0.25]
        });
        let out = render(Settings::default(), &img);
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(p[3], q[3]);
        }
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
        // An HDR field keeps its magnitude through the quantization
        // (the bands continue past 1, nothing clips): a flat 8.0
        // renders as ~8.0 (the nearest band structure), not as 1.0.
        let hot = render(
            Settings::default(),
            &Image::new(9, 9, vec![[8.0, 8.0, 8.0, 1.0]; 81]),
        );
        for p in &hot.pixels {
            assert!(p[0] > 7.9, "{p:?}");
        }
    }
    #[test]
    #[ignore]
    fn zz_range_bench() {
        let (w, h) = (1920usize, 1080usize);
        let px = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                [
                    x / w as f32,
                    y / h as f32,
                    ((x + y) * 0.01).sin() * 0.5 + 0.5,
                    1.0,
                ]
            })
            .collect();
        let img = Image::new(w, h, px);
        for (name, s) in [
            ("default", Settings::default()),
            (
                "smooth 5",
                Settings {
                    smooth: 5,
                    ..Settings::default()
                },
            ),
            (
                "smooth 10 q8",
                Settings {
                    smooth: MAX_SMOOTH,
                    quantize: MAX_QUANTIZE,
                    edge: MAX_EDGE,
                    ..Settings::default()
                },
            ),
        ] {
            let t = std::time::Instant::now();
            let out = render(s, &img);
            assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
            eprintln!("BENCH {name}: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }
}
