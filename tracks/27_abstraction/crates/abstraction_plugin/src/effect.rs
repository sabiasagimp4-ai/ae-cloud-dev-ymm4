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
use ae_plugin_kit::imaging::gaussian_kernel;
use ae_plugin_kit::imaging::weigh::{weigh_along, weigh_lines};
use ae_plugin_kit::parallel::{new_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};
use ae_plugin_kit::simd::with_avx2;
use std::ops::Range;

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

/// [`soft_quantize`] of every value.
fn soft_quantize_row(row: &[f32], steps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    let done = if ae_detmath::x4::available() {
        // SAFETY: AVX2 is present.
        unsafe { soft_quantize_avx2(row, steps, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (o, &v) in out.iter_mut().zip(row).skip(done) {
        *o = soft_quantize(v, steps);
    }
}

/// Returns the number of values done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn soft_quantize_avx2(row: &[f32], steps: f32, out: &mut [f32]) -> usize {
    use ae_plugin_kit::imaging::avx2::in_f64;
    use std::arch::x86_64::*;
    let steps = _mm256_set1_ps(steps);
    let half = _mm256_set1_ps(0.5);
    for (o, v) in out.chunks_exact_mut(8).zip(row.chunks_exact(8)) {
        // SAFETY: eight values each.
        unsafe {
            let scaled = _mm256_mul_ps(_mm256_loadu_ps(v.as_ptr()), steps);
            let fl = _mm256_floor_ps(scaled);
            let t = in_f64(_mm256_sub_ps(scaled, fl), |frac| {
                let x = _mm256_sub_pd(frac, _mm256_set1_pd(0.5));
                let x = _mm256_mul_pd(x, _mm256_set1_pd(QUANTIZE_PHI));
                // tanh_det
                let e = ae_detmath::x4::avx2::exp(_mm256_mul_pd(_mm256_set1_pd(2.0), x));
                let one = _mm256_set1_pd(1.0);
                _mm256_div_pd(_mm256_sub_pd(e, one), _mm256_add_pd(e, one))
            });
            let v = _mm256_add_ps(_mm256_add_ps(fl, half), _mm256_mul_ps(half, t));
            _mm256_storeu_ps(o.as_mut_ptr(), _mm256_div_ps(v, steps));
        }
    }
    row.len().min(out.len()) / 8 * 8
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

/// What every bilateral pass reads: the range-weight table and the
/// spatial weights.
struct Weights {
    /// Entry i is exp(-i * h) with h = RANGE_LUT_T_MAX / RANGE_LUT_STEPS,
    /// from `ae_detmath::exp`, and the step to entry i + 1.
    range: [[f32; 2]; RANGE_LUT_STEPS],
    /// By window row, then column.
    spatial: [f32; TAPS],
}

impl Weights {
    fn new() -> Self {
        let h = RANGE_LUT_T_MAX as f64 / RANGE_LUT_STEPS as f64;
        let entry = |i: usize| ae_detmath::exp(-(i as f64 * h)) as f32;
        let r = BILATERAL_RADIUS;
        Self {
            range: std::array::from_fn(|i| [entry(i), entry(i + 1) - entry(i)]),
            spatial: std::array::from_fn(|i| {
                let (dy, dx) = (i as i32 / (2 * r + 1) - r, i as i32 % (2 * r + 1) - r);
                let d2 = (dx * dx + dy * dy) as f64;
                ae_detmath::exp(-d2 / (2.0 * BILATERAL_SIGMA_S * BILATERAL_SIGMA_S)) as f32
            }),
        }
    }
}

/// The table coordinate per squared distance: the two constant factors
/// of t = d^2 * range_scale and its table step in one multiplication.
const RANGE_X: f32 = (1.0 / (2.0 * BILATERAL_SIGMA_R * BILATERAL_SIGMA_R)) as f32
    * (RANGE_LUT_STEPS as f32 / RANGE_LUT_T_MAX);

/// The bilateral range weight exp(-d^2 * range_scale) for a sample
/// `d` away from the centre, from the LUT with linear interpolation.
/// At d == 0 the interpolation lands exactly on entry 0, so a flat
/// neighbourhood still gets weight exactly 1.
#[inline(always)]
fn range_weight(lut: &[[f32; 2]; RANGE_LUT_STEPS], d: f32) -> f32 {
    let x = (d * d * RANGE_X).min(RANGE_LUT_STEPS as f32);
    let i = (x as usize).min(RANGE_LUT_STEPS - 1);
    let f = x - i as f32;
    lut[i][0] + lut[i][1] * f
}

// The pass; blood/effects/27_abstraction/bilateral.blood is a simpler form.
//
// The weight of a pair of pixels is the same seen from both ends (the
// range weight depends on the squared difference), so only the 40
// offsets after the centre are weighed, eight pixels at a time, with less
// work where the values in reach are close together. Going
// down the rows, the nine offsets that lead `dy` rows down are taps of
// the row itself and, turned around, of the row below: both add them
// right away. Every row still gets its window's taps from top to bottom
// and from left to right, and all working rows stay in the first-level
// cache, because the image is worked on in strips.

const R: usize = BILATERAL_RADIUS as usize;
/// Width of the window.
const D: usize = 2 * R + 1;
/// Samples in the window.
const TAPS: usize = D * D;
/// Columns per strip.
const STRIP: usize = 128;
/// Columns on both sides of a strip's rows that windows may reach.
const PAD: usize = 16;
const STRIDE: usize = STRIP + 2 * PAD;
/// Pixels summed at once.
const LANES: usize = 32;
/// Rows of a strip that are kept: the pairs reach `R` rows down, and the
/// windows of the pixels there `R` more.
const KEPT: usize = 3 * R + 1;

/// Row `y` of the ring.
fn ring_at(y: usize) -> usize {
    y % KEPT * STRIDE
}

/// The lowest and the highest value within `R` columns of eight.
type Spread = (f32, f32);
/// The first eight columns with a [`Spread`], and their number.
const FIRST: usize = PAD - 8;
const CELLS: usize = STRIP / 8 + 2;
/// Pixels weighed with the same code.
const BLOCK: usize = 16;

/// The spreads of a row of a strip, joined for every block and for every
/// group of [`LANES`] pixels. Unlimited if a value is not finite.
#[derive(Clone, Copy)]
struct Spreads {
    groups: [Spread; STRIP / LANES],
    blocks: [Spread; CELLS / (BLOCK / 8)],
}

impl Spreads {
    const NONE: Self = Self {
        groups: [(0.0, 0.0); STRIP / LANES],
        blocks: [(0.0, 0.0); CELLS / (BLOCK / 8)],
    };

    #[inline(always)]
    fn of(row: &[f32; STRIDE]) -> Self {
        let mut finite = true;
        for v in row {
            finite &= v.is_finite();
        }
        let mut cells = [(0.0, 0.0); CELLS];
        for (i, cell) in cells.iter_mut().enumerate() {
            let v = &row[FIRST + i * 8 - R..][..8 + 2 * R];
            // Halved until one is left.
            let (mut lo, mut hi) = ([0.0f32; 8], [0.0f32; 8]);
            for i in 0..8 {
                lo[i] = min(v[i], v[i + 8]);
                hi[i] = max(v[i], v[i + 8]);
            }
            for n in [4, 2, 1] {
                for i in 0..n {
                    lo[i] = min(lo[i], lo[i + n]);
                    hi[i] = max(hi[i], hi[i + n]);
                }
            }
            *cell = (lo[0], hi[0]);
            if !finite {
                *cell = (f32::NEG_INFINITY, f32::INFINITY);
            }
        }
        let mut s = Self::NONE;
        for (block, cells) in s.blocks.iter_mut().zip(cells.chunks_exact(BLOCK / 8)) {
            *block = join(cells[0], cells[1]);
        }
        for (group, c) in s.groups.iter_mut().zip(cells[1..].chunks_exact(LANES / 8)) {
            *group = join(join(c[0], c[1]), join(c[2], c[3]));
        }
        s
    }
}

// Without the NaN handling of `f32::min` and `f32::max`.
#[inline(always)]
fn min(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn max(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn join(a: Spread, b: Spread) -> Spread {
    (min(a.0, b.0), max(a.1, b.1))
}

/// How far up the range-weight table the pairs of a block reach.
#[derive(Clone, Copy)]
enum Reach {
    /// All in the first segment.
    First,
    /// All in the first eight.
    Near,
    Far,
}

impl Reach {
    #[inline(always)]
    fn of((lo, hi): Spread) -> Self {
        // Not below any `d * d * RANGE_X` of the block: every operation
        // rounds monotonically.
        let d = hi - lo;
        match d * d * RANGE_X {
            x if x < 1.0 => Self::First,
            x if x < 8.0 => Self::Near,
            _ => Self::Far,
        }
    }
}

/// Where the pixels, their partners `dx` columns to the right and the
/// weights of a block are.
struct Pairs {
    /// `dx + R` for the offsets.
    offsets: Range<usize>,
    upper: usize,
    /// For `dx` 0.
    lower: usize,
    x: usize,
}

/// Weighted sums and sums of the weights, for a row of a strip.
#[derive(Clone, Copy)]
struct Sums {
    acc: [f32; STRIP],
    total: [f32; STRIP],
}

/// Where the samples and the weights of nine taps start.
type Taps = [(usize, usize); D];

/// One pass over all channels of `src`: `rows` (from row `y0`, laid out
/// as in [`Planes`]) of the result. `weigh(samples, weights, pairs, reach,
/// spatial)` weighs the pairs of a block, with the nine spatial weights for
/// `dx` from `-R`; `add(samples, weights, taps, sums, groups)` adds nine
/// taps for those groups of 32 pixels.
#[inline(always)]
fn bilateral_rows(
    src: &Planes,
    y0: usize,
    rows: &mut [f32],
    spatial: &[f32; TAPS],
    weigh: impl Fn(&[f32], &mut [f32], Pairs, Reach, &[f32]),
    add: impl Fn(&[f32], &[f32], &Taps, &mut Sums, Range<usize>),
) {
    let mut ring = vec![0.0f32; KEPT * STRIDE];
    // The weights of nine offsets, and ones for the centre.
    let mut weights = [1.0f32; (D + 1) * STRIDE];
    let mut sums = [Sums {
        acc: [0.0; STRIP],
        total: [0.0; STRIP],
    }; R + 1];
    let (w, h) = (src.w, src.h);
    let height = rows.len() / (3 * w);
    let mut spread = [Spreads::NONE; KEPT];
    // Flat areas (backgrounds, transparent frames) skip the work. The last
    // flat window's value and mean:
    let mut last = (f32::NAN, 0.0f32);
    for (c, x0) in (0..3).flat_map(|c| (0..w).step_by(STRIP).map(move |x0| (c, x0))) {
        let cols = STRIP.min(w - x0);
        let groups = cols.div_ceil(LANES);
        let mut filled = 0;
        // The groups of a row that need sums, for the rows in `sums`: from
        // the first to the last one whose window is not flat.
        let mut busy: [Range<usize>; R + 1] = std::array::from_fn(|_| 0..0);
        // Strip row t is image row y0 + t - R, clamped to the image.
        for t in 0..height + R {
            while filled <= t + 2 * R {
                let sy = (y0 + filled).saturating_sub(R).min(h - 1);
                let line = src.row(c, sy);
                let to = &mut ring[ring_at(filled)..][..STRIDE];
                if x0 >= PAD && x0 + STRIP + PAD <= w {
                    to.copy_from_slice(&line[x0 - PAD..][..STRIDE]);
                } else {
                    for (x, v) in to.iter_mut().enumerate() {
                        *v = line[(x0 + x).saturating_sub(PAD).min(w - 1)];
                    }
                }
                if let Some(row) = to.first_chunk() {
                    spread[filled % KEPT] = Spreads::of(row);
                }
                filled += 1;
                // The row whose window is complete now.
                if let Some(y) = (filled - 1).checked_sub(R).filter(|&y| y >= R) {
                    let (mut first, mut end) = (groups, groups);
                    for g in 0..groups {
                        let mut window = spread[y % KEPT].groups[g];
                        for y in y - R..=y + R {
                            window = join(window, spread[y % KEPT].groups[g]);
                        }
                        if window.0 != window.1 {
                            first = first.min(g);
                            end = g + 1;
                        }
                    }
                    busy[y % (R + 1)] = first..end;
                }
            }
            // The rows above the first one only matter to windows below.
            for dy in R.saturating_sub(t)..=R {
                let own = if t < R {
                    0..0
                } else {
                    busy[t % (R + 1)].clone()
                };
                let below = if dy == 0 {
                    0..0
                } else {
                    busy[(t + dy) % (R + 1)].clone()
                };
                if dy == R {
                    sums[(t + dy) % (R + 1)] = Sums {
                        acc: [0.0; STRIP],
                        total: [0.0; STRIP],
                    };
                }
                let both = match (own.is_empty(), below.is_empty()) {
                    (true, true) => continue,
                    (true, false) => below.clone(),
                    (false, true) => own.clone(),
                    _ => own.start.min(below.start)..own.end.max(below.end),
                };
                // Pixels left and right of the busy ones are partners, too.
                let from = PAD + both.start * LANES - 8;
                for x in (from..PAD + both.end * LANES + 8).step_by(BLOCK) {
                    let pairs = Pairs {
                        offsets: if dy == 0 { R + 1 } else { 0 }..D,
                        upper: ring_at(t) + x,
                        lower: ring_at(t + dy) + x,
                        x,
                    };
                    let row = |y: usize| spread[y % KEPT].blocks[(x - FIRST) / BLOCK];
                    let reach = Reach::of(join(row(t), row(t + dy)));
                    let spatial = &spatial[(dy + R) * D..][..D];
                    weigh(&ring, &mut weights, pairs, reach, spatial);
                }
                // The weight of a pair is stored at its upper (left) pixel.
                let upward = |i: usize| {
                    let v = ring_at(t) + PAD - R + i;
                    (v, (D - 1 - i) * STRIDE + PAD - R + i)
                };
                let downward = |i: usize| {
                    let v = ring_at(t + dy) + PAD - R + i;
                    (v, i * STRIDE + PAD)
                };
                let own_taps: Taps = std::array::from_fn(|i| match (dy, i) {
                    (0, i) if i < R => upward(i),
                    (0, R) => (downward(R).0, D * STRIDE + PAD),
                    _ => downward(i),
                });
                add(&ring, &weights, &own_taps, &mut sums[t % (R + 1)], own);
                if dy > 0 {
                    let taps = std::array::from_fn(upward);
                    add(&ring, &weights, &taps, &mut sums[(t + dy) % (R + 1)], below);
                }
            }
            if t < R {
                continue;
            }
            let out = &mut rows[((t - R) * 3 + c) * w + x0..][..cols];
            let sums = &sums[t % (R + 1)];
            let busy = busy[t % (R + 1)].clone();
            for ((g, out), (acc, total)) in out
                .chunks_mut(LANES)
                .enumerate()
                .zip(sums.acc.chunks(LANES).zip(sums.total.chunks(LANES)))
            {
                if busy.contains(&g) {
                    // The total is at least the centre's own weight, 1.
                    for ((out, acc), total) in out.iter_mut().zip(acc).zip(total) {
                        *out = acc / total;
                    }
                    continue;
                }
                let v = spread[t % KEPT].groups[g].0;
                if last.0 != v {
                    let (acc, total) = spatial.iter().fold((0.0f32, 0.0f32), |(acc, total), &s| {
                        (acc + s * v, total + s)
                    });
                    last = (v, acc / total);
                }
                out.fill(last.1);
            }
        }
    }
}

fn bilateral_rows_scalar(src: &Planes, y0: usize, rows: &mut [f32], weights: &Weights) {
    bilateral_rows(
        src,
        y0,
        rows,
        &weights.spatial,
        |samples, to, pairs, _, spatial| {
            for k in pairs.offsets {
                let a = &samples[pairs.upper..][..BLOCK];
                let b = &samples[pairs.lower + k - R..][..BLOCK];
                let to = &mut to[k * STRIDE + pairs.x..][..BLOCK];
                for ((to, a), b) in to.iter_mut().zip(a).zip(b) {
                    *to = spatial[k] * range_weight(&weights.range, b - a);
                }
            }
        },
        |samples, weights, taps, sums, groups| {
            for x in groups.start * LANES..groups.end * LANES {
                for &(v, k) in taps {
                    sums.acc[x] += weights[k + x] * samples[v + x];
                    sums.total[x] += weights[k + x];
                }
            }
        },
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn bilateral_rows_avx2(src: &Planes, y0: usize, rows: &mut [f32], weights: &Weights) {
    use std::arch::x86_64::*;
    let lut = &weights.range;
    // Entries 0..8 in registers: most neighbours are within a few 8-bit
    // steps, and the others need eight separate loads.
    let near = |c: usize| {
        let v: [f32; 8] = std::array::from_fn(|i| lut[i][c]);
        // SAFETY: eight values.
        unsafe { _mm256_loadu_ps(v.as_ptr()) }
    };
    let (near_value, near_step) = (near(0), near(1));
    // The interpolated entries for table coordinates below 1, ...
    let first = |x| {
        let step = _mm256_set1_ps(lut[0][1]);
        _mm256_add_ps(_mm256_set1_ps(lut[0][0]), _mm256_mul_ps(step, x))
    };
    // ... below 8 ...
    let near = |x| {
        let i = _mm256_cvttps_epi32(x);
        let f = _mm256_sub_ps(x, _mm256_cvtepi32_ps(i));
        let step = _mm256_permutevar8x32_ps(near_step, i);
        _mm256_add_ps(
            _mm256_permutevar8x32_ps(near_value, i),
            _mm256_mul_ps(step, f),
        )
    };
    // ... and any.
    let far = |x| {
        let below = _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(8.0));
        if _mm256_movemask_ps(below) == 0xff {
            return near(x);
        }
        // `min` gives its second operand for NaN, like `f32::min`.
        let x = _mm256_min_ps(x, _mm256_set1_ps(RANGE_LUT_STEPS as f32));
        let last = _mm256_set1_epi32(RANGE_LUT_STEPS as i32 - 1);
        let i = _mm256_min_epi32(_mm256_cvttps_epi32(x), last);
        let f = _mm256_sub_ps(x, _mm256_cvtepi32_ps(i));
        // Entries as 64-bit pairs; gathers are slow on many CPUs.
        let lo = _mm256_castsi256_si128(i);
        let hi = _mm256_extracti128_si256::<1>(i);
        let four = |lo: i64, hi: i64| {
            // SAFETY: the indexes are clamped to the table.
            let two = |ij: u64| unsafe {
                let entry = lut.as_ptr() as *const f64;
                let first = _mm_load_sd(entry.add(ij as u32 as usize));
                _mm_loadh_pd(first, entry.add((ij >> 32) as usize))
            };
            _mm256_castpd_ps(_mm256_set_m128d(two(hi as u64), two(lo as u64)))
        };
        let p = four(_mm_cvtsi128_si64(lo), _mm_cvtsi128_si64(hi));
        let q = four(_mm_extract_epi64::<1>(lo), _mm_extract_epi64::<1>(hi));
        let value = _mm256_shuffle_ps::<0x88>(p, q);
        let step = _mm256_shuffle_ps::<0xdd>(p, q);
        _mm256_add_ps(value, _mm256_mul_ps(step, f))
    };

    /// `spatial[..] * entry(table coordinate)` for the pairs of a block.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn block(
        samples: &[f32],
        to: &mut [f32],
        pairs: Pairs,
        spatial: &[f32],
        entry: impl Fn(__m256) -> __m256,
    ) {
        const N: usize = BLOCK / 8;
        assert!(pairs.offsets.end <= D && spatial.len() == D && pairs.lower >= R);
        assert!(pairs.upper.max(pairs.lower + R) + BLOCK <= samples.len());
        assert!((D - 1) * STRIDE + pairs.x + BLOCK <= to.len());
        // SAFETY: everything below is inside the slices, as just checked.
        unsafe {
            let load = |at: usize, i: usize| _mm256_loadu_ps(samples.as_ptr().add(at + i * 8));
            let a: [__m256; N] = std::array::from_fn(|i| load(pairs.upper, i));
            for k in pairs.offsets {
                let s = _mm256_set1_ps(*spatial.get_unchecked(k));
                let to = to.as_mut_ptr().add(k * STRIDE + pairs.x);
                for (i, &a) in a.iter().enumerate() {
                    let d = _mm256_sub_ps(load(pairs.lower + k - R, i), a);
                    let x = _mm256_mul_ps(_mm256_mul_ps(d, d), _mm256_set1_ps(RANGE_X));
                    _mm256_storeu_ps(to.add(i * 8), _mm256_mul_ps(s, entry(x)));
                }
            }
        }
    }
    bilateral_rows(
        src,
        y0,
        rows,
        &weights.spatial,
        |samples, to, pairs, reach, spatial| match reach {
            Reach::First => block(samples, to, pairs, spatial, first),
            Reach::Near => block(samples, to, pairs, spatial, near),
            Reach::Far => block(samples, to, pairs, spatial, far),
        },
        |samples, weights, taps, sums, groups| {
            for g in groups {
                let x = g * LANES;
                let acc_at = &mut sums.acc[x..][..LANES];
                let total_at = &mut sums.total[x..][..LANES];
                // SAFETY: inside the slices of 32 values.
                unsafe {
                    let load = |v: &[f32], j: usize| _mm256_loadu_ps(v.as_ptr().add(j * 8));
                    let mut acc: [_; LANES / 8] = std::array::from_fn(|j| load(acc_at, j));
                    let mut total: [_; LANES / 8] = std::array::from_fn(|j| load(total_at, j));
                    for &(v, k) in taps {
                        let (v, k) = (&samples[v + x..][..LANES], &weights[k + x..][..LANES]);
                        for j in 0..LANES / 8 {
                            let weight = load(k, j);
                            acc[j] = _mm256_add_ps(acc[j], _mm256_mul_ps(weight, load(v, j)));
                            total[j] = _mm256_add_ps(total[j], weight);
                        }
                    }
                    for j in 0..LANES / 8 {
                        _mm256_storeu_ps(acc_at.as_mut_ptr().add(j * 8), acc[j]);
                        _mm256_storeu_ps(total_at.as_mut_ptr().add(j * 8), total[j]);
                    }
                }
            }
        },
    )
}

/// Rows of colour planes, or rows of tones for the edge lines: every image
/// row is stored as `per_row` rows of `w` values, one per channel.
struct Planes {
    data: Vec<f32>,
    per_row: usize,
    w: usize,
    h: usize,
}

impl Planes {
    fn row(&self, c: usize, y: usize) -> &[f32] {
        &self.data[(y * self.per_row + c) * self.w..][..self.w]
    }
}

/// One bilateral pass over the first three channels. The window is
/// clamped to the edge (the prototype's `np.pad(..., mode='edge')`).
fn bilateral(src: &Planes, weights: &Weights, workers: usize) -> Planes {
    let (w, h) = (src.w, src.h);
    // Four rows above every block are weighed once more.
    let block = 64;
    // SAFETY: every row is written.
    let data = unsafe {
        new_rows(3 * w * h, 3 * w, block, workers, |y0, rows| {
            #[cfg(target_arch = "x86_64")]
            if ae_detmath::x4::available() {
                // AVX2 is present.
                return bilateral_rows_avx2(src, y0, rows, weights);
            }
            bilateral_rows_scalar(src, y0, rows, weights)
        })
    };
    Planes {
        data,
        per_row: 3,
        w,
        h,
    }
}

// ---------------------------------------------------------------------------
// Difference of Gaussians

/// Blurred rows of the tones (channel 3 of `src`), clamped to the edge and
/// asked for from top to bottom.
struct Blur<'a> {
    src: &'a Planes,
    kernel: Vec<f32>,
    /// The last rows convolved along x: row y is at y modulo the kernel's
    /// length.
    ring: Vec<f32>,
    filled: usize,
    padded: Vec<f32>,
}

impl<'a> Blur<'a> {
    fn new(src: &'a Planes, sigma: f64) -> Self {
        let kernel = gaussian_kernel(sigma);
        let w = src.w;
        Self {
            src,
            ring: vec![0.0; kernel.len() * w],
            filled: 0,
            padded: vec![0.0; w + kernel.len() - 1],
            kernel,
        }
    }

    fn row(&mut self, y: usize, out: &mut [f32]) {
        let (w, h, n) = (self.src.w, self.src.h, self.kernel.len());
        let r = n / 2;
        self.filled = self.filled.max(y.saturating_sub(r));
        while self.filled < (y + r + 1).min(h) {
            let line = self.src.row(3, self.filled);
            self.padded[..r].fill(line[0]);
            self.padded[r..r + w].copy_from_slice(line);
            self.padded[r + w..].fill(line[w - 1]);
            let to = &mut self.ring[self.filled % n * w..][..w];
            weigh_along(&self.padded, 1, &self.kernel, to);
            self.filled += 1;
        }
        let rows: Vec<&[f32]> = (0..n)
            .map(|k| &self.ring[(y + k).saturating_sub(r).min(h - 1) % n * w..][..w])
            .collect();
        weigh_lines(&rows, &self.kernel, out);
    }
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
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    let source = |y: usize| &input.pixels[y * w..][..w];
    let frame = Frame::new(settings, w, h, workers, |y, row| {
        row.copy_from_slice(source(y))
    });
    // SAFETY: every row is written before it is read.
    let pixels = unsafe {
        new_rows(w * h, w, frame.block(workers), workers, |y0, chunk| {
            let mut renderer = frame.renderer();
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                row.copy_from_slice(source(y0 + dy));
                renderer.row(y0 + dy, row);
            }
        })
    };
    Image::new(w, h, pixels)
}

/// A frame after the passes that need whole planes. The rest is done row by
/// row by [`Frame::renderer`]s, straight from the input's row to the output's.
pub struct Frame {
    settings: Settings,
    /// The input's colours, and its tones as channel 3.
    input: Planes,
    /// The flattened colours, if there was a pass.
    flat: Option<Planes>,
}

impl Frame {
    /// `read(y, row)` copies row `y` of the straight `w` x `h` input
    /// (neither is 0) to `row`.
    pub fn new(
        settings: Settings,
        w: usize,
        h: usize,
        workers: usize,
        read: impl Fn(usize, &mut [[f32; 4]]) + Sync,
    ) -> Self {
        let s = settings.sanitized();
        let mut frame = Self {
            settings: s,
            input: Planes {
                data: Vec::new(),
                per_row: 4,
                w,
                h,
            },
            flat: None,
        };
        // Mix at zero is the identity, exactly.
        if s.mix == 0.0 {
            return frame;
        }
        // SAFETY: every row is written.
        frame.input.data = unsafe {
            new_rows(4 * w * h, 4 * w, 16, workers, |y0, rows| {
                let mut pixels = vec![[0.0f32; 4]; w];
                for (dy, planes) in rows.chunks_exact_mut(4 * w).enumerate() {
                    read(y0 + dy, &mut pixels);
                    with_avx2(
                        #[inline(always)]
                        || split(&pixels, planes),
                    );
                }
            })
        };
        let weights = Weights::new();
        for _ in 0..s.smooth {
            let next = bilateral(
                frame.flat.as_ref().unwrap_or(&frame.input),
                &weights,
                workers,
            );
            frame.flat = Some(next);
        }
        frame
    }

    /// Rows per piece of work: a renderer starts with some rows of the
    /// blurs that the one above has computed, too.
    pub fn block(&self, workers: usize) -> usize {
        self.input.h.div_ceil(workers.max(1) * 3).max(16)
    }

    /// For rows asked for from top to bottom, by one thread.
    pub fn renderer(&self) -> Renderer<'_> {
        let edge = self.settings.edge > 0.0 && self.settings.mix != 0.0;
        let w = self.input.w;
        Renderer {
            frame: self,
            // DoG edge lines from the *input* luminance (the prototype
            // reads the original image, not the flattened one). Skipped
            // entirely when Edge is 0: the multiplier is 1 everywhere.
            blurs: edge
                .then(|| [DOG_SIGMA_NARROW, DOG_SIGMA_WIDE].map(|s| Blur::new(&self.input, s))),
            tones: [vec![0.0; w], vec![0.0; w]],
            colors: std::array::from_fn(|_| vec![0.0; w]),
            lines: vec![1.0; w],
        }
    }
}

/// The colours (made finite) and the luminance of a row of pixels, as four
/// rows of values.
#[inline(always)]
fn split(pixels: &[[f32; 4]], planes: &mut [f32]) {
    let (r, rest) = planes.split_at_mut(pixels.len());
    let (g, rest) = rest.split_at_mut(pixels.len());
    let (b, gray) = rest.split_at_mut(pixels.len());
    let color = r.iter_mut().zip(g).zip(b);
    for ((p, ((r, g), b)), gray) in pixels.iter().zip(color).zip(gray) {
        *r = finite_or_zero(p[0]);
        *g = finite_or_zero(p[1]);
        *b = finite_or_zero(p[2]);
        *gray = 0.2126 * *r + 0.7152 * *g + 0.0722 * *b;
    }
}

pub struct Renderer<'a> {
    frame: &'a Frame,
    blurs: Option<[Blur<'a>; 2]>,
    tones: [Vec<f32>; 2],
    colors: [Vec<f32>; 3],
    lines: Vec<f32>,
}

impl Renderer<'_> {
    /// Turns row `y` of the input into row `y` of the result.
    pub fn row(&mut self, y: usize, row: &mut [[f32; 4]]) {
        let s = self.frame.settings;
        // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
        with_avx2(
            #[inline(always)]
            || {
                for p in row.iter_mut() {
                    *p = [
                        finite_or_zero(p[0]),
                        finite_or_zero(p[1]),
                        finite_or_zero(p[2]),
                        sanitize(p[3], 0.0, 1.0, 0.0),
                    ];
                }
            },
        );
        if s.mix == 0.0 {
            return;
        }
        // Soft quantization, per channel (the 8 / 6 / 4 misalignment is
        // the point of the effect).
        let flat = self.frame.flat.as_ref().unwrap_or(&self.frame.input);
        for (c, out) in self.colors.iter_mut().enumerate() {
            soft_quantize_row(flat.row(c, y), QUANTIZE_STEPS[c] * s.quantize, out);
        }
        if let Some(blurs) = &mut self.blurs {
            for (blur, out) in blurs.iter_mut().zip(&mut self.tones) {
                blur.row(y, out);
            }
        }
        let [narrow, wide] = &self.tones;
        let [r, g, b] = &self.colors;
        let lines = &mut self.lines;
        let edge = self.blurs.is_some();
        with_avx2(
            #[inline(always)]
            || {
                if edge {
                    for ((line, n), w) in lines.iter_mut().zip(narrow).zip(wide) {
                        *line = 1.0 - s.edge * (-(n - w) * DOG_GAIN).clamp(0.0, 1.0);
                    }
                }
                // Lines multiply the quantized colour, then Mix blends the
                // result with the (sanitized) input.
                let m = s.mix;
                let color = r.iter().zip(g).zip(b);
                for ((p, line), ((r, g), b)) in row.iter_mut().zip(lines.iter()).zip(color) {
                    p[0] = p[0] * (1.0 - m) + r * line * m;
                    p[1] = p[1] * (1.0 - m) + g * line * m;
                    p[2] = p[2] * (1.0 - m) + b * line * m;
                }
            },
        );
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

    fn bilateral_plane(src: &[f32], w: usize, h: usize, workers: usize) -> Vec<f32> {
        // The same plane as every channel.
        let data = (0..h).flat_map(|y| [&src[y * w..][..w]; 3].concat());
        let planes = Planes {
            data: data.collect(),
            per_row: 3,
            w,
            h,
        };
        let out = bilateral(&planes, &Weights::new(), workers);
        (0..h).flat_map(|y| out.row(1, y).to_vec()).collect()
    }

    /// The AVX2 path gives the bits of the plain one.
    #[test]
    fn bilateral_paths_agree() {
        for (w, h) in [(1usize, 1usize), (7, 5), (131, 21), (300, 70)] {
            let mut state = 1u32;
            let data: Vec<f32> = (0..3 * w * h)
                .map(|i| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    match state >> 29 {
                        0 => (state >> 8 & 255) as f32 / 255.0,
                        1 => f32::from_bits(state.rotate_left(9)),
                        _ => (i % 97) as f32 * 0.004,
                    }
                })
                .collect();
            let src = Planes {
                data,
                per_row: 3,
                w,
                h,
            };
            let weights = Weights::new();
            let mut plain = vec![0.0f32; 3 * w * h];
            bilateral_rows_scalar(&src, 0, &mut plain, &weights);
            let bits = |v: &[f32]| -> Vec<u32> {
                let one_nan = |v: &f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
                v.iter().map(one_nan).collect()
            };
            assert_eq!(
                bits(&bilateral(&src, &weights, 3).data),
                bits(&plain),
                "{w}x{h}"
            );
        }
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
