//! String Art: greedy computational string art, after Birsak, Rist,
//! Wonka & Musialski, "String Art: Towards Computational Fabrication
//! of String Images" (Eurographics 2018). Pins stand around a circle;
//! one continuous thread runs from pin to pin, each time taking the
//! chord that best matches the darkness still unexplained, until the
//! accumulated thread density reads as the image. Host independent
//! (straight, normalized RGBA) so it can be unit tested and previewed
//! without After Effects.
//!
//! The pipeline is the Python prototype's (`paper_effects_round6.py`,
//! `fx_stringart`, the v2 tuning), computed at a fixed internal
//! resolution of 512 x 512 over the circle's bounding square:
//! - the square's luminance is resampled to 512 x 512 (PIL-style
//!   triangle resampling) and turned into target darkness
//!   `(1 - luminance)^1.25`, zeroed outside the pin circle;
//! - starting at pin 0, the greedy loop scores every chord from the
//!   current pin by the mean residual darkness along it and lays the
//!   best one (mean must exceed 0.015), subtracting `Opacity` from the
//!   residual and adding it to the canvas, then moves to that pin;
//! - the canvas, clipped to 1 and blurred with a Gaussian of sigma
//!   0.6, is inverted: black thread on white inside the square.
//!
//! Two layouts are offered by [`Mode`]. `Circle` is the prototype's:
//! pins around a circle, the art living inside the circle's bounding
//! square. `Full Frame` (the default) puts the pins along the
//! rectangle perimeter of the whole frame instead, at an internal
//! resolution that keeps the frame's aspect ratio (long side
//! [`FULL_FRAME_LONG_SIDE`]), so the thread spans the whole picture;
//! `Center X` / `Center Y` / `Radius` do not apply there. Because
//! the thread no longer concentrates in a disc, Full Frame builds
//! its target darkness with a stronger exponent
//! ([`FULL_FRAME_DARKNESS_EXPONENT`]) plus a soft threshold
//! ([`FULL_FRAME_DARKNESS_THRESHOLD`]) and lays
//! [`FULL_FRAME_LINES_MULTIPLIER`] times the `Lines` count, so the
//! subject keeps the Circle look's figure/ground contrast instead
//! of drowning in background texture.
//!
//! The numeric parameter defaults are the prototype's constants, so
//! in Circle mode the default render is the prototype's look.
//! Differences from the prototype:
//! it quantizes the crop to 8 bit before and after its resizes (this
//! implementation stays in float), it builds the target from a centre
//! square crop only (here the square is placed by `Center X` /
//! `Center Y` / `Radius` and the rest of the frame is left in place,
//! which is what `Mix` blends against), and it scores every chord for
//! every thread from cached pixel lists (here [`Chords`] keeps an upper
//! bound per chord up to date, and only the few that may be the best are
//! scored, over the same unique pixels in the same order). The greedy choice is
//! sensitive to last-bit arithmetic, so individual thread paths can
//! differ from the Python run; the tonal result is the same.
//!
//! Determinism: the greedy walk is sequential, ties are broken by the
//! lowest pin index (strict `>` while scanning pins in ascending
//! order, as in the prototype), the pin positions and the darkness
//! power use `ae_detmath` (no libm), and the rest is f64 arithmetic in
//! a fixed order. The render does not depend on the worker count.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN is
//! 0; alpha clipped to 0..1).

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::reflect_index;
use ae_plugin_kit::parallel::{
    new_rows, par_map, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::simd::with_avx2;
use std::sync::{Arc, Mutex};

/// Internal working resolution (the prototype's `S`).
pub const INTERNAL: usize = 512;

/// Long side of the Full Frame internal buffer. The buffer keeps
/// the frame's aspect ratio, so a 16:9 frame works at 640 x 360
/// (230,400 px, close to the Circle buffer's 512 x 512 = 262,144):
/// at the default Lines the thread density lands close to the
/// Circle look's.
pub const FULL_FRAME_LONG_SIDE: usize = 640;

/// Exponent of the Full Frame target darkness. Circle keeps the
/// prototype's [`DARKNESS_EXPONENT`]; in Full Frame the thread
/// spreads over the whole rectangle instead of concentrating in
/// the disc, so the gentle 1.25 curve lets background texture
/// compete with the subject and the image stops reading. The
/// stronger curve restores the figure/ground contrast.
const FULL_FRAME_DARKNESS_EXPONENT: f64 = 1.6;

/// Soft threshold on the Full Frame target darkness: the powered
/// darkness has this subtracted and is renormalised by
/// `1 - threshold` (clamped to 0..1), so near-white areas of the
/// frame get (almost) no thread at all.
const FULL_FRAME_DARKNESS_THRESHOLD: f64 = 0.035;

/// Internal Lines multiplier for Full Frame: the mode lays
/// `Lines * FULL_FRAME_LINES_MULTIPLIER` chords, so the per-area
/// thread density on the subject matches the Circle look's
/// in-disc density even though the chords span the whole frame.
/// The Lines parameter itself is shared with Circle and unchanged.
const FULL_FRAME_LINES_MULTIPLIER: f64 = 2.0;

/// Centre of the internal image (the prototype's `S / 2`).
const INTERNAL_CENTER: f64 = 256.0;

/// Radius of the pin circle at the internal resolution (the
/// prototype's `S / 2 - 6`).
const INTERNAL_RADIUS: f64 = 250.0;

/// Chords spanning at most this many pins are skipped (the
/// prototype's `d <= 10`).
const MIN_CHORD_PINS: u32 = 10;

/// A chord must beat this mean residual darkness to be laid (the
/// prototype's initial `best_s`).
const MIN_SCORE: f64 = 0.015;

/// Exponent of the target darkness (the prototype's `(1 - lum)^1.25`).
const DARKNESS_EXPONENT: f64 = 1.25;

/// Sigma of the final canvas blur at the internal resolution (the
/// prototype's `blur(dark, 0.6)`).
const BLUR_SIGMA: f64 = 0.6;

/// Sample spacing along a chord (the prototype divides the longer
/// axis delta by this to get the sample count).
const CHORD_STEP: f64 = 0.75;

/// Largest Lines (threads laid).
pub const MAX_LINES: u32 = 20_000;

/// Smallest Pins.
pub const MIN_PINS: u32 = 24;

/// Largest Pins.
pub const MAX_PINS: u32 = 360;

/// Largest Opacity (one thread's density).
pub const MAX_OPACITY: f32 = 1.0;

/// Center range, percent of the frame (as in track 14).
pub const CENTER_MIN: f32 = -1000.0;

/// Center range, percent of the frame (as in track 14).
pub const CENTER_MAX: f32 = 2000.0;

/// Smallest Radius, percent of half the short side.
pub const MIN_RADIUS: f32 = 1.0;

/// Largest Radius, percent of half the short side.
pub const MAX_RADIUS: f32 = 400.0;

/// Cap on the intermediate square's side in pixels (the square is
/// resampled to the internal resolution anyway; beyond this the
/// intermediate only costs memory).
const MAX_SQUARE_SIDE: usize = 2048;

/// Where the pins stand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Pins along the rectangle perimeter of the whole frame; the
    /// thread spans the full picture.
    FullFrame = 1,
    /// Pins around a circle (the prototype's layout); the art lives
    /// inside the circle's bounding square, the rest of the frame is
    /// left in place.
    Circle = 2,
}

impl Mode {
    pub const LABELS: [&'static str; 2] = ["Full Frame", "Circle"];
    pub const DEFAULT: Mode = Mode::FullFrame;

    /// Unknown values (e.g. a project saved by a newer version with
    /// more options) fall back to the default instead of failing the
    /// render.
    pub fn from_popup(value: i32) -> Self {
        match value {
            1 => Self::FullFrame,
            2 => Self::Circle,
            _ => Self::DEFAULT,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Pin layout.
    pub mode: Mode,
    /// Threads laid (the prototype's `n_lines`).
    pub lines: u32,
    /// Pins around the circle (the prototype's `n_pins`).
    pub pins: u32,
    /// Density of one thread (the prototype's `opacity`).
    pub opacity: f32,
    /// Blend toward the original image, percent: 0 is the pure
    /// string art (the prototype's look), 100 is the identity.
    pub mix: f32,
    /// Circle centre, percent of the frame width (Circle mode
    /// only; ignored in Full Frame mode).
    pub center_x: f32,
    /// Circle centre, percent of the frame height (Circle mode
    /// only; ignored in Full Frame mode).
    pub center_y: f32,
    /// Circle radius, percent of half the frame's short side:
    /// 100 inscribes the circle in the centred square of the
    /// prototype (Circle mode only; ignored in Full Frame mode).
    pub radius: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            mode: Mode::DEFAULT,
            lines: 2400,
            pins: 180,
            opacity: 0.145,
            mix: 0.0,
            center_x: 50.0,
            center_y: 50.0,
            radius: 100.0,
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
            mode: self.mode,
            lines: self.lines.min(MAX_LINES),
            pins: self.pins.clamp(MIN_PINS, MAX_PINS),
            opacity: keep(self.opacity, 0.0, MAX_OPACITY, d.opacity),
            mix: keep(self.mix, 0.0, 100.0, d.mix),
            center_x: keep(self.center_x, CENTER_MIN, CENTER_MAX, d.center_x),
            center_y: keep(self.center_y, CENTER_MIN, CENTER_MAX, d.center_y),
            radius: keep(self.radius, MIN_RADIUS, MAX_RADIUS, d.radius),
        }
    }
}

// ---------------------------------------------------------------------------
// Small deterministic helpers

/// Round to the nearest integer, halves to even (numpy's `round`,
/// which the prototype applies to its chord samples). For positions in
/// the image: 0 or more, but for rounding errors.
fn round_half_even(x: f64) -> u32 {
    let below = x as u32;
    let d = x - f64::from(below);
    below + u32::from(d > 0.5 || (d == 0.5 && below % 2 == 1))
}

/// Rec. 709 luminance (the prototype's weights), f64.
fn luminance(p: [f64; 3]) -> f64 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

/// Where a continuous position lies between two samples of a row or a
/// column, where sample `i` covers `[i, i + 1)`; positions outside clamp
/// to the edge.
#[derive(Clone, Copy)]
struct Between {
    a: usize,
    b: usize,
    /// The weight of `b`.
    t: f64,
}

impl Between {
    fn new(position: f64, samples: usize) -> Self {
        let f = position - 0.5;
        let first = f.floor();
        let clamp = |v: f64| (v as i64).clamp(0, samples as i64 - 1) as usize;
        Self {
            a: clamp(first),
            b: clamp(first + 1.0),
            t: f - first,
        }
    }

    #[inline(always)]
    fn mix(self, a: f64, b: f64) -> f64 {
        a * (1.0 - self.t) + b * self.t
    }
}

// ---------------------------------------------------------------------------
// PIL-style triangle resampling (Image.resize with BILINEAR)

/// Per-output-pixel `(input index, weight)` lists for one axis,
/// weights normalized to sum to 1 over the clipped window.
fn axis_weights(in_n: usize, out_n: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = in_n as f64 / out_n as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale;
    (0..out_n)
        .map(|o| {
            let center = (o as f64 + 0.5) * scale;
            let lo = (center - support - 0.5).ceil() as i64;
            let hi = (center + support - 0.5).floor() as i64;
            let mut v: Vec<(usize, f64)> = Vec::new();
            let mut sum = 0.0f64;
            for i in lo..=hi {
                if i < 0 || i >= in_n as i64 {
                    continue;
                }
                let wgt = 1.0 - ((i as f64 + 0.5 - center) / filter_scale).abs();
                if wgt > 0.0 {
                    v.push((i as usize, wgt));
                    sum += wgt;
                }
            }
            if sum > 0.0 {
                for e in &mut v {
                    e.1 /= sum;
                }
            }
            v
        })
        .collect()
}

/// Resamples a single-channel `in_w` x `in_h` image to `out_w` x `out_h`
/// (horizontal pass, then vertical, as PIL does; on an axis whose size does
/// not change the weights collapse to one identity tap). `read(y, state,
/// row)` gives the rows, `finish(y, row)` gets every row of the result.
fn resample<S>(
    (in_w, in_h): (usize, usize),
    (out_w, out_h): (usize, usize),
    workers: usize,
    state: impl Fn() -> S + Sync,
    read: impl Fn(usize, &mut S, &mut [f64]) + Sync,
    finish: impl Fn(usize, &mut [f64]) + Sync,
) -> Vec<f64> {
    /// Input rows weighed together.
    const ROWS: usize = 4;
    let wx = axis_weights(in_w, out_w);
    let wy = axis_weights(in_h, out_h);
    let block = out_h.div_ceil(workers.max(1) * 3).max(8);
    // SAFETY: every row is cleared first.
    unsafe {
        new_rows(out_w * out_h, out_w, block, workers, |y0, out| {
            let rows = out.len() / out_w;
            let taps = &wy[y0..y0 + rows];
            let first = taps.iter().flatten().map(|t| t.0).min().unwrap_or(0);
            let end = taps.iter().flatten().map(|t| t.0 + 1).max().unwrap_or(0);
            let mut state = state();
            let mut input = vec![0.0f64; ROWS * in_w];
            let mut across = vec![[0.0f64; ROWS]; in_w];
            let mut narrow = vec![0.0f64; (end - first).next_multiple_of(ROWS) * out_w];
            for (i, narrow) in narrow.chunks_exact_mut(ROWS * out_w).enumerate() {
                for (j, row) in input.chunks_exact_mut(in_w).enumerate() {
                    let y = first + i * ROWS + j;
                    if y < end {
                        read(y, &mut state, row);
                    }
                }
                with_avx2(
                    #[inline(always)]
                    || {
                        let (a, rest) = input.split_at(in_w);
                        let (b, rest) = rest.split_at(in_w);
                        let (c, d) = rest.split_at(in_w);
                        for (x, to) in across.iter_mut().enumerate() {
                            *to = [a[x], b[x], c[x], d[x]];
                        }
                        let (a, rest) = narrow.split_at_mut(out_w);
                        let (b, rest) = rest.split_at_mut(out_w);
                        let (c, d) = rest.split_at_mut(out_w);
                        for (x, taps) in wx.iter().enumerate() {
                            let mut acc = [0.0f64; ROWS];
                            for &(i, weight) in taps {
                                let v = across[i];
                                for r in 0..ROWS {
                                    acc[r] += weight * v[r];
                                }
                            }
                            [a[x], b[x], c[x], d[x]] = acc;
                        }
                    },
                );
            }
            for (dy, row) in out.chunks_exact_mut(out_w).enumerate() {
                with_avx2(
                    #[inline(always)]
                    || {
                        row.fill(0.0);
                        for &(i, weight) in &taps[dy] {
                            let from = &narrow[(i - first) * out_w..][..out_w];
                            for (out, v) in row.iter_mut().zip(from) {
                                *out += weight * v;
                            }
                        }
                    },
                );
                finish(y0 + dy, row);
            }
        })
    }
}

// ---------------------------------------------------------------------------
// The greedy thread walk (internal resolution)

/// The unique pixels of the chord from `a` to `b` in a buffer of row
/// stride `stride`, in order. The samples are the prototype's:
/// `max(|dx|, |dy|) / 0.75 + 1` points along the segment (endpoints
/// included), rounded half-to-even. They are at least 0.75 apart along the
/// longer axis, so that only neighbours can be the same pixel.
///
/// Returns whether the way back surely has the same pixels: its samples
/// are the same points but for rounding errors, and none was that close to
/// the middle between two pixels.
fn chord(a: [f64; 2], b: [f64; 2], stride: usize, out: &mut Vec<u32>) -> bool {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let n = ((dx.abs().max(dy.abs()) / CHORD_STEP) as usize + 1).max(1);
    let pixel = |p: [f64; 2]| round_half_even(p[1]) * stride as u32 + round_half_even(p[0]);
    out.clear();
    if n == 1 {
        out.push(pixel(a));
        return false;
    }
    let step = [dx / (n - 1) as f64, dy / (n - 1) as f64];
    let same = samples(a, step, n - 1, stride, out);
    // numpy's linspace pins the last sample to the endpoint.
    let end = pixel(b);
    if out.last() != Some(&end) {
        out.push(end);
    }
    same
}

/// Samples this near to a pixel are nearer to it than to any other in spite
/// of rounding errors.
const SURE: f64 = 0.5 - 1e-9;

/// The pixels of the samples `0..n` for [`chord`].
fn samples(a: [f64; 2], step: [f64; 2], n: usize, stride: usize, out: &mut Vec<u32>) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
        // SAFETY: just checked.
        return unsafe { samples_avx2(a, step, n, stride, out) };
    }
    samples_scalar(a, step, n, stride, out)
}

fn samples_scalar(
    a: [f64; 2],
    step: [f64; 2],
    n: usize,
    stride: usize,
    out: &mut Vec<u32>,
) -> bool {
    let mut same = true;
    for i in 0..n {
        let p: [f64; 2] = std::array::from_fn(|c| a[c] + i as f64 * step[c]);
        let [x, y] = p.map(round_half_even);
        same &= (p[0] - f64::from(x)).abs() < SURE && (p[1] - f64::from(y)).abs() < SURE;
        let pixel = y * stride as u32 + x;
        if out.last() != Some(&pixel) {
            out.push(pixel);
        }
    }
    same
}

/// [`samples_scalar`], four samples at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
fn samples_avx2(a: [f64; 2], step: [f64; 2], n: usize, stride: usize, out: &mut Vec<u32>) -> bool {
    use std::arch::x86_64::*;
    /// For every set of 64-bit lanes: their lower halves, moved together.
    static PACK: [[u32; 8]; 16] = {
        let mut table = [[0; 8]; 16];
        let mut set = 0;
        while set < 16 {
            let (mut lane, mut to) = (0, 0);
            while lane < 4 {
                if set >> lane & 1 == 1 {
                    table[set][to] = lane as u32 * 2;
                    to += 1;
                }
                lane += 1;
            }
            set += 1;
        }
        table
    };
    out.reserve(n + 4);
    let start = out.len();
    let mut len = start;
    let [ax, ay] = a.map(|v| _mm256_set1_pd(v));
    let [sx, sy] = step.map(|v| _mm256_set1_pd(v));
    let stride = _mm256_set1_epi64x(stride as i64);
    // Adding this rounds to an integer, halves to even, and leaves it in
    // the lower half of the lane.
    let round = _mm256_set1_pd((3u64 << 51) as f64);
    let sign = _mm256_set1_pd(-0.0);
    let mut i = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
    let mut before = _mm256_set1_epi64x(-1);
    let mut worst = _mm256_setzero_pd();
    for k in (0..n).step_by(4) {
        let x = _mm256_add_pd(ax, _mm256_mul_pd(i, sx));
        let y = _mm256_add_pd(ay, _mm256_mul_pd(i, sy));
        let (rx, ry) = (_mm256_add_pd(x, round), _mm256_add_pd(y, round));
        let off = |v, r| _mm256_andnot_pd(sign, _mm256_sub_pd(v, _mm256_sub_pd(r, round)));
        worst = _mm256_max_pd(worst, _mm256_max_pd(off(x, rx), off(y, ry)));
        // Rows and strides are below 2^15.
        let row = _mm256_madd_epi16(_mm256_castpd_si256(ry), stride);
        let pixel = _mm256_slli_epi64::<32>(_mm256_add_epi32(row, _mm256_castpd_si256(rx)));
        let previous = _mm256_permute2x128_si256::<0x21>(before, pixel);
        let previous = _mm256_alignr_epi8::<8>(pixel, previous);
        before = pixel;
        let equal = _mm256_castsi256_pd(_mm256_cmpeq_epi64(pixel, previous));
        let inside = if n - k < 4 { (1 << (n - k)) - 1 } else { 15 };
        let set = !_mm256_movemask_pd(equal) as usize & inside;
        // SAFETY: at most one value per sample is written, and room for
        // four more is reserved.
        unsafe {
            let lanes = _mm256_loadu_si256(PACK[set].as_ptr().cast());
            let packed = _mm256_permutevar8x32_epi32(_mm256_srli_epi64::<32>(pixel), lanes);
            let to = out.as_mut_ptr().add(len);
            _mm_storeu_si128(to.cast(), _mm256_castsi256_si128(packed));
        }
        len += set.count_ones() as usize;
        i = _mm256_add_pd(i, _mm256_set1_pd(4.0));
    }
    // SAFETY: written above.
    unsafe { out.set_len(len) };
    let mut off = [0.0f64; 4];
    // SAFETY: four values.
    unsafe { _mm256_storeu_pd(off.as_mut_ptr(), worst) };
    off.iter().all(|&v| v < SURE)
}

/// The Circle layout's pins: `n` pins evenly on the pin circle.
fn circle_pins(n: u32) -> Vec<[f64; 2]> {
    (0..n)
        .map(|c| {
            let theta = 2.0 * std::f64::consts::PI * c as f64 / n as f64;
            let (sin, cos) = ae_detmath::sin_cos(theta);
            [
                INTERNAL_CENTER + INTERNAL_RADIUS * cos,
                INTERNAL_CENTER + INTERNAL_RADIUS * sin,
            ]
        })
        .collect()
}

/// The Full Frame layout's pins: `n` pins at even arc-length steps
/// along the rectangle perimeter of the `iw` x `ih` buffer,
/// starting at the top-left corner and walking the top edge, the
/// right edge, the bottom edge, the left edge. Coordinates are
/// pixel indices: the boundary pixels themselves carry pins, so
/// chords reach the outermost rows and columns.
fn rect_pins(iw: usize, ih: usize, n: u32) -> Vec<[f64; 2]> {
    let pw = (iw - 1) as f64;
    let ph = (ih - 1) as f64;
    let per = 2.0 * (pw + ph);
    (0..n)
        .map(|k| {
            let mut t = per * k as f64 / n as f64;
            if t < pw {
                [t, 0.0]
            } else {
                t -= pw;
                if t < ph {
                    [pw, t]
                } else {
                    t -= ph;
                    if t < pw {
                        [pw - t, ph]
                    } else {
                        [0.0, ph - (t - pw)]
                    }
                }
            }
        })
        .collect()
}

/// The chords between the pins of a layout, and for every pixel the
/// chords that cross it.
///
/// The greedy walk wants the best of all chords from a pin, thread after
/// thread. The residual darkness is kept in whole steps, too, rounded up,
/// and so are its sums along every chord: a thread changes some hundred
/// pixels, and each of them a few dozen sums. The sums bound the scores
/// from above so closely that seldom more than one chord is left to score.
/// (The same walk in Blood: blood/effects/26_stringart/stringart.blood.)
struct Chords {
    width: usize,
    pins: Vec<[f64; 2]>,
    /// For every pair of pins the number of the chord, or [`NO_CHORD`]. Both
    /// directions share one: where rounding makes their pixels differ, it
    /// has the pixels of both.
    numbers: Vec<u16>,
    chords: Vec<Bounds>,
    /// Where the chords of a pixel start in `crossing`; one more at the end.
    starts: Vec<u32>,
    crossing: Vec<u16>,
}

/// What the sum over the pixels of a chord tells about its mean.
#[derive(Clone, Copy)]
struct Bounds {
    /// The sum times this is not below the mean.
    upper: f64,
    /// The sum of the values rounded up to whole steps times this, less one
    /// step, is not above it.
    lower: f64,
}

const NO_CHORD: u16 = u16::MAX;

/// Whole steps for the largest residual.
const STEPS: f64 = 65_000.0;

/// Covers the rounding errors in the bounds and in the exact scores, which
/// are sums of less than a thousand values.
const SLACK: f64 = 1e-12;

/// Pixel rows handled together while the table is made: as many as leave the
/// part of the table that is written within the second-level cache.
const BAND_ROWS: usize = 16;

/// Pixels of a chord fetched ahead of time.
const AHEAD: usize = 24;

/// `residual` in whole steps, rounded up.
#[inline(always)]
fn whole_steps(residual: f64, scale: f64) -> u32 {
    let v = residual * scale;
    let below = v as u32;
    below + u32::from(f64::from(below) < v)
}

/// Asks for the cache line of `v[i]`.
#[inline(always)]
fn fetch<T>(v: &[T], i: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: no address is wrong for a hint.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(v.as_ptr().wrapping_add(i).cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (v, i);
}

/// All that a thread changes or needs to know at a pixel, in one place.
#[derive(Clone, Copy)]
struct Pixel {
    residual: f64,
    /// Its part of [`Chords::crossing`].
    start: u32,
    crossing: u16,
    /// Threads that lie on it.
    threads: u16,
}

impl Chords {
    /// The chords of a layout, kept from one frame to the next.
    fn of(pins: Vec<[f64; 2]>, width: usize, height: usize, workers: usize) -> Arc<Self> {
        static LAST: Mutex<Option<Arc<Chords>>> = Mutex::new(None);
        let last = || LAST.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(chords) = &*last() {
            let size = chords.starts.len() - 1;
            if chords.width == width && size == width * height && chords.pins == pins {
                return chords.clone();
            }
        }
        // The old table goes before the new one comes.
        *last() = None;
        let chords = Arc::new(Self::new(pins, width, height, workers));
        *last() = Some(chords.clone());
        chords
    }

    fn new(pins: Vec<[f64; 2]>, width: usize, height: usize, workers: usize) -> Self {
        let n = pins.len();
        let mut numbers = vec![NO_CHORD; n * n];
        let mut pairs = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                let d = (b - a).min(n - (b - a));
                if d > MIN_CHORD_PINS as usize {
                    let number = pairs.len() as u16;
                    numbers[a * n + b] = number;
                    numbers[b * n + a] = number;
                    pairs.push((a, b));
                }
            }
        }
        debug_assert!(pairs.len() < NO_CHORD as usize);

        /// Pixels, counted from the band's first one, chord after chord.
        #[derive(Default)]
        struct Part {
            pixels: Vec<u16>,
            /// The chords and their numbers of pixels.
            runs: Vec<(u16, u16)>,
        }
        let bands = height.div_ceil(BAND_ROWS);
        let band_len = BAND_ROWS * width;
        // The chords' pixels, sorted into bands.
        let block = pairs.len().div_ceil(workers.max(1) * 4).max(64);
        let sorted = par_map(pairs.len().div_ceil(block), workers, |i| {
            let mut parts: Vec<Part> = (0..bands).map(|_| Part::default()).collect();
            let mut bounds = Vec::with_capacity(block);
            let (mut there, mut back) = (Vec::new(), Vec::new());
            for (j, &(a, b)) in pairs[i * block..].iter().take(block).enumerate() {
                let same = chord(pins[a], pins[b], width, &mut there);
                let mut len = there.len();
                let mut lower = 1.0;
                if !same {
                    chord(pins[b], pins[a], width, &mut back);
                    if there.iter().ne(back.iter().rev()) {
                        len = len.min(back.len());
                        lower = 0.0;
                        there.extend_from_slice(&back);
                        there.sort_unstable();
                        there.dedup();
                    }
                }
                bounds.push(Bounds {
                    upper: (1.0 + SLACK) / len as f64,
                    lower: lower * (1.0 - SLACK) / len as f64,
                });
                let mut rest = &there[..];
                while let Some(&first) = rest.first() {
                    // The rows go one way.
                    let band = first as usize / band_len;
                    let base = (band * band_len) as u32;
                    let inside = |p: &u32| (base..base + band_len as u32).contains(p);
                    let (run, after) = rest.split_at(rest.partition_point(inside));
                    rest = after;
                    let part = &mut parts[band];
                    part.pixels.extend(run.iter().map(|p| (p - base) as u16));
                    part.runs.push(((i * block + j) as u16, run.len() as u16));
                }
            }
            (parts, bounds)
        });
        let chords = sorted.iter().flat_map(|(_, b)| b).copied().collect();

        let total =
            |band: usize| -> usize { sorted.iter().map(|(p, _)| p[band].pixels.len()).sum() };
        let len: usize = (0..bands).map(total).sum();
        let mut starts = vec![len as u32; width * height + 1];
        let mut crossing = vec![0u16; len];
        let mut rest = &mut crossing[..];
        let mut first = 0u32;
        let tasks: Vec<_> = starts[..width * height]
            .chunks_mut(band_len)
            .enumerate()
            .map(|(band, starts)| {
                let (crossing, after) = std::mem::take(&mut rest).split_at_mut(total(band));
                rest = after;
                let base = first;
                first += crossing.len() as u32;
                Mutex::new((base, starts, crossing))
            })
            .collect();
        par_map(bands, workers, |band| {
            let mut task = tasks[band].lock().expect("each band is taken once");
            let (base, starts, crossing) = &mut *task;
            let parts = || sorted.iter().map(|(parts, _)| &parts[band]);
            let mut next = vec![0u32; starts.len()];
            for &p in parts().flat_map(|part| &part.pixels) {
                next[p as usize] += 1;
            }
            let mut at = 0;
            for (next, start) in next.iter_mut().zip(starts.iter_mut()) {
                let count = *next;
                *next = at;
                *start = *base + at;
                at += count;
            }
            for part in parts() {
                let mut rest = &part.pixels[..];
                for &(number, len) in &part.runs {
                    let (run, after) = rest.split_at(len as usize);
                    rest = after;
                    for &p in run {
                        let to = &mut next[p as usize];
                        crossing[*to as usize] = number;
                        *to += 1;
                    }
                }
            }
        });
        drop(tasks);
        Self {
            width,
            pins,
            numbers,
            chords,
            starts,
            crossing,
        }
    }

    /// Runs the greedy algorithm on the target darkness `residual`: how many
    /// threads lie on every pixel.
    ///
    /// The pin-index distance that [`MIN_CHORD_PINS`] is compared against is
    /// the distance along the pin loop (around the circle, or around the
    /// rectangle perimeter), as in the prototype.
    fn wind(&self, residual: &[f64], lines: u32, opacity: f64, workers: usize) -> Vec<u16> {
        let n = self.pins.len();
        let mut pixels: Vec<Pixel> = residual
            .iter()
            .zip(self.starts.windows(2))
            .map(|(&residual, range)| Pixel {
                residual,
                start: range[0],
                crossing: (range[1] - range[0]) as u16,
                threads: 0,
            })
            .collect();
        let most = residual
            .iter()
            .fold(1.0f64, |m, &v| if v > m { v } else { m });
        let scale = STEPS / most;
        let step = 1.0 / scale;

        let pieces = if workers > 1 { workers * 3 } else { 1 };
        let block = residual.len().div_ceil(pieces);
        let parts = par_map(pieces, workers, |i| {
            let mut sums = vec![0u32; self.chords.len()];
            for p in i * block..((i + 1) * block).min(residual.len()) {
                let v = whole_steps(residual[p], scale);
                if v > 0 {
                    for &c in &self.crossing[self.starts[p] as usize..self.starts[p + 1] as usize] {
                        sums[c as usize] += v;
                    }
                }
            }
            sums
        });
        let mut sums = vec![0u32; self.chords.len()];
        for part in parts {
            for (sum, v) in sums.iter_mut().zip(part) {
                *sum += v;
            }
        }

        let mut upper = vec![0.0f64; n];
        let (mut path, mut spare) = (Vec::new(), Vec::new());
        let mut cur = 0;
        for _ in 0..lines {
            // The two chords with the highest upper bounds.
            let numbers = &self.numbers[cur * n..][..n];
            let (mut best, mut first, mut second) = (0, MIN_SCORE, MIN_SCORE);
            for (e, (&c, upper)) in numbers.iter().zip(&mut upper).enumerate() {
                *upper = match self.chords.get(c as usize) {
                    Some(chord) => f64::from(sums[c as usize]) * chord.upper * step,
                    None => 0.0,
                };
                if *upper > second {
                    second = *upper;
                    if *upper > first {
                        (second, first, best) = (first, *upper, e);
                    }
                }
            }
            if first <= MIN_SCORE {
                break;
            }
            let c = numbers[best] as usize;
            let lower = f64::from(sums[c]) * self.chords[c].lower * step - step;
            let e = if lower > second {
                chord(self.pins[cur], self.pins[best], self.width, &mut path);
                Some(best)
            } else {
                self.best_of(cur, &mut upper, &pixels, &mut path, &mut spare)
            };
            let Some(e) = e else { break };
            for (i, &p) in path.iter().enumerate() {
                if let Some(&p) = path.get(i + 2 * AHEAD) {
                    fetch(&pixels, p as usize);
                }
                if let Some(&p) = path.get(i + AHEAD) {
                    let p = pixels[p as usize];
                    fetch(&self.crossing, p.start as usize);
                    fetch(
                        &self.crossing,
                        p.start as usize + (p.crossing as usize).min(32),
                    );
                }
                let p = &mut pixels[p as usize];
                p.threads += 1;
                let before = p.residual;
                if before == 0.0 {
                    continue;
                }
                p.residual = (before - opacity).max(0.0);
                let change = whole_steps(before, scale) - whole_steps(p.residual, scale);
                for &c in &self.crossing[p.start as usize..][..p.crossing as usize] {
                    // SAFETY: `crossing` holds numbers of chords, and there
                    // is a sum for each.
                    unsafe { *sums.get_unchecked_mut(c as usize) -= change };
                }
            }
            cur = e;
        }
        pixels.iter().map(|p| p.threads).collect()
    }

    /// The best chord from `cur` by exact scores, with its path, given upper
    /// bounds for all of them (used up).
    fn best_of(
        &self,
        cur: usize,
        upper: &mut [f64],
        pixels: &[Pixel],
        path: &mut Vec<u32>,
        spare: &mut Vec<u32>,
    ) -> Option<usize> {
        let mut best = None;
        let mut best_score = MIN_SCORE;
        loop {
            let (mut e, mut most) = (0, 0.0);
            for (i, &v) in upper.iter().enumerate() {
                if v > most {
                    (e, most) = (i, v);
                }
            }
            if most < best_score {
                return best;
            }
            upper[e] = 0.0;
            chord(self.pins[cur], self.pins[e], self.width, spare);
            let sum = spare
                .iter()
                .fold(0.0, |sum, &p| sum + pixels[p as usize].residual);
            let score = sum / spare.len() as f64;
            // On a tie the lowest pin index leads (the prototype's tie-break:
            // strictly greater while scanning the pins).
            if score > best_score || (score == best_score && best.is_some_and(|b| e < b)) {
                best_score = score;
                best = Some(e);
                std::mem::swap(path, spare);
            }
        }
    }
}

/// Run the greedy algorithm on the target darkness `target`
/// (`iw` x `ih`) with the given pin positions and return the
/// blurred thread density: 1 is white paper, 0 is fully black.
fn string_canvas(
    target: impl FnOnce() -> Vec<f64>,
    iw: usize,
    ih: usize,
    pins: Vec<[f64; 2]>,
    lines: u32,
    opacity: f64,
    workers: usize,
) -> Vec<f64> {
    let threads = if lines > 0 && opacity > 0.0 {
        Chords::of(pins, iw, ih, workers).wind(&target(), lines, opacity, workers)
    } else {
        vec![0; iw * ih]
    };
    // The density of so many threads, clipped.
    let most = threads.iter().copied().max().unwrap_or(0);
    let mut density = 0.0;
    let densities: Vec<f64> = (0..=most)
        .map(|i| {
            if i > 0 {
                density += opacity;
            }
            density.min(1.0)
        })
        .collect();
    // Blur (sigma 0.6, scipy's kernel and reflect boundary), invert.
    const RADIUS: usize = (4.0 * BLUR_SIGMA + 0.5) as usize;
    const TAPS: usize = 2 * RADIUS + 1;
    let mut kernel: [f64; TAPS] = std::array::from_fn(|i| {
        let d = i as f64 - RADIUS as f64;
        ae_detmath::exp(-0.5 * d * d / (BLUR_SIGMA * BLUR_SIGMA))
    });
    let sum: f64 = kernel.iter().sum();
    for v in &mut kernel {
        *v /= sum;
    }
    // `taps(i)` are the values under tap `i`.
    #[inline(always)]
    fn weigh<'a>(kernel: &[f64; TAPS], taps: impl Fn(usize) -> &'a [f64], out: &mut [f64]) {
        out.fill(0.0);
        for (i, k) in kernel.iter().enumerate() {
            for (acc, v) in out.iter_mut().zip(taps(i)) {
                *acc += k * v;
            }
        }
    }
    // SAFETY: every row is written, before it is read.
    let across = unsafe {
        new_rows(iw * ih, iw, 32, workers, |y0, rows| {
            let mut dark = vec![0.0f64; iw + 2 * RADIUS];
            for (dy, out) in rows.chunks_exact_mut(iw).enumerate() {
                let from = &threads[(y0 + dy) * iw..][..iw];
                for (x, v) in dark.iter_mut().enumerate() {
                    let x = x.wrapping_sub(RADIUS);
                    let x = if x < iw {
                        x
                    } else {
                        reflect_index(x as isize, iw)
                    };
                    *v = densities[from[x] as usize];
                }
                with_avx2(
                    #[inline(always)]
                    || weigh(&kernel, |i| &dark[i..], out),
                );
            }
        })
    };
    // SAFETY: as above.
    unsafe {
        new_rows(iw * ih, iw, 32, workers, |y0, rows| {
            for (dy, out) in rows.chunks_exact_mut(iw).enumerate() {
                let row = |i: usize| {
                    let y = (y0 + dy + i) as isize - RADIUS as isize;
                    &across[reflect_index(y, ih) * iw..][..iw]
                };
                with_avx2(
                    #[inline(always)]
                    || {
                        weigh(&kernel, row, out);
                        for v in out {
                            *v = 1.0 - *v;
                        }
                    },
                );
            }
        })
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

/// `region` of the result. The thread layout depends on the whole
/// frame, so the whole input is rendered and cropped: equal to the
/// same pixels of [`render`].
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
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let read = |x: usize, y: usize, row: &mut [[f32; 4]]| {
        for (to, p) in row.iter_mut().zip(&input.pixels[y * w + x..]) {
            *to = [
                finite_or_zero(p[0]),
                finite_or_zero(p[1]),
                finite_or_zero(p[2]),
                sanitize(p[3], 0.0, 1.0, 0.0),
            ];
        }
    };
    let frame = Frame::new(settings, w, h, workers, read);
    // SAFETY: every row is written before it is read.
    let pixels = unsafe {
        new_rows(w * h, w, frame.block(workers), workers, |y0, chunk| {
            let mut renderer = frame.renderer();
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                read(0, y0 + dy, row);
                renderer.row(y0 + dy, row);
            }
        })
    };
    Image::new(w, h, pixels)
}

/// The string art for a frame. [`Frame::renderer`]s put it over the input,
/// row by row.
pub struct Frame {
    h: usize,
    /// The weight of the original.
    mix: f32,
    /// The art over the pixels whose centres are within its rectangle.
    /// `None` leaves the frame as it is.
    art: Option<Art>,
}

struct Art {
    paper: Vec<f64>,
    width: usize,
    /// The first pixel's column, and all columns' places on the paper.
    x0: usize,
    columns: Vec<Between>,
    y0: usize,
    rows: Vec<Between>,
}

impl Frame {
    /// `read(x, y, row)` copies pixels of the straight, finite `w` x `h`
    /// input (neither is 0) from (`x`, `y`) to `row`.
    pub fn new(
        settings: Settings,
        w: usize,
        h: usize,
        workers: usize,
        read: impl Fn(usize, usize, &mut [[f32; 4]]) + Sync,
    ) -> Self {
        let s = settings.sanitized();
        let mix = s.mix as f64 / 100.0;
        // Mix at 100% is the identity, exactly.
        let art = if s.mix >= 100.0 {
            None
        } else {
            match s.mode {
                Mode::Circle => circle(&s, w, h, workers, read),
                Mode::FullFrame => Some(full_frame(&s, w, h, workers, read)),
            }
        };
        Self {
            h,
            mix: mix as f32,
            art,
        }
    }

    /// Rows per piece of work.
    pub fn block(&self, workers: usize) -> usize {
        self.h.div_ceil(workers.max(1) * 4).max(8)
    }

    /// For rows asked for from top to bottom, by one thread.
    pub fn renderer(&self) -> Renderer<'_> {
        Renderer {
            frame: self,
            lines: std::array::from_fn(|_| (usize::MAX, Vec::new())),
            gray: Vec::new(),
        }
    }
}

/// Resamples the art back to frame resolution by bilinear sampling (the
/// prototype's PIL resize back) and blends it toward the original by Mix.
pub struct Renderer<'a> {
    frame: &'a Frame,
    /// Rows of the paper, resampled across: the last even and the last odd one.
    lines: [(usize, Vec<f64>); 2],
    gray: Vec<f32>,
}

impl Renderer<'_> {
    /// Row `y` of the result from the input's.
    pub fn row(&mut self, y: usize, row: &mut [[f32; 4]]) {
        let Some(art) = &self.frame.art else { return };
        let Some(&between) = y.checked_sub(art.y0).and_then(|y| art.rows.get(y)) else {
            return;
        };
        for y in [between.a, between.b] {
            let (last, line) = &mut self.lines[y % 2];
            if *last != y {
                *last = y;
                let paper = &art.paper[y * art.width..][..art.width];
                line.clear();
                line.extend(art.columns.iter().map(|x| x.mix(paper[x.a], paper[x.b])));
            }
        }
        let (above, below) = (&self.lines[between.a % 2].1, &self.lines[between.b % 2].1);
        self.gray.resize(art.columns.len(), 0.0);
        let gray = &mut self.gray;
        let mix = self.frame.mix;
        with_avx2(
            #[inline(always)]
            || {
                for ((g, &a), &b) in gray.iter_mut().zip(above).zip(below) {
                    *g = between.mix(a, b) as f32;
                }
                for (p, &g) in row[art.x0..].iter_mut().zip(&*gray) {
                    let g = g * (1.0 - mix);
                    *p = [g + p[0] * mix, g + p[1] * mix, g + p[2] * mix, p[3]];
                }
            },
        );
    }
}

/// Reads rows of luminance from the frame by bilinear sampling at `columns`
/// x `rows`, and resamples them to `size`; for [`resample`].
fn luminance_at(
    columns: &[Between],
    rows: &[Between],
    size: (usize, usize),
    workers: usize,
    read: impl Fn(usize, usize, &mut [[f32; 4]]) + Sync,
    finish: impl Fn(usize, &mut [f64]) + Sync,
) -> Vec<f64> {
    // The columns that are used, and whether all positions are pixels.
    let first = columns.iter().map(|x| x.a).min().unwrap_or(0);
    let end = columns.iter().map(|x| x.b + 1).max().unwrap_or(0);
    let pixels = columns.iter().all(|x| x.t == 0.0);
    // The last even and the last odd row of the frame.
    let state = || {
        [
            (usize::MAX, vec![[0.0f32; 4]; end - first]),
            (usize::MAX, vec![[0.0f32; 4]; end - first]),
        ]
    };
    resample(
        (columns.len(), rows.len()),
        size,
        workers,
        state,
        |y, lines, out| {
            let between = rows[y];
            let pixels = pixels && between.t == 0.0;
            for y in [between.a, between.b] {
                let (last, line) = &mut lines[y % 2];
                if *last != y && !(pixels && y != between.a) {
                    *last = y;
                    read(first, y, line);
                }
            }
            let (above, below) = (&lines[between.a % 2].1, &lines[between.b % 2].1);
            with_avx2(
                #[inline(always)]
                || {
                    if pixels {
                        for (out, x) in out.iter_mut().zip(columns) {
                            let p = above[x.a - first];
                            *out = luminance([p[0] as f64, p[1] as f64, p[2] as f64]);
                        }
                        return;
                    }
                    for (out, x) in out.iter_mut().zip(columns) {
                        let (a, b) = (x.a - first, x.b - first);
                        let across = |line: &[[f32; 4]], c: usize| {
                            x.mix(line[a][c] as f64, line[b][c] as f64)
                        };
                        *out = luminance(std::array::from_fn(|c| {
                            between.mix(across(above, c), across(below, c))
                        }));
                    }
                },
            );
        },
        finish,
    )
}

/// Circle layout (the prototype's): the art lives inside the
/// circle's bounding square, the rest of the frame is left in
/// place.
fn circle(
    s: &Settings,
    w: usize,
    h: usize,
    workers: usize,
    read: impl Fn(usize, usize, &mut [[f32; 4]]) + Sync,
) -> Option<Art> {
    // Circle geometry in frame coordinates (pixel (x, y) covers
    // [x, x+1) x [y, y+1)).
    let cx = s.center_x as f64 / 100.0 * w as f64;
    let cy = s.center_y as f64 / 100.0 * h as f64;
    let r_px = s.radius as f64 / 100.0 * (w.min(h) as f64 / 2.0);
    if r_px < 0.5 {
        return None;
    }
    let side = 2.0 * r_px;
    // The bounding square's luminance on an intermediate grid, then
    // resampled to the internal resolution (the prototype's path:
    // crop, resize to 512, darkness from the resized luminance).
    let m = (side.round() as usize).clamp(1, MAX_SQUARE_SIDE);
    let axis = |center: f64, n: usize| {
        let from = center - r_px;
        let grid: Vec<Between> = (0..m)
            .map(|i| Between::new(from + (i as f64 + 0.5) * side / m as f64, n))
            .collect();
        // Pixels whose centre falls inside the square, and where they are on
        // the paper.
        let first = ((from - 0.5).ceil() as i64).max(0);
        let last = ((from + side - 0.5).ceil() as i64 - 1).min(n as i64 - 1);
        let paper: Vec<Between> = (first..=last)
            .map(|i| {
                let position = (i as f64 + 0.5 - from) / side * INTERNAL as f64;
                Between::new(position, INTERNAL)
            })
            .collect();
        (grid, first as usize, paper)
    };
    let (grid_x, x0, columns) = axis(cx, w);
    let (grid_y, y0, rows) = axis(cy, h);
    if columns.is_empty() || rows.is_empty() {
        return None;
    }
    // Target darkness, zeroed outside the pin circle.
    let target = || {
        luminance_at(
            &grid_x,
            &grid_y,
            (INTERNAL, INTERNAL),
            workers,
            &read,
            |y, row| {
                let dy = y as f64 - INTERNAL_CENTER;
                let inside = |x: usize| {
                    let dx = x as f64 - INTERNAL_CENTER;
                    dx * dx + dy * dy <= INTERNAL_RADIUS * INTERNAL_RADIUS
                };
                let first = (0..INTERNAL).find(|&x| inside(x)).unwrap_or(INTERNAL);
                let end = (first..INTERNAL)
                    .rfind(|&x| inside(x))
                    .map_or(first, |x| x + 1);
                row[..first].fill(0.0);
                row[end..].fill(0.0);
                darkness(&mut row[first..end], DARKNESS_EXPONENT);
            },
        )
    };
    let paper = string_canvas(
        target,
        INTERNAL,
        INTERNAL,
        circle_pins(s.pins),
        s.lines,
        s.opacity as f64,
        workers,
    );
    Some(Art {
        paper,
        width: INTERNAL,
        x0,
        columns,
        y0,
        rows,
    })
}

/// `(1 - luminance) ^ exponent`.
fn darkness(row: &mut [f64], exponent: f64) {
    for l in row.iter_mut() {
        *l = (1.0 - *l).max(0.0);
    }
    ae_detmath::x4::pow_slice(row, exponent);
}

/// Internal buffer size for Full Frame: the frame's aspect ratio
/// at [`FULL_FRAME_LONG_SIDE`] on the long side.
fn full_frame_internal(w: usize, h: usize) -> (usize, usize) {
    let scale = FULL_FRAME_LONG_SIDE as f64 / w.max(h) as f64;
    let iw = ((w as f64 * scale).round() as usize).max(2);
    let ih = ((h as f64 * scale).round() as usize).max(2);
    (iw, ih)
}

/// Full Frame layout: pins along the frame's rectangle perimeter,
/// the thread spanning the whole picture. `Center X` / `Center Y`
/// / `Radius` do not apply.
fn full_frame(
    s: &Settings,
    w: usize,
    h: usize,
    workers: usize,
    read: impl Fn(usize, usize, &mut [[f32; 4]]) + Sync,
) -> Art {
    let (iw, ih) = full_frame_internal(w, h);
    // The frame's luminance on an intermediate grid (long side
    // capped like the Circle square's), then resampled to the
    // internal resolution with the same triangle kernel.
    let cap = if w.max(h) > MAX_SQUARE_SIDE {
        MAX_SQUARE_SIDE as f64 / w.max(h) as f64
    } else {
        1.0
    };
    let grid = |n: usize| -> Vec<Between> {
        let m = ((n as f64 * cap).round() as usize).max(1);
        (0..m)
            .map(|i| Between::new((i as f64 + 0.5) * n as f64 / m as f64, n))
            .collect()
    };
    // Target darkness over the whole frame (no circle mask), with
    // the Full Frame contrast curve described at
    // [`FULL_FRAME_DARKNESS_EXPONENT`]: a stronger exponent plus a
    // soft threshold that leaves near-white areas empty, so the
    // thread concentrates on the subject.
    let target = || {
        luminance_at(&grid(w), &grid(h), (iw, ih), workers, &read, |_, row| {
            darkness(row, FULL_FRAME_DARKNESS_EXPONENT);
            for d in row {
                *d = ((*d - FULL_FRAME_DARKNESS_THRESHOLD) / (1.0 - FULL_FRAME_DARKNESS_THRESHOLD))
                    .clamp(0.0, 1.0);
            }
        })
    };
    let lines = (s.lines as f64 * FULL_FRAME_LINES_MULTIPLIER).round() as u32;
    let paper = string_canvas(
        target,
        iw,
        ih,
        rect_pins(iw, ih, s.pins),
        lines,
        s.opacity as f64,
        workers,
    );
    // Over the whole frame.
    let axis = |n: usize, paper: usize| -> Vec<Between> {
        (0..n)
            .map(|i| Between::new((i as f64 + 0.5) / n as f64 * paper as f64, paper))
            .collect()
    };
    Art {
        paper,
        width: iw,
        x0: 0,
        columns: axis(w, iw),
        y0: 0,
        rows: axis(h, ih),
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

    #[test]
    fn mode_popup_values() {
        assert_eq!(Mode::from_popup(1), Mode::FullFrame);
        assert_eq!(Mode::from_popup(2), Mode::Circle);
        assert_eq!(Mode::from_popup(0), Mode::DEFAULT);
        assert_eq!(Mode::from_popup(9), Mode::DEFAULT);
        assert_eq!(Mode::LABELS, ["Full Frame", "Circle"]);
        assert_eq!(Mode::DEFAULT, Mode::FullFrame);
    }

    #[test]
    fn rect_pins_walk_the_perimeter() {
        // 11 x 7 buffer: perimeter 32 in index space, so 32 pins
        // land on every boundary pixel, corners included.
        let pins = rect_pins(11, 7, 32);
        assert_eq!(pins.len(), 32);
        assert_eq!(pins[0], [0.0, 0.0]);
        assert!(pins.contains(&[10.0, 0.0]));
        assert!(pins.contains(&[10.0, 6.0]));
        assert!(pins.contains(&[0.0, 6.0]));
        for p in &pins {
            assert!(
                p[0] == 0.0 || p[0] == 10.0 || p[1] == 0.0 || p[1] == 6.0,
                "{p:?}"
            );
        }
        // Even arc-length spacing at the default pin count too.
        let pins = rect_pins(640, 360, 180);
        assert_eq!(pins.len(), 180);
        assert_eq!(pins[0], [0.0, 0.0]);
        for p in &pins {
            assert!(p[0] == 0.0 || p[0] == 639.0 || p[1] == 0.0 || p[1] == 359.0);
        }
    }

    #[test]
    fn full_frame_internal_keeps_aspect() {
        assert_eq!(full_frame_internal(1280, 720), (640, 360));
        assert_eq!(full_frame_internal(720, 1280), (360, 640));
        assert_eq!(full_frame_internal(100, 100), (640, 640));
        assert_eq!(full_frame_internal(1170, 656), (640, 359));
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.mode, Mode::FullFrame);
        assert_eq!(d.lines, 2400);
        assert_eq!(d.pins, 180);
        assert_eq!(d.opacity, 0.145);
        assert_eq!(d.mix, 0.0);
        assert_eq!(d.center_x, 50.0);
        assert_eq!(d.center_y, 50.0);
        assert_eq!(d.radius, 100.0);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            mode: Mode::Circle,
            lines: 999_999,
            pins: 10_000,
            opacity: 99.0,
            mix: -5.0,
            center_x: 99_999.0,
            center_y: -99_999.0,
            radius: 0.0,
        }
        .sanitized();
        assert_eq!(s.lines, MAX_LINES);
        assert_eq!(s.pins, MAX_PINS);
        assert_eq!(s.opacity, MAX_OPACITY);
        assert_eq!(s.mix, 0.0);
        assert_eq!(s.center_x, CENTER_MAX);
        assert_eq!(s.center_y, CENTER_MIN);
        assert_eq!(s.radius, MIN_RADIUS);
        assert_eq!(s.mode, Mode::Circle);
        let s = Settings {
            mode: Mode::FullFrame,
            lines: 1,
            pins: 1,
            opacity: f32::NAN,
            mix: f32::INFINITY,
            center_x: f32::NAN,
            center_y: f32::NEG_INFINITY,
            radius: f32::NAN,
        }
        .sanitized();
        assert_eq!(s.pins, MIN_PINS);
        assert_eq!(s.opacity, Settings::default().opacity);
        assert_eq!(s.mix, Settings::default().mix);
        assert_eq!(s.center_x, Settings::default().center_x);
        assert_eq!(s.center_y, Settings::default().center_y);
        assert_eq!(s.radius, Settings::default().radius);
    }

    #[test]
    fn mix_100_is_the_identity() {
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
                mix: 100.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn no_lines_draws_a_white_disc() {
        // Lines = 0: no thread is laid, so the whole bounding square
        // (here the full 64 x 64 frame) turns paper white, centre
        // included.
        let img = Image::new(64, 64, vec![[0.4, 0.4, 0.4, 1.0]; 64 * 64]);
        let out = render(
            Settings {
                mode: Mode::Circle,
                lines: 0,
                ..Settings::default()
            },
            &img,
        );
        for p in &out.pixels {
            for c in 0..3 {
                assert!(p[c] > 0.999, "{p:?}");
            }
        }
        // On a wide frame the area outside the square keeps the
        // original colour.
        let img = Image::new(96, 64, vec![[0.4, 0.2, 0.6, 1.0]; 96 * 64]);
        let out = render(
            Settings {
                mode: Mode::Circle,
                lines: 0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out.pixels[32 * 96], [0.4, 0.2, 0.6, 1.0]);
        let centre = out.pixels[32 * 96 + 48];
        assert!(centre[0] > 0.999 && centre[1] > 0.999 && centre[2] > 0.999);
    }

    #[test]
    fn threads_darken_a_black_target() {
        // An all-darkness target: the greedy walk must lay thread,
        // the middle of the canvas must end up well below white, and
        // the corners (outside the pin circle) stay paper white.
        let target = vec![1.0f64; INTERNAL * INTERNAL];
        let pins = circle_pins(180);
        let art = string_canvas(
            || target.clone(),
            INTERNAL,
            INTERNAL,
            pins.clone(),
            400,
            0.145,
            1,
        );
        let centre = art[256 * INTERNAL + 256];
        assert!(centre < 0.9, "centre {centre}");
        assert_eq!(art[0], 1.0);
        assert_eq!(art[INTERNAL * INTERNAL - 1], 1.0);
        // The walk is deterministic.
        assert_eq!(
            string_canvas(|| target, INTERNAL, INTERNAL, pins, 400, 0.145, 4),
            art
        );
        // And a black frame renders darker than the input's white
        // would: the mean of the disc area is pulled down.
        let img = Image::new(48, 48, vec![[0.0, 0.0, 0.0, 1.0]; 48 * 48]);
        let out = render(
            Settings {
                lines: 400,
                ..Settings::default()
            },
            &img,
        );
        let centre = out.pixels[24 * 48 + 24];
        assert!(centre[0] < 0.99, "{centre:?}");
        assert_eq!(centre[0], centre[1]);
        assert_eq!(centre[1], centre[2]);
    }

    #[test]
    fn deterministic_and_worker_independent() {
        let img = image(40, 30, |x, y| {
            let v = ((x * 7 + y * 13) % 11) as f32 / 10.0;
            [v, 1.0 - v, 0.5, 1.0]
        });
        for mode in [Mode::FullFrame, Mode::Circle] {
            let s = Settings {
                mode,
                lines: 300,
                ..Settings::default()
            };
            let one = render_with_workers(s, &img, 1);
            assert_eq!(render_with_workers(s, &img, 4), one);
            assert_eq!(render(s, &img), one);
        }
    }

    #[test]
    fn full_frame_threads_reach_the_corners() {
        // An all-black frame: in Full Frame mode the thread is laid
        // right into the corners; in Circle mode the corners keep
        // the original colour.
        let img = Image::new(64, 36, vec![[0.0, 0.0, 0.0, 1.0]; 64 * 36]);
        let s = Settings {
            lines: 400,
            ..Settings::default()
        };
        let out = render(s, &img);
        for &(x, y) in &[(0usize, 0usize), (63, 0), (0, 35), (63, 35), (32, 18)] {
            let p = out.pixels[y * 64 + x];
            assert!(p[0] < 0.99, "({x}, {y}) {p:?}");
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
        }
        let out = render(
            Settings {
                mode: Mode::Circle,
                ..s
            },
            &img,
        );
        assert_eq!(out.pixels[0], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(out.pixels[35 * 64 + 63], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = if (x * y) % 7 == 0 { 1.0 } else { 0.2 };
            [v, v, v, ((x + y) % 5) as f32 * 0.25]
        });
        let out = render(
            Settings {
                lines: 200,
                ..Settings::default()
            },
            &img,
        );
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
        for mode in [Mode::FullFrame, Mode::Circle] {
            let s = Settings {
                mode,
                lines: 300,
                ..Settings::default()
            };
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
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let img = image(16, 16, |x, y| match (x + y) % 4 {
            0 => [f32::NAN, 2.0, -1.0, 1.0],
            1 => [f32::INFINITY, 0.5, 1e9, f32::NAN],
            2 => [8.0, 8.0, 8.0, 1.0],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 0.5],
        });
        let out = render(
            Settings {
                lines: 200,
                ..Settings::default()
            },
            &img,
        );
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
            assert!((0.0..=1.0).contains(&p[3]), "{p:?}");
        }
    }

    #[test]
    fn chord_paths_agree() {
        // The pixels one at a time, with a set of those already seen.
        let plain = |a: [f64; 2], b: [f64; 2], stride: usize| {
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let n = (dx.abs().max(dy.abs()) / CHORD_STEP) as usize + 1;
            let mut seen = std::collections::HashSet::new();
            let mut list = Vec::new();
            for i in 0..n {
                let at = |a: f64, b: f64| match i {
                    0 => a,
                    i if i == n - 1 => b,
                    i => a + i as f64 * ((b - a) / (n - 1) as f64),
                };
                let pixel = at(a[1], b[1]).round_ties_even() as u32 * stride as u32
                    + at(a[0], b[0]).round_ties_even() as u32;
                if seen.insert(pixel) {
                    list.push(pixel);
                }
            }
            list
        };
        let layouts = [
            (circle_pins(37), INTERNAL),
            (rect_pins(640, 360, 41), 640),
            (rect_pins(640, 2, 48), 640),
            (rect_pins(9, 5, 24), 9),
        ];
        let (mut there, mut back) = (Vec::new(), Vec::new());
        for (pins, width) in layouts {
            for &a in &pins {
                for &b in &pins {
                    let same = chord(a, b, width, &mut there);
                    assert_eq!(there, plain(a, b, width), "{a:?} {b:?}");
                    // Without the endpoint, on machines without AVX2, too.
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        let step = [(b[0] - a[0]) / 99.0, (b[1] - a[1]) / 99.0];
                        let (mut four, mut one) = (Vec::new(), Vec::new());
                        for n in 1..99 {
                            four.clear();
                            one.clear();
                            // SAFETY: just checked.
                            let sure = unsafe { samples_avx2(a, step, n, width, &mut four) };
                            assert_eq!(samples_scalar(a, step, n, width, &mut one), sure);
                            assert_eq!(four, one);
                        }
                    }
                    chord(b, a, width, &mut back);
                    assert!(!same || there.iter().eq(back.iter().rev()));
                }
            }
        }
    }

    #[test]
    fn bounds_find_what_a_full_scan_finds() {
        // Every chord from the current pin scored for every thread.
        let scan = |mut residual: Vec<f64>, pins: &[[f64; 2]], width, lines, opacity: f64| {
            let n = pins.len();
            let mut threads = vec![0u16; residual.len()];
            let (mut cur, mut path) = (0, Vec::new());
            for _ in 0..lines {
                let (mut best, mut best_score) = (None, MIN_SCORE);
                for e in (0..n).filter(|e| e.abs_diff(cur).min(n - e.abs_diff(cur)) > 10) {
                    chord(pins[cur], pins[e], width, &mut path);
                    let sum = path.iter().fold(0.0, |sum, &p| sum + residual[p as usize]);
                    let score = sum / path.len() as f64;
                    if score > best_score {
                        (best, best_score) = (Some(e), score);
                    }
                }
                let Some(e) = best else { break };
                chord(pins[cur], pins[e], width, &mut path);
                for &p in &path {
                    residual[p as usize] = (residual[p as usize] - opacity).max(0.0);
                    threads[p as usize] += 1;
                }
                cur = e;
            }
            threads
        };
        let ramp = |i: usize| ((i * 7919) % 1009) as f64 / 1008.0;
        for (width, height, n) in [(64, 40, 50), (640, 2, 48), (90, 90, 24)] {
            let pins = rect_pins(width, height, n);
            let chords = Chords::new(pins.clone(), width, height, 3);
            // Noise, ties everywhere, and values far above 1.
            let targets: [&dyn Fn(usize) -> f64; 3] =
                [&ramp, &|_| 1.0, &|i| ramp(i).powi(40) * 1e30];
            for target in targets {
                let target: Vec<f64> = (0..width * height).map(target).collect();
                assert_eq!(
                    chords.wind(&target, 300, 0.145, 2),
                    scan(target, &pins, width, 300, 0.145)
                );
            }
        }
    }

    #[test]
    fn default_render_on_a_gradient() {
        // The one full-cost check: default settings (2400 lines)
        // change the picture and keep it grayscale inside the square.
        let img = image(64, 64, |x, _y| {
            let v = x as f32 / 63.0;
            [v, v, v, 1.0]
        });
        let out = render(Settings::default(), &img);
        assert_ne!(out, img);
        for p in &out.pixels {
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
        }
    }
}
