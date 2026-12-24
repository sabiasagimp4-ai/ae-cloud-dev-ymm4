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
//! which is what `Mix` blends against), and its chord pixel lists are
//! cached numpy arrays (here each pin's chord lists are built once by
//! walking with a stamp array and then cached, the same unique pixel
//! sets in the same visit order). The greedy choice is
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
/// which the prototype applies to its chord samples).
fn round_half_even(x: f64) -> i64 {
    let f = x.floor();
    let d = x - f;
    if d < 0.5 {
        f as i64
    } else if d > 0.5 {
        f as i64 + 1
    } else if (f as i64) % 2 == 0 {
        f as i64
    } else {
        f as i64 + 1
    }
}

/// Rec. 709 luminance (the prototype's weights), f64.
fn luminance(p: [f64; 3]) -> f64 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

/// Bilinear sample of the frame at continuous position `(px, py)`,
/// where pixel `(x, y)` covers `[x, x+1) x [y, y+1)`; positions
/// outside the frame clamp to the edge.
fn sample_frame(pixels: &[[f32; 4]], w: usize, h: usize, px: f64, py: f64) -> [f64; 3] {
    let fx = px - 0.5;
    let fy = py - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let clamp_i = |v: f64, n: usize| (v as i64).clamp(0, n as i64 - 1) as usize;
    let (xa, xb) = (clamp_i(x0, w), clamp_i(x0 + 1.0, w));
    let (ya, yb) = (clamp_i(y0, h), clamp_i(y0 + 1.0, h));
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        let top = pixels[ya * w + xa][c] as f64 * (1.0 - tx) + pixels[ya * w + xb][c] as f64 * tx;
        let bot = pixels[yb * w + xa][c] as f64 * (1.0 - tx) + pixels[yb * w + xb][c] as f64 * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
    }
    out
}

/// Bilinear sample of a single-channel `iw` x `ih` image (same
/// convention as [`sample_frame`]).
fn sample_gray_rect(img: &[f64], iw: usize, ih: usize, px: f64, py: f64) -> f64 {
    let fx = px - 0.5;
    let fy = py - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let clamp_x = |v: f64| (v as i64).clamp(0, iw as i64 - 1) as usize;
    let clamp_y = |v: f64| (v as i64).clamp(0, ih as i64 - 1) as usize;
    let (xa, xb) = (clamp_x(x0), clamp_x(x0 + 1.0));
    let (ya, yb) = (clamp_y(y0), clamp_y(y0 + 1.0));
    let top = img[ya * iw + xa] * (1.0 - tx) + img[ya * iw + xb] * tx;
    let bot = img[yb * iw + xa] * (1.0 - tx) + img[yb * iw + xb] * tx;
    top * (1.0 - ty) + bot * ty
}

/// Bilinear sample of a single-channel image (same convention as
/// [`sample_frame`]).
fn sample_gray(img: &[f64], n: usize, px: f64, py: f64) -> f64 {
    let fx = px - 0.5;
    let fy = py - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let clamp_i = |v: f64| (v as i64).clamp(0, n as i64 - 1) as usize;
    let (xa, xb) = (clamp_i(x0), clamp_i(x0 + 1.0));
    let (ya, yb) = (clamp_i(y0), clamp_i(y0 + 1.0));
    let top = img[ya * n + xa] * (1.0 - tx) + img[ya * n + xb] * tx;
    let bot = img[yb * n + xa] * (1.0 - tx) + img[yb * n + xb] * tx;
    top * (1.0 - ty) + bot * ty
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

/// Resample a single-channel `in_n` x `in_n` image to `out_n` x
/// `out_n` (horizontal pass, then vertical, as PIL does).
fn resample_square(src: &[f64], in_n: usize, out_n: usize) -> Vec<f64> {
    if in_n == out_n {
        return src.to_vec();
    }
    let wx = axis_weights(in_n, out_n);
    let mut tmp = vec![0.0f64; out_n * in_n];
    for y in 0..in_n {
        for (x, taps) in wx.iter().enumerate() {
            let mut acc = 0.0f64;
            for &(i, wgt) in taps {
                acc += wgt * src[y * in_n + i];
            }
            tmp[y * out_n + x] = acc;
        }
    }
    let wy = axis_weights(in_n, out_n);
    let mut out = vec![0.0f64; out_n * out_n];
    for (y, taps) in wy.iter().enumerate() {
        for &(i, wgt) in taps {
            for x in 0..out_n {
                out[y * out_n + x] += wgt * tmp[i * out_n + x];
            }
        }
    }
    out
}

/// Resample a single-channel `in_w` x `in_h` image to `out_w` x
/// `out_h` (horizontal pass, then vertical, as PIL does; on an axis
/// whose size does not change the weights collapse to one identity
/// tap).
fn resample_rect(src: &[f64], in_w: usize, in_h: usize, out_w: usize, out_h: usize) -> Vec<f64> {
    let wx = axis_weights(in_w, out_w);
    let mut tmp = vec![0.0f64; out_w * in_h];
    for y in 0..in_h {
        for (x, taps) in wx.iter().enumerate() {
            let mut acc = 0.0f64;
            for &(i, wgt) in taps {
                acc += wgt * src[y * in_w + i];
            }
            tmp[y * out_w + x] = acc;
        }
    }
    let wy = axis_weights(in_h, out_h);
    let mut out = vec![0.0f64; out_w * out_h];
    for (y, taps) in wy.iter().enumerate() {
        for &(i, wgt) in taps {
            for x in 0..out_w {
                out[y * out_w + x] += wgt * tmp[i * out_w + x];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The greedy thread walk (internal resolution)

/// Walk the unique pixels of the chord from pin `a` to pin `b` in a
/// buffer of row stride `stride`, calling `visit` once per pixel
/// index. The samples are the prototype's: `max(|dx|, |dy|) / 0.75
/// + 1` points along the segment (endpoints included), rounded
/// half-to-even, deduplicated through the stamp array (`stamp` /
/// `mark`).
fn walk_chord(
    pins: &[[f64; 2]],
    a: usize,
    b: usize,
    stride: usize,
    stamp: &mut [u32],
    mark: u32,
    mut visit: impl FnMut(usize),
) {
    let (x1, y1) = (pins[a][0], pins[a][1]);
    let (x2, y2) = (pins[b][0], pins[b][1]);
    let dx = x2 - x1;
    let dy = y2 - y1;
    let n = ((dx.abs().max(dy.abs()) / CHORD_STEP) as usize + 1).max(1);
    if n == 1 {
        let idx = round_half_even(y1) as usize * stride + round_half_even(x1) as usize;
        if stamp[idx] != mark {
            stamp[idx] = mark;
            visit(idx);
        }
        return;
    }
    let step_x = dx / (n - 1) as f64;
    let step_y = dy / (n - 1) as f64;
    for i in 0..n {
        // numpy's linspace pins the last sample to the endpoint.
        let (sx, sy) = if i == n - 1 {
            (x2, y2)
        } else {
            (x1 + i as f64 * step_x, y1 + i as f64 * step_y)
        };
        let idx = round_half_even(sy) as usize * stride + round_half_even(sx) as usize;
        if stamp[idx] != mark {
            stamp[idx] = mark;
            visit(idx);
        }
    }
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

/// Cap on the total pixel indices held by the chord-list cache in
/// [`string_canvas`] (u32 indices, so at most ~128 MiB). A source
/// pin whose lists would cross the cap is walked on the fly
/// instead; both paths are bit-identical.
const CHORD_LIST_CACHE_CAP: usize = 32_000_000;

/// Run the greedy algorithm on the target darkness `target`
/// (`iw` x `ih`) with the given pin positions and return the
/// blurred thread density: 1 is white paper, 0 is fully black. The
/// pin-index distance that [`MIN_CHORD_PINS`] is compared against
/// is the distance along the pin loop (around the circle, or around
/// the rectangle perimeter), as in the prototype.
fn string_canvas(
    target: &[f64],
    iw: usize,
    ih: usize,
    pins: &[[f64; 2]],
    lines: u32,
    opacity: f64,
) -> Vec<f64> {
    let pins_n = pins.len() as u32;
    let mut residual = target.to_vec();
    let mut canvas = vec![0.0f64; iw * ih];
    let mut stamp = vec![0u32; iw * ih];
    let mut mark: u32 = 0;
    let mut cur: usize = 0;
    let mut chord: Vec<usize> = Vec::with_capacity(1024);
    // Directed chord pixel lists, built lazily per source pin with
    // the very walk the scorer used to re-run on every line, so a
    // cached list is exactly the sequence of pixels that walk
    // visits and the score sums the residual in the same order:
    // bit-identical results, without re-walking (linspace positions,
    // half-even rounding, stamp dedup) on every one of the
    // up-to-`lines` scans from the same pin. Bounded by
    // CHORD_LIST_CACHE_CAP; a source pin whose lists would cross
    // the cap is marked in `chord_lists_skip` and walked on the fly.
    let mut chord_lists: Vec<Option<Vec<Option<Vec<u32>>>>> =
        (0..pins.len()).map(|_| None).collect();
    let mut chord_lists_skip = vec![false; pins.len()];
    let mut chord_lists_total: usize = 0;
    if opacity > 0.0 {
        for _ in 0..lines {
            // Build the current pin's chord lists on first use.
            if chord_lists[cur].is_none() && !chord_lists_skip[cur] {
                let mut per_pin: Vec<Option<Vec<u32>>> = (0..pins.len()).map(|_| None).collect();
                let mut added: usize = 0;
                for e in 0..pins.len() {
                    let d = (e as i64 - cur as i64).unsigned_abs() as u32;
                    let d = d.min(pins_n - d);
                    if d <= MIN_CHORD_PINS {
                        continue;
                    }
                    mark += 1;
                    let mut list: Vec<u32> = Vec::new();
                    walk_chord(pins, cur, e, iw, &mut stamp, mark, |idx| {
                        list.push(idx as u32);
                    });
                    added += list.len();
                    per_pin[e] = Some(list);
                }
                if chord_lists_total + added <= CHORD_LIST_CACHE_CAP {
                    chord_lists_total += added;
                    chord_lists[cur] = Some(per_pin);
                } else {
                    chord_lists_skip[cur] = true;
                }
            }
            let mut best_e: Option<usize> = None;
            let mut best_s = MIN_SCORE;
            for e in 0..pins_n as usize {
                let d = (e as i64 - cur as i64).unsigned_abs() as u32;
                let d = d.min(pins_n - d);
                if d <= MIN_CHORD_PINS {
                    continue;
                }
                let s = if let Some(per_pin) = &chord_lists[cur] {
                    // The list is never empty (a walk visits at
                    // least one pixel); the empty case mirrors the
                    // on-the-fly path's `count == 0` skip.
                    let list = per_pin[e].as_deref().unwrap_or(&[]);
                    if list.is_empty() {
                        continue;
                    }
                    let mut sum = 0.0f64;
                    for &idx in list {
                        sum += residual[idx as usize];
                    }
                    sum / list.len() as f64
                } else {
                    mark += 1;
                    let (mut sum, mut count) = (0.0f64, 0usize);
                    walk_chord(pins, cur, e, iw, &mut stamp, mark, |idx| {
                        sum += residual[idx];
                        count += 1;
                    });
                    if count == 0 {
                        continue;
                    }
                    sum / count as f64
                };
                // Strictly greater: on a tie the lowest pin index
                // scanned so far keeps the lead (the prototype's
                // tie-break).
                if s > best_s {
                    best_s = s;
                    best_e = Some(e);
                }
            }
            let Some(e) = best_e else { break };
            if let Some(per_pin) = &chord_lists[cur] {
                let list = per_pin[e].as_deref().unwrap_or(&[]);
                for &idx in list {
                    let idx = idx as usize;
                    residual[idx] = (residual[idx] - opacity).max(0.0);
                    canvas[idx] += opacity;
                }
            } else {
                mark += 1;
                chord.clear();
                walk_chord(pins, cur, e, iw, &mut stamp, mark, |idx| chord.push(idx));
                for &idx in &chord {
                    residual[idx] = (residual[idx] - opacity).max(0.0);
                    canvas[idx] += opacity;
                }
            }
            cur = e;
        }
    }
    // Clip, blur (sigma 0.6, scipy's kernel and reflect boundary),
    // invert.
    let dark: Vec<f64> = canvas.iter().map(|v| v.min(1.0)).collect();
    let radius = (4.0 * BLUR_SIGMA + 0.5) as usize;
    let kernel: Vec<f64> = {
        let mut k: Vec<f64> = (0..=2 * radius)
            .map(|i| {
                let d = i as f64 - radius as f64;
                ae_detmath::exp(-0.5 * d * d / (BLUR_SIGMA * BLUR_SIGMA))
            })
            .collect();
        let sum: f64 = k.iter().sum();
        for v in &mut k {
            *v /= sum;
        }
        k
    };
    let mut tmp = vec![0.0f64; iw * ih];
    for y in 0..ih {
        for x in 0..iw {
            let mut acc = 0.0f64;
            for (i, &k) in kernel.iter().enumerate() {
                let sx = reflect_index(x as isize + i as isize - radius as isize, iw);
                acc += k * dark[y * iw + sx];
            }
            tmp[y * iw + x] = acc;
        }
    }
    let mut out = vec![0.0f64; iw * ih];
    for y in 0..ih {
        for x in 0..iw {
            let mut acc = 0.0f64;
            for (i, &k) in kernel.iter().enumerate() {
                let sy = reflect_index(y as isize + i as isize - radius as isize, ih);
                acc += k * tmp[sy * iw + x];
            }
            out[y * iw + x] = 1.0 - acc;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    render_with_workers(settings, input, 1)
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

/// The greedy walk is sequential, so the worker count changes
/// nothing; the parameter exists for symmetry with the other tracks
/// (and their worker-independence test).
pub fn render_with_workers(settings: Settings, input: &Image, _workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let clean = Image::new(
        w,
        h,
        input
            .pixels
            .iter()
            .map(|p| {
                [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    sanitize(p[3], 0.0, 1.0, 0.0),
                ]
            })
            .collect(),
    );
    // Mix at 100% is the identity, exactly.
    if s.mix >= 100.0 {
        return clean;
    }
    match s.mode {
        Mode::Circle => render_circle(&s, &clean),
        Mode::FullFrame => render_full_frame(&s, &clean),
    }
}

/// Circle layout (the prototype's): the art lives inside the
/// circle's bounding square, the rest of the frame is left in
/// place.
fn render_circle(s: &Settings, clean: &Image) -> Image {
    let (w, h) = (clean.width, clean.height);
    // Circle geometry in frame coordinates (pixel (x, y) covers
    // [x, x+1) x [y, y+1)).
    let cx = s.center_x as f64 / 100.0 * w as f64;
    let cy = s.center_y as f64 / 100.0 * h as f64;
    let r_px = s.radius as f64 / 100.0 * (w.min(h) as f64 / 2.0);
    if r_px < 0.5 {
        return clean.clone();
    }
    let side = 2.0 * r_px;
    let (x0, y0) = (cx - r_px, cy - r_px);
    // The bounding square's luminance on an intermediate grid, then
    // resampled to the internal resolution (the prototype's path:
    // crop, resize to 512, darkness from the resized luminance).
    let m = (side.round() as usize).clamp(1, MAX_SQUARE_SIDE);
    let mut lum_sq = vec![0.0f64; m * m];
    for j in 0..m {
        for i in 0..m {
            let px = x0 + (i as f64 + 0.5) * side / m as f64;
            let py = y0 + (j as f64 + 0.5) * side / m as f64;
            lum_sq[j * m + i] = luminance(sample_frame(&clean.pixels, w, h, px, py));
        }
    }
    let lum_in = resample_square(&lum_sq, m, INTERNAL);
    // Target darkness, zeroed outside the pin circle.
    let mut target = vec![0.0f64; INTERNAL * INTERNAL];
    for y in 0..INTERNAL {
        for x in 0..INTERNAL {
            let dx = x as f64 - INTERNAL_CENTER;
            let dy = y as f64 - INTERNAL_CENTER;
            if dx * dx + dy * dy <= INTERNAL_RADIUS * INTERNAL_RADIUS {
                let base = (1.0 - lum_in[y * INTERNAL + x]).max(0.0);
                target[y * INTERNAL + x] = ae_detmath::pow(base, DARKNESS_EXPONENT);
            }
        }
    }
    let art = string_canvas(
        &target,
        INTERNAL,
        INTERNAL,
        &circle_pins(s.pins),
        s.lines,
        s.opacity as f64,
    );
    // Composite: inside the bounding square the output is the string
    // art (resampled back to frame resolution by bilinear sampling,
    // the prototype's PIL resize back), blended toward the original
    // by Mix; outside the square the frame is untouched.
    let mix = s.mix as f64 / 100.0;
    let mut pixels = clean.pixels.clone();
    // Pixels whose centre falls inside the square.
    let xa = ((x0 - 0.5).ceil() as i64).max(0);
    let xb = ((x0 + side - 0.5).ceil() as i64 - 1).min(w as i64 - 1);
    let ya = ((y0 - 0.5).ceil() as i64).max(0);
    let yb = ((y0 + side - 0.5).ceil() as i64 - 1).min(h as i64 - 1);
    for y in ya..=yb {
        for x in xa..=xb {
            let u = (x as f64 + 0.5 - x0) / side * INTERNAL as f64;
            let v = (y as f64 + 0.5 - y0) / side * INTERNAL as f64;
            let g = sample_gray(&art, INTERNAL, u, v) as f32;
            let p = &mut pixels[y as usize * w + x as usize];
            for c in 0..3 {
                p[c] = g * (1.0 - mix as f32) + p[c] * mix as f32;
            }
        }
    }
    Image::new(w, h, pixels)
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
fn render_full_frame(s: &Settings, clean: &Image) -> Image {
    let (w, h) = (clean.width, clean.height);
    let (iw, ih) = full_frame_internal(w, h);
    // The frame's luminance on an intermediate grid (long side
    // capped like the Circle square's), then resampled to the
    // internal resolution with the same triangle kernel.
    let cap = if w.max(h) > MAX_SQUARE_SIDE {
        MAX_SQUARE_SIDE as f64 / w.max(h) as f64
    } else {
        1.0
    };
    let mw = ((w as f64 * cap).round() as usize).max(1);
    let mh = ((h as f64 * cap).round() as usize).max(1);
    let mut lum_grid = vec![0.0f64; mw * mh];
    for j in 0..mh {
        for i in 0..mw {
            let px = (i as f64 + 0.5) * w as f64 / mw as f64;
            let py = (j as f64 + 0.5) * h as f64 / mh as f64;
            lum_grid[j * mw + i] = luminance(sample_frame(&clean.pixels, w, h, px, py));
        }
    }
    let lum_in = resample_rect(&lum_grid, mw, mh, iw, ih);
    // Target darkness over the whole frame (no circle mask), with
    // the Full Frame contrast curve described at
    // [`FULL_FRAME_DARKNESS_EXPONENT`]: a stronger exponent plus a
    // soft threshold that leaves near-white areas empty, so the
    // thread concentrates on the subject.
    let target: Vec<f64> = lum_in
        .iter()
        .map(|&l| {
            let d = ae_detmath::pow((1.0 - l).max(0.0), FULL_FRAME_DARKNESS_EXPONENT);
            ((d - FULL_FRAME_DARKNESS_THRESHOLD) / (1.0 - FULL_FRAME_DARKNESS_THRESHOLD))
                .clamp(0.0, 1.0)
        })
        .collect();
    let pins = rect_pins(iw, ih, s.pins);
    let lines = (s.lines as f64 * FULL_FRAME_LINES_MULTIPLIER).round() as u32;
    let art = string_canvas(&target, iw, ih, &pins, lines, s.opacity as f64);
    // Composite over the whole frame: the art (resampled back to
    // frame resolution by bilinear sampling), blended toward the
    // original by Mix.
    let mix = s.mix as f64 / 100.0;
    let mut pixels = clean.pixels.clone();
    for y in 0..h {
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64 * iw as f64;
            let v = (y as f64 + 0.5) / h as f64 * ih as f64;
            let g = sample_gray_rect(&art, iw, ih, u, v) as f32;
            let p = &mut pixels[y * w + x];
            for c in 0..3 {
                p[c] = g * (1.0 - mix as f32) + p[c] * mix as f32;
            }
        }
    }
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
        let art = string_canvas(&target, INTERNAL, INTERNAL, &pins, 400, 0.145);
        let centre = art[256 * INTERNAL + 256];
        assert!(centre < 0.9, "centre {centre}");
        assert_eq!(art[0], 1.0);
        assert_eq!(art[INTERNAL * INTERNAL - 1], 1.0);
        // The walk is deterministic.
        assert_eq!(
            string_canvas(&target, INTERNAL, INTERNAL, &pins, 400, 0.145),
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
