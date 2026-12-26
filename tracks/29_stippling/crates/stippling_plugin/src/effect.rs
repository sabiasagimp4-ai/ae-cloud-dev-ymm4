//! Stippling: weighted Voronoi stippling, the look of DrawingBotV3's
//! stippling Path Finding Modules, after Adrian Secord, "Weighted
//! Voronoi Stippling" (NPAR 2002). Dots are distributed with density
//! proportional to the image's darkness and relaxed by Lloyd's
//! algorithm (each dot moves to the darkness-weighted centroid of its
//! Voronoi cell); a dot's radius grows with the local darkness, so
//! dark masses are built from big dots and bright areas keep only a
//! whisper of small ones. A second, smaller set of dots is seeded
//! along strong luminance edges so outlines and facial features stay
//! crisp. Host independent (straight, normalized RGBA) so it can be
//! unit tested and previewed without After Effects.
//!
//! The pipeline is the approved Python prototype's
//! (`drawingbot_prototypes.py`, `stippling2`), computed on an
//! internal buffer that keeps the frame's aspect ratio at a long
//! side of [`BUFFER_LONG_SIDE`] (the Full Frame convention of track
//! 26), then drawn into the full-resolution output:
//! - the frame's luminance (Rec. 601, the prototype's weights) is
//!   resampled to the buffer (PIL-style triangle resampling) and
//!   turned into darkness `1 - luminance`, blurred with a Gaussian
//!   of sigma 1.0 at the prototype's reference size;
//! - `Points` dots are rejection-sampled with density
//!   `0.02 + 0.98 * darkness^1.15` (normalized by its maximum) from a
//!   fixed-seed `ae_detmath` SplitMix64 stream, then relaxed by 12
//!   Lloyd iterations: every buffer pixel is assigned to its exact
//!   nearest dot (ties to the lowest dot
//!   index) and each dot moves to the centroid of its pixels weighted
//!   by `darkness + 0.02`;
//! - `Edge Points` dots are rejection-sampled against the Sobel
//!   magnitude of the buffer luminance (normalized, to the power
//!   1.5) and kept fixed;
//! - each main dot is drawn as a hard-edged disc of radius
//!   `(0.6 + 3.1 * darkness^Contrast)` prototype pixels, each edge
//!   dot `(0.75 + 0.8 * darkness)`, both scaled by `Dot Size` and by
//!   the frame's long side over the reference 1170, in ink of
//!   strength 0.88 on white paper.
//!
//! Differences from the prototype: it samples with numpy's PCG64
//! (here a SplitMix64 stream — same distributions, different exact
//! dot positions), and it assigns Lloyd pixels on a half-resolution
//! grid (here every buffer pixel, the finer quadrature). Its PIL
//! ellipses are reproduced by a pixel-centre disc test at radius
//! `r + 0.5`: PIL's bounding box is inclusive, so a PIL "disc of
//! radius r" covers about the area of an exact disc of radius
//! r + 0.5 (measured: 3.8x the exact area at r = 0.6, 1.3x at
//! r = 3.7) — without the half-pixel the render comes out about a
//! quarter short on ink. Overlaps still do not accumulate (the same
//! union of same-valued discs).
//!
//! Determinism: the RNG stream, the sampling order, the bucket
//! search (lexicographic `(distance^2, index)` comparison) and every
//! accumulation run in a fixed order, and the powers go through
//! `ae_detmath` (no libm). The render does not depend on the worker
//! count.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN is
//! 0; alpha clipped to 0..1).

use ae_detmath::SplitMix64;
pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::{decode_row_bgra8, from_bgra8, to_bgra8};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::reflect_index;
use ae_plugin_kit::parallel::{
    par_map, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

/// Long side of the internal buffer. The buffer keeps the frame's
/// aspect ratio, so a 16:9 frame works at 640 x 360.
pub const BUFFER_LONG_SIDE: usize = 640;

/// Long side of the images the prototype's constants were tuned on
/// (the anime test stills, 1170 x 656). Disc radii are defined in
/// pixels at this size and scaled by the frame's long side over it,
/// which keeps the aggregate ink coverage — dot count is fixed,
/// dot area grows with the frame — roughly resolution independent.
const REF_LONG_SIDE: f64 = 1170.0;

/// Fixed seed of the sampling stream (the prototype's `seed=1`).
const FIXED_SEED: u64 = 1;

/// Density floor of the sampling density (the prototype's
/// `0.02 + 0.98 * dark^1.15`): even white keeps a 2% acceptance, so
/// bright areas still receive a sparse whisper of dots.
const DENSITY_FLOOR: f64 = 0.02;

/// Exponent of the sampling density.
const DENSITY_EXPONENT: f64 = 1.15;

/// Lloyd iterations (the prototype's 12).
const LLOYD_ITERATIONS: usize = 12;

/// Weight floor of the Lloyd centroids (the prototype's
/// `weights = dark + 0.02`).
const LLOYD_WEIGHT_FLOOR: f64 = 0.02;

/// Sigma of the darkness blur, in pixels at [`REF_LONG_SIDE`] (the
/// prototype's `gaussian_filter(dark, 1.0)`).
const DARKNESS_BLUR_SIGMA_REF: f64 = 1.0;

/// Radius of a main dot in the darkest area's complement: the
/// radius is `(RADIUS_BASE + RADIUS_SPAN * darkness^Contrast)`
/// pixels at [`REF_LONG_SIDE`] (the prototype's `0.60 + 3.1 * d^1.1`
/// at the default Contrast).
const RADIUS_BASE: f64 = 0.6;

/// See [`RADIUS_BASE`].
const RADIUS_SPAN: f64 = 3.1;

/// Radius of an edge dot: `(EDGE_RADIUS_BASE + EDGE_RADIUS_SPAN *
/// darkness)` pixels at [`REF_LONG_SIDE`] (the prototype's
/// `0.75 + 0.8 * d`).
const EDGE_RADIUS_BASE: f64 = 0.75;

/// See [`EDGE_RADIUS_BASE`].
const EDGE_RADIUS_SPAN: f64 = 0.8;

/// Exponent of the normalized Sobel magnitude the edge dots are
/// sampled against (the prototype's `mag^1.5`).
const EDGE_EXPONENT: f64 = 1.5;

/// Ink strength of one disc: paper grey is `1 - INK` inside a disc
/// (the prototype fills its ink canvas with 0.88).
const INK: f64 = 0.88;

/// Half-pixel added to every disc radius (in prototype pixels)
/// before scaling: PIL's ellipse bounding box is inclusive, so its
/// discs cover the area of an exact disc of radius `r + 0.5` (see
/// the module docs).
const DISC_INFLATION: f64 = 0.5;

/// Smallest Points (0 with no Edge Points leaves blank paper).
pub const MIN_POINTS: u32 = 0;

/// Largest Points.
pub const MAX_POINTS: u32 = 100_000;

/// The Points slider's range end (larger values can be typed in).
pub const SLIDER_MAX_POINTS: u32 = 40_000;

/// Largest Edge Points.
pub const MAX_EDGE_POINTS: u32 = 40_000;

/// The Edge Points slider's range end.
pub const SLIDER_MAX_EDGE_POINTS: u32 = 10_000;

/// Smallest Dot Size (0 draws no dots).
pub const MIN_DOT_SIZE: f32 = 0.0;

/// Largest Dot Size.
pub const MAX_DOT_SIZE: f32 = 10.0;

/// The Dot Size slider's range end.
pub const SLIDER_MAX_DOT_SIZE: f32 = 5.0;

/// Smallest Contrast (0: every dot has the base radius).
pub const MIN_CONTRAST: f32 = 0.0;

/// Largest Contrast.
pub const MAX_CONTRAST: f32 = 8.0;

/// The Contrast slider's range end.
pub const SLIDER_MAX_CONTRAST: f32 = 4.0;

/// Cap on the intermediate grid's long side in pixels (the frame is
/// resampled to the internal resolution anyway; beyond this the
/// intermediate only costs memory).
const MAX_GRID_LONG_SIDE: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Relaxed dots sampled ∝ darkness (the prototype's
    /// `n_points`).
    pub points: u32,
    /// Fixed dots seeded along strong edges (the prototype's
    /// `n_edge`).
    pub edge_points: u32,
    /// Disc radius scale.
    pub dot_size: f32,
    /// Exponent of the local darkness in the main dots' radius
    /// (the prototype's 1.1).
    pub contrast: f32,
    /// Blend toward the stippled image, percent: 0 is the identity,
    /// 100 is the pure stippling (the prototype's look).
    pub mix: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            points: 13_000,
            edge_points: 3_000,
            dot_size: 1.0,
            contrast: 1.1,
            mix: 100.0,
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
            points: self.points.clamp(MIN_POINTS, MAX_POINTS),
            edge_points: self.edge_points.min(MAX_EDGE_POINTS),
            dot_size: keep(self.dot_size, MIN_DOT_SIZE, MAX_DOT_SIZE, d.dot_size),
            contrast: keep(self.contrast, MIN_CONTRAST, MAX_CONTRAST, d.contrast),
            mix: keep(self.mix, 0.0, 100.0, d.mix),
        }
    }
}

// ---------------------------------------------------------------------------
// The frame

/// The source of the pixels: straight colours, or the rows of a host frame,
/// which are converted where they are needed.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    Pixels(&'a [[f32; 4]]),
    /// Premultiplied BGRA8.
    Bytes(&'a (dyn Fn(usize) -> &'a [u8] + Sync)),
}

impl Source<'_> {
    /// The finite colours of row `y`.
    fn row(&self, y: usize, w: usize, row: &mut [[f32; 4]]) {
        match self {
            Source::Pixels(pixels) => {
                for (to, p) in row.iter_mut().zip(&pixels[y * w..][..w]) {
                    *to = clean(*p);
                }
            }
            Source::Bytes(bytes) => decode_row_bgra8(bytes(y), row),
        }
    }

    /// The Rec. 601 luminance (the prototype's weights) of row `y`.
    fn luminance(&self, y: usize, w: usize, row: &mut [f64]) {
        match self {
            Source::Pixels(pixels) => {
                for (to, p) in row.iter_mut().zip(&pixels[y * w..][..w]) {
                    *to = luminance([0, 1, 2].map(|c| finite_or_zero(p[c]) as f64));
                }
            }
            Source::Bytes(bytes) => kernels::luminance_bgra8(bytes(y), row),
        }
    }
}

/// Finite values (NaN is 0); alpha clipped to 0..1, colour kept.
fn clean(p: [f32; 4]) -> [f32; 4] {
    [
        finite_or_zero(p[0]),
        finite_or_zero(p[1]),
        finite_or_zero(p[2]),
        sanitize(p[3], 0.0, 1.0, 0.0),
    ]
}

/// Rec. 601 luminance (the prototype's weights), f64.
#[inline(always)]
fn luminance(p: [f64; 3]) -> f64 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

/// The two pixels and the weight of the second for a bilinear sample at the
/// continuous position `p`, where pixel `x` covers `[x, x+1)`; positions
/// outside the `n` pixels clamp to the edge.
#[inline(always)]
fn between(p: f64, n: usize) -> (usize, usize, f64) {
    let f = p - 0.5;
    let first = f.floor();
    let clamp = |v: f64| (v as i64).clamp(0, n as i64 - 1) as usize;
    (clamp(first), clamp(first + 1.0), f - first)
}

/// Bilinear sample of a single-channel `iw` x `ih` image.
fn sample_gray_rect(img: &[f64], iw: usize, ih: usize, px: f64, py: f64) -> f64 {
    let (xa, xb, tx) = between(px, iw);
    let (ya, yb, ty) = between(py, ih);
    let top = img[ya * iw + xa] * (1.0 - tx) + img[ya * iw + xb] * tx;
    let bot = img[yb * iw + xa] * (1.0 - tx) + img[yb * iw + xb] * tx;
    top * (1.0 - ty) + bot * ty
}

/// The frame's luminance on an intermediate grid of `mw` x `mh` points.
struct Grid<'a> {
    source: Source<'a>,
    w: usize,
    h: usize,
    mw: usize,
    mh: usize,
    /// Where the columns are; empty if the grid is the frame's pixels.
    columns: Vec<(usize, usize, f64)>,
}

impl<'a> Grid<'a> {
    /// The grid of the frame's pixels, or a coarser one if the frame is
    /// larger than [`MAX_GRID_LONG_SIDE`].
    fn new(source: Source<'a>, w: usize, h: usize) -> Self {
        let long = w.max(h);
        let cap = (MAX_GRID_LONG_SIDE as f64 / long as f64).min(1.0);
        let size = |n: usize| ((n as f64 * cap).round() as usize).max(1);
        let (mw, mh) = (size(w), size(h));
        let columns = if long > MAX_GRID_LONG_SIDE {
            (0..mw)
                .map(|i| between((i as f64 + 0.5) * w as f64 / mw as f64, w))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            source,
            w,
            h,
            mw,
            mh,
            columns,
        }
    }

    /// Row `j` of the grid; `pixels` is room for two rows of the frame.
    fn row(&self, j: usize, pixels: &mut Vec<[f32; 4]>, row: &mut [f64]) {
        if self.columns.is_empty() {
            return self.source.luminance(j, self.w, row);
        }
        let w = self.w;
        let (ya, yb, ty) = between((j as f64 + 0.5) * self.h as f64 / self.mh as f64, self.h);
        pixels.resize(2 * w, [0.0; 4]);
        let (above, below) = pixels.split_at_mut(w);
        self.source.row(ya, w, above);
        self.source.row(yb, w, below);
        for (to, &(xa, xb, tx)) in row.iter_mut().zip(&self.columns) {
            let v = [0, 1, 2].map(|c| {
                let top = above[xa][c] as f64 * (1.0 - tx) + above[xb][c] as f64 * tx;
                let bot = below[xa][c] as f64 * (1.0 - tx) + below[xb][c] as f64 * tx;
                top * (1.0 - ty) + bot * ty
            });
            *to = luminance(v);
        }
    }
}

// ---------------------------------------------------------------------------
// PIL-style triangle resampling (Image.resize with BILINEAR)

/// The inputs of one axis: output `o` is the sum of `weights[at..at + n]`
/// times the inputs from `first` on, `(first, at, n)` being `outputs[o]`.
struct Taps {
    outputs: Vec<(usize, usize, usize)>,
    weights: Vec<f64>,
}

/// The triangle filter's weights, normalized to sum to 1 over the clipped
/// window; on an axis whose size does not change they collapse to one
/// identity tap.
fn axis_weights(in_n: usize, out_n: usize) -> Taps {
    let scale = in_n as f64 / out_n as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale;
    let mut taps = Taps {
        outputs: Vec::with_capacity(out_n),
        weights: Vec::new(),
    };
    for o in 0..out_n {
        let center = (o as f64 + 0.5) * scale;
        let lo = (center - support - 0.5).ceil() as i64;
        let hi = (center + support - 0.5).floor() as i64;
        let at = taps.weights.len();
        let mut first = 0;
        let mut sum = 0.0f64;
        for i in lo.max(0)..=hi.min(in_n as i64 - 1) {
            let wgt = 1.0 - ((i as f64 + 0.5 - center) / filter_scale).abs();
            if wgt > 0.0 {
                if taps.weights.len() == at {
                    first = i as usize;
                }
                taps.weights.push(wgt);
                sum += wgt;
            }
        }
        if sum > 0.0 {
            for e in &mut taps.weights[at..] {
                *e /= sum;
            }
        }
        taps.outputs.push((first, at, taps.weights.len() - at));
    }
    taps
}

/// Input rows that are filtered along x at once.
const LANES: usize = 4;

/// The grid resampled to `out_w` x `out_h`: along x, then along y, as PIL
/// does. Every block of output rows streams over the input rows it needs.
fn resample(grid: &Grid, out_w: usize, out_h: usize, workers: usize) -> Vec<f64> {
    let (wx, wy) = (axis_weights(grid.mw, out_w), axis_weights(grid.mh, out_h));
    let mut out = vec![0.0f64; out_w * out_h];
    let block = out_h.div_ceil(2 * workers).max(8);
    par_rows(&mut out, out_w, block, workers, |y0, rows| {
        let wanted = &wy.outputs[y0..y0 + rows.len() / out_w];
        let first = wanted.iter().map(|t| t.0).min().unwrap_or(0);
        let end = wanted.iter().map(|t| t.0 + t.2).max().unwrap_or(0);
        let mut pixels = Vec::new();
        let mut lines = vec![0.0f64; LANES * grid.mw];
        let mut across = vec![[0.0f64; LANES]; grid.mw];
        let mut narrow = vec![0.0f64; LANES * out_w];
        for i0 in (first..end).step_by(LANES) {
            let count = LANES.min(end - i0);
            for (i, line) in lines.chunks_exact_mut(grid.mw).enumerate().take(count) {
                grid.row(i0 + i, &mut pixels, line);
            }
            kernels::narrow(&lines, &mut across, &wx, &mut narrow);
            for (o, row) in wanted.iter().zip(rows.chunks_exact_mut(out_w)) {
                for i in o.0.max(i0)..(o.0 + o.2).min(i0 + count) {
                    let line = &narrow[(i - i0) * out_w..][..out_w];
                    kernels::add_scaled(row, line, wy.weights[o.1 + i - o.0]);
                }
            }
        }
    });
    out
}

// ---------------------------------------------------------------------------
// The stippling core (internal resolution)

/// Internal buffer size: the frame's aspect ratio at
/// [`BUFFER_LONG_SIDE`] on the long side.
fn buffer_size(w: usize, h: usize) -> (usize, usize) {
    let scale = BUFFER_LONG_SIDE as f64 / w.max(h) as f64;
    let iw = ((w as f64 * scale).round() as usize).max(2);
    let ih = ((h as f64 * scale).round() as usize).max(2);
    (iw, ih)
}

/// Separable Gaussian blur of a single-channel image, scipy's
/// kernel (radius `4 * sigma`, rounded) and `reflect` boundary.
fn gaussian_blur(src: &[f64], iw: usize, sigma: f64, workers: usize) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as usize;
    let mut kernel: Vec<f64> = (0..=2 * radius)
        .map(|i| {
            let d = i as f64 - radius as f64;
            ae_detmath::exp(-0.5 * d * d / (sigma * sigma))
        })
        .collect();
    let sum: f64 = kernel.iter().sum();
    for v in &mut kernel {
        *v /= sum;
    }
    let ih = src.len() / iw;
    let reflect = |i: usize, n: usize| reflect_index(i as isize - radius as isize, n);
    let block = ih.div_ceil(workers).max(16);
    let mut tmp = vec![0.0f64; src.len()];
    par_rows(&mut tmp, iw, block, workers, |y0, rows| {
        let mut line = vec![0.0f64; iw + 2 * radius];
        for (y, row) in rows.chunks_exact_mut(iw).enumerate() {
            let from = &src[(y0 + y) * iw..][..iw];
            line[radius..radius + iw].copy_from_slice(from);
            for i in 0..radius {
                line[i] = from[reflect(i, iw)];
                line[radius + iw + i] = from[reflect(radius + iw + i, iw)];
            }
            for (k, &weight) in kernel.iter().enumerate() {
                kernels::add_scaled(row, &line[k..k + iw], weight);
            }
        }
    });
    let mut out = vec![0.0f64; src.len()];
    par_rows(&mut out, iw, block, workers, |y0, rows| {
        for (y, row) in rows.chunks_exact_mut(iw).enumerate() {
            for (k, &weight) in kernel.iter().enumerate() {
                let from = reflect(y0 + y + k, ih) * iw;
                kernels::add_scaled(row, &tmp[from..from + iw], weight);
            }
        }
    });
    out
}

/// Raises every value to the power `y`.
fn power(v: &mut [f64], y: f64, workers: usize) {
    let block = v.len().div_ceil(2 * workers).max(1024);
    par_rows(v, 1, block, workers, |_, v| ae_detmath::x4::pow_slice(v, y));
}

/// Sobel magnitude of the buffer luminance and its maximum. Normalized and
/// raised to [`EDGE_EXPONENT`] it is the prototype's edge field for
/// sampling. `None` for an all-flat luminance: a maximum at the
/// resampling's numerical-noise level (relative to the luminance scale)
/// counts as flat, so normalization never amplifies rounding noise into
/// fake edges.
fn edge_field(lum: &[f64], iw: usize, workers: usize) -> Option<(Vec<f64>, f64)> {
    let ih = lum.len() / iw;
    let mut mag = vec![0.0f64; iw * ih];
    let block = ih.div_ceil(workers).max(16);
    par_rows(&mut mag, iw, block, workers, |y0, rows| {
        // Three rows with a reflected pixel on both sides.
        let mut lines = [0; 3].map(|_| vec![0.0f64; iw + 2]);
        for (y, row) in rows.chunks_exact_mut(iw).enumerate() {
            for (dy, line) in lines.iter_mut().enumerate() {
                let from = reflect_index((y0 + y + dy) as isize - 1, ih) * iw;
                let from = &lum[from..from + iw];
                line[1..=iw].copy_from_slice(from);
                (line[0], line[iw + 1]) = (from[0], from[iw - 1]);
            }
            kernels::sobel(&lines, row);
        }
    });
    let max = kernels::largest(&mag);
    (max > 1e-9 * (1.0 + kernels::largest(lum))).then_some((mag, max))
}

/// Steps of a [`Field`]'s table.
const STEPS: usize = 4096;

/// The probability of accepting a sample at each pixel:
/// `(base + span * v^exponent) / max`, `v` being `values / scale` clipped to
/// 0..1. Few samples need the power itself: a table tells between which
/// limits it is.
struct Field<'a> {
    values: &'a [f64],
    scale: f64,
    exponent: f64,
    base: f64,
    span: f64,
    max: f64,
    /// Limits of the probability for `v * STEPS` of `i..i + 1`.
    limits: Vec<[f64; 2]>,
}

impl<'a> Field<'a> {
    /// The field with a probability of 1 where the value is the largest one,
    /// `top`, if `base` is not 0. With `scale == top` it is so anyway.
    fn new(values: &'a [f64], [scale, top]: [f64; 2], exponent: f64, base: f64) -> Self {
        let mut field = Self {
            values,
            scale,
            exponent,
            base,
            span: 1.0 - base,
            max: 1.0,
            limits: Vec::new(),
        };
        if base > 0.0 {
            // The power's rounding may favour a value just below the largest.
            let mut last = f64::NAN;
            let mut max = 0.0f64;
            for &v in values.iter().filter(|&&v| v >= top * (1.0 - 1e-12)) {
                if v != last {
                    last = v;
                    max = max.max(field.at(v));
                }
            }
            field.max = max;
        }
        let mut steps: Vec<f64> = (0..=STEPS).map(|i| i as f64 / STEPS as f64).collect();
        ae_detmath::x4::pow_slice(&mut steps, exponent);
        let limit = |i: usize| (base + field.span * steps[i.min(STEPS)]) / field.max;
        // The slack covers all rounding.
        field.limits = (0..=STEPS)
            .map(|i| [limit(i) * (1.0 - 1e-12), limit(i + 1) * (1.0 + 1e-12)])
            .collect();
        field
    }

    /// The probability for one of the values.
    fn at(&self, value: f64) -> f64 {
        let v = (value / self.scale).clamp(0.0, 1.0);
        (self.base + self.span * ae_detmath::pow(v, self.exponent)) / self.max
    }

    /// About the mean probability.
    fn mean(&self) -> f64 {
        let some = self.values.iter().step_by(61);
        let count = some.len() as f64;
        let sum: f64 = some
            .map(|v| self.limits[((v / self.scale).clamp(0.0, 1.0) * STEPS as f64) as usize][1])
            .sum();
        sum / count
    }
}

/// What the state of a SplitMix64 stream grows by.
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// A SplitMix64 stream that can be entered anywhere.
#[derive(Clone, Copy)]
struct Stream {
    state: u64,
}

impl Stream {
    /// The stream `n` numbers further on.
    fn ahead(self, n: usize) -> Self {
        Self {
            state: self.state.wrapping_add((n as u64).wrapping_mul(GOLDEN)),
        }
    }
    fn numbers(self) -> SplitMix64 {
        SplitMix64::new(self.state)
    }
}

/// Candidates tested per work item.
const CANDIDATES: usize = 1 << 14;

/// Rejection-sample `n` points (buffer "cover" coordinates: pixel
/// `(x, y)` covers `[x, x+1) x [y, y+1)`) with acceptance
/// probability `field` at the candidate's pixel. `field` must have a
/// maximum of 1 for the sampling to terminate quickly; after an unreachable-in-practice candidate cap the remaining
/// points fall back to plain uniform samples, so the count is
/// always honoured. Every candidate takes three numbers of the stream, so
/// they can be tested in any order.
fn rejection_sample(
    rng: &mut Stream,
    n: usize,
    field: &Field,
    iw: usize,
    workers: usize,
) -> Vec<[f64; 2]> {
    let ih = field.values.len() / iw;
    let cap = n.saturating_mul(4096).saturating_add(1024);
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(n);
    let mut drawn = 0usize;
    while pts.len() < n && drawn < cap {
        // As many candidates as it probably takes.
        let missing = (n - pts.len()) as f64;
        let rate = if pts.is_empty() {
            field.mean()
        } else {
            pts.len() as f64 / drawn as f64
        };
        let guess = missing / rate.max(1.0 / 4096.0) * 1.05 + 256.0;
        let count = (guess as usize).min(cap - drawn);
        let start = rng.ahead(3 * drawn);
        let found = par_map(count.div_ceil(CANDIDATES), workers, |i| {
            let from = i * CANDIDATES;
            let count = CANDIDATES.min(count - from);
            let mut found = Vec::new();
            kernels::accept(start.ahead(3 * from), count, field, iw, ih, &mut found);
            found
        });
        let mut used = count;
        'all: for (i, part) in found.into_iter().enumerate() {
            for (at, p) in part {
                pts.push(p);
                if pts.len() == n {
                    used = i * CANDIDATES + at as usize + 1;
                    break 'all;
                }
            }
        }
        drawn += used;
    }
    *rng = rng.ahead(3 * drawn);
    let missing = n - pts.len();
    let mut rest = rng.numbers();
    for _ in 0..missing {
        pts.push([rest.next_f64() * iw as f64, rest.next_f64() * ih as f64]);
    }
    *rng = rng.ahead(2 * missing);
    pts
}

/// Fixed-point unit of the dots' positions in the searches that only narrow
/// the choice down.
const FIXED: f64 = (1 << 20) as f64;

/// Values behind the end of the dots' arrays.
const PADDING: usize = 8;

/// The dots sorted into square buckets, row by row. The place of a dot in
/// this order is its rank.
struct Dots {
    /// The dots in the order of the last round, and the numbers they were
    /// sampled with, which decide ties.
    points: Vec<[f64; 2]>,
    ids: Vec<u32>,
    /// Where the dot of a rank is in `points`.
    order: Vec<u32>,
    /// The positions by rank, in units of 1 / [`FIXED`], rounded.
    fixed: [Vec<i32>; 2],
    /// The first rank of every bucket, and the number of dots.
    start: Vec<u32>,
    grid: Buckets,
    spread: Spread,
}

/// Side of the cells in which [`Spread`] counts the dots.
const CELL: usize = 16;

/// How far around a dot its distance to the pixels is worth comparing: the
/// nearest dot of nearly every pixel is this near. Depends on how many dots
/// there are around, per [`CELL`].
struct Spread {
    cw: usize,
    ch: usize,
    size: [usize; 2],
    count: Vec<u32>,
    /// The distance for the dots of a cell, at most [`CELL`]; 0 where the dots
    /// are too few for this. A multiple of a half, so that the same number of
    /// pixels is in reach of each.
    radius: Vec<f32>,
    /// If a pixel of the cell has a dot this near, then all dots that are
    /// nearer have the pixel within their radius.
    limit: Vec<f32>,
}

impl Spread {
    fn new(iw: usize, ih: usize) -> Self {
        let (cw, ch) = (iw.div_ceil(CELL), ih.div_ceil(CELL));
        Self {
            cw,
            ch,
            size: [iw, ih],
            count: vec![0; cw * ch],
            radius: vec![0.0; cw * ch],
            limit: vec![0.0; cw * ch],
        }
    }

    /// The cell of a position in units of 1 / [`FIXED`].
    #[inline(always)]
    fn cell(&self, x: i32, y: i32) -> usize {
        let at = |v: i32, n: usize| (v as usize / (CELL << 20)).min(n - 1);
        at(y, self.ch) * self.cw + at(x, self.cw)
    }

    /// Fills the cells with `f` of the cells around each.
    fn around(&self, mut f: impl FnMut(usize, Range<usize>, Range<usize>)) {
        let near = |i: usize, n: usize| i.saturating_sub(1)..(i + 2).min(n);
        for y in 0..self.ch {
            for x in 0..self.cw {
                f(y * self.cw + x, near(x, self.cw), near(y, self.ch));
            }
        }
    }

    /// The radii for the dots at the `fixed` positions.
    fn update(&mut self, [x, y]: [&[i32]; 2]) {
        self.count.fill(0);
        for (&x, &y) in x.iter().zip(y) {
            let cell = self.cell(x, y);
            self.count[cell] += 1;
        }
        // Several times the distance between the dots.
        let mut wanted = vec![0.0f32; self.count.len()];
        self.around(|at, xs, ys| {
            let dots: u32 = ys
                .clone()
                .flat_map(|y| &self.count[y * self.cw..][xs.clone()])
                .sum();
            let side = |r: Range<usize>, n: usize| (r.end * CELL).min(n) - r.start * CELL;
            let area = side(xs, self.size[0]) * side(ys, self.size[1]);
            let radius = SPREAD * (area as f32 / dots.max(1) as f32).sqrt();
            if radius <= 1.25 * CELL as f32 {
                wanted[at] = radius.min(CELL as f32);
            }
        });
        let cells = |at: &[f32], xs: Range<usize>, ys: Range<usize>, f: fn(f32, f32) -> f32| {
            let rows = ys.flat_map(|y| &at[y * self.cw..][xs.clone()]);
            rows.copied().reduce(f).unwrap_or(0.0)
        };
        let mut radius = std::mem::take(&mut self.radius);
        self.around(|at, xs, ys| {
            radius[at] = if self.count[at] == 0 {
                CELL as f32
            } else {
                let radius = cells(&wanted, xs, ys, f32::max).min(1.5 * wanted[at]);
                (2.0 * radius).ceil() * 0.5
            };
        });
        let mut limit = std::mem::take(&mut self.limit);
        self.around(|at, xs, ys| limit[at] = cells(&radius, xs, ys, f32::min));
        (self.radius, self.limit) = (radius, limit);
    }
}

/// The buckets' side, and their number per row and column.
#[derive(Clone, Copy)]
struct Buckets {
    cell: f64,
    bw: usize,
    bh: usize,
}

impl Buckets {
    fn new(n: usize, iw: usize, ih: usize) -> Self {
        let cell = (BUCKET * (iw * ih) as f64 / n as f64)
            .sqrt()
            .clamp(2.0, 64.0);
        Self {
            cell,
            bw: (iw as f64 / cell).ceil() as usize,
            bh: (ih as f64 / cell).ceil() as usize,
        }
    }

    fn at(&self, x: f64, y: f64) -> (usize, usize) {
        (
            ((x / self.cell) as usize).min(self.bw - 1),
            ((y / self.cell) as usize).min(self.bh - 1),
        )
    }

    fn index(&self, p: [f64; 2]) -> u32 {
        let (bx, by) = self.at(p[0], p[1]);
        (by * self.bw + bx) as u32
    }
}

impl Dots {
    fn new(points: Vec<[f64; 2]>, iw: usize, ih: usize) -> Self {
        let n = points.len();
        let grid = Buckets::new(n, iw, ih);
        let mut dots = Self {
            points,
            ids: (0..n as u32).collect(),
            order: vec![0; n],
            fixed: [0, 1].map(|_| vec![0; n + PADDING]),
            start: vec![0; grid.bw * grid.bh + 1],
            grid,
            spread: Spread::new(iw, ih),
        };
        let buckets: Vec<u32> = dots.points.iter().map(|p| grid.index(*p)).collect();
        dots.sort(&buckets);
        dots
    }

    /// Sorts the dots, which are in the given buckets.
    fn sort(&mut self, buckets: &[u32]) {
        self.start.fill(0);
        for &b in buckets {
            self.start[b as usize] += 1;
        }
        let mut sum = 0;
        for s in &mut self.start {
            sum += *s;
            *s = sum;
        }
        for (i, (&b, p)) in buckets.iter().zip(&self.points).enumerate().rev() {
            let to = &mut self.start[b as usize];
            *to -= 1;
            let to = *to as usize;
            self.order[to] = i as u32;
            for (fixed, v) in self.fixed.iter_mut().zip(p) {
                fixed[to] = (v * FIXED + 0.5) as i32;
            }
        }
        let n = self.points.len();
        let [x, y] = &self.fixed;
        self.spread.update([&x[..n], &y[..n]]);
    }

    /// Position and number of the dot of a rank.
    #[inline(always)]
    fn dot(&self, rank: usize) -> ([f64; 2], u32) {
        let i = self.order[rank] as usize;
        (self.points[i], self.ids[i])
    }
}

/// Dots per bucket, on average.
const BUCKET: f64 = 1.0;

/// [`Spread`]'s radii in units of the distance between the dots.
const SPREAD: f32 = 1.15;

/// Rows of pixels whose dots are searched as one work item.
const STRIP: usize = 3 * BLOCK;

/// Columns and rows of the blocks whose pixels share a list of candidates.
const BLOCK_W: usize = 16;
const BLOCK: usize = 8;

/// Lloyd relaxation: `iterations` rounds of assigning every buffer
/// pixel to its exact nearest dot (ties to the dot sampled first) and
/// moving each dot to the centroid of its pixels, weighted by `weights`.
/// Dots whose cell is empty keep their position (the prototype's rule).
/// Gives the dots in another order.
fn lloyd_relax(
    points: Vec<[f64; 2]>,
    weights: &[f64],
    iw: usize,
    iterations: usize,
    workers: usize,
) -> Vec<[f64; 2]> {
    let n = points.len();
    if n == 0 {
        return points;
    }
    let ih = weights.len() / iw;
    let stride = iw.div_ceil(BLOCK_W) * BLOCK_W;
    let mut dots = Dots::new(points, iw, ih);
    let grid = dots.grid;
    // The dots by rank with their centroids, and their new buckets.
    let mut moved = vec![([0.0f64; 2], 0u32, 0u32); n];
    let mut buckets = vec![0u32; n];
    let mut owner = vec![0u32; stride * ih];
    // The ranks that may own pixels of a row of blocks.
    let reach: Vec<[AtomicU32; 2]> = (0..ih.div_ceil(BLOCK))
        .map(|_| Default::default())
        .collect();
    let at = columns(iw);
    for round in 0..iterations {
        if round > 0 {
            for (i, &(p, id, b)) in moved.iter().enumerate() {
                (dots.points[i], dots.ids[i], buckets[i]) = (p, id, b);
            }
            dots.sort(&buckets);
        }
        let dots = &dots;
        par_rows(&mut owner, stride, STRIP, workers, |y0, rows| {
            let mut scratch = SCRATCH.take();
            kernels::assign(dots, y0, stride, &mut scratch, rows);
            SCRATCH.set(scratch);
            for (rows, reach) in rows.chunks(BLOCK * stride).zip(&reach[y0 / BLOCK..]) {
                let ranks = kernels::extent(rows);
                reach[0].store(ranks.start, Ordering::Relaxed);
                reach[1].store(ranks.end, Ordering::Relaxed);
            }
        });
        // A cell's sums run in raster order. Every worker sums the cells of
        // its own share of the dots, over all rows that may have some of
        // their pixels; what it sums for the others is left unused.
        let share = n.div_ceil(workers).max(256);
        par_rows(&mut moved, 1, share, workers, |from, moved| {
            let to = from + moved.len();
            let mut first = from;
            let mut end = to;
            let blocks: Vec<usize> = (0..reach.len())
                .filter(|&b| {
                    let [a, b] = [0, 1].map(|i| reach[b][i].load(Ordering::Relaxed) as usize);
                    let used = a < to && b > from;
                    if used {
                        (first, end) = (first.min(a), end.max(b));
                    }
                    used
                })
                .collect();
            let mut scratch = SCRATCH.take();
            let sums = &mut scratch.sums;
            sums.clear();
            sums.resize(end - first, [0.0; 4]);
            for b in blocks {
                for y in b * BLOCK..((b + 1) * BLOCK).min(ih) {
                    let owner = &owner[y * stride..][..iw];
                    kernels::moments(owner, &weights[y * iw..][..iw], &at, y, first, sums);
                }
            }
            for (i, to) in moved.iter_mut().enumerate() {
                let (mut p, id) = dots.dot(from + i);
                let [mass, sx, sy, _] = sums[from + i - first];
                if mass > 1e-9 {
                    p = [
                        (sx / mass).clamp(0.5, iw as f64 - 0.5),
                        (sy / mass).clamp(0.5, ih as f64 - 0.5),
                    ];
                }
                *to = (p, id, grid.index(p));
            }
            SCRATCH.set(scratch);
        });
    }
    moved.into_iter().map(|m| m.0).collect()
}

/// 1 and the x of every column's pixel centres, for [`kernels::moments`].
fn columns(iw: usize) -> Vec<[f64; 4]> {
    (0..iw).map(|x| [1.0, x as f64 + 0.5, 0.0, 0.0]).collect()
}

/// Memory of a thread's kernels, kept between their calls.
#[derive(Default)]
struct Scratch {
    /// For the lists of dots of a block and a tile.
    near: Vec<f32>,
    /// For the distances of the nearest and the second dots of a strip.
    best: Vec<u32>,
    sums: Vec<[f64; 4]>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// The whole point computation: relaxed main dots and fixed edge
/// dots, in buffer coordinates. `dark` is the blurred darkness
/// field, `lum` the buffer luminance.
fn stipple_points(
    workers: usize,
    s: &Settings,
    dark: &[f64],
    lum: &[f64],
    iw: usize,
) -> [Vec<[f64; 2]>; 2] {
    let mut rng = Stream { state: FIXED_SEED };
    let mut main = Vec::new();
    if s.points > 0 {
        // Normalized by its maximum (the prototype's `dens /= dens.max()`).
        let top = kernels::largest(dark);
        let density = Field::new(dark, [1.0, top], DENSITY_EXPONENT, DENSITY_FLOOR);
        let dots = rejection_sample(&mut rng, s.points as usize, &density, iw, workers);
        let weights: Vec<f64> = dark.iter().map(|&d| d + LLOYD_WEIGHT_FLOOR).collect();
        main = lloyd_relax(dots, &weights, iw, LLOYD_ITERATIONS, workers);
    }
    // Edge dots are sampled after the main ones (the prototype's order). A
    // flat image has no edges and gets none.
    let mut edge = Vec::new();
    if s.edge_points > 0 {
        if let Some((edges, max)) = edge_field(lum, iw, workers) {
            let field = Field::new(&edges, [max, max], EDGE_EXPONENT, 0.0);
            edge = rejection_sample(&mut rng, s.edge_points as usize, &field, iw, workers);
        }
    }
    [main, edge]
}

/// A disc in frame coordinates.
#[derive(Clone, Copy)]
struct Disc {
    x: f64,
    y: f64,
    r: f64,
}

impl Disc {
    /// The first and the last row of a frame `h` high that it can cover.
    #[inline(always)]
    fn rows(&self, h: usize) -> (i64, i64) {
        (
            ((self.y - self.r - 0.5).ceil() as i64).max(0),
            ((self.y + self.r - 0.5).floor() as i64).min(h as i64 - 1),
        )
    }

    /// The first and the last column of a frame `w` wide that it can cover.
    #[inline(always)]
    fn columns(&self, w: usize) -> (i64, i64) {
        (
            ((self.x - self.r - 0.5).ceil() as i64).max(0),
            ((self.x + self.r - 0.5).floor() as i64).min(w as i64 - 1),
        )
    }
}

/// Rows of the frame that are drawn as one work item.
const BAND: usize = 32;

/// The pixels of the `w` x `h` frame that the discs cover are 1 in the
/// result. All discs have the same ink, so their order does not matter.
fn draw_discs(discs: &[Disc], w: usize, h: usize, workers: usize) -> Vec<u8> {
    let mut ink = vec![0u8; w * h];
    let mut bands: Vec<Vec<Disc>> = vec![Vec::new(); h.div_ceil(BAND)];
    for d in discs {
        let (y0, y1) = d.rows(h);
        if d.r > 0.0 && y0 <= y1 {
            for band in &mut bands[y0 as usize / BAND..=y1 as usize / BAND] {
                band.push(*d);
            }
        }
    }
    par_rows(&mut ink, w, BAND, workers, |first, ink| {
        kernels::draw_discs(&bands[first / BAND], first, w, h, ink);
    });
    ink
}

/// `v.fill(1)` for short slices.
#[inline(always)]
fn fill_ones(v: &mut [u8]) {
    let n = v.len();
    if n >= 8 {
        for c in v.chunks_exact_mut(8) {
            c.copy_from_slice(&[1; 8]);
        }
        v[n - 8..].copy_from_slice(&[1; 8]);
    } else if n >= 4 {
        v[..4].copy_from_slice(&[1; 4]);
        v[n - 4..].copy_from_slice(&[1; 4]);
    } else {
        for v in v {
            *v = 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Render

/// The stippled frame, waiting for the frame's alpha and, with Mix, for its
/// colours.
pub struct Drawing {
    w: usize,
    /// 1 where a disc covers the pixel. Empty if Mix is 0: then the frame
    /// stays as it is.
    ink: Vec<u8>,
    mix: f32,
}

/// The grey of the paper and of the ink.
const GREYS: [f32; 2] = [1.0, (1.0 - INK) as f32];

/// Stipples the `w` x `h` frame `source`.
pub fn draw(settings: Settings, source: Source, w: usize, h: usize, workers: usize) -> Drawing {
    let s = settings.sanitized();
    let workers = workers.max(1);
    let mut drawing = Drawing {
        w,
        ink: Vec::new(),
        mix: s.mix / 100.0,
    };
    // Mix at 0% is the identity, exactly.
    if w == 0 || h == 0 || s.mix <= 0.0 {
        return drawing;
    }
    let (iw, ih) = buffer_size(w, h);
    // The luminance, resampled to the internal resolution with the
    // triangle kernel (the prototype's path: resize, then darkness
    // from the resized luminance).
    let lum = resample(&Grid::new(source, w, h), iw, ih, workers);
    // Darkness, blurred at the prototype's sigma (scaled from the
    // reference size to the buffer's long side).
    let dark_raw: Vec<f64> = lum.iter().map(|&l| (1.0 - l).clamp(0.0, 1.0)).collect();
    let sigma = DARKNESS_BLUR_SIGMA_REF * BUFFER_LONG_SIDE as f64 / REF_LONG_SIDE;
    let dark = gaussian_blur(&dark_raw, iw, sigma, workers);
    let [main, edge] = stipple_points(workers, &s, &dark, &lum, iw);

    // Disc centres map buffer cover coordinates onto frame cover
    // coordinates; radii are the prototype's at [`REF_LONG_SIDE`], scaled by
    // `Dot Size` and the frame's long side over the reference.
    let scale_r = w.max(h) as f64 / REF_LONG_SIDE * s.dot_size as f64;
    let darkness = |p: &[f64; 2]| sample_gray_rect(&dark, iw, ih, p[0], p[1]).clamp(0.0, 1.0);
    let mut dark_main: Vec<f64> = main.iter().map(darkness).collect();
    power(&mut dark_main, s.contrast as f64, workers);
    let mut discs = Vec::with_capacity(main.len() + edge.len());
    let mut add = |p: &[f64; 2], r: f64| {
        discs.push(Disc {
            x: p[0] / iw as f64 * w as f64,
            y: p[1] / ih as f64 * h as f64,
            r,
        })
    };
    for (p, d) in main.iter().zip(dark_main) {
        add(
            p,
            (RADIUS_BASE + RADIUS_SPAN * d + DISC_INFLATION) * scale_r,
        );
    }
    for p in &edge {
        let d = darkness(p);
        add(
            p,
            (EDGE_RADIUS_BASE + EDGE_RADIUS_SPAN * d + DISC_INFLATION) * scale_r,
        );
    }
    drawing.ink = draw_discs(&discs, w, h, workers);
    drawing
}

impl Drawing {
    /// Turns row `y` of the frame into row `y` of the result: the stippled
    /// grey, blended from the original by Mix.
    pub fn paint_row(&self, y: usize, row: &mut [[f32; 4]]) {
        for p in row.iter_mut() {
            *p = clean(*p);
        }
        if self.ink.is_empty() {
            return;
        }
        let m = self.mix;
        for (p, &ink) in row.iter_mut().zip(&self.ink[y * self.w..]) {
            let grey = GREYS[ink as usize];
            for c in &mut p[..3] {
                *c = grey * m + *c * (1.0 - m);
            }
        }
    }

    /// [`Drawing::paint_row`] of premultiplied BGRA8 pixels.
    pub fn paint_row_bgra8(&self, y: usize, row: &mut [u8]) {
        let ink = self.ink.get(y * self.w..).unwrap_or(&[]);
        let done = kernels::paint_row_bgra8(ink, self.mix, row);
        for (x, px) in row.chunks_exact_mut(4).enumerate().skip(done) {
            let mut p = [from_bgra8([px[0], px[1], px[2], px[3]])];
            if let Some(&ink) = ink.get(x) {
                let m = self.mix;
                let grey = GREYS[ink as usize];
                for c in &mut p[0][..3] {
                    *c = grey * m + *c * (1.0 - m);
                }
            }
            px.copy_from_slice(&to_bgra8(p[0]));
        }
    }
}

/// Workers for a `w` x `h` frame.
pub fn default_workers(w: usize, h: usize) -> usize {
    workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS)
}

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    render_with_workers(settings, input, default_workers(input.width, input.height))
}

/// `region` of the result. The dot layout depends on the whole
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

/// [`render`] with up to `workers` threads, whose number changes nothing.
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    let drawing = draw(settings, Source::Pixels(&input.pixels), w, h, workers);
    let mut pixels = input.pixels.clone();
    par_rows(
        &mut pixels,
        w,
        h.div_ceil(workers.max(1)),
        workers,
        |y0, rows| {
            for (y, row) in rows.chunks_exact_mut(w).enumerate() {
                drawing.paint_row(y0 + y, row);
            }
        },
    );
    Image::new(w, h, pixels)
}

/// The hot loops, designed in `blood/effects/29_stippling/stippling.blood`.
/// Each has a plain version, which defines the result, and one for AVX2 with
/// the same bits.
mod kernels {
    use super::*;

    macro_rules! on_avx2 {
        ($call:expr) => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                #[allow(unused_unsafe)]
                // SAFETY: AVX2 is present.
                return unsafe { $call };
            }
        };
    }

    /// Luminance of a row of premultiplied BGRA8 pixels.
    pub fn luminance_bgra8(bytes: &[u8], row: &mut [f64]) {
        assert_eq!(bytes.len(), 4 * row.len());
        on_avx2!(avx2::luminance_bgra8(bytes, row));
        plain::luminance_bgra8(bytes, row)
    }

    /// Resamples [`LANES`] rows, one after the other in `lines`, along x into
    /// `narrow`. `across` is room for the rows side by side.
    pub fn narrow(lines: &[f64], across: &mut [[f64; LANES]], taps: &Taps, narrow: &mut [f64]) {
        assert_eq!(lines.len(), LANES * across.len());
        assert_eq!(narrow.len(), LANES * taps.outputs.len());
        on_avx2!(avx2::narrow(lines, across, taps, narrow));
        plain::narrow(lines, across, taps, narrow)
    }

    /// `row[x] += line[x] * weight`.
    pub fn add_scaled(row: &mut [f64], line: &[f64], weight: f64) {
        on_avx2!(avx2::add_scaled(row, line, weight));
        plain::add_scaled(row, line, weight)
    }

    /// Sobel magnitude of the middle one of three rows, which have a pixel
    /// more on both sides.
    pub fn sobel(lines: &[Vec<f64>; 3], row: &mut [f64]) {
        on_avx2!(avx2::sobel(lines, row));
        plain::sobel(lines, row)
    }

    /// The largest magnitude, at least 0.
    pub fn largest(v: &[f64]) -> f64 {
        on_avx2!(avx2::largest(v));
        plain::largest(v)
    }

    /// Tests `count` candidates of a rejection sampling, adds the number and
    /// the position of the accepted ones to `found`.
    pub fn accept(
        stream: Stream,
        count: usize,
        field: &Field,
        iw: usize,
        ih: usize,
        found: &mut Vec<(u32, [f64; 2])>,
    ) {
        assert!(iw > 0 && ih > 0 && field.values.len() == iw * ih);
        assert_eq!(field.limits.len(), STEPS + 1);
        on_avx2!(avx2::accept(stream, count, field, iw, ih, found));
        plain::accept(stream, 0..count, field, iw, ih, found)
    }

    /// The ranks of the nearest dots of the pixel rows from `y0` on, a
    /// multiple of [`BLOCK`]; there are at most [`STRIP`]. `stride` is a
    /// multiple of [`BLOCK_W`].
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    pub fn assign(dots: &Dots, y0: usize, stride: usize, scratch: &mut Scratch, owner: &mut [u32]) {
        assert!(stride % BLOCK_W == 0 && owner.len() % stride == 0);
        assert!(y0 % BLOCK == 0 && owner.len() <= STRIP * stride && !dots.points.is_empty());
        on_avx2!(avx2::assign(dots, y0, stride, scratch, owner));
        plain::assign(dots, y0, stride, owner)
    }

    /// The least range that has all the ranks.
    pub fn extent(ranks: &[u32]) -> Range<u32> {
        on_avx2!(avx2::extent(ranks));
        plain::extent(ranks)
    }

    /// Adds the pixels of row `y` to the sums `[weight, weight * x,
    /// weight * y, 0]` of their owners, whose ranks start at `first`. `at` is
    /// [`columns`].
    pub fn moments(
        owner: &[u32],
        weights: &[f64],
        at: &[[f64; 4]],
        y: usize,
        first: usize,
        sums: &mut [[f64; 4]],
    ) {
        assert_eq!(owner.len(), weights.len());
        on_avx2!(avx2::moments(owner, weights, at, y, first, sums));
        plain::moments(owner, weights, at, y, first, sums)
    }

    /// Sets the pixels of `ink`, rows of the `w` x `h` frame from `first` on,
    /// whose centres are in one of the discs.
    pub fn draw_discs(discs: &[Disc], first: usize, w: usize, h: usize, ink: &mut [u8]) {
        on_avx2!(avx2::draw_discs(discs, first, w, h, ink));
        plain::draw_discs(discs, first, w, h, ink)
    }

    /// [`Drawing::paint_row_bgra8`], `ink` being empty if there is none.
    /// Returns how many pixels are done.
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    pub fn paint_row_bgra8(ink: &[u8], mix: f32, row: &mut [u8]) -> usize {
        on_avx2!(avx2::paint_row_bgra8(ink, mix, row));
        0
    }

    pub mod plain {
        use super::*;

        pub fn luminance_bgra8(bytes: &[u8], row: &mut [f64]) {
            for (to, p) in row.iter_mut().zip(bytes.chunks_exact(4)) {
                let p = from_bgra8([p[0], p[1], p[2], p[3]]);
                *to = luminance([p[0] as f64, p[1] as f64, p[2] as f64]);
            }
        }

        pub fn narrow(lines: &[f64], across: &mut [[f64; LANES]], taps: &Taps, narrow: &mut [f64]) {
            let (n, out_n) = (across.len(), taps.outputs.len());
            for (x, v) in across.iter_mut().enumerate() {
                *v = std::array::from_fn(|i| lines[i * n + x]);
            }
            for (x, &(first, at, count)) in taps.outputs.iter().enumerate() {
                let mut acc = [0.0f64; LANES];
                for (v, w) in across[first..first + count].iter().zip(&taps.weights[at..]) {
                    for (a, v) in acc.iter_mut().zip(v) {
                        *a += w * v;
                    }
                }
                for (i, a) in acc.into_iter().enumerate() {
                    narrow[i * out_n + x] = a;
                }
            }
        }

        #[inline(always)]
        pub fn add_scaled(row: &mut [f64], line: &[f64], weight: f64) {
            for (to, v) in row.iter_mut().zip(line) {
                *to += weight * v;
            }
        }

        #[inline(always)]
        pub fn sobel(lines: &[Vec<f64>; 3], row: &mut [f64]) {
            let n = row.len();
            let [a, b, c] = [0, 1, 2].map(|i| &lines[i][..n + 2]);
            for x in 0..n {
                let gx = -a[x] + a[x + 2] - 2.0 * b[x] + 2.0 * b[x + 2] - c[x] + c[x + 2];
                let gy = -a[x] - 2.0 * a[x + 1] - a[x + 2] + c[x] + 2.0 * c[x + 1] + c[x + 2];
                row[x] = (gx * gx + gy * gy).sqrt();
            }
        }

        #[inline(always)]
        pub fn largest(v: &[f64]) -> f64 {
            let greater = |a: f64, b: f64| if b > a { b } else { a };
            let mut most = [0.0f64; 8];
            let mut parts = v.chunks_exact(8);
            for part in &mut parts {
                for (m, v) in most.iter_mut().zip(part) {
                    *m = greater(*m, v.abs());
                }
            }
            let rest = parts.remainder().iter().map(|v| v.abs());
            most.into_iter().chain(rest).fold(0.0, greater)
        }

        pub fn accept(
            stream: Stream,
            range: Range<usize>,
            field: &Field,
            iw: usize,
            ih: usize,
            found: &mut Vec<(u32, [f64; 2])>,
        ) {
            let mut rng = stream.ahead(3 * range.start).numbers();
            for i in range {
                let x = rng.next_f64() * iw as f64;
                let y = rng.next_f64() * ih as f64;
                let a = rng.next_f64();
                let px = (x as usize).min(iw - 1);
                let py = (y as usize).min(ih - 1);
                if a < field.at(field.values[py * iw + px]) {
                    found.push((i as u32, [x, y]));
                }
            }
        }

        /// Rings of buckets around a pixel expand until every unsearched
        /// bucket is provably farther than the best distance found.
        pub fn assign(dots: &Dots, y0: usize, stride: usize, owner: &mut [u32]) {
            for (y, row) in owner.chunks_exact_mut(stride).enumerate() {
                for (x, owner) in row.iter_mut().enumerate() {
                    *owner = nearest(dots, x as f64 + 0.5, (y0 + y) as f64 + 0.5);
                }
            }
        }

        #[inline(always)]
        pub fn extent(ranks: &[u32]) -> Range<u32> {
            let (mut low, mut high) = (u32::MAX, 0);
            for &rank in ranks {
                (low, high) = (low.min(rank), high.max(rank));
            }
            low..high + 1
        }

        /// A dot of the nearest ring of buckets that has any.
        pub fn some_near(dots: &Dots, qx: f64, qy: f64) -> usize {
            let Buckets { bw, bh, .. } = dots.grid;
            let (bx, by) = dots.grid.at(qx, qy);
            for ring in 0.. {
                let columns = bx.saturating_sub(ring)..(bx + ring + 1).min(bw);
                for j in by.saturating_sub(ring)..(by + ring + 1).min(bh) {
                    let row = &dots.start[j * bw..];
                    if row[columns.start] < row[columns.end] {
                        return row[columns.start] as usize;
                    }
                }
            }
            unreachable!("there is a dot")
        }

        fn nearest(dots: &Dots, qx: f64, qy: f64) -> u32 {
            let (bw, bh) = (dots.grid.bw as i64, dots.grid.bh as i64);
            let (bx, by) = dots.grid.at(qx, qy);
            let (bx, by) = (bx as i64, by as i64);
            let mut best = (f64::INFINITY, u32::MAX, 0);
            for ring in 0..=bw.max(bh) {
                for j in (by - ring).max(0)..=(by + ring).min(bh - 1) {
                    // Whole rows at the top and the bottom of the ring, else
                    // its two sides.
                    let step = if (j - by).abs() == ring { 1 } else { 2 * ring };
                    for i in (bx - ring..=bx + ring).step_by(step.max(1) as usize) {
                        if (0..bw).contains(&i) {
                            let b = (j * bw + i) as usize;
                            for rank in dots.start[b]..dots.start[b + 1] {
                                let ([x, y], id) = dots.dot(rank as usize);
                                let (dx, dy) = (x - qx, y - qy);
                                let d2 = dx * dx + dy * dy;
                                if d2 < best.0 || (d2 == best.0 && id < best.1) {
                                    best = (d2, id, rank);
                                }
                            }
                        }
                    }
                }
                if best.1 != u32::MAX && ring as f64 * dots.grid.cell > best.0.sqrt() {
                    break;
                }
            }
            best.2
        }

        pub fn draw_discs(discs: &[Disc], first: usize, w: usize, h: usize, ink: &mut [u8]) {
            for d in discs {
                draw_disc(d, first, w, h, ink);
            }
        }

        #[inline(always)]
        pub fn draw_disc(d: &Disc, first: usize, w: usize, h: usize, ink: &mut [u8]) {
            let (y0, y1) = d.rows(h);
            let (x0, x1) = d.columns(w);
            if x0 > x1 {
                return;
            }
            let r2 = d.r * d.r;
            let end = (first + ink.len() / w) as i64;
            for y in y0.max(first as i64)..=y1.min(end - 1) {
                let dy = y as f64 + 0.5 - d.y;
                let dy2 = dy * dy;
                let inside = |x: i64| {
                    let dx = x as f64 + 0.5 - d.x;
                    dx * dx + dy2 <= r2
                };
                // The test holds for one run of pixels; its ends are next to
                // where the circle's equation has them.
                let half = (r2 - dy2).max(0.0).sqrt();
                let mut a = ((d.x - half - 0.5).ceil() as i64).clamp(x0, x1 + 1);
                let mut b = ((d.x + half - 0.5).floor() as i64).clamp(x0 - 1, x1);
                while a > x0 && inside(a - 1) {
                    a -= 1;
                }
                while a <= x1 && a <= b + 1 && !inside(a) {
                    a += 1;
                }
                while b < x1 && inside(b + 1) {
                    b += 1;
                }
                while b >= a && !inside(b) {
                    b -= 1;
                }
                if a <= b {
                    let row = &mut ink[(y as usize - first) * w..][..w];
                    fill_ones(&mut row[a as usize..=b as usize]);
                }
            }
        }

        pub fn moments(
            owner: &[u32],
            weights: &[f64],
            at: &[[f64; 4]],
            y: usize,
            first: usize,
            sums: &mut [[f64; 4]],
        ) {
            for ((&rank, &w), at) in owner.iter().zip(weights).zip(at) {
                let to = &mut sums[rank as usize - first];
                to[0] += w;
                to[1] += w * at[1];
                to[2] += w * (y as f64 + 0.5);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod avx2 {
        use super::*;
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2")]
        pub fn luminance_bgra8(bytes: &[u8], row: &mut [f64]) {
            use ae_plugin_kit::host_pixels::lanes::decode;
            let done = row.len() / 8 * 8;
            for (px, to) in bytes.chunks_exact(32).zip(row.chunks_exact_mut(8)) {
                let [r, g, b, _] = decode(px);
                let half = |r: __m128, g: __m128, b: __m128| {
                    let scaled =
                        |v: __m128, k: f64| _mm256_mul_pd(_mm256_set1_pd(k), _mm256_cvtps_pd(v));
                    let v = _mm256_add_pd(scaled(r, 0.299), scaled(g, 0.587));
                    _mm256_add_pd(v, scaled(b, 0.114))
                };
                let low = |v| _mm256_castps256_ps128(v);
                let high = |v| _mm256_extractf128_ps::<1>(v);
                // SAFETY: eight values.
                unsafe {
                    _mm256_storeu_pd(to.as_mut_ptr(), half(low(r), low(g), low(b)));
                    _mm256_storeu_pd(to.as_mut_ptr().add(4), half(high(r), high(g), high(b)));
                }
            }
            plain::luminance_bgra8(&bytes[4 * done..], &mut row[done..]);
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn transpose([a, b, c, d]: [__m256d; 4]) -> [__m256d; 4] {
            let (ab0, ab1) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
            let (cd0, cd1) = (_mm256_unpacklo_pd(c, d), _mm256_unpackhi_pd(c, d));
            [
                _mm256_permute2f128_pd::<0x20>(ab0, cd0),
                _mm256_permute2f128_pd::<0x20>(ab1, cd1),
                _mm256_permute2f128_pd::<0x31>(ab0, cd0),
                _mm256_permute2f128_pd::<0x31>(ab1, cd1),
            ]
        }

        #[target_feature(enable = "avx2")]
        pub fn narrow(lines: &[f64], across: &mut [[f64; LANES]], taps: &Taps, narrow: &mut [f64]) {
            let (n, out_n) = (across.len(), taps.outputs.len());
            for (x, to) in across.chunks_exact_mut(4).enumerate() {
                // SAFETY: four values of every line from `4 * x` on.
                unsafe {
                    let line = |i: usize| _mm256_loadu_pd(lines.as_ptr().add(i * n + 4 * x));
                    let v = transpose([line(0), line(1), line(2), line(3)]);
                    for (to, v) in to.iter_mut().zip(v) {
                        _mm256_storeu_pd(to.as_mut_ptr(), v);
                    }
                }
            }
            for x in n / 4 * 4..n {
                across[x] = std::array::from_fn(|i| lines[i * n + x]);
            }
            let sum = |x: usize| {
                let (first, at, count) = taps.outputs[x];
                let mut acc = _mm256_setzero_pd();
                for (v, w) in across[first..first + count]
                    .iter()
                    .zip(&taps.weights[at..at + count])
                {
                    // SAFETY: four values.
                    let v = unsafe { _mm256_loadu_pd(v.as_ptr()) };
                    acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_set1_pd(*w), v));
                }
                acc
            };
            let whole = out_n / 4 * 4;
            for x in (0..whole).step_by(4) {
                let v = transpose([sum(x), sum(x + 1), sum(x + 2), sum(x + 3)]);
                for (i, v) in v.into_iter().enumerate() {
                    // SAFETY: four values of line `i` from `x` on.
                    unsafe { _mm256_storeu_pd(narrow[i * out_n + x..][..4].as_mut_ptr(), v) };
                }
            }
            for x in whole..out_n {
                let mut v = [0.0f64; 4];
                // SAFETY: four values.
                unsafe { _mm256_storeu_pd(v.as_mut_ptr(), sum(x)) };
                for (i, v) in v.into_iter().enumerate() {
                    narrow[i * out_n + x] = v;
                }
            }
        }

        #[target_feature(enable = "avx2")]
        pub fn add_scaled(row: &mut [f64], line: &[f64], weight: f64) {
            plain::add_scaled(row, line, weight)
        }

        #[target_feature(enable = "avx2")]
        pub fn sobel(lines: &[Vec<f64>; 3], row: &mut [f64]) {
            plain::sobel(lines, row)
        }

        #[target_feature(enable = "avx2")]
        pub fn largest(v: &[f64]) -> f64 {
            plain::largest(v)
        }

        /// The low halves of the products with `c`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn times(a: __m256i, c: u64) -> __m256i {
            let low = _mm256_set1_epi64x(c as i64);
            let high = _mm256_set1_epi64x((c >> 32) as i64);
            let cross = _mm256_add_epi64(
                _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), low),
                _mm256_mul_epu32(a, high),
            );
            _mm256_add_epi64(_mm256_mul_epu32(a, low), _mm256_slli_epi64::<32>(cross))
        }

        /// `SplitMix64::next_f64` for the states after the step.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn uniform(z: __m256i) -> __m256d {
            let a = _mm256_xor_si256(z, _mm256_srli_epi64::<30>(z));
            let a = times(a, 0xbf58_476d_1ce4_e5b9);
            let a = _mm256_xor_si256(a, _mm256_srli_epi64::<27>(a));
            let a = times(a, 0x94d0_49bb_1331_11eb);
            let a = _mm256_xor_si256(a, _mm256_srli_epi64::<31>(a));
            let a = _mm256_srli_epi64::<11>(a);
            // 2^52 and 2^84: numbers put below their leading bits are exact.
            let small = _mm256_set1_pd(4_503_599_627_370_496.0);
            let large = _mm256_set1_pd(19_342_813_113_834_066_795_298_816.0);
            let low = _mm256_blend_epi32::<0xaa>(a, _mm256_castpd_si256(small));
            let high = _mm256_or_si256(_mm256_srli_epi64::<32>(a), _mm256_castpd_si256(large));
            let high = _mm256_sub_pd(_mm256_castsi256_pd(high), _mm256_add_pd(large, small));
            let a = _mm256_add_pd(high, _mm256_castsi256_pd(low));
            _mm256_mul_pd(a, _mm256_set1_pd(1.0 / (1u64 << 53) as f64))
        }

        #[target_feature(enable = "avx2")]
        pub fn accept(
            stream: Stream,
            count: usize,
            field: &Field,
            iw: usize,
            ih: usize,
            found: &mut Vec<(u32, [f64; 2])>,
        ) {
            // The numbers 3 i + k of the stream for four candidates i.
            let ahead = |n: usize| stream.ahead(n + 1).state as i64;
            let mut z = [0, 1, 2]
                .map(|k| _mm256_setr_epi64x(ahead(k), ahead(3 + k), ahead(6 + k), ahead(9 + k)));
            let next = _mm256_set1_epi64x(GOLDEN.wrapping_mul(12) as i64);
            let (w, h) = (_mm256_set1_pd(iw as f64), _mm256_set1_pd(ih as f64));
            let last = |n: usize| _mm_set1_epi32(n as i32 - 1);
            let (zero, steps) = (_mm256_setzero_pd(), _mm256_set1_pd(STEPS as f64));
            for i in (0..count / 4 * 4).step_by(4) {
                let x = _mm256_mul_pd(uniform(z[0]), w);
                let y = _mm256_mul_pd(uniform(z[1]), h);
                let a = uniform(z[2]);
                let px = _mm_min_epi32(_mm256_cvttpd_epi32(x), last(iw));
                let py = _mm_min_epi32(_mm256_cvttpd_epi32(y), last(ih));
                let at = _mm_add_epi32(_mm_mullo_epi32(py, _mm_set1_epi32(iw as i32)), px);
                // SAFETY: `at` is a pixel of the field, and `step` is one of
                // the table's `STEPS + 1` pairs.
                let (value, low, high) = unsafe {
                    let value = _mm256_i32gather_pd::<8>(field.values.as_ptr(), at);
                    let v = _mm256_div_pd(value, _mm256_set1_pd(field.scale));
                    let v = _mm256_min_pd(_mm256_max_pd(v, zero), _mm256_set1_pd(1.0));
                    let step = _mm256_cvttpd_epi32(_mm256_mul_pd(v, steps));
                    let step = _mm_slli_epi32::<1>(step);
                    let table = field.limits.as_ptr().cast::<f64>();
                    (
                        value,
                        _mm256_i32gather_pd::<8>(table, step),
                        _mm256_i32gather_pd::<8>(table.add(1), step),
                    )
                };
                let below = |v| _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(a, v)) as u32;
                let mut bits = below(high);
                let mut unsure = bits & !below(low);
                if unsure != 0 {
                    let mut lanes = [[0.0f64; 4]; 2];
                    // SAFETY: four values each.
                    unsafe {
                        _mm256_storeu_pd(lanes[0].as_mut_ptr(), a);
                        _mm256_storeu_pd(lanes[1].as_mut_ptr(), value);
                    }
                    while unsure != 0 {
                        let k = unsure.trailing_zeros() as usize;
                        unsure &= unsure - 1;
                        if lanes[0][k] >= field.at(lanes[1][k]) {
                            bits &= !(1 << k);
                        }
                    }
                }
                if bits != 0 {
                    let mut at = [[0.0f64; 4]; 2];
                    // SAFETY: four values each.
                    unsafe {
                        _mm256_storeu_pd(at[0].as_mut_ptr(), x);
                        _mm256_storeu_pd(at[1].as_mut_ptr(), y);
                    }
                    while bits != 0 {
                        let k = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        found.push(((i + k) as u32, [at[0][k], at[1][k]]));
                    }
                }
                z = z.map(|z| _mm256_add_epi64(z, next));
            }
            plain::accept(stream, count / 4 * 4..count, field, iw, ih, found);
        }

        /// The lanes of a mask in order, moved to the front.
        const ORDER: [[u8; 8]; 256] = {
            let mut order = [[0; 8]; 256];
            let mut bits = 0;
            while bits < 256 {
                let (mut lane, mut n) = (0, 0);
                while lane < 8 {
                    if bits >> lane & 1 == 1 {
                        order[bits][n] = lane as u8;
                        n += 1;
                    }
                    lane += 1;
                }
                bits += 1;
            }
            order
        };

        /// Dots that may be nearest to some pixels: x and y relative to the
        /// centre of the pixels, `x^2 + y^2`, and the ranks. They are read
        /// and written eight at a time.
        struct List {
            at: *mut f32,
            /// Room for each of the four.
            room: usize,
            len: usize,
        }

        impl List {
            /// # Safety
            /// `i` must be at most `room - 8`.
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn get(&self, i: usize) -> [__m256; 4] {
                debug_assert!(i + 8 <= self.room);
                [0, 1, 2, 3].map(|f| _mm256_loadu_ps(self.at.add(f * self.room + i)))
            }
            /// Adds the lanes of `v` that are set in `bits`.
            ///
            /// # Safety
            /// `len` must be at most `room - 8`.
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn push(&mut self, v: [__m256; 4], bits: u32) {
                debug_assert!(self.len + 8 <= self.room);
                let order = _mm_loadl_epi64(ORDER[bits as usize].as_ptr().cast());
                let order = _mm256_cvtepu8_epi32(order);
                for (f, v) in v.into_iter().enumerate() {
                    let to = self.at.add(f * self.room + self.len);
                    _mm256_storeu_ps(to, _mm256_permutevar8x32_ps(v, order));
                }
                self.len += bits.count_ones() as usize;
            }
            /// Field `f` of dot `i`.
            #[inline(always)]
            fn one(&self, f: usize, i: usize) -> f32 {
                assert!(i < self.len);
                // SAFETY: in the list.
                unsafe { self.at.add(f * self.room + i).read() }
            }
            fn rank(&self, i: usize) -> usize {
                self.one(3, i).to_bits() as usize
            }
        }

        /// The first `n` lanes.
        #[inline(always)]
        fn front(n: usize) -> u32 {
            if n >= 8 {
                255
            } else {
                (1 << n) - 1
            }
        }

        /// Pixel centres within `(hx, hy)` of a point, and a dot: another dot
        /// can be nearest to one of them only if it is not farther away than
        /// this one at all of them. The difference of the two squared
        /// distances is linear, so its least value is the one at the centre
        /// minus `2 hx |dx| + 2 hy |dy|`, `dx` and `dy` between the dots.
        struct Rival {
            x: __m256,
            y: __m256,
            /// Squared distance of the centre, and slack for the rounding of
            /// everything here.
            limit: __m256,
            hx: __m256,
            hy: __m256,
        }

        impl Rival {
            #[inline]
            #[target_feature(enable = "avx2")]
            fn new(x: f32, y: f32, hx: f32, hy: f32) -> Self {
                let d = x * x + y * y;
                Self {
                    x: _mm256_set1_ps(x),
                    y: _mm256_set1_ps(y),
                    limit: _mm256_set1_ps(d + 1.0e-2 + 1.0e-5 * d),
                    hx: _mm256_set1_ps(2.0 * hx),
                    hy: _mm256_set1_ps(2.0 * hy),
                }
            }
            /// Which of the dots `(x, y)` at the squared distance `d` can be
            /// nearest.
            #[inline]
            #[target_feature(enable = "avx2")]
            fn admits(&self, x: __m256, y: __m256, d: __m256) -> u32 {
                let abs = |v| _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
                let gain = _mm256_add_ps(
                    _mm256_mul_ps(self.hx, abs(_mm256_sub_ps(x, self.x))),
                    _mm256_mul_ps(self.hy, abs(_mm256_sub_ps(y, self.y))),
                );
                let limit = _mm256_add_ps(self.limit, gain);
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d, limit)) as u32
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn square(x: __m256, y: __m256) -> __m256 {
            _mm256_add_ps(_mm256_mul_ps(x, x), _mm256_mul_ps(y, y))
        }

        /// Which dot of the list is nearest to `(ox, oy)`, about.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn nearest(list: &List, ox: f32, oy: f32) -> usize {
            let (ox, oy) = (_mm256_set1_ps(ox), _mm256_set1_ps(oy));
            let mut best = _mm256_set1_ps(f32::INFINITY);
            let mut place = _mm256_setzero_si256();
            let mut here = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let len = _mm256_set1_epi32(list.len as i32);
            for i in (0..list.len).step_by(8) {
                // SAFETY: `i` is in the list.
                let [x, y, ..] = unsafe { list.get(i) };
                let d = square(_mm256_sub_ps(x, ox), _mm256_sub_ps(y, oy));
                let less = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(d, best));
                let less = _mm256_and_si256(less, _mm256_cmpgt_epi32(len, here));
                best = _mm256_blendv_ps(best, d, _mm256_castsi256_ps(less));
                place = _mm256_blendv_epi8(place, here, less);
                here = _mm256_add_epi32(here, _mm256_set1_epi32(8));
            }
            let a = _mm256_min_ps(best, _mm256_permute2f128_ps::<1>(best, best));
            let a = _mm256_min_ps(a, _mm256_permute_ps::<0x4e>(a));
            let a = _mm256_min_ps(a, _mm256_permute_ps::<0xb1>(a));
            let lane = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(a, best)).trailing_zeros();
            let place = _mm256_permutevar8x32_epi32(place, _mm256_set1_epi32(lane as i32));
            _mm256_cvtsi256_si32(place) as usize
        }

        #[target_feature(enable = "avx2")]
        pub fn extent(ranks: &[u32]) -> Range<u32> {
            plain::extent(ranks)
        }

        /// Room left and right of a strip's rows, more than a dot's radius and
        /// a vector.
        const MARGIN: usize = 32;

        /// How [`compare_near`] writes distances: as integers of the unit
        /// `1 / scale`, with the dot's rank from `first` on in the lowest
        /// `bits`.
        struct Keys {
            first: usize,
            bits: i32,
            scale: f32,
            /// Farther dots are put here in each direction.
            cap: f32,
        }

        /// Every dot compares its distance to the pixels within its
        /// [`Spread`] with the least one so far. The tiles that have a pixel
        /// without a dot near enough, or where the first two distances are
        /// nearly the same, are searched by [`assign_tiles`].
        #[target_feature(enable = "avx2")]
        pub fn assign(
            dots: &Dots,
            y0: usize,
            stride: usize,
            scratch: &mut Scratch,
            owner: &mut [u32],
        ) {
            let rows = owner.len() / stride;
            let whole = rows.next_multiple_of(TILE.1);
            let wide = stride + 2 * MARGIN;
            let Scratch { near, best, .. } = scratch;
            best.clear();
            best.resize(2 * wide * STRIP, u32::MAX);
            let keys = compare_near(dots, y0, whole, wide, best);

            let bits = _mm_cvtsi32_si128(keys.bits);
            let mask = _mm256_set1_epi32((1 << keys.bits) - 1);
            let first = _mm256_set1_epi32(keys.first as i32);
            // The distances are known to one unit from rounding them, and to
            // `2.5e-4` for the radii of up to 16.
            let slack = _mm256_set1_epi32(3 + (5.0e-4 * keys.scale) as i32);
            for (b, owner) in owner.chunks_mut(BLOCK * stride).enumerate() {
                let limits = (y0 + b * BLOCK) / CELL * dots.spread.cw;
                let limits = &dots.spread.limit[limits..][..dots.spread.cw];
                for (x0, limit) in (0..stride).step_by(BLOCK_W).zip(limits) {
                    let limit = (limit * limit - 1.0e-2) * keys.scale - 2.0;
                    let limit = _mm256_set1_epi32(limit as i32);
                    let mut open = 0;
                    for t in 0..4 {
                        let (tx, ty) = (t % 2 * TILE.0, t / 2 * TILE.1);
                        let mut fail = _mm256_setzero_si256();
                        for y in 0..TILE.1 {
                            let from = 2 * (b * BLOCK + ty + y) * wide + MARGIN + x0 + tx;
                            let to = (ty + y) * stride + x0 + tx;
                            // SAFETY: eight values each.
                            unsafe {
                                let load =
                                    |at: usize| _mm256_loadu_si256(best[at..][..8].as_ptr().cast());
                                let [a, b] = [from, from + wide].map(load);
                                let d = _mm256_srl_epi32(a, bits);
                                let gap = _mm256_sub_epi32(_mm256_srl_epi32(b, bits), d);
                                let bad = _mm256_or_si256(
                                    _mm256_cmpgt_epi32(d, limit),
                                    _mm256_cmpgt_epi32(slack, gap),
                                );
                                fail = _mm256_or_si256(fail, bad);
                                let rank = _mm256_add_epi32(_mm256_and_si256(a, mask), first);
                                if to < owner.len() {
                                    let to = owner[to..][..8].as_mut_ptr().cast();
                                    _mm256_storeu_si256(to, rank);
                                }
                            }
                        }
                        if _mm256_movemask_epi8(fail) != 0 {
                            open |= 1 << t;
                        }
                    }
                    if open != 0 && b * BLOCK < rows {
                        let centre = 2 * (b * BLOCK + BLOCK / 2) * wide + MARGIN + x0 + BLOCK_W / 2;
                        let key = best[centre];
                        let mask = (1 << keys.bits) - 1;
                        let rival = (key != u32::MAX).then(|| keys.first + (key & mask) as usize);
                        assign_tiles(dots, [x0, y0 + b * BLOCK], open, rival, stride, near, owner);
                    }
                }
            }
        }

        /// The least two distances for all pixels that are within the
        /// [`Spread`] of any dot, for a strip: a row of the least ones, a row
        /// of the second ones, and so on.
        #[target_feature(enable = "avx2")]
        fn compare_near(
            dots: &Dots,
            y0: usize,
            rows: usize,
            wide: usize,
            best: &mut [u32],
        ) -> Keys {
            const ONE: i32 = 1 << 20;
            const HALF: i32 = ONE / 2;
            let n = dots.points.len();
            let (fx, fy) = (&dots.fixed[0][..n], &dots.fixed[1][..n]);
            let Buckets { cell, bw, bh } = dots.grid;
            let spread = &dots.spread;
            let most = {
                let rows =
                    y0.saturating_sub(CELL) / CELL..=((y0 + rows) / CELL + 1).min(spread.ch - 1);
                let cells = rows.flat_map(|y| (0..spread.cw).map(move |x| y * spread.cw + x));
                let used = cells.filter(|&i| spread.count[i] > 0);
                used.map(|i| spread.radius[i]).fold(1.0, f32::max)
            };
            let row_of = |y: f64| ((y.max(0.0) / cell) as usize).min(bh - 1);
            let reach = most as f64 + 1.0;
            let first = row_of(y0 as f64 - reach);
            let last = row_of((y0 + rows) as f64 + reach);
            let ranks = dots.start[first * bw] as usize..dots.start[(last + 1) * bw] as usize;
            let bits = ranks.len().max(1).ilog2() as i32 + 1;
            let cap = (most + 1.0) * (most + 1.0);
            let keys = Keys {
                first: ranks.start,
                bits,
                scale: (1u32 << (31 - bits)) as f32 / cap * 0.99,
                cap,
            };
            // The square of a distance as the part of a key.
            let shift = _mm_cvtsi32_si128(bits);
            let unit = _mm256_set1_ps((1.0 / FIXED) as f32);
            let (cap, scale) = (_mm256_set1_ps(cap), _mm256_set1_ps(keys.scale));
            let part = |v: __m256i| {
                let v = _mm256_mul_ps(_mm256_cvtepi32_ps(v), unit);
                let v = _mm256_min_ps(_mm256_mul_ps(v, v), cap);
                _mm256_sll_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v, scale)), shift)
            };
            let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let lanes = _mm256_slli_epi32::<20>(lanes);
            let mut down = [0i32; 2 * CELL + 8];
            for by in first..=last {
                let ranks = dots.start[by * bw] as usize..dots.start[(by + 1) * bw] as usize;
                {
                    for rank in ranks {
                        let (x, y) = (fx[rank], fy[rank]);
                        let radius = spread.radius[spread.cell(x, y)];
                        let reach = (radius * FIXED as f32) as i32 + 16;
                        // The pixels whose centres are in reach.
                        let top = ((y - reach - HALF + ONE - 1) >> 20) - y0 as i32;
                        let size = (2.0 * radius) as i32 + 1;
                        let end = top + size;
                        let (top, end) = (top.max(0), end.min(rows as i32));
                        if top >= end || radius == 0.0 {
                            continue;
                        }
                        let left = (x - reach - HALF + ONE - 1) >> 20;
                        let across = (size as usize).div_ceil(8);
                        let high = (end - top) as usize;
                        let at = 2 * top as usize * wide + (left + MARGIN as i32) as usize;
                        assert!(
                            high <= 2 * CELL + 1
                                && at + (2 * high - 1) * wide + 8 * across <= best.len()
                        );

                        let from = _mm256_set1_epi32(((y0 as i32 + top) << 20) + HALF - y);
                        for i in (0..high).step_by(8) {
                            let v = _mm256_add_epi32(from, _mm256_set1_epi32((i as i32) << 20));
                            let v = part(_mm256_add_epi32(v, lanes));
                            // SAFETY: eight values.
                            unsafe { _mm256_storeu_si256(down[i..][..8].as_mut_ptr().cast(), v) };
                        }
                        let rank = _mm256_set1_epi32((rank - keys.first) as i32);
                        for column in 0..across {
                            let v =
                                _mm256_set1_epi32(((left + 8 * column as i32) << 20) + HALF - x);
                            let key = _mm256_or_si256(part(_mm256_add_epi32(v, lanes)), rank);
                            // SAFETY: the rows are in the strip, see above.
                            unsafe {
                                let mut to =
                                    best.as_mut_ptr().add(at + 8 * column).cast::<__m256i>();
                                for down in &down[..high] {
                                    let key = _mm256_add_epi32(key, _mm256_set1_epi32(*down));
                                    let old = _mm256_loadu_si256(to);
                                    let more = _mm256_max_epu32(key, old);
                                    let second = _mm256_min_epu32(
                                        more,
                                        _mm256_loadu_si256(to.byte_add(4 * wide)),
                                    );
                                    _mm256_storeu_si256(to, _mm256_min_epu32(key, old));
                                    _mm256_storeu_si256(to.byte_add(4 * wide), second);
                                    to = to.byte_add(8 * wide);
                                }
                            }
                        }
                    }
                }
            }
            keys
        }

        /// The nearest dots of those tiles of the block at `(x0, y0)` whose
        /// bits are set in `open`. `owner` starts at the row `y0`. The block
        /// gets the list of the dots that can be nearest to one of its pixels,
        /// and each tile the ones of this list that can be so there. Those are
        /// compared at every pixel in f32, and in f64 where two are too close
        /// to call. Any dot can be the `rival`, best a near one.
        #[target_feature(enable = "avx2")]
        fn assign_tiles(
            dots: &Dots,
            [x0, y0]: [usize; 2],
            open: u32,
            rival: Option<usize>,
            stride: usize,
            near: &mut Vec<f32>,
            owner: &mut [u32],
        ) {
            let n = dots.points.len();
            let [fx, fy] = &dots.fixed;
            let Buckets { cell, bw, bh } = dots.grid;
            assert!(fx.len() == n + PADDING && fy.len() == n + PADDING);
            assert_eq!(dots.start.len(), bw * bh + 1);
            let room = n + 24;
            if near.len() < 8 * room {
                near.resize(8 * room, 0.0);
            }
            let (for_block, for_tile) = near.split_at_mut(4 * room);
            let list = |near: &mut [f32]| List {
                at: near[..4 * room].as_mut_ptr(),
                room,
                len: 0,
            };
            let (mut block, mut tile) = (list(for_block), list(for_tile));

            let half = [BLOCK_W, BLOCK].map(|n| n as f64 * 0.5);
            let [hx, hy] = half.map(|n| n - 0.5);
            // From a pixel to the centre and back.
            let around = 2.0 * (hx * hx + hy * hy).sqrt() + 1.0e-2;
            let unit = _mm256_set1_ps((1.0 / FIXED) as f32);
            let bucket = |v: f64, n: usize| ((v.max(0.0) / cell) as usize).min(n - 1);
            let fixed = |v: f64| _mm256_set1_epi32((v * FIXED) as i32);
            let (cx, cy) = (x0 as f64 + half[0], y0 as f64 + half[1]);
            let rival = rival.unwrap_or_else(|| plain::some_near(dots, cx, cy));
            let ([rx, ry], _) = dots.dot(rival);
            let (rx, ry) = (rx - cx, ry - cy);
            let reach = (rx * rx + ry * ry).sqrt() * (1.0 + 1.0e-5) + around;
            let rival = Rival::new(rx as f32, ry as f32, hx as f32, hy as f32);
            let (bx0, bx1) = (bucket(cx - reach, bw), bucket(cx + reach, bw));
            let (by0, by1) = (bucket(cy - reach, bh), bucket(cy + reach, bh));
            let (fcx, fcy) = (fixed(cx), fixed(cy));
            for by in by0..=by1 {
                let row = &dots.start[by * bw..][..bw + 1];
                let (from, to) = (row[bx0] as usize, row[bx1 + 1] as usize);
                for i in (from..to).step_by(8) {
                    // SAFETY: `i < n`, and the arrays have a padding of eight;
                    // no dot is added twice, so the list's room is enough.
                    unsafe {
                        let offset = |v: &[i32], c: __m256i| {
                            let v = _mm256_loadu_si256(v.as_ptr().add(i).cast());
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v, c)), unit)
                        };
                        let (x, y) = (offset(fx, fcx), offset(fy, fcy));
                        let d = square(x, y);
                        let bits = rival.admits(x, y, d) & front(to - i);
                        let rank = _mm256_add_epi32(
                            _mm256_set1_epi32(i as i32),
                            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                        );
                        block.push([x, y, d, _mm256_castsi256_ps(rank)], bits);
                    }
                }
            }
            for t in (0..4).filter(|t| open >> t & 1 == 1) {
                let (tx, ty) = (t % 2 * TILE.0, t / 2 * TILE.1);
                if ty * stride >= owner.len() {
                    continue;
                }
                let ox = (tx as f64 + TILE.0 as f64 * 0.5 - half[0]) as f32;
                let oy = (ty as f64 + TILE.1 as f64 * 0.5 - half[1]) as f32;
                let i = nearest(&block, ox, oy);
                let (x, y) = (block.one(0, i) - ox, block.one(1, i) - oy);
                let [hx, hy] = [TILE.0, TILE.1].map(|n| n as f32 * 0.5 - 0.5);
                let rival = Rival::new(x, y, hx, hy);
                let shift = (_mm256_set1_ps(ox), _mm256_set1_ps(oy));
                tile.len = 0;
                for i in (0..block.len).step_by(8) {
                    // SAFETY: `i` is in the list; the tile's list has the same
                    // room.
                    unsafe {
                        let [x, y, _, rank] = block.get(i);
                        let x = _mm256_sub_ps(x, shift.0);
                        let y = _mm256_sub_ps(y, shift.1);
                        let d = square(x, y);
                        let bits = rival.admits(x, y, d) & front(block.len - i);
                        tile.push([x, y, d, rank], bits);
                    }
                }
                let rows = &mut owner[ty * stride + x0 + tx..];
                if !compare(&tile, stride, rows) {
                    exact(dots, &tile, x0 + tx, y0 + ty, stride, rows);
                }
            }
        }

        /// Columns and rows of a tile.
        const TILE: (usize, usize) = (8, 4);

        /// The nearest dots of a tile, unless the distances of the first two
        /// are nearly the same somewhere. The dot `p` is compared by its
        /// squared distance from the pixel `q` less that of the tile's centre:
        /// `p^2 - 2 q p`. It is known to `1e-5 + 5e-6 |p| + 7e-7 p^2`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn compare(list: &List, stride: usize, owner: &mut [u32]) -> bool {
            let far = _mm256_set1_ps(f32::INFINITY);
            let mut best = [far; TILE.1];
            let mut second = [far; TILE.1];
            let mut own = [_mm256_set1_ps(list.one(3, 0)); TILE.1];
            if list.len > 1 {
                let qx = _mm256_setr_ps(7.0, 5.0, 3.0, 1.0, -1.0, -3.0, -5.0, -7.0);
                let mut most = _mm256_setzero_ps();
                for i in 0..list.len {
                    let [x, y, p2, rank] = [0, 1, 2, 3].map(|f| _mm256_set1_ps(list.one(f, i)));
                    most = _mm256_max_ps(most, p2);
                    let base = _mm256_add_ps(p2, _mm256_mul_ps(x, qx));
                    let y3 = _mm256_mul_ps(y, _mm256_set1_ps(3.0));
                    let d = [
                        _mm256_add_ps(base, y3),
                        _mm256_add_ps(base, y),
                        _mm256_sub_ps(base, y),
                        _mm256_sub_ps(base, y3),
                    ];
                    for k in 0..TILE.1 {
                        let less = _mm256_cmp_ps::<_CMP_LT_OQ>(d[k], best[k]);
                        second[k] = _mm256_min_ps(second[k], _mm256_max_ps(d[k], best[k]));
                        best[k] = _mm256_min_ps(best[k], d[k]);
                        own[k] = _mm256_blendv_ps(own[k], rank, less);
                    }
                }
                let slack = _mm256_mul_ps(most, _mm256_set1_ps(4.0e-6));
                let slack = _mm256_add_ps(slack, _mm256_set1_ps(1.0e-4));
                let close = |k: usize| {
                    _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_sub_ps(second[k], best[k]), slack)
                };
                let close = _mm256_or_ps(
                    _mm256_or_ps(close(0), close(1)),
                    _mm256_or_ps(close(2), close(3)),
                );
                if _mm256_movemask_ps(close) != 0 {
                    return false;
                }
            }
            for (row, own) in owner.chunks_mut(stride).zip(own) {
                // SAFETY: eight values.
                unsafe {
                    let to = row[..TILE.0].as_mut_ptr().cast();
                    _mm256_storeu_si256(to, _mm256_castps_si256(own));
                }
            }
            true
        }

        /// [`compare`] for the tile at `(x0, y0)` with the real distances.
        #[cold]
        #[inline(never)]
        fn exact(dots: &Dots, list: &List, x0: usize, y0: usize, stride: usize, owner: &mut [u32]) {
            for (y, row) in owner.chunks_mut(stride).take(TILE.1).enumerate() {
                for (x, owner) in row[..TILE.0].iter_mut().enumerate() {
                    let (qx, qy) = ((x0 + x) as f64 + 0.5, (y0 + y) as f64 + 0.5);
                    let mut best = (f64::INFINITY, u32::MAX);
                    for i in 0..list.len {
                        let ([x, y], id) = dots.dot(list.rank(i));
                        let (dx, dy) = (x - qx, y - qy);
                        let d = (dx * dx + dy * dy, id);
                        if d < best {
                            best = d;
                            *owner = list.rank(i) as u32;
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx2")]
        pub fn moments(
            owner: &[u32],
            weights: &[f64],
            at: &[[f64; 4]],
            y: usize,
            first: usize,
            sums: &mut [[f64; 4]],
        ) {
            assert_eq!(owner.len(), at.len());
            let below = _mm256_set1_pd(y as f64 + 0.5);
            for ((&rank, w), at) in owner.iter().zip(weights).zip(at) {
                let to = sums[rank as usize - first].as_mut_ptr();
                // SAFETY: four values.
                unsafe {
                    let at = _mm256_blend_pd::<4>(_mm256_loadu_pd(at.as_ptr()), below);
                    let v = _mm256_mul_pd(_mm256_broadcast_sd(w), at);
                    _mm256_storeu_pd(to, _mm256_add_pd(_mm256_loadu_pd(to), v));
                }
            }
        }

        /// The larger discs row by row like the plain version, the others with
        /// 16 pixels at a time.
        #[target_feature(enable = "avx2")]
        pub fn draw_discs(discs: &[Disc], first: usize, w: usize, h: usize, ink: &mut [u8]) {
            const WIDEST: usize = 4;
            let end = (first + ink.len() / w) as i64;
            for d in discs {
                let (y0, y1) = d.rows(h);
                let (y0, y1) = (y0.max(first as i64), y1.min(end - 1));
                let (x0, x1) = d.columns(w);
                if x0 > x1 || y0 > y1 {
                    continue;
                }
                let parts = ((x1 - x0) as usize + 16) / 16;
                if parts > WIDEST || 16 * parts > w {
                    plain::draw_disc(d, first, w, h, ink);
                    continue;
                }
                let start = (x0 as usize).min(w - 16 * parts);
                // The columns outside of the disc's never have a pixel in it.
                let (left, right) = (_mm256_set1_pd(x0 as f64), _mm256_set1_pd(x1 as f64));
                let mut dx2 = [_mm256_setzero_pd(); 4 * WIDEST];
                for (i, dx2) in dx2[..4 * parts].iter_mut().enumerate() {
                    let x = _mm256_add_pd(
                        _mm256_set1_pd((start + 4 * i) as f64),
                        _mm256_setr_pd(0.0, 1.0, 2.0, 3.0),
                    );
                    let dx = _mm256_add_pd(x, _mm256_set1_pd(0.5));
                    let dx = _mm256_sub_pd(dx, _mm256_set1_pd(d.x));
                    let out = _mm256_or_pd(
                        _mm256_cmp_pd::<_CMP_LT_OQ>(x, left),
                        _mm256_cmp_pd::<_CMP_GT_OQ>(x, right),
                    );
                    let far = _mm256_set1_pd(f64::INFINITY);
                    *dx2 = _mm256_blendv_pd(_mm256_mul_pd(dx, dx), far, out);
                }
                let r2 = _mm256_set1_pd(d.r * d.r);
                for y in y0..=y1 {
                    let dy = y as f64 + 0.5 - d.y;
                    let dy2 = _mm256_set1_pd(dy * dy);
                    let row = (y as usize - first) * w + start;
                    let row = &mut ink[row..row + 16 * parts];
                    for (ink, dx2) in row.chunks_exact_mut(16).zip(dx2.chunks_exact(4)) {
                        let inside = |i: usize| {
                            let d2 = _mm256_add_pd(dx2[i], dy2);
                            _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_LE_OQ>(d2, r2))
                        };
                        // Four times four masks of 64 bits, to bytes.
                        let ab = _mm256_packs_epi32(inside(0), inside(1));
                        let cd = _mm256_packs_epi32(inside(2), inside(3));
                        let all = _mm256_packs_epi32(ab, cd);
                        let all = _mm_packs_epi16(
                            _mm256_castsi256_si128(all),
                            _mm256_extracti128_si256::<1>(all),
                        );
                        let order =
                            _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
                        let all = _mm_and_si128(_mm_shuffle_epi8(all, order), _mm_set1_epi8(1));
                        // SAFETY: 16 bytes.
                        unsafe {
                            let old = _mm_loadu_si128(ink.as_ptr().cast());
                            _mm_storeu_si128(ink.as_mut_ptr().cast(), _mm_or_si128(old, all));
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx2")]
        pub fn paint_row_bgra8(ink: &[u8], mix: f32, row: &mut [u8]) -> usize {
            use ae_plugin_kit::host_pixels::lanes::{byte, decode, encode};
            let n = row.len() / 32 * 8;
            if ink.is_empty() {
                for px in row.chunks_exact_mut(32) {
                    let p = decode(px);
                    encode(px, p);
                }
                return n;
            }
            let [paper, inked] = GREYS.map(|v| _mm256_set1_ps(v));
            let (m, rest) = (_mm256_set1_ps(mix), _mm256_set1_ps(1.0 - mix));
            for (px, ink) in row.chunks_exact_mut(32).zip(ink.chunks_exact(8)) {
                // SAFETY: eight bytes.
                let ink = unsafe { _mm_loadl_epi64(ink.as_ptr().cast()) };
                let ink = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_cvtepu8_epi32(ink));
                let grey = _mm256_blendv_ps(paper, inked, _mm256_castsi256_ps(ink));
                if mix == 1.0 {
                    // Nothing of the colours is left.
                    // SAFETY: eight pixels.
                    unsafe {
                        let v = _mm256_loadu_si256(px.as_ptr().cast());
                        let alpha = _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(v));
                        let alpha = _mm256_div_ps(alpha, _mm256_set1_ps(255.0));
                        let v = byte(_mm256_mul_ps(grey, alpha));
                        let v = _mm256_mullo_epi32(v, _mm256_set1_epi32(0x0001_0101));
                        let a = _mm256_slli_epi32::<24>(byte(alpha));
                        _mm256_storeu_si256(px.as_mut_ptr().cast(), _mm256_or_si256(v, a));
                    }
                    continue;
                }
                let [r, g, b, a] = decode(px);
                let grey = _mm256_mul_ps(grey, m);
                let mixed = |v| _mm256_add_ps(grey, _mm256_mul_ps(v, rest));
                encode(px, [mixed(r), mixed(g), mixed(b), a]);
            }
            n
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

    /// Small settings: the buffer cost dominates and is
    /// size-independent, so keep the dot counts low where the test
    /// is not about the counts.
    fn small() -> Settings {
        Settings {
            points: 3_000,
            edge_points: 500,
            ..Settings::default()
        }
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.points, 13_000);
        assert_eq!(d.edge_points, 3_000);
        assert_eq!(d.dot_size, 1.0);
        assert_eq!(d.contrast, 1.1);
        assert_eq!(d.mix, 100.0);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            points: 999_999,
            edge_points: 999_999,
            dot_size: 99.0,
            contrast: -1.0,
            mix: -5.0,
        }
        .sanitized();
        assert_eq!(s.points, MAX_POINTS);
        assert_eq!(s.edge_points, MAX_EDGE_POINTS);
        assert_eq!(s.dot_size, MAX_DOT_SIZE);
        assert_eq!(s.contrast, MIN_CONTRAST);
        assert_eq!(s.mix, 0.0);
        let s = Settings {
            points: 0,
            edge_points: 0,
            dot_size: f32::NAN,
            contrast: f32::INFINITY,
            mix: f32::NAN,
        }
        .sanitized();
        assert_eq!(s.points, MIN_POINTS);
        assert_eq!(s.edge_points, 0);
        assert_eq!(s.dot_size, Settings::default().dot_size);
        assert_eq!(s.contrast, Settings::default().contrast);
        assert_eq!(s.mix, Settings::default().mix);
    }

    #[test]
    fn range_ends_render_finite() {
        let img = image(48, 32, |x, y| [x as f32 / 47.0, y as f32 / 31.0, 0.5, 1.0]);
        // nothing to draw: blank paper, alpha kept
        let blank = render(
            Settings {
                points: 0,
                edge_points: 0,
                ..Settings::default()
            },
            &img,
        );
        assert!(blank
            .pixels
            .iter()
            .zip(&img.pixels)
            .all(|(p, q)| p[0] == p[1] && p[1] == p[2] && p[0] > 0.9 && p[3] == q[3]));
        let none = render(
            Settings {
                dot_size: 0.0,
                ..small()
            },
            &img,
        );
        assert_eq!(none.pixels, blank.pixels);
        for s in [
            Settings {
                contrast: 0.0,
                ..small()
            },
            Settings {
                points: MAX_POINTS,
                edge_points: MAX_EDGE_POINTS,
                dot_size: MAX_DOT_SIZE,
                contrast: MAX_CONTRAST,
                mix: 100.0,
            },
        ] {
            assert!(render(s, &img)
                .pixels
                .iter()
                .flatten()
                .all(|v| v.is_finite()));
        }
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = image(1920, 1080, |x, y| {
            [
                ((x ^ y) % 256) as f32 / 255.0,
                x as f32 / 1919.0,
                y as f32 / 1079.0,
                1.0,
            ]
        });
        for s in [
            Settings::default(),
            Settings {
                points: MAX_POINTS,
                edge_points: MAX_EDGE_POINTS,
                dot_size: MAX_DOT_SIZE,
                contrast: MAX_CONTRAST,
                mix: 100.0,
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!("ZZ {s:?} {:.0}ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    #[test]
    fn buffer_keeps_aspect() {
        assert_eq!(buffer_size(1280, 720), (640, 360));
        assert_eq!(buffer_size(720, 1280), (360, 640));
        assert_eq!(buffer_size(100, 100), (640, 640));
        assert_eq!(buffer_size(1170, 656), (640, 359));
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

    /// `n` dots of uneven density; every `twin`-th one lies on a pixel corner
    /// or on another one, where distances are equal.
    fn some_dots(n: usize, iw: usize, ih: usize, twin: usize) -> Vec<[f64; 2]> {
        let mut rng = SplitMix64::new(42);
        let mut dots: Vec<[f64; 2]> = Vec::new();
        for i in 0..n {
            let x = rng.next_f64() * iw as f64;
            let y = rng.next_f64() * rng.next_f64() * ih as f64;
            dots.push(match i {
                _ if i % twin != twin - 1 => [x, y],
                _ if i % 2 == 0 => [x.floor(), y.floor()],
                _ => dots[i / 2],
            });
        }
        dots
    }

    #[test]
    fn owners_match_brute_force() {
        for (n, iw, ih, twin) in [
            (1, 24, 18, 2),
            (37, 24, 18, 9),
            (300, 41, 23, 3),
            (900, 2, 90, 2),
            (5, 640, 64, 9),
        ] {
            let points = some_dots(n, iw, ih, twin);
            let dots = Dots::new(points.clone(), iw, ih);
            let stride = iw.next_multiple_of(BLOCK_W);
            for y0 in (0..ih).step_by(STRIP) {
                let rows = STRIP.min(ih - y0);
                let mut fast = vec![0; rows * stride];
                let mut plain = fast.clone();
                kernels::assign(&dots, y0, stride, &mut Scratch::default(), &mut fast);
                kernels::plain::assign(&dots, y0, stride, &mut plain);
                assert_eq!(fast, plain);
                assert_eq!(kernels::extent(&fast), kernels::plain::extent(&fast));
                for (i, &rank) in fast.iter().enumerate() {
                    let (qx, qy) = ((i % stride) as f64 + 0.5, (y0 + i / stride) as f64 + 0.5);
                    let mut want = (f64::INFINITY, 0);
                    for (i, p) in points.iter().enumerate() {
                        let d2 = (p[0] - qx).powi(2) + (p[1] - qy).powi(2);
                        if d2 < want.0 {
                            want = (d2, i as u32);
                        }
                    }
                    assert_eq!(dots.dot(rank as usize).1, want.1, "pixel ({qx}, {qy})");
                }
            }
        }
    }

    #[test]
    fn fast_kernels_match_the_plain_ones() {
        let mut rng = SplitMix64::new(3);
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for n in [1, 2, 7, 8, 33, 90] {
            let bytes: Vec<u8> = (0..4 * n)
                .map(|i| {
                    let v = rng.next_u64() as u8;
                    if i / 32 == 1 && i % 4 == 3 {
                        255
                    } else {
                        v
                    }
                })
                .collect();
            let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
            kernels::luminance_bgra8(&bytes, &mut a);
            kernels::plain::luminance_bgra8(&bytes, &mut b);
            assert_eq!(bits(&a), bits(&b));

            let lines: Vec<f64> = (0..LANES * n).map(|_| rng.next_f64()).collect();
            for out_n in [2, 5, 64] {
                let taps = axis_weights(n, out_n);
                let mut across = vec![[0.0; LANES]; n];
                let (mut a, mut b) = (vec![0.0; LANES * out_n], vec![0.0; LANES * out_n]);
                kernels::narrow(&lines, &mut across, &taps, &mut a);
                kernels::plain::narrow(&lines, &mut across, &taps, &mut b);
                assert_eq!(bits(&a), bits(&b));
            }

            let ink: Vec<u8> = (0..n).map(|_| (rng.next_u64() & 1) as u8).collect();
            for (ink, mix) in [(&ink[..], 1.0), (&ink[..], 0.3), (&[][..], 0.0)] {
                let drawing = Drawing {
                    w: n,
                    ink: ink.to_vec(),
                    mix,
                };
                let mut fast = bytes.clone();
                drawing.paint_row_bgra8(0, &mut fast);
                let mut row = vec![[0.0; 4]; n];
                decode_row_bgra8(&bytes, &mut row);
                drawing.paint_row(0, &mut row);
                let plain: Vec<u8> = row.into_iter().flat_map(to_bgra8).collect();
                assert_eq!(fast, plain);
            }
        }

        let (iw, ih) = (30, 20);
        let field: Vec<f64> = (0..iw * ih).map(|_| rng.next_f64().powi(4)).collect();
        let field = Field::new(&field, [0.8, 1.0], 1.15, 0.02);
        let stream = Stream { state: 77 };
        for count in [0, 3, 4, 1001] {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            kernels::accept(stream, count, &field, iw, ih, &mut a);
            kernels::plain::accept(stream, 0..count, &field, iw, ih, &mut b);
            assert_eq!(a, b);
        }

        let owner: Vec<u32> = (0..iw).map(|_| 5 + rng.next_u64() as u32 % 4).collect();
        let (mut a, mut b) = (vec![[0.0; 4]; 4], vec![[0.0; 4]; 4]);
        let at = columns(iw);
        for y in 0..3 {
            kernels::moments(&owner, &field.values[..iw], &at, y, 5, &mut a);
            kernels::plain::moments(&owner, &field.values[..iw], &at, y, 5, &mut b);
        }
        assert_eq!(bits(a.as_flattened()), bits(b.as_flattened()));
    }

    #[test]
    fn samples_are_those_of_one_long_draw() {
        let (iw, ih) = (30, 20);
        let mut numbers = SplitMix64::new(11);
        let mut field: Vec<f64> = (0..iw * ih).map(|_| numbers.next_f64() * 0.01).collect();
        field[77] = 1.0;
        let field = Field::new(&field, [1.0, 1.0], 1.0, 0.0);
        for n in [0, 1, 500] {
            let mut stream = Stream { state: 5 };
            let got = rejection_sample(&mut stream, n, &field, iw, 3);
            let mut rng = SplitMix64::new(5);
            let mut want = Vec::new();
            while want.len() < n {
                let x = rng.next_f64() * iw as f64;
                let y = rng.next_f64() * ih as f64;
                if rng.next_f64() < field.values[y as usize * iw + x as usize] {
                    want.push([x, y]);
                }
            }
            assert_eq!(got, want);
            assert_eq!(stream.numbers().next_u64(), rng.next_u64());
        }
    }

    #[test]
    fn discs_cover_the_pixel_centres_within_their_radius() {
        let (w, h) = (90, 70);
        let mut rng = SplitMix64::new(8);
        let mut discs: Vec<Disc> = (0..300)
            .map(|_| Disc {
                x: rng.next_f64() * 100.0 - 5.0,
                y: rng.next_f64() * 80.0 - 5.0,
                r: rng.next_f64().powi(3) * 40.0,
            })
            .collect();
        // Pixel centres exactly on the circle.
        for r in [0.0, 0.5, 1.0, 5.0] {
            discs.push(Disc {
                x: 40.5,
                y: 33.5,
                r,
            });
            discs.push(Disc {
                x: 20.0,
                y: 33.0,
                r,
            });
        }
        for d in &discs {
            let got = draw_discs(std::slice::from_ref(d), w, h, 1);
            for (i, &v) in got.iter().enumerate() {
                let dx = (i % w) as f64 + 0.5 - d.x;
                let dy = (i / w) as f64 + 0.5 - d.y;
                let want = d.r > 0.0 && dx * dx + dy * dy <= d.r * d.r;
                assert_eq!(v == 1, want, "({}, {}) r {}", d.x, d.y, d.r);
            }
        }
    }

    #[test]
    fn white_image_stays_nearly_white() {
        // The prototype's floors (2% sampling density, 0.6 px base
        // radius, PIL's generous discs) leave a sparse, uniform
        // whisper of micro-dots on pure white — the prototype itself
        // inks ~7% of a white frame this way — and nothing else: no
        // edge dots (no edges) and no dark patches.
        let img = Image::new(320, 180, vec![[1.0, 1.0, 1.0, 1.0]; 320 * 180]);
        let out = render(Settings::default(), &img);
        let mut sum = 0.0f64;
        let mut dark_px = 0usize;
        for p in &out.pixels {
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
            sum += p[0] as f64;
            if p[0] < 0.5 {
                dark_px += 1;
            }
        }
        let mean = sum / out.pixels.len() as f64;
        assert!(mean > 0.90 && mean < 0.99, "mean {mean}");
        assert!(
            dark_px < out.pixels.len() / 10,
            "dark pixels {dark_px} of {}",
            out.pixels.len()
        );
        // Uniformly sparse: no 40x45 block may average dark.
        for by in 0..4 {
            for bx in 0..8 {
                let mut bsum = 0.0f64;
                for y in by * 45..(by + 1) * 45 {
                    for x in bx * 40..(bx + 1) * 40 {
                        bsum += out.pixels[y * 320 + x][0] as f64;
                    }
                }
                let bmean = bsum / (40 * 45) as f64;
                assert!(bmean > 0.85, "block ({bx}, {by}) mean {bmean}");
            }
        }
    }

    #[test]
    fn black_image_gets_even_coverage() {
        let img = Image::new(320, 180, vec![[0.0, 0.0, 0.0, 1.0]; 320 * 180]);
        let out = render(Settings::default(), &img);
        // Mean pulled well below white, and every quadrant covered.
        let mut sums = [0.0f64; 4];
        let mut counts = [0usize; 4];
        for y in 0..180 {
            for x in 0..320 {
                let q = (y >= 90) as usize * 2 + (x >= 160) as usize;
                sums[q] += out.pixels[y * 320 + x][0] as f64;
                counts[q] += 1;
            }
        }
        for q in 0..4 {
            let mean = sums[q] / counts[q] as f64;
            assert!(mean < 0.8, "quadrant {q} mean {mean}");
            assert!(mean > 0.05, "quadrant {q} mean {mean}");
        }
    }

    #[test]
    fn edge_dots_are_not_invented_on_a_flat_image() {
        // A flat mid-grey has no Sobel edges: Edge Points must
        // change nothing at all.
        let img = Image::new(64, 48, vec![[0.5, 0.5, 0.5, 1.0]; 64 * 48]);
        let with = render(
            Settings {
                edge_points: 3_000,
                ..small()
            },
            &img,
        );
        let without = render(
            Settings {
                edge_points: 0,
                ..small()
            },
            &img,
        );
        assert_eq!(with, without);
    }

    #[test]
    fn deterministic_and_worker_independent() {
        let img = image(40, 30, |x, y| {
            let v = ((x * 7 + y * 13) % 11) as f32 / 10.0;
            [v, 1.0 - v, 0.5, 1.0]
        });
        let s = small();
        let one = render_with_workers(s, &img, 1);
        assert_eq!(render_with_workers(s, &img, 4), one);
        assert_eq!(render(s, &img), one);
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = if (x * y) % 7 == 0 { 1.0 } else { 0.2 };
            [v, v, v, ((x + y) % 5) as f32 * 0.25]
        });
        let out = render(small(), &img);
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
        let s = small();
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
    fn hdr_and_nan_stay_finite() {
        let img = image(16, 16, |x, y| match (x + y) % 4 {
            0 => [f32::NAN, 2.0, -1.0, 1.0],
            1 => [f32::INFINITY, 0.5, 1e9, f32::NAN],
            2 => [8.0, 8.0, 8.0, 1.0],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 0.5],
        });
        let out = render(small(), &img);
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
            assert!((0.0..=1.0).contains(&p[3]), "{p:?}");
        }
    }

    #[test]
    fn default_render_changes_a_photo_like_image() {
        // A gradient with a dark blob: the output is greyscale,
        // differs from the input, and is darker over the blob than
        // over the bright corner.
        let img = image(120, 90, |x, y| {
            let dx = (x as f32 - 30.0) / 18.0;
            let dy = (y as f32 - 45.0) / 18.0;
            let blob = (-dx * dx - dy * dy).exp();
            let v = 0.95 - 0.8 * blob;
            [v, v, v, 1.0]
        });
        let out = render(Settings::default(), &img);
        assert_ne!(out, img);
        for p in &out.pixels {
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
        }
        let blob_px = out.pixels[45 * 120 + 30][0];
        let corner_px = out.pixels[2 * 120 + 117][0];
        assert!(blob_px < corner_px, "blob {blob_px} corner {corner_px}");
    }
}
