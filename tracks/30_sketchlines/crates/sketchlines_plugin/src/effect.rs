//! Sketch Lines: the DrawingBotV3 "Sketch Lines" Path Finding
//! Module (PFM) as a raster effect — an image turned into
//! hand-drawn-looking squiggle lines, black ink on white paper.
//! Host independent (straight, normalized RGBA) so it can be unit
//! tested and previewed without After Effects.
//!
//! The pipeline is the Python prototype's (`drawingbot_prototypes.py`,
//! `sketch_lines`, itself following the DrawingBotV3 documentation's
//! description of the Sketch PFMs), computed on a residual darkness
//! field at half resolution:
//! - the frame's Rec. 601 luminance becomes darkness `1 - lum`,
//!   blurred with a Gaussian of sigma 1.0 and clipped to 0..1 (all
//!   at full resolution), then decimated by 2 per axis;
//! - the working residual is that field blurred once more (sigma
//!   0.8); a structure tensor of the unblurred field (sigma 2.0)
//!   gives, per pixel, the local contour direction (the
//!   lowest-variance axis) and its coherence;
//! - repeat until the residual's maximum drops below 0.30 or the
//!   line budget runs out: seed a line at the darkest remaining
//!   pixel, pick the first step from a full 24-direction fan, then
//!   grow step by step (3 field px per step) — at each step a fan
//!   of 13 headings around the current one is probed at three
//!   distances ahead, the heading covering the most residual
//!   darkness wins, biased toward the contour direction (weighted
//!   by coherence) and toward going straight; every drawn segment
//!   erases the residual under it (a radius-2 stamp, strength
//!   0.50), so later lines go where the darkness is still
//!   unexplained;
//! - a seed that cannot grow (an isolated speck whose best first
//!   step scores under 0.10, or a border seed whose first step
//!   leaves the field) still gets its stamp erased — otherwise the
//!   argmax would return it forever (a real bug in the prototype's
//!   first version, fixed there and kept fixed here);
//! - the polylines, scaled back to full resolution, are rasterized
//!   as capsules of value 0.85 ink; the output is `1 - ink` per
//!   channel (covered pixels are 0.15 grey), blended with the
//!   source by `Mix`.
//!
//! Scale rule: the working field is the frame decimated by 2 per
//! axis, so its long side is about half the frame's (rounded up);
//! an axis shorter than 4 px is worked at full resolution instead,
//! so the growth margin (one field pixel inside the border) still
//! exists. All distances (step 3, probes, stamp) are in field
//! pixels, exactly the prototype's constants.
//!
//! Parameter mapping: `Density` scales the prototype's line budget
//! (2400 lines), `Max Length` scales its per-line step budget (60
//! steps), `Pen Width` is the rasterized pen width in full-res
//! pixels (the prototype's 2), `Directionality` scales the
//! structure-tensor bias (100% is the prototype's coefficients,
//! 0% probes residual darkness only), `Mix` is the effect strength
//! in percent (100 is the pure sketch, 0 the identity — note track
//! 26's Mix runs the other way; here the default must be the
//! sketch).
//!
//! Determinism: the greedy loop is sequential; every argmax scans
//! in row-major order and keeps the first maximum (strict `>`),
//! exactly the prototype's tie behaviour; the transcendentals are
//! `ae_detmath`'s (no libm), the rest is f64 arithmetic in a fixed
//! order. The render does not depend on the worker count.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN
//! is 0; alpha clipped to 0..1).

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::{from_bgra8, to_bgra8};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::reflect_index;
use ae_plugin_kit::parallel::{
    par_map, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use std::cmp::Reverse;
use std::collections::binary_heap::PeekMut;
use std::collections::BinaryHeap;
use std::mem::MaybeUninit;
use std::sync::Mutex;

/// Step length of one growth step, in field pixels (the
/// prototype's `step`).
const STEP: f64 = 3.0;

/// Line budget at Density 1 (the prototype's `max_lines`).
const BASE_MAX_LINES: u32 = 2400;

/// Per-line step budget at Max Length 1 (the prototype's
/// `max_steps`).
const BASE_MAX_STEPS: u32 = 60;

/// Lines stop being seeded once the darkest residual falls below
/// this (the prototype's `start_thresh`).
const START_THRESH: f64 = 0.30;

/// A heading (or a first step) must score above this to be taken
/// (the prototype's `min_score`).
const MIN_SCORE: f64 = 0.10;

/// Residual erased per stamp application (the prototype's
/// `erase`).
const ERASE: f64 = 0.50;

/// Ink value of a drawn line (the prototype's `draw_polylines`
/// value for this mode).
const INK_VALUE: f64 = 0.85;

/// Sigma of the full-res darkness blur (the prototype's
/// `darkness_field(..., blur=1.0)`).
const DARK_BLUR_SIGMA: f64 = 1.0;

/// Sigma of the residual blur at field resolution (the prototype's
/// `gaussian_filter(dark, 0.8)`).
const RESID_BLUR_SIGMA: f64 = 0.8;

/// Sigma of the structure tensor's smoothing (the prototype's
/// `_structure_tensor(..., sigma=2.0)`).
const TENSOR_SIGMA: f64 = 2.0;

/// Probe distances ahead, in multiples of the step (the
/// prototype's `probe_t`), and their weights (`probe_w`).
const PROBE_T: [f64; 3] = [0.7, 1.4, 2.1];
const PROBE_W: [f64; 3] = [0.45, 0.33, 0.22];

/// Largest Density.
pub const MAX_DENSITY: f32 = 10.0;

/// The slider's range end for Density (larger values can be typed in).
pub const SLIDER_MAX_DENSITY: f32 = 3.0;

/// Smallest Density.
pub const MIN_DENSITY: f32 = 0.0;

/// Largest Max Length scale.
pub const MAX_LENGTH_SCALE: f32 = 10.0;

/// The slider's range end for Length Scale (larger values can be typed in).
pub const SLIDER_MAX_LENGTH_SCALE: f32 = 4.0;

/// Smallest Max Length scale.
pub const MIN_LENGTH_SCALE: f32 = 0.0;

/// Pen width range in full-res pixels.
pub const MIN_PEN_WIDTH: f32 = 0.0;

/// Pen width range in full-res pixels.
pub const MAX_PEN_WIDTH: f32 = 20.0;

/// The slider's range end for Pen Width (larger values can be typed in).
pub const SLIDER_MAX_PEN_WIDTH: f32 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Line budget scale (1 = the prototype's 2400 lines).
    pub density: f32,
    /// Per-line length scale (1 = the prototype's 60 steps).
    pub max_length: f32,
    /// Pen width in full-res pixels.
    pub pen_width: f32,
    /// Structure-tensor bias, percent (100 = the prototype's).
    pub directionality: f32,
    /// Effect strength, percent: 100 is the pure sketch (the
    /// prototype's look), 0 is the identity.
    pub mix: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            density: 1.0,
            max_length: 1.0,
            pen_width: 2.0,
            directionality: 100.0,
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
            density: keep(self.density, MIN_DENSITY, MAX_DENSITY, d.density),
            max_length: keep(
                self.max_length,
                MIN_LENGTH_SCALE,
                MAX_LENGTH_SCALE,
                d.max_length,
            ),
            pen_width: keep(self.pen_width, MIN_PEN_WIDTH, MAX_PEN_WIDTH, d.pen_width),
            directionality: keep(self.directionality, 0.0, 100.0, d.directionality),
            mix: keep(self.mix, 0.0, 100.0, d.mix),
        }
    }
}

// ---------------------------------------------------------------------------
// Small deterministic helpers

/// Round to the nearest integer, halves to even (numpy's `round`,
/// which the prototype applies to its erase positions).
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

/// scipy's 1-D Gaussian kernel: radius `int(4 * sigma + 0.5)`,
/// weights `exp(-0.5 * (d / sigma)^2)`, normalized.
fn gaussian_kernel<const N: usize>(sigma: f64) -> [f64; N] {
    let radius = (4.0 * sigma + 0.5) as i64;
    assert_eq!(2 * radius as usize + 1, N);
    let mut k: Vec<f64> = (0..=2 * radius)
        .map(|i| {
            let d = (i - radius) as f64;
            ae_detmath::exp(-0.5 * d * d / (sigma * sigma))
        })
        .collect();
    let sum: f64 = k.iter().sum();
    for v in &mut k {
        *v /= sum;
    }
    std::array::from_fn(|i| k[i])
}

/// Bilinear sample of an `w` x `h` field at `(y, x)` in pixel-index
/// coordinates (scipy `map_coordinates` order 1, mode 'nearest':
/// coordinates clamp to the border).
fn sample_bilinear(field: impl Fn(usize) -> f64, w: usize, h: usize, y: f64, x: f64) -> f64 {
    let cy = y.clamp(0.0, (h - 1) as f64);
    let cx = x.clamp(0.0, (w - 1) as f64);
    let y0 = cy.floor() as usize;
    let x0 = cx.floor() as usize;
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let ty = cy - y0 as f64;
    let tx = cx - x0 as f64;
    let top = field(y0 * w + x0) * (1.0 - tx) + field(y0 * w + x1) * tx;
    let bot = field(y1 * w + x0) * (1.0 - tx) + field(y1 * w + x1) * tx;
    top * (1.0 - ty) + bot * ty
}

// ---------------------------------------------------------------------------
// Field construction

/// Per-axis decimation factor: 2, or 1 on an axis shorter than 4
/// px (see the module docs' scale rule).
fn axis_ds(n: usize) -> usize {
    if n >= 4 {
        2
    } else {
        1
    }
}

/// The source of the pixels: straight colours, or the rows of a host frame,
/// which are converted where they are needed.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    Pixels(&'a [[f32; 4]]),
    /// Premultiplied BGRA8.
    Bytes(&'a (dyn Fn(usize) -> &'a [u8] + Sync)),
}

impl Source<'_> {
    /// The darkness of row `y`: 1 less the Rec. 601 luminance.
    fn darkness(&self, y: usize, w: usize, row: &mut [f64]) {
        match self {
            Source::Pixels(pixels) => {
                for (to, p) in row.iter_mut().zip(&pixels[y * w..][..w]) {
                    *to = darkness([0, 1, 2].map(|c| finite_or_zero(p[c]) as f64));
                }
            }
            Source::Bytes(bytes) => kernels::darkness_bgra8(bytes(y), row),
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

#[inline(always)]
fn darkness(p: [f64; 3]) -> f64 {
    1.0 - (0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2])
}

/// The rows that a vertical filter of `N` taps needs, kept while the filter
/// goes down the field.
struct Rows<const N: usize> {
    len: usize,
    rows: Vec<f64>,
    /// The number of the row in each slot.
    held: [usize; N],
}

impl<const N: usize> Rows<N> {
    fn new(len: usize) -> Self {
        Self {
            len,
            rows: vec![0.0; N * len],
            held: [usize::MAX; N],
        }
    }

    /// The rows around row `y` of `h`, reflected at the border. `make`
    /// computes a row that is not there yet. The rows of one window follow
    /// each other, so no two of them share a slot.
    fn around(
        &mut self,
        y: usize,
        h: usize,
        mut make: impl FnMut(usize, &mut [f64]),
    ) -> [&[f64]; N] {
        let window: [usize; N] =
            std::array::from_fn(|tap| reflect_index((y + tap) as isize - (N / 2) as isize, h));
        for y in window {
            if self.held[y % N] != y {
                self.held[y % N] = y;
                make(y, &mut self.rows[y % N * self.len..][..self.len]);
            }
        }
        window.map(|y| &self.rows[y % N * self.len..][..self.len])
    }
}

/// Room for a row with `N / 2` more values on both sides.
struct Padded<const N: usize> {
    values: Vec<f64>,
    /// Where the values of both sides come from.
    sides: Vec<(usize, usize)>,
}

impl<const N: usize> Padded<N> {
    fn new(n: usize) -> Self {
        let r = N / 2;
        let outside = (0..r).map(|x| x as isize - r as isize);
        let outside = outside.chain((0..r).map(|x| (n + x) as isize));
        Self {
            values: vec![0.0; n + 2 * r],
            sides: outside
                .map(|x| ((x + r as isize) as usize, r + reflect_index(x, n)))
                .collect(),
        }
    }

    /// The row itself.
    fn row(&mut self) -> &mut [f64] {
        let n = self.values.len();
        &mut self.values[N / 2..n - N / 2]
    }

    /// The row with its reflected sides.
    fn reflected(&mut self) -> &[f64] {
        for &(to, from) in &self.sides {
            self.values[to] = self.values[from];
        }
        &self.values
    }
}

/// `row` as zeros that can be written to.
fn zeroed(row: &mut [MaybeUninit<f64>]) -> &mut [f64] {
    row.fill(MaybeUninit::new(0.0));
    // SAFETY: just initialized.
    unsafe { &mut *(row as *mut [MaybeUninit<f64>] as *mut [f64]) }
}

/// A vector whose rows of `len` values `fill` makes, given their number, in
/// parallel and for `block` rows at a time.
fn rows_of(
    len: usize,
    count: usize,
    block: usize,
    workers: usize,
    fill: impl Fn(usize, &mut [MaybeUninit<f64>]) + Sync,
) -> Vec<f64> {
    let mut v = Vec::with_capacity(len * count);
    par_rows(
        &mut v.spare_capacity_mut()[..len * count],
        len,
        block,
        workers,
        fill,
    );
    // SAFETY: `fill` has written every row (see the callers).
    unsafe { v.set_len(len * count) };
    v
}

/// The frame's darkness (the prototype's darkness_field with blur = 1.0),
/// decimated: only the pixels that remain are blurred.
struct Dark {
    values: Vec<f64>,
    fw: usize,
    fh: usize,
    ds_x: usize,
    ds_y: usize,
}

fn dark_field(source: Source, w: usize, h: usize, workers: usize) -> Dark {
    let (ds_x, ds_y) = (axis_ds(w), axis_ds(h));
    let (fw, fh) = (w.div_ceil(ds_x), h.div_ceil(ds_y));
    let weights: [f64; 9] = gaussian_kernel(DARK_BLUR_SIGMA);
    let block = fh.div_ceil(workers);
    let values = rows_of(fw, fh, block, workers, |y0, rows| {
        let mut full = Padded::<9>::new(w);
        let mut lanes = [vec![0.0; w / 2 + 8], vec![0.0; w / 2 + 8]];
        let mut across = Rows::<9>::new(fw);
        for (y, row) in rows.chunks_exact_mut(fw).enumerate() {
            let window = across.around((y0 + y) * ds_y, h, |y, to| {
                source.darkness(y, w, full.row());
                let full = full.reflected();
                if ds_x == 2 {
                    kernels::blur_even(full, &mut lanes, &weights, to);
                } else {
                    kernels::blur_across(full, &weights, to);
                }
            });
            let row = zeroed(row);
            kernels::blur_down(&window, &weights, row);
            for v in row {
                *v = v.clamp(0.0, 1.0);
            }
        }
    });
    Dark {
        values,
        fw,
        fh,
        ds_x,
        ds_y,
    }
}

/// Side of the tiles whose maxima lead to the seeds, in field pixels.
const TILE: usize = 16;

/// The largest value of a tile and its index in the field, which is the
/// first one of equal values. The order is that of the seeds: larger values
/// first, then smaller indices. No value is negative, so the bits have the
/// order of the values.
type Peak = (u64, Reverse<u32>);

/// The working fields at field resolution.
#[derive(Clone)]
struct Fields {
    fw: usize,
    fh: usize,
    /// The residual darkness.
    resid: Vec<f64>,
    /// The same in single precision, for the scores that only have to tell
    /// which heading is the best. It has a row and a value more, which the
    /// bilinear samples at the border read and weight with 0.
    near: Vec<f32>,
    /// The structure tensor's contour axis (radians, modulo pi) and
    /// coherence; empty if Directionality is 0.
    grain: Vec<[f64; 2]>,
    /// The tiles that can seed a line.
    peaks: Vec<Peak>,
}

/// The peak of the tile that has the field pixel `index`.
fn peak(resid: &[f64], fw: usize, index: usize) -> Peak {
    let (x0, y0) = (index % fw / TILE * TILE, index / fw / TILE * TILE);
    let rows = &resid[y0 * fw..];
    let rows = &rows[..rows.len().min(TILE * fw)];
    let (value, at) = kernels::peak(rows, fw, x0, (fw - x0).min(TILE));
    (value.to_bits(), Reverse((y0 * fw + at) as u32))
}

fn build_fields(dark: &Dark, with_grain: bool, workers: usize) -> Fields {
    let (fw, fh) = (dark.fw, dark.fh);
    let soft: [f64; 7] = gaussian_kernel(RESID_BLUR_SIGMA);
    let wide: [f64; 17] = gaussian_kernel(TENSOR_SIGMA);
    let line = |y: usize| &dark.values[y * fw..][..fw];

    let mut resid = Vec::with_capacity(fw * fh);
    let mut near = Vec::with_capacity(fw * fh + fw + 1);
    let grain_len = if with_grain { fw * fh } else { 0 };
    let mut grain = Vec::with_capacity(grain_len);
    let block = fh.div_ceil(workers).next_multiple_of(TILE) * fw;
    let mut grains = grain.spare_capacity_mut()[..grain_len].chunks_mut(block);
    let blocks: Vec<_> = resid.spare_capacity_mut()[..fw * fh]
        .chunks_mut(block)
        .zip(near.spare_capacity_mut()[..fw * fh].chunks_mut(block))
        .map(|(resid, near)| Mutex::new(Some((resid, near, grains.next()))))
        .collect();
    let peaks = par_map(blocks.len(), workers, |i| {
        let y0 = i * block / fw;
        let taken = blocks[i].lock().unwrap().take();
        let (resid, near, mut grain): (
            &mut [MaybeUninit<f64>],
            &mut [MaybeUninit<f32>],
            Option<&mut [MaybeUninit<[f64; 2]>]>,
        ) = taken.expect("each block is taken once");
        let mut padded = Padded::<7>::new(fw);
        let mut across = Rows::<7>::new(fw);
        let mut products = [0; 3].map(|_| Padded::<17>::new(fw));
        let mut tensor = Rows::<17>::new(if with_grain { 3 * fw } else { 0 });
        let mut sums = vec![0.0; if with_grain { 3 * fw } else { 0 }];
        for y in 0..resid.len() / fw {
            let window = across.around(y0 + y, fh, |y, to| {
                padded.row().copy_from_slice(line(y));
                kernels::blur_across(padded.reflected(), &soft, to);
            });
            let row = zeroed(&mut resid[y * fw..][..fw]);
            kernels::blur_down(&window, &soft, row);
            for (to, v) in near[y * fw..][..fw].iter_mut().zip(row) {
                to.write(*v as f32);
            }
            let Some(grain) = &mut grain else { continue };
            // Structure tensor of the (unblurred) field.
            let window = tensor.around(y0 + y, fh, |y, to| {
                let [xx, xy, yy] = &mut products;
                let (up, down) = (line(y.max(1) - 1), line((y + 1).min(fh - 1)));
                let part = if 0 < y && y + 1 < fh { 2.0 } else { 1.0 };
                gradient_products(line(y), up, down, part, [xx.row(), xy.row(), yy.row()]);
                for (to, p) in to.chunks_exact_mut(fw).zip(&mut products) {
                    kernels::blur_across(p.reflected(), &wide, to);
                }
            });
            kernels::blur_down(&window, &wide, &mut sums);
            let (xx, rest) = sums.split_at(fw);
            let (xy, yy) = rest.split_at(fw);
            let grain = &mut grain[y * fw..][..fw];
            grain.fill(MaybeUninit::new([0.0; 2]));
            // SAFETY: just initialized.
            let grain = unsafe { &mut *(grain as *mut [MaybeUninit<[f64; 2]>] as *mut [[f64; 2]]) };
            kernels::orient(xx, xy, yy, grain);
        }
        // SAFETY: the loop has written every row.
        let resid = unsafe { &*(resid as *const [MaybeUninit<f64>] as *const [f64]) };
        let mut peaks = Vec::new();
        for y in (0..resid.len() / fw).step_by(TILE) {
            for x in (0..fw).step_by(TILE) {
                let (value, Reverse(at)) = peak(resid, fw, y * fw + x);
                if f64::from_bits(value) >= START_THRESH {
                    peaks.push((value, Reverse(at + (y0 * fw) as u32)));
                }
            }
        }
        peaks
    });
    drop(blocks);
    // SAFETY: the blocks are the whole fields.
    unsafe {
        resid.set_len(fw * fh);
        near.set_len(fw * fh);
        grain.set_len(grain_len);
    }
    near.resize(fw * fh + fw + 1, 0.0);
    Fields {
        fw,
        fh,
        resid,
        near,
        grain,
        peaks: peaks.concat(),
    }
}

/// The products gx * gx, gx * gy and gy * gy of the gradient (numpy's: central
/// differences inside, one-sided at the borders) of a row, given the rows
/// `up` and `down` of it that are `part` rows apart.
fn gradient_products(row: &[f64], up: &[f64], down: &[f64], part: f64, out: [&mut [f64]; 3]) {
    let n = row.len();
    let mut set = |x: usize, gx: f64| {
        // A one-sided difference is not divided; by 1 changes nothing.
        let gy = (down[x] - up[x]) / part;
        out[0][x] = gx * gx;
        out[1][x] = gx * gy;
        out[2][x] = gy * gy;
    };
    if n == 1 {
        return set(0, 0.0);
    }
    set(0, row[1] - row[0]);
    set(n - 1, row[n - 1] - row[n - 2]);
    kernels::gradient_products(row, up, down, part, out);
}

// ---------------------------------------------------------------------------
// The greedy line growth

/// The erase stamp: offsets with `dx^2 + dy^2 <= 5` and weights
/// `exp(-r^2 / 3)` (the prototype's stamp).
fn erase_stamp() -> Vec<(i64, i64, f64)> {
    let mut v = Vec::with_capacity(21);
    for dy in -2i64..=2 {
        for dx in -2i64..=2 {
            let r2 = dx * dx + dy * dy;
            if r2 <= 5 {
                v.push((dy, dx, ae_detmath::exp(-(r2 as f64) / 3.0)));
            }
        }
    }
    v
}

/// The headings that are probed at once.
struct Fan<const N: usize> {
    /// Angles to the heading.
    turns: [f64; N],
    /// Their sines and cosines, precise enough for [`Fields::near`].
    sin: [f32; N],
    cos: [f32; N],
    /// What a turn costs.
    cost: [f64; N],
    cost_near: [f32; N],
    /// Score of the darkness alone, and what an aligned heading adds to it.
    plain: f64,
    aligned: f64,
}

impl<const N: usize> Fan<N> {
    /// `count` headings; the rest of the lanes can never be the best.
    fn new(count: usize, plain: f64, aligned: f64, turn: impl Fn(usize) -> f64, most: f64) -> Self {
        let turns: [f64; N] = std::array::from_fn(|i| if i < count { turn(i) } else { 0.0 });
        let cost = std::array::from_fn(|i| match i < count {
            true if most > 0.0 => 0.10 * turns[i].abs() / most,
            true => 0.0,
            false => 1.0e6,
        });
        Self {
            turns,
            sin: turns.map(|a| ae_detmath::sin_cos(a).0 as f32),
            cos: turns.map(|a| ae_detmath::sin_cos(a).1 as f32),
            cost,
            cost_near: cost.map(|v| v as f32),
            plain,
            aligned,
        }
    }
}

/// What a line grows by.
struct Rules {
    /// The first step's fan: 0, 15, ..., 345 degrees, strong tensor bias.
    first: Fan<24>,
    /// Continuation fan: linspace(-65, 65, 13) degrees.
    next: Fan<16>,
    /// Darkness that a stamp removes, by row and column around its middle.
    stamp: Vec<(i64, i64, f64)>,
    /// The rows of the stamp in blocks of eight columns, for its middle in
    /// column 2, 3, 4 and 5, between rows without darkness.
    blocks: [[[f64; 8]; STAMP_ROWS]; 4],
    max_steps: usize,
}

/// Rows in [`Rules::blocks`]: the five of the stamp between those of blocks
/// that start up to three rows above or end below them.
const STAMP_ROWS: usize = 11;

impl Rules {
    fn new(s: &Settings) -> Self {
        let dir = s.directionality as f64 / 100.0;
        let degrees = |v: f64| v * std::f64::consts::PI / 180.0;
        let stamp: Vec<_> = erase_stamp()
            .into_iter()
            .map(|(dy, dx, w)| (dy, dx, ERASE * w))
            .collect();
        let mut blocks = [[[0.0; 8]; STAMP_ROWS]; 4];
        for (shift, block) in blocks.iter_mut().enumerate() {
            for &(dy, dx, w) in &stamp {
                block[(5 + dy) as usize][(2 + dx) as usize + shift] = w;
            }
        }
        Self {
            first: Fan::new(24, 0.55, 0.9 * dir, |i| degrees(15.0 * i as f64), 0.0),
            next: Fan::new(
                13,
                0.6,
                0.8 * dir,
                |i| degrees(-65.0 + (130.0 / 12.0) * i as f64),
                degrees(65.0),
            ),
            stamp,
            blocks,
            max_steps: ((BASE_MAX_STEPS as f64 * s.max_length as f64).round() as usize).max(1),
        }
    }
}

impl Fields {
    /// Probe score of the heading with the given sine and cosine from `pos`
    /// (y, x): the weighted residual sampled at the three probe distances
    /// ahead.
    fn probe(&self, pos: [f64; 2], [sin, cos]: [f64; 2]) -> f64 {
        let mut s = 0.0f64;
        for k in 0..3 {
            let t = PROBE_T[k] * STEP;
            let (y, x) = (pos[0] + t * sin, pos[1] + t * cos);
            s += PROBE_W[k] * sample_bilinear(|i| self.resid[i], self.fw, self.fh, y, x);
        }
        s
    }

    /// The contour axis and the coherence at `pos`.
    fn grain_at(&self, pos: [f64; 2]) -> [f64; 2] {
        if self.grain.is_empty() {
            return [0.0; 2];
        }
        [0, 1].map(|c| sample_bilinear(|i| self.grain[i][c], self.fw, self.fh, pos[0], pos[1]))
    }

    /// The best one of the `lanes` of the fan around `heading`, or none if
    /// it is not good enough.
    fn best<const N: usize>(
        &self,
        fan: &Fan<N>,
        lanes: impl Iterator<Item = usize>,
        pos: [f64; 2],
        heading: f64,
        [axis, coherence]: [f64; 2],
    ) -> Option<usize> {
        let along = ae_detmath::sin_cos(axis);
        let (mut best, mut at) = (-1.0e9f64, None);
        for i in lanes {
            let (sin, cos) = ae_detmath::sin_cos(heading + fan.turns[i]);
            let align = cos * along.1 + sin * along.0;
            let score = self.probe(pos, [sin, cos])
                * (fan.plain + fan.aligned * coherence * align * align)
                - fan.cost[i];
            if score > best {
                (best, at) = (score, Some(i));
            }
        }
        at.filter(|_| best >= MIN_SCORE)
    }

    /// Takes the darkness of `stamp` at `middle` away, without a limit.
    fn stamp(&mut self, [y, x]: [i64; 2], stamp: &[(i64, i64, f64)], dirty: &mut Dirty) {
        for &(dy, dx, w) in stamp {
            let y = (y + dy).clamp(0, self.fh as i64 - 1) as usize;
            let x = (x + dx).clamp(0, self.fw as i64 - 1) as usize;
            self.resid[y * self.fw + x] -= w;
            dirty.mark(y, x);
        }
    }

    /// Makes the darkness that stamps have taken too much of 0.
    fn settle(&mut self, [y, x]: [i64; 2], stamp: &[(i64, i64, f64)]) {
        for &(dy, dx, _) in stamp {
            let y = (y + dy).clamp(0, self.fh as i64 - 1) as usize;
            let x = (x + dx).clamp(0, self.fw as i64 - 1) as usize;
            let v = &mut self.resid[y * self.fw + x];
            if *v < 0.0 {
                *v = 0.0;
            }
            self.near[y * self.fw + x] = *v as f32;
        }
    }

    /// Erase one stamp centred at the field pixel `middle`, clamping the
    /// result at 0 immediately (the prototype's speck / failed-seed path,
    /// `np.maximum(resid - erase * w, 0)`).
    fn erase_stamp(&mut self, middle: [i64; 2], stamp: &[(i64, i64, f64)], dirty: &mut Dirty) {
        for one in stamp {
            let one = std::slice::from_ref(one);
            self.stamp(middle, one, dirty);
            self.settle(middle, one);
        }
    }

    /// Erase around the segment with the given stamp middles (the
    /// prototype's `subtract.at` over 4 sample points, clipped at 0 once the
    /// whole segment is applied).
    fn erase_segment(
        &mut self,
        middles: &[[i64; 2]; 4],
        stamp: &[(i64, i64, f64)],
        dirty: &mut Dirty,
    ) {
        for &middle in middles {
            self.stamp(middle, stamp, dirty);
        }
        for &middle in middles {
            self.settle(middle, stamp);
        }
    }

    /// Whether a line can go to `pos`: one field pixel inside the border.
    #[inline(always)]
    fn inside(&self, [y, x]: [f64; 2]) -> bool {
        1.0 <= y && y < (self.fh - 1) as f64 && 1.0 <= x && x < (self.fw - 1) as f64
    }
}

/// The tiles whose peak may have changed.
struct Dirty {
    tiles: Vec<bool>,
    across: usize,
}

impl Dirty {
    #[inline(always)]
    fn mark(&mut self, y: usize, x: usize) {
        self.tiles[y / TILE * self.across + x / TILE] = true;
    }
}

/// The darkest remaining pixel (first maximum in row-major order, as
/// np.argmax), if it is dark enough. The residual only ever falls, so a peak
/// that is not up to date stands before the true one: only the tiles that
/// come first are searched again.
fn next_seed(peaks: &mut BinaryHeap<Peak>, f: &Fields, dirty: &mut Dirty) -> Option<usize> {
    loop {
        let mut top = peaks.peek_mut()?;
        let Reverse(index) = top.1;
        let index = index as usize;
        let tile = index / f.fw / TILE * dirty.across + index % f.fw / TILE;
        if !std::mem::take(&mut dirty.tiles[tile]) {
            return Some(index);
        }
        let new = peak(&f.resid, f.fw, index);
        if f64::from_bits(new.0) < START_THRESH {
            PeekMut::pop(top);
        } else if *top != new {
            *top = new;
        }
    }
}

/// The lines in field coordinates (y, x), one after the other, and where
/// each of them ends.
#[derive(Clone, Debug, Default, PartialEq)]
struct Lines {
    points: Vec<[f64; 2]>,
    ends: Vec<usize>,
}

/// Grow at most `max_lines` lines on the fields.
fn grow_lines(f: &mut Fields, s: &Settings, max_lines: usize) -> Lines {
    let rules = Rules::new(s);
    let mut lines = Lines::default();
    let mut peaks = BinaryHeap::from(std::mem::take(&mut f.peaks));
    let across = f.fw.div_ceil(TILE);
    let mut dirty = Dirty {
        tiles: vec![false; across * f.fh.div_ceil(TILE)],
        across,
    };
    for _ in 0..max_lines {
        let Some(seed) = next_seed(&mut peaks, f, &mut dirty) else {
            break;
        };
        let seed = [seed / f.fw, seed % f.fw];
        for next in peaks.as_slice().iter().take(3).skip(1) {
            let index = next.1 .0 as usize;
            kernels::expect(f, [(index / f.fw) as f64, (index % f.fw) as f64]);
        }
        let start = lines.points.len();
        lines.points.push(seed.map(|v| v as f64));
        kernels::grow(f, &rules, &mut dirty, &mut lines.points);
        if lines.points.len() >= start + 2 {
            lines.ends.push(lines.points.len());
        } else {
            // An isolated dark speck, or a seed that could not grow even one
            // step (e.g. it sits at the border and its best heading points
            // outward): erase a stamp at the seed itself, otherwise it would
            // be reseeded forever.
            lines.points.truncate(start);
            f.erase_stamp(seed.map(|v| v as i64), &rules.stamp, &mut dirty);
        }
    }
    lines
}

// ---------------------------------------------------------------------------
// Rasterization

/// Distance from point `p` to the segment `a -> b`.
fn point_segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (ex, ey) = (a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
    (ex * ex + ey * ey).sqrt()
}

/// A straight piece of a line, in pixels (x, y).
#[derive(Clone, Copy, Debug)]
struct Segment {
    a: [f64; 2],
    b: [f64; 2],
}

impl Segment {
    /// The pixels from the first to the last one that the segment can cover
    /// along an axis of `n` pixels.
    #[inline(always)]
    fn extent(&self, axis: usize, radius: f64, n: usize) -> (i64, i64) {
        let (a, b) = (self.a[axis], self.b[axis]);
        // Not negative before the radius is taken off, so this truncation
        // is the floor or 0; one more than the ceiling is no harm.
        (
            (a.min(b) - radius).max(0.0) as i64,
            ((a.max(b) + radius) as i64 + 1).min(n as i64 - 1),
        )
    }
}

/// Rows of the frame that are drawn as one work item.
const BAND: usize = 32;

/// Radius from which on a capsule has all pixels of its spine: they are at
/// most half a pixel's diagonal away.
const COVERS_SPINE: f64 = 0.7072;

/// Rasterize the lines into a bit per pixel, the lowest bit of a byte first:
/// 1 where a line covers the pixel centre. Each segment is drawn as a capsule
/// of radius `pen_width / 2`; a 1-px spine is always stamped along the
/// segment so a sub-pixel pen still leaves a connected line. All lines have
/// the same ink, so their order does not matter.
fn rasterize(
    lines: &Lines,
    [ds_x, ds_y]: [usize; 2],
    w: usize,
    h: usize,
    pen_width: f64,
    workers: usize,
) -> Vec<u8> {
    // PIL's wide line covers a little less than the full capsule of
    // radius width / 2 (its polygon fill drops the outermost
    // half-covered centres); 0.93 of the radius matches the
    // prototype's ink coverage on the test images.
    let radius = pen_width / 2.0 * 0.93;
    let mut bands: Vec<Vec<Segment>> = vec![Vec::new(); h.div_ceil(BAND)];
    let mut start = 0;
    for &end in &lines.ends {
        let points = &lines.points[start..end];
        start = end;
        for (p, q) in points.iter().zip(&points[1..]) {
            let [a, b] = [p, q].map(|&[y, x]| [x * ds_x as f64, y * ds_y as f64]);
            let s = Segment { a, b };
            let (y0, y1) = s.extent(1, radius, h);
            for band in &mut bands[y0 as usize / BAND..=y1 as usize / BAND] {
                band.push(s);
            }
        }
    }
    let stride = w.div_ceil(8);
    let mut ink = vec![0u8; stride * h];
    par_rows(&mut ink, stride, BAND, workers, |first, ink| {
        kernels::draw(&bands[first / BAND], radius, first, w, h, ink);
    });
    ink
}

// ---------------------------------------------------------------------------
// Render

/// The sketch, waiting for the frame's alpha and, with Mix, for its colours.
pub struct Drawing {
    /// Bytes of a row of `ink`.
    stride: usize,
    /// A bit per pixel (see [`rasterize`]). Empty if Mix is 0: then the frame
    /// stays as it is.
    ink: Vec<u8>,
    /// Shares of the original and of the sketch.
    shares: [f64; 2],
}

/// The grey of the paper and of the ink.
const GREYS: [f32; 2] = [1.0, (1.0 - INK_VALUE as f32 as f64) as f32];

/// Sketches the `w` x `h` frame `source`.
pub fn draw(settings: Settings, source: Source, w: usize, h: usize, workers: usize) -> Drawing {
    let s = settings.sanitized();
    let workers = workers.max(1);
    let m = s.mix as f64 / 100.0;
    let mut drawing = Drawing {
        stride: w.div_ceil(8),
        ink: Vec::new(),
        shares: [1.0 - m, m],
    };
    // Mix at 0% is the identity, exactly.
    if w == 0 || h == 0 || s.mix <= 0.0 {
        return drawing;
    }
    let max_lines = (BASE_MAX_LINES as f64 * s.density as f64).round() as usize;
    if max_lines == 0 {
        drawing.ink = vec![0; drawing.stride * h];
        return drawing;
    }
    let dark = dark_field(source, w, h, workers);
    let mut fields = build_fields(&dark, s.directionality > 0.0, workers);
    let scale = [dark.ds_x, dark.ds_y];
    drop(dark);
    let lines = grow_lines(&mut fields, &s, max_lines);
    drawing.ink = rasterize(&lines, scale, w, h, s.pen_width as f64, workers);
    drawing
}

impl Drawing {
    fn mix(&self, p: &mut [f32; 4], inked: bool) {
        let grey = GREYS[inked as usize] as f64;
        let [rest, m] = self.shares;
        for c in &mut p[..3] {
            *c = (*c as f64 * rest + grey * m) as f32;
        }
    }

    /// Turns row `y` of the frame into row `y` of the result: the sketched
    /// grey, blended from the original by Mix.
    pub fn paint_row(&self, y: usize, row: &mut [[f32; 4]]) {
        for p in row.iter_mut() {
            *p = clean(*p);
        }
        if self.ink.is_empty() {
            return;
        }
        let ink = &self.ink[y * self.stride..][..self.stride];
        for (x, p) in row.iter_mut().enumerate() {
            self.mix(p, ink[x / 8] >> (x % 8) & 1 != 0);
        }
    }

    /// [`Drawing::paint_row`] of premultiplied BGRA8 pixels.
    pub fn paint_row_bgra8(&self, y: usize, row: &mut [u8]) {
        let ink = self.ink.get(y * self.stride..).unwrap_or(&[]);
        let done = kernels::paint_row_bgra8(ink, self.shares, row);
        for (x, px) in row.chunks_exact_mut(4).enumerate().skip(done) {
            let mut p = [from_bgra8([px[0], px[1], px[2], px[3]])];
            if let Some(ink) = ink.get(x / 8) {
                self.mix(&mut p[0], ink >> (x % 8) & 1 != 0);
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

/// `region` of the result. The line layout depends on the whole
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

/// [`render`] with up to `workers` threads, whose number changes nothing: the
/// greedy growth itself is sequential.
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

/// The hot loops, designed in `blood/effects/30_sketchlines/sketchlines.blood`.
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

    /// Darkness of a row of premultiplied BGRA8 pixels.
    pub fn darkness_bgra8(bytes: &[u8], row: &mut [f64]) {
        assert_eq!(bytes.len(), 4 * row.len());
        on_avx2!(avx2::darkness_bgra8(bytes, row));
        plain::darkness_bgra8(bytes, row)
    }

    /// The blurred values at the even places of a row, given with four values
    /// more on both sides. `lanes` is room for the values at even and at odd
    /// places.
    pub fn blur_even(
        padded: &[f64],
        lanes: &mut [Vec<f64>; 2],
        weights: &[f64; 9],
        out: &mut [f64],
    ) {
        on_avx2!(avx2::blur_even(padded, lanes, weights, out));
        plain::blur_even(padded, lanes, weights, out)
    }

    /// Blurs a row, given with `N / 2` values more on both sides.
    pub fn blur_across<const N: usize>(padded: &[f64], weights: &[f64; N], out: &mut [f64]) {
        on_avx2!(avx2::blur_across(padded, weights, out));
        plain::blur_across(padded, weights, out)
    }

    /// The weighted sum of the rows.
    pub fn blur_down<const N: usize>(rows: &[&[f64]; N], weights: &[f64; N], out: &mut [f64]) {
        on_avx2!(avx2::blur_down(rows, weights, out));
        plain::blur_down(rows, weights, out)
    }

    /// [`super::gradient_products`] for all but the ends of the row.
    pub fn gradient_products(
        row: &[f64],
        up: &[f64],
        down: &[f64],
        part: f64,
        out: [&mut [f64]; 3],
    ) {
        on_avx2!(avx2::gradient_products(row, up, down, part, out));
        plain::gradient_products(row, up, down, part, out)
    }

    /// The contour axis (the lowest-variance one) and the coherence of the
    /// tensors of a row.
    pub fn orient(xx: &[f64], xy: &[f64], yy: &[f64], out: &mut [[f64; 2]]) {
        assert!(xx.len() == out.len() && xy.len() == out.len() && yy.len() == out.len());
        on_avx2!(avx2::orient(xx, xy, yy, out));
        plain::orient(xx, xy, yy, out)
    }

    /// The largest value of the `n` columns from `x0` on and the index of the
    /// first pixel that has it. No value is negative.
    pub fn peak(rows: &[f64], fw: usize, x0: usize, n: usize) -> (f64, usize) {
        assert!(rows.len() % fw == 0 && x0 + n <= fw && n > 0);
        on_avx2!(avx2::peak(rows, fw, x0, n));
        plain::peak(rows, fw, x0, n)
    }

    /// Asks for the parts of the fields that a line from `seed` needs.
    #[allow(unused_variables)]
    pub fn expect(f: &Fields, seed: [f64; 2]) {
        on_avx2!(avx2::expect(f, seed, [0.0; 2]));
    }

    /// Grows a line from the last one of `points`, the seed: at each step the
    /// heading that covers the most residual darkness wins, and the segment
    /// to the next point erases the residual under it. Adds the points.
    pub fn grow(f: &mut Fields, rules: &Rules, dirty: &mut Dirty, points: &mut Vec<[f64; 2]>) {
        assert_eq!(f.resid.len(), f.fw * f.fh);
        assert_eq!(f.near.len(), f.fw * (f.fh + 1) + 1);
        assert!(f.grain.is_empty() || f.grain.len() == f.fw * f.fh);
        on_avx2!(avx2::grow(f, rules, dirty, points));
        plain::grow(f, rules, dirty, points)
    }

    /// Draws the part of the segments that is in the rows of `ink`, which
    /// begin with row `first`. Bits outside of the frame mean nothing.
    pub fn draw(
        segments: &[Segment],
        radius: f64,
        first: usize,
        w: usize,
        h: usize,
        ink: &mut [u8],
    ) {
        assert_eq!(ink.len() % w.div_ceil(8), 0);
        on_avx2!(avx2::draw(segments, radius, first, w, h, ink));
        plain::draw(segments, radius, first, w, h, ink)
    }

    /// Paints the first pixels of a row, returns their number.
    #[allow(unused_variables)]
    pub fn paint_row_bgra8(ink: &[u8], shares: [f64; 2], row: &mut [u8]) -> usize {
        on_avx2!(avx2::paint_row_bgra8(ink, shares, row));
        0
    }

    pub mod plain {
        use super::*;

        /// Values that are summed at a time.
        const LANES: usize = 8;

        pub fn darkness_bgra8(bytes: &[u8], row: &mut [f64]) {
            for (to, p) in row.iter_mut().zip(bytes.chunks_exact(4)) {
                let p = from_bgra8([p[0], p[1], p[2], p[3]]);
                *to = darkness([p[0] as f64, p[1] as f64, p[2] as f64]);
            }
        }

        /// `out[x]` is the sum of `weights[tap] * taps[tap][x]`, added up in
        /// the order of the taps.
        #[inline(always)]
        fn sums<const N: usize>(taps: [&[f64]; N], weights: &[f64; N], out: &mut [f64]) {
            let n = out.len();
            let taps = taps.map(|t| &t[..n]);
            let mut x = 0;
            while x + LANES <= n {
                let mut sum = [0.0; LANES];
                for (tap, w) in taps.iter().zip(weights) {
                    let tap: &[f64; LANES] = tap[x..x + LANES].try_into().unwrap();
                    for (s, v) in sum.iter_mut().zip(tap) {
                        *s += w * v;
                    }
                }
                out[x..x + LANES].copy_from_slice(&sum);
                x += LANES;
            }
            for x in x..n {
                let mut sum = 0.0;
                for (tap, w) in taps.iter().zip(weights) {
                    sum += w * tap[x];
                }
                out[x] = sum;
            }
        }

        #[inline(always)]
        pub fn blur_across<const N: usize>(padded: &[f64], weights: &[f64; N], out: &mut [f64]) {
            sums(std::array::from_fn(|tap| &padded[tap..]), weights, out);
        }

        #[inline(always)]
        pub fn blur_down<const N: usize>(rows: &[&[f64]; N], weights: &[f64; N], out: &mut [f64]) {
            sums(*rows, weights, out);
        }

        #[inline(always)]
        pub fn blur_even(
            padded: &[f64],
            lanes: &mut [Vec<f64>; 2],
            weights: &[f64; 9],
            out: &mut [f64],
        ) {
            let [even, odd] = lanes;
            for ((p, even), odd) in padded.chunks(2).zip(even.iter_mut()).zip(odd.iter_mut()) {
                *even = p[0];
                *odd = p.get(1).copied().unwrap_or(0.0);
            }
            let taps = std::array::from_fn(|tap| match tap % 2 {
                0 => &even[tap / 2..],
                _ => &odd[tap / 2..],
            });
            sums(taps, weights, out);
        }

        #[inline(always)]
        pub fn gradient_products(
            row: &[f64],
            up: &[f64],
            down: &[f64],
            part: f64,
            [xx, xy, yy]: [&mut [f64]; 3],
        ) {
            let n = row.len();
            let (up, down) = (&up[..n], &down[..n]);
            let (xx, xy, yy) = (&mut xx[..n], &mut xy[..n], &mut yy[..n]);
            for x in 1..n.max(1) - 1 {
                let gx = (row[x + 1] - row[x - 1]) / 2.0;
                let gy = (down[x] - up[x]) / part;
                xx[x] = gx * gx;
                xy[x] = gx * gy;
                yy[x] = gy * gy;
            }
        }

        pub fn orient(xx: &[f64], xy: &[f64], yy: &[f64], out: &mut [[f64; 2]]) {
            for (x, to) in out.iter_mut().enumerate() {
                let (xx, xy, yy) = (xx[x], xy[x], yy[x]);
                let theta = 0.5 * ae_detmath::atan2(2.0 * xy, xx - yy);
                let trace = xx + yy;
                let d = xx - yy;
                let spread = (d * d + 4.0 * xy * xy).max(0.0).sqrt();
                *to = [
                    theta + std::f64::consts::FRAC_PI_2,
                    if trace > 1e-12 {
                        (spread / (trace + 1e-12)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                ];
            }
        }

        pub fn peak(rows: &[f64], fw: usize, x0: usize, n: usize) -> (f64, usize) {
            let (mut best, mut at) = (f64::NEG_INFINITY, 0);
            for (y, row) in rows.chunks_exact(fw).enumerate() {
                for (x, &v) in row[x0..x0 + n].iter().enumerate() {
                    if v > best {
                        (best, at) = (v, y * fw + x0 + x);
                    }
                }
            }
            (best, at)
        }

        pub fn grow(f: &mut Fields, rules: &Rules, dirty: &mut Dirty, points: &mut Vec<[f64; 2]>) {
            let mut pos = *points.last().expect("a seed");
            let Some(turn) = f.best(&rules.first, 0..24, pos, 0.0, f.grain_at(pos)) else {
                return;
            };
            let mut heading = rules.first.turns[turn];
            for _step in 0..rules.max_steps {
                let (sin, cos) = ae_detmath::sin_cos(heading);
                let new = [pos[0] + STEP * sin, pos[1] + STEP * cos];
                if !f.inside(new) {
                    break;
                }
                f.erase_segment(&middles(pos, new), &rules.stamp, dirty);
                pos = new;
                points.push(pos);
                let Some(turn) = f.best(&rules.next, 0..13, pos, heading, f.grain_at(pos)) else {
                    break;
                };
                heading += rules.next.turns[turn];
            }
        }

        /// The pixels whose stamps erase the segment `pos -> new`.
        fn middles(pos: [f64; 2], new: [f64; 2]) -> [[i64; 2]; 4] {
            std::array::from_fn(|k| {
                let t = k as f64 / 3.0;
                std::array::from_fn(|i| round_half_even(pos[i] + t * (new[i] - pos[i])))
            })
        }

        pub fn draw(
            segments: &[Segment],
            radius: f64,
            first: usize,
            w: usize,
            h: usize,
            ink: &mut [u8],
        ) {
            let stride = w.div_ceil(8);
            let rows = first as i64..(first + ink.len() / stride) as i64;
            let mut set = |y: i64, x: i64| {
                ink[(y - rows.start) as usize * stride + x as usize / 8] |= 1 << (x % 8)
            };
            for s in segments {
                let (x0, x1) = s.extent(0, radius, w);
                let (y0, y1) = s.extent(1, radius, h);
                for y in y0.max(rows.start)..(y1 + 1).min(rows.end) {
                    for x in x0..=x1 {
                        if point_segment_distance([x as f64, y as f64], s.a, s.b) <= radius {
                            set(y, x);
                        }
                    }
                }
                if radius >= COVERS_SPINE {
                    continue;
                }
                for [x, y] in spine(s) {
                    if (0..w as i64).contains(&x) && (0..h as i64).contains(&y) && rows.contains(&y)
                    {
                        set(y, x);
                    }
                }
            }
        }

        /// The nearest pixels of dense samples of the segment.
        pub fn spine(s: &Segment) -> impl Iterator<Item = [i64; 2]> + '_ {
            let d = [s.b[0] - s.a[0], s.b[1] - s.a[1]];
            let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
            let n = (len / 0.5).ceil() as usize;
            (0..=n).map(move |i| {
                let t = if n == 0 { 0.0 } else { i as f64 / n as f64 };
                [0, 1].map(|c| round_half_even(s.a[c] + t * d[c]))
            })
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod avx2 {
        use super::*;
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2")]
        pub fn darkness_bgra8(bytes: &[u8], row: &mut [f64]) {
            use ae_plugin_kit::host_pixels::lanes::decode;
            let done = row.len() / 8 * 8;
            let one = _mm256_set1_pd(1.0);
            let weights = [0.299, 0.587, 0.114].map(|v| _mm256_set1_pd(v));
            let half = |p: [__m128; 3]| {
                let [r, g, b] = p.map(|v| _mm256_cvtps_pd(v));
                let sum = _mm256_add_pd(_mm256_mul_pd(weights[0], r), _mm256_mul_pd(weights[1], g));
                _mm256_sub_pd(one, _mm256_add_pd(sum, _mm256_mul_pd(weights[2], b)))
            };
            for (to, px) in row.chunks_exact_mut(8).zip(bytes.chunks_exact(32)) {
                let [r, g, b, _] = decode(px);
                let low = half([r, g, b].map(|v| _mm256_castps256_ps128(v)));
                let high = half([r, g, b].map(|v| _mm256_extractf128_ps::<1>(v)));
                // SAFETY: eight values.
                unsafe {
                    _mm256_storeu_pd(to.as_mut_ptr(), low);
                    _mm256_storeu_pd(to.as_mut_ptr().add(4), high);
                }
            }
            plain::darkness_bgra8(&bytes[4 * done..], &mut row[done..]);
        }

        #[target_feature(enable = "avx2")]
        pub fn blur_even(
            padded: &[f64],
            lanes: &mut [Vec<f64>; 2],
            weights: &[f64; 9],
            out: &mut [f64],
        ) {
            plain::blur_even(padded, lanes, weights, out)
        }

        #[target_feature(enable = "avx2")]
        pub fn blur_across<const N: usize>(padded: &[f64], weights: &[f64; N], out: &mut [f64]) {
            plain::blur_across(padded, weights, out)
        }

        #[target_feature(enable = "avx2")]
        pub fn blur_down<const N: usize>(rows: &[&[f64]; N], weights: &[f64; N], out: &mut [f64]) {
            plain::blur_down(rows, weights, out)
        }

        #[target_feature(enable = "avx2")]
        pub fn gradient_products(
            row: &[f64],
            up: &[f64],
            down: &[f64],
            part: f64,
            out: [&mut [f64]; 3],
        ) {
            plain::gradient_products(row, up, down, part, out)
        }

        #[target_feature(enable = "avx2")]
        pub fn orient(xx: &[f64], xy: &[f64], yy: &[f64], out: &mut [[f64; 2]]) {
            let set = |v: f64| _mm256_set1_pd(v);
            let zero = _mm256_setzero_pd();
            let done = out.len() / 4 * 4;
            for x in (0..done).step_by(4) {
                // SAFETY: four values of each, of the lengths that `orient`
                // checks.
                let [xx, xy, yy] =
                    unsafe { [xx, xy, yy].map(|v| _mm256_loadu_pd(v.as_ptr().add(x))) };
                let d = _mm256_sub_pd(xx, yy);
                let theta = ae_detmath::x4::avx2::atan2(_mm256_mul_pd(set(2.0), xy), d);
                let axis = _mm256_add_pd(
                    _mm256_mul_pd(set(0.5), theta),
                    set(std::f64::consts::FRAC_PI_2),
                );
                let trace = _mm256_add_pd(xx, yy);
                let spread = _mm256_add_pd(
                    _mm256_mul_pd(d, d),
                    _mm256_mul_pd(_mm256_mul_pd(set(4.0), xy), xy),
                );
                let part = _mm256_div_pd(_mm256_sqrt_pd(spread), _mm256_add_pd(trace, set(1e-12)));
                let coherence = _mm256_and_pd(
                    _mm256_min_pd(part, set(1.0)),
                    _mm256_cmp_pd::<_CMP_GT_OQ>(trace, set(1e-12)),
                );
                let coherence = _mm256_max_pd(coherence, zero);
                let (even, odd) = (
                    _mm256_unpacklo_pd(axis, coherence),
                    _mm256_unpackhi_pd(axis, coherence),
                );
                // SAFETY: four pairs.
                unsafe {
                    let to = out.as_mut_ptr().add(x).cast::<f64>();
                    _mm256_storeu_pd(to, _mm256_permute2f128_pd::<0x20>(even, odd));
                    _mm256_storeu_pd(to.add(4), _mm256_permute2f128_pd::<0x31>(even, odd));
                }
            }
            plain::orient(&xx[done..], &xy[done..], &yy[done..], &mut out[done..]);
        }

        #[target_feature(enable = "avx2")]
        pub fn peak(rows: &[f64], fw: usize, x0: usize, n: usize) -> (f64, usize) {
            if n != TILE {
                return plain::peak(rows, fw, x0, n);
            }
            let mut best = [_mm256_setzero_pd(); 4];
            for row in rows.chunks_exact(fw) {
                let row = &row[x0..x0 + TILE];
                for (i, best) in best.iter_mut().enumerate() {
                    // SAFETY: inside the 16 values.
                    *best =
                        _mm256_max_pd(*best, unsafe { _mm256_loadu_pd(row.as_ptr().add(4 * i)) });
                }
            }
            let all = _mm256_max_pd(
                _mm256_max_pd(best[0], best[1]),
                _mm256_max_pd(best[2], best[3]),
            );
            let two = _mm_max_pd(_mm256_castpd256_pd128(all), _mm256_extractf128_pd::<1>(all));
            let all = _mm256_broadcastsd_pd(_mm_max_pd(two, _mm_unpackhi_pd(two, two)));
            for (y, row) in rows.chunks_exact(fw).enumerate() {
                let row = &row[x0..x0 + TILE];
                let mut same = 0;
                for i in 0..4 {
                    // SAFETY: inside the 16 values.
                    let v = unsafe { _mm256_loadu_pd(row.as_ptr().add(4 * i)) };
                    same |= _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(v, all)) << (4 * i);
                }
                if same != 0 {
                    let x = x0 + same.trailing_zeros() as usize;
                    return (_mm256_cvtsd_f64(all), y * fw + x);
                }
            }
            unreachable!("one of the values is the largest")
        }

        /// What two scores in single precision can differ by if the true ones
        /// do not: the probes are up to 7 px from the pixel of the position,
        /// so a sample is not farther than 3e-6 px from its true place, and
        /// no pixel is more than 1 above the next. That is less than 1e-5 of
        /// a score; the rest is reserve.
        const MARGIN: f32 = 5.0e-5;

        /// The best heading of the fan (see [`Fields::best`]) around the one
        /// with the given sine and cosine. The scores in single precision
        /// decide, unless they are too close.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn best<const N: usize>(
            f: &Fields,
            fan: &Fan<N>,
            pos: [f64; 2],
            heading: f64,
            [sin, cos]: [f64; 2],
        ) -> Option<usize> {
            let grain = grain_at(f, pos);
            let (along_sin, along_cos) = {
                let (s, c) = ae_detmath::x4::avx2::sin_cos(_mm256_set1_pd(grain[0]));
                (_mm256_cvtsd_f64(s), _mm256_cvtsd_f64(c))
            };
            let set = |v: f64| _mm256_set1_ps(v as f32);
            let (sin, cos) = (set(sin), set(cos));
            let along = [set(along_sin), set(along_cos)];
            let (plain, aligned) = (set(fan.plain), set(fan.aligned * grain[1]));
            // The pixel of the position, and the field's border from there.
            let base = [pos[0] as i64, pos[1] as i64];
            let part = [0, 1].map(|i| set(pos[i] - base[i] as f64));
            let low = [0, 1].map(|i| _mm256_set1_ps(-base[i] as f32));
            let high = [f.fh, f.fw];
            let high = [0, 1].map(|i| _mm256_set1_ps((high[i] as i64 - 1 - base[i]) as f32));
            let across = _mm256_set1_epi32(f.fw as i32);
            // SAFETY: the position is inside of the field.
            let origin = unsafe {
                f.near
                    .as_ptr()
                    .add(base[0] as usize * f.fw + base[1] as usize)
            };

            let mut scores = [_mm256_setzero_ps(); 3];
            for (i, score) in scores.iter_mut().enumerate().take(N / 8) {
                // SAFETY: `N` is a multiple of 8.
                let [turn_sin, turn_cos, cost] = unsafe {
                    [&fan.sin, &fan.cos, &fan.cost_near]
                        .map(|v| _mm256_loadu_ps(v.as_ptr().add(8 * i)))
                };
                let way = [
                    _mm256_add_ps(_mm256_mul_ps(sin, turn_cos), _mm256_mul_ps(cos, turn_sin)),
                    _mm256_sub_ps(_mm256_mul_ps(cos, turn_cos), _mm256_mul_ps(sin, turn_sin)),
                ];
                let mut sum = _mm256_setzero_ps();
                for k in 0..3 {
                    let t = set(PROBE_T[k] * STEP);
                    let at = [0, 1].map(|i| {
                        let v = _mm256_add_ps(part[i], _mm256_mul_ps(t, way[i]));
                        _mm256_min_ps(_mm256_max_ps(v, low[i]), high[i])
                    });
                    let floor = at.map(|v| _mm256_floor_ps(v));
                    let [ty, tx] = [0, 1].map(|i| _mm256_sub_ps(at[i], floor[i]));
                    let [y, x] = floor.map(|v| _mm256_cvttps_epi32(v));
                    let index = _mm256_add_epi32(_mm256_mullo_epi32(y, across), x);
                    // SAFETY: clamped to the field, which has a row and a
                    // value more.
                    let [top, below] =
                        unsafe { [pairs(origin, index), pairs(origin.add(f.fw), index)] };
                    let mix = |a, b, t| _mm256_add_ps(a, _mm256_mul_ps(t, _mm256_sub_ps(b, a)));
                    let sample = mix(mix(top[0], top[1], tx), mix(below[0], below[1], tx), ty);
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(set(PROBE_W[k]), sample));
                }
                let align = _mm256_add_ps(
                    _mm256_mul_ps(way[1], along[1]),
                    _mm256_mul_ps(way[0], along[0]),
                );
                let factor = _mm256_mul_ps(aligned, _mm256_mul_ps(align, align));
                let factor = _mm256_add_ps(plain, factor);
                *score = _mm256_sub_ps(_mm256_mul_ps(sum, factor), cost);
            }

            let mut top = scores[0];
            for score in &scores[1..N / 8] {
                top = _mm256_max_ps(top, *score);
            }
            let four = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps::<1>(top));
            let two = _mm_max_ps(four, _mm_movehl_ps(four, four));
            let top = _mm_cvtss_f32(_mm_max_ss(two, _mm_movehdup_ps(two)));
            const LEAST: f32 = MIN_SCORE as f32;
            if top < LEAST - MARGIN {
                return None;
            }
            let near = _mm256_set1_ps(top - MARGIN);
            let mut close = 0u32;
            for (i, score) in scores.iter().enumerate().take(N / 8) {
                let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(*score, near));
                close |= (mask as u32) << (8 * i);
            }
            if close & (close - 1) == 0 && top > LEAST + MARGIN {
                return Some(close.trailing_zeros() as usize);
            }
            let lanes = (0..N).filter(|i| close >> i & 1 != 0);
            f.best(fan, lanes, pos, heading, grain)
        }

        /// The values at the indices and those after them.
        ///
        /// # Safety
        /// They are readable.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn pairs(from: *const f32, index: __m256i) -> [__m256; 2] {
            // In the order that `shuffle_ps` undoes.
            let index = _mm256_permute4x64_epi64::<0b11_01_10_00>(index);
            let mut at = [0i32; 8];
            // SAFETY: as the caller guarantees.
            unsafe {
                _mm256_storeu_si256(at.as_mut_ptr().cast(), index);
                let two = |i: usize| {
                    let v = _mm_load_sd(from.offset(at[i] as isize).cast());
                    let v = _mm_loadh_pd(v, from.offset(at[i + 1] as isize).cast());
                    _mm_castpd_ps(v)
                };
                let a = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(two(0)), two(2));
                let b = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(two(4)), two(6));
                [
                    _mm256_shuffle_ps::<0b10_00_10_00>(a, b),
                    _mm256_shuffle_ps::<0b11_01_11_01>(a, b),
                ]
            }
        }

        /// [`Fields::grain_at`].
        #[inline]
        #[target_feature(enable = "avx2")]
        fn grain_at(f: &Fields, pos: [f64; 2]) -> [f64; 2] {
            if f.grain.is_empty() || !f.inside(pos) {
                return f.grain_at(pos);
            }
            let (y, x) = (pos[0] as usize, pos[1] as usize);
            let (ty, tx) = (pos[0] - y as f64, pos[1] - x as f64);
            // SAFETY: a position inside has pixels after it on both axes.
            let (top, below) = unsafe {
                let p = f.grain.as_ptr().add(y * f.fw + x).cast::<f64>();
                (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(2 * f.fw)))
            };
            let across = _mm256_setr_pd(1.0 - tx, 1.0 - tx, tx, tx);
            let mix = |row: __m256d| {
                let v = _mm256_mul_pd(row, across);
                _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd::<1>(v))
            };
            let v = _mm_add_pd(
                _mm_mul_pd(mix(top), _mm_set1_pd(1.0 - ty)),
                _mm_mul_pd(mix(below), _mm_set1_pd(ty)),
            );
            [_mm_cvtsd_f64(v), _mm_cvtsd_f64(_mm_unpackhi_pd(v, v))]
        }

        /// Asks for the parts of the fields that a line needs which goes on
        /// around `pos`.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub fn expect(f: &Fields, pos: [f64; 2], way: [f64; 2]) {
            let fetch =
                |p: *const u8, stride: usize, rows: std::ops::Range<isize>, bytes: isize| {
                    for y in rows {
                        // A hint: the address need not be valid.
                        let p = p.wrapping_offset(y * stride as isize);
                        _mm_prefetch::<_MM_HINT_T0>(p.cast());
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_offset(bytes).cast());
                    }
                };
            let at = |ahead: f64| {
                let y = (pos[0] + ahead * way[0]) as isize;
                (y * f.fw as isize + (pos[1] + ahead * way[1]) as isize) as isize
            };
            let near = f.near.as_ptr().wrapping_offset(at(4.0) - 5).cast();
            fetch(near, 4 * f.fw, -5..7, 40);
            let resid = f.resid.as_ptr().wrapping_offset(at(1.5) - 3).cast();
            fetch(resid, 8 * f.fw, -3..5, 56);
            let grain = f.grain.as_ptr().wrapping_offset(at(0.0)).cast();
            fetch(grain, 16 * f.fw, 0..2, 16);
        }

        #[target_feature(enable = "avx2")]
        pub fn grow(f: &mut Fields, rules: &Rules, dirty: &mut Dirty, points: &mut Vec<[f64; 2]>) {
            let mut pos = *points.last().expect("a seed");
            let Some(turn) = best(f, &rules.first, pos, 0.0, [0.0, 1.0]) else {
                return;
            };
            let mut heading = rules.first.turns[turn];
            for _step in 0..rules.max_steps {
                let (sin, cos) = ae_detmath::x4::avx2::sin_cos(_mm256_set1_pd(heading));
                let way = [_mm256_cvtsd_f64(sin), _mm256_cvtsd_f64(cos)];
                let new = [pos[0] + STEP * way[0], pos[1] + STEP * way[1]];
                if !f.inside(new) {
                    break;
                }
                expect(f, [new[0] + STEP * way[0], new[1] + STEP * way[1]], way);
                erase(f, rules, dirty, pos, new);
                pos = new;
                points.push(pos);
                let Some(turn) = best(f, &rules.next, pos, heading, way) else {
                    break;
                };
                heading += rules.next.turns[turn];
            }
        }

        /// Erases the residual under the segment `pos -> new`: a block of
        /// pixels that has its stamps, which are applied one after the other.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn erase(f: &mut Fields, rules: &Rules, dirty: &mut Dirty, pos: [f64; 2], new: [f64; 2]) {
            let t = _mm256_setr_pd(0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0);
            let middles = [0, 1].map(|i| {
                let way = _mm256_mul_pd(t, _mm256_set1_pd(new[i] - pos[i]));
                // Rounds halves to even.
                _mm256_cvtpd_epi32(_mm256_add_pd(_mm256_set1_pd(pos[i]), way))
            });
            let mut at = [[0i32; 4]; 2];
            for (at, v) in at.iter_mut().zip(middles) {
                // SAFETY: four values.
                unsafe { _mm_storeu_si128(at.as_mut_ptr().cast(), v) };
            }
            let [y, x] = at;
            // The middles go one way along each axis.
            let (y0, y1) = (y[0].min(y[3]) - 2, y[0].max(y[3]) + 2);
            let (x0, x1) = (x[0].min(x[3]) - 2, x[0].max(x[3]) + 2);
            if y0 < 0
                || x0 < 0
                || y1 >= f.fh as i32
                || x0 + 8 > f.fw as i32
                || y1 - y0 > 7
                || x1 - x0 > 7
            {
                let middles = std::array::from_fn(|i| [y[i] as i64, x[i] as i64]);
                return f.erase_segment(&middles, &rules.stamp, dirty);
            }
            let (top, left) = (y0 as usize, x0 as usize);
            for y in [top, y1 as usize] {
                dirty.mark(y, left);
                dirty.mark(y, x1 as usize);
            }
            let rows = (y1 - y0) as usize + 1;
            // SAFETY: the block is in the field, `rows` is at most 8, and the
            // stamps start up to three rows and columns after the block.
            unsafe {
                let stamps: [*const f64; 4] = std::array::from_fn(|i| {
                    let (down, right) = ((y[i] - 2 - y0) as usize, (x[i] - 2 - x0) as usize);
                    rules
                        .blocks
                        .as_ptr()
                        .add(right)
                        .cast::<f64>()
                        .add(8 * (3 - down))
                });
                let mut resid = f.resid.as_mut_ptr().add(top * f.fw + left);
                let mut near = f.near.as_mut_ptr().add(top * f.fw + left);
                for row in 0..rows {
                    let half = [0, 4].map(|x| {
                        let mut v = _mm256_loadu_pd(resid.add(x));
                        for stamp in stamps {
                            v = _mm256_sub_pd(v, _mm256_loadu_pd(stamp.add(8 * row + x)));
                        }
                        let v = _mm256_max_pd(v, _mm256_setzero_pd());
                        _mm256_storeu_pd(resid.add(x), v);
                        _mm256_cvtpd_ps(v)
                    });
                    _mm256_storeu_ps(near, _mm256_set_m128(half[1], half[0]));
                    resid = resid.add(f.fw);
                    near = near.add(f.fw);
                }
            }
        }

        #[target_feature(enable = "avx2")]
        pub fn draw(
            segments: &[Segment],
            radius: f64,
            first: usize,
            w: usize,
            h: usize,
            ink: &mut [u8],
        ) {
            let stride = w.div_ceil(8);
            let rows = first as i64..(first + ink.len() / stride) as i64;
            let set = |v: f64| _mm256_set1_ps(v as f32);
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let steps = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
            // Squared distances in single precision, of pixels that are not
            // farther than a block and the radius from the segment, are off
            // by less than this. In between the true distance decides.
            let reach = radius + 16.0;
            let margin = 1.0e-5 * reach * reach;
            let (sure, maybe) = (set(radius * radius - margin), set(radius * radius + margin));
            for s in segments {
                let (x0, x1) = s.extent(0, radius, w);
                let (y0, y1) = s.extent(1, radius, h);
                let (dx, dy) = (s.b[0] - s.a[0], s.b[1] - s.a[1]);
                let len2 = dx * dx + dy * dy;
                let part = if len2 > 0.0 { 1.0 / len2 } else { 0.0 };
                let (along_x, along_y) = (set(dx * part), set(dy * part));
                let (dx, dy) = (set(dx), set(dy));
                for block in x0 / 8..=x1 / 8 {
                    let qx = _mm256_add_ps(set((8 * block) as f64 - s.a[0]), steps);
                    let tx = _mm256_mul_ps(qx, along_x);
                    for y in y0.max(rows.start)..(y1 + 1).min(rows.end) {
                        let qy = set(y as f64 - s.a[1]);
                        let t = _mm256_add_ps(tx, _mm256_mul_ps(qy, along_y));
                        let t = _mm256_min_ps(_mm256_max_ps(t, zero), one);
                        let ex = _mm256_sub_ps(_mm256_mul_ps(t, dx), qx);
                        let ey = _mm256_sub_ps(_mm256_mul_ps(t, dy), qy);
                        let d = _mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey));
                        let mut bits =
                            _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d, sure)) as u32;
                        let wide = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d, maybe)) as u32;
                        let mut unsure = wide & !bits;
                        while unsure != 0 {
                            let x = 8 * block + unsure.trailing_zeros() as i64;
                            if point_segment_distance([x as f64, y as f64], s.a, s.b) <= radius {
                                bits |= unsure & unsure.wrapping_neg();
                            }
                            unsure &= unsure - 1;
                        }
                        ink[(y - rows.start) as usize * stride + block as usize] |= bits as u8;
                    }
                }
                if radius < COVERS_SPINE {
                    for [x, y] in plain::spine(s) {
                        if (0..w as i64).contains(&x) && y < h as i64 && rows.contains(&y) {
                            ink[(y - rows.start) as usize * stride + x as usize / 8] |=
                                1 << (x % 8);
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx2")]
        pub fn paint_row_bgra8(ink: &[u8], shares: [f64; 2], row: &mut [u8]) -> usize {
            use ae_plugin_kit::host_pixels::lanes::{byte, decode, encode};
            let n = row.len() / 32 * 8;
            if ink.is_empty() {
                for px in row.chunks_exact_mut(32) {
                    let p = decode(px);
                    encode(px, p);
                }
                return n;
            }
            let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let [paper, inked] = GREYS.map(|v| _mm256_set1_ps(v));
            let rest = _mm256_set1_pd(shares[0]);
            let [paper_share, ink_share] = GREYS.map(|v| _mm256_set1_pd(v as f64 * shares[1]));
            for (px, &ink) in row.chunks_exact_mut(32).zip(ink) {
                let ink = _mm256_and_si256(_mm256_set1_epi32(ink as i32), bits);
                let ink = _mm256_cmpeq_epi32(ink, bits);
                if shares[0] == 0.0 {
                    // Nothing of the colours is left.
                    let grey = _mm256_blendv_ps(paper, inked, _mm256_castsi256_ps(ink));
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
                let share = |ink: __m128i| {
                    let ink = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(ink));
                    _mm256_blendv_pd(paper_share, ink_share, ink)
                };
                let low = share(_mm256_castsi256_si128(ink));
                let high = share(_mm256_extracti128_si256::<1>(ink));
                let half = |v: __m128, share| {
                    let v = _mm256_mul_pd(_mm256_cvtps_pd(v), rest);
                    _mm256_cvtpd_ps(_mm256_add_pd(v, share))
                };
                let mixed = |v| {
                    _mm256_set_m128(
                        half(_mm256_extractf128_ps::<1>(v), high),
                        half(_mm256_castps256_ps128(v), low),
                    )
                };
                let [r, g, b, a] = decode(px);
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

    #[test]
    fn range_ends_render_finite() {
        let img = image(48, 32, |x, y| {
            [
                ((x * 7 + y * 3) % 11) as f32 / 10.0,
                x as f32 / 47.0,
                y as f32 / 31.0,
                1.0,
            ]
        });
        // no lines: blank paper
        let blank = render(
            Settings {
                density: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(blank
            .pixels
            .iter()
            .all(|p| p[0] == 1.0 && p[1] == 1.0 && p[2] == 1.0));
        for s in [
            Settings {
                max_length: 0.0,
                pen_width: 0.0,
                ..Settings::default()
            },
            Settings {
                density: MAX_DENSITY,
                max_length: MAX_LENGTH_SCALE,
                pen_width: MAX_PEN_WIDTH,
                ..Settings::default()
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
                density: MAX_DENSITY,
                max_length: MAX_LENGTH_SCALE,
                pen_width: MAX_PEN_WIDTH,
                ..Settings::default()
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!("ZZ {s:?} {:.0}ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.density, 1.0);
        assert_eq!(d.max_length, 1.0);
        assert_eq!(d.pen_width, 2.0);
        assert_eq!(d.directionality, 100.0);
        assert_eq!(d.mix, 100.0);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            density: 99.0,
            max_length: -1.0,
            pen_width: 99.0,
            directionality: -4.0,
            mix: 250.0,
        }
        .sanitized();
        assert_eq!(s.density, MAX_DENSITY);
        assert_eq!(s.max_length, MIN_LENGTH_SCALE);
        assert_eq!(s.pen_width, MAX_PEN_WIDTH);
        assert_eq!(s.directionality, 0.0);
        assert_eq!(s.mix, 100.0);
        let s = Settings {
            density: f32::NAN,
            max_length: f32::INFINITY,
            pen_width: f32::NAN,
            directionality: f32::NEG_INFINITY,
            mix: f32::NAN,
        }
        .sanitized();
        assert_eq!(s, Settings::default());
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
    fn white_image_stays_white() {
        // No darkness anywhere: the residual maximum starts below
        // the seeding threshold, so no line is ever drawn and the
        // paper stays white.
        let img = Image::new(64, 48, vec![[1.0, 1.0, 1.0, 1.0]; 64 * 48]);
        let out = render(Settings::default(), &img);
        assert_eq!(out, img);
    }

    #[test]
    fn black_image_is_dense_with_lines() {
        // An all-black frame: lines must be laid across the whole
        // picture, so most pixels end up covered by ink (0.15) and
        // the mean is far below the white paper value.
        let img = Image::new(96, 64, vec![[0.0, 0.0, 0.0, 1.0]; 96 * 64]);
        let out = render(Settings::default(), &img);
        let covered = out
            .pixels
            .iter()
            .filter(|p| (p[0] - 0.15).abs() < 0.01)
            .count();
        // The erase stamp's footprint is much wider than the pen,
        // so seeding stops (residual < 0.30) long before the paper
        // is fully inked: about a fifth of an all-black frame this
        // size ends up covered (the Python prototype: ~23%).
        assert!(
            covered as f64 > 0.15 * (96 * 64) as f64,
            "covered {covered} of {}",
            96 * 64
        );
        for p in &out.pixels {
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
            assert_eq!(p[3], 1.0);
        }
    }

    #[test]
    fn density_scales_the_line_count() {
        // A mid-dark image: higher Density must not produce fewer
        // covered pixels than lower Density.
        let img = image(80, 56, |x, y| {
            let v = if (x / 8 + y / 8) % 2 == 0 { 0.25 } else { 0.6 };
            [v, v, v, 1.0]
        });
        let covered = |s: Settings| render(s, &img).pixels.iter().filter(|p| p[0] < 0.5).count();
        let lo = covered(Settings {
            density: 0.2,
            ..Settings::default()
        });
        let hi = covered(Settings {
            density: 3.0,
            ..Settings::default()
        });
        assert!(hi >= lo, "lo {lo} hi {hi}");
        assert!(lo > 0);
    }

    #[test]
    fn deterministic_and_worker_independent() {
        let img = image(80, 56, |x, y| {
            let v = ((x * 7 + y * 13) % 11) as f32 / 10.0;
            [v, 1.0 - v, 0.5, 1.0]
        });
        let s = Settings::default();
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
    fn stamp_has_the_prototype_shape() {
        let stamp = erase_stamp();
        assert_eq!(stamp.len(), 21);
        // Centre weight 1, axis neighbours exp(-1/3), the r^2 = 5
        // ring exp(-5/3).
        let w = |dy: i64, dx: i64| {
            stamp
                .iter()
                .find(|&&(y, x, _)| y == dy && x == dx)
                .map(|&(_, _, v)| v)
        };
        assert_eq!(w(0, 0), Some(1.0));
        assert!(w(2, 2).is_none());
        let e1 = ae_detmath::exp(-1.0 / 3.0);
        assert_eq!(w(0, 1), Some(e1));
        let e5 = ae_detmath::exp(-5.0 / 3.0);
        assert_eq!(w(1, 2), Some(e5));
    }
}
