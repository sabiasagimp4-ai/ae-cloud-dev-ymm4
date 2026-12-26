//! CentroidBlur: a warp that pulls every pixel's *sampling position*
//! toward the local brightness centroid — the centre of mass of the
//! image's light — while the frame edges are pinned in place. The
//! pull is applied in small capped steps, iterated, so the
//! deformation accumulates inward from bright/dark boundaries
//! instead of happening all at once. Host independent (straight,
//! normalized RGBA) so it can be unit tested and previewed without
//! After Effects.
//!
//! The pipeline is the Python prototype's (`/tmp/centroid_v2.py`,
//! the "pinned" version, judged by eye against its renders):
//! - centroid field: from the *original* image, weight
//!   `w = L + 0.05` with `L` the Rec. 709 luminance of the
//!   linearized colour; moments `m0 = blur(w)`, `mx = blur(x * w)`,
//!   `my = blur(y * w)`; the centroid is `(mx / m0, my / m0)`.
//! - advection: each output pixel's sampling position `S` starts at
//!   the pixel itself and takes `Iterations` steps
//!   `S += pin * (C(S) - S)`, the step length capped at
//!   `3 px * Strength`; `C` is the fixed centroid field, bilinearly
//!   sampled at the current `S`.
//! - pin: `pin = smoothstep(dist / (Radius * Edge Pin))` with `dist`
//!   the distance to the nearest frame edge — 0 on the border, 1 at
//!   `Radius * Edge Pin` pixels inside. `Edge Pin = 0` disables the
//!   pin (pin is 1 everywhere).
//! - the output is the source bilinearly sampled at the final `S`,
//!   blended with the input by `Mix`. One single resample: the
//!   iterations move only the 2-float position field, never the
//!   image, so nothing blurs or compounds between steps.
//!
//! Deliberate differences from the prototype, all in the tails of
//! the look:
//! - the prototype's moments use a uniform disc kernel (radius
//!   `Radius`) via FFT; here a separable Gaussian from
//!   `ae_plugin_kit::imaging` with `sigma = Radius / 2` — a uniform
//!   disc of radius r has per-axis variance r^2 / 4, so the Gaussian
//!   matches its second moment, and its falloff is smoother (no
//!   hard window edge in the centroid field). No FFT anywhere.
//! - the centroid field is computed at half resolution (box-averaged
//!   2x2 moments, Gaussian sigma halved with the grid) and sampled
//!   bilinearly during the advection. The field is smooth by
//!   construction — its sigma is at least 2 full-res pixels — so
//!   the half-res grid carries it without visible loss, and the
//!   moment blur, the render's dominant cost at full resolution,
//!   shrinks eightfold. This is what keeps the default render
//!   fast (see the track README's measured times).
//! - the prototype's FFT blur wraps around the frame (mass leaks
//!   in from the opposite edge); the moment blur here clamps to the
//!   edge, the repository's convention. Clamping biases the
//!   centroid of a flat field slightly inward within ~sigma of the
//!   border — exactly the zone the pin ramp covers, and invisible
//!   there because a flat field samples as itself wherever the
//!   position lands.
//! - the prototype resamples the *linearized* image and converts
//!   back; here the final sample reads the stored values directly
//!   (AE float pixels are scene-linear already; the stored values
//!   are what every other warp in this repository samples). Only
//!   the centroid *weights* linearize, as in the prototype. This
//!   also makes pinned border pixels bit-exact copies of the input.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN
//! is 0; alpha clipped to 0..1). Colour is not clipped.
//!
//! A partial render computes the whole layer and crops it (the
//! plug-in asks AE for the whole layer), so it is bit-identical to
//! the full render by construction. Radius and the step cap are in
//! rendered pixels and are not scaled by the host's downsampling.
//! The centroid field is fixed before the iterations start and
//! every output pixel's trajectory is independent of every other,
//! so the result does not depend on the worker count.

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
use std::sync::atomic::{AtomicBool, Ordering};

use ae_plugin_kit::host_pixels::{is_opaque, to_u8};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::{
    gaussian_kernel, sample_bilinear, smoothstep32, srgb_to_linear_slice,
};
use ae_plugin_kit::parallel::{
    new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Radius (the centroid window, in pixels).
pub const MIN_RADIUS: f32 = 0.0;

/// Largest Radius.
pub const MAX_RADIUS: f32 = 240.0;

/// The slider's range end for Radius (larger values can be typed in).
pub const SLIDER_MAX_RADIUS: f32 = 120.0;

/// Largest Iterations (advection steps per pixel).
pub const MAX_ITERATIONS: u32 = 128;

/// The slider's range end for Iterations (larger values can be typed in).
pub const SLIDER_MAX_ITERATIONS: u32 = 32;

/// Smallest Strength (step-cap multiplier).
pub const MIN_STRENGTH: f32 = 0.0;

/// Largest Strength.
pub const MAX_STRENGTH: f32 = 10.0;

/// The slider's range end for Strength (larger values can be typed in).
pub const SLIDER_MAX_STRENGTH: f32 = 3.0;

/// Floor added to the linear luminance to form the centroid weight
/// (the prototype's `w = L + 0.05`): even black pixels carry a
/// little mass, so the centroid is defined everywhere.
pub const WEIGHT_FLOOR: f32 = 0.05;

/// Per-iteration step cap in pixels at Strength = 1 (the
/// prototype's 3 px). A pixel's sampling position never moves more
/// than `STEP_CAP * Strength` in one iteration, so the total reach
/// is bounded by `Iterations * STEP_CAP * Strength`.
pub const STEP_CAP: f32 = 3.0;

/// Gaussian sigma per unit of Radius, at full-res scale. A uniform
/// disc of radius r has per-axis variance r^2 / 4, i.e. standard
/// deviation r / 2; matching the second moment makes the Gaussian
/// window cover the same mass as the prototype's disc of radius
/// `Radius`. The centroid field is built at half resolution, so
/// the kernel actually used has sigma `Radius * SIGMA_PER_RADIUS
/// * 0.5`.
pub const SIGMA_PER_RADIUS: f64 = 0.5;

/// Below this blurred mass the centroid is meaningless (can only
/// happen for strongly negative HDR colours, whose weight clamps
/// to 0); the pixel's own position is used instead.
pub(crate) const MIN_MASS: f32 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Centroid window size in pixels (the prototype's disc radius
    /// 30; here the Gaussian sigma is `radius / 2`).
    pub radius: f32,
    /// Advection steps (the prototype's 8).
    pub iterations: u32,
    /// Step-cap multiplier (1 = the prototype's 3 px cap).
    pub strength: f32,
    /// Pin strength as a fraction: 1 pins over a `radius`-wide ramp
    /// (the prototype), 0 disables pinning.
    pub edge_pin: f32,
    /// Blend with the input, as a fraction (1 = the full effect).
    pub mix: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            radius: 30.0,
            iterations: 8,
            strength: 1.0,
            edge_pin: 1.0,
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
            radius: keep(self.radius, MIN_RADIUS, MAX_RADIUS, d.radius),
            iterations: self.iterations.clamp(0, MAX_ITERATIONS),
            strength: keep(self.strength, MIN_STRENGTH, MAX_STRENGTH, d.strength),
            edge_pin: keep(self.edge_pin, 0.0, 1.0, d.edge_pin),
            mix: keep(self.mix, 0.0, 1.0, d.mix),
        }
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

/// Pin factors by the distance to the nearest frame edge: 0 on the frame
/// border, ramping to 1 over `ramp` pixels. A non-positive ramp disables
/// pinning (1 everywhere).
fn pins(w: usize, h: usize, ramp: f32) -> Vec<f32> {
    (0..w.min(h).div_ceil(2))
        .map(|dist| {
            if ramp <= 0.0 {
                1.0
            } else {
                smoothstep32(0.0, ramp, dist as f32)
            }
        })
        .collect()
}

/// Rows handed to a worker at once.
const BLOCK: usize = 8;

/// The same for the field's rows, which share the rows they are summed from.
const DOWN_BLOCK: usize = 32;

/// Output columns convolved at a time.
const COLUMNS: usize = 128;

/// `out[x] = sum of kernel[i] * row(i)[x]`, the taps added in order for each
/// x; every row has `out.len()` values. The columns go in groups so that
/// their sums stay in the L1 cache.
fn convolve<'a>(kernel: &[f32], row: impl Fn(usize) -> &'a [f32], out: &mut [f32]) {
    #[inline(always)]
    fn body<'a>(kernel: &[f32], row: impl Fn(usize) -> &'a [f32], out: &mut [f32]) {
        for (g, out) in out.chunks_mut(COLUMNS).enumerate() {
            let from = g * COLUMNS;
            if let Ok(out) = <&mut [f32; COLUMNS]>::try_from(&mut *out) {
                let mut acc = [0.0f32; COLUMNS];
                for (i, &k) in kernel.iter().enumerate() {
                    let src: &[f32; COLUMNS] = row(i)[from..from + COLUMNS]
                        .try_into()
                        .expect("whole group");
                    for c in 0..COLUMNS {
                        acc[c] += k * src[c];
                    }
                }
                *out = acc;
            } else {
                out.fill(0.0);
                for (i, &k) in kernel.iter().enumerate() {
                    for (acc, v) in out.iter_mut().zip(&row(i)[from..]) {
                        *acc += k * v;
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn body_avx2<'a>(kernel: &[f32], row: impl Fn(usize) -> &'a [f32], out: &mut [f32]) {
            body(kernel, row, out)
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { body_avx2(kernel, row, out) };
        }
    }
    body(kernel, row, out)
}

/// Rows and columns [`convolve_down`] sums at a time.
const DOWN_ROWS: usize = 4;
const DOWN_COLUMNS: usize = 16;

/// `sums[r][c] += kernel[i] * rows[i + r][c]` for all `i`, in order.
#[inline(always)]
fn down_step(
    kernel: &[f32],
    rows: &[[f32; DOWN_COLUMNS]],
    sums: &mut [[f32; DOWN_COLUMNS]; DOWN_ROWS],
) {
    for (i, k) in kernel.iter().enumerate() {
        for (r, sums) in sums.iter_mut().enumerate() {
            for (sum, v) in sums.iter_mut().zip(&rows[i + r]) {
                *sum += k * v;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn down_step_avx2(
    kernel: &[f32],
    rows: &[[f32; DOWN_COLUMNS]],
    sums: &mut [[f32; DOWN_COLUMNS]; DOWN_ROWS],
) {
    use std::arch::x86_64::*;
    assert!(rows.len() >= kernel.len() + DOWN_ROWS - 1);
    let mut acc = [[_mm256_setzero_ps(); 2]; DOWN_ROWS];
    let from: *const f32 = rows.as_ptr().cast();
    // SAFETY: row i + r is inside (checked above); 16 values each.
    unsafe {
        for (i, k) in kernel.iter().enumerate() {
            let k = _mm256_set1_ps(*k);
            for (r, acc) in acc.iter_mut().enumerate() {
                let from = from.add((i + r) * DOWN_COLUMNS);
                for (v, acc) in acc.iter_mut().enumerate() {
                    let v = _mm256_loadu_ps(from.add(8 * v));
                    *acc = _mm256_add_ps(*acc, _mm256_mul_ps(k, v));
                }
            }
        }
        for (sums, acc) in sums.iter_mut().zip(acc) {
            _mm256_storeu_ps(sums.as_mut_ptr(), acc[0]);
            _mm256_storeu_ps(sums.as_mut_ptr().add(8), acc[1]);
        }
    }
}

/// Row `y` of `out` (`w` values each) is the sum of `kernel[i] * row(y + i)`,
/// added in order. A few columns at a time: their values of all the rows are
/// first copied side by side, where the output rows find them in the cache.
fn convolve_down<'a>(kernel: &[f32], row: impl Fn(usize) -> &'a [f32], w: usize, out: &mut [f32]) {
    let h = out.len() / w;
    let mut packed = vec![[0.0f32; DOWN_COLUMNS]; h + kernel.len() + DOWN_ROWS];
    let rows: Vec<&[f32]> = (0..h + kernel.len() - 1).map(row).collect();
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2");
    for x in (0..w).step_by(DOWN_COLUMNS) {
        let n = DOWN_COLUMNS.min(w - x);
        for (row, packed) in rows.iter().zip(&mut packed) {
            let row = &row[x..x + n];
            match row.try_into() {
                Ok(whole) => *packed = whole,
                Err(_) => packed[..n].copy_from_slice(row),
            }
        }
        for y in (0..h).step_by(DOWN_ROWS) {
            let from = &packed[y..y + kernel.len() + DOWN_ROWS - 1];
            let mut sums = [[0.0f32; DOWN_COLUMNS]; DOWN_ROWS];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: AVX2 is present.
                unsafe { down_step_avx2(kernel, from, &mut sums) };
            } else {
                down_step(kernel, from, &mut sums);
            }
            #[cfg(not(target_arch = "x86_64"))]
            down_step(kernel, from, &mut sums);
            for (out, sums) in out[y * w..].chunks_mut(w).zip(&sums) {
                out[x..x + n].copy_from_slice(&sums[..n]);
            }
        }
    }
}

/// The centroid field at half resolution, its last column and row repeated
/// once: the cell right of and below a position always exists.
struct Field {
    /// Cells of the field proper.
    w: usize,
    h: usize,
    /// `h + 1` rows of the x coordinates and then the y coordinates, `stride`
    /// each: `w + 1` cells (the last column and row repeated) and room to
    /// read eight from any cell and its neighbour.
    cells: Vec<f32>,
    stride: usize,
    finite: bool,
}

impl Field {
    /// Whether the vector code may index it: finite, and at most 2^15 rows
    /// and values per row.
    fn small(&self) -> bool {
        self.finite && 2 * self.stride < 1 << 15 && self.h < 1 << 15
    }
}

/// The centroid field of the `w * h` image whose centroid weights
/// (`WEIGHT_FLOOR` + luminance) `weights` writes row by row.
///
/// It is computed at half resolution: the field is smooth by construction
/// (its Gaussian sigma is Radius / 2, at least 2 full-res pixels), so a
/// half-res grid sampled bilinearly carries the same field, and the moment
/// blur shrinks eightfold (a quarter of the pixels, half the kernel).
/// Moments are box averages of the per-pixel [w, x * w, y * w] over each 2x2
/// block (less at the right/bottom edges), with x and y in *full-res*
/// coordinates, so the ratio mx / m0 is the centroid in full-res coordinates
/// directly. Half-res cell (bx, by) holds the field value at the full-res
/// position (2 * bx + 0.5, 2 * by + 0.5).
fn centroid_field(
    radius: f32,
    (w, h): (usize, usize),
    weights: impl Fn(usize, &mut [f32]) + Sync,
    workers: usize,
) -> Field {
    let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
    let kernel = gaussian_kernel(radius as f64 * SIGMA_PER_RADIUS * 0.5);
    let r = kernel.len() / 2;
    // The moments of a row (three planes one after the other), convolved
    // along x, clamped to the edge.
    let blur_h = |by0: usize, chunk: &mut [f32]| {
        // An odd width gets a last column of weight 0 (its count is 1).
        let mut lines = vec![[0.0f32; 2]; 2 * hw];
        let mut line = vec![0.0f32; 2 * hw];
        let mut padded = vec![0.0f32; hw + 2 * r];
        for (dy, planes) in chunk.chunks_exact_mut(3 * hw).enumerate() {
            let y = 2 * (by0 + dy);
            let rows = if y + 1 < h { 2 } else { 1 };
            for k in 0..rows {
                weights(y + k, &mut line[..w]);
                for (o, v) in lines.iter_mut().zip(&line) {
                    o[k] = *v;
                }
            }
            for (c, plane) in planes.chunks_exact_mut(hw).enumerate() {
                moment(c, y, w, rows, &lines, &mut padded[r..r + hw]);
                let (first, last) = (padded[r], padded[r + hw - 1]);
                padded[..r].fill(first);
                padded[r + hw..].fill(last);
                convolve(&kernel, |i| &padded[i..i + hw], plane);
            }
        }
    };
    // SAFETY: `convolve` writes every value.
    let rows = unsafe { new_rows(3 * hw * hh, 3 * hw, BLOCK, workers, blur_h) };

    let stride = hw + 8;
    let finite = AtomicBool::new(true);
    let blur_v = |by0: usize, chunk: &mut [f32]| {
        // The row below the last one repeats it.
        let first = by0.min(hh - 1);
        let row = |i: usize| {
            let sy = (first + i).saturating_sub(r).min(hh - 1);
            &rows[3 * hw * sy..][..3 * hw]
        };
        let mut sums = vec![0.0f32; chunk.len() / (2 * stride) * 3 * hw];
        convolve_down(&kernel, row, 3 * hw, &mut sums);
        for (dy, cells) in chunk.chunks_exact_mut(2 * stride).enumerate() {
            let by = (by0 + dy).min(hh - 1);
            let m = &sums[(by - first) * 3 * hw..][..3 * hw];
            let (m0, rest) = m.split_at(hw);
            let (mx, my) = rest.split_at(hw);
            let (xs, ys) = cells.split_at_mut(stride);
            for bx in 0..hw {
                // No mass anywhere near: the cell's own centre.
                let own = ((2 * bx) as f32 + 0.5, (2 * by) as f32 + 0.5);
                let some = m0[bx] > MIN_MASS;
                xs[bx] = if some { mx[bx] / m0[bx] } else { own.0 };
                ys[bx] = if some { my[bx] / m0[bx] } else { own.1 };
            }
            for v in [xs, ys] {
                if !v[..hw].iter().fold(true, |ok, v| ok & v.is_finite()) {
                    finite.store(false, Ordering::Relaxed);
                }
                let last = v[hw - 1];
                v[hw..].fill(last);
            }
        }
    };
    // SAFETY: every cell is written.
    let cells = unsafe {
        new_rows(
            2 * stride * (hh + 1),
            2 * stride,
            DOWN_BLOCK,
            workers,
            blur_v,
        )
    };
    Field {
        w: hw,
        h: hh,
        cells,
        stride,
        finite: finite.into_inner(),
    }
}

/// Moment `c` (weight, x, y) of the cells whose pixels are in `lines`: the
/// weights of rows `y` and `y + 1` (`rows` of them exist) by column.
fn moment(c: usize, y: usize, w: usize, rows: usize, lines: &[[f32; 2]], out: &mut [f32]) {
    #[inline(always)]
    fn body(c: usize, y: usize, w: usize, rows: usize, lines: &[[f32; 2]], out: &mut [f32]) {
        for (bx, (cell, pair)) in out.iter_mut().zip(lines.chunks_exact(2)).enumerate() {
            let columns = if 2 * bx + 1 < w { 2 } else { 1 };
            let mut acc = 0.0f32;
            if columns == 2 && rows == 2 {
                let x = (2 * bx) as f32;
                let f = match c {
                    0 => [[1.0; 2]; 2],
                    1 => [[x, x + 1.0]; 2],
                    _ => [[y as f32; 2], [y as f32 + 1.0; 2]],
                };
                for dy in 0..2 {
                    for dx in 0..2 {
                        acc += f[dy][dx] * pair[dx][dy];
                    }
                }
                *cell = acc / 4.0;
                continue;
            }
            for dy in 0..rows {
                for dx in 0..columns {
                    let f = [1.0, (2 * bx + dx) as f32, (y + dy) as f32][c];
                    acc += f * pair[dx][dy];
                }
            }
            *cell = acc / (rows * columns) as f32;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn body_avx2(
            c: usize,
            y: usize,
            w: usize,
            rows: usize,
            lines: &[[f32; 2]],
            out: &mut [f32],
        ) {
            body(c, y, w, rows, lines, out)
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { body_avx2(c, y, w, rows, lines, out) };
        }
    }
    body(c, y, w, rows, lines, out)
}

/// The walk of the sampling positions.
struct Walk {
    field: Field,
    /// Pin factors by distance to the nearest edge.
    pins: Vec<f32>,
    w: usize,
    h: usize,
    iterations: u32,
    cap: f32,
}

/// Columns whose positions advance together: one pixel's steps depend on
/// each other, those of its neighbours do not.
const GROUP: usize = 64;

impl Walk {
    fn new(s: &Settings, field: Field, (w, h): (usize, usize)) -> Self {
        Walk {
            field,
            pins: pins(w, h, s.radius * s.edge_pin),
            w,
            h,
            iterations: s.iterations,
            cap: STEP_CAP * s.strength,
        }
    }

    /// The final sampling positions of row `y`: capped steps toward the
    /// centroid sampled at the current position, scaled by the pin. The
    /// field is fixed, so each pixel's trajectory is independent.
    fn row(&self, y: usize, px: &mut [f32], py: &mut [f32], pin: &mut [f32]) {
        let w = self.w;
        let from_y = y.min(self.h - 1 - y);
        for (x, px) in px.iter_mut().enumerate() {
            *px = x as f32;
        }
        // The pin of x.min(w - 1 - x).min(from_y).
        let side = from_y.min(w / 2);
        pin.fill(self.pins[from_y.min((w - 1) / 2)]);
        pin[..side].copy_from_slice(&self.pins[..side]);
        for (pin, v) in pin.iter_mut().rev().zip(&self.pins[..side]) {
            *pin = *v;
        }
        py.fill(y as f32);
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut done = 0;
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && self.field.small() {
            done = w / 8 * 8;
            for x in (0..done).step_by(GROUP) {
                let g = x..(x + GROUP).min(done);
                let (px, py, pin) = (&mut px[g.clone()], &mut py[g.clone()], &pin[g]);
                // SAFETY: AVX2 is present.
                unsafe {
                    if pin.iter().all(|p| *p == 1.0) {
                        self.steps_avx2::<false>(px, py, pin);
                    } else {
                        self.steps_avx2::<true>(px, py, pin);
                    }
                }
            }
        }
        for x in done..w {
            if pin[x] != 0.0 {
                (px[x], py[x]) = self.steps(px[x], py[x], pin[x]);
            }
        }
    }

    fn steps(&self, mut px: f32, mut py: f32, pin: f32) -> (f32, f32) {
        let f = &self.field;
        let cap2 = self.cap * self.cap;
        for _ in 0..self.iterations {
            // The half-res field's value at cell (bx, by) lives at
            // full-res (2 bx + 0.5, 2 by + 0.5).
            let (u, v) = ((px - 0.5) * 0.5, (py - 0.5) * 0.5);
            let u = u.clamp(0.0, (f.w - 1) as f32);
            let v = v.clamp(0.0, (f.h - 1) as f32);
            let (x0, y0) = (u as usize, v as usize);
            let (fx, fy) = (u - x0 as f32, v - y0 as f32);
            let sample = |c: usize| {
                let at = (2 * y0 + c) * f.stride + x0;
                let (top, bottom) = (&f.cells[at..at + 2], &f.cells[at + 2 * f.stride..][..2]);
                let t = top[0] * (1.0 - fx) + top[1] * fx;
                let b = bottom[0] * (1.0 - fx) + bottom[1] * fx;
                t * (1.0 - fy) + b * fy
            };
            let (dx, dy) = (sample(0) - px, sample(1) - py);
            let len2 = dx * dx + dy * dy;
            let scale = if len2 > cap2 {
                self.cap / len2.sqrt()
            } else {
                1.0
            };
            let to = (
                (px + pin * dx * scale).clamp(0.0, (self.w - 1) as f32),
                (py + pin * dy * scale).clamp(0.0, (self.h - 1) as f32),
            );
            // A position that stayed will stay.
            if to == (px, py) {
                break;
            }
            (px, py) = to;
        }
        (px, py)
    }

    /// [`Walk::steps`] of up to [`GROUP`] pixels, a multiple of eight, eight
    /// at a time and step by step: a step waits for the one before it, the
    /// other pixels' steps fill the gap. Without `PINNED` every pin is 1.
    ///
    /// Neighbours stay close to each other. As long as eight of them read
    /// from eight neighbouring cells, those are loaded once and permuted.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn steps_avx2<const PINNED: bool>(&self, px: &mut [f32], py: &mut [f32], pin: &[f32]) {
        use std::arch::x86_64::*;
        let n = px.len();
        assert!(n <= GROUP && n % 8 == 0 && py.len() == n && pin.len() == n);
        let f = &self.field;
        assert!(f.small() && f.stride >= f.w + 8);
        assert_eq!(f.cells.len(), 2 * f.stride * (f.h + 1));
        let set = |v: f32| _mm256_set1_ps(v);
        let (zero, one, half) = (set(0.0), set(1.0), set(0.5));
        let (u_max, v_max) = (set((f.w - 1) as f32), set((f.h - 1) as f32));
        let (x_max, y_max) = (set((self.w - 1) as f32), set((self.h - 1) as f32));
        let (cap, cap2) = (set(self.cap), set(self.cap * self.cap));
        let below = 2 * f.stride;
        let row = _mm256_set1_epi32(below as i32);
        let clamp = |v: __m256, hi: __m256| _mm256_min_ps(hi, _mm256_max_ps(zero, v));
        // Groups of eight that still move.
        let mut moving = (1u32 << (n / 8)) - 1;
        for step in 1..=self.iterations {
            if moving == 0 {
                break;
            }
            for i in 0..n / 8 {
                if moving >> i & 1 == 0 {
                    continue;
                }
                // SAFETY: eight values at 8 * i in all three slices.
                let (x, y, pin) = unsafe {
                    (
                        _mm256_loadu_ps(px.as_ptr().add(8 * i)),
                        _mm256_loadu_ps(py.as_ptr().add(8 * i)),
                        _mm256_loadu_ps(pin.as_ptr().add(8 * i)),
                    )
                };
                let u = clamp(_mm256_mul_ps(_mm256_sub_ps(x, half), half), u_max);
                let v = clamp(_mm256_mul_ps(_mm256_sub_ps(y, half), half), v_max);
                let (x0, y0) = (_mm256_cvttps_epi32(u), _mm256_cvttps_epi32(v));
                let fx = _mm256_sub_ps(u, _mm256_cvtepi32_ps(x0));
                let fy = _mm256_sub_ps(v, _mm256_cvtepi32_ps(y0));
                let (gx, gy) = (_mm256_sub_ps(one, fx), _mm256_sub_ps(one, fy));
                // Both factors are below 2^15 (`Field::small`).
                let cell = _mm256_add_epi32(_mm256_madd_epi16(y0, row), x0);
                let first = _mm256_castsi256_si128(cell);
                let apart = _mm256_sub_epi32(cell, _mm256_broadcastd_epi32(first));
                let near = _mm256_testz_si256(apart, _mm256_set1_epi32(!7)) != 0;
                let cells = f.cells.as_ptr();
                // The cell, the one to its right, and the two below them.
                let corners = |c: usize| {
                    let c = c * f.stride;
                    // SAFETY: positions are finite, so that x0 < f.w and
                    // y0 < f.h; the field has a row more and room for eight
                    // values from the next cell on.
                    unsafe {
                        if near {
                            let at = cells.add(c + _mm_cvtsi128_si32(first) as usize);
                            let get = |i: usize| {
                                _mm256_permutevar8x32_ps(_mm256_loadu_ps(at.add(i)), apart)
                            };
                            [get(0), get(1), get(below), get(below + 1)]
                        } else {
                            let mut number = [0i32; 8];
                            _mm256_storeu_si256(number.as_mut_ptr().cast(), cell);
                            let mut at = [cells; 8];
                            for (at, i) in at.iter_mut().zip(number) {
                                *at = cells.add(c + i as usize);
                            }
                            let (a, b) = pairs(at, 0);
                            let (d, e) = pairs(at, below);
                            [a, b, d, e]
                        }
                    }
                };
                let lerp = |a: __m256, b: __m256, f: __m256, g: __m256| {
                    _mm256_add_ps(_mm256_mul_ps(a, g), _mm256_mul_ps(b, f))
                };
                let (a, b) = (corners(0), corners(1));
                let cx = lerp(lerp(a[0], a[1], fx, gx), lerp(a[2], a[3], fx, gx), fy, gy);
                let cy = lerp(lerp(b[0], b[1], fx, gx), lerp(b[2], b[3], fx, gx), fy, gy);
                let (mut dx, mut dy) = (_mm256_sub_ps(cx, x), _mm256_sub_ps(cy, y));
                let len2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                if PINNED {
                    (dx, dy) = (_mm256_mul_ps(pin, dx), _mm256_mul_ps(pin, dy));
                }
                let far = _mm256_cmp_ps::<_CMP_GT_OQ>(len2, cap2);
                // Few steps are capped.
                if _mm256_movemask_ps(far) != 0 {
                    let scale = _mm256_div_ps(cap, _mm256_sqrt_ps(len2));
                    let scale = _mm256_blendv_ps(one, scale, far);
                    (dx, dy) = (_mm256_mul_ps(dx, scale), _mm256_mul_ps(dy, scale));
                }
                let mut nx = clamp(_mm256_add_ps(x, dx), x_max);
                let mut ny = clamp(_mm256_add_ps(y, dy), y_max);
                if PINNED {
                    // A pinned pixel stays, whatever the field is there.
                    let pinned = _mm256_cmp_ps::<_CMP_EQ_OQ>(pin, zero);
                    nx = _mm256_blendv_ps(nx, x, pinned);
                    ny = _mm256_blendv_ps(ny, y, pinned);
                }
                // A position that stayed will stay.
                if step % 4 == 0 {
                    let same = _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_EQ_OQ>(nx, x),
                        _mm256_cmp_ps::<_CMP_EQ_OQ>(ny, y),
                    );
                    if _mm256_movemask_ps(same) == 0xff {
                        moving &= !(1 << i);
                    }
                }
                // SAFETY: as above.
                unsafe {
                    _mm256_storeu_ps(px.as_mut_ptr().add(8 * i), nx);
                    _mm256_storeu_ps(py.as_mut_ptr().add(8 * i), ny);
                }
            }
        }
    }
}

/// The two 32-bit values at `next` from each pointer: the first ones and the second ones.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pairs<T>(
    p: [*const T; 8],
    next: usize,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    // SAFETY: the caller's promise.
    unsafe {
        let four = |a: usize, b: usize| {
            let a = _mm_loadl_epi64(p[a].add(next).cast());
            _mm_unpacklo_epi64(a, _mm_loadl_epi64(p[b].add(next).cast()))
        };
        let v0 = _mm256_castsi256_ps(_mm256_set_m128i(four(4, 5), four(0, 1)));
        let v1 = _mm256_castsi256_ps(_mm256_set_m128i(four(6, 7), four(2, 3)));
        (
            _mm256_shuffle_ps::<0x88>(v0, v1),
            _mm256_shuffle_ps::<0xdd>(v0, v1),
        )
    }
}

/// The Rec. 709 luminance factors (`luma709`, in its order of operations).
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let sanitized = |y0: usize, chunk: &mut [[f32; 4]]| {
        for (cell, p) in chunk.iter_mut().zip(&input.pixels[y0 * w..]) {
            *cell = [
                finite_or_zero(p[0]),
                finite_or_zero(p[1]),
                finite_or_zero(p[2]),
                sanitize(p[3], 0.0, 1.0, 0.0),
            ];
        }
    };
    // SAFETY: every pixel is written.
    let clean = Image::new(w, h, unsafe {
        new_rows(w * h, w, BLOCK, workers, sanitized)
    });
    if is_identity(&s) {
        return clean;
    }
    let weights = |y: usize, out: &mut [f32]| {
        let mut lin = [0.0f32; 3 * COLUMNS];
        let row = &clean.pixels[y * w..(y + 1) * w];
        for (out, px) in out.chunks_mut(COLUMNS).zip(row.chunks(COLUMNS)) {
            for (l, p) in lin.chunks_exact_mut(3).zip(px) {
                l.copy_from_slice(&p[..3]);
            }
            srgb_to_linear_slice(&mut lin[..3 * px.len()]);
            for (o, l) in out.iter_mut().zip(lin.chunks_exact(3)) {
                let lum = LUMA[0] * l[0] + LUMA[1] * l[1] + LUMA[2] * l[2];
                *o = (lum + WEIGHT_FLOOR).max(0.0);
            }
        }
    };
    let walk = Walk::new(
        &s,
        centroid_field(s.radius, (w, h), weights, workers),
        (w, h),
    );

    // The single resample: the source at the final positions, blended with
    // the input by Mix. A position that never moved copies its own pixel —
    // mathematically the same bilinear sample, but bit-exact (this is what
    // makes pinned border pixels exact copies of the source).
    let m = s.mix;
    let warp = |y0: usize, chunk: &mut [[f32; 4]]| {
        let (mut px, mut py, mut pin) = (vec![0.0; w], vec![0.0; w], vec![0.0; w]);
        for (dy, row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            walk.row(y, &mut px, &mut py, &mut pin);
            for (x, cell) in row.iter_mut().enumerate() {
                let src = clean.pixels[y * w + x];
                let warped = if px[x] == x as f32 && py[x] == y as f32 {
                    src
                } else {
                    sample_bilinear::<4>(&clean.pixels, w, h, px[x], py[x])
                };
                *cell = [
                    src[0] * (1.0 - m) + warped[0] * m,
                    src[1] * (1.0 - m) + warped[1] * m,
                    src[2] * (1.0 - m) + warped[2] * m,
                    src[3],
                ];
            }
        }
    };
    // SAFETY: every pixel is written.
    Image::new(w, h, unsafe { new_rows(w * h, w, BLOCK, workers, warp) })
}

/// Mix at zero is the identity, exactly; so is a zero Radius, Strength or
/// Iterations (no window, no step, no walk).
fn is_identity(s: &Settings) -> bool {
    s.mix == 0.0 || s.radius == 0.0 || s.strength == 0.0 || s.iterations == 0
}

// ---------------------------------------------------------------------------
// 8-bit frames without a float image in between

/// `c / 255` for a byte `c`, exactly: `c / 256` has no rounding, and neither
/// matters the second product's (checked for all 256 values by a test).
#[inline(always)]
fn from_u8(c: u8) -> f32 {
    c as f32 * (1.0 / 256.0) + c as f32 * REST_OF_255
}

/// 1 / 255 - 1 / 256.
const REST_OF_255: f32 = (1.0 / 255.0 - 1.0 / 256.0) as f32;

/// [`render`] of an opaque BGRA8 frame into another (strides in bytes; the
/// last output row may end after its pixels): the bytes of decoding,
/// rendering and encoding it. `false`, and nothing is written, for frames
/// that need the general path.
#[allow(dead_code)] // the FFI's entry
pub fn render_opaque_bgra8(
    settings: Settings,
    input: &[u8],
    in_stride: usize,
    output: &mut [u8],
    out_stride: usize,
    (w, h): (usize, usize),
) -> bool {
    let s = settings.sanitized();
    if w < 2 || h < 2 || !is_opaque(input, in_stride, w, h) {
        return false;
    }
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    if is_identity(&s) {
        // Bytes survive decoding and encoding.
        par_rows(output, out_stride, BLOCK, workers, |y0, rows| {
            for (dy, row) in rows.chunks_mut(out_stride).enumerate() {
                let src = &input[(y0 + dy) * in_stride..];
                row[..4 * w].copy_from_slice(&src[..4 * w]);
            }
        });
        return true;
    }
    // The luminance's products by byte.
    let mut linear: [f32; 256] = std::array::from_fn(|c| c as f32 / 255.0);
    srgb_to_linear_slice(&mut linear);
    let [red, green, blue] = LUMA.map(|k| linear.map(|v| k * v));
    let weights = |y: usize, out: &mut [f32]| {
        for (o, px) in out.iter_mut().zip(input[y * in_stride..].chunks_exact(4)) {
            let lum = red[px[2] as usize] + green[px[1] as usize] + blue[px[0] as usize];
            *o = (lum + WEIGHT_FLOOR).max(0.0);
        }
    };
    let walk = Walk::new(
        &s,
        centroid_field(s.radius, (w, h), weights, workers),
        (w, h),
    );
    let source = Bytes {
        data: input,
        stride: in_stride,
        w,
        h,
    };
    par_rows(output, out_stride, BLOCK, workers, |y0, rows| {
        let (mut px, mut py, mut pin) = (vec![0.0; w], vec![0.0; w], vec![0.0; w]);
        for (dy, row) in rows.chunks_mut(out_stride).enumerate() {
            walk.row(y0 + dy, &mut px, &mut py, &mut pin);
            source.resample(y0 + dy, &px, &py, s.mix, &mut row[..4 * w]);
        }
    });
    true
}

/// An opaque BGRA8 frame of at least 2x2 pixels.
struct Bytes<'a> {
    data: &'a [u8],
    stride: usize,
    w: usize,
    h: usize,
}

impl Bytes<'_> {
    /// Output row `y`: the frame at the positions `px`, `py`, blended with
    /// the row itself by `mix`.
    ///
    /// The four samples of a position in the last column (row) are those of
    /// the column before it at the fraction 1, which gives the same value.
    fn resample(&self, y: usize, px: &[f32], py: &[f32], mix: f32, out: &mut [u8]) {
        let w = self.w;
        assert!(px.len() == w && py.len() == w && out.len() == 4 * w);
        assert!(self.data.len() >= (self.h - 1) * self.stride + 4 * w && self.stride >= 4 * w);
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut done = 0;
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present, the sizes are checked.
            done = unsafe { self.resample_avx2(y, px, py, mix, out) };
        }
        for x in done..w {
            let px = self.pixel(&self.data[y * self.stride + 4 * x..], px[x], py[x], mix);
            out[4 * x..4 * x + 4].copy_from_slice(&px);
        }
    }

    /// The source at (px, py), blended with the pixel `own`.
    fn pixel(&self, own: &[u8], px: f32, py: f32, mix: f32) -> [u8; 4] {
        let (x0, y0) = ((px as usize).min(self.w - 2), (py as usize).min(self.h - 2));
        let (fx, fy) = (px - x0 as f32, py - y0 as f32);
        let at = y0 * self.stride + 4 * x0;
        let mut out = [255; 4];
        for c in 0..3 {
            let v = |i: usize| from_u8(self.data[at + i + c]);
            let top = v(0) * (1.0 - fx) + v(4) * fx;
            let bottom = v(self.stride) * (1.0 - fx) + v(self.stride + 4) * fx;
            let warped = top * (1.0 - fy) + bottom * fy;
            out[c] = to_u8(from_u8(own[c]) * (1.0 - mix) + warped * mix);
        }
        out
    }

    /// Eight pixels per step; returns the number of pixels done.
    ///
    /// The samples are taken of the bytes themselves, a few roundings away
    /// from those of the values [`from_u8`]: `GUARD` levels is more than that
    /// can add up to, and pixels that close to the next byte are computed by
    /// [`Bytes::pixel`].
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn resample_avx2(
        &self,
        y: usize,
        px: &[f32],
        py: &[f32],
        mix: f32,
        out: &mut [u8],
    ) -> usize {
        use std::arch::x86_64::*;
        const GUARD: f32 = 1.0 / 2048.0;
        let n = self.w / 8 * 8;
        let set = |v: f32| _mm256_set1_ps(v);
        let (zero, one, half, guard) = (set(0.0), set(1.0), set(0.5), set(GUARD));
        let x_last = _mm256_set1_epi32(self.w as i32 - 2);
        let y_last = _mm256_set1_epi32(self.h as i32 - 2);
        let (m, rest) = (set(mix), set(1.0 - mix));
        // Pixel numbers, if rows are whole pixels apart and few enough.
        let row = self.stride / 4;
        let numbered = self.stride % 4 == 0 && row < 1 << 15 && self.h < 1 << 15;
        let pixels = self.data.len() / 4;
        let channel = |v: __m256i, c: i32| {
            let v = _mm256_srl_epi32(v, _mm_cvtsi32_si128(8 * c));
            _mm256_cvtepi32_ps(_mm256_and_si256(v, _mm256_set1_epi32(255)))
        };
        for x in (0..n).step_by(8) {
            // SAFETY: eight positions at x, and eight pixels of row y.
            let (sx, sy, own) = unsafe {
                (
                    _mm256_loadu_ps(px.as_ptr().add(x)),
                    _mm256_loadu_ps(py.as_ptr().add(x)),
                    _mm256_loadu_si256(self.data.as_ptr().add(y * self.stride + 4 * x).cast()),
                )
            };
            let index = |p: __m256, last: __m256i| {
                let i = _mm256_cvttps_epi32(_mm256_max_ps(p, zero));
                _mm256_min_epi32(i, last)
            };
            let (x0, y0) = (index(sx, x_last), index(sy, y_last));
            let fx = _mm256_sub_ps(sx, _mm256_cvtepi32_ps(x0));
            let fy = _mm256_sub_ps(sy, _mm256_cvtepi32_ps(y0));
            let (gx, gy) = (_mm256_sub_ps(one, fx), _mm256_sub_ps(one, fy));
            let number = _mm256_madd_epi16(y0, _mm256_set1_epi32(row as i32 & 0x7fff));
            let number = _mm256_add_epi32(number, x0);
            let first = _mm256_castsi256_si128(number);
            let apart = _mm256_sub_epi32(number, _mm256_broadcastd_epi32(first));
            let at = _mm_cvtsi128_si32(first) as usize;
            let near = numbered
                && _mm256_testz_si256(apart, _mm256_set1_epi32(!7)) != 0
                && at + row + 9 <= pixels;
            let first = self.data.as_ptr();
            // SAFETY: the pixel at (x0, y0) and those right of and below it
            // are inside the frame; so are the eight from `at + row + 1` on
            // and, before them, the others.
            let corners = unsafe {
                if near {
                    let get = |i: usize| {
                        let v = _mm256_loadu_si256(first.add(4 * (at + i)).cast());
                        _mm256_permutevar8x32_epi32(v, apart)
                    };
                    [get(0), get(1), get(row), get(row + 1)]
                } else {
                    let (mut cx, mut cy) = ([0i32; 8], [0i32; 8]);
                    _mm256_storeu_si256(cx.as_mut_ptr().cast(), x0);
                    _mm256_storeu_si256(cy.as_mut_ptr().cast(), y0);
                    let mut at = [first; 8];
                    for (i, at) in at.iter_mut().enumerate() {
                        *at = first.add(cy[i] as usize * self.stride + 4 * cx[i] as usize);
                    }
                    let (a, b) = pairs(at, 0);
                    let (c, d) = pairs(at, self.stride);
                    [
                        _mm256_castps_si256(a),
                        _mm256_castps_si256(b),
                        _mm256_castps_si256(c),
                        _mm256_castps_si256(d),
                    ]
                }
            };
            let mut packed = _mm256_set1_epi32(0xff00_0000u32 as i32);
            let mut same = _mm256_set1_epi32(-1);
            for c in 0..3 {
                let lerp = |a: __m256, b: __m256, f: __m256, g: __m256| {
                    _mm256_add_ps(_mm256_mul_ps(a, g), _mm256_mul_ps(b, f))
                };
                let [v0, v1, v2, v3] = corners;
                let (v0, v1) = (channel(v0, c), channel(v1, c));
                let (v2, v3) = (channel(v2, c), channel(v3, c));
                let mut v = lerp(lerp(v0, v1, fx, gx), lerp(v2, v3, fx, gx), fy, gy);
                if mix != 1.0 {
                    v = lerp(channel(own, c), v, m, rest);
                }
                let level = _mm256_min_ps(_mm256_add_ps(v, half), set(255.5));
                let low = _mm256_cvttps_epi32(_mm256_sub_ps(level, guard));
                let high = _mm256_cvttps_epi32(_mm256_add_ps(level, guard));
                same = _mm256_and_si256(same, _mm256_cmpeq_epi32(low, high));
                packed = _mm256_or_si256(packed, _mm256_sll_epi32(low, _mm_cvtsi32_si128(8 * c)));
            }
            // SAFETY: eight pixels of the output row at x.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x).cast(), packed) };
            let mut todo = !_mm256_movemask_ps(_mm256_castsi256_ps(same)) & 0xff;
            while todo != 0 {
                let x = x + todo.trailing_zeros() as usize;
                let px = self.pixel(&self.data[y * self.stride + 4 * x..], px[x], py[x], mix);
                out[4 * x..4 * x + 4].copy_from_slice(&px);
                todo &= todo - 1;
            }
        }
        n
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
    fn bytes_decode_exactly() {
        for c in 0..=255u8 {
            assert_eq!(from_u8(c).to_bits(), (c as f32 / 255.0).to_bits(), "{c}");
        }
    }

    #[test]
    fn opaque_bytes_equal_the_float_path() {
        use ae_plugin_kit::host_pixels::{decode_bgra8, encode_bgra8};
        for (w, h) in [(2usize, 2usize), (7, 5), (9, 31), (83, 41)] {
            let stride = 4 * w + 12;
            let mut src = vec![0u8; stride * h];
            for (i, v) in src.iter_mut().enumerate() {
                *v = if i % stride % 4 == 3 {
                    255
                } else {
                    ((i / 40) * 67 % 251 + i % 5) as u8
                };
            }
            for (iterations, mix, edge_pin) in [(8, 1.0, 1.0), (40, 0.4, 0.0)] {
                let s = Settings {
                    iterations,
                    mix,
                    edge_pin,
                    radius: 9.0,
                    ..Settings::default()
                };
                let mut want = vec![0u8; stride * h - 12];
                let mut got = want.clone();
                encode_bgra8(
                    &render(s, &decode_bgra8(&src, stride, w, h)),
                    &mut want,
                    stride,
                );
                assert!(render_opaque_bgra8(
                    s,
                    &src,
                    stride,
                    &mut got,
                    stride,
                    (w, h)
                ));
                assert_eq!(got, want, "{w}x{h} {s:?}");
            }
        }
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.radius, 30.0);
        assert_eq!(d.iterations, 8);
        assert_eq!(d.strength, 1.0);
        assert_eq!(d.edge_pin, 1.0);
        assert_eq!(d.mix, 1.0);
        assert_eq!(WEIGHT_FLOOR, 0.05);
        assert_eq!(STEP_CAP, 3.0);
        assert_eq!(SIGMA_PER_RADIUS, 0.5);
        // The half-res field's kernel: sigma = 30 / 2 / 2 = 7.5 ->
        // kernel radius 3 * 7.5 + 1 = 23 (taps -23..=23).
        assert_eq!(gaussian_kernel(30.0 * SIGMA_PER_RADIUS * 0.5).len(), 47);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            radius: 999.0,
            iterations: 0,
            strength: 99.0,
            edge_pin: -1.0,
            mix: 2.0,
        }
        .sanitized();
        assert_eq!(s.radius, MAX_RADIUS);
        assert_eq!(s.iterations, 0);
        assert_eq!(s.strength, MAX_STRENGTH);
        assert_eq!(s.edge_pin, 0.0);
        assert_eq!(s.mix, 1.0);
        let s = Settings {
            radius: f32::NAN,
            iterations: 1000,
            strength: f32::INFINITY,
            edge_pin: f32::NAN,
            mix: f32::NEG_INFINITY,
        }
        .sanitized();
        let d = Settings::default();
        assert_eq!(s.radius, d.radius);
        assert_eq!(s.iterations, MAX_ITERATIONS);
        assert_eq!(s.strength, d.strength);
        assert_eq!(s.edge_pin, d.edge_pin);
        assert_eq!(s.mix, d.mix);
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
    fn zero_radius_strength_or_iterations_is_the_identity() {
        let img = image(23, 17, |x, y| {
            [x as f32 / 22.0, ((x * y) % 7) as f32 / 6.0, 0.37, 1.0]
        });
        for s in [
            Settings {
                radius: 0.0,
                ..Settings::default()
            },
            Settings {
                strength: 0.0,
                ..Settings::default()
            },
            Settings {
                iterations: 0,
                ..Settings::default()
            },
        ] {
            assert_eq!(render(s, &img), img, "{s:?}");
        }
        // the maxima stay finite
        let s = Settings {
            radius: MAX_RADIUS,
            iterations: MAX_ITERATIONS,
            strength: MAX_STRENGTH,
            ..Settings::default()
        };
        assert!(render(s, &img)
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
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
                radius: MAX_RADIUS,
                iterations: MAX_ITERATIONS,
                strength: MAX_STRENGTH,
                ..Settings::default()
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!("ZZ {s:?} {:.0}ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    #[test]
    fn constant_image_is_the_identity_at_any_setting() {
        // A flat field's centroid is the pixel itself (up to float
        // dust in the moment ratio), so positions barely move and
        // sampling a constant field returns the constant. Alpha is
        // passed through exactly.
        let img = image(37, 29, |_, _| [0.3, 0.55, 0.8, 0.6]);
        for s in [
            Settings::default(),
            Settings {
                radius: MAX_RADIUS,
                iterations: MAX_ITERATIONS,
                strength: MAX_STRENGTH,
                edge_pin: 0.0,
                mix: 1.0,
            },
            Settings {
                radius: MIN_RADIUS,
                iterations: 1,
                strength: MIN_STRENGTH,
                edge_pin: 0.5,
                mix: 0.7,
            },
        ] {
            let out = render(s, &img);
            for (p, q) in out.pixels.iter().zip(&img.pixels) {
                for c in 0..3 {
                    assert!((p[c] - q[c]).abs() < 1e-6, "{s:?} {p:?} vs {q:?}");
                }
                assert_eq!(p[3], q[3]);
            }
        }
        // Black is flat too (its weight is the floor alone).
        let black = image(21, 15, |_, _| [0.0, 0.0, 0.0, 1.0]);
        let out = render(Settings::default(), &black);
        assert_eq!(out, black);
    }

    #[test]
    fn pinned_border_is_exactly_the_source() {
        // Busy deterministic pattern; with the default pin the
        // border rows and columns must come back bit-exact (their
        // positions never move), while the interior does move.
        let img = image(64, 48, |x, y| {
            let v = ((x * 31 + y * 17) % 23) as f32 / 22.0;
            [v, 1.0 - v, ((x + y) % 7) as f32 / 6.0, 1.0]
        });
        let out = render(Settings::default(), &img);
        let (w, h) = (64, 48);
        for x in 0..w {
            assert_eq!(out.pixels[x], img.pixels[x], "top row x={x}");
            assert_eq!(
                out.pixels[(h - 1) * w + x],
                img.pixels[(h - 1) * w + x],
                "bottom row x={x}"
            );
        }
        for y in 0..h {
            assert_eq!(out.pixels[y * w], img.pixels[y * w], "left col y={y}");
            assert_eq!(
                out.pixels[y * w + w - 1],
                img.pixels[y * w + w - 1],
                "right col y={y}"
            );
        }
        assert_ne!(out, img, "the interior must actually move");
    }

    #[test]
    fn edge_pin_zero_lets_the_border_move() {
        // Black frame, one white block. The corner's centroid sits
        // inside the block, so with pinning off the corner samples
        // the block and turns bright; with the default pin the same
        // corner stays exactly black.
        let img = image(64, 48, |x, y| {
            if (8..40).contains(&x) && (8..40).contains(&y) {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let pinned = render(Settings::default(), &img);
        assert_eq!(pinned.pixels[0], [0.0, 0.0, 0.0, 1.0]);
        let free = render(
            Settings {
                edge_pin: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(
            free.pixels[0][0] > 0.5,
            "corner should sample the block: {:?}",
            free.pixels[0]
        );
    }

    #[test]
    fn bright_mass_grows_into_dark_surroundings() {
        // Dark field, white block on the right. A pixel just left
        // of the block has its centroid inside the block (the
        // block's weight dwarfs the floor-weighted dark field), so
        // its sampling position walks right and the pixel turns
        // bright: the mass grows. A pixel far from the block, in
        // flat darkness, keeps its tone.
        let (w, h) = (96, 64);
        let img = image(w, h, |x, _| {
            if x >= 64 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.1, 0.1, 0.1, 1.0]
            }
        });
        let out = render(Settings::default(), &img);
        let near = out.pixels[32 * w + 58];
        assert!(near[0] > 0.9, "near the block: {near:?}");
        let far = out.pixels[32 * w + 8];
        assert!((far[0] - 0.1).abs() < 0.02, "far from the block: {far:?}");
        // The block's own interior stays white.
        let inside = out.pixels[32 * w + 80];
        assert!((inside[0] - 1.0).abs() < 1e-6, "inside: {inside:?}");
    }

    #[test]
    fn more_iterations_move_further() {
        // The accumulated pull is monotone in the iteration count:
        // a mid-field pixel next to a bright block is brighter
        // after 8 steps than after 1.
        let (w, h) = (96, 64);
        let img = image(w, h, |x, _| {
            if x >= 64 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.1, 0.1, 0.1, 1.0]
            }
        });
        let one = render(
            Settings {
                iterations: 1,
                ..Settings::default()
            },
            &img,
        );
        let eight = render(Settings::default(), &img);
        let p1 = one.pixels[32 * w + 58][0];
        let p8 = eight.pixels[32 * w + 58][0];
        assert!(p8 > p1, "1 step {p1} vs 8 steps {p8}");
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
    }
}
