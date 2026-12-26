//! L0 gradient minimization of one real plane (Xu et al. 2011).
//!
//! Minimizes `sum (S - I)^2 + lambda * #{p : grad S(p) != 0}` by
//! half-quadratic splitting: with auxiliary gradients `(h, v)` and a weight
//! `beta` that starts at `2 lambda` and is multiplied by `kappa` (2) while it
//! is below `beta_max` (1e5), each iteration
//!
//! 1. takes the forward differences of S (periodic: the last column and row
//!    wrap around to the first) and keeps them only where
//!    `h^2 + v^2 >= lambda / beta` (hard threshold, the exact minimizer of the
//!    `(h, v)` sub-problem);
//! 2. solves `(1 + beta D^T D) S = I + beta D^T (h, v)` with the FFT (the
//!    f32 transforms of [`crate::lanes`], ~1e-5 roundoff per iteration under the
//!    2026-11-28 approximation policy; the rest of the solver is f64):
//!    D^T is applied **in the spatial domain** ([`adjoint`]), and D^T D is
//!    diagonal in Fourier space with the analytic eigenvalues
//!    `(2 - 2 cos wx) + (2 - 2 cos wy)`.
//!
//! The adjoint matters: `(D^T h)(x) = h(x - 1) - h(x)`. Using the conjugate
//! spectrum of the kernel [1, -1] instead gives `h(x) - h(x + 1)` (the
//! negated forward difference, i.e. the true adjoint shifted by one pixel),
//! which no longer solves the normal equations and makes the result look
//! washed out and smeared; the tests check the adjoint identity
//! `<D s, (h, v)> = <s, D^T (h, v)>` and that this variant fails it.

// Pixel loops index several arrays at once; `!(x >= t)` is deliberate (NaN
// goes to the safe branch).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use ae_detmath::sin_cos_precise;
use ae_plugin_kit::parallel::{par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};
use std::sync::Mutex;

#[cfg(test)]
use crate::fft::RealFft2;
use crate::fft32::Fft32;
use crate::lanes::{Response, Scratch, SharedSpectrum, Spectrum, BATCH};
use ae_plugin_kit::pool;
use std::ops::Range;

/// The `beta` schedule of the half-quadratic splitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Schedule {
    /// Factor applied to beta after each iteration (> 1).
    pub kappa: f64,
    /// Iterations run while beta is below this.
    pub beta_max: f64,
}

impl Default for Schedule {
    /// The paper's schedule: kappa = 2, beta_max = 1e5.
    fn default() -> Self {
        Self {
            kappa: 2.0,
            beta_max: 1e5,
        }
    }
}

impl Schedule {
    /// Number of iterations for `lambda` (beta = 2 lambda, 2 lambda kappa,
    /// ... while below beta_max); 0 for a lambda that is not positive or a
    /// schedule that would not end.
    pub fn iterations(&self, lambda: f64) -> usize {
        if !(lambda > 0.0 && lambda.is_finite() && self.kappa > 1.0 && self.beta_max.is_finite()) {
            return 0;
        }
        let mut beta = 2.0 * lambda;
        let mut n = 0;
        while beta < self.beta_max {
            beta *= self.kappa;
            n += 1;
        }
        n
    }
}

/// Forward differences with periodic boundaries:
/// `g[p] = [S(x + 1, y) - S(x, y), S(x, y + 1) - S(x, y)]`.
pub fn gradient(s: &[f64], w: usize, h: usize) -> Vec<[f64; 2]> {
    assert_eq!(s.len(), w * h, "plane size mismatch");
    let mut g = vec![[0.0; 2]; w * h];
    for y in 0..h {
        gradient_row(
            &[s],
            w,
            h,
            y,
            g[y * w..(y + 1) * w].as_flattened_mut(),
            f64::NEG_INFINITY,
        );
    }
    g
}

/// Row y of the forward differences of `k` planes, interleaved per pixel
/// (`out[(x * k + j) * 2 + {0, 1}]` for plane j). A pixel's differences are
/// all set to 0 when their squared magnitude summed over the planes is below
/// `threshold` (the planes share one edge decision).
#[inline]
fn gradient_row<P: AsRef<[f64]>>(
    planes: &[P],
    w: usize,
    h: usize,
    y: usize,
    out: &mut [f64],
    threshold: f64,
) {
    let k = planes.len();
    let (row, down) = (y * w, ((y + 1) % h) * w);
    for x in 0..w {
        let right = row + (x + 1) % w;
        let d = &mut out[x * k * 2..(x + 1) * k * 2];
        let mut magnitude = 0.0;
        for (j, plane) in planes.iter().enumerate() {
            let s = plane.as_ref();
            let c = s[row + x];
            let (dx, dy) = (s[right] - c, s[down + x] - c);
            d[2 * j] = dx;
            d[2 * j + 1] = dy;
            magnitude += dx * dx + dy * dy;
        }
        if !(magnitude >= threshold) {
            d.fill(0.0);
        }
    }
}

/// The adjoint of [`gradient`] (D^T, periodic):
/// `(h(x - 1, y) - h(x, y)) + (v(x, y - 1) - v(x, y))`.
pub fn adjoint(g: &[[f64; 2]], w: usize, h: usize) -> Vec<f64> {
    assert_eq!(g.len(), w * h, "plane size mismatch");
    let g = g.as_flattened();
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = adjoint_at(g, 1, 0, w, h, x, y);
        }
    }
    out
}

/// D^T of plane j of `k` interleaved gradient planes at (x, y).
#[inline]
fn adjoint_at(g: &[f64], k: usize, j: usize, w: usize, h: usize, x: usize, y: usize) -> f64 {
    let at = |p: usize| (p * k + j) * 2;
    let p = at(y * w + x);
    let left = at(y * w + (x + w - 1) % w);
    let up = at(((y + h - 1) % h) * w + x);
    (g[left] - g[p]) + (g[up + 1] - g[p + 1])
}

/// `2 - 2 cos(2 pi k / n)` for k in `0..len`: the eigenvalues of the 1-D
/// periodic D^T D.
fn laplacian_eigenvalues(n: usize, len: usize) -> Vec<f64> {
    (0..len)
        .map(|k| {
            let (_, c) = sin_cos_precise(2.0 * std::f64::consts::PI * k as f64 / n as f64);
            2.0 - 2.0 * c
        })
        .collect()
}

fn default_workers(pixels: usize) -> usize {
    workers_for(
        pixels.saturating_mul(32),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    )
}

/// L0-smoothed copy of a `w x h` plane (row-major) with the default
/// schedule and a worker count chosen from the size.
pub fn smooth(plane: &[f64], w: usize, h: usize, lambda: f64) -> Vec<f64> {
    let workers = default_workers(plane.len());
    smooth_with_workers(plane, w, h, lambda, Schedule::default(), workers)
}

/// [`smooth`] with an explicit schedule and worker count (the result does
/// not depend on the worker count, bit for bit). A lambda that is not
/// positive returns the plane unchanged. The plane's values should be
/// finite.
pub fn smooth_with_workers(
    plane: &[f64],
    w: usize,
    h: usize,
    lambda: f64,
    schedule: Schedule,
    workers: usize,
) -> Vec<f64> {
    let mut out = smooth_planes_with_workers(&[plane], w, h, lambda, schedule, workers);
    out.pop().expect("one plane")
}

/// Vector-valued L0 smoothing (the paper's colour version): the planes are
/// smoothed together, and a pixel's gradient is kept or removed in all of
/// them at once, by `sum_j (h_j^2 + v_j^2) >= lambda / beta`. So edges line
/// up across the planes; with a single plane it is [`smooth_with_workers`].
pub fn smooth_planes_with_workers(
    planes: &[&[f64]],
    w: usize,
    h: usize,
    lambda: f64,
    schedule: Schedule,
    workers: usize,
) -> Vec<Vec<f64>> {
    match smooth_planes_f32(planes, w, h, lambda, schedule, workers) {
        Some(s) => s
            .into_iter()
            .map(|s| s.into_iter().map(f64::from).collect())
            .collect(),
        None => planes.iter().map(|p| p.to_vec()).collect(),
    }
}

/// [`smooth_planes_with_workers`] with the default schedule and a worker
/// count chosen from the size.
pub fn smooth_planes(planes: &[&[f64]], w: usize, h: usize, lambda: f64) -> Vec<Vec<f64>> {
    let workers = default_workers(w * h * planes.len());
    smooth_planes_with_workers(planes, w, h, lambda, Schedule::default(), workers)
}

/// A value of an input plane: f32, or f64 where f32 cannot hold it.
pub trait Sample: Copy + Send + Sync + Into<f64> {
    /// Four values.
    ///
    /// # Safety
    /// For AVX2 CPUs; `p` points to four values.
    #[cfg(target_arch = "x86_64")]
    #[doc(hidden)]
    unsafe fn load4(p: *const Self) -> std::arch::x86_64::__m256d;
}

impl Sample for f32 {
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load4(p: *const Self) -> std::arch::x86_64::__m256d {
        use std::arch::x86_64::*;
        _mm256_cvtps_pd(_mm_loadu_ps(p))
    }
}

impl Sample for f64 {
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load4(p: *const Self) -> std::arch::x86_64::__m256d {
        std::arch::x86_64::_mm256_loadu_pd(p)
    }
}

/// [`smooth_planes_with_workers`] without the detour over f64: every
/// iteration ends with an f32 filter, so the result is exactly f32. `None`
/// when there is nothing to iterate (the result is the input).
pub fn smooth_planes_f32<P: Sample>(
    planes: &[&[P]],
    w: usize,
    h: usize,
    lambda: f64,
    schedule: Schedule,
    workers: usize,
) -> Option<Vec<Vec<f32>>> {
    for plane in planes {
        assert_eq!(plane.len(), w * h, "plane size mismatch");
    }
    let iterations = schedule.iterations(lambda);
    if iterations == 0 || w * h == 0 || planes.is_empty() {
        return None;
    }
    let solver = &mut Solver::new(w, h, planes.len(), workers);
    let mut beta = 2.0 * lambda;
    for i in 0..iterations {
        let threshold = lambda / beta;
        if i == 0 {
            solver.forward(planes, beta, threshold);
        } else {
            solver.turn(planes, beta, threshold);
        }
        solver.filter(beta as f32);
        beta *= schedule.kappa;
    }
    let mut out = vec![vec![0.0f32; w * h]; planes.len()];
    solver.inverse(&mut out);
    Some(out)
}

/// The buffers of a solve. An iteration is [`Solver::forward`] (the
/// `(h, v)` sub-problem, the right-hand side and its row FFTs, a few rows at
/// a time, so that no gradient image is stored), [`Solver::filter`] (the
/// division in Fourier space, strip by strip) and [`Solver::inverse`].
/// Between two iterations [`Solver::turn`] does the inverse of one and the
/// forward stage of the next in one sweep, so the image itself is only ever
/// stored once, at the end.
///
/// The filter runs in f32 (approximation policy, 2026-11-28; ~1e-5 roundoff
/// per iteration, see the fft32 tests); the gradients, the adjoint and the
/// threshold decisions are f64.
struct Solver {
    w: usize,
    h: usize,
    workers: usize,
    row: Fft32,
    col: Fft32,
    /// Eigenvalues, `dx` filled up with zeros to whole strips.
    dx: Vec<f32>,
    dy: Vec<f32>,
    /// One per plane.
    spectra: Vec<Spectrum>,
    /// The regions of [`Solver::turn`]: ranges of batches.
    regions: Vec<Range<usize>>,
    /// The rows of each region that its neighbours or its own first and last
    /// batch need later, see [`Edges`].
    edges: Vec<f32>,
    /// Work space of the threads.
    work: Mutex<Vec<Work>>,
}

struct Work {
    fft: Scratch,
    /// A row of every plane for [`Rhs::rows`].
    up: Vec<f64>,
    /// [`BATCH`] rows of every plane: right-hand sides.
    rhs: Vec<f32>,
    /// Two batches of every plane, and one row of every plane.
    window: Vec<f32>,
}

impl Solver {
    fn new(w: usize, h: usize, planes: usize, workers: usize) -> Self {
        let hw = w / 2 + 1;
        let eigenvalues = |n: usize, len: usize| -> Vec<f32> {
            let v = laplacian_eigenvalues(n, len);
            v.into_iter().map(|v| v as f32).collect()
        };
        let mut dx = eigenvalues(w, hw);
        dx.resize(hw.div_ceil(8) * 8, 0.0);
        let (row, col) = (Fft32::new(w), Fft32::new(h));
        let work = (0..workers.max(1)).map(|_| Work {
            fft: Scratch::new(&[&row, &col]),
            up: vec![0.0; planes * w],
            rhs: vec![0.0; planes * BATCH * w],
            window: vec![0.0; planes * (2 * BATCH + 1) * w],
        });
        // At least two batches each, so that most rows are still in the
        // cache when the forward stage reads them.
        let batches = h.div_ceil(BATCH);
        let n = pool::pieces(workers).clamp(1, (batches / 2).max(1));
        let regions: Vec<_> = (0..n)
            .map(|i| i * batches / n..(i + 1) * batches / n)
            .collect();
        Self {
            w,
            h,
            workers,
            work: Mutex::new(work.collect()),
            dx,
            dy: eigenvalues(h, h),
            edges: vec![0.0; regions.len() * Edges::ROWS * planes * w],
            regions,
            spectra: (0..planes).map(|_| Spectrum::new(w, h)).collect(),
            row,
            col,
        }
    }

    /// Calls `f` for the items `0..n` on the worker threads.
    fn each(
        work: &Mutex<Vec<Work>>,
        workers: usize,
        n: usize,
        f: impl Fn(usize, &mut Work) + Sync,
    ) {
        par_rows(&mut vec![(); n], 1, 1, workers, |i, _| {
            let mut own = work
                .lock()
                .expect("not held in f")
                .pop()
                .expect("one per thread");
            f(i, &mut own);
            work.lock().expect("not held in f").push(own);
        });
    }

    /// Row spectra of `I + beta D^T (h, v)`: `(h, v)` are the forward
    /// differences of the image (`s` with its rows, the planes themselves at
    /// first), removed where their squared magnitude is below the threshold
    /// (the exact minimizer of the `(h, v)` sub-problem).
    fn forward<P: Sample>(&mut self, planes: &[&[P]], beta: f64, threshold: f64) {
        let (w, workers) = (self.w, self.workers);
        let (stage, _, work, _) = self.rows(planes, beta, threshold);
        Self::each(work, workers, stage.h.div_ceil(BATCH), |b, work| {
            // SAFETY: each batch is one item.
            unsafe { stage.forward(b, |j, y| &planes[j][y * w..(y + 1) * w], work) };
        });
    }

    /// The parts of the solver that its row stages use.
    #[allow(clippy::type_complexity)]
    fn rows<'a, P>(
        &'a mut self,
        planes: &'a [&'a [P]],
        beta: f64,
        threshold: f64,
    ) -> (
        Rows<'a, P>,
        &'a [Range<usize>],
        &'a Mutex<Vec<Work>>,
        &'a mut [f32],
    ) {
        let stage = Rows {
            w: self.w,
            h: self.h,
            plan: &self.row,
            spectra: self.spectra.iter_mut().map(Spectrum::shared).collect(),
            planes,
            beta,
            threshold,
        };
        (stage, &self.regions, &self.work, &mut self.edges)
    }

    /// [`Solver::inverse`] and [`Solver::forward`] in one sweep per region.
    fn turn<P: Sample>(&mut self, planes: &[&[P]], beta: f64, threshold: f64) {
        let (w, workers) = (self.w, self.workers);
        let (stage, regions, work, edges) = self.rows(planes, beta, threshold);
        let stage = &stage;
        let len = Edges::ROWS * planes.len() * w;
        par_rows(edges, len, 1, workers, |r, edges| {
            let mut own = work
                .lock()
                .expect("not held here")
                .pop()
                .expect("one per thread");
            // SAFETY: each region, with its batches, is one item.
            unsafe { stage.region(regions[r].clone(), edges, &mut own) };
            work.lock().expect("not held here").push(own);
        });
        // The first and the last batch of the regions.
        let edges = Edges {
            rows: edges,
            regions,
            w,
        };
        let mut left: Vec<usize> = regions.iter().flat_map(|r| [r.start, r.end - 1]).collect();
        left.dedup();
        Self::each(work, workers, left.len(), |i, work| {
            // SAFETY: each batch is one item.
            unsafe { stage.forward(left[i], |j, y| edges.row(j, y), work) };
        });
    }

    /// Divides by `1 + beta |D|^2` in Fourier space.
    fn filter(&mut self, beta: f32) {
        let strips = self.spectra[0].strips();
        let spectra: Vec<_> = self.spectra.iter_mut().map(Spectrum::shared).collect();
        let (col, dx, dy) = (&self.col, &self.dx, &self.dy);
        Self::each(
            &self.work,
            self.workers,
            strips * spectra.len(),
            |i, work| {
                let strip = i % strips;
                let response = Response {
                    beta,
                    dx: std::array::from_fn(|k| dx[strip * 8 + k]),
                    dy,
                };
                // SAFETY: each strip is one item.
                unsafe { spectra[i / strips].filter_strip(col, strip, &response, &mut work.fft) };
            },
        );
    }

    /// The filtered planes.
    fn inverse(&mut self, out: &mut [Vec<f32>]) {
        let w = self.w;
        let norm = 1.0 / (w as f32 * self.h as f32);
        for (spectrum, out) in self.spectra.iter_mut().zip(out) {
            let spectrum = spectrum.shared();
            let (row, work) = (&self.row, &self.work);
            par_rows(out, w, BATCH, self.workers, |y0, out| {
                let mut own = work
                    .lock()
                    .expect("not held here")
                    .pop()
                    .expect("one per thread");
                let whole = out.len() == BATCH * w;
                let Work {
                    fft, window: rows, ..
                } = &mut own;
                let to = if whole {
                    &mut *out
                } else {
                    &mut rows[..BATCH * w]
                };
                // SAFETY: each batch is one item.
                unsafe { spectrum.inverse_rows(row, y0 / BATCH, norm, to, fft) };
                if !whole {
                    out.copy_from_slice(&rows[..out.len()]);
                }
                work.lock().expect("not held here").push(own);
            });
        }
    }
}

/// The rows of the image that [`Rows::region`] keeps: per region and plane its
/// first and last batch, the first row of its second batch and the last row
/// of its last but one.
struct Edges<'a> {
    rows: &'a [f32],
    regions: &'a [Range<usize>],
    w: usize,
}

impl Edges<'_> {
    const ROWS: usize = 2 * BATCH + 2;
    /// Offsets of the parts in a plane's rows.
    const FIRST: usize = 0;
    const LAST: usize = BATCH;
    const SECOND: usize = 2 * BATCH;
    const LAST_BUT_ONE: usize = 2 * BATCH + 1;

    /// Row `y` of plane `j`.
    fn row(&self, j: usize, y: usize) -> &[f32] {
        let b = y / BATCH;
        let r = self.regions.partition_point(|r| r.end <= b);
        let at = match &self.regions[r] {
            r if b == r.start => Self::FIRST + y % BATCH,
            r if b == r.end - 1 => Self::LAST + y % BATCH,
            _ if y.is_multiple_of(BATCH) => Self::SECOND,
            _ => Self::LAST_BUT_ONE,
        };
        let planes = self.rows.len() / (self.regions.len() * Self::ROWS * self.w);
        let at = ((r * planes + j) * Self::ROWS + at) * self.w;
        &self.rows[at..at + self.w]
    }
}

/// The row stages of one iteration.
struct Rows<'a, P> {
    w: usize,
    h: usize,
    plan: &'a Fft32,
    spectra: Vec<SharedSpectrum<'a>>,
    planes: &'a [&'a [P]],
    beta: f64,
    threshold: f64,
}

impl<P: Sample> Rows<'_, P> {
    /// The forward stage of batch `b`; `s(j, y)` is row `y` of plane `j` of
    /// the image.
    ///
    /// # Safety
    /// No other thread uses batch `b` or any strip meanwhile.
    unsafe fn forward<'s, S: Sample + 's>(
        &self,
        b: usize,
        s: impl Fn(usize, usize) -> &'s [S],
        work: &mut Work,
    ) {
        let (w, h) = (self.w, self.h);
        let (y0, k) = (b * BATCH, self.planes.len());
        let n = BATCH.min(h - y0);
        let mut around = Vec::with_capacity(k * (n + 2));
        let mut input = Vec::with_capacity(k * n);
        for (j, plane) in self.planes.iter().enumerate() {
            around.extend((0..n + 2).map(|i| s(j, (y0 + i + h - 1) % h)));
            input.extend(plane[y0 * w..(y0 + n) * w].chunks_exact(w));
        }
        let rhs = Rhs {
            planes: k,
            n,
            input: &input,
            s: &around,
            beta: self.beta,
            threshold: self.threshold,
        };
        rhs.rows(&mut work.up, &mut work.rhs);
        for (spectrum, rows) in self
            .spectra
            .iter()
            .zip(work.rhs.chunks_exact_mut(BATCH * w))
        {
            rows[n * w..].fill(0.0);
            spectrum.forward_rows(self.plan, b, rows, &mut work.fft);
        }
    }

    /// The inverse stage of the batches of a region, and the forward stage of
    /// those between its first and last one, whose neighbouring rows are at
    /// hand. The rows the others need go to `edges`.
    ///
    /// # Safety
    /// No other thread uses these batches or any strip meanwhile.
    unsafe fn region(&self, region: Range<usize>, edges: &mut [f32], work: &mut Work) {
        let (w, k) = (self.w, self.planes.len());
        let norm = 1.0 / (w as f32 * self.h as f32);
        let (batch, last) = (BATCH * w, region.end - 1);
        // Taken out, because `forward` borrows the rest of `work`.
        let mut window = std::mem::take(&mut work.window);
        let (above, window_rows) = window.split_at_mut(k * w);
        // Batches of the region's middle take turns in two buffers.
        let (even, odd) = window_rows.split_at_mut(k * batch);
        let (mut now, mut before) = (even, odd);
        let edge = |j: usize, part: usize| (j * Edges::ROWS + part) * w;
        for b in region.clone() {
            // `now` holds batch b - 2: keep its last row.
            for j in 0..k {
                let from = (j + 1) * batch - w;
                above[j * w..(j + 1) * w].copy_from_slice(&now[from..from + w]);
                let to = &mut now[j * batch..(j + 1) * batch];
                self.spectra[j].inverse_rows(self.plan, b, norm, to, &mut work.fft);
                let mut keep = |part: usize, rows: &[f32]| {
                    let at = edge(j, part);
                    edges[at..at + rows.len()].copy_from_slice(rows);
                };
                if b == region.start {
                    keep(Edges::FIRST, to);
                }
                if b == region.start + 1 {
                    keep(Edges::SECOND, &to[..w]);
                }
                if b + 1 == last {
                    keep(Edges::LAST_BUT_ONE, &to[batch - w..]);
                }
                if b == last {
                    keep(Edges::LAST, to);
                }
            }
            if b >= region.start + 2 {
                let y0 = (b - 1) * BATCH;
                let row = |j: usize, y: usize| {
                    let (rows, at) = if y < y0 {
                        (&*above, j * w)
                    } else if y < y0 + BATCH {
                        (&*before, j * batch + (y - y0) * w)
                    } else {
                        (&*now, j * batch)
                    };
                    &rows[at..at + w]
                };
                self.forward(b - 1, row, work);
            }
            std::mem::swap(&mut now, &mut before);
        }
        work.window = window;
    }
}

/// `n` rows of `I + beta D^T (h, v)` for each of the planes `s` consists of,
/// [`BATCH`] rows per plane in `out`. `s` holds the `n + 2` rows
/// `y0 - 1 ..= y0 + n` of the first plane, then those of the next, and
/// `input` the `n` rows of I in the same way.
struct Rhs<'a, P, S> {
    planes: usize,
    n: usize,
    input: &'a [&'a [P]],
    s: &'a [&'a [S]],
    beta: f64,
    threshold: f64,
}

impl<P: Sample, S: Sample> Rhs<'_, P, S> {
    /// `up` is work space, a row per plane.
    fn rows(&self, up: &mut [f64], out: &mut [f32]) {
        let (k, w) = (self.planes, self.s[0].len());
        assert!(self.s.len() == k * (self.n + 2) && self.input.len() == k * self.n);
        assert!(self.s.iter().all(|r| r.len() == w) && self.input.iter().all(|r| r.len() == w));
        assert!(up.len() >= k * w && self.n <= BATCH && out.len() >= k * BATCH * w);
        // The kept vertical differences of the row above, then the rows.
        for y in 0..=self.n {
            let mut left = [0.0; MAX_PLANES];
            let mut left_of = Vec::new();
            let left = if k <= MAX_PLANES {
                &mut left[..k]
            } else {
                left_of.resize(k, 0.0);
                &mut left_of[..]
            };
            // h(-1) = h(w - 1)
            self.differences(y, w - 1, |j, h, _| left[j] = h);
            #[allow(unused_mut)]
            let mut from = 0;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: the feature and the lengths were checked above.
                from = unsafe {
                    match k {
                        1 => self.row_avx2::<1>(y, left, up, out),
                        2 => self.row_avx2::<2>(y, left, up, out),
                        _ => 0,
                    }
                };
            }
            for x in from..w {
                self.differences(y, x, |j, h, v| {
                    if y > 0 {
                        // As `adjoint_at`.
                        let adjoint = (left[j] - h) + (up[j * w + x] - v);
                        let input: f64 = self.input[j * self.n + y - 1][x].into();
                        out[(j * BATCH + y - 1) * w + x] = (input + self.beta * adjoint) as f32;
                    }
                    left[j] = h;
                    up[j * w + x] = v;
                });
            }
        }
    }

    /// Calls `f(j, h, v)` with the kept differences of plane j at x in row
    /// `y0 + y - 1` (as `gradient_row`).
    #[inline(always)]
    fn differences(&self, y: usize, x: usize, mut f: impl FnMut(usize, f64, f64)) {
        let w = self.s[0].len();
        let right = if x + 1 < w { x + 1 } else { 0 };
        let d = |j: usize| {
            let (row, down) = (
                self.s[j * (self.n + 2) + y],
                self.s[j * (self.n + 2) + y + 1],
            );
            let c: f64 = row[x].into();
            (row[right].into() - c, down[x].into() - c)
        };
        let mut magnitude = 0.0;
        for j in 0..self.planes {
            let (h, v) = d(j);
            magnitude += h * h + v * v;
        }
        for j in 0..self.planes {
            let (h, v) = d(j);
            if magnitude >= self.threshold {
                f(j, h, v);
            } else {
                f(j, 0.0, 0.0);
            }
        }
    }

    /// The columns of row `y` that fill whole vectors; returns their number.
    ///
    /// # Safety
    /// For AVX2 CPUs, `K` planes, and the lengths checked in [`Rhs::rows`].
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn row_avx2<const K: usize>(
        &self,
        y: usize,
        left: &mut [f64],
        up: &mut [f64],
        out: &mut [f32],
    ) -> usize {
        use std::arch::x86_64::*;
        assert!(K == self.planes && K == left.len());
        let w = self.s[0].len();
        let (threshold, beta) = (_mm256_set1_pd(self.threshold), _mm256_set1_pd(self.beta));
        let zero = _mm256_setzero_pd();
        let mut before = [zero; K];
        let (mut row, mut down, mut input) = (
            [std::ptr::null(); K],
            [std::ptr::null(); K],
            [std::ptr::null(); K],
        );
        for j in 0..K {
            before[j] = _mm256_set1_pd(left[j]);
            row[j] = self.s[j * (self.n + 2) + y].as_ptr();
            down[j] = self.s[j * (self.n + 2) + y + 1].as_ptr();
            if y > 0 {
                input[j] = self.input[j * self.n + y - 1].as_ptr();
            }
        }
        let (up, out) = (up.as_mut_ptr(), out.as_mut_ptr());
        let mut x = 0;
        while x + 4 < w {
            let (mut h, mut v) = ([zero; K], [zero; K]);
            let mut magnitude = zero;
            for j in 0..K {
                let c = S::load4(row[j].add(x));
                h[j] = _mm256_sub_pd(S::load4(row[j].add(x + 1)), c);
                v[j] = _mm256_sub_pd(S::load4(down[j].add(x)), c);
                let m = _mm256_add_pd(_mm256_mul_pd(h[j], h[j]), _mm256_mul_pd(v[j], v[j]));
                magnitude = if j == 0 {
                    m
                } else {
                    _mm256_add_pd(magnitude, m)
                };
            }
            let keep = _mm256_cmp_pd::<_CMP_GE_OQ>(magnitude, threshold);
            for j in 0..K {
                let (h, v) = (_mm256_and_pd(h[j], keep), _mm256_and_pd(v[j], keep));
                let up = up.add(j * w + x);
                if y > 0 {
                    let across = _mm256_permute2f128_pd::<0x21>(before[j], h);
                    let left = _mm256_shuffle_pd::<0b0101>(across, h);
                    let adjoint = _mm256_add_pd(
                        _mm256_sub_pd(left, h),
                        _mm256_sub_pd(_mm256_loadu_pd(up), v),
                    );
                    let sum =
                        _mm256_add_pd(P::load4(input[j].add(x)), _mm256_mul_pd(beta, adjoint));
                    _mm_storeu_ps(out.add((j * BATCH + y - 1) * w + x), _mm256_cvtpd_ps(sum));
                }
                _mm256_storeu_pd(up, v);
                before[j] = h;
            }
            x += 4;
        }
        for j in 0..K {
            left[j] = _mm_cvtsd_f64(_mm256_castpd256_pd128(_mm256_permute4x64_pd::<3>(
                before[j],
            )));
        }
        x
    }
}

/// Planes whose work space needs no allocation in [`Rhs::rows`].
const MAX_PLANES: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft32::RealFft2F32;
    use ae_plugin_kit::parallel::for_each_row_chunk;

    /// The D^T term of the solver: `(g, k, j, w, h, x, y) -> (D^T g_j)(x, y)`.
    type Adjoint = fn(&[f64], usize, usize, usize, usize, usize, usize) -> f64;

    /// The solver written out stage by stage, one value at a time: what
    /// [`Solver`] must compute bit for bit. The D^T term is a parameter, so that
    /// a wrong adjoint can run through the same loop.
    fn solve(
        planes: &[&[f64]],
        w: usize,
        h: usize,
        lambda: f64,
        schedule: Schedule,
        workers: usize,
        adjoint: Adjoint,
    ) -> Vec<Vec<f64>> {
        for plane in planes {
            assert_eq!(plane.len(), w * h, "plane size mismatch");
        }
        let k = planes.len();
        let iterations = schedule.iterations(lambda);
        let mut s: Vec<Vec<f64>> = planes.iter().map(|p| p.to_vec()).collect();
        if iterations == 0 || w * h == 0 || k == 0 {
            return s;
        }
        let dx = laplacian_eigenvalues(w, w / 2 + 1);
        let dy = laplacian_eigenvalues(h, h);
        let dx32: Vec<f32> = dx.iter().map(|&v| v as f32).collect();
        let dy32: Vec<f32> = dy.iter().map(|&v| v as f32).collect();
        let mut fft = RealFft2F32::new(w, h);
        let mut s32 = vec![0.0f32; w * h];
        let mut g = vec![0.0f64; w * h * k * 2];
        let mut beta = 2.0 * lambda;
        for _ in 0..iterations {
            // (h, v) sub-problem: hard threshold of the forward differences.
            let threshold = lambda / beta;
            {
                let s = &s;
                for_each_row_chunk(&mut g, w * k * 2, workers, |first_row, chunk| {
                    for (r, out) in chunk.chunks_exact_mut(w * k * 2).enumerate() {
                        gradient_row(s, w, h, first_row + r, out, threshold);
                    }
                });
            }
            for (j, (s, plane)) in s.iter_mut().zip(planes).enumerate() {
                // S sub-problem: right-hand side I + beta D^T (h, v) ...
                let g = &g;
                for_each_row_chunk(s, w, workers, |first_row, chunk| {
                    for (r, row) in chunk.chunks_exact_mut(w).enumerate() {
                        let y = first_row + r;
                        for x in 0..w {
                            row[x] = plane[y * w + x] + beta * adjoint(g, k, j, w, h, x, y);
                        }
                    }
                });
                // ... divided by 1 + beta |D|^2 in Fourier space (f32 lane).
                for (d, v) in s32.iter_mut().zip(s.iter()) {
                    *d = *v as f32;
                }
                let (dx, dy) = (&dx32, &dy32);
                let beta32 = beta as f32;
                fft.filter(&mut s32, workers, |kx, ky| {
                    1.0 / (1.0 + beta32 * (dx[kx] + dy[ky]))
                });
                for (d, v) in s.iter_mut().zip(s32.iter()) {
                    *d = *v as f64;
                }
            }
            beta *= schedule.kappa;
        }
        s
    }

    #[test]
    fn the_solver_has_the_bits_of_the_reference() {
        let sizes = [
            (1, 1),
            (1, 7),
            (6, 1),
            (2, 2),
            (7, 5),
            (8, 5),
            (13, 11),
            (16, 17),
            (37, 29),
            (45, 31),
            (62, 34),
            (64, 48),
            (81, 50),
            (108, 25),
            (211, 18),
            (320, 36),
            (9, 100),
        ];
        for (w, h) in sizes {
            // Exact zeros as well: their signs count.
            let a: Vec<f64> = cartoon(w, h).iter().map(|v| v * 0.37).collect();
            let b: Vec<f64> = plane(w, h, 3).iter().map(|v| v.max(0.0)).collect();
            for planes in [&[&a[..]][..], &[&b], &[&a, &b]] {
                for lambda in [0.002, 0.04] {
                    let schedule = Schedule::default();
                    let want = solve(planes, w, h, lambda, schedule, 2, adjoint_at);
                    let got = smooth_planes_with_workers(planes, w, h, lambda, schedule, 2);
                    let bits = |v: Vec<Vec<f64>>| -> Vec<u64> {
                        v.into_iter().flatten().map(f64::to_bits).collect()
                    };
                    assert_eq!(bits(got), bits(want), "{w}x{h}, {} planes", planes.len());
                }
            }
        }
    }

    fn plane(w: usize, h: usize, salt: u64) -> Vec<f64> {
        (0..(w * h) as u64)
            .map(|i| ae_detmath::unit(salt, i) - 0.5)
            .collect()
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn dot_g(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| x[0] * y[0] + x[1] * y[1])
            .sum()
    }

    /// The prototype's bug: conj(FFT([1, -1])) as the adjoint, which in the
    /// spatial domain is the negated forward difference
    /// `h(x) - h(x + 1) + v(y) - v(y + 1)`.
    fn negated_forward_difference(
        g: &[f64],
        k: usize,
        j: usize,
        w: usize,
        h: usize,
        x: usize,
        y: usize,
    ) -> f64 {
        let at = |p: usize| (p * k + j) * 2;
        let p = at(y * w + x);
        let right = at(y * w + (x + 1) % w);
        let down = at(((y + 1) % h) * w + x);
        (g[p] - g[right]) + (g[p + 1] - g[down + 1])
    }

    #[test]
    fn adjoint_satisfies_the_adjoint_identity() {
        for (w, h) in [(1, 1), (1, 7), (6, 1), (8, 5), (13, 11)] {
            let s = plane(w, h, 1);
            let gh = plane(w, h, 2);
            let gv = plane(w, h, 3);
            let g: Vec<[f64; 2]> = gh.iter().zip(&gv).map(|(a, b)| [*a, *b]).collect();
            let lhs = dot_g(&gradient(&s, w, h), &g);
            let rhs = dot(&s, &adjoint(&g, w, h));
            assert!((lhs - rhs).abs() < 1e-12, "{w}x{h}: {lhs} vs {rhs}");
        }
    }

    #[test]
    fn the_negated_forward_difference_is_not_the_adjoint() {
        let (w, h) = (13, 11);
        let s = plane(w, h, 1);
        let g: Vec<[f64; 2]> = plane(w, h, 2)
            .into_iter()
            .zip(plane(w, h, 3))
            .map(|(a, b)| [a, b])
            .collect();
        let lhs = dot_g(&gradient(&s, w, h), &g);
        let wrong: Vec<f64> = (0..w * h)
            .map(|p| negated_forward_difference(g.as_flattened(), 1, 0, w, h, p % w, p / w))
            .collect();
        assert!((lhs - dot(&s, &wrong)).abs() > 0.1);
        // ... and the adjoint is not the negated forward difference either
        let right = adjoint(&g, w, h);
        assert!(right.iter().zip(&wrong).any(|(a, b)| (a - b).abs() > 0.1));
    }

    #[test]
    fn analytic_denominator_is_the_spatial_dtd() {
        // IFFT((2 - 2 cos wx + 2 - 2 cos wy) FFT(s)) == D^T D s
        for (w, h) in [(1, 1), (1, 6), (7, 1), (8, 6), (9, 7), (37, 5)] {
            let s = plane(w, h, 4);
            let want = adjoint(&gradient(&s, w, h), w, h);
            let dx = laplacian_eigenvalues(w, w / 2 + 1);
            let dy = laplacian_eigenvalues(h, h);
            let mut got = s.clone();
            RealFft2::new(w, h).filter(&mut got, 2, |kx, ky| dx[kx] + dy[ky]);
            let err = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-12, "{w}x{h}: {err}");
        }
    }

    #[test]
    fn each_step_solves_the_normal_equations() {
        // One iteration with a huge threshold-free beta schedule: check
        // (1 + beta D^T D) S = I + beta D^T g directly in space.
        let (w, h) = (12, 9);
        let i = plane(w, h, 6);
        let lambda = 0.01;
        let schedule = Schedule {
            kappa: 2.0,
            beta_max: 4.0 * lambda, // exactly one iteration (beta = 2 lambda)
        };
        assert_eq!(schedule.iterations(lambda), 1);
        let s = smooth_with_workers(&i, w, h, lambda, schedule, 1);
        let beta = 2.0 * lambda;
        let mut g = vec![[0.0; 2]; w * h];
        for y in 0..h {
            gradient_row(
                &[&i],
                w,
                h,
                y,
                g[y * w..(y + 1) * w].as_flattened_mut(),
                lambda / beta,
            );
        }
        let rhs: Vec<f64> = adjoint(&g, w, h)
            .iter()
            .zip(&i)
            .map(|(a, v)| v + beta * a)
            .collect();
        let dtds = adjoint(&gradient(&s, w, h), w, h);
        for p in 0..w * h {
            let lhs = s[p] + beta * dtds[p];
            // Tolerance relaxed from 1e-12 to 1e-6 in the approximation
            // round (2026-11-28): the S sub-problem is solved on the
            // f32 FFT lane, whose roundoff here measures ~2e-8.
            assert!(
                (lhs - rhs[p]).abs() < 1e-6,
                "pixel {p}: {lhs} vs {}",
                rhs[p]
            );
        }
    }

    #[test]
    fn schedule_matches_the_prototype() {
        let s = Schedule::default();
        // beta = 2 lambda, doubled while < 1e5
        assert_eq!(s.iterations(0.002), 25);
        assert_eq!(s.iterations(0.01), 23);
        assert_eq!(s.iterations(0.04), 21);
        assert_eq!(s.iterations(0.0), 0);
        assert_eq!(s.iterations(-1.0), 0);
        assert_eq!(s.iterations(f64::NAN), 0);
        assert_eq!(s.iterations(1e6), 0);
        let stuck = Schedule {
            kappa: 1.0,
            beta_max: 1e5,
        };
        assert_eq!(stuck.iterations(0.01), 0);
    }

    /// A piecewise-constant image (three regions) plus a ramp and noise.
    fn cartoon(w: usize, h: usize) -> Vec<f64> {
        (0..w * h)
            .map(|p| {
                let (x, y) = ((p % w) as f64, (p / w) as f64);
                let base = if x < w as f64 * 0.4 {
                    0.2
                } else if y < h as f64 * 0.5 {
                    0.8
                } else {
                    0.5
                };
                base + 0.1 * x / w as f64 + 0.05 * (ae_detmath::unit(7, p as u64) - 0.5)
            })
            .collect()
    }

    fn strong_fraction(s: &[f64], w: usize, h: usize, t: f64) -> f64 {
        let g = gradient(s, w, h);
        g.iter()
            .filter(|d| (d[0] * d[0] + d[1] * d[1]).sqrt() > t)
            .count() as f64
            / g.len() as f64
    }

    #[test]
    fn smoothing_removes_small_gradients_and_keeps_edges() {
        let (w, h) = (64, 48);
        let i = cartoon(w, h);
        let before = strong_fraction(&i, w, h, 0.01);
        let s = smooth(&i, w, h, 0.01);
        let after = strong_fraction(&s, w, h, 0.01);
        assert!(after < 0.5 * before, "{before} -> {after}");
        // the region step (0.2 -> 0.8) survives
        let (y, x0, x1) = (
            h / 4,
            (w as f64 * 0.4) as usize - 3,
            (w as f64 * 0.4) as usize + 3,
        );
        assert!(s[y * w + x1] - s[y * w + x0] > 0.4);
        // flat inside a region
        let row = &s[(h / 4) * w + 2..(h / 4) * w + 10];
        let spread = row.iter().cloned().fold(f64::MIN, f64::max)
            - row.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread < 0.02, "{spread}");
    }

    #[test]
    fn the_wrong_adjoint_smooths_worse() {
        let (w, h) = (64, 48);
        let i = cartoon(w, h);
        let schedule = Schedule::default();
        let right = solve(&[&i], w, h, 0.01, schedule, 1, adjoint_at).remove(0);
        let wrong = solve(&[&i], w, h, 0.01, schedule, 1, negated_forward_difference).remove(0);
        let (fr, fw) = (
            strong_fraction(&right, w, h, 0.01),
            strong_fraction(&wrong, w, h, 0.01),
        );
        assert!(fr < fw, "right {fr}, wrong {fw}");
    }

    #[test]
    fn larger_lambda_strays_further_from_the_input() {
        // A larger lambda trades fidelity for fewer edges: the residual
        // sum (S - I)^2 grows. (Gradient counts need not fall monotonically
        // on a small image: a larger lambda turns a ramp into a staircase of
        // a few strong steps.)
        let (w, h) = (64, 48);
        let i = cartoon(w, h);
        let mut last = 0.0;
        for lambda in [0.0005, 0.002, 0.01, 0.04, 0.2] {
            let s = smooth(&i, w, h, lambda);
            let residual: f64 = s.iter().zip(&i).map(|(a, b)| (a - b) * (a - b)).sum();
            assert!(residual > last, "lambda {lambda}: residual {residual}");
            last = residual;
        }
    }

    #[test]
    fn flat_planes_and_lambda_zero_are_unchanged() {
        let (w, h) = (10, 7);
        let flat = vec![0.375; w * h];
        let s = smooth(&flat, w, h, 0.02);
        assert!(s.iter().all(|v| (v - 0.375).abs() < 1e-12));
        let i = plane(w, h, 8);
        assert_eq!(smooth(&i, w, h, 0.0), i);
        assert!(smooth(&[], 0, 0, 0.01).is_empty());
        assert!(smooth(&[], 0, 5, 0.01).is_empty());
    }

    #[test]
    fn planes_share_their_edges() {
        let (w, h) = (40, 30);
        let i = cartoon(w, h);
        // one plane: the same as smooth
        let one = smooth_planes(&[&i], w, h, 0.01);
        assert_eq!(one[0], smooth(&i, w, h, 0.01));
        // a plane proportional to another stays proportional (the masks
        // are shared and the update is linear for fixed masks)
        let half: Vec<f64> = i.iter().map(|v| 0.5 * v).collect();
        let both = smooth_planes(&[&half, &i], w, h, 0.01);
        for (a, b) in both[0].iter().zip(&both[1]) {
            assert!((a - 0.5 * b).abs() < 1e-12);
        }
        // a flat plane next to a textured one stays flat
        let flat = vec![0.25; w * h];
        let mixed = smooth_planes(&[&flat, &i], w, h, 0.01);
        assert!(mixed[0].iter().all(|v| (v - 0.25).abs() < 1e-12));
    }

    #[test]
    fn bit_identical_for_any_worker_count() {
        let (w, h) = (37, 29);
        let i = cartoon(w, h);
        let bits = |workers| {
            smooth_with_workers(&i, w, h, 0.01, Schedule::default(), workers)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        let one = bits(1);
        for workers in [2, 3, 8] {
            assert_eq!(one, bits(workers), "workers = {workers}");
        }
    }
}
