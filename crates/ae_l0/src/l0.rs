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
//!    f32 lane of [`crate::fft32`], ~1e-5 roundoff per iteration under the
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
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

#[cfg(test)]
use crate::fft::RealFft2;
use crate::fft32::RealFft2F32;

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

/// The D^T term of the solver: `(g, k, j, w, h, x, y) -> (D^T g_j)(x, y)`.
type Adjoint = fn(&[f64], usize, usize, usize, usize, usize, usize) -> f64;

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
    let mut out = solve(&[plane], w, h, lambda, schedule, workers, adjoint_at);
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
    solve(planes, w, h, lambda, schedule, workers, adjoint_at)
}

/// [`smooth_planes_with_workers`] with the default schedule and a worker
/// count chosen from the size.
pub fn smooth_planes(planes: &[&[f64]], w: usize, h: usize, lambda: f64) -> Vec<Vec<f64>> {
    let workers = default_workers(w * h * planes.len());
    smooth_planes_with_workers(planes, w, h, lambda, Schedule::default(), workers)
}

/// The solver, with the D^T term as a parameter so the tests can run a
/// wrong adjoint through the same loop.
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
    // The filter step runs on the f32 FFT lane (approximation policy,
    // 2026-11-28): it is ~80 % of the solver's time and f32 halves its
    // memory traffic. The state, the gradients, the adjoint and the
    // threshold decisions stay in f64; each iteration converts the
    // right-hand side to f32, filters, and converts back, so the f32
    // roundoff (~1e-5 at working sizes, see the fft32 tests) is a
    // per-iteration perturbation, not an accumulating state error.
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

#[cfg(test)]
mod tests {
    use super::*;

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
