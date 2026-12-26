//! What a wide Gaussian blur gives, nearly, at a small part of its work, and
//! how far that can be off.
//!
//! Along one direction the kernel is a smooth function cut off after four
//! sigma. Continued beyond its ends by exponentials it is, up to about 3e-7,
//! a quintic spline through weighted sums a quarter of a sigma apart, and
//! the exponentials are a running sum each. In both directions together the
//! blur is the spline surface less the exponentials of one direction with
//! the kernel of the other, for which a coarser spline is good enough.
//!
//! The blur itself is a long chain of rounded additions, and mostly it is
//! that rounding that keeps a step of 1/255 in doubt.

use super::blur::{each, numbers, Bands, Eight, Shared, SIDE};
use super::BARE;
use std::arch::x86_64::*;
use std::cell::RefCell;

/// Unit of rounding.
const U: f64 = 1.0 / (1u64 << 24) as f64;

/// The central B-spline of a degree.
fn bump(t: f64, degree: usize) -> f64 {
    let (mut sum, mut of) = (0.0, 1.0f64);
    for k in 0..=degree + 1 {
        let u = t + (degree + 1) as f64 / 2.0 - k as f64;
        if u > 0.0 {
            sum += of * u.powi(degree as i32);
        }
        of *= -((degree + 1 - k) as f64) / (k + 1) as f64;
    }
    sum / (1..=degree).map(|k| k as f64).product::<f64>()
}

/// A symmetric kernel as a spline of a `degree` through weighted sums.
struct Fit {
    degree: usize,
    /// Rows from one sum to the next.
    every: usize,
    /// Weights of the rows at a distance from a sum's own one.
    near: Vec<f64>,
    /// Weights of the sums at a distance from a knot, for its value.
    far: Vec<f64>,
    /// For every row between two knots the weights of the knots around it.
    spline: Vec<Vec<f64>>,
    /// The largest sum of differences to the kernel over the rows.
    error: f64,
}

impl Fit {
    /// `want`: the kernel from its centre on.
    fn new(want: &[f64], every: usize, degree: usize) -> Option<Self> {
        let d = every as i64;
        let half = (degree as i64 + 1) / 2;
        let near: Vec<f64> = (0..half * d)
            .map(|i| bump(i as f64 / d as f64, degree) / d as f64)
            .collect();
        // Knots around a row: from `1 - half` to `half` after the one above.
        let spline: Vec<Vec<f64>> = (0..d)
            .map(|p| {
                (1 - half..=half)
                    .map(|m| bump(p as f64 / d as f64 - m as f64, degree))
                    .collect()
            })
            .collect();
        let reach = (want.len() - 1).div_ceil(every);
        let ext = ((reach as i64 + 2 * half) * d) as usize;
        let want = |i: usize| want.get(i.abs_diff(ext)).copied().unwrap_or(0.0);
        // The share of every far weight in the weight at offset `i - ext`
        // for the row `p`: only a few are not 0, from `first` on.
        let share = |p: usize, i: usize, out: &mut Vec<f64>| -> i64 {
            let at = i as i64 - ext as i64 + p as i64;
            // Sums that look at this row, knots that look at them.
            let low = (at - half * d).div_euclid(d) + 1;
            let first = low - half;
            out.clear();
            out.resize((4 * half) as usize, 0.0);
            for m in low..low + 2 * half {
                let Some(n) = near.get((at - m * d).unsigned_abs() as usize) else {
                    continue;
                };
                for (b, s) in spline[p].iter().enumerate() {
                    out[(m - (b as i64 + 1 - half) - first) as usize] += n * s;
                }
            }
            first
        };
        // Least squares; the weights at both sides are the same.
        let n = reach + 1;
        let mut normal = vec![vec![0.0f64; n + 1]; n];
        let mut row = Vec::new();
        let mut some: Vec<(usize, f64)> = Vec::new();
        for p in (0..every).step_by((every / 4).max(1)) {
            for i in 0..=2 * ext {
                let first = share(p, i, &mut row);
                some.clear();
                for (k, &a) in row.iter().enumerate() {
                    let j = (first + k as i64).unsigned_abs() as usize;
                    if j > reach || a == 0.0 {
                        continue;
                    }
                    match some.iter_mut().find(|s| s.0 == j) {
                        Some(s) => s.1 += a,
                        None => some.push((j, a)),
                    }
                }
                for &(j, a) in &some {
                    for &(k, b) in &some {
                        normal[j][k] += a * b;
                    }
                    normal[j][n] += a * want(i);
                }
            }
        }
        let far = solve(normal)?;
        let mut error = 0.0f64;
        for p in 0..every {
            let mut sum = 0.0;
            for i in 0..=2 * ext {
                let first = share(p, i, &mut row);
                let v: f64 = row
                    .iter()
                    .enumerate()
                    .filter_map(|(k, a)| {
                        Some(a * far.get((first + k as i64).unsigned_abs() as usize)?)
                    })
                    .sum();
                sum += (v - want(i)).abs();
            }
            error = error.max(sum);
        }
        error.is_finite().then_some(Self {
            degree,
            every,
            near,
            far,
            spline,
            error,
        })
    }

    /// Knots before the first row.
    fn before(&self) -> usize {
        self.degree / 2
    }

    /// Knots whose value is needed for `n` rows.
    fn knots(&self, n: usize) -> usize {
        (n - 1) / self.every + self.degree + 1
    }

    /// Sums before the first row; that one and the last sum see nothing but
    /// the row at the edge.
    fn sums_before(&self) -> usize {
        self.degree.div_ceil(2)
    }

    fn sums(&self, n: usize) -> usize {
        (n - 1) / self.every + 2 * self.sums_before() + 2
    }

    /// The row that the sum `m` is around.
    fn centre(&self, m: usize) -> i64 {
        (m as i64 - self.sums_before() as i64) * self.every as i64
    }

    /// `add(weight, one sum, the other)` for the value of a knot.
    #[inline(always)]
    fn around(&self, knot: usize, sums: usize, mut add: impl FnMut(f64, usize, usize)) {
        let at = (knot + self.sums_before() - self.before()) as i64;
        let clamped = |m: i64| m.clamp(0, sums as i64 - 1) as usize;
        for (j, &f) in self.far.iter().enumerate() {
            let f = if j == 0 { 0.5 * f } else { f };
            add(f, clamped(at - j as i64), clamped(at + j as i64));
        }
    }
}

/// Solves the system `m[..][..n] x = m[..][n]`.
fn solve(mut m: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = m.len();
    for i in 0..n {
        let pivot = (i..n).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
        m.swap(i, pivot);
        if !(m[i][i].abs() > 0.0) {
            return None;
        }
        let (above, below) = m.split_at_mut(i + 1);
        let top = &above[i];
        for row in below {
            let f = row[i] / top[i];
            if f != 0.0 {
                for (a, b) in row.iter_mut().zip(top).skip(i) {
                    *a -= f * b;
                }
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let sum: f64 = (i + 1..n).map(|j| m[i][j] * x[j]).sum();
        x[i] = (m[i][n] - sum) / m[i][i];
    }
    Some(x)
}

/// How far a value of the blur can be from the surface: rounding depends on
/// the size of the partial sums, thus on the value itself.
struct Slack {
    /// Lines `a + b v`, none of which is below the sum over the kernel of
    /// the smaller one of `v` and what the weights so far add up to.
    lines: [[f32; 2]; 3],
    /// What does not depend on the value.
    base: f32,
}

/// What to do for a kernel.
struct Plan {
    fine: Fit,
    coarse: Fit,
    /// The first weight beyond the kernel's end, and from one to the next.
    end: f64,
    fall: f64,
    radius: usize,
    slack: Slack,
}

impl Plan {
    /// For a symmetric kernel of positive weights that is a Gaussian up to
    /// four sigma, and numbers from 0 to `most`; none if it is too short.
    fn new(kernel: &[f32], most: f32) -> Option<Self> {
        let r = kernel.len() / 2;
        // Finer is more exact and more work.
        let every = if r < 110 { r / 12 } else { r / 14 };
        if every < 2 || !(most >= 0.0 && most.is_finite()) {
            return None;
        }
        let fall = kernel[0] as f64 / kernel[1] as f64;
        let end = kernel[0] as f64 * fall;
        if !(fall > 0.0 && fall < 1.0) {
            return None;
        }
        // Everything after that is less than 2e-9.
        let more = r * 7 / 10;
        let mut want: Vec<f64> = kernel[r..].iter().map(|&k| k as f64).collect();
        let coarse = Fit::new(&want, 2 * every, 3)?;
        want.extend((0..more).map(|t| end * fall.powi(t as i32)));
        let fine = Fit::new(&want, every, 5)?;
        let tail = 2.0 * end / (1.0 - fall);
        let one = fine.error + tail * fall.powi(more as i32);
        let both = 2.0 * one * (1.0 + tail) + one * one + tail * (tail + 2.0 * coarse.error);
        // Partial sums of the weights, for numbers of `most`.
        let mut sum = 0.0;
        let sums: Vec<f64> = kernel
            .iter()
            .map(|&k| {
                sum += k as f64 * 1.0001;
                sum * most as f64
            })
            .collect();
        let line = |v: f64| {
            let v = v * most as f64;
            let above = sums.iter().filter(|&&s| s > v).count() as f64;
            let at: f64 = sums.iter().map(|&s| s.min(v)).sum();
            [(at - above * v) * U * 1.001, above * U * 1.001].map(|v| v as f32)
        };
        Some(Self {
            slack: Slack {
                lines: [0.1, 0.35, 0.7].map(line),
                base: ((both * 1.001 + 3.0 * U) * most as f64) as f32 + 1e-30,
            },
            fine,
            coarse,
            end,
            fall,
            radius: r,
        })
    }
}

/// A pixel that is not decided: the steps found so far, and a bit for every
/// colour that is in doubt.
#[derive(Clone, Copy)]
pub struct Open {
    pub x: u32,
    pub y: u32,
    pub px: u32,
    pub which: u8,
}

/// The surface near the blur of a picture.
pub struct Smooth {
    w: usize,
    plan: Plan,
    /// Values of the fine knots, for every knot along y those along x: first
    /// all reds, then the greens and the blues, as everywhere here.
    knots: Vec<f64>,
    /// The exponentials along x: rows at the coarse knots along y.
    along_x: Vec<f32>,
    /// The exponentials along y: for every row the coarse knots along x.
    along_y: Vec<f32>,
    fine: Vec<Eighth<6>>,
    coarse: Vec<Eighth<4>>,
}

thread_local! {
    static LINE: RefCell<Vec<Eight>> = const { RefCell::new(Vec::new()) };
    static ROWS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

impl Smooth {
    /// None if the kernel is too short, if there are negative or infinite
    /// numbers or no AVX2. `bands` are of `src`.
    pub fn new(src: &[super::Rgb], bands: &Bands, kernel: &[f32], workers: usize) -> Option<Self> {
        if !std::arch::is_x86_feature_detected!("avx2") || kernel.len() / 2 < 32 {
            return None;
        }
        // SAFETY: AVX2 is present.
        let most = unsafe { most(bands, workers) }?;
        let plan = Plan::new(kernel, most)?;
        // SAFETY: AVX2 is present.
        Some(unsafe { Self::of(src.as_flattened(), bands, plan, workers) })
    }

    /// # Safety
    /// Needs AVX2.
    unsafe fn of(src: &[f32], bands: &Bands, plan: Plan, workers: usize) -> Self {
        let (w, h) = (bands.w, bands.h);
        let (fine, coarse) = (&plan.fine, &plan.coarse);
        // Sums along x.
        let (across, wide) = (3 * fine.sums(w), 3 * coarse.sums(w));
        let mut sums = vec![0.0f32; across * h];
        let mut rough = vec![0.0f32; wide * h];
        let (to, to_rough) = (Shared(sums.as_mut_ptr()), Shared(rough.as_mut_ptr()));
        each(h.div_ceil(SIDE), workers, |b| {
            let y = b * SIDE;
            let rows = SIDE.min(h - y);
            // SAFETY: AVX2 is present; these rows are this thread's.
            unsafe {
                let sums = to.part(y * across, rows * across);
                sums_x::<true>(bands.band(b), fine, sums);
                let sums = to_rough.part(y * wide, rows * wide);
                sums_x::<false>(bands.band(b), coarse, sums);
            }
        });
        // The surface's knots: sums along y, then the values.
        let (kx, ky) = (3 * fine.knots(w), fine.knots(h));
        let down = fine.sums(h);
        let mut both = vec![0.0f64; kx * down];
        let to = Shared(both.as_mut_ptr());
        each(down, workers, |m| {
            let mut row = vec![0.0f64; across];
            // SAFETY: AVX2 is present; this row is this thread's.
            unsafe {
                sums_y(&sums, across, fine, m, &mut row);
                values(&row, fine, to.part(m * kx, kx));
            }
        });
        let mut knots = vec![0.0f64; kx * ky];
        let to = Shared(knots.as_mut_ptr());
        each(ky.div_ceil(8), workers, |b| {
            for m in 8 * b..(8 * b + 8).min(ky) {
                // SAFETY: AVX2 is present; this row is this thread's.
                unsafe {
                    let out = to.part(m * kx, kx);
                    fine.around(m, down, |f, i, j| {
                        axpy(f, &both[i * kx..][..kx], &both[j * kx..][..kx], out)
                    });
                }
            }
        });
        // The exponentials along x.
        let n = 3 * w;
        let down = coarse.sums(h);
        let mut lines = vec![0.0f32; n * down];
        let to = Shared(lines.as_mut_ptr());
        const TILE: usize = 384;
        each(n.div_ceil(TILE), workers, |t| {
            let from = t * TILE;
            let count = TILE.min(n - from);
            for m in 0..down {
                // SAFETY: AVX2 is present; this part is this thread's.
                unsafe {
                    rough_y(src, n, coarse, m, from, to.part(m * n + from, count));
                }
            }
        });
        let ky = coarse.knots(h);
        let mut along_x = vec![0.0f32; n * ky];
        let to = Shared(along_x.as_mut_ptr());
        each(ky, workers, |m| {
            let mut row = vec![0.0f32; n];
            // SAFETY: AVX2 is present; this row is this thread's.
            unsafe {
                coarse.around(m, down, |f, i, j| {
                    axpy32(
                        f as f32,
                        &lines[i * n..][..n],
                        &lines[j * n..][..n],
                        &mut row,
                    )
                });
                tails_x(&row, &plan, to.part(m * n, n));
            }
        });
        // And those along y.
        let kx = 3 * coarse.knots(w);
        let mut rows = vec![0.0f32; kx * h];
        let to = Shared(rows.as_mut_ptr());
        each(h.div_ceil(32), workers, |b| {
            for y in 32 * b..(32 * b + 32).min(h) {
                // SAFETY: AVX2 is present; this row is this thread's.
                unsafe { values32(&rough[y * wide..][..wide], coarse, to.part(y * kx, kx)) };
            }
        });
        // SAFETY: AVX2 is present.
        let mut along_y = unsafe { tails_y(&rows, kx, h, &plan) };
        // Eight knots are read from any one on.
        along_y.resize(along_y.len() + 8, 0.0);
        Self {
            w,
            fine: eighths(&plan.fine),
            coarse: eighths(&plan.coarse),
            plan,
            knots,
            along_x,
            along_y,
        }
    }

    /// Puts the blur's steps into the [`BARE`] pixels of row `y`; those that
    /// are in doubt stay bare and are added to `open`.
    pub fn fill(&self, y: usize, px: &mut [u32], open: &mut Vec<Open>) {
        assert!(px.len() == self.w);
        // SAFETY: there is AVX2 if there is a `Smooth`.
        unsafe { self.fill_avx2(y, px, open) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn fill_avx2(&self, y: usize, px: &mut [u32], open: &mut Vec<Open>) {
        let w = self.w;
        let (fine, coarse) = (&self.plan.fine, &self.plan.coarse);
        let (d, e) = (fine.every, coarse.every);
        let (kx, ex) = (3 * fine.knots(w), 3 * coarse.knots(w));
        ROWS.with_borrow_mut(|all| {
            // Eight knots are read from any one on.
            all.resize(kx + 8, 0.0);
            let knots = &mut all[..kx];
            row_of(&self.knots[y / d * kx..], &fine.spline[y % d], knots);
            let knots = all.as_ptr();
            let sides = self.along_y[y * ex..].as_ptr();
            let tails = self.along_x[y / e * 3 * w..][..12 * w].as_ptr();
            let down: [__m256; 4] =
                std::array::from_fn(|b| _mm256_set1_ps(coarse.spline[y % e][b] as f32));
            let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let bare = _mm256_set1_epi32(BARE as i32);
            let s = &self.plan.slack;
            let lines = s.lines.map(|l| l.map(|v| _mm256_set1_ps(v)));
            let base = _mm256_set1_ps(s.base);
            let top = _mm256_castsi256_ps(_mm256_set1_epi32(0x7f80_0000));
            let round = _mm256_set1_ps((16.0 * U) as f32);
            let add = |a, b| _mm256_add_ps(a, b);
            for x in (0..w).step_by(8) {
                let on = _mm256_cmpgt_epi32(_mm256_set1_epi32((w - x) as i32), lanes);
                let to = px.as_mut_ptr().add(x).cast::<i32>();
                let old = _mm256_maskload_epi32(to, on);
                let todo = _mm256_and_si256(_mm256_cmpeq_epi32(old, bare), on);
                if _mm256_testz_si256(todo, todo) != 0 {
                    continue;
                }
                let six = &self.fine[x % d];
                let four = &self.coarse[x % e];
                let (mut found, mut doubt) = (_mm256_setzero_si256(), [0i32; 3]);
                for c in 0..3 {
                    let knot = knots.add(c * (kx / 3) + x / d);
                    let part = |b: usize| {
                        let v = _mm256_permutevar8x32_ps(_mm256_loadu_ps(knot.add(b)), six.which);
                        _mm256_mul_ps(v, six.weights[b])
                    };
                    let knot = sides.add(c * (ex / 3) + x / e);
                    let less = |b: usize| {
                        let v = _mm256_permutevar8x32_ps(_mm256_loadu_ps(knot.add(b)), four.which);
                        _mm256_mul_ps(v, four.weights[b])
                    };
                    let tail = |b: usize| {
                        let v = _mm256_maskload_ps(tails.add((3 * b + c) * w + x), on);
                        _mm256_mul_ps(v, down[b])
                    };
                    let v = add(add(part(0), part(1)), part(2));
                    let v = add(v, add(add(part(3), part(4)), part(5)));
                    let t = add(add(less(0), less(1)), add(less(2), less(3)));
                    let u = add(add(tail(0), tail(1)), add(tail(2), tail(3)));
                    let v = _mm256_sub_ps(v, add(t, u));
                    // Along x the partial sums are up to about `v` in the
                    // mean, along y their largest power of two counts.
                    let v = _mm256_max_ps(v, _mm256_setzero_ps());
                    let of = |v: __m256| {
                        let l = lines.map(|[a, b]| add(a, _mm256_mul_ps(b, v)));
                        _mm256_min_ps(_mm256_min_ps(l[0], l[1]), l[2])
                    };
                    let high = add(_mm256_mul_ps(v, _mm256_set1_ps(1.001)), base);
                    let slack = add(of(high), of(_mm256_and_ps(high, top)));
                    let slack = add(add(slack, base), _mm256_mul_ps(high, round));
                    let lo = super::frame::avx2::whole(_mm256_sub_ps(v, slack));
                    let hi = super::frame::avx2::whole(add(v, slack));
                    let sure = _mm256_castsi256_ps(_mm256_cmpeq_epi32(lo, hi));
                    doubt[c] = !_mm256_movemask_ps(sure) & 255;
                    let shift = _mm_cvtsi32_si128(8 * c as i32);
                    found = _mm256_or_si256(found, _mm256_sll_epi32(lo, shift));
                }
                let any = doubt[0] | doubt[1] | doubt[2];
                let bits = |v| _mm256_movemask_ps(_mm256_castsi256_ps(v));
                if any & bits(todo) == 0 {
                    _mm256_maskstore_epi32(to, todo, found);
                    continue;
                }
                let mut all = [0u32; 8];
                _mm256_storeu_si256(all.as_mut_ptr().cast(), found);
                for (k, px) in all.into_iter().enumerate() {
                    if bits(todo) >> k & 1 == 0 {
                        continue;
                    }
                    if any >> k & 1 == 0 {
                        *to.add(k) = px as i32;
                        continue;
                    }
                    let which = doubt.map(|d| (d >> k & 1) as u8);
                    open.push(Open {
                        x: (x + k) as u32,
                        y: y as u32,
                        px,
                        which: which[0] | which[1] << 1 | which[2] << 2,
                    });
                }
            }
        });
    }
}

/// How eight pixels are made of the knots around them.
struct Eighth<const N: usize> {
    /// The knot of every pixel, counted from that of the first one.
    which: __m256i,
    /// The weights of the `N` knots from there on.
    weights: [__m256; N],
}

/// [`Eighth`] for every place that the first pixel may have between knots.
///
/// # Safety
/// Needs AVX2.
#[target_feature(enable = "avx2")]
unsafe fn eighths<const N: usize>(fit: &Fit) -> Vec<Eighth<N>> {
    let d = fit.every;
    (0..d)
        .map(|p| {
            let which: [i32; 8] = std::array::from_fn(|k| ((p + k) / d) as i32);
            let weights = std::array::from_fn(|b| {
                let v: [f32; 8] = std::array::from_fn(|k| fit.spline[(p + k) % d][b] as f32);
                unsafe { _mm256_loadu_ps(v.as_ptr()) }
            });
            Eighth {
                which: unsafe { _mm256_loadu_si256(which.as_ptr().cast()) },
                weights,
            }
        })
        .collect()
}

/// The largest number, if none is negative and all are finite.
///
/// # Safety
/// Needs AVX2.
unsafe fn most(bands: &Bands, workers: usize) -> Option<f32> {
    #[target_feature(enable = "avx2")]
    fn ends(v: &[f32]) -> [f32; 2] {
        let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for v in v.chunks_exact(8) {
            // SAFETY: eight floats.
            let v = unsafe { _mm256_loadu_ps(v.as_ptr()) };
            // Not a number stays in the second place.
            lo = _mm256_min_ps(v, lo);
            hi = _mm256_max_ps(v, hi);
        }
        let mut l = [0.0f32; 16];
        // SAFETY: twice eight floats.
        unsafe {
            _mm256_storeu_ps(l.as_mut_ptr(), lo);
            _mm256_storeu_ps(l.as_mut_ptr().add(8), hi);
        }
        [
            l[..8].iter().fold(0.0, |a, &b| a.min(b)),
            l[8..].iter().fold(0.0, |a, &b| a.max(b)),
        ]
    }
    let all = ae_plugin_kit::parallel::par_map(bands.h.div_ceil(SIDE), workers, |b| {
        // SAFETY: AVX2 is present.
        unsafe { ends(numbers(bands.band(b))) }
    });
    let lo = all.iter().fold(0.0f32, |a, v| a.min(v[0]));
    let hi = all.iter().fold(0.0f32, |a, v| a.max(v[1]));
    (lo >= 0.0 && hi.is_finite()).then_some(hi)
}

/// The sums along x of a band's rows, in f64 if `EXACT`.
///
/// # Safety
/// Needs AVX2.
#[target_feature(enable = "avx2")]
unsafe fn sums_x<const EXACT: bool>(band: &[Eight], fit: &Fit, out: &mut [f32]) {
    let w = band.len() / 3;
    let count = fit.sums(w);
    // The edges as often as a sum may look at them.
    let pad = (-fit.centre(0)) as usize + fit.near.len();
    let over = fit.centre(count - 1) as usize + fit.near.len() - (w - 1);
    let plane = pad + w + over;
    LINE.with_borrow_mut(|line| {
        line.clear();
        line.reserve(3 * plane);
        for band in band.chunks_exact(w) {
            line.resize(line.len() + pad, band[0]);
            line.extend_from_slice(band);
            line.resize(line.len() + over, band[w - 1]);
        }
        let near32: Vec<f32> = fit.near.iter().map(|&v| v as f32).collect();
        let rows = out.len() / (3 * count);
        for first in (0..count).step_by(8) {
            let n = (count - first).min(8);
            // Eight neighbours in a row, below each other.
            let mut some = [[_mm256_setzero_ps(); 8]; 3];
            for k in 0..n {
                let at = (pad as i64 + fit.centre(first + k)) as usize;
                debug_assert!(at + 1 >= fit.near.len() && at + fit.near.len() <= plane);
                let at = line.as_ptr().add(at).cast::<f32>();
                let found = if EXACT {
                    middle64(at, 8 * plane, &fit.near)
                } else {
                    middle32(at, 8 * plane, &near32)
                };
                for (some, v) in some.iter_mut().zip(found) {
                    some[k] = v;
                }
            }
            for (c, some) in some.into_iter().enumerate() {
                let some = super::blur::turned(some);
                for (k, v) in some.into_iter().enumerate().take(rows) {
                    let to = &mut out[(3 * k + c) * count + first..][..n];
                    if n == 8 {
                        _mm256_storeu_ps(to.as_mut_ptr(), v);
                    } else {
                        let mut l = [0.0f32; 8];
                        _mm256_storeu_ps(l.as_mut_ptr(), v);
                        to.copy_from_slice(&l[..n]);
                    }
                }
            }
        }
    });
}

#[inline]
#[target_feature(enable = "avx2")]
fn halves(v: __m256) -> [__m256d; 2] {
    [
        _mm256_cvtps_pd(_mm256_castps256_ps128(v)),
        _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)),
    ]
}

/// Three vectors `plane` numbers apart, weighed with those on either side.
///
/// # Safety
/// Needs AVX2 and `near.len() - 1` vectors on both sides of each.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn middle64(at: *const f32, plane: usize, near: &[f64]) -> [__m256; 3] {
    let mut acc = [[_mm256_setzero_pd(); 2]; 3];
    let first = _mm256_set1_pd(near[0]);
    for (c, a) in acc.iter_mut().enumerate() {
        let v = halves(_mm256_loadu_ps(at.add(c * plane)));
        *a = v.map(|v| _mm256_mul_pd(v, first));
    }
    for (i, n) in near.iter().enumerate().skip(1) {
        let n = _mm256_broadcast_sd(n);
        for (c, a) in acc.iter_mut().enumerate() {
            let v = _mm256_add_ps(
                _mm256_loadu_ps(at.add(c * plane).sub(8 * i)),
                _mm256_loadu_ps(at.add(c * plane + 8 * i)),
            );
            let [l, h] = halves(v);
            a[0] = _mm256_add_pd(a[0], _mm256_mul_pd(l, n));
            a[1] = _mm256_add_pd(a[1], _mm256_mul_pd(h, n));
        }
    }
    acc.map(|[l, h]| _mm256_set_m128(_mm256_cvtpd_ps(h), _mm256_cvtpd_ps(l)))
}

/// # Safety
/// As [`middle64`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn middle32(at: *const f32, plane: usize, near: &[f32]) -> [__m256; 3] {
    let first = _mm256_set1_ps(near[0]);
    let mut acc: [__m256; 3] = std::array::from_fn(|c| unsafe {
        _mm256_mul_ps(_mm256_loadu_ps(at.add(c * plane)), first)
    });
    for (i, n) in near.iter().enumerate().skip(1) {
        let n = _mm256_broadcast_ss(n);
        for (c, a) in acc.iter_mut().enumerate() {
            let v = _mm256_add_ps(
                _mm256_loadu_ps(at.add(c * plane).sub(8 * i)),
                _mm256_loadu_ps(at.add(c * plane + 8 * i)),
            );
            *a = _mm256_add_ps(*a, _mm256_mul_ps(v, n));
        }
    }
    acc
}

/// The sum `m` along y of rows of `n` numbers.
#[target_feature(enable = "avx2")]
fn sums_y(rows: &[f32], n: usize, fit: &Fit, m: usize, out: &mut [f64]) {
    let last = (rows.len() / n) as i64 - 1;
    let row = |y: i64| &rows[y.clamp(0, last) as usize * n..][..n];
    let at = fit.centre(m);
    // A few cache lines at a time, down all rows.
    for x in (0..n).step_by(32) {
        let end = (x + 32).min(n);
        let out = &mut out[x..end];
        for (i, &f) in fit.near.iter().enumerate() {
            let f = if i == 0 { 0.5 * f } else { f };
            let (a, b) = (&row(at - i as i64)[x..end], &row(at + i as i64)[x..end]);
            for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                *o += (a + b) as f64 * f;
            }
        }
    }
}

/// The sum `m` along y of the numbers `from ..` in rows of `n`.
#[target_feature(enable = "avx2")]
fn rough_y(rows: &[f32], n: usize, fit: &Fit, m: usize, from: usize, out: &mut [f32]) {
    let last = (rows.len() / n) as i64 - 1;
    let at = fit.centre(m);
    let row = |y: i64| &rows[y.clamp(0, last) as usize * n + from..][..out.len()];
    let rows: Vec<(f32, *const f32, *const f32)> = (0..fit.near.len() as i64)
        .map(|i| {
            let f = fit.near[i as usize] as f32;
            let f = if i == 0 { 0.5 * f } else { f };
            (f, row(at - i).as_ptr(), row(at + i).as_ptr())
        })
        .collect();
    let n = out.len();
    let mut x = 0;
    while x + 64 <= n {
        let mut acc = [_mm256_setzero_ps(); 8];
        for &(f, a, b) in &rows {
            let f = _mm256_set1_ps(f);
            for (k, acc) in acc.iter_mut().enumerate() {
                // SAFETY: 64 numbers from `x` on are in all rows.
                let v = unsafe {
                    _mm256_add_ps(
                        _mm256_loadu_ps(a.add(x + 8 * k)),
                        _mm256_loadu_ps(b.add(x + 8 * k)),
                    )
                };
                *acc = _mm256_add_ps(*acc, _mm256_mul_ps(v, f));
            }
        }
        for (k, acc) in acc.into_iter().enumerate() {
            // SAFETY: as above.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(x + 8 * k), acc) };
        }
        x += 64;
    }
    for (x, o) in out.iter_mut().enumerate().skip(x) {
        // SAFETY: a number of all rows.
        *o = rows
            .iter()
            .map(|&(f, a, b)| unsafe { (*a.add(x) + *b.add(x)) * f })
            .sum();
    }
}

/// `out += f (a + b)`.
#[inline]
#[target_feature(enable = "avx2")]
fn axpy(f: f64, a: &[f64], b: &[f64], out: &mut [f64]) {
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o += (a + b) * f;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn axpy32(f: f32, a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o += (a + b) * f;
    }
}

/// The values of the knots along x from the sums there.
#[target_feature(enable = "avx2")]
fn values(sums: &[f64], fit: &Fit, out: &mut [f64]) {
    let first = fit.far.len();
    let (count, n) = (sums.len() / 3, out.len() / 3);
    for (sums, out) in sums.chunks_exact(count).zip(out.chunks_exact_mut(n)) {
        let line = padded(sums, fit);
        for (j, &f) in fit.far.iter().enumerate() {
            let f = if j == 0 { 0.5 * f } else { f };
            axpy(f, &line[first - j..][..n], &line[first + j..][..n], out);
        }
    }
}

#[target_feature(enable = "avx2")]
fn values32(sums: &[f32], fit: &Fit, out: &mut [f32]) {
    let first = fit.far.len();
    let (count, n) = (sums.len() / 3, out.len() / 3);
    for (sums, out) in sums.chunks_exact(count).zip(out.chunks_exact_mut(n)) {
        let line = padded(sums, fit);
        for (j, &f) in fit.far.iter().enumerate() {
            let f = if j == 0 { 0.5 * f as f32 } else { f as f32 };
            axpy32(f, &line[first - j..][..n], &line[first + j..][..n], out);
        }
    }
}

/// A row with its ends repeated so that the values of all knots are weighed
/// sums at a distance from their own place on.
fn padded<T: Copy>(sums: &[T], fit: &Fit) -> Vec<T> {
    // The first knot is one after the first sum, the last one two before the
    // last.
    debug_assert!(fit.sums_before() == fit.before() + 1);
    let reach = fit.far.len() - 1;
    let mut line = vec![sums[0]; reach];
    line.extend_from_slice(sums);
    line.resize(line.len() + reach, sums[sums.len() - 1]);
    line
}

/// The exponentials on both sides beyond the kernel's ends, along a row of
/// three numbers a pixel; `out` gets the reds, the greens and the blues.
#[target_feature(enable = "avx2")]
fn tails_x(row: &[f32], plan: &Plan, out: &mut [f32]) {
    let (w, r) = (row.len() / 3, plan.radius);
    let (end, fall) = (plan.end as f32, plan.fall as f32);
    let pixel = |x: usize| {
        let p = &row[3 * x..][..3];
        _mm_setr_ps(p[0], p[1], p[2], 0.0)
    };
    let step = _mm_set1_ps(fall);
    // Everything beyond an edge is like the pixel there.
    let still = _mm_set1_ps(1.0 / (1.0 - fall));
    let mut sums = vec![_mm_setzero_ps(); w];
    // From the left: those at `r + 1` and more before a pixel.
    let mut a = _mm_mul_ps(pixel(0), still);
    for (x, sum) in sums.iter_mut().enumerate() {
        if x > r {
            a = _mm_add_ps(_mm_mul_ps(a, step), pixel(x - r - 1));
        }
        *sum = a;
    }
    let mut b = _mm_mul_ps(pixel(w - 1), still);
    let end = _mm_set1_ps(end);
    let (red, rest) = out.split_at_mut(w);
    let (green, blue) = rest.split_at_mut(w);
    for (x, sum) in sums.iter().enumerate().rev() {
        if x + r + 1 < w {
            b = _mm_add_ps(_mm_mul_ps(b, step), pixel(x + r + 1));
        }
        let mut v = [0.0f32; 4];
        // SAFETY: four floats.
        unsafe { _mm_storeu_ps(v.as_mut_ptr(), _mm_mul_ps(_mm_add_ps(*sum, b), end)) };
        [red[x], green[x], blue[x]] = [v[0], v[1], v[2]];
    }
}

/// The same along y of rows of `n` numbers.
#[target_feature(enable = "avx2")]
fn tails_y(rows: &[f32], n: usize, h: usize, plan: &Plan) -> Vec<f32> {
    let r = plan.radius;
    let (end, fall) = (plan.end as f32, plan.fall as f32);
    let still = 1.0 / (1.0 - fall);
    let mut out = vec![0.0f32; n * h];
    let mut sum: Vec<f32> = rows[..n].iter().map(|v| v * still).collect();
    for (y, out) in out.chunks_exact_mut(n).enumerate() {
        if y > r {
            for (s, v) in sum.iter_mut().zip(&rows[(y - r - 1) * n..]) {
                *s = *s * fall + v;
            }
        }
        out.copy_from_slice(&sum);
    }
    for (s, v) in sum.iter_mut().zip(&rows[(h - 1) * n..]) {
        *s = v * still;
    }
    for (y, out) in out.chunks_exact_mut(n).enumerate().rev() {
        if y + r + 1 < h {
            for (s, v) in sum.iter_mut().zip(&rows[(y + r + 1) * n..]) {
                *s = *s * fall + v;
            }
        }
        for (o, s) in out.iter_mut().zip(&sum) {
            *o = (*o + s) * end;
        }
    }
    out
}

/// The row between the knots of six rows.
#[inline]
#[target_feature(enable = "avx2")]
fn row_of(rows: &[f64], weights: &[f64], out: &mut [f32]) {
    let n = out.len();
    let w: [f64; 6] = std::array::from_fn(|b| weights[b]);
    let rows: [&[f64]; 6] = std::array::from_fn(|b| &rows[b * n..][..n]);
    for (x, o) in out.iter_mut().enumerate() {
        let part = |b: usize| rows[b][x] * w[b];
        *o = (part(0) + part(1) + part(2) + (part(3) + part(4) + part(5))) as f32;
    }
}
