//! Truncated SVD of an image-sized matrix, host independent (moved out of
//! Sa_svdrank so other effects can use it).
//!
//! ```
//! use ae_svd::{workers_for, Mat, Svd};
//! let a = Mat::from_fn(3, 4, |r, c| (r * 4 + c) as f64);
//! let svd = Svd::new(a.clone(), workers_for(a.rows, a.cols));
//! let rank1 = svd.reconstruct(0..1); // best rank-1 approximation
//! assert_eq!((rank1.rows, rank1.cols), (3, 4));
//! ```
//!
//! For an `r x c` matrix A with r <= c (otherwise Aᵀ is used):
//!
//! 1. Gram matrix G = A Aᵀ (r x r, symmetric) in f64. 4 x 4 register tiles
//!    over column panels; the rows of G are split between threads, every
//!    entry is summed in one fixed order.
//! 2. Householder tridiagonalization G = Q T Qᵀ. G is kept as a full
//!    symmetric matrix so that each step is row-local: the rank-2 update of
//!    step k and the matrix-vector product of step k+1 are done in a single
//!    pass over the rows (split between threads, synchronised by a barrier).
//! 3. Every eigenvalue of T by implicit QL: λ_i = σ_i², all of them, exactly
//!    (up to rounding). So the energy (Σσ²) of any rank is known.
//! 4. Only the top k eigenvectors: inverse iteration on T (re-orthogonalised
//!    within clusters), mapped back with the stored Householder vectors.
//! 5. A_k = U_k (U_kᵀ A): the projection onto the top-k left singular
//!    vectors, which by Eckart–Young is the best rank-k approximation. No
//!    division by σ.
//!
//! Only +, -, *, / and sqrt. Each value is computed by one thread in a fixed
//! order, so the result is bit-identical for every worker count and with or
//! without AVX2 (lanes are explicit arrays; Rust never fuses into FMA).

// Index loops over several arrays at once read better than zips here.
// `!(x > y)` is deliberate (NaN goes to the safe branch).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]
#![allow(clippy::len_without_is_empty)]

use ae_plugin_kit::parallel::{for_each_row_chunk, new_rows};
use ae_plugin_kit::simd::with_avx2;
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

mod kernels;
pub use kernels::Projector;

/// A dense row-major f64 matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut m = Self::zeros(rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                m.data[r * cols + c] = f(r, c);
            }
        }
        m
    }

    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn transposed(&self) -> Mat {
        let mut t = Mat::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                t.data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        t
    }

    /// Squared Frobenius norm.
    pub fn norm2(&self) -> f64 {
        dot(&self.data, &self.data)
    }
}

const LANES: usize = 4;

/// Dot product with four explicit lanes, reduced in a fixed tree.
#[inline(always)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f64; LANES];
    let mut ca = a.chunks_exact(LANES);
    let mut cb = b.chunks_exact(LANES);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for l in 0..LANES {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

#[inline(always)]
fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += alpha * x;
    }
}

/// Worker count used for an `rows x cols` problem.
pub fn workers_for(rows: usize, cols: usize) -> usize {
    ae_plugin_kit::parallel::workers_for(
        rows.saturating_mul(cols),
        ae_plugin_kit::parallel::DEFAULT_MIN_ELEMENTS,
        ae_plugin_kit::parallel::DEFAULT_MAX_WORKERS,
    )
}

// ---------------------------------------------------------------- Gram

const TILE: usize = 4;
const PANEL: usize = 256;

/// G = A Aᵀ (full symmetric `rows x rows`).
///
/// Rows and columns are zero-padded to multiples of 4 (zeros add nothing).
/// Entry (i, j), i <= j, is summed panel by panel (512 columns), four lanes
/// per panel: one fixed order whatever the worker count.
pub fn gram(a: &Mat, workers: usize) -> Mat {
    #[cfg(target_arch = "x86_64")]
    let simd = std::is_x86_feature_detected!("avx");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    gram_with(a, workers, simd)
}

/// [`gram`] with the AVX kernel allowed or not (tests compare the two).
fn gram_with(a: &Mat, workers: usize, simd: bool) -> Mat {
    let m = a.rows;
    let rp = m.div_ceil(TILE) * TILE;
    let cp = a.cols.div_ceil(LANES) * LANES;
    let pad: Cow<[f64]> = if (rp, cp) == (m, a.cols) {
        Cow::Borrowed(&a.data)
    } else {
        let mut pad = vec![0.0f64; rp * cp];
        for r in 0..m {
            pad[r * cp..r * cp + a.cols].copy_from_slice(a.row(r));
        }
        Cow::Owned(pad)
    };
    let blocks = rp / TILE;
    // Upper-triangle tiles of block row b: blocks - b. Split the block rows
    // into contiguous chunks of about equal work.
    let workers = workers.clamp(1, blocks.max(1));
    let total: usize = (0..blocks).map(|b| blocks - b).sum();
    let mut bounds = vec![0usize];
    let mut acc = 0;
    for b in 0..blocks {
        acc += blocks - b;
        if bounds.len() < workers && acc * workers >= total * bounds.len() {
            bounds.push(b + 1);
        }
    }
    if *bounds.last().unwrap() != blocks {
        bounds.push(blocks);
    }
    let mut g = vec![0.0f64; rp * rp];
    {
        let pad: &[f64] = &pad;
        let mut rest: &mut [f64] = &mut g;
        let mut chunks = Vec::new();
        for w in bounds.windows(2) {
            let (head, tail) = rest.split_at_mut((w[1] - w[0]) * TILE * rp);
            chunks.push((w[0], w[1], head));
            rest = tail;
        }
        let run = |b0: usize, b1: usize, out: &mut [f64]| {
            gram_rows(pad, cp, rp, b0, b1, out, simd);
        };
        if chunks.len() == 1 {
            let (b0, b1, out) = chunks.pop().unwrap();
            run(b0, b1, out);
        } else {
            ae_plugin_kit::scoped::scope(|s| {
                for (b0, b1, out) in chunks {
                    s.spawn(move || run(b0, b1, out));
                }
            });
        }
    }
    let mut out = Mat::zeros(m, m);
    for i in 0..m {
        for j in i..m {
            let v = g[i * rp + j];
            out.data[i * m + j] = v;
            out.data[j * m + i] = v;
        }
    }
    out
}

/// Columns of G computed together by the micro-kernel.
const TJ: usize = 3;

/// One 4 x TJ tile over columns `c0..c1` of the padded rows: lane l of
/// acc[ti][tj] sums x[ti][c + l] * y[tj][c + l] over c = c0, c0 + 4, ...
/// (mul then add, never FMA).
#[inline(always)]
fn tile_scalar(
    pad: &[f64],
    cp: usize,
    ri: usize,
    rj: &[usize; TJ],
    c0: usize,
    c1: usize,
) -> [[[f64; LANES]; TJ]; TILE] {
    let mut acc = [[[0.0f64; LANES]; TJ]; TILE];
    let mut c = c0;
    while c < c1 {
        for ti in 0..TILE {
            let o = (ri + ti) * cp + c;
            let x = &pad[o..o + LANES];
            for tj in 0..TJ {
                let q = rj[tj] * cp + c;
                let y = &pad[q..q + LANES];
                for l in 0..LANES {
                    acc[ti][tj][l] += x[l] * y[l];
                }
            }
        }
        c += LANES;
    }
    acc
}

/// The same tile with AVX (the same IEEE operations per lane, in the same
/// order: bit-identical to [`tile_scalar`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn tile_avx(
    pad: &[f64],
    cp: usize,
    ri: usize,
    rj: &[usize; TJ],
    c0: usize,
    c1: usize,
) -> [[[f64; LANES]; TJ]; TILE] {
    use std::arch::x86_64::*;
    let p = pad.as_ptr();
    let mut acc = [[_mm256_setzero_pd(); TJ]; TILE];
    let mut c = c0;
    while c < c1 {
        let y: [__m256d; TJ] = std::array::from_fn(|t| _mm256_loadu_pd(p.add(rj[t] * cp + c)));
        for ti in 0..TILE {
            let x = _mm256_loadu_pd(p.add((ri + ti) * cp + c));
            for tj in 0..TJ {
                acc[ti][tj] = _mm256_add_pd(acc[ti][tj], _mm256_mul_pd(x, y[tj]));
            }
        }
        c += LANES;
    }
    let mut out = [[[0.0f64; LANES]; TJ]; TILE];
    for ti in 0..TILE {
        for tj in 0..TJ {
            _mm256_storeu_pd(out[ti][tj].as_mut_ptr(), acc[ti][tj]);
        }
    }
    out
}

/// Block rows `b0..b1` of the upper triangle of G into `out` (rows
/// `b0*4..b1*4`, `rp` wide). Columns j >= the block's first row, TJ at a
/// time (the last group is clamped to the padded rows; duplicates are
/// written with identical values).
fn gram_rows(pad: &[f64], cp: usize, rp: usize, b0: usize, b1: usize, out: &mut [f64], simd: bool) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = simd;
    let mut c0 = 0;
    while c0 < cp {
        let c1 = (c0 + PANEL).min(cp);
        for bi in b0..b1 {
            let ri = bi * TILE;
            let mut j = ri;
            while j < rp {
                let rj: [usize; TJ] = std::array::from_fn(|t| (j + t).min(rp - 1));
                #[cfg(target_arch = "x86_64")]
                let acc = if simd {
                    assert!(rp * cp <= pad.len());
                    // SAFETY: AVX checked by the caller; every row index is
                    // below rp and c + 4 <= cp (asserted bound).
                    unsafe { tile_avx(pad, cp, ri, &rj, c0, c1) }
                } else {
                    tile_scalar(pad, cp, ri, &rj, c0, c1)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let acc = tile_scalar(pad, cp, ri, &rj, c0, c1);
                for ti in 0..TILE {
                    let row = &mut out[(ri + ti - b0 * TILE) * rp..];
                    for tj in 0..TJ {
                        if j + tj < rp {
                            let s = &acc[ti][tj];
                            row[j + tj] += (s[0] + s[1]) + (s[2] + s[3]);
                        }
                    }
                }
                j += TJ;
            }
        }
        c0 = c1;
    }
}

// ------------------------------------------------- tridiagonalization

/// G = Q T Qᵀ with T tridiagonal (`d` diagonal, `e[i]` couples i and i+1)
/// and Q = H_0 H_1 ... H_{m-2}, H_k = I - beta_k v_k v_kᵀ acting on indices
/// k+1.. (v_k is stored in row k of `h`, columns k+1..).
pub struct Tridiagonal {
    pub d: Vec<f64>,
    pub e: Vec<f64>,
    h: Mat,
    beta: Vec<f64>,
}

/// Householder vector for `x`: H x = alpha e_1. Returns (alpha, beta) and
/// turns `x` into v. A length-1 `x`, or one whose squared norm is at most
/// `negligible` (rounding noise of a rank-deficient matrix, where 2 / vᵀv
/// could overflow), gives H = I.
fn householder(x: &mut [f64], negligible: f64) -> (f64, f64) {
    let x0 = x[0];
    if x.len() == 1 {
        return (x0, 0.0);
    }
    let n2 = dot(x, x);
    if !(n2 > negligible) {
        return (x0, 0.0);
    }
    let norm = n2.sqrt();
    let alpha = if x0 > 0.0 { -norm } else { norm };
    x[0] = x0 - alpha;
    let vtv = dot(x, x);
    if !(vtv > negligible) {
        return (x0, 0.0);
    }
    (alpha, 2.0 / vtv)
}

/// Raw pointer shared between the workers of one tridiagonalization. Each
/// worker writes only its own rows; barriers order the phases.
#[derive(Clone, Copy)]
struct Shared(*mut f64);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// A method (not field access), so closures capture the whole `Shared`.
    #[inline(always)]
    fn get(self) -> *mut f64 {
        self.0
    }
}

/// A barrier that spins briefly, then yields (the phases are short).
struct SpinBarrier {
    n: usize,
    count: AtomicUsize,
    generation: AtomicUsize,
}

impl SpinBarrier {
    fn new(n: usize) -> Self {
        Self {
            n,
            count: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
        }
    }

    fn wait(&self) {
        let gen = self.generation.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.store(0, Ordering::Relaxed);
            self.generation.fetch_add(1, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.generation.load(Ordering::Acquire) == gen {
                if spins < 2000 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

/// Below this many remaining rows, the rest runs on one thread: a step is too
/// short for its two barriers, which take far longer on a busy machine.
const PARALLEL_MIN_ROWS: usize = if cfg!(test) { 96 } else { 512 };

pub fn tridiagonalize(mut g: Mat, workers: usize) -> Tridiagonal {
    let m = g.rows;
    assert_eq!(m, g.cols);
    let mut d = vec![0.0; m];
    let mut e = vec![0.0; m.saturating_sub(1)];
    let mut beta = vec![0.0; m.saturating_sub(1)];
    if m == 0 {
        return Tridiagonal { d, e, h: g, beta };
    }
    if m == 1 {
        d[0] = g.data[0];
        return Tridiagonal { d, e, h: g, beta };
    }
    let mut p = vec![0.0f64; m];
    let mut w = vec![0.0f64; m];
    let workers = if m > PARALLEL_MIN_ROWS {
        workers.max(1)
    } else {
        1
    };

    // |x|² below this is rounding noise: (eps² x trace)², trace = ‖A‖²_F.
    let trace: f64 = (0..m).map(|i| g.data[i * m + i].abs()).sum();
    let negligible = (f64::EPSILON * f64::EPSILON * trace)
        .powi(2)
        .max(f64::MIN_POSITIVE);
    // Step 0's Householder vector, in place in row 0.
    d[0] = g.data[0];
    let (alpha, b) = householder(&mut g.data[1..m], negligible);
    e[0] = alpha;
    beta[0] = b;

    let a = Shared(g.data.as_mut_ptr());
    let pp = Shared(p.as_mut_ptr());
    let wp = Shared(w.as_mut_ptr());
    let dp = Shared(d.as_mut_ptr());
    let ep = Shared(e.as_mut_ptr());
    let bp = Shared(beta.as_mut_ptr());

    // Rows `rows`: optional rank-2 update with (v_k, w) (v_k in row k), then
    // p[r] = beta_n * row[n+1..] . v_n with v_n in row n. `k = None` skips the
    // update (step 0).
    //
    // SAFETY (for all raw accesses below): rows r in `rows` are written by
    // this call only; rows k and n and the vector w are only read, and were
    // completed before the barrier that precedes this phase.
    let pass = move |rows: std::ops::Range<usize>, k: Option<usize>, n: usize| unsafe {
        let next = a.get().add(n * m);
        let bn = *bp.get().add(n);
        if let Some(k) = k {
            let u = kernels::Update {
                v: a.get().add(k * m),
                w: wp.get(),
                next,
                from: n + 1,
                m,
            };
            let (r, p) = (rows.start, pp.get().add(rows.start));
            kernels::update_dot(u, a.get().add(r * m), r, rows.len(), bn, p);
            return;
        }
        let vn = std::slice::from_raw_parts(next.add(n + 1), m - n - 1);
        with_avx2(|| {
            for r in rows {
                let row = std::slice::from_raw_parts(a.get().add(r * m), m);
                *pp.get().add(r) = bn * dot(&row[n + 1..], vn);
            }
        })
    };

    // Serial part of step k (v_k, p ready): w, update row k+1, v_{k+1}.
    // Returns false when the reduction is complete.
    let serial = move |k: usize| -> bool {
        with_avx2(|| unsafe {
            let vk = std::slice::from_raw_parts_mut(a.get().add(k * m), m);
            let p = std::slice::from_raw_parts(pp.get(), m);
            let w = std::slice::from_raw_parts_mut(wp.get(), m);
            let bk = *bp.get().add(k);
            let kk = 0.5 * bk * dot(&vk[k + 1..], &p[k + 1..]);
            for r in k + 1..m {
                w[r] = p[r] - kk * vk[r];
            }
            let row = std::slice::from_raw_parts_mut(a.get().add((k + 1) * m), m);
            let (vr, wr) = (vk[k + 1], w[k + 1]);
            for j in k + 1..m {
                row[j] -= vr * w[j] + wr * vk[j];
            }
            *dp.get().add(k + 1) = row[k + 1];
            if k + 2 >= m {
                return false;
            }
            let (alpha, b) = householder(&mut row[k + 2..m], negligible);
            *ep.get().add(k + 1) = alpha;
            *bp.get().add(k + 1) = b;
            true
        })
    };

    let split = |lo: usize, hi: usize, t: usize, n: usize| {
        let len = hi - lo;
        let cs = len.div_ceil(n);
        let s = (lo + t * cs).min(hi);
        s..(s + cs).min(hi)
    };

    // Phase A: p for step 0 (no update).
    // Then for k = 0..: serial(k); rows k+2.. updated with v_k and p for v_{k+1}.
    let run_serial_from = |start_k: usize, p_done: bool| {
        let mut k = start_k;
        if !p_done {
            pass(1..m, None, 0);
        }
        loop {
            if !serial(k) {
                break;
            }
            pass(k + 2..m, Some(k), k + 1);
            k += 1;
        }
    };

    if workers == 1 {
        run_serial_from(0, false);
    } else {
        let barrier = SpinBarrier::new(workers);
        // Last step done in parallel: while more than PARALLEL_MIN_ROWS rows remain.
        let handoff = m.saturating_sub(PARALLEL_MIN_ROWS).max(1);
        std::thread::scope(|s| {
            let barrier = &barrier;
            let body = move |t: usize| {
                pass(split(1, m, t, workers), None, 0);
                barrier.wait();
                let mut k = 0;
                while k + 2 < handoff {
                    if t == 0 && !serial(k) {
                        unreachable!("reduction ends after the hand-off");
                    }
                    barrier.wait();
                    pass(split(k + 2, m, t, workers), Some(k), k + 1);
                    barrier.wait();
                    k += 1;
                }
                k
            };
            let handles: Vec<_> = (1..workers).map(|t| s.spawn(move || body(t))).collect();
            let k = body(0);
            ae_plugin_kit::scoped::join_all(handles);
            // Finish on this thread: serial(k) onwards, p already computed.
            let mut k = k;
            loop {
                if !serial(k) {
                    break;
                }
                pass(k + 2..m, Some(k), k + 1);
                k += 1;
            }
        });
    }
    drop((p, w));
    Tridiagonal { d, e, h: g, beta }
}

impl Tridiagonal {
    pub fn len(&self) -> usize {
        self.d.len()
    }
}

// ------------------------------------------------------ eigenvalues

#[inline]
fn hypot(a: f64, b: f64) -> f64 {
    (a * a + b * b).sqrt()
}

/// All eigenvalues of the symmetric tridiagonal (d, e), by implicit QL with
/// Wilkinson-like shifts, sorted descending.
pub fn tridiagonal_eigenvalues(d: &[f64], e: &[f64]) -> Vec<f64> {
    let n = d.len();
    let mut d = d.to_vec();
    let mut e: Vec<f64> = e.iter().copied().chain(std::iter::once(0.0)).collect();
    e.truncate(n);
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut mm = l;
            while mm + 1 < n {
                let dd = d[mm].abs() + d[mm + 1].abs();
                if e[mm].abs() <= f64::EPSILON * dd {
                    break;
                }
                mm += 1;
            }
            if mm == l {
                break;
            }
            iter += 1;
            if iter > 100 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = hypot(g, 1.0);
            g = d[mm] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let (mut s, mut c, mut p) = (1.0f64, 1.0f64, 0.0f64);
            let mut i = mm;
            let mut deflated = false;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[mm] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if deflated {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[mm] = 0.0;
        }
    }
    d.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    d
}

// ------------------------------------------------------ eigenvectors

/// LU of the tridiagonal T - λI with partial pivoting (as LAPACK dlagtf).
struct TriLu {
    u0: Vec<f64>,
    u1: Vec<f64>,
    u2: Vec<f64>,
    mult: Vec<f64>,
    swap: Vec<bool>,
}

impl TriLu {
    fn new(d: &[f64], e: &[f64], lambda: f64, tiny: f64) -> Self {
        let n = d.len();
        let mut u0: Vec<f64> = d.iter().map(|x| x - lambda).collect();
        let mut u1 = e.to_vec();
        let mut u2 = vec![0.0; n.saturating_sub(2)];
        let mut mult = vec![0.0; n.saturating_sub(1)];
        let mut swap = vec![false; n.saturating_sub(1)];
        let fix = |x: f64| {
            if x.abs() < tiny {
                if x < 0.0 {
                    -tiny
                } else {
                    tiny
                }
            } else {
                x
            }
        };
        for i in 0..n.saturating_sub(1) {
            let sub = e[i];
            if u0[i].abs() >= sub.abs() {
                u0[i] = fix(u0[i]);
                mult[i] = sub / u0[i];
                u0[i + 1] -= mult[i] * u1[i];
            } else {
                swap[i] = true;
                mult[i] = u0[i] / sub;
                u0[i] = sub;
                let tmp = u0[i + 1];
                u0[i + 1] = u1[i] - mult[i] * tmp;
                if i + 2 < n {
                    u2[i] = u1[i + 1];
                    u1[i + 1] = -mult[i] * u2[i];
                }
                u1[i] = tmp;
            }
        }
        if n > 0 {
            u0[n - 1] = fix(u0[n - 1]);
        }
        Self {
            u0,
            u1,
            u2,
            mult,
            swap,
        }
    }

    fn solve(&self, b: &mut [f64]) {
        let n = b.len();
        for i in 0..n.saturating_sub(1) {
            if self.swap[i] {
                b.swap(i, i + 1);
            }
            b[i + 1] -= self.mult[i] * b[i];
        }
        for i in (0..n).rev() {
            let mut s = b[i];
            if i + 1 < n {
                s -= self.u1[i] * b[i + 1];
            }
            if i + 2 < n {
                s -= self.u2[i] * b[i + 2];
            }
            b[i] = s / self.u0[i];
        }
    }
}

fn normalize(v: &mut [f64]) -> bool {
    let n = dot(v, v).sqrt();
    if !(n > 0.0) || !n.is_finite() {
        return false;
    }
    let inv = 1.0 / n;
    v.iter_mut().for_each(|x| *x *= inv);
    true
}

/// Deterministic start vector for eigenvector `j`.
fn start_vector(n: usize, j: usize) -> Vec<f64> {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15 ^ (j as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        })
        .collect()
}

/// The eigen-decomposition of a Gram matrix: every eigenvalue, eigenvectors
/// on demand.
pub struct Eigen {
    tri: Tridiagonal,
    /// Eigenvalues, descending, negatives (rounding) clamped to 0.
    pub lambda: Vec<f64>,
}

impl Eigen {
    pub fn new(g: Mat, workers: usize) -> Self {
        let tri = tridiagonalize(g, workers);
        let lambda = tridiagonal_eigenvalues(&tri.d, &tri.e)
            .into_iter()
            .map(|l| if l > 0.0 { l } else { 0.0 })
            .collect();
        Self { tri, lambda }
    }

    /// Unit eigenvectors of the top `count` eigenvalues (as many as are
    /// significant: eigenvalues below 1e-13 of the largest have no effect on
    /// a projection and are left out, so fewer may be returned).
    pub fn vectors(&self, count: usize, workers: usize) -> Vec<Vec<f64>> {
        let n = self.tri.len();
        let top = self.lambda.first().copied().unwrap_or(0.0);
        let count = self
            .lambda
            .iter()
            .take(count.min(n))
            .take_while(|&&l| l > top * 1e-13 && l > 0.0)
            .count();
        if count == 0 {
            return Vec::new();
        }
        let (d, e) = (&self.tri.d, &self.tri.e);
        let norm = d.iter().map(|x| x.abs()).fold(0.0, f64::max)
            + 2.0 * e.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let tiny = (norm * f64::EPSILON).max(f64::MIN_POSITIVE);
        let cluster = 1e-3 * norm;
        // Inverse iteration in the tridiagonal basis (serial: clusters need
        // the earlier vectors).
        let mut ys: Vec<f64> = Vec::with_capacity(count * n);
        for j in 0..count {
            let lambda = self.lambda[j];
            let lu = TriLu::new(d, e, lambda, tiny);
            let mut y = start_vector(n, j);
            let first = (0..j)
                .rev()
                .take_while(|&i| (self.lambda[i] - lambda).abs() <= cluster)
                .last()
                .unwrap_or(j);
            for _ in 0..4 {
                lu.solve(&mut y);
                kernels::orthogonalise(&mut y, &ys[first * n..]);
                if !normalize(&mut y) {
                    y = start_vector(n, j + 7919);
                    normalize(&mut y);
                }
            }
            ys.extend_from_slice(&y);
        }
        // Back to the Gram basis, vectors in parallel.
        let workers = workers.clamp(1, count);
        for_each_row_chunk(&mut ys, n, workers, |_, chunk| {
            kernels::reflect(&self.tri.h, &self.tri.beta, chunk);
        });
        ys.chunks_exact(n).map(|v| v.to_vec()).collect()
    }
}

// ---------------------------------------------------- the whole SVD

/// The SVD of one matrix: singular values and (on demand) the projection.
pub struct Svd {
    rows: usize,
    cols: usize,
    /// The matrix arranged with its shorter side as rows (transposed when
    /// the original is tall).
    work: Mat,
    transposed: bool,
    eigen: Eigen,
    workers: usize,
    /// `Some(D)`: the eigen problem was solved on D, `work` with its rows
    /// box-summed in groups (scaled so that Σσ² matches); reconstructions
    /// project `work` onto D's top right singular vectors (full resolution
    /// along both axes).
    reduced: Option<Mat>,
}

impl Svd {
    /// Decomposes `a` (kept, transposed when it is tall).
    pub fn new(a: Mat, workers: usize) -> Self {
        let (rows, cols) = (a.rows, a.cols);
        let transposed = rows > cols;
        let work = if transposed { a.transposed() } else { a };
        let eigen = Eigen::new(gram(&work, workers), workers);
        Self {
            rows,
            cols,
            work,
            transposed,
            eigen,
            workers,
            reduced: None,
        }
    }

    /// Like `new`, but when the shorter side exceeds `max_side` the
    /// singular vectors come from a copy with that side box-reduced to at
    /// most `max_side` (sums over groups of `f` rows, / √f). The other side
    /// keeps full resolution and reconstructions project the full matrix,
    /// so A_k stays sharp; the cost of the Gram matrix and the
    /// tridiagonalization drops by about f² and f³. `len()` and the
    /// spectrum are those of the reduced matrix (Σσ² preserved).
    pub fn new_reduced(a: Mat, workers: usize, max_side: usize) -> Self {
        let short = a.rows.min(a.cols);
        if max_side == 0 || short <= max_side {
            return Self::new(a, workers);
        }
        let (rows, cols) = (a.rows, a.cols);
        let transposed = rows > cols;
        let work = if transposed { a.transposed() } else { a };
        let f = short.div_ceil(max_side);
        let d = box_reduce(short, f, work.cols, workers, |r, drow| {
            axpy(drow, 1.0, work.row(r))
        });
        let eigen = Eigen::new(gram(&d, workers), workers);
        Self {
            rows,
            cols,
            work,
            transposed,
            eigen,
            workers,
            reduced: Some(d),
        }
    }

    /// Entry (r, c) of the decomposed matrix (original orientation).
    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f64 {
        if self.transposed {
            self.work.at(c, r)
        } else {
            self.work.at(r, c)
        }
    }

    /// Number of singular values (the shorter side).
    pub fn len(&self) -> usize {
        self.eigen.lambda.len()
    }

    /// σ_i², descending.
    pub fn sigma2(&self) -> &[f64] {
        &self.eigen.lambda
    }

    /// σ_i, descending.
    pub fn singular_values(&self) -> Vec<f64> {
        self.eigen.lambda.iter().map(|l| l.sqrt()).collect()
    }

    /// Σ over components `range` of σ_j u_j v_jᵀ (`0..k` = the best rank-k
    /// approximation; `j..j+1` = component j alone).
    pub fn reconstruct(&self, range: std::ops::Range<usize>) -> Mat {
        let n = self.len();
        let start = range.start.min(n);
        let end = range.end.min(n);
        let vecs = self.eigen.vectors(end, self.workers);
        let vecs = &vecs[start.min(vecs.len())..];
        let out = match &self.reduced {
            None => project(&self.work, vecs, self.workers),
            Some(d) => {
                let lam = &self.eigen.lambda[start.min(n)..];
                let vs = reduced_right_vectors(d, vecs, lam, self.workers);
                let onto = Projector::new(vs, vecs.len(), self.work.cols);
                project_right(&self.work, &onto, self.workers)
            }
        };
        if self.transposed {
            let t = out.transposed();
            debug_assert_eq!((t.rows, t.cols), (self.rows, self.cols));
            t
        } else {
            out
        }
    }

    /// Unit left singular vectors of the work matrix (tests).
    pub fn vectors(&self, count: usize) -> Vec<Vec<f64>> {
        self.eigen.vectors(count, self.workers)
    }
}

/// Right singular vectors of the reduced matrix D: v_j = Dᵀ u_j / σ_j
/// (σ_j² = `lam[j]`), back to back.
/// Box-reduction factor of [`Svd::new_reduced`] for a `rows x cols`
/// matrix: `Some(f)` (groups of `f` rows, or columns when tall) when the
/// shorter side exceeds `max_side`, `None` when it decomposes unreduced.
pub fn reduce_factor(rows: usize, cols: usize, max_side: usize) -> Option<usize> {
    let short = rows.min(cols);
    (max_side != 0 && short > max_side).then(|| short.div_ceil(max_side))
}

/// The box-reduced matrix of [`Svd::new_reduced`]: row g of the
/// `short.div_ceil(f) x cols` result is the sum of work rows
/// g·f .. (g+1)·f, added in order by `add_row(r, row)` (which must add
/// work row r into `row`), then scaled by 1/√(group size).
pub fn box_reduce(
    short: usize,
    f: usize,
    cols: usize,
    workers: usize,
    add_row: impl Fn(usize, &mut [f64]) + Sync,
) -> Mat {
    let rd = short.div_ceil(f);
    let mut d = Mat::zeros(rd, cols);
    if cols == 0 {
        return d;
    }
    for_each_row_chunk(
        &mut d.data,
        cols,
        workers.clamp(1, rd.max(1)),
        |g0, chunk| {
            for (dg, drow) in chunk.chunks_exact_mut(cols).enumerate() {
                let g = g0 + dg;
                let (r0, r1) = (g * f, ((g + 1) * f).min(short));
                for r in r0..r1 {
                    add_row(r, drow);
                }
                let k = 1.0 / ((r1 - r0) as f64).sqrt();
                drow.iter_mut().for_each(|v| *v *= k);
            }
        },
    );
    d
}

/// The part of a reduced decomposition ([`Svd::new_reduced`] of a wide
/// matrix that did reduce) needed to project elsewhere: built from the
/// box-reduced matrix alone ([`box_reduce`]), so the caller never has to
/// materialize the full matrix. Same eigen solve, spectrum and right
/// singular vectors as `new_reduced`.
pub struct ReducedBasis {
    d: Mat,
    eigen: Eigen,
    workers: usize,
}

impl ReducedBasis {
    pub fn new(d: Mat, workers: usize) -> Self {
        let g = gram(&d, workers);
        Self::with_gram(d, g, workers)
    }

    /// [`ReducedBasis::new`] with `g`, the [`gram`] matrix of `d`.
    pub fn with_gram(d: Mat, g: Mat, workers: usize) -> Self {
        let eigen = Eigen::new(g, workers);
        Self { d, eigen, workers }
    }

    /// Number of singular values (rows of the reduced matrix).
    pub fn len(&self) -> usize {
        self.eigen.lambda.len()
    }

    pub fn is_empty(&self) -> bool {
        self.eigen.lambda.is_empty()
    }

    /// σ_i², descending.
    pub fn sigma2(&self) -> &[f64] {
        &self.eigen.lambda
    }

    /// The unit right singular vectors v_j (length = the columns, back to
    /// back) of components `range`, exactly the ones
    /// [`Svd::reconstruct`]`(range)` projects onto, and their count
    /// (fewer than requested when trailing ones are insignificant).
    pub fn right_vectors(&self, range: std::ops::Range<usize>) -> (Vec<f64>, usize) {
        let n = self.len();
        let start = range.start.min(n);
        let end = range.end.min(n);
        let vecs = self.eigen.vectors(end, self.workers);
        let vecs = &vecs[start.min(vecs.len())..];
        let lam = &self.eigen.lambda[start..];
        (
            reduced_right_vectors(&self.d, vecs, lam, self.workers),
            vecs.len(),
        )
    }
}

fn reduced_right_vectors(d: &Mat, vecs: &[Vec<f64>], lam: &[f64], workers: usize) -> Vec<f64> {
    let inv = |l: &f64| {
        let s = l.sqrt();
        if s > 0.0 {
            1.0 / s
        } else {
            0.0
        }
    };
    let scale: Vec<f64> = lam[..vecs.len()].iter().map(inv).collect();
    kernels::combine(&d.data, d.rows, |j, r| vecs[j][r], &scale, workers)
}

/// Σ_j (A v_j) v_jᵀ for the vectors v_j of `onto`.
fn project_right(a: &Mat, onto: &Projector, workers: usize) -> Mat {
    let (r, c) = (a.rows, a.cols);
    if r == 0 || c == 0 {
        return Mat::zeros(r, c);
    }
    let block = 8 * Projector::ROWS;
    // SAFETY: `project` writes all the rows it is given.
    let data = unsafe {
        new_rows(r * c, c, block, workers, |r0, rows| {
            onto.project(&a.data[r0 * c..][..rows.len()], rows, &mut Vec::new());
        })
    };
    Mat {
        rows: r,
        cols: c,
        data,
    }
}

/// Σ_j u_j (u_jᵀ A) for unit vectors u_j of length `a.rows`.
pub fn project(a: &Mat, vecs: &[Vec<f64>], workers: usize) -> Mat {
    let (r, c, k) = (a.rows, a.cols, vecs.len());
    if k == 0 || r == 0 || c == 0 {
        return Mat::zeros(r, c);
    }
    // C = Uᵀ A (k x c): row j = Σ_r u_j[r] A[r, :].
    let cm = kernels::combine(&a.data, r, |j, r| vecs[j][r], &vec![1.0; k], workers);
    // A_k = U C: row r = Σ_j u_j[r] C[j, :].
    let data = kernels::combine(&cm, k, |r, j| vecs[j][r], &vec![1.0; r], workers);
    Mat {
        rows: r,
        cols: c,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        }
    }

    fn random(rows: usize, cols: usize, seed: u64) -> Mat {
        let mut r = lcg(seed);
        Mat::from_fn(rows, cols, |_, _| r())
    }

    fn sub(a: &Mat, b: &Mat) -> Mat {
        Mat {
            rows: a.rows,
            cols: a.cols,
            data: a.data.iter().zip(&b.data).map(|(x, y)| x - y).collect(),
        }
    }

    /// Orthogonal n x n matrix: a product of Householder reflections built
    /// from integer vectors (exact construction, independent of the code
    /// under test).
    fn orthogonal(n: usize, seed: u64) -> Mat {
        let mut q = Mat::from_fn(n, n, |r, c| if r == c { 1.0 } else { 0.0 });
        let mut s = seed;
        for _ in 0..3 {
            let v: Vec<f64> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                    ((s >> 33) % 7) as f64 - 3.0
                })
                .collect();
            let vtv: f64 = v.iter().map(|x| x * x).sum();
            if vtv == 0.0 {
                continue;
            }
            // q <- q (I - 2 v vᵀ / vᵀv)
            for r in 0..n {
                let qv: f64 = (0..n).map(|c| q.at(r, c) * v[c]).sum();
                for c in 0..n {
                    q.data[r * n + c] -= 2.0 * qv * v[c] / vtv;
                }
            }
        }
        q
    }

    /// A = U diag(s) Vᵀ with the given singular values.
    fn with_singular_values(rows: usize, cols: usize, s: &[f64]) -> Mat {
        let u = orthogonal(rows, 11);
        let v = orthogonal(cols, 23);
        Mat::from_fn(rows, cols, |r, c| {
            (0..s.len()).map(|i| u.at(r, i) * s[i] * v.at(c, i)).sum()
        })
    }

    #[test]
    fn gram_matches_the_definition() {
        for (r, c) in [(1, 1), (3, 5), (7, 9), (13, 600), (9, 1030)] {
            let a = random(r, c, 3);
            let g = gram(&a, 3);
            for i in 0..r {
                for j in 0..r {
                    let want: f64 = (0..c).map(|k| a.at(i, k) * a.at(j, k)).sum();
                    assert!((g.at(i, j) - want).abs() < 1e-10, "{r}x{c} ({i},{j})");
                }
            }
        }
    }

    #[test]
    fn gram_simd_and_scalar_are_bit_identical() {
        for (r, c) in [(5, 7), (13, 600), (37, 1030)] {
            let a = random(r, c, 77);
            let x = gram_with(&a, 3, false);
            let y = gram_with(&a, 2, true);
            assert!(x
                .data
                .iter()
                .zip(&y.data)
                .all(|(p, q)| p.to_bits() == q.to_bits()));
        }
    }

    /// `f` with and without AVX.
    fn same_bits(f: impl Fn() -> Vec<f64>) {
        let a = f();
        kernels::NO_AVX.with(|n| n.set(true));
        let b = f();
        kernels::NO_AVX.with(|n| n.set(false));
        assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
        assert_eq!(a.len(), b.len());
    }

    #[test]
    fn kernels_give_the_same_bits_without_avx() {
        // One worker: the switch is per thread.
        for (r, c) in [(1, 1), (5, 7), (9, 12), (31, 57), (30, 601)] {
            let a = random(r, c, 5);
            same_bits(|| {
                let svd = Svd::new(a.clone(), 1);
                let mut all = svd.reconstruct(0..r.min(6)).data;
                all.extend(svd.vectors(r).concat());
                all.extend(svd.sigma2());
                all
            });
            same_bits(|| {
                let basis = ReducedBasis::new(a.clone(), 1);
                let (vs, k) = basis.right_vectors(0..r);
                let mut out = vec![0.0; r * c];
                Projector::new(vs, k, c).project(&a.data, &mut out, &mut Vec::new());
                out
            });
        }
    }

    /// The kernels against their definitions, one value after the other.
    #[test]
    fn kernels_match_the_plain_loops_bit_for_bit() {
        let bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|v| v.to_bits()).collect() };
        for (r, c, k) in [(1, 1, 1), (3, 5, 2), (9, 12, 4), (6, 50, 7), (13, 1100, 11)] {
            let (a, m) = (random(r, c, 1), random(k, r, 2));
            let scale: Vec<f64> = (0..k).map(|j| 0.7 + j as f64).collect();
            let mut want = Vec::new();
            for j in 0..k {
                let mut row = vec![0.0; c];
                for i in 0..r {
                    axpy(&mut row, m.at(j, i), a.row(i));
                }
                want.extend(row.iter().map(|v| v * scale[j]));
            }
            for workers in [1, 3] {
                let got = kernels::combine(&a.data, r, |j, i| m.at(j, i), &scale, workers);
                assert!(bits(&got) == bits(&want), "combine {r} {c} {k}");
            }

            let vs = random(k, c, 3);
            let mut want = vec![0.0; r * c];
            for (i, out) in want.chunks_exact_mut(c).enumerate() {
                let s: Vec<f64> = (0..k).map(|j| dot(a.row(i), vs.row(j))).collect();
                for (j, s) in s.iter().enumerate() {
                    axpy(out, *s, vs.row(j));
                }
            }
            let mut got = vec![0.0; r * c];
            Projector::new(vs.data.clone(), k, c).project(&a.data, &mut got, &mut Vec::new());
            assert!(bits(&got) == bits(&want), "project {r} {c} {k}");

            let mut want = a.row(0).to_vec();
            for j in 0..k {
                let s = dot(vs.row(j), &want);
                axpy(&mut want, -s, vs.row(j));
            }
            let mut got = a.row(0).to_vec();
            kernels::orthogonalise(&mut got, &vs.data);
            assert!(bits(&got) == bits(&want), "orthogonalise {r} {c} {k}");
        }
    }

    #[test]
    fn known_singular_values_are_found() {
        let s = [9.0, 5.0, 4.0, 2.5, 1.0, 0.5, 0.0];
        for (rows, cols) in [(7, 11), (11, 7), (7, 7)] {
            let a = with_singular_values(rows, cols, &s);
            let svd = Svd::new(a.clone(), 1);
            let got = svd.singular_values();
            assert_eq!(got.len(), 7);
            for (g, w) in got.iter().zip(s) {
                assert!((g - w).abs() < 1e-6, "{rows}x{cols}: {got:?}");
            }
        }
    }

    #[test]
    fn tridiagonal_eigenvalues_of_a_known_matrix() {
        // T = tridiag(-1, 2, -1): λ_j = 2 - 2 cos(jπ/(n+1)). cos from the
        // Chebyshev recurrence (no libm): cos(jθ) with c1 = cos θ known for
        // n = 5: θ = π/6, cos θ = √3/2.
        let n = 5;
        let d = vec![2.0; n];
        let e = vec![-1.0; n - 1];
        let got = tridiagonal_eigenvalues(&d, &e);
        let c1 = 3f64.sqrt() / 2.0;
        let mut cs = vec![1.0, c1];
        for j in 2..=n {
            cs.push(2.0 * c1 * cs[j - 1] - cs[j - 2]);
        }
        let mut want: Vec<f64> = (1..=n).map(|j| 2.0 - 2.0 * cs[j]).collect();
        want.sort_by(|a, b| b.partial_cmp(a).unwrap());
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn rank_one_is_recovered_by_one_component() {
        let u: Vec<f64> = (0..20).map(|i| 0.1 + (i % 7) as f64 * 0.13).collect();
        let v: Vec<f64> = (0..33).map(|i| 1.0 - (i % 5) as f64 * 0.21).collect();
        let a = Mat::from_fn(20, 33, |r, c| u[r] * v[c]);
        for t in [false, true] {
            let a = if t { a.transposed() } else { a.clone() };
            let svd = Svd::new(a.clone(), 2);
            let s = svd.singular_values();
            let nu: f64 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            let nv: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!((s[0] - nu * nv).abs() < 1e-9 * s[0]);
            assert!(s[1] < 1e-6 * s[0]);
            let r1 = svd.reconstruct(0..1);
            assert!(sub(&a, &r1).norm2() < 1e-18 * a.norm2());
        }
    }

    #[test]
    fn full_rank_is_the_original() {
        let a = random(12, 19, 5);
        let svd = Svd::new(a.clone(), 1);
        let full = svd.reconstruct(0..12);
        assert!(sub(&a, &full).norm2() < 1e-20 * a.norm2());
    }

    #[test]
    fn eckart_young_error_equals_discarded_energy() {
        let a = random(40, 57, 9);
        let svd = Svd::new(a.clone(), 3);
        let s2 = svd.sigma2().to_vec();
        let total: f64 = s2.iter().sum();
        assert!((total - a.norm2()).abs() < 1e-9 * total);
        let mut last = f64::INFINITY;
        for k in [0, 1, 2, 5, 10, 20, 39, 40] {
            let err = sub(&a, &svd.reconstruct(0..k)).norm2();
            let tail: f64 = s2[k.min(40)..].iter().sum();
            assert!(
                (err - tail).abs() < 1e-9 * total,
                "k={k} err={err} tail={tail}"
            );
            assert!(err <= last + 1e-12);
            last = err;
        }
    }

    #[test]
    fn truncation_beats_other_rank_k_matrices() {
        // Any other rank-k matrix (here: projections onto random k-dim
        // subspaces) is no closer than the truncated SVD.
        let a = random(15, 22, 13);
        let svd = Svd::new(a.clone(), 1);
        let k = 4;
        let best = sub(&a, &svd.reconstruct(0..k)).norm2();
        for seed in 0..20 {
            let mut basis: Vec<Vec<f64>> = (0..k)
                .map(|i| random(1, 15, 100 + seed * 10 + i as u64).data)
                .collect();
            for i in 0..k {
                for j in 0..i {
                    let s = dot(&basis[j], &basis[i]);
                    let bj = basis[j].clone();
                    axpy(&mut basis[i], -s, &bj);
                }
                normalize(&mut basis[i]);
            }
            let other = sub(&a, &project(&a, &basis, 1)).norm2();
            assert!(other >= best - 1e-12);
        }
    }

    #[test]
    fn singular_vectors_are_orthonormal() {
        let a = random(30, 45, 21);
        let svd = Svd::new(a.clone(), 2);
        let v = svd.vectors(30);
        assert_eq!(v.len(), 30);
        for i in 0..30 {
            for j in 0..30 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot(&v[i], &v[j]) - want).abs() < 1e-9, "({i},{j})");
            }
        }
        // and they are eigenvectors of the Gram matrix: |G u| = σ² for each
        let g = gram(&a, 1);
        let s2 = svd.sigma2();
        for (j, u) in v.iter().enumerate() {
            let gu: Vec<f64> = (0..30).map(|r| dot(g.row(r), u)).collect();
            let err: f64 = gu
                .iter()
                .zip(u)
                .map(|(x, y)| (x - s2[j] * y).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(err < 1e-8 * s2[0], "j={j} err={err}");
        }
    }

    #[test]
    fn repeated_singular_values_still_give_orthogonal_vectors() {
        let s = [3.0, 3.0, 3.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let a = with_singular_values(8, 10, &s);
        let svd = Svd::new(a.clone(), 1);
        let v = svd.vectors(5);
        for i in 0..5 {
            for j in 0..5 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot(&v[i], &v[j]) - want).abs() < 1e-9);
            }
        }
        let err = sub(&a, &svd.reconstruct(0..3)).norm2();
        assert!((err - 2.0).abs() < 1e-9);
        // zero singular values are left out of the projection: rank 8 = rank 5
        assert_eq!(svd.vectors(8).len(), 5);
        assert!(sub(&a, &svd.reconstruct(0..8)).norm2() < 1e-18);
    }

    #[test]
    fn large_matrices_are_bit_identical_for_every_worker_count() {
        // Big enough for the parallel tridiagonalization (> 96 rows).
        let a = random(140, 170, 31);
        let base = Svd::new(a.clone(), 1);
        let r1 = base.reconstruct(0..17);
        for workers in [2, 3, 4, 7] {
            let svd = Svd::new(a.clone(), workers);
            assert!(svd
                .sigma2()
                .iter()
                .zip(base.sigma2())
                .all(|(x, y)| x.to_bits() == y.to_bits()));
            let r = svd.reconstruct(0..17);
            assert!(r
                .data
                .iter()
                .zip(&r1.data)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        let tail: f64 = base.sigma2()[17..].iter().sum();
        assert!((sub(&a, &r1).norm2() - tail).abs() < 1e-9 * a.norm2());
    }
}
