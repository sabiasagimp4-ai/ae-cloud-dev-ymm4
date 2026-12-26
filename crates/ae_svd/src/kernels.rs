//! Dot products and sums of scaled vectors, several at once. Designed in
//! blood/effects/07_sa_svdrank/svdrank.blood.
//!
//! A dot product has one fixed order (four lanes over the columns, a fixed
//! reduction, the remainder last; see [`crate::dot`]), so a single one mostly
//! waits for its own additions. Twelve next to each other keep the CPU busy
//! and give the same bits; so do sums of scaled vectors computed for a few
//! columns at a time over all vectors, each element in the order of the
//! vectors.
//!
//! The kernels are written once for any [`Lanes`]: AVX registers, or arrays
//! where there is no AVX.

use crate::{Mat, LANES};
use ae_plugin_kit::parallel::for_each_row_range;

/// Four f64 values.
trait Lanes: Copy {
    unsafe fn load(p: *const f64) -> Self;
    unsafe fn store(self, p: *mut f64);
    unsafe fn splat(v: f64) -> Self;
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
}

impl Lanes for [f64; LANES] {
    #[inline(always)]
    unsafe fn load(p: *const f64) -> Self {
        p.cast::<Self>().read()
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f64) {
        p.cast::<Self>().write(self)
    }
    #[inline(always)]
    unsafe fn splat(v: f64) -> Self {
        [v; LANES]
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        std::array::from_fn(|l| self[l] + o[l])
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        std::array::from_fn(|l| self[l] - o[l])
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        std::array::from_fn(|l| self[l] * o[l])
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    impl super::Lanes for __m256d {
        #[inline(always)]
        unsafe fn load(p: *const f64) -> Self {
            _mm256_loadu_pd(p)
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64) {
            _mm256_storeu_pd(p, self)
        }
        #[inline(always)]
        unsafe fn splat(v: f64) -> Self {
            _mm256_set1_pd(v)
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            _mm256_add_pd(self, o)
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            _mm256_sub_pd(self, o)
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            _mm256_mul_pd(self, o)
        }
    }
}

/// Calls the kernel with AVX registers where there are any.
macro_rules! dispatch {
    ($kernel:ident[$($n:tt),*]($($name:ident: $ty:ty),*)) => {{
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::use_avx() {
            #[target_feature(enable = "avx")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn avx($($name: $ty),*) {
                $kernel::<std::arch::x86_64::__m256d, $($n),*>($($name),*)
            }
            return avx($($name),*);
        }
        $kernel::<[f64; LANES], $($n),*>($($name),*)
    }};
}

#[cfg(test)]
thread_local! {
    /// Tests compare the kernels with and without AVX.
    pub(crate) static NO_AVX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn use_avx() -> bool {
    #[cfg(test)]
    if NO_AVX.with(|n| n.get()) {
        return false;
    }
    std::is_x86_feature_detected!("avx")
}

#[inline(always)]
fn reduce(s: &[f64; LANES]) -> f64 {
    (s[0] + s[1]) + (s[2] + s[3])
}

/// Columns whose lanes are summed before the next vectors' turn: four rows
/// and three vectors of them fit the L1 cache.
const PANEL: usize = 512;

/// Continues the lanes of `a_r . v_j` for `R` rows `a` and `J` vectors `v`
/// (`stride` apart) over `n` columns, a multiple of 4.
///
/// # Safety
/// The columns must be inside the rows and vectors, `lanes` has J x R x 4.
#[inline(always)]
unsafe fn dots<L: Lanes, const R: usize, const J: usize>(
    a: *const f64,
    v: *const f64,
    stride: usize,
    n: usize,
    lanes: *mut f64,
) {
    let mut acc: [[L; R]; J] =
        std::array::from_fn(|j| std::array::from_fn(|r| L::load(lanes.add((j * R + r) * LANES))));
    let mut x = 0;
    while x < n {
        let w: [L; J] = std::array::from_fn(|j| L::load(v.add(j * stride + x)));
        for r in 0..R {
            let q = L::load(a.add(r * stride + x));
            for j in 0..J {
                acc[j][r] = acc[j][r].add(q.mul(w[j]));
            }
        }
        x += LANES;
    }
    for j in 0..J {
        for r in 0..R {
            acc[j][r].store(lanes.add((j * R + r) * LANES));
        }
    }
}

/// Continues the lanes (`k` vectors x `R` rows x 4) of all dot products over
/// a panel of columns.
#[inline(always)]
unsafe fn dots_panel<L: Lanes, const R: usize>(
    a: *const f64,
    vs: *const f64,
    k: usize,
    stride: usize,
    n: usize,
    lanes: *mut f64,
) {
    let mut j = 0;
    while j + 3 <= k {
        dots::<L, R, 3>(a, vs.add(j * stride), stride, n, lanes.add(j * R * LANES));
        j += 3;
    }
    while j < k {
        dots::<L, R, 1>(a, vs.add(j * stride), stride, n, lanes.add(j * R * LANES));
        j += 1;
    }
}

/// Columns of a group of [`Projector`]'s packed vectors.
const GROUP: usize = 12;

/// The sums over `k` vectors j of c[j][r] v_j for `R` rows and the columns of
/// one group; `pack` holds its columns vector by vector.
///
/// # Safety
/// `out` must have [`GROUP`] columns in `R` rows, `stride` apart.
#[inline(always)]
unsafe fn sums<L: Lanes, const R: usize>(
    pack: *const f64,
    c: *const f64,
    k: usize,
    out: *mut f64,
    stride: usize,
) {
    let mut acc = [[L::splat(0.0); GROUP / LANES]; R];
    for j in 0..k {
        let v: [L; GROUP / LANES] =
            std::array::from_fn(|t| L::load(pack.add(j * GROUP + t * LANES)));
        for r in 0..R {
            let w = L::splat(*c.add(j * R + r));
            for t in 0..GROUP / LANES {
                acc[r][t] = acc[r][t].add(w.mul(v[t]));
            }
        }
    }
    for r in 0..R {
        for t in 0..GROUP / LANES {
            acc[r][t].store(out.add(r * stride + t * LANES));
        }
    }
}

/// Unit vectors to project rows onto.
pub struct Projector {
    cols: usize,
    k: usize,
    /// The vectors, back to back.
    vs: Vec<f64>,
    /// [`GROUP`] columns of each vector next to each other, group after
    /// group, the last one filled up with zeros.
    pack: Vec<f64>,
}

impl Projector {
    /// Rows projected at a time by [`Projector::project`].
    pub const ROWS: usize = 4;

    /// `k` vectors of `cols` values, back to back.
    pub fn new(vs: Vec<f64>, k: usize, cols: usize) -> Self {
        assert_eq!(vs.len(), k * cols);
        let mut pack = Vec::with_capacity(cols.div_ceil(GROUP) * GROUP * k);
        for x in (0..cols).step_by(GROUP) {
            let n = (cols - x).min(GROUP);
            for j in 0..k {
                pack.extend_from_slice(&vs[j * cols + x..][..n]);
                pack.resize(pack.len() + GROUP - n, 0.0);
            }
        }
        Self { cols, k, vs, pack }
    }

    /// Number of vectors.
    pub fn len(&self) -> usize {
        self.k
    }

    /// Σ_j (a_r . v_j) v_j for each of the rows `a`, as many as there are.
    /// `scratch` is overwritten; passing the same one again saves its
    /// allocation.
    pub fn project(&self, a: &[f64], out: &mut [f64], scratch: &mut Vec<f64>) {
        let cols = self.cols;
        assert_eq!(a.len(), out.len());
        if cols == 0 {
            return;
        }
        assert_eq!(a.len() % cols, 0);
        let four = Self::ROWS * cols;
        let whole = a.len() / four * four;
        for (a, out) in a[..whole]
            .chunks_exact(four)
            .zip(out[..whole].chunks_exact_mut(four))
        {
            self.rows::<{ Self::ROWS }>(a, out, scratch);
        }
        for (a, out) in a[whole..]
            .chunks_exact(cols)
            .zip(out[whole..].chunks_exact_mut(cols))
        {
            self.rows::<1>(a, out, scratch);
        }
    }

    fn rows<const R: usize>(&self, a: &[f64], out: &mut [f64], scratch: &mut Vec<f64>) {
        let (cols, k) = (self.cols, self.k);
        assert!(a.len() == R * cols && out.len() == R * cols);
        scratch.clear();
        scratch.resize(k * R * (LANES + 1), 0.0);
        let (lanes, c) = scratch.split_at_mut(k * R * LANES);
        let whole = cols / LANES * LANES;
        for x in (0..whole).step_by(PANEL) {
            let n = (whole - x).min(PANEL);
            // SAFETY: the columns x .. x + n are inside every row and vector,
            // whose lengths were checked here and in `new`.
            unsafe {
                let (a, vs) = (a[x..].as_ptr(), self.vs.as_ptr().add(x));
                dots_panel_any::<R>(a, vs, k, cols, n, lanes.as_mut_ptr());
            }
        }
        for j in 0..k {
            for r in 0..R {
                let i = j * R + r;
                let mut s = reduce(lanes[i * LANES..][..LANES].try_into().unwrap());
                for x in whole..cols {
                    s += a[r * cols + x] * self.vs[j * cols + x];
                }
                c[i] = s;
            }
        }
        let mut last = [[0.0; GROUP]; R];
        for x in (0..cols).step_by(GROUP) {
            let pack = &self.pack[x * k..][..GROUP * k];
            let n = (cols - x).min(GROUP);
            let (to, stride) = if n == GROUP {
                (out[x..].as_mut_ptr(), cols)
            } else {
                (last.as_mut_ptr().cast(), GROUP)
            };
            // SAFETY: `to` has a group's columns in R rows.
            unsafe { sums_any::<R>(pack.as_ptr(), c.as_ptr(), k, to, stride) };
            if n < GROUP {
                for (r, last) in last.iter().enumerate() {
                    out[r * cols + x..][..n].copy_from_slice(&last[..n]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn dots_panel_any<const R: usize>(
    a: *const f64,
    vs: *const f64,
    k: usize,
    stride: usize,
    n: usize,
    lanes: *mut f64,
) {
    if R == 4 {
        dispatch!(dots_panel[4](a: *const f64, vs: *const f64, k: usize, stride: usize, n: usize, lanes: *mut f64))
    } else {
        assert_eq!(R, 1);
        dispatch!(dots_panel[1](a: *const f64, vs: *const f64, k: usize, stride: usize, n: usize, lanes: *mut f64))
    }
}

unsafe fn sums_any<const R: usize>(
    pack: *const f64,
    c: *const f64,
    k: usize,
    out: *mut f64,
    stride: usize,
) {
    if R == 4 {
        dispatch!(sums[4](pack: *const f64, c: *const f64, k: usize, out: *mut f64, stride: usize))
    } else {
        assert_eq!(R, 1);
        dispatch!(sums[1](pack: *const f64, c: *const f64, k: usize, out: *mut f64, stride: usize))
    }
}

/// Columns that one turn of [`combine`] packs: whole groups whose rows fit
/// the L2 cache.
const BLOCK: usize = 4 * GROUP;

/// Pointer to an output whose columns are split between threads.
struct Columns(*mut f64);
// SAFETY: `combine` gives every column to one thread.
unsafe impl Sync for Columns {}

/// `scale[j] * Σ_r c(j, r) a_r` for each j, back to back, in the order of
/// r; `a_r` is row r of the `rows` rows of `a`.
pub(crate) fn combine(
    a: &[f64],
    rows: usize,
    c: impl Fn(usize, usize) -> f64,
    scale: &[f64],
    workers: usize,
) -> Vec<f64> {
    let k = scale.len();
    if rows == 0 || k == 0 {
        return Vec::new();
    }
    assert_eq!(a.len() % rows, 0);
    let cols = a.len() / rows;
    // The factors as `sums` reads them: four j next to each other, the last
    // ones alone.
    let fours = k / 4 * 4;
    let mut factors = Vec::with_capacity(rows * k);
    for j in (0..fours).step_by(4) {
        for r in 0..rows {
            factors.extend([0, 1, 2, 3].map(|i| c(j + i, r)));
        }
    }
    for j in fours..k {
        factors.extend((0..rows).map(|r| c(j, r)));
    }
    let mut out = vec![0.0; k * cols];
    let to = Columns(out.as_mut_ptr());
    let to = &to;
    for_each_row_range(cols.div_ceil(BLOCK), workers, |blocks| {
        let mut pack = vec![0.0; BLOCK * rows];
        let mut sum = [0.0; 4 * GROUP];
        for x0 in blocks.map(|b| b * BLOCK) {
            let n = (cols - x0).min(BLOCK);
            for (r, row) in a.chunks_exact(cols).enumerate() {
                for (g, v) in row[x0..x0 + n].chunks(GROUP).enumerate() {
                    let to = &mut pack[(g * rows + r) * GROUP..][..GROUP];
                    match <&[f64; GROUP]>::try_from(v) {
                        Ok(v) => to.copy_from_slice(v),
                        Err(_) => to[..v.len()].copy_from_slice(v),
                    }
                }
            }
            let mut j = 0;
            while j < k {
                let count = if j < fours { 4 } else { 1 };
                let c = &factors[j * rows..][..count * rows];
                for (g, x) in (x0..x0 + n).step_by(GROUP).enumerate() {
                    let pack = &pack[g * rows * GROUP..][..rows * GROUP];
                    let (pack, c, sum) = (pack.as_ptr(), c.as_ptr(), sum.as_mut_ptr());
                    // SAFETY: `sum` has four rows of a group.
                    unsafe {
                        if count == 4 {
                            sums_any::<4>(pack, c, rows, sum, GROUP);
                        } else {
                            sums_any::<1>(pack, c, rows, sum, GROUP);
                        }
                    }
                    let n = (cols - x).min(GROUP);
                    for i in 0..count {
                        // SAFETY: columns of this thread, inside row j + i.
                        let to = unsafe {
                            std::slice::from_raw_parts_mut(to.0.add((j + i) * cols + x), n)
                        };
                        let from = unsafe { std::slice::from_raw_parts(sum.add(i * GROUP), n) };
                        for (to, v) in to.iter_mut().zip(from) {
                            *to = v * scale[j + i];
                        }
                    }
                }
                j += count;
            }
        }
    });
    out
}

/// `y -= (p . y) p` for each of the vectors `ps` (back to back) in turn.
pub(crate) fn orthogonalise(y: &mut [f64], ps: &[f64]) {
    let n = y.len();
    if n == 0 {
        return;
    }
    assert_eq!(ps.len() % n, 0);
    let count = ps.len() / n;
    // SAFETY: `ps` has `count` vectors of n values.
    unsafe { orthogonalise_any(y.as_mut_ptr(), ps.as_ptr(), count, n) }
}

unsafe fn orthogonalise_any(y: *mut f64, ps: *const f64, count: usize, n: usize) {
    dispatch!(orthogonalise_all[](y: *mut f64, ps: *const f64, count: usize, n: usize))
}

/// The pass that subtracts one vector also computes the dot product with the
/// next one.
#[inline(always)]
unsafe fn orthogonalise_all<L: Lanes>(y: *mut f64, ps: *const f64, count: usize, n: usize) {
    let whole = n / LANES * LANES;
    let mut s = 0.0;
    for j in 0..=count {
        // Vector j - 1 is subtracted, j multiplied.
        let p = ps.wrapping_add(j.wrapping_sub(1).wrapping_mul(n));
        let next = ps.wrapping_add(j * n);
        let w = L::splat(-s);
        let mut acc = L::splat(0.0);
        let mut x = 0;
        while x < whole {
            let mut v = L::load(y.add(x));
            if j > 0 {
                v = v.add(w.mul(L::load(p.add(x))));
                v.store(y.add(x));
            }
            if j < count {
                acc = acc.add(L::load(next.add(x)).mul(v));
            }
            x += LANES;
        }
        let mut lanes = [0.0; LANES];
        acc.store(lanes.as_mut_ptr());
        let mut t = reduce(&lanes);
        for x in whole..n {
            if j > 0 {
                *y.add(x) += -s * *p.add(x);
            }
            if j < count {
                t += *next.add(x) * *y.add(x);
            }
        }
        s = t;
    }
}

/// One step of the tridiagonalisation, seen from the rows below it.
#[derive(Clone, Copy)]
pub(crate) struct Update {
    /// The rank-2 update subtracts `v[r] w[c] + w[r] v[c]` from (r, c).
    pub v: *const f64,
    pub w: *const f64,
    /// The next Householder vector.
    pub next: *const f64,
    /// Columns `from .. m` are updated; the ones before are not read again.
    pub from: usize,
    pub m: usize,
}

/// Updates the matrix rows `r .. r + count` (`m` wide, the first one at
/// `row`) and writes `beta * row[from..] . next[from..]` of each one to `p`.
///
/// # Safety
/// The pointers must be valid for that, and `row` and `p` for writes.
pub(crate) unsafe fn update_dot(
    u: Update,
    row: *mut f64,
    r: usize,
    count: usize,
    beta: f64,
    p: *mut f64,
) {
    dispatch!(update_rows[](u: Update, row: *mut f64, r: usize, count: usize, beta: f64, p: *mut f64))
}

#[inline(always)]
unsafe fn update_rows<L: Lanes>(
    u: Update,
    row: *mut f64,
    r: usize,
    count: usize,
    beta: f64,
    p: *mut f64,
) {
    let mut i = 0;
    while i < count {
        let row = row.add(i * u.m);
        if i + 4 <= count {
            update_some::<L, 4>(u, row, r + i, beta, p.add(i));
            i += 4;
        } else {
            update_some::<L, 1>(u, row, r + i, beta, p.add(i));
            i += 1;
        }
    }
}

#[inline(always)]
unsafe fn update_some<L: Lanes, const R: usize>(
    u: Update,
    row: *mut f64,
    r: usize,
    beta: f64,
    p: *mut f64,
) {
    let vr: [L; R] = std::array::from_fn(|i| L::splat(*u.v.add(r + i)));
    let wr: [L; R] = std::array::from_fn(|i| L::splat(*u.w.add(r + i)));
    let mut acc = [L::splat(0.0); R];
    let mut c = u.from;
    while c + LANES <= u.m {
        let (v, w, next) = (
            L::load(u.v.add(c)),
            L::load(u.w.add(c)),
            L::load(u.next.add(c)),
        );
        for i in 0..R {
            let at = row.add(i * u.m + c);
            let t = L::load(at).sub(vr[i].mul(w).add(wr[i].mul(v)));
            t.store(at);
            acc[i] = acc[i].add(t.mul(next));
        }
        c += LANES;
    }
    for i in 0..R {
        let mut lanes = [0.0; LANES];
        acc[i].store(lanes.as_mut_ptr());
        let mut s = reduce(&lanes);
        let (vr, wr) = (*u.v.add(r + i), *u.w.add(r + i));
        for c in c..u.m {
            let at = row.add(i * u.m + c);
            *at -= vr * *u.w.add(c) + wr * *u.v.add(c);
            s += *at * *u.next.add(c);
        }
        *p.add(i) = beta * s;
    }
}

/// Householder reflections `y <- y - beta (v . y) v`, the steps k of `beta`
/// from the last to the first with `v = h[k][k + 1..]`, of the vectors `ys`.
pub(crate) fn reflect(h: &Mat, beta: &[f64], ys: &mut [f64]) {
    let m = h.rows;
    assert!(h.data.len() == m * m && beta.len() < m && ys.len().is_multiple_of(m));
    let (h, steps, beta) = (h.data.as_ptr(), beta.len(), beta.as_ptr());
    let count = ys.len() / m;
    let ys = ys.as_mut_ptr();
    // SAFETY: the sizes were checked above.
    unsafe {
        let mut i = 0;
        while i < count {
            let y = ys.add(i * m);
            if i + 4 <= count {
                reflect4(h, beta, steps, m, y);
                i += 4;
            } else {
                reflect1(h, beta, steps, m, y);
                i += 1;
            }
        }
    }
}

unsafe fn reflect4(h: *const f64, beta: *const f64, steps: usize, m: usize, y: *mut f64) {
    dispatch!(reflect_some[4](h: *const f64, beta: *const f64, steps: usize, m: usize, y: *mut f64))
}

unsafe fn reflect1(h: *const f64, beta: *const f64, steps: usize, m: usize, y: *mut f64) {
    dispatch!(reflect_some[1](h: *const f64, beta: *const f64, steps: usize, m: usize, y: *mut f64))
}

#[inline(always)]
unsafe fn reflect_some<L: Lanes, const J: usize>(
    h: *const f64,
    beta: *const f64,
    steps: usize,
    m: usize,
    y: *mut f64,
) {
    for k in (0..steps).rev() {
        let b = *beta.add(k);
        if b == 0.0 {
            continue;
        }
        let from = k + 1;
        let (v, n) = (h.add(k * m + from), m - from);
        let whole = n / LANES * LANES;
        let mut acc = [L::splat(0.0); J];
        let mut c = 0;
        while c < whole {
            let v = L::load(v.add(c));
            for j in 0..J {
                acc[j] = acc[j].add(v.mul(L::load(y.add(j * m + from + c))));
            }
            c += LANES;
        }
        let s: [f64; J] = std::array::from_fn(|j| {
            let mut lanes = [0.0; LANES];
            acc[j].store(lanes.as_mut_ptr());
            let mut s = reduce(&lanes);
            for c in whole..n {
                s += *v.add(c) * *y.add(j * m + from + c);
            }
            -(b * s)
        });
        let w: [L; J] = std::array::from_fn(|j| L::splat(s[j]));
        c = 0;
        while c < whole {
            let v = L::load(v.add(c));
            for j in 0..J {
                let at = y.add(j * m + from + c);
                L::load(at).add(w[j].mul(v)).store(at);
            }
            c += LANES;
        }
        for c in whole..n {
            for j in 0..J {
                *y.add(j * m + from + c) += s[j] * *v.add(c);
            }
        }
    }
}
