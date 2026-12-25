//! Eight FFTs side by side: the SIMD form of [`crate::fft32`] and the row /
//! column stages of a 2-D filter built on it (designed in
//! `blood/effects/13_l0_gradient`).
//!
//! Every lane performs the operations of the scalar [`Fft32`] in the same
//! order, so the bits are the same (the tests compare them). Left out are only
//! operations that cannot change a bit: products with exactly 1, and in the
//! radix-5 butterfly the products of the conjugate roots, which differ from
//! their partners' in the sign alone. No FMA.
//!
//! The spectrum lives in strips of eight columns: [`Lanes8`] `y` of a strip
//! holds row `y` of these columns, so the row stage writes 16 short runs per
//! strip and the column stage works on one contiguous strip in place.

// Butterfly loops index several arrays at once.
#![allow(clippy::needless_range_loop)]

use crate::fft32::{Complex32, Fft32, Kind, Pass, MAX_RADIX};

/// Element `j` of eight complex sequences.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Lanes8 {
    pub re: [f32; 8],
    pub im: [f32; 8],
}

impl Lanes8 {
    pub const ZERO: Lanes8 = Lanes8 {
        re: [0.0; 8],
        im: [0.0; 8],
    };
}

/// Real rows per batch of the row stages: two per complex sequence.
pub const BATCH: usize = 16;

/// Eight f32 with plain IEEE lane operations.
///
/// # Safety
/// The methods may only run on a CPU that has the implementation's feature.
pub(crate) trait V8: Copy {
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn store(self, p: *mut f32);
    unsafe fn splat(v: f32) -> Self;
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    unsafe fn div(self, o: Self) -> Self;
    unsafe fn neg(self) -> Self;
    unsafe fn transpose(v: [Self; 8]) -> [Self; 8];
}

/// Any CPU.
#[derive(Clone, Copy)]
pub(crate) struct Plain([f32; 8]);

macro_rules! lane_op {
    ($name:ident, $op:tt) => {
        #[inline(always)]
        unsafe fn $name(self, o: Self) -> Self {
            Plain(std::array::from_fn(|i| self.0[i] $op o.0[i]))
        }
    };
}

impl V8 for Plain {
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Plain(p.cast::<[f32; 8]>().read_unaligned())
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        p.cast::<[f32; 8]>().write_unaligned(self.0)
    }
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Plain([v; 8])
    }
    lane_op!(add, +);
    lane_op!(sub, -);
    lane_op!(mul, *);
    lane_op!(div, /);
    #[inline(always)]
    unsafe fn neg(self) -> Self {
        Plain(self.0.map(|v| -v))
    }
    #[inline(always)]
    unsafe fn transpose(v: [Self; 8]) -> [Self; 8] {
        std::array::from_fn(|i| Plain(std::array::from_fn(|j| v[j].0[i])))
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use x86::Avx;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::V8;
    use std::arch::x86_64::*;

    /// AVX2 CPUs.
    #[derive(Clone, Copy)]
    pub(crate) struct Avx(__m256);

    impl V8 for Avx {
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            Avx(_mm256_loadu_ps(p))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            _mm256_storeu_ps(p, self.0)
        }
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Avx(_mm256_set1_ps(v))
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            Avx(_mm256_add_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            Avx(_mm256_sub_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            Avx(_mm256_mul_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self {
            Avx(_mm256_div_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn neg(self) -> Self {
            Avx(_mm256_xor_ps(self.0, _mm256_set1_ps(-0.0)))
        }
        #[inline(always)]
        unsafe fn transpose(v: [Self; 8]) -> [Self; 8] {
            let pair = |a: __m256, b: __m256| (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            let quad = |a: __m256, b: __m256| {
                (
                    _mm256_shuffle_ps::<0x44>(a, b),
                    _mm256_shuffle_ps::<0xee>(a, b),
                )
            };
            let (a0, a1) = pair(v[0].0, v[1].0);
            let (a2, a3) = pair(v[2].0, v[3].0);
            let (a4, a5) = pair(v[4].0, v[5].0);
            let (a6, a7) = pair(v[6].0, v[7].0);
            let (b0, b1) = quad(a0, a2);
            let (b2, b3) = quad(a1, a3);
            let (b4, b5) = quad(a4, a6);
            let (b6, b7) = quad(a5, a7);
            let lo = |a, b| Avx(_mm256_permute2f128_ps::<0x20>(a, b));
            let hi = |a, b| Avx(_mm256_permute2f128_ps::<0x31>(a, b));
            [
                lo(b0, b4),
                lo(b1, b5),
                lo(b2, b6),
                lo(b3, b7),
                hi(b0, b4),
                hi(b1, b5),
                hi(b2, b6),
                hi(b3, b7),
            ]
        }
    }
}

/// Calls `$body::<V>(args)` with the widest vectors the CPU has.
macro_rules! dispatch {
    ($body:ident($($arg:expr),*)) => {{
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature was checked above.
            return unsafe { avx2::$body($($arg),*) };
        }
        // SAFETY: `Plain` needs no CPU feature.
        unsafe { $body::<Plain>($($arg),*) }
    }};
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn forward_rows(p: &Fft32, rows: &[f32], strips: Strips, s: &mut Scratch) {
        super::forward_rows::<Avx>(p, rows, strips, s)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_strip(p: &Fft32, m: &Response, strip: &mut [Lanes8], s: &mut Scratch) {
        super::filter_strip::<Avx>(p, m, strip, s)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn inverse_rows(
        p: &Fft32,
        strips: Strips,
        norm: f32,
        rows: &mut [f32],
        s: &mut Scratch,
    ) {
        super::inverse_rows::<Avx>(p, strips, norm, rows, s)
    }
}

// ---------------------------------------------------------------------
// The transform.
// ---------------------------------------------------------------------

/// A complex vector.
#[derive(Clone, Copy)]
struct C<V> {
    re: V,
    im: V,
}

impl<V: V8> C<V> {
    #[inline(always)]
    unsafe fn load(p: *const Lanes8) -> Self {
        let p = p.cast::<f32>();
        C {
            re: V::load(p),
            im: V::load(p.add(8)),
        }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut Lanes8) {
        let p = p.cast::<f32>();
        self.re.store(p);
        self.im.store(p.add(8));
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        C {
            re: self.re.add(o.re),
            im: self.im.add(o.im),
        }
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        C {
            re: self.re.sub(o.re),
            im: self.im.sub(o.im),
        }
    }
    /// `self - i * o`.
    #[inline(always)]
    unsafe fn sub_i(self, o: Self) -> Self {
        C {
            re: self.re.add(o.im),
            im: self.im.sub(o.re),
        }
    }
    /// `self + i * o`.
    #[inline(always)]
    unsafe fn add_i(self, o: Self) -> Self {
        C {
            re: self.re.sub(o.im),
            im: self.im.add(o.re),
        }
    }
    #[inline(always)]
    unsafe fn scale(self, k: V) -> Self {
        C {
            re: self.re.mul(k),
            im: self.im.mul(k),
        }
    }
    #[inline(always)]
    unsafe fn conj(self) -> Self {
        C {
            re: self.re,
            im: self.im.neg(),
        }
    }
    #[inline(always)]
    unsafe fn mul(self, w: Complex32) -> Self {
        let (r, i) = (V::splat(w.re), V::splat(w.im));
        C {
            re: self.re.mul(r).sub(self.im.mul(i)),
            im: self.re.mul(i).add(self.im.mul(r)),
        }
    }
    /// `self * w` for `w.re == 1`. `w.im` is a zero then, but it still
    /// decides the sign of a zero result.
    #[inline(always)]
    unsafe fn mul_one(self, w: Complex32) -> Self {
        let i = V::splat(w.im);
        C {
            re: self.re.sub(self.im.mul(i)),
            im: self.re.mul(i).add(self.im),
        }
    }
    /// `[self * w, self * conj(w)]`.
    #[inline(always)]
    unsafe fn mul_pair(self, w: Complex32) -> [Self; 2] {
        let (r, i) = (V::splat(w.re), V::splat(w.im));
        let (rr, ii) = (self.re.mul(r), self.im.mul(i));
        let (ri, ir) = (self.re.mul(i), self.im.mul(r));
        [
            C {
                re: rr.sub(ii),
                im: ri.add(ir),
            },
            C {
                re: rr.add(ii),
                im: ir.sub(ri),
            },
        ]
    }
    /// `[self * w, self * w2, self * conj(w2), self * conj(w)]`.
    #[inline(always)]
    unsafe fn mul_pairs(self, w: Complex32, w2: Complex32) -> [Self; 4] {
        let [a, d] = self.mul_pair(w);
        let [b, c] = self.mul_pair(w2);
        [a, b, c, d]
    }
}

#[inline(always)]
unsafe fn dft3<V: V8>(a: C<V>, b: C<V>, c: C<V>) -> [C<V>; 3] {
    let s = b.add(c);
    let m = a.sub(s.scale(V::splat(0.5)));
    let d = b.sub(c).scale(V::splat(0.866_025_4));
    [a.add(s), m.sub_i(d), m.add_i(d)]
}

#[inline(always)]
unsafe fn dft4<V: V8>(a: C<V>, b: C<V>, c: C<V>, d: C<V>) -> [C<V>; 4] {
    let (s0, d0) = (a.add(c), a.sub(c));
    let (s1, d1) = (b.add(d), b.sub(d));
    [s0.add(s1), d0.sub_i(d1), s0.sub(s1), d0.add_i(d1)]
}

/// `fft32::butterfly` for the radices 2, 3, 4, 5, 6, 8 and 9; the 5 needs
/// roots that are exact conjugate pairs.
#[inline(always)]
unsafe fn butterfly<V: V8, const R: usize>(v: [C<V>; R], dft: &[Complex32]) -> [C<V>; R] {
    let mut o = v;
    match R {
        2 => {
            o[0] = v[0].add(v[1]);
            o[1] = v[0].sub(v[1]);
        }
        3 => o.copy_from_slice(&dft3(v[0], v[1], v[2])),
        4 => o.copy_from_slice(&dft4(v[0], v[1], v[2], v[3])),
        5 => {
            let (one, w, w2) = (dft[0], dft[1], dft[2]);
            let [a1, a2, a3, a4] = v[1].mul_pairs(w, w2);
            let [b1, b2, b3, b4] = v[2].mul_pairs(w, w2);
            let [c1, c2, c3, c4] = v[3].mul_pairs(w, w2);
            let [d1, d2, d3, d4] = v[4].mul_pairs(w, w2);
            o[0] = v[0]
                .add(v[1].mul_one(one))
                .add(v[2].mul_one(one))
                .add(v[3].mul_one(one))
                .add(v[4].mul_one(one));
            o[1] = v[0].add(a1).add(b2).add(c3).add(d4);
            o[2] = v[0].add(a2).add(b4).add(c1).add(d3);
            o[3] = v[0].add(a3).add(b1).add(c4).add(d2);
            o[4] = v[0].add(a4).add(b3).add(c2).add(d1);
        }
        6 => {
            let [e0, e1, e2] = dft3(v[0], v[2], v[4]);
            let [o0, o1, o2] = dft3(v[1], v[3], v[5]);
            let (w1, w2) = (o1.mul(dft[1]), o2.mul(dft[2]));
            o[0] = e0.add(o0);
            o[1] = e1.add(w1);
            o[2] = e2.add(w2);
            o[3] = e0.sub(o0);
            o[4] = e1.sub(w1);
            o[5] = e2.sub(w2);
        }
        8 => {
            let [e0, e1, e2, e3] = dft4(v[0], v[2], v[4], v[6]);
            let [o0, o1, o2, o3] = dft4(v[1], v[3], v[5], v[7]);
            let (w1, w3) = (o1.mul(dft[1]), o3.mul(dft[3]));
            o[0] = e0.add(o0);
            o[1] = e1.add(w1);
            o[2] = e2.sub_i(o2);
            o[3] = e3.add(w3);
            o[4] = e0.sub(o0);
            o[5] = e1.sub(w1);
            o[6] = e2.add_i(o2);
            o[7] = e3.sub(w3);
        }
        9 => {
            let [g00, g01, g02] = dft3(v[0], v[3], v[6]);
            let [g10, g11, g12] = dft3(v[1], v[4], v[7]);
            let [g20, g21, g22] = dft3(v[2], v[5], v[8]);
            let x = [
                dft3(g00, g10, g20),
                dft3(g01, g11.mul(dft[1]), g21.mul(dft[2])),
                dft3(g02, g12.mul(dft[2]), g22.mul(dft[4])),
            ];
            for i in 0..9 {
                o[i] = x[i % 3][i / 3];
            }
        }
        _ => unreachable!(),
    }
    o
}

/// One Stockham pass. `FIRST`: the pass with `ns == 1`, whose twiddles are
/// all exp(0).
///
/// # Safety
/// `src` and `dst` hold `n` elements each and do not overlap.
#[inline(always)]
unsafe fn pass<V: V8, const R: usize, const FIRST: bool>(
    p: &Pass,
    n: usize,
    src: *const Lanes8,
    dst: *mut Lanes8,
) {
    let (ns, stride) = (p.ns, n / R);
    assert!(p.r == R && p.twiddles.len() == ns * (R - 1) && p.dft.len() == R);
    for block in 0..stride / ns {
        let (src, dst) = (src.add(block * ns), dst.add(block * ns * R));
        for k in 0..ns {
            let tw = p.twiddles.as_ptr().add(k * (R - 1));
            let mut v = [C::<V>::load(src.add(k)); R];
            for q in 1..R {
                let (x, w) = (C::load(src.add(k + q * stride)), *tw.add(q - 1));
                v[q] = if FIRST { x.mul_one(w) } else { x.mul(w) };
            }
            let o = butterfly(v, &p.dft);
            for q in 0..R {
                o[q].store(dst.add(k + q * ns));
            }
        }
    }
}

/// [`pass`] of any radix, from the definition of the DFT.
///
/// # Safety
/// As [`pass`].
#[inline(always)]
unsafe fn pass_any<V: V8>(p: &Pass, n: usize, src: *const Lanes8, dst: *mut Lanes8) {
    let (r, ns, stride) = (p.r, p.ns, n / p.r);
    let mut v = [C {
        re: V::splat(0.0),
        im: V::splat(0.0),
    }; MAX_RADIX];
    for block in 0..stride / ns {
        for k in 0..ns {
            let j = block * ns + k;
            v[0] = C::load(src.add(j));
            for q in 1..r {
                v[q] = C::load(src.add(j + q * stride)).mul(p.twiddles[k * (r - 1) + q - 1]);
            }
            for i in 0..r {
                let mut acc = v[0];
                for q in 1..r {
                    acc = acc.add(v[q].mul(p.dft[(q * i) % r]));
                }
                acc.store(dst.add((block * r + i) * ns + k));
            }
        }
    }
}

/// The transform of a mixed-radix plan; returns whether the result is in `x`,
/// else it is in `y` (always the same for one plan).
///
/// # Safety
/// `x` and `y` hold `n` elements each and do not overlap.
#[inline(always)]
unsafe fn stockham<V: V8>(passes: &[Pass], n: usize, x: *mut Lanes8, y: *mut Lanes8) -> bool {
    let (mut src, mut dst) = (x, y);
    for p in passes {
        let first = p.ns == 1 && p.twiddles.iter().all(|w| w.re == 1.0);
        let pairs = p.r != 5 || (p.dft[4] == p.dft[1].conj() && p.dft[3] == p.dft[2].conj());
        match (p.r, first) {
            (8, true) => pass::<V, 8, true>(p, n, src, dst),
            (8, false) => pass::<V, 8, false>(p, n, src, dst),
            (9, true) => pass::<V, 9, true>(p, n, src, dst),
            (9, false) => pass::<V, 9, false>(p, n, src, dst),
            (6, _) => pass::<V, 6, false>(p, n, src, dst),
            (5, _) if pairs => pass::<V, 5, false>(p, n, src, dst),
            (4, _) => pass::<V, 4, false>(p, n, src, dst),
            (3, _) => pass::<V, 3, false>(p, n, src, dst),
            (2, _) => pass::<V, 2, false>(p, n, src, dst),
            _ => pass_any::<V>(p, n, src, dst),
        }
        std::mem::swap(&mut src, &mut dst);
    }
    src == x
}

/// [`Fft32::forward`] of eight sequences in `x`; returns whether the result
/// is in `x`, else it is in `y`.
///
/// # Safety
/// `x` and `y` hold [`Fft32::work_len`] elements each and do not overlap.
#[inline(always)]
unsafe fn fft<V: V8>(plan: &Fft32, x: *mut Lanes8, y: *mut Lanes8) -> bool {
    let n = plan.len();
    if n <= 1 {
        return true;
    }
    match &plan.kind {
        Kind::Stockham { passes } => stockham::<V>(passes, n, x, y),
        Kind::Bluestein {
            inner,
            chirp,
            kernel,
        } => {
            let Kind::Stockham { passes } = &inner.kind else {
                unreachable!("Bluestein's inner FFT is a power of two")
            };
            let m = inner.len();
            for (k, &c) in chirp.iter().enumerate() {
                C::<V>::load(x.add(k)).mul(c).store(x.add(k));
            }
            for k in n..m {
                *x.add(k) = Lanes8::ZERO;
            }
            let (a, b) = if stockham::<V>(passes, m, x, y) {
                (x, y)
            } else {
                (y, x)
            };
            for (k, &c) in kernel.iter().enumerate() {
                C::<V>::load(a.add(k)).mul(c).conj().store(a.add(k));
            }
            // As many passes again: the result is back in `x`.
            stockham::<V>(passes, m, a, b);
            for (k, &c) in chirp.iter().enumerate() {
                C::<V>::load(x.add(k)).conj().mul(c).store(x.add(k));
            }
            true
        }
    }
}

// ---------------------------------------------------------------------
// The stages of a 2-D filter.
// ---------------------------------------------------------------------

/// Work space of one thread.
pub struct Scratch {
    x: Vec<Lanes8>,
    y: Vec<Lanes8>,
}

impl Scratch {
    pub fn new(plans: &[&Fft32]) -> Self {
        let n = plans.iter().map(|p| p.work_len()).max().unwrap_or(0);
        Self {
            x: vec![Lanes8::ZERO; n],
            y: vec![Lanes8::ZERO; n],
        }
    }

    fn pointers(&mut self, plan: &Fft32) -> (*mut Lanes8, *mut Lanes8) {
        let n = plan.work_len();
        assert!(self.x.len() >= n && self.y.len() >= n);
        (self.x.as_mut_ptr(), self.y.as_mut_ptr())
    }
}

/// The half spectrum of a real `w x h` plane between the stages.
pub struct Spectrum {
    data: Vec<Lanes8>,
    /// Stored rows of a strip: `h` rounded up to whole batches.
    rows: usize,
    h: usize,
}

impl Spectrum {
    pub fn new(w: usize, h: usize) -> Self {
        let rows = h.div_ceil(BATCH) * BATCH;
        Self {
            data: vec![Lanes8::ZERO; (w / 2 + 1).div_ceil(8) * rows],
            rows,
            h,
        }
    }

    /// Batches of [`BATCH`] rows.
    pub fn batches(&self) -> usize {
        self.rows / BATCH
    }

    /// Strips of eight columns.
    pub fn strips(&self) -> usize {
        self.data.len() / self.rows.max(1)
    }

    pub fn shared(&mut self) -> SharedSpectrum<'_> {
        SharedSpectrum {
            data: self.data.as_mut_ptr(),
            rows: self.rows,
            h: self.h,
            strips: self.strips(),
            _borrow: std::marker::PhantomData,
        }
    }
}

/// A [`Spectrum`] whose batches or strips are handed out to threads.
#[derive(Clone, Copy)]
pub struct SharedSpectrum<'a> {
    data: *mut Lanes8,
    rows: usize,
    h: usize,
    strips: usize,
    _borrow: std::marker::PhantomData<&'a mut [Lanes8]>,
}

// SAFETY: a plain buffer; the methods' contracts keep accesses disjoint.
unsafe impl Send for SharedSpectrum<'_> {}
unsafe impl Sync for SharedSpectrum<'_> {}

/// The 16 rows of one batch in every strip.
#[derive(Clone, Copy)]
struct Strips {
    first: *mut Lanes8,
    stride: usize,
    strips: usize,
}

impl SharedSpectrum<'_> {
    /// FFTs of the [`BATCH`] real rows of batch `b` (`rows`, one after the
    /// other; rows below the plane are zeros).
    ///
    /// # Safety
    /// No other thread uses batch `b` or any strip meanwhile.
    pub unsafe fn forward_rows(self, plan: &Fft32, b: usize, rows: &[f32], s: &mut Scratch) {
        let strips = self.batch(b);
        dispatch!(forward_rows(plan, rows, strips, s))
    }

    /// Columns of strip `i`: FFT, times the response, inverse FFT.
    ///
    /// # Safety
    /// No other thread uses strip `i` or any batch meanwhile.
    pub unsafe fn filter_strip(self, plan: &Fft32, i: usize, m: &Response, s: &mut Scratch) {
        assert!(i < self.strips && plan.len() == self.h && m.dy.len() == self.h);
        let strip = std::slice::from_raw_parts_mut(self.data.add(i * self.rows), self.rows);
        dispatch!(filter_strip(plan, m, strip, s))
    }

    /// Inverse row FFTs of batch `b` times `norm`, into the [`BATCH`] real
    /// rows of `rows`.
    ///
    /// # Safety
    /// No other thread uses batch `b` or any strip meanwhile.
    pub unsafe fn inverse_rows(
        self,
        plan: &Fft32,
        b: usize,
        norm: f32,
        rows: &mut [f32],
        s: &mut Scratch,
    ) {
        let strips = self.batch(b);
        dispatch!(inverse_rows(plan, strips, norm, rows, s))
    }

    fn batch(self, b: usize) -> Strips {
        assert!((b + 1) * BATCH <= self.rows);
        Strips {
            // SAFETY: inside the buffer, see the assertion.
            first: unsafe { self.data.add(b * BATCH) },
            stride: self.rows,
            strips: self.strips,
        }
    }
}

/// The real response `1 / (1 + beta (dx[kx] + dy[ky]))` of one strip.
pub struct Response<'a> {
    pub beta: f32,
    pub dx: [f32; 8],
    pub dy: &'a [f32],
}

/// # Safety
/// The CPU runs `V`; `strips` is a batch of the spectrum that no other thread
/// uses.
#[inline(always)]
unsafe fn forward_rows<V: V8>(plan: &Fft32, rows: &[f32], strips: Strips, s: &mut Scratch) {
    let w = plan.len();
    assert!(rows.len() >= BATCH * w);
    let (x, y) = s.pointers(plan);
    // Row 2 l is the real part of lane l, row 2 l + 1 the imaginary part.
    let mut at = 0;
    while at + 8 <= w {
        for part in 0..2 {
            let row = |l: usize| rows.as_ptr().add((2 * l + part) * w + at);
            let v = V::transpose(std::array::from_fn(|l| V::load(row(l))));
            for (i, v) in v.into_iter().enumerate() {
                v.store(x.add(at + i).cast::<f32>().add(8 * part));
            }
        }
        at += 8;
    }
    for at in at..w {
        for l in 0..8 {
            (*x.add(at)).re[l] = rows[2 * l * w + at];
            (*x.add(at)).im[l] = rows[(2 * l + 1) * w + at];
        }
    }
    let z = if fft::<V>(plan, x, y) { x } else { y };

    // z = FFT(a + i b) of two real rows a, b: A = (z + z*) / 2 and
    // B = (z - z*) / 2i with z*(k) = conj(z(w - k)).
    let hw = w / 2 + 1;
    let (half, minus_half, zero) = (V::splat(0.5), V::splat(-0.5), V::splat(0.0));
    for strip in 0..strips.strips {
        let mut t = [[zero; 8]; 4];
        for i in 0..(hw - strip * 8).min(8) {
            let k = strip * 8 + i;
            let p = C::<V>::load(z.add(k));
            let q = C::<V>::load(z.add(if k == 0 { 0 } else { w - k }));
            t[0][i] = p.re.add(q.re).mul(half);
            t[1][i] = p.im.sub(q.im).mul(half);
            t[2][i] = p.im.add(q.im).mul(half);
            t[3][i] = p.re.sub(q.re).mul(minus_half);
        }
        let to = strips.first.add(strip * strips.stride).cast::<f32>();
        for (part, t) in t.into_iter().enumerate() {
            for (l, v) in V::transpose(t).into_iter().enumerate() {
                v.store(to.add(32 * l + 8 * part));
            }
        }
    }
}

/// # Safety
/// The CPU runs `V`.
#[inline(always)]
unsafe fn filter_strip<V: V8>(plan: &Fft32, m: &Response, strip: &mut [Lanes8], s: &mut Scratch) {
    let h = plan.len();
    assert!(strip.len() >= h && m.dy.len() == h);
    let (mut x, y) = s.pointers(plan);
    let in_place = plan.work_len() == h;
    if in_place {
        x = strip.as_mut_ptr();
    } else {
        std::ptr::copy_nonoverlapping(strip.as_ptr(), x, h);
    }
    let (z, other) = if fft::<V>(plan, x, y) { (x, y) } else { (y, x) };
    let (one, beta, dx) = (V::splat(1.0), V::splat(m.beta), V::load(m.dx.as_ptr()));
    for (k, &dy) in m.dy.iter().enumerate() {
        let m = one.div(one.add(beta.mul(dx.add(V::splat(dy)))));
        // The inverse is conj(FFT(conj)).
        C::<V>::load(z.add(k)).scale(m).conj().store(z.add(k));
    }
    // As many passes again: the result is back in `x`. It stays conjugated;
    // `inverse_rows` expects that.
    let back = fft::<V>(plan, z, other) == (z == x);
    debug_assert!(back);
    if !in_place {
        std::ptr::copy_nonoverlapping(x, strip.as_mut_ptr(), h);
    }
    // An odd height leaves the last row alone in its complex row: its
    // partner is a (conjugated) zero.
    if h % 2 == 1 {
        strip[h] = Lanes8 {
            re: [0.0; 8],
            im: [-0.0; 8],
        };
    }
}

/// # Safety
/// The CPU runs `V`; `strips` is a batch of the spectrum that no other thread
/// uses.
#[inline(always)]
unsafe fn inverse_rows<V: V8>(
    plan: &Fft32,
    strips: Strips,
    norm: f32,
    rows: &mut [f32],
    s: &mut Scratch,
) {
    let w = plan.len();
    let hw = w / 2 + 1;
    assert!(rows.len() >= BATCH * w);
    let (x, y) = s.pointers(plan);
    for strip in 0..strips.strips {
        let from = strips.first.add(strip * strips.stride).cast::<f32>();
        let part = |part: usize| {
            V::transpose(std::array::from_fn(|l| {
                V::load(from.add(32 * l + 8 * part))
            }))
        };
        let (ar, ai, br, bi) = (part(0), part(1), part(2), part(3));
        for i in 0..(hw - strip * 8).min(8) {
            let k = strip * 8 + i;
            // The row is A + i B, and conj(A) + i conj(B) at w - k; it goes
            // in conjugated, and A and B come conjugated.
            C {
                re: ar[i].add(bi[i]),
                im: br[i].sub(ai[i]).neg(),
            }
            .store(x.add(k));
            if k > 0 && w - k >= hw {
                C {
                    re: ar[i].sub(bi[i]),
                    im: br[i].add(ai[i]).neg(),
                }
                .store(x.add(w - k));
            }
        }
    }
    let z = if fft::<V>(plan, x, y) { x } else { y };
    let mut at = 0;
    while at + 8 <= w {
        for (part, norm) in [norm, -norm].into_iter().enumerate() {
            let norm = V::splat(norm);
            let v = |i: usize| V::load(z.add(at + i).cast::<f32>().add(8 * part)).mul(norm);
            for (l, v) in V::transpose(std::array::from_fn(v)).into_iter().enumerate() {
                v.store(rows.as_mut_ptr().add((2 * l + part) * w + at));
            }
        }
        at += 8;
    }
    for at in at..w {
        for l in 0..8 {
            rows[2 * l * w + at] = (*z.add(at)).re[l] * norm;
            rows[(2 * l + 1) * w + at] = (*z.add(at)).im[l] * -norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_lane_has_the_bits_of_the_scalar_transform() {
        for n in (1..=64).chain([72, 97, 135, 144, 180, 211, 720, 1080, 1280, 1920]) {
            let plan = Fft32::new(n);
            let value = |j: usize, l: usize, salt| {
                let v = ae_detmath::unit(salt, (j * 8 + l) as u64) as f32 - 0.5;
                // Some exact zeros of both signs.
                if v.abs() < 0.1 {
                    0.0 * v
                } else {
                    v
                }
            };
            let work = plan.work_len();
            let run = |f: unsafe fn(&Fft32, *mut Lanes8, *mut Lanes8) -> bool| {
                let mut x = vec![Lanes8::ZERO; work];
                let mut y = x.clone();
                for (j, x) in x.iter_mut().take(n).enumerate() {
                    x.re = std::array::from_fn(|l| value(j, l, 1));
                    x.im = std::array::from_fn(|l| value(j, l, 2));
                }
                // SAFETY: both hold `work_len` elements.
                if unsafe { f(&plan, x.as_mut_ptr(), y.as_mut_ptr()) } {
                    x
                } else {
                    y
                }
            };
            let mut results = vec![run(fft::<Plain>)];
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                results.push(run(fft::<Avx>));
            }
            for l in 0..8 {
                let one = |j| Complex32::new(value(j, l, 1), value(j, l, 2));
                let mut want: Vec<Complex32> = (0..n).map(one).collect();
                plan.forward(&mut want, &mut Vec::new());
                for (j, w) in want.iter().enumerate() {
                    for got in &results {
                        let bits = (got[j].re[l].to_bits(), got[j].im[l].to_bits());
                        assert_eq!(bits, (w.re.to_bits(), w.im.to_bits()), "n {n}, {j}, {l}");
                    }
                }
            }
        }
    }
}
