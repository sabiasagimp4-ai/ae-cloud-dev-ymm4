//! The FFT layer engine's transforms (f32 or f64, batched, split complex).
//!
//! - [`Plan`]: a mixed-radix (4, 2, 3, 5) Stockham FFT of several sequences
//!   side by side; every butterfly works on whole vectors of sequences.
//! - [`Rfft2`]: the 2-D transform of a real padded plane. Rows are
//!   transformed two at a time packed into one complex row (the real
//!   input trick) and only the `px / 2 + 1` non-redundant columns are
//!   kept. A plane of columns is stored in strips of [`COLS`] columns, so
//!   the column passes work on contiguous memory.
//! - Kernel spectra are built from the disc's taps directly: the disc is
//!   even in x and in y, so its spectrum is real; the x direction is a
//!   short cosine sum over the kernel's own columns and the y direction
//!   one batched FFT of two packed real-even columns per lane. They are
//!   made where they are used, a pair of strips at a time.
//!
//! Determinism: twiddles come from `ae_l0::fft::root` (ae_detmath, f64)
//! rounded to the sample type, every operation is a plain IEEE add / mul (no
//! FMA contraction, no reassociation), and every row / strip is computed by
//! one worker from its own inputs, so the bits depend neither on the worker
//! count nor on the vector width. Products with the twiddle 1 are left out
//! when all samples are finite: that can only change the sign of a zero,
//! which no caller can see (the results are added to +0).
//!
//! Designed in blood/effects/36_coolblur/layers.blood.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use ae_plugin_kit::pool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

// ---------------------------------------------------------------------
// Small parallel helpers: dynamic item claiming (hybrid P/E cores get
// balanced work), every item a pure function of shared inputs.
// ---------------------------------------------------------------------

/// A raw pointer that may cross threads; callers guarantee that the
/// regions handed out to different items are disjoint.
pub struct SyncPtr<T>(pub *mut T);
impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    pub fn new(s: &mut [T]) -> Self {
        Self(s.as_mut_ptr())
    }

    /// # Safety
    /// `off..off + len` must be in bounds and not aliased by any other
    /// live slice.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice<'a>(self, off: usize, len: usize) -> &'a mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(off), len)
    }
}

/// Run `f(state, item)` for every item in `0..n` on up to `workers`
/// threads; each thread builds its own scratch state with `init`.
pub fn par_for<S>(
    n: usize,
    workers: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize) + Sync,
) {
    let next = AtomicUsize::new(0);
    pool::run(workers.clamp(1, n.max(1)), &|_| {
        let mut s = init();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(&mut s, i);
        }
    });
}

// ---------------------------------------------------------------------
// Vectors.
// ---------------------------------------------------------------------

/// The FFT sample type: f32 (fast) or f64 (the original's precision).
pub trait Sample: Copy + Send + Sync + 'static {
    const ZERO: Self;
    fn from_f64(v: f64) -> Self;
    /// Its vectors on any CPU, and with AVX2.
    type Plain: Vector<T = Self>;
    #[cfg(target_arch = "x86_64")]
    type Avx: Vector<T = Self>;
}

/// `N` samples with plain IEEE lane operations.
///
/// # Safety
/// The methods may only run on a CPU that has the implementation's feature.
pub trait Vector: Copy {
    type T: Sample;
    type Wide: Vector<T = f64>;
    const N: usize;
    unsafe fn load(p: *const Self::T) -> Self;
    unsafe fn store(self, p: *mut Self::T);
    unsafe fn splat(v: Self::T) -> Self;
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    /// `N` f32 values, converted.
    unsafe fn read_f32(p: *const f32) -> Self;
    unsafe fn write_f32(self, p: *mut f32);
    /// The transpose of the first `N` vectors.
    unsafe fn transpose(v: [Self; 8]) -> [Self; 8];
}

/// Any CPU.
#[derive(Clone, Copy)]
pub struct Plain<T>([T; 4]);

macro_rules! plain {
    ($t:ty) => {
        impl Vector for Plain<$t> {
            type T = $t;
            type Wide = Plain<f64>;
            const N: usize = 4;
            #[inline(always)]
            unsafe fn load(p: *const $t) -> Self {
                Plain(p.cast::<[$t; 4]>().read_unaligned())
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut $t) {
                p.cast::<[$t; 4]>().write_unaligned(self.0)
            }
            #[inline(always)]
            unsafe fn splat(v: $t) -> Self {
                Plain([v; 4])
            }
            #[inline(always)]
            unsafe fn add(self, o: Self) -> Self {
                Plain(std::array::from_fn(|i| self.0[i] + o.0[i]))
            }
            #[inline(always)]
            unsafe fn sub(self, o: Self) -> Self {
                Plain(std::array::from_fn(|i| self.0[i] - o.0[i]))
            }
            #[inline(always)]
            unsafe fn mul(self, o: Self) -> Self {
                Plain(std::array::from_fn(|i| self.0[i] * o.0[i]))
            }
            #[inline(always)]
            unsafe fn read_f32(p: *const f32) -> Self {
                Plain(p.cast::<[f32; 4]>().read_unaligned().map(|v| v as $t))
            }
            #[inline(always)]
            unsafe fn write_f32(self, p: *mut f32) {
                p.cast::<[f32; 4]>()
                    .write_unaligned(self.0.map(|v| v as f32))
            }
            #[inline(always)]
            unsafe fn transpose(v: [Self; 8]) -> [Self; 8] {
                let mut o = v;
                for i in 0..4 {
                    for j in 0..4 {
                        o[i].0[j] = v[j].0[i];
                    }
                }
                o
            }
        }
    };
}
plain!(f32);
plain!(f64);

impl Sample for f32 {
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    type Plain = Plain<f32>;
    #[cfg(target_arch = "x86_64")]
    type Avx = x86::Avx32;
}

impl Sample for f64 {
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    type Plain = Plain<f64>;
    #[cfg(target_arch = "x86_64")]
    type Avx = x86::Avx64;
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Vector;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct Avx32(__m256);
    #[derive(Clone, Copy)]
    pub struct Avx64(__m256d);

    impl Vector for Avx32 {
        type T = f32;
        type Wide = Avx64;
        const N: usize = 8;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            Avx32(_mm256_loadu_ps(p))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            _mm256_storeu_ps(p, self.0)
        }
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Avx32(_mm256_set1_ps(v))
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            Avx32(_mm256_add_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            Avx32(_mm256_sub_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            Avx32(_mm256_mul_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn read_f32(p: *const f32) -> Self {
            Self::load(p)
        }
        #[inline(always)]
        unsafe fn write_f32(self, p: *mut f32) {
            self.store(p)
        }
        #[inline(always)]
        unsafe fn transpose(v: [Self; 8]) -> [Self; 8] {
            let (a0, a1) = (
                _mm256_unpacklo_ps(v[0].0, v[1].0),
                _mm256_unpackhi_ps(v[0].0, v[1].0),
            );
            let (a2, a3) = (
                _mm256_unpacklo_ps(v[2].0, v[3].0),
                _mm256_unpackhi_ps(v[2].0, v[3].0),
            );
            let (a4, a5) = (
                _mm256_unpacklo_ps(v[4].0, v[5].0),
                _mm256_unpackhi_ps(v[4].0, v[5].0),
            );
            let (a6, a7) = (
                _mm256_unpacklo_ps(v[6].0, v[7].0),
                _mm256_unpackhi_ps(v[6].0, v[7].0),
            );
            let b0 = _mm256_shuffle_ps::<0x44>(a0, a2);
            let b1 = _mm256_shuffle_ps::<0xee>(a0, a2);
            let b2 = _mm256_shuffle_ps::<0x44>(a1, a3);
            let b3 = _mm256_shuffle_ps::<0xee>(a1, a3);
            let b4 = _mm256_shuffle_ps::<0x44>(a4, a6);
            let b5 = _mm256_shuffle_ps::<0xee>(a4, a6);
            let b6 = _mm256_shuffle_ps::<0x44>(a5, a7);
            let b7 = _mm256_shuffle_ps::<0xee>(a5, a7);
            [
                Avx32(_mm256_permute2f128_ps::<0x20>(b0, b4)),
                Avx32(_mm256_permute2f128_ps::<0x20>(b1, b5)),
                Avx32(_mm256_permute2f128_ps::<0x20>(b2, b6)),
                Avx32(_mm256_permute2f128_ps::<0x20>(b3, b7)),
                Avx32(_mm256_permute2f128_ps::<0x31>(b0, b4)),
                Avx32(_mm256_permute2f128_ps::<0x31>(b1, b5)),
                Avx32(_mm256_permute2f128_ps::<0x31>(b2, b6)),
                Avx32(_mm256_permute2f128_ps::<0x31>(b3, b7)),
            ]
        }
    }

    impl Vector for Avx64 {
        type T = f64;
        type Wide = Avx64;
        const N: usize = 4;
        #[inline(always)]
        unsafe fn load(p: *const f64) -> Self {
            Avx64(_mm256_loadu_pd(p))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64) {
            _mm256_storeu_pd(p, self.0)
        }
        #[inline(always)]
        unsafe fn splat(v: f64) -> Self {
            Avx64(_mm256_set1_pd(v))
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            Avx64(_mm256_add_pd(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            Avx64(_mm256_sub_pd(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            Avx64(_mm256_mul_pd(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn read_f32(p: *const f32) -> Self {
            Avx64(_mm256_cvtps_pd(_mm_loadu_ps(p)))
        }
        #[inline(always)]
        unsafe fn write_f32(self, p: *mut f32) {
            _mm_storeu_ps(p, _mm256_cvtpd_ps(self.0))
        }
        #[inline(always)]
        unsafe fn transpose(v: [Self; 8]) -> [Self; 8] {
            let a0 = _mm256_unpacklo_pd(v[0].0, v[1].0);
            let a1 = _mm256_unpackhi_pd(v[0].0, v[1].0);
            let a2 = _mm256_unpacklo_pd(v[2].0, v[3].0);
            let a3 = _mm256_unpackhi_pd(v[2].0, v[3].0);
            let mut o = v;
            o[0] = Avx64(_mm256_permute2f128_pd::<0x20>(a0, a2));
            o[1] = Avx64(_mm256_permute2f128_pd::<0x20>(a1, a3));
            o[2] = Avx64(_mm256_permute2f128_pd::<0x31>(a0, a2));
            o[3] = Avx64(_mm256_permute2f128_pd::<0x31>(a1, a3));
            o
        }
    }
}

/// `$body::<vector type>(args)` with the widest vectors the CPU has.
macro_rules! dispatch {
    ($t:ident: $body:ident$(<$x:tt>)?($($arg:expr),*)) => {{
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature was checked above.
            return unsafe { avx2::$body::<$t $(, $x)?>($($arg),*) };
        }
        // SAFETY: `Plain` needs no CPU feature.
        unsafe { $body::<$t::Plain $(, $x)?>($($arg),*) }
    }};
}

/// A complex vector.
#[derive(Clone, Copy)]
struct C<V> {
    re: V,
    im: V,
}

impl<V: Vector> C<V> {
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
    unsafe fn mul(self, w: Self) -> Self {
        C {
            re: self.re.mul(w.re).sub(self.im.mul(w.im)),
            im: self.re.mul(w.im).add(self.im.mul(w.re)),
        }
    }
}

// ---------------------------------------------------------------------
// Batched split-complex Stockham FFT.
// ---------------------------------------------------------------------

struct Pass<T> {
    r: usize,
    ns: usize,
    /// (re, im) of exp(-2 pi i k q / (ns r)) at k * (r - 1) + q - 1.
    tw: Vec<T>,
}

/// A batched FFT plan for one length (factors 2, 3, 5 only).
struct Plan<T> {
    n: usize,
    passes: Vec<Pass<T>>,
    /// Every `k` of every pass.
    all: Keep,
    /// Leave out the products with 1.
    unit: bool,
}

/// Which `k < ns` of each pass matter for the results that are wanted.
type Keep = Vec<Vec<u32>>;

impl<T: Sample> Plan<T> {
    fn new(n: usize, unit: bool) -> Self {
        let mut rad = Vec::new();
        let mut m = n.max(1);
        while m.is_multiple_of(4) {
            rad.push(4);
            m /= 4;
        }
        for p in [2usize, 3, 5] {
            while m.is_multiple_of(p) {
                rad.push(p);
                m /= p;
            }
        }
        assert_eq!(m, 1, "layer FFT length {n} must factor as 2^a 3^b 5^c");
        if rad.is_empty() {
            rad.push(1);
        }
        let mut passes = Vec::with_capacity(rad.len());
        let mut ns = 1;
        for r in rad {
            let mut tw = Vec::with_capacity(2 * ns * (r - 1));
            for k in 0..ns {
                for q in 1..r {
                    let c = ae_l0::fft::root(k * q, ns * r);
                    tw.extend([T::from_f64(c.re), T::from_f64(c.im)]);
                }
            }
            passes.push(Pass { r, ns, tw });
            ns *= r;
        }
        let all = passes.iter().map(|p| (0..p.ns as u32).collect()).collect();
        Self {
            n,
            passes,
            all,
            unit,
        }
    }

    /// An output `y` depends in every pass only on the butterflies with
    /// `k = y mod ns`.
    fn keep(&self, wanted: &[usize]) -> Keep {
        self.passes
            .iter()
            .map(|p| {
                let mut used = vec![false; p.ns];
                wanted.iter().for_each(|&y| used[y % p.ns] = true);
                (0..p.ns as u32).filter(|&k| used[k as usize]).collect()
            })
            .collect()
    }
}

/// Where a pass reads: lane `v` of element `e` is at `at = e * 2 L + v`.
trait Read<V: Vector>: Copy {
    unsafe fn read(self, at: usize) -> C<V>;
}

/// Where a pass writes.
trait Write<V: Vector>: Copy {
    /// The index at which element `e` is stored; [`NOWHERE`] if it is not.
    unsafe fn place(self, e: usize) -> usize;
    unsafe fn write(self, at: usize, v: C<V>);
}

const NOWHERE: usize = u32::MAX as usize;

/// Interleaved batches: `L` real parts, then `L` imaginary parts per element.
#[derive(Clone, Copy)]
struct Mem<T> {
    re: *mut T,
    im: *mut T,
}

impl<T> Mem<T> {
    #[inline(always)]
    unsafe fn new(p: *mut T, lanes: usize) -> Self {
        Mem {
            re: p,
            im: p.add(lanes),
        }
    }
    /// The inverse transform is the forward one with re and im swapped.
    #[inline(always)]
    fn swapped(self) -> Self {
        Mem {
            re: self.im,
            im: self.re,
        }
    }
}

impl<V: Vector> Read<V> for Mem<V::T> {
    #[inline(always)]
    unsafe fn read(self, at: usize) -> C<V> {
        C {
            re: V::load(self.re.add(at)),
            im: V::load(self.im.add(at)),
        }
    }
}

impl<V: Vector> Write<V> for Mem<V::T> {
    #[inline(always)]
    unsafe fn place(self, e: usize) -> usize {
        e
    }
    #[inline(always)]
    unsafe fn write(self, at: usize, v: C<V>) {
        v.re.store(self.re.add(at));
        v.im.store(self.im.add(at));
    }
}

/// A spectrum times a real factor.
#[derive(Clone, Copy)]
struct Times<T> {
    z: Mem<T>,
    k: *const T,
}

impl<V: Vector> Read<V> for Times<V::T> {
    #[inline(always)]
    unsafe fn read(self, at: usize) -> C<V> {
        Read::<V>::read(self.z, at).scale(V::load(self.k.add(at)))
    }
}

/// Only the elements with a place are kept.
#[derive(Clone, Copy)]
struct Compact<T> {
    z: Mem<T>,
    place: *const u32,
}

impl<V: Vector> Write<V> for Compact<V::T> {
    #[inline(always)]
    unsafe fn place(self, e: usize) -> usize {
        *self.place.add(e) as usize
    }
    #[inline(always)]
    unsafe fn write(self, at: usize, v: C<V>) {
        Write::<V>::write(self.z, at, v)
    }
}

#[inline(always)]
unsafe fn butterfly<V: Vector, const R: usize>(x: [C<V>; R]) -> [C<V>; R] {
    let k = |v: f64| V::T::from_f64(v);
    let mut y = x;
    match R {
        1 => {}
        2 => {
            y[0] = x[0].add(x[1]);
            y[1] = x[0].sub(x[1]);
        }
        3 => {
            let s = x[1].add(x[2]);
            let m = x[0].sub(s.scale(V::splat(k(0.5))));
            let d = x[1].sub(x[2]).scale(V::splat(k(0.866_025_403_784_438_6)));
            y[0] = x[0].add(s);
            y[1] = m.sub_i(d);
            y[2] = m.add_i(d);
        }
        4 => {
            let (s0, d0) = (x[0].add(x[2]), x[0].sub(x[2]));
            let (s1, d1) = (x[1].add(x[3]), x[1].sub(x[3]));
            y[0] = s0.add(s1);
            y[1] = d0.sub_i(d1);
            y[2] = s0.sub(s1);
            y[3] = d0.add_i(d1);
        }
        5 => {
            let c1 = V::splat(k(0.309_016_994_374_947_45));
            let c2 = V::splat(k(-0.809_016_994_374_947_5));
            let s1 = V::splat(k(0.951_056_516_295_153_6));
            let s2 = V::splat(k(0.587_785_252_292_473_1));
            let (t1, t2) = (x[1].add(x[4]), x[2].add(x[3]));
            let (t3, t4) = (x[1].sub(x[4]), x[2].sub(x[3]));
            let m1 = x[0].add(t1.scale(c1)).add(t2.scale(c2));
            let m2 = x[0].add(t1.scale(c2)).add(t2.scale(c1));
            let n1 = t3.scale(s1).add(t4.scale(s2));
            let n2 = t3.scale(s2).sub(t4.scale(s1));
            y[0] = x[0].add(t1).add(t2);
            y[1] = m1.sub_i(n1);
            y[4] = m1.add_i(n1);
            y[2] = m2.sub_i(n2);
            y[3] = m2.add_i(n2);
        }
        _ => unreachable!(),
    }
    y
}

/// The butterfly from the elements `j + q stride` to the places `to`.
#[inline(always)]
unsafe fn step<V: Vector, const R: usize, const L: usize, const UNIT: bool>(
    src: impl Read<V>,
    j: usize,
    stride: usize,
    tw: *const V::T,
    dst: impl Write<V>,
    to: [usize; R],
) {
    let mut v = 0;
    while v < L {
        let mut x = [src.read(j * 2 * L + v); R];
        for q in 1..R {
            let z = src.read((j + q * stride) * 2 * L + v);
            x[q] = if UNIT {
                z
            } else {
                z.mul(C {
                    re: V::splat(*tw.add(2 * q - 2)),
                    im: V::splat(*tw.add(2 * q - 1)),
                })
            };
        }
        let y = butterfly::<V, R>(x);
        for q in 0..R {
            if to[q] != NOWHERE {
                dst.write(to[q] * 2 * L + v, y[q]);
            }
        }
        v += V::N;
    }
}

#[inline(always)]
unsafe fn pass<V: Vector, const R: usize, const L: usize>(
    p: &Pass<V::T>,
    n: usize,
    keep: &[u32],
    unit: bool,
    src: impl Read<V>,
    dst: impl Write<V>,
) {
    let stride = n / R;
    for g in 0..stride / p.ns {
        for &k in keep {
            let k = k as usize;
            let j = g * p.ns + k;
            let mut to = [0; R];
            for q in 0..R {
                to[q] = dst.place(g * p.ns * R + k + q * p.ns);
            }
            let tw = p.tw.as_ptr().add(2 * k * (R - 1));
            if k == 0 && unit {
                step::<V, R, L, true>(src, j, stride, tw, dst, to);
            } else {
                step::<V, R, L, false>(src, j, stride, tw, dst, to);
            }
        }
    }
}

#[inline(always)]
unsafe fn any_pass<V: Vector, const L: usize>(
    p: &Pass<V::T>,
    n: usize,
    keep: &[u32],
    unit: bool,
    src: impl Read<V>,
    dst: impl Write<V>,
) {
    match p.r {
        1 => pass::<V, 1, L>(p, n, keep, unit, src, dst),
        2 => pass::<V, 2, L>(p, n, keep, unit, src, dst),
        3 => pass::<V, 3, L>(p, n, keep, unit, src, dst),
        4 => pass::<V, 4, L>(p, n, keep, unit, src, dst),
        _ => pass::<V, 5, L>(p, n, keep, unit, src, dst),
    }
}

/// Forward transform of `L` sequences from `first` to `last`, through the
/// buffers `b`, `a`, `b`, ... Only the results that `keep`, and `end` for the
/// last pass, cover are right.
///
/// # Safety
/// All of them hold `n` elements. The input may be in `a`; the output may be
/// where [`Plan::end`] says, or anywhere else apart from `a` and `b`.
#[inline(always)]
unsafe fn transform<V: Vector, const L: usize>(
    plan: &Plan<V::T>,
    (keep, end): (&Keep, &[u32]),
    first: impl Read<V>,
    last: impl Write<V>,
    a: *mut V::T,
    b: *mut V::T,
) {
    let (n, unit) = (plan.n, plan.unit);
    let count = plan.passes.len();
    if count == 1 {
        return any_pass::<V, L>(&plan.passes[0], n, end, unit, first, last);
    }
    let (a, b) = (Mem::new(a, L), Mem::new(b, L));
    any_pass::<V, L>(&plan.passes[0], n, &keep[0], unit, first, b);
    let (mut src, mut dst) = (b, a);
    for i in 1..count - 1 {
        any_pass::<V, L>(&plan.passes[i], n, &keep[i], unit, src, dst);
        (src, dst) = (dst, src);
    }
    let i = count - 1;
    any_pass::<V, L>(&plan.passes[i], n, end, unit, src, last);
}

impl<T> Plan<T> {
    /// All results, for [`transform`].
    fn whole(&self) -> (&Keep, &[u32]) {
        (&self.all, &self.all[self.all.len() - 1])
    }

    /// Of the buffers of [`transform`], the one the last pass does not read.
    fn end(&self, a: *mut T, b: *mut T) -> *mut T {
        if self.passes.len().is_multiple_of(2) {
            a
        } else {
            b
        }
    }
}

// ---------------------------------------------------------------------
// 2-D real transforms.
// ---------------------------------------------------------------------

/// Complex rows per row batch (two real rows each).
const LANES: usize = 8;
/// Real rows per row batch.
pub const ROWS: usize = 2 * LANES;
/// Columns per strip.
const COLS: usize = 16;
/// Pixels handed out at a time by [`Rfft2::inverse_rows`].
pub const CHUNK: usize = 128;

/// Samples that start at a cache line: vectors that straddle two lines make
/// the transforms a third slower.
pub struct Buffer<T> {
    lines: Vec<Line>,
    of: std::marker::PhantomData<T>,
}

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line([u8; 64]);

impl<T: Sample> Buffer<T> {
    pub const EMPTY: Self = Self {
        lines: Vec::new(),
        of: std::marker::PhantomData,
    };

    /// Room for `len` samples, not cleared; what was there is lost.
    pub fn room(&mut self, len: usize) -> *mut T {
        self.lines.clear();
        self.lines.reserve(len.div_ceil(64 / size_of::<T>()));
        self.lines.as_mut_ptr().cast()
    }

    fn zeroed(len: usize) -> Self {
        Self {
            lines: vec![Line([0; 64]); len.div_ceil(64 / size_of::<T>())],
            of: std::marker::PhantomData,
        }
    }

    fn as_mut_ptr(&mut self) -> *mut T {
        self.lines.as_mut_ptr().cast()
    }

    fn as_ptr(&self) -> *const T {
        self.lines.as_ptr().cast()
    }
}

/// A half spectrum in strips: element (`y`, `kx`) of strip `kx / COLS` is
/// [`COLS`] real parts and then [`COLS`] imaginary parts.
pub struct Spectrum<T>(Buffer<T>);

/// Per-thread work space.
pub struct Scratch<T> {
    buf: [Buffer<T>; 3],
    rows: Vec<f32>,
    /// Per chunk of a row batch: does a row want it.
    chunks: Vec<bool>,
    /// The `k` of the last row pass, marked and as a list.
    marks: Vec<bool>,
    end: Vec<u32>,
}

/// A [`Scratch`] on loan; goes back when dropped, for the next pass.
pub struct Lease<'a, T> {
    home: &'a Mutex<Vec<Scratch<T>>>,
    s: Option<Scratch<T>>,
}

impl<T> std::ops::Deref for Lease<'_, T> {
    type Target = Scratch<T>;
    fn deref(&self) -> &Scratch<T> {
        self.s.as_ref().expect("until dropped")
    }
}

impl<T> std::ops::DerefMut for Lease<'_, T> {
    fn deref_mut(&mut self) -> &mut Scratch<T> {
        self.s.as_mut().expect("until dropped")
    }
}

impl<T> Drop for Lease<'_, T> {
    fn drop(&mut self) {
        let mut home = self.home.lock().unwrap_or_else(|e| e.into_inner());
        home.extend(self.s.take());
    }
}

/// An image plane placed in the padded frame.
#[derive(Clone, Copy)]
pub struct Padded<'a> {
    pub plane: &'a [f32],
    pub w: usize,
    pub h: usize,
    pub pad_x: usize,
    pub pad_y: usize,
    /// Continue the edge pixels into the padding (else it is zero).
    pub repeat: bool,
}

impl Padded<'_> {
    /// Row `y` of the padded frame.
    fn row(&self, y: usize, out: &mut [f32]) {
        let sy = y as isize - self.pad_y as isize;
        let inside = (0..self.h as isize).contains(&sy);
        if !inside && !self.repeat {
            out.fill(0.0);
            return;
        }
        let sy = sy.clamp(0, self.h as isize - 1) as usize;
        let row = &self.plane[sy * self.w..(sy + 1) * self.w];
        let (left, right) = if self.repeat {
            (row[0], row[self.w - 1])
        } else {
            (0.0, 0.0)
        };
        out[..self.pad_x].fill(left);
        out[self.pad_x..self.pad_x + self.w].copy_from_slice(row);
        out[self.pad_x + self.w..].fill(right);
    }
}

/// The rows of the padded frame that an inverse transform has to produce.
pub struct Wanted {
    pub rows: Vec<usize>,
    /// Row of the frame -> index in `rows`.
    place: Vec<u32>,
    keep: Keep,
}

/// One plane to filter: its spectrum, the rows that are wanted, and room for
/// [`Rfft2::columns_len`] samples.
pub struct Job<'a, T> {
    pub spectrum: &'a Spectrum<T>,
    pub wanted: &'a Wanted,
    pub out: SyncPtr<T>,
}

/// A kernel's quadrant `[dy][dx]`, by columns and with the weights the cosine
/// sum gives them.
pub struct Quadrant {
    ny: usize,
    /// `ny` rounded up to whole vectors.
    step: usize,
    by_x: Vec<f64>,
}

impl Quadrant {
    pub fn new(quad: &[Vec<f32>]) -> Self {
        let (ny, nx) = (quad.len(), quad[0].len());
        let step = ny.next_multiple_of(4);
        let mut by_x = vec![0.0; nx * step];
        for (dy, row) in quad.iter().enumerate() {
            for (dx, &v) in row.iter().enumerate() {
                let twice = if dx == 0 { 1.0 } else { 2.0 };
                by_x[dx * step + dy] = twice * v as f64;
            }
        }
        Self { ny, step, by_x }
    }
}

pub struct Rfft2<T> {
    pub px: usize,
    pub py: usize,
    hw: usize,
    row: Plan<T>,
    col: Plan<T>,
    /// cos(2 pi m / px).
    cos_x: Vec<f64>,
    scratch: Mutex<Vec<Scratch<T>>>,
}

impl<T: Sample> Rfft2<T> {
    /// `finite`: all samples will be.
    pub fn new(px: usize, py: usize, finite: bool) -> Self {
        Self {
            px,
            py,
            hw: px / 2 + 1,
            row: Plan::new(px, finite),
            col: Plan::new(py, finite),
            cos_x: (0..px).map(|m| ae_l0::fft::root(m, px).re).collect(),
            scratch: Mutex::new(Vec::new()),
        }
    }

    pub fn scratch(&self) -> Lease<'_, T> {
        let home = &self.scratch;
        let s = home.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let s = s.unwrap_or_else(|| {
            let n = (self.row_len() * 2 * LANES).max(self.py * 2 * COLS);
            Scratch {
                buf: std::array::from_fn(|_| Buffer::zeroed(n)),
                rows: vec![0.0; ROWS * self.row_len().max(CHUNK)],
                chunks: Vec::new(),
                marks: Vec::new(),
                end: Vec::new(),
            }
        });
        Lease { home, s: Some(s) }
    }

    /// Room for `px` values and one vector that starts at the last of them.
    fn row_len(&self) -> usize {
        self.px.next_multiple_of(8) + 8
    }

    fn strips(&self) -> usize {
        self.hw.div_ceil(COLS)
    }

    /// Samples in the strips of `rows` rows.
    pub fn columns_len(&self, rows: usize) -> usize {
        self.strips() * rows * 2 * COLS
    }

    pub fn wanted(&self, rows: Vec<usize>) -> Wanted {
        let mut place = vec![NOWHERE as u32; self.py];
        for (p, &y) in rows.iter().enumerate() {
            place[y] = p as u32;
        }
        let keep = self.col.keep(&rows);
        Wanted { rows, place, keep }
    }

    /// Forward transform of a real padded plane.
    pub fn forward(&self, src: Padded, workers: usize) -> Spectrum<T> {
        assert!(src.pad_x + src.w <= self.px && src.pad_y + src.h <= self.py);
        assert_eq!(src.plane.len(), src.w * src.h);
        // The row batches write every row of every strip.
        let mut out = Buffer::EMPTY;
        let p = SyncPtr(out.room(self.columns_len(self.py)));
        par_for(
            self.py.div_ceil(ROWS),
            workers,
            || self.scratch(),
            |s, item| {
                for (i, row) in s.rows.chunks_exact_mut(self.row_len()).enumerate() {
                    let y = item * ROWS + i;
                    if y < self.py {
                        src.row(y, row);
                    } else {
                        row.fill(0.0);
                    }
                }
                self.forward_rows(item, p, s);
            },
        );
        par_for(
            self.strips(),
            workers,
            || self.scratch(),
            |s, strip| self.forward_cols(strip, p, s),
        );
        Spectrum(out)
    }

    fn forward_rows(&self, item: usize, out: SyncPtr<T>, s: &mut Scratch<T>) {
        dispatch!(T: forward_rows(self, item, out.0, s))
    }

    fn forward_cols(&self, strip: usize, p: SyncPtr<T>, s: &mut Scratch<T>) {
        dispatch!(T: forward_cols(self, strip, p.0, s))
    }

    /// Items of [`Self::filter_cols`].
    pub fn col_items(&self) -> usize {
        self.hw.div_ceil(2 * COLS)
    }

    /// Two strips of columns: makes the kernel's spectrum, multiplies every
    /// job's spectrum by it, transforms back along y and stores the wanted
    /// rows.
    pub fn filter_cols(&self, quad: &Quadrant, item: usize, jobs: &[Job<T>], s: &mut Scratch<T>) {
        assert!(2 * (quad.ny - 1) < self.py && 2 * (quad.by_x.len() / quad.step - 1) < self.px);
        dispatch!(T: filter_cols(self, quad, item, jobs, s))
    }

    /// Notes what `wants` asks of a row batch.
    fn marks(
        &self,
        s: &mut Scratch<T>,
        (rows, item): (usize, usize),
        (pad_x, w): (usize, usize),
        wants: impl Fn(usize, usize) -> bool,
    ) {
        let batch = item * ROWS..((item + 1) * ROWS).min(rows);
        s.chunks.clear();
        s.chunks
            .extend((0..w.div_ceil(CHUNK)).map(|i| batch.clone().any(|p| wants(p, i))));
        // The butterflies that a wanted pixel comes from.
        let ns = self.row.passes[self.row.passes.len() - 1].ns;
        s.marks.clear();
        s.marks.resize(ns, false);
        for i in (0..s.chunks.len()).filter(|&i| s.chunks[i]) {
            let from = pad_x + i * CHUNK;
            for x in from..(from + CHUNK.min(ns)).min(pad_x + w) {
                s.marks[x % ns] = true;
            }
        }
        s.end.clear();
        s.end
            .extend((0..ns as u32).filter(|&k| s.marks[k as usize]));
    }

    /// The real rows `ROWS * item ..` of the `rows` rows that
    /// [`Self::filter_cols`] left in `cols`: calls `sink(p, x, values)` for
    /// the pieces of row `p` that `wants(p, x / CHUNK)`, starting `x` pixels
    /// right of the padding `pad_x`; all of them cover `w` pixels (the last
    /// piece may be longer).
    pub fn inverse_rows(
        &self,
        cols: &[T],
        rows: usize,
        item: usize,
        (pad_x, w): (usize, usize),
        s: &mut Scratch<T>,
        wants: impl Fn(usize, usize) -> bool,
        sink: impl FnMut(usize, usize, &[f32]),
    ) {
        assert!(cols.len() >= self.columns_len(rows) && pad_x + w <= self.px);
        self.marks(s, (rows, item), (pad_x, w), &wants);
        let sink = Sink { wants, sink };
        dispatch!(T: inverse_rows<_>(self, cols, rows, item, (pad_x, w), s, sink))
    }
}

/// Takes the pieces of the rows that somebody wants.
trait Take {
    fn take(&mut self, p: usize, x: usize, values: &[f32]);
}

struct Sink<F, G> {
    wants: F,
    sink: G,
}

impl<F: Fn(usize, usize) -> bool, G: FnMut(usize, usize, &[f32])> Take for Sink<F, G> {
    fn take(&mut self, p: usize, x: usize, values: &[f32]) {
        if (self.wants)(p, x / CHUNK) {
            (self.sink)(p, x, values);
        }
    }
}

/// `s.rows` holds the batch's rows.
#[inline(always)]
unsafe fn forward_rows<V: Vector>(
    f: &Rfft2<V::T>,
    item: usize,
    out: *mut V::T,
    s: &mut Scratch<V::T>,
) {
    let (px, py, hw, len) = (f.px, f.py, f.hw, f.row_len());
    let [a, b, _] = &mut s.buf;
    let (a, b) = (a.as_mut_ptr(), b.as_mut_ptr());
    let zero = [V::splat(V::T::ZERO); 8];
    for x in (0..px).step_by(V::N) {
        for l in (0..LANES).step_by(V::N) {
            for part in 0..2 {
                let mut v = zero;
                for i in 0..V::N {
                    v[i] = V::read_f32(s.rows.as_ptr().add((2 * (l + i) + part) * len + x));
                }
                let v = V::transpose(v);
                for i in 0..V::N {
                    v[i].store(a.add((x + i) * 2 * LANES + part * LANES + l));
                }
            }
        }
    }
    let end = f.row.end(a, b);
    let (first, last) = (Mem::new(a, LANES), Mem::new(end, LANES));
    transform::<V, LANES>(&f.row, f.row.whole(), first, last, a, b);
    // Z = A + i B for two real rows a, b: A = (Z(k) + Z*(-k)) / 2 and
    // B = (Z(k) - Z*(-k)) / 2i.
    let half = V::splat(V::T::from_f64(0.5));
    for x in (0..hw).step_by(V::N) {
        let strip = out.add((x / COLS) * py * 2 * COLS + x % COLS);
        for l in (0..LANES).step_by(V::N) {
            let (mut ar, mut ai, mut br, mut bi) = (zero, zero, zero, zero);
            for i in 0..V::N {
                // The lanes past the last column hold any column.
                let kx = if x + i < hw { x + i } else { 0 };
                let m = if kx == 0 { 0 } else { px - kx };
                let z: C<V> = last.read(kx * 2 * LANES + l);
                let c: C<V> = last.read(m * 2 * LANES + l);
                ar[i] = z.re.add(c.re).mul(half);
                ai[i] = z.im.sub(c.im).mul(half);
                br[i] = z.im.add(c.im).mul(half);
                bi[i] = c.re.sub(z.re).mul(half);
            }
            let (ar, ai) = (V::transpose(ar), V::transpose(ai));
            let (br, bi) = (V::transpose(br), V::transpose(bi));
            for i in 0..V::N {
                let y = item * ROWS + 2 * (l + i);
                if y < py {
                    ar[i].store(strip.add(y * 2 * COLS));
                    ai[i].store(strip.add(y * 2 * COLS + COLS));
                }
                if y + 1 < py {
                    br[i].store(strip.add((y + 1) * 2 * COLS));
                    bi[i].store(strip.add((y + 1) * 2 * COLS + COLS));
                }
            }
        }
    }
    // The strips' columns past the last vector are transformed with the rest.
    for x in hw.next_multiple_of(V::N)..f.strips() * COLS {
        for y in item * ROWS..((item + 1) * ROWS).min(py) {
            let p = out.add(((x / COLS) * py + y) * 2 * COLS + x % COLS);
            *p = V::T::ZERO;
            *p.add(COLS) = V::T::ZERO;
        }
    }
}

#[inline(always)]
unsafe fn forward_cols<V: Vector>(
    f: &Rfft2<V::T>,
    strip: usize,
    p: *mut V::T,
    s: &mut Scratch<V::T>,
) {
    let len = f.py * 2 * COLS;
    let p = p.add(strip * len);
    let [a, b, _] = &mut s.buf;
    let (a, b) = (a.as_mut_ptr(), b.as_mut_ptr());
    let mut first = p;
    if f.col.passes.len() == 1 {
        std::ptr::copy_nonoverlapping(p, a, len);
        first = a;
    }
    let (first, last) = (Mem::new(first, COLS), Mem::new(p, COLS));
    transform::<V, COLS>(&f.col, f.col.whole(), first, last, a, b);
}

#[inline(always)]
unsafe fn filter_cols<V: Vector>(
    f: &Rfft2<V::T>,
    quad: &Quadrant,
    item: usize,
    jobs: &[Job<V::T>],
    s: &mut Scratch<V::T>,
) {
    let (px, py) = (f.px, f.py);
    let [a, b, c] = &mut s.buf;
    let (a, b, c) = (a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr());
    std::slice::from_raw_parts_mut(a, py * 2 * COLS).fill(V::T::ZERO);
    // Along x: sum_dx k(dx, dy) cos(2 pi kx dx / px), all dy at once. The
    // second strip is the imaginary part.
    for lane in 0..2 * COLS {
        let kx = item * 2 * COLS + lane;
        if kx >= f.hw {
            break;
        }
        let mut dy = 0;
        while dy < quad.ny {
            // Four vectors at a time.
            let n = (quad.step - dy).min(4 * V::Wide::N) / V::Wide::N;
            let q = quad.by_x.as_ptr().add(dy);
            let mut acc = [V::Wide::splat(0.0); 4];
            for i in 0..n {
                acc[i] = V::Wide::load(q.add(i * V::Wide::N));
            }
            let mut m = 0;
            for dx in 1..quad.by_x.len() / quad.step {
                m += kx;
                if m >= px {
                    m -= px;
                }
                let cos = V::Wide::splat(*f.cos_x.as_ptr().add(m));
                let q = q.add(dx * quad.step);
                for i in 0..n {
                    acc[i] = acc[i].add(V::Wide::load(q.add(i * V::Wide::N)).mul(cos));
                }
            }
            let mut sums = [0.0f64; 16];
            for i in 0..n {
                acc[i].store(sums.as_mut_ptr().add(i * V::Wide::N));
            }
            for i in 0..(n * V::Wide::N).min(quad.ny - dy) {
                let v = V::T::from_f64(sums[i]);
                *a.add((dy + i) * 2 * COLS + lane) = v;
                if dy + i > 0 {
                    *a.add((py - dy - i) * 2 * COLS + lane) = v;
                }
            }
            dy += 4 * V::Wide::N;
        }
    }
    let end = f.col.end(a, b);
    let (first, last) = (Mem::new(a, COLS), Mem::new(end, COLS));
    transform::<V, COLS>(&f.col, f.col.whole(), first, last, a, b);
    let free = if end == a { b } else { a };
    for half in 0..2 {
        let strip = 2 * item + half;
        if strip >= f.strips() {
            break;
        }
        for job in jobs {
            let z = job.spectrum.0.as_ptr().add(strip * py * 2 * COLS);
            let t = job.out.0.add(strip * job.wanted.rows.len() * 2 * COLS);
            let first = Times {
                z: Mem::new(z.cast_mut(), COLS).swapped(),
                k: end.add(half * COLS),
            };
            let last = Compact {
                z: Mem::new(t, COLS).swapped(),
                place: job.wanted.place.as_ptr(),
            };
            let keep = &job.wanted.keep;
            let end = &keep[keep.len() - 1];
            transform::<V, COLS>(&f.col, (keep, end), first, last, free, c);
        }
    }
}

#[inline(always)]
unsafe fn inverse_rows<V: Vector, X: Take>(
    f: &Rfft2<V::T>,
    cols: &[V::T],
    rows: usize,
    item: usize,
    (pad_x, w): (usize, usize),
    s: &mut Scratch<V::T>,
    mut sink: X,
) {
    let (px, hw) = (f.px, f.hw);
    let [a, b, _] = &mut s.buf;
    let (a, b) = (a.as_mut_ptr(), b.as_mut_ptr());
    let zero = [V::splat(V::T::ZERO); 8];
    let none = [V::T::ZERO; 2 * COLS];
    let p0 = item * ROWS;
    let first = Mem::new(a, LANES).swapped();
    for x in (0..hw).step_by(V::N) {
        let strip = cols.as_ptr().add((x / COLS) * rows * 2 * COLS);
        for l in (0..LANES).step_by(V::N) {
            let (mut ar, mut ai, mut br, mut bi) = (zero, zero, zero, zero);
            for i in 0..V::N {
                let p = p0 + 2 * (l + i);
                let even = if p < rows {
                    strip.add(p * 2 * COLS)
                } else {
                    none.as_ptr()
                };
                let odd = if p + 1 < rows {
                    strip.add((p + 1) * 2 * COLS)
                } else {
                    none.as_ptr()
                };
                ar[i] = V::load(even.add(x % COLS));
                ai[i] = V::load(even.add(x % COLS + COLS));
                br[i] = V::load(odd.add(x % COLS));
                bi[i] = V::load(odd.add(x % COLS + COLS));
            }
            let (ar, ai) = (V::transpose(ar), V::transpose(ai));
            let (br, bi) = (V::transpose(br), V::transpose(bi));
            for i in 0..V::N {
                let kx = x + i;
                if kx >= hw {
                    break;
                }
                // Z = A + i B, and the same of the conjugates at -kx.
                let z = C {
                    re: ar[i].sub(bi[i]),
                    im: ai[i].add(br[i]),
                };
                first.write(kx * 2 * LANES + l, z);
                if kx > 0 && px - kx >= hw {
                    let z = C {
                        re: ar[i].add(bi[i]),
                        im: br[i].sub(ai[i]),
                    };
                    first.write((px - kx) * 2 * LANES + l, z);
                }
            }
        }
    }
    let end = f.row.end(a, b);
    let last = Mem::new(end, LANES);
    let keep = (&f.row.all, &s.end[..]);
    transform::<V, LANES>(&f.row, keep, Mem::new(a, LANES), last, a, b);
    let norm = V::splat(V::T::from_f64(1.0 / (px as f64 * f.py as f64)));
    for x0 in (0..w).step_by(CHUNK).filter(|x| s.chunks[x / CHUNK]) {
        let len = CHUNK.min(w - x0).next_multiple_of(V::N);
        for x in (0..len).step_by(V::N) {
            for l in (0..LANES).step_by(V::N) {
                for part in 0..2 {
                    // The real part, the even rows, is the second one here.
                    let from = end.add((1 - part) * LANES + l);
                    let mut v = zero;
                    for i in 0..V::N {
                        v[i] = V::load(from.add((pad_x + x0 + x + i) * 2 * LANES)).mul(norm);
                    }
                    let v = V::transpose(v);
                    for i in 0..V::N {
                        let row = s.rows.as_mut_ptr().add((2 * (l + i) + part) * CHUNK);
                        v[i].write_f32(row.add(x));
                    }
                }
            }
        }
        for i in 0..ROWS.min(rows - p0) {
            sink.take(p0 + i, x0, &s.rows[i * CHUNK..i * CHUNK + len]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn forward_rows<T: Sample>(
        f: &Rfft2<T>,
        item: usize,
        out: *mut T,
        s: &mut Scratch<T>,
    ) {
        super::forward_rows::<T::Avx>(f, item, out, s)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn forward_cols<T: Sample>(
        f: &Rfft2<T>,
        strip: usize,
        p: *mut T,
        s: &mut Scratch<T>,
    ) {
        super::forward_cols::<T::Avx>(f, strip, p, s)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_cols<T: Sample>(
        f: &Rfft2<T>,
        quad: &Quadrant,
        item: usize,
        jobs: &[Job<T>],
        s: &mut Scratch<T>,
    ) {
        super::filter_cols::<T::Avx>(f, quad, item, jobs, s)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn inverse_rows<T: Sample, X: Take>(
        f: &Rfft2<T>,
        cols: &[T],
        rows: usize,
        item: usize,
        window: (usize, usize),
        s: &mut Scratch<T>,
        sink: X,
    ) {
        super::inverse_rows::<T::Avx, X>(f, cols, rows, item, window, s, sink)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Forward + kernel multiply + inverse equals the direct circular
    /// convolution with an even kernel, on odd and even sizes and on lengths
    /// with every radix; plain and AVX2 vectors give the same bits.
    #[test]
    fn real_2d_convolution_matches_direct() {
        convolution::<f32>(2e-5);
        convolution::<f64>(1e-6);
    }

    /// Filters `rows` of the plane with the vectors `V`.
    fn filter<V: Vector>(
        f: &Rfft2<V::T>,
        src: Padded,
        quad: &Quadrant,
        rows: &[usize],
    ) -> Vec<f32> {
        let mut s = f.scratch();
        let wanted = f.wanted(rows.to_vec());
        let mut spectrum = Buffer::zeroed(f.columns_len(f.py));
        let mut cols = vec![V::T::ZERO; f.columns_len(rows.len())];
        let mut out = vec![0.0; rows.len() * src.w];
        // SAFETY: the callers check the CPU.
        unsafe {
            for item in 0..f.py.div_ceil(ROWS) {
                let len = f.row_len();
                for (i, row) in s.rows.chunks_exact_mut(len).enumerate() {
                    match item * ROWS + i {
                        y if y < f.py => src.row(y, row),
                        _ => row.fill(0.0),
                    }
                }
                forward_rows::<V>(f, item, spectrum.as_mut_ptr(), &mut s);
            }
            for strip in 0..f.strips() {
                forward_cols::<V>(f, strip, spectrum.as_mut_ptr(), &mut s);
            }
            let spectrum = Spectrum(spectrum);
            let job = Job {
                spectrum: &spectrum,
                wanted: &wanted,
                out: SyncPtr::new(&mut cols),
            };
            for item in 0..f.col_items() {
                filter_cols::<V>(f, quad, item, std::slice::from_ref(&job), &mut s);
            }
            for item in 0..rows.len().div_ceil(ROWS) {
                let window = (src.pad_x, src.w);
                // Every other chunk is not asked for.
                let wants = |p: usize, chunk: usize| (p / ROWS + chunk) % 2 == 0;
                let sink = |p: usize, x: usize, v: &[f32]| {
                    let n = v.len().min(src.w - x);
                    out[p * src.w + x..][..n].copy_from_slice(&v[..n]);
                };
                f.marks(&mut s, (rows.len(), item), window, wants);
                let sink = Sink { wants, sink };
                inverse_rows::<V, _>(f, &cols, rows.len(), item, window, &mut s, sink);
            }
        }
        out
    }

    fn convolution<T: Sample>(eps: f64) {
        for &(px, py) in &[
            (20usize, 15usize),
            (16, 9),
            (45, 32),
            (12, 25),
            (7 + 1, 5),
            (100, 36),
            (300, 40),
            (5, 60),
        ] {
            let (irx, iry) = (3usize.min((px - 1) / 2), 2usize);
            let (w, h) = (px - 1, py - 2);
            let plane: Vec<f32> = (0..w * h)
                .map(|i| ((i * 37 + (i / w) * 11) % 17) as f32 / 17.0)
                .collect();
            let quad: Vec<Vec<f32>> = (0..=iry)
                .map(|dy| {
                    (0..=irx)
                        .map(|dx| 1.0 / (1.0 + (dx * dx + 2 * dy * dy) as f32))
                        .collect()
                })
                .collect();
            for repeat in [false, true] {
                let src = Padded {
                    plane: &plane,
                    w,
                    h,
                    pad_x: 1,
                    pad_y: 1,
                    repeat,
                };
                let frame: Vec<Vec<f32>> = (0..py)
                    .map(|y| {
                        let mut row = vec![0.0; px];
                        src.row(y, &mut row);
                        row
                    })
                    .collect();
                let rows: Vec<usize> = (0..py).filter(|y| y % 3 != 1).collect();
                let q = Quadrant::new(&quad);
                let mut results = Vec::new();
                for finite in [false, true] {
                    let f = Rfft2::<T>::new(px, py, finite);
                    results.push(filter::<T::Plain>(&f, src, &q, &rows));
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 is present.
                        #[target_feature(enable = "avx2")]
                        unsafe fn fast<T: Sample>(
                            f: &Rfft2<T>,
                            src: Padded,
                            q: &Quadrant,
                            rows: &[usize],
                        ) -> Vec<f32> {
                            filter::<T::Avx>(f, src, q, rows)
                        }
                        results.push(unsafe { fast(&f, src, &q, &rows) });
                    }
                }
                // Signs of zeros aside.
                assert!(results.iter().all(|r| *r == results[0]), "{px}x{py}");
                for (p, &y) in rows.iter().enumerate() {
                    for x in (0..w).filter(|x| (p / ROWS + x / CHUNK) % 2 == 0) {
                        let mut acc = 0.0f64;
                        for dy in -(iry as i32)..=iry as i32 {
                            for dx in -(irx as i32)..=irx as i32 {
                                let k =
                                    quad[dy.unsigned_abs() as usize][dx.unsigned_abs() as usize];
                                let sx = (x as i32 + 1 - dx).rem_euclid(px as i32) as usize;
                                let sy = (y as i32 - dy).rem_euclid(py as i32) as usize;
                                acc += k as f64 * frame[sy][sx] as f64;
                            }
                        }
                        let got = results[0][p * w + x] as f64;
                        assert!(
                            (got - acc).abs() < eps * acc.abs().max(1.0),
                            "{px}x{py} ({x},{y}): {got} vs {acc}"
                        );
                    }
                }
            }
        }
    }
}
