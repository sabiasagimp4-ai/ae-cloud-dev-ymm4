//! Four f64 at once, written once for AVX2 and for every other processor.
//!
//! A kernel implements [`Kernel`] for any [`Lane`]; [`run`] picks the lanes.
//! Each lane does the scalar IEEE operations in the written order (never
//! fused), so the results have the same bits everywhere. Everything here and
//! in the kernels is `#[inline(always)]`: a call left over would run without
//! AVX2.

use std::ops::{Add, Div, Mul, Sub};

/// Four f64.
pub trait Lane:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    fn splat(v: f64) -> Self;
    /// # Safety
    /// `p` must be readable for four values.
    unsafe fn load(p: *const f64) -> Self;
    /// `[a[0], a[1], b[0], b[1]]`.
    /// # Safety
    /// Both must be readable for two values.
    unsafe fn load_pairs(a: *const f64, b: *const f64) -> Self;
    /// # Safety
    /// `p` must be writable for four values.
    unsafe fn store(self, p: *mut f64);
    fn from_f32(v: [f32; 4]) -> Self;
    fn to_f32(self) -> [f32; 4];
    fn sqrt(self) -> Self;
    fn floor(self) -> Self;
    /// `self > o ? self : o` (`o` where either is NaN).
    fn max(self, o: Self) -> Self;
    /// `self < o ? self : o` (`o` where either is NaN).
    fn min(self, o: Self) -> Self;
    /// All bits set where `self > o`, else none.
    fn gt(self, o: Self) -> Self;
    /// `self` where `mask` is set, else 0.
    fn only(self, mask: Self) -> Self;
    /// A mask set where this one or `o` is.
    fn any_of(self, o: Self) -> Self;
    /// `self` where `mask` is set, else `o`.
    fn or(self, mask: Self, o: Self) -> Self;
    /// Whether any lane of a mask is set.
    fn any(self) -> bool;
    /// The sign of every lane, the first in bit 0.
    fn signs(self) -> u32;
    /// `[a0, b0, a2, b2]` and `[a1, b1, a3, b3]`.
    fn unzip(self, o: Self) -> (Self, Self);
    /// `[a0, a1, b0, b1]` and `[a2, a3, b2, b3]`.
    fn halves(self, o: Self) -> (Self, Self);
    /// The bits of each lane (positive numbers) divided by 3, plus `add`.
    fn third_of_bits(self, add: u64) -> Self;
}

/// Four rows as four columns.
#[inline(always)]
pub fn transpose<L: Lane>([a, b, c, d]: [L; 4]) -> [L; 4] {
    let (ab0, ab1) = a.unzip(b);
    let (cd0, cd1) = c.unzip(d);
    let (x0, x2) = ab0.halves(cd0);
    let (x1, x3) = ab1.halves(cd1);
    [x0, x1, x2, x3]
}

/// `base^exp` like [`crate::kuwahara::powi`].
#[inline(always)]
pub fn powi<L: Lane>(mut base: L, mut exp: u32) -> L {
    let mut acc = L::splat(1.0);
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc * base;
        }
        base = base * base;
        exp >>= 1;
    }
    acc
}

/// A loop over [`Lane`]s.
pub trait Kernel {
    type Out;
    /// Must be `#[inline(always)]`.
    fn run<L: Lane>(self) -> Self::Out;
}

/// Runs a kernel with the widest lanes of this processor.
#[inline]
pub fn run<K: Kernel>(kernel: K) -> K::Out {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<K: Kernel>(kernel: K) -> K::Out {
            kernel.run::<x86::Avx>()
        }
        // SAFETY: AVX2 is present.
        return unsafe { avx2(kernel) };
    }
    kernel.run::<Plain>()
}

/// Lanes for processors without AVX2.
#[derive(Clone, Copy)]
pub struct Plain(pub [f64; 4]);

const ON: f64 = f64::from_bits(u64::MAX);

impl Plain {
    #[inline(always)]
    fn zip(self, o: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], o.0[i])))
    }
}

macro_rules! plain_op {
    ($($op:ident $f:ident)*) => {$(
        impl $op for Plain {
            type Output = Self;
            #[inline(always)]
            fn $f(self, o: Self) -> Self {
                self.zip(o, |a, b| a.$f(b))
            }
        }
    )*};
}
plain_op!(Add add Sub sub Mul mul Div div);

impl Lane for Plain {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self([v; 4])
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> Self {
        // SAFETY: the caller's.
        Self(unsafe { p.cast::<[f64; 4]>().read_unaligned() })
    }
    #[inline(always)]
    unsafe fn load_pairs(a: *const f64, b: *const f64) -> Self {
        // SAFETY: the caller's.
        unsafe { Self([*a, *a.add(1), *b, *b.add(1)]) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f64) {
        // SAFETY: the caller's.
        unsafe { p.cast::<[f64; 4]>().write_unaligned(self.0) }
    }
    #[inline(always)]
    fn from_f32(v: [f32; 4]) -> Self {
        Self(std::array::from_fn(|i| v[i] as f64))
    }
    #[inline(always)]
    fn to_f32(self) -> [f32; 4] {
        std::array::from_fn(|i| self.0[i] as f32)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        self.zip(self, |a, _| a.sqrt())
    }
    #[inline(always)]
    fn floor(self) -> Self {
        self.zip(self, |a, _| a.floor())
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        self.zip(o, |a, b| if a > b { a } else { b })
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        self.zip(o, |a, b| if a < b { a } else { b })
    }
    #[inline(always)]
    fn gt(self, o: Self) -> Self {
        self.zip(o, |a, b| if a > b { ON } else { 0.0 })
    }
    #[inline(always)]
    fn only(self, mask: Self) -> Self {
        self.zip(mask, |a, m| if m.to_bits() != 0 { a } else { 0.0 })
    }
    #[inline(always)]
    fn any_of(self, o: Self) -> Self {
        self.zip(o, |a, b| f64::from_bits(a.to_bits() | b.to_bits()))
    }
    #[inline(always)]
    fn or(self, mask: Self, o: Self) -> Self {
        Self(std::array::from_fn(|i| {
            if mask.0[i].to_bits() != 0 {
                self.0[i]
            } else {
                o.0[i]
            }
        }))
    }
    #[inline(always)]
    fn any(self) -> bool {
        self.0.iter().any(|m| m.to_bits() != 0)
    }
    #[inline(always)]
    fn signs(self) -> u32 {
        let [a, b, c, d] = self.0;
        let bit = |v: f64, i: u32| u32::from(v.is_sign_negative()) << i;
        bit(a, 0) | bit(b, 1) | bit(c, 2) | bit(d, 3)
    }
    #[inline(always)]
    fn unzip(self, o: Self) -> (Self, Self) {
        let ([a, b, c, d], [e, f, g, h]) = (self.0, o.0);
        (Self([a, e, c, g]), Self([b, f, d, h]))
    }
    #[inline(always)]
    fn halves(self, o: Self) -> (Self, Self) {
        let ([a, b, c, d], [e, f, g, h]) = (self.0, o.0);
        (Self([a, b, e, f]), Self([c, d, g, h]))
    }
    #[inline(always)]
    fn third_of_bits(self, add: u64) -> Self {
        self.zip(self, |a, _| f64::from_bits(a.to_bits() / 3 + add))
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    // SAFETY of the intrinsics below: `run` makes these lanes with AVX2
    // present only, and the type is not reachable from outside.

    #[derive(Clone, Copy)]
    pub struct Avx(__m256d);

    macro_rules! avx_op {
        ($($op:ident $f:ident $i:ident)*) => {$(
            impl $op for Avx {
                type Output = Self;
                #[inline(always)]
                fn $f(self, o: Self) -> Self {
                    // SAFETY: see above.
                    Self(unsafe { $i(self.0, o.0) })
                }
            }
        )*};
    }
    avx_op!(Add add _mm256_add_pd Sub sub _mm256_sub_pd Mul mul _mm256_mul_pd Div div _mm256_div_pd);

    #[allow(clippy::undocumented_unsafe_blocks)] // see above
    impl Lane for Avx {
        #[inline(always)]
        fn splat(v: f64) -> Self {
            Self(unsafe { _mm256_set1_pd(v) })
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> Self {
            Self(unsafe { _mm256_loadu_pd(p) })
        }
        #[inline(always)]
        unsafe fn load_pairs(a: *const f64, b: *const f64) -> Self {
            Self(unsafe {
                let a = _mm256_castpd128_pd256(_mm_loadu_pd(a));
                _mm256_insertf128_pd::<1>(a, _mm_loadu_pd(b))
            })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64) {
            unsafe { _mm256_storeu_pd(p, self.0) }
        }
        #[inline(always)]
        fn from_f32(v: [f32; 4]) -> Self {
            Self(unsafe { _mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr())) })
        }
        #[inline(always)]
        fn to_f32(self) -> [f32; 4] {
            let mut o = [0.0; 4];
            unsafe { _mm_storeu_ps(o.as_mut_ptr(), _mm256_cvtpd_ps(self.0)) };
            o
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            Self(unsafe { _mm256_sqrt_pd(self.0) })
        }
        #[inline(always)]
        fn floor(self) -> Self {
            Self(unsafe { _mm256_floor_pd(self.0) })
        }
        #[inline(always)]
        fn max(self, o: Self) -> Self {
            Self(unsafe { _mm256_max_pd(self.0, o.0) })
        }
        #[inline(always)]
        fn min(self, o: Self) -> Self {
            Self(unsafe { _mm256_min_pd(self.0, o.0) })
        }
        #[inline(always)]
        fn gt(self, o: Self) -> Self {
            Self(unsafe { _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, o.0) })
        }
        #[inline(always)]
        fn only(self, mask: Self) -> Self {
            Self(unsafe { _mm256_and_pd(self.0, mask.0) })
        }
        #[inline(always)]
        fn any_of(self, o: Self) -> Self {
            Self(unsafe { _mm256_or_pd(self.0, o.0) })
        }
        #[inline(always)]
        fn or(self, mask: Self, o: Self) -> Self {
            Self(unsafe { _mm256_blendv_pd(o.0, self.0, mask.0) })
        }
        #[inline(always)]
        fn any(self) -> bool {
            unsafe { _mm256_movemask_pd(self.0) != 0 }
        }
        #[inline(always)]
        fn signs(self) -> u32 {
            unsafe { _mm256_movemask_pd(self.0) as u32 }
        }
        #[inline(always)]
        fn unzip(self, o: Self) -> (Self, Self) {
            unsafe {
                (
                    Self(_mm256_unpacklo_pd(self.0, o.0)),
                    Self(_mm256_unpackhi_pd(self.0, o.0)),
                )
            }
        }
        #[inline(always)]
        fn halves(self, o: Self) -> (Self, Self) {
            unsafe {
                (
                    Self(_mm256_permute2f128_pd::<0x20>(self.0, o.0)),
                    Self(_mm256_permute2f128_pd::<0x31>(self.0, o.0)),
                )
            }
        }
        #[inline(always)]
        fn third_of_bits(self, add: u64) -> Self {
            // Long division: the high half, then its remainder with the low
            // half in two steps of 16 bits; each fits into 32 bits.
            unsafe {
                let x = _mm256_castpd_si256(self.0);
                let by3 = _mm256_set1_epi64x(0xAAAA_AAAB);
                let part = _mm256_set1_epi64x(0xffff);
                let hi = _mm256_srli_epi64::<32>(x);
                let q2 = _mm256_srli_epi64::<33>(_mm256_mul_epu32(hi, by3));
                let t = _mm256_add_epi64(q2, _mm256_slli_epi64::<1>(q2));
                let r = _mm256_slli_epi64::<16>(_mm256_sub_epi64(hi, t));
                let mid = _mm256_or_si256(r, _mm256_and_si256(_mm256_srli_epi64::<16>(x), part));
                let q1 = _mm256_srli_epi64::<33>(_mm256_mul_epu32(mid, by3));
                let t = _mm256_add_epi64(q1, _mm256_slli_epi64::<1>(q1));
                let r = _mm256_slli_epi64::<16>(_mm256_sub_epi64(mid, t));
                let low = _mm256_or_si256(r, _mm256_and_si256(x, part));
                let q0 = _mm256_srli_epi64::<33>(_mm256_mul_epu32(low, by3));
                let q = _mm256_or_si256(_mm256_slli_epi64::<32>(q2), _mm256_slli_epi64::<16>(q1));
                let q = _mm256_or_si256(q, q0);
                let q = _mm256_add_epi64(q, _mm256_set1_epi64x(add as i64));
                Self(_mm256_castsi256_pd(q))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every operation of the lanes in use against [`Plain`].
    #[test]
    fn lanes_agree() {
        struct Ops([f64; 4], [f64; 4]);
        impl Kernel for Ops {
            type Out = Vec<u64>;
            #[inline(always)]
            fn run<L: Lane>(self) -> Vec<u64> {
                // SAFETY: four values each.
                let (a, b) = unsafe { (L::load(self.0.as_ptr()), L::load(self.1.as_ptr())) };
                // SAFETY: four values each.
                let pairs = unsafe { L::load_pairs(self.0.as_ptr().add(1), self.1.as_ptr()) };
                let (u, v) = a.unzip(b);
                let [t0, t1, t2, t3] = transpose([a, b, a, b]);
                let m = a.gt(b);
                let one = L::splat(1.0);
                let mut out = vec![u64::from(m.any())];
                for r in [
                    a + b,
                    a - b,
                    a * b,
                    a / b,
                    a.max(b),
                    a.min(b),
                    a.only(m),
                    a.or(m, b),
                    a.or(m.any_of(b.gt(a)), one),
                    u,
                    v,
                    pairs,
                    t0,
                    t1,
                    t2,
                    t3,
                    (a * a + one).sqrt(),
                    (a * L::splat(10.0)).floor(),
                    (a * a + one).third_of_bits(0x2A9F_7893_782D_A1CE),
                    L::from_f32(a.to_f32()),
                ] {
                    let mut o = [0.0f64; 4];
                    // SAFETY: four values.
                    unsafe { r.store(o.as_mut_ptr()) };
                    out.extend(o.map(|v| if v.is_nan() { 1 } else { v.to_bits() }));
                }
                out
            }
        }
        let v = [0.3, -0.0, 7.5e9, f64::NAN, 0.0, -1.0, 3.0e-9, 0.3];
        for i in 0..8 {
            for j in 0..8 {
                let a = std::array::from_fn(|k| v[(i + k) % 8]);
                let b = std::array::from_fn(|k| v[(j + 3 * k) % 8]);
                assert_eq!(run(Ops(a, b)), Ops(a, b).run::<Plain>());
            }
        }
    }
}
