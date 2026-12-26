//! Four values at once with AVX2: the same operations in the same order as
//! the scalar functions, so every lane has exactly the scalar result's bits.
//!
//! Rare inputs (negative, subnormal, infinite, NaN, overflowing) send all
//! four lanes through the scalar function. The slice functions work on every
//! CPU; the `__m256d` ones need AVX2.

use crate::elementary as scalar;

/// Whether the functions on vectors may be called.
#[inline]
pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `x[i] = pow(x[i], y)`.
pub fn pow_slice(x: &mut [f64], y: f64) {
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: AVX2 is present.
        return unsafe { avx2::map(x, |v| avx2::pow(v, y), |v| scalar::pow(v, y)) };
    }
    x.iter_mut().for_each(|v| *v = scalar::pow(*v, y));
}

/// `x[i] = exp(x[i])`.
pub fn exp_slice(x: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: AVX2 is present.
        return unsafe { avx2::map(x, |v| avx2::exp(v), scalar::exp) };
    }
    x.iter_mut().for_each(|v| *v = scalar::exp(*v));
}

/// `x[i] = ln(x[i])`.
pub fn ln_slice(x: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: AVX2 is present.
        return unsafe { avx2::map(x, |v| avx2::ln(v), scalar::ln) };
    }
    x.iter_mut().for_each(|v| *v = scalar::ln(*v));
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;
    use crate::elementary::{
        ATAN_C, EXPM1_C, EXP_N, EXP_T, LN1P_C, LN2_HI, LN2_LO, LN_INVC, LN_K0, LN_LOGC, LN_N,
        LOG2_E,
    };
    use std::arch::x86_64::*;

    const MAGIC: f64 = 6_755_399_441_055_744.0;

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn map(x: &mut [f64], four: impl Fn(__m256d) -> __m256d, one: impl Fn(f64) -> f64) {
        let mut chunks = x.chunks_exact_mut(4);
        for c in &mut chunks {
            // SAFETY: four values.
            unsafe { _mm256_storeu_pd(c.as_mut_ptr(), four(_mm256_loadu_pd(c.as_ptr()))) };
        }
        for v in chunks.into_remainder() {
            *v = one(*v);
        }
    }

    /// Every lane through a scalar function.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn lanes(x: __m256d, f: impl Fn(f64) -> f64) -> __m256d {
        let mut a = [0.0f64; 4];
        // SAFETY: four values each.
        unsafe {
            _mm256_storeu_pd(a.as_mut_ptr(), x);
            a = a.map(f);
            _mm256_loadu_pd(a.as_ptr())
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn horner<const N: usize>(c: &[f64; N], x: __m256d) -> __m256d {
        let mut p = _mm256_set1_pd(c[N - 1]);
        for &k in c[..N - 1].iter().rev() {
            p = _mm256_add_pd(_mm256_set1_pd(k), _mm256_mul_pd(x, p));
        }
        p
    }

    /// Whether every lane satisfies `lo <= x <= hi` (false for NaN).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn all_within(x: __m256d, lo: f64, hi: f64) -> bool {
        let ok = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GE_OQ>(x, _mm256_set1_pd(lo)),
            _mm256_cmp_pd::<_CMP_LE_OQ>(x, _mm256_set1_pd(hi)),
        );
        _mm256_movemask_pd(ok) == 15
    }

    /// [`scalar::ln`] of positive, normal, finite lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn ln_normal(x: __m256d) -> __m256d {
        let set = |v: f64| _mm256_set1_pd(v);
        let bits = _mm256_castpd_si256(x);
        // The biased exponent as a double: the low bits of 2^52.
        let two52 = set(4_503_599_627_370_496.0);
        let e = _mm256_or_si256(_mm256_srli_epi64::<52>(bits), _mm256_castpd_si256(two52));
        let e = _mm256_sub_pd(
            _mm256_castsi256_pd(e),
            set(4_503_599_627_370_496.0 + 1023.0),
        );
        let mantissa = _mm256_and_si256(bits, _mm256_set1_epi64x((1i64 << 52) - 1));
        let m = _mm256_castsi256_pd(_mm256_or_si256(mantissa, _mm256_set1_epi64x(1023i64 << 52)));
        let high = _mm256_cmp_pd::<_CMP_GT_OQ>(m, set(std::f64::consts::SQRT_2));
        let m = _mm256_blendv_pd(m, _mm256_mul_pd(m, set(0.5)), high);
        let ef = _mm256_add_pd(e, _mm256_and_pd(high, set(1.0)));
        let sum = _mm256_add_pd(_mm256_mul_pd(m, set(128.0)), set(MAGIC));
        let k = _mm256_sub_pd(sum, set(MAGIC));
        let i = _mm256_sub_epi64(
            _mm256_castpd_si256(sum),
            _mm256_set1_epi64x(MAGIC.to_bits() as i64 + LN_K0 as i64),
        );
        const { assert!(LN_K0 == 90 && LN_N == 93) };
        // SAFETY: 128 m is in [90.5, 181.02], so 0 <= i < LN_N.
        let (invc, logc) = unsafe {
            (
                _mm256_i64gather_pd::<8>(LN_INVC.as_ptr(), i),
                _mm256_i64gather_pd::<8>(LN_LOGC.as_ptr(), i),
            )
        };
        let r = _mm256_mul_pd(_mm256_sub_pd(m, _mm256_mul_pd(k, set(1.0 / 128.0))), invc);
        let p = _mm256_mul_pd(r, horner(&LN1P_C, r));
        _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(ef, set(LN2_HI)), logc),
            _mm256_add_pd(p, _mm256_mul_pd(ef, set(LN2_LO))),
        )
    }

    /// [`scalar::ln`] of every lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn ln(x: __m256d) -> __m256d {
        if !all_within(x, f64::MIN_POSITIVE, f64::MAX) {
            return lanes(x, scalar::ln);
        }
        ln_normal(x)
    }

    /// [`scalar::exp`] of every lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn exp(y: __m256d) -> __m256d {
        if !all_within(y, -708.0, 709.0) {
            return lanes(y, scalar::exp);
        }
        let set = |v: f64| _mm256_set1_pd(v);
        let sum = _mm256_add_pd(_mm256_mul_pd(y, set(EXP_N as f64 * LOG2_E)), set(MAGIC));
        let k = _mm256_sub_pd(sum, set(MAGIC));
        let ki = _mm256_sub_epi64(
            _mm256_castpd_si256(sum),
            _mm256_set1_epi64x(MAGIC.to_bits() as i64),
        );
        let r = _mm256_sub_pd(
            _mm256_sub_pd(y, _mm256_mul_pd(k, set(LN2_HI / EXP_N as f64))),
            _mm256_mul_pd(k, set(LN2_LO / EXP_N as f64)),
        );
        let j = _mm256_and_si256(ki, _mm256_set1_epi64x(EXP_N as i64 - 1));
        // SAFETY: 0 <= j < EXP_N.
        let t = unsafe { _mm256_i64gather_pd::<8>(EXP_T.as_ptr(), j) };
        let v = _mm256_add_pd(t, _mm256_mul_pd(t, _mm256_mul_pd(r, horner(&EXPM1_C, r))));
        // 2^(ki >> 7): ki + (1023 << 7) is positive, its bits 7.. are the
        // biased exponent.
        let biased = _mm256_add_epi64(ki, _mm256_set1_epi64x(1023 << 7));
        let pow2 = _mm256_slli_epi64::<52>(_mm256_srli_epi64::<7>(biased));
        _mm256_mul_pd(v, _mm256_castsi256_pd(pow2))
    }

    /// [`scalar::pow`] of every lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn pow(x: __m256d, y: f64) -> __m256d {
        if y == 0.0 {
            return _mm256_set1_pd(1.0);
        }
        if y == 1.0 {
            // `pow(-0, 1)` is 0.
            return _mm256_add_pd(x, _mm256_setzero_pd());
        }
        let zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(x, _mm256_setzero_pd());
        // Zeros (black pixels) are common: they compute 1^y meanwhile.
        let base = _mm256_blendv_pd(x, _mm256_set1_pd(1.0), zero);
        if !all_within(base, f64::MIN_POSITIVE, f64::MAX) {
            return lanes(x, |v| scalar::pow(v, y));
        }
        let v = exp(_mm256_mul_pd(_mm256_set1_pd(y), ln_normal(base)));
        let at_zero = if y > 0.0 { 0.0 } else { f64::INFINITY };
        _mm256_blendv_pd(v, _mm256_set1_pd(at_zero), zero)
    }

    /// What `sin_cos` and `sin_cos_precise` do after computing the reduced
    /// sine and cosine of quadrant `k`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn quadrant(k: __m256d, s: __m256d, c: __m256d) -> (__m256d, __m256d) {
        let q = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(k));
        let odd = _mm256_castsi256_pd(_mm256_slli_epi64::<63>(q));
        let (a, b) = (_mm256_blendv_pd(s, c, odd), _mm256_blendv_pd(c, s, odd));
        let sign = _mm256_castpd_si256(_mm256_set1_pd(-0.0));
        // Bit 1 of q, and bit 1 of q + 1, as sign bits.
        let sa = _mm256_and_si256(_mm256_slli_epi64::<62>(q), sign);
        let q1 = _mm256_add_epi64(q, _mm256_set1_epi64x(1));
        let sb = _mm256_and_si256(_mm256_slli_epi64::<62>(q1), sign);
        (
            _mm256_xor_pd(a, _mm256_castsi256_pd(sa)),
            _mm256_xor_pd(b, _mm256_castsi256_pd(sb)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn reduce(x: __m256d, k: __m256d) -> __m256d {
        let hi = _mm256_set1_pd(std::f64::consts::FRAC_PI_2);
        let lo = _mm256_set1_pd(6.123_233_995_736_766e-17);
        _mm256_sub_pd(_mm256_sub_pd(x, _mm256_mul_pd(k, hi)), _mm256_mul_pd(k, lo))
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn lanes2(x: __m256d, f: fn(f64) -> (f64, f64)) -> (__m256d, __m256d) {
        (lanes(x, |v| f(v).0), lanes(x, |v| f(v).1))
    }

    /// [`crate::sin_cos`] of every lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn sin_cos(x: __m256d) -> (__m256d, __m256d) {
        if !all_within(x, -1.0e9, 1.0e9) {
            return lanes2(x, crate::trig::sin_cos);
        }
        let set = |v: f64| _mm256_set1_pd(v);
        // `f64::round`: half away from zero.
        let t = _mm256_mul_pd(x, set(std::f64::consts::FRAC_2_PI));
        let half = _mm256_or_pd(_mm256_and_pd(t, set(-0.0)), set(0.499_999_999_999_999_94));
        let k =
            _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_pd(t, half));
        let r = reduce(x, k);
        let r2 = _mm256_mul_pd(r, r);
        const S: [f64; 6] = [
            1.0,
            -1.0 / 6.0,
            1.0 / 120.0,
            -1.0 / 5040.0,
            1.0 / 362_880.0,
            -1.0 / 39_916_800.0,
        ];
        const C: [f64; 7] = [
            1.0,
            -0.5,
            1.0 / 24.0,
            -1.0 / 720.0,
            1.0 / 40_320.0,
            -1.0 / 3_628_800.0,
            1.0 / 479_001_600.0,
        ];
        quadrant(k, _mm256_mul_pd(r, horner(&S, r2)), horner(&C, r2))
    }

    /// [`crate::sin_cos_precise`] of every lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn sin_cos_precise(x: __m256d) -> (__m256d, __m256d) {
        if !all_within(x, -1.0e9, 1.0e9) {
            return lanes2(x, crate::trig::sin_cos_precise);
        }
        let t = _mm256_mul_pd(x, _mm256_set1_pd(std::f64::consts::FRAC_2_PI));
        let magic = _mm256_set1_pd(MAGIC);
        let k = _mm256_sub_pd(_mm256_add_pd(t, magic), magic);
        let r = reduce(x, k);
        let r2 = _mm256_mul_pd(r, r);
        let s = _mm256_mul_pd(r, horner(&crate::trig::SIN_C, r2));
        quadrant(k, s, horner(&crate::trig::COS_C, r2))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn atan_unit(x: __m256d) -> __m256d {
        let one = _mm256_set1_pd(1.0);
        let halve = |x: __m256d| {
            let root = _mm256_sqrt_pd(_mm256_add_pd(one, _mm256_mul_pd(x, x)));
            _mm256_div_pd(x, _mm256_add_pd(one, root))
        };
        let x = halve(halve(x));
        _mm256_mul_pd(
            _mm256_mul_pd(_mm256_set1_pd(4.0), x),
            horner(&ATAN_C, _mm256_mul_pd(x, x)),
        )
    }

    /// [`scalar::atan2`] of every lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn atan2(y: __m256d, x: __m256d) -> __m256d {
        let set = |v: f64| _mm256_set1_pd(v);
        let zero = _mm256_setzero_pd();
        let sign = set(-0.0);
        let (ax, ay) = (_mm256_andnot_pd(sign, x), _mm256_andnot_pd(sign, y));
        if !all_within(ax, 0.0, f64::MAX) || !all_within(ay, 0.0, f64::MAX) {
            let (mut a, mut b) = ([0.0f64; 4], [0.0f64; 4]);
            // SAFETY: four values each.
            unsafe {
                _mm256_storeu_pd(a.as_mut_ptr(), y);
                _mm256_storeu_pd(b.as_mut_ptr(), x);
                for (a, b) in a.iter_mut().zip(b) {
                    *a = scalar::atan2(*a, b);
                }
                return _mm256_loadu_pd(a.as_ptr());
            }
        }
        let flat = _mm256_cmp_pd::<_CMP_LE_OQ>(ay, ax);
        let num = _mm256_blendv_pd(x, y, flat);
        let den = _mm256_blendv_pd(y, x, flat);
        // The quotient is within [-1, 1]; 0/0 is replaced at the end.
        let a = atan_unit(_mm256_div_pd(num, den));
        let a = _mm256_blendv_pd(_mm256_xor_pd(a, sign), a, flat);
        // flat: 0 if x > 0 else +-pi; steep: +-pi/2.
        let up = _mm256_blendv_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(y, zero),
            _mm256_cmp_pd::<_CMP_GE_OQ>(y, zero),
            flat,
        );
        let turn = _mm256_blendv_pd(
            set(std::f64::consts::FRAC_PI_2),
            set(std::f64::consts::PI),
            flat,
        );
        let turned = _mm256_add_pd(a, _mm256_blendv_pd(_mm256_xor_pd(turn, sign), turn, up));
        let plain = _mm256_and_pd(flat, _mm256_cmp_pd::<_CMP_GT_OQ>(x, zero));
        let v = _mm256_blendv_pd(turned, a, plain);
        let both = _mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_add_pd(ax, ay), zero);
        _mm256_andnot_pd(both, v)
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::arch::x86_64::*;

    /// Values of all magnitudes, and the special ones.
    fn values() -> Vec<f64> {
        let mut r = crate::SplitMix64::new(1);
        let mut v = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            1.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            5e-324,
            f64::MIN_POSITIVE,
            f64::MAX,
            std::f64::consts::SQRT_2,
        ];
        for i in 0..200_000 {
            let u = r.next_f64();
            v.push(match i % 6 {
                0 => u,
                1 => u * 4.0 - 2.0,
                2 => (u - 0.5) * 1.0e3,
                3 => (u - 0.5) * 1.6e3,
                4 => f64::from_bits(r.next_u64()),
                // Exact ties of the quadrant rounding, nearly.
                _ => ((u * 100.0).floor() + 0.5) * std::f64::consts::FRAC_PI_2,
            });
        }
        v
    }

    fn check(name: &str, x: f64, a: f64, b: f64) {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "{name}({x:e}): {a:e} != {b:e}"
        );
    }

    fn same(name: &str, four: impl Fn(__m256d) -> __m256d, one: impl Fn(f64) -> f64) {
        let v = values();
        for w in [0, 1] {
            for c in v[w..].chunks_exact(4) {
                let mut o = [0.0; 4];
                unsafe { _mm256_storeu_pd(o.as_mut_ptr(), four(_mm256_loadu_pd(c.as_ptr()))) };
                for (x, o) in c.iter().zip(o) {
                    check(name, *x, o, one(*x));
                }
            }
        }
        // Without the rare values, so that the fast path is taken.
        let v: Vec<f64> = v.into_iter().filter(|v| v.abs() < 700.0).collect();
        for c in v.chunks_exact(4) {
            let mut o = [0.0; 4];
            unsafe { _mm256_storeu_pd(o.as_mut_ptr(), four(_mm256_loadu_pd(c.as_ptr()))) };
            for (x, o) in c.iter().zip(o) {
                check(name, *x, o, one(*x));
            }
        }
    }

    #[test]
    fn lanes_equal_the_scalar_functions() {
        if !available() {
            return;
        }
        unsafe {
            same("ln", |x| avx2::ln(x), crate::ln);
            let abs = |x: __m256d| avx2_abs(x);
            same("ln|x|", |x| avx2::ln(abs(x)), |x| crate::ln(x.abs()));
            same("exp", |x| avx2::exp(x), crate::exp);
            for y in [2.4, 1.0 / 2.4, 0.0, 1.0, -0.7, 2.0, 0.5, 17.3] {
                same("pow", |x| avx2::pow(x, y), |x| crate::pow(x, y));
                same(
                    "pow|x|",
                    |x| avx2::pow(abs(x), y),
                    |x| crate::pow(x.abs(), y),
                );
            }
            same("sin", |x| avx2::sin_cos(x).0, |x| crate::sin_cos(x).0);
            same("cos", |x| avx2::sin_cos(x).1, |x| crate::sin_cos(x).1);
            let p = crate::sin_cos_precise;
            same("sin precise", |x| avx2::sin_cos_precise(x).0, |x| p(x).0);
            same("cos precise", |x| avx2::sin_cos_precise(x).1, |x| p(x).1);
            for y in [0.0, -0.0, 1.0, -3.0, 0.25, 500.0] {
                let set = _mm256_set1_pd(y);
                same(
                    "atan2(y, x)",
                    |x| avx2::atan2(set, x),
                    |x| crate::atan2(y, x),
                );
                same(
                    "atan2(x, y)",
                    |x| avx2::atan2(x, set),
                    |x| crate::atan2(x, y),
                );
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn avx2_abs(x: __m256d) -> __m256d {
        _mm256_andnot_pd(_mm256_set1_pd(-0.0), x)
    }

    #[test]
    fn slices_equal_the_scalar_functions() {
        let v = values();
        let run = |f: fn(&mut [f64]), one: fn(f64) -> f64| {
            let mut a = v[..1003].to_vec();
            f(&mut a);
            for (x, a) in v.iter().zip(a) {
                check("slice", *x, a, one(*x));
            }
        };
        run(ln_slice, crate::ln);
        run(exp_slice, crate::exp);
        run(|x| pow_slice(x, 2.4), |x| crate::pow(x, 2.4));
    }
}
