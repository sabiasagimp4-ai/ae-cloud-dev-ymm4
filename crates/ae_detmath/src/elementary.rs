//! Logarithm, exponential, power and arctangent without libm.
//!
//! Only +, -, *, /, sqrt and bit manipulation, so the results are the same
//! bits on every platform (libm's `ln`, `exp`, `powf` and `atan2` differ in
//! the last bits between Windows, macOS and Linux). Accuracy is a few ulp
//! (relative error below 1e-15 over the normal range); `pow(x, y)` adds about
//! 5e-16 |y ln x| of relative error.

// `!(x > y)` is deliberate (NaN goes to the safe branch).
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};

/// ln 2 split so that `k * LN2_HI` is exact for |k| < 2^21 (fdlibm; the
/// low 21 bits of LN2_HI are zero).
pub(crate) const LN2_HI: f64 = 0.6931471803691238;
pub(crate) const LN2_LO: f64 = 1.9082149292705877e-10;
pub(crate) const LOG2_E: f64 = std::f64::consts::LOG2_E;

// ------------------------------------------------------------------ tables
//
// ln and exp look up a table and evaluate a short polynomial (the method of
// most libms). The tables are computed at compile time from long series, so
// they are the same on every target.

/// ln(c) for 0.7 <= c <= 1.42 by 2 atanh((c - 1) / (c + 1)), to rounding.
const fn ln_series(c: f64) -> f64 {
    let t = (c - 1.0) / (c + 1.0);
    let t2 = t * t;
    let mut s = 0.0;
    let mut k = 40;
    while k > 0 {
        k -= 1;
        s = 1.0 / (2 * k + 1) as f64 + t2 * s;
    }
    2.0 * t * s
}

/// e^x for |x| < 1 by its Taylor series, to rounding.
const fn exp_series(x: f64) -> f64 {
    let mut p = 1.0;
    let mut n = 30;
    while n > 0 {
        p = 1.0 + p * x / n as f64;
        n -= 1;
    }
    p
}

/// ln uses the centres c = k / 128, k = LN_K0..LN_K0 + LN_N - 1, which cover
/// mantissas in [sqrt(1/2), sqrt(2)).
pub(crate) const LN_K0: usize = 90;
pub(crate) const LN_N: usize = 93;
/// ln(k / 128).
pub(crate) const LN_LOGC: [f64; LN_N] = {
    let mut t = [0.0; LN_N];
    let mut i = 0;
    while i < LN_N {
        t[i] = ln_series((LN_K0 + i) as f64 / 128.0);
        i += 1;
    }
    t
};
/// 128 / k.
pub(crate) const LN_INVC: [f64; LN_N] = {
    let mut t = [0.0; LN_N];
    let mut i = 0;
    while i < LN_N {
        t[i] = 128.0 / (LN_K0 + i) as f64;
        i += 1;
    }
    t
};
/// ln(1 + r) = r * sum C[i] r^i, |r| <= 0.0056: the r^8 term is below 2e-19.
pub(crate) const LN1P_C: [f64; 7] = [
    1.0,
    -1.0 / 2.0,
    1.0 / 3.0,
    -1.0 / 4.0,
    1.0 / 5.0,
    -1.0 / 6.0,
    1.0 / 7.0,
];

/// exp works in steps of ln2 / 128.
pub(crate) const EXP_N: usize = 128;
/// 2^(j / 128).
pub(crate) const EXP_T: [f64; EXP_N] = {
    let mut t = [0.0; EXP_N];
    let mut j = 0;
    while j < EXP_N {
        t[j] = exp_series(j as f64 * (std::f64::consts::LN_2 / EXP_N as f64));
        j += 1;
    }
    t
};
/// e^r - 1 = r * sum C[i] r^i, |r| <= ln2 / 256: the r^7 term is below 3e-22.
pub(crate) const EXPM1_C: [f64; 6] = [
    1.0,
    1.0 / 2.0,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
];

/// `(-1)^k / (2k + 1)`, k = 0..13: atan x for |x| <= tan(pi/16).
pub(crate) const ATAN_C: [f64; 13] = {
    let mut c = [0.0; 13];
    let mut k = 0;
    while k < 13 {
        let v = 1.0 / (2 * k + 1) as f64;
        c[k] = if k % 2 == 0 { v } else { -v };
        k += 1;
    }
    c
};

/// Horner evaluation of `sum c[i] x^i`.
#[inline(always)]
fn horner<const N: usize>(c: &[f64; N], x: f64) -> f64 {
    let mut p = c[N - 1];
    let mut i = N - 1;
    while i > 0 {
        i -= 1;
        p = c[i] + x * p;
    }
    p
}

/// Natural logarithm. `ln(0) = -inf`, negative or NaN input gives NaN,
/// `ln(inf) = inf`.
#[inline]
pub fn ln(x: f64) -> f64 {
    if !(x > 0.0) {
        return if x == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        };
    }
    if x == f64::INFINITY {
        return x;
    }
    let (mut x, mut e) = (x, 0i64);
    if x < f64::MIN_POSITIVE {
        x *= 18_014_398_509_481_984.0; // 2^54
        e = -54;
    }
    let bits = x.to_bits();
    e += ((bits >> 52) & 0x7ff) as i64 - 1023;
    // Mantissa in [1, 2), then [sqrt(1/2), sqrt(2)).
    let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // m = c (1 + r) with c = k / 128 the nearest table centre: m - c is
    // exact (|m - c| <= 1/256), so r keeps full relative precision and
    // ln(1) = 0 exactly.
    let (k, ki) = round_split(m * 128.0);
    let i = (ki as usize).wrapping_sub(LN_K0).min(LN_N - 1);
    let r = (m - k * (1.0 / 128.0)) * LN_INVC[i];
    let p = r * horner(&LN1P_C, r);
    let ef = e as f64;
    (ef * LN2_HI + LN_LOGC[i]) + (p + ef * LN2_LO)
}

/// e^y. Overflows to inf above 709.78, underflows to 0 below -745.2.
#[inline]
pub fn exp(y: f64) -> f64 {
    if y.is_nan() {
        return y;
    }
    if y > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if y < -745.2 {
        return 0.0;
    }
    // y = (k / 128) ln2 + r, |r| <= ln2 / 256 (k to nearest, ties to even);
    // k * LN2_HI is exact for |k| < 2^21.
    let (k, ki) = round_split(y * (EXP_N as f64 * LOG2_E));
    let r = (y - k * (LN2_HI / EXP_N as f64)) - k * (LN2_LO / EXP_N as f64);
    let t = EXP_T[(ki & (EXP_N as i64 - 1)) as usize];
    scale2(t + t * (r * horner(&EXPM1_C, r)), ki >> 7)
}

/// `x` rounded to the nearest integer (ties to even) for |x| < 2^51: adding
/// and subtracting 1.5 * 2^52 leaves no fraction bits. Exact in IEEE 754
/// double precision on every platform, and no call into libm (the baseline
/// x86-64 target has no rounding instruction, so `f64::round` is a call).
#[inline(always)]
pub fn round_small(x: f64) -> f64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    (x + MAGIC) - MAGIC
}

/// [`round_small`] and the same integer as an `i64`, read from the bits of
/// the rounding sum (no float-to-integer conversion).
#[inline(always)]
fn round_split(x: f64) -> (f64, i64) {
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    let sum = x + MAGIC;
    (sum - MAGIC, sum.to_bits() as i64 - MAGIC.to_bits() as i64)
}

/// `x * 2^k` (also into the subnormal range).
#[inline]
fn scale2(x: f64, k: i64) -> f64 {
    let pow2 = |k: i64| f64::from_bits(((k + 1023) as u64) << 52);
    if (-1022..=1023).contains(&k) {
        x * pow2(k)
    } else if k > 1023 {
        x * pow2(1023) * pow2(k - 1023)
    } else {
        // k >= -1076 here: two factors keep each in the normal range.
        x * pow2(-1022) * pow2((k + 1022).max(-1022))
    }
}

/// `x^y` for `x >= 0` (`0^0 = 1`, `0^y = 0` for y > 0, inf for y < 0).
/// Negative `x` gives NaN; use [`pow_signed`] for an odd extension.
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return 1.0;
    }
    if x == 0.0 {
        return if y > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if y == 1.0 {
        return x;
    }
    exp(y * ln(x))
}

/// `sign(x) * |x|^y`: the odd extension of [`pow`], used for transfer
/// functions applied to out-of-range (negative) values.
#[inline]
pub fn pow_signed(x: f64, y: f64) -> f64 {
    if x < 0.0 {
        -pow(-x, y)
    } else {
        pow(x, y)
    }
}

/// Arctangent of `x` for |x| <= 1.
#[inline]
fn atan_unit(x: f64) -> f64 {
    // atan x = 2 atan(x / (1 + sqrt(1 + x²))), twice: |x| <= tan(pi/16).
    let x = x / (1.0 + (1.0 + x * x).sqrt());
    let x = x / (1.0 + (1.0 + x * x).sqrt());
    4.0 * x * horner(&ATAN_C, x * x)
}

/// Arctangent in (-pi/2, pi/2).
#[inline]
pub fn atan(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.abs() <= 1.0 {
        atan_unit(x)
    } else {
        let a = FRAC_PI_2 - atan_unit(1.0 / x.abs());
        if x < 0.0 {
            -a
        } else {
            a
        }
    }
}

/// The angle of `(x, y)` in [-pi, pi] (like `f64::atan2`; `atan2(0, 0) = 0`).
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 && y == 0.0 {
        return 0.0;
    }
    if y.abs() <= x.abs() {
        let a = atan(y / x);
        if x > 0.0 {
            a
        } else if y >= 0.0 {
            a + PI
        } else {
            a - PI
        }
    } else {
        let a = -atan(x / y);
        if y > 0.0 {
            a + FRAC_PI_2
        } else {
            a - FRAC_PI_2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f64, b: f64) -> f64 {
        if a == b {
            0.0
        } else {
            (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
        }
    }

    #[test]
    fn ln_matches_libm() {
        let mut x = 1e-300;
        while x < 1e300 {
            assert!(
                rel(ln(x), x.ln()) < 4e-16 || (ln(x) - x.ln()).abs() < 4e-16,
                "{x}"
            );
            x *= 1.37;
        }
        for i in 1..20_000 {
            let x = i as f64 * 0.000_137;
            assert!(
                (ln(x) - x.ln()).abs() <= 4e-16 * x.ln().abs().max(1.0),
                "{x}"
            );
        }
        assert_eq!(ln(1.0), 0.0);
        assert_eq!(ln(0.0), f64::NEG_INFINITY);
        assert!(ln(-1.0).is_nan() && ln(f64::NAN).is_nan());
        assert_eq!(ln(f64::INFINITY), f64::INFINITY);
        assert!((ln(5e-324) - 5e-324f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn exp_matches_libm() {
        for i in -7000..7000 {
            let y = i as f64 * 0.1013;
            assert!(rel(exp(y), y.exp()) < 1e-15, "{y}");
        }
        for i in -1000..1000 {
            let y = i as f64 * 1e-3;
            assert!(rel(exp(y), y.exp()) < 4e-16, "{y}");
        }
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(800.0), f64::INFINITY);
        assert_eq!(exp(-800.0), 0.0);
        assert!(rel(exp(-740.0), (-740.0f64).exp()) < 1e-10);
    }

    #[test]
    fn pow_matches_libm() {
        for i in 0..2000 {
            let x = i as f64 * 0.0011;
            for y in [
                1.0 / 2.4,
                2.4,
                2.2,
                0.45,
                1.0 / 2.2,
                0.159_301_757_812_5,
                78.843_75,
            ] {
                // The error of y ln x (a few 1e-16 |y ln x|) becomes the relative error.
                let (a, b) = (pow(x, y), x.powf(y));
                let tol = 5e-16 * (y * x.ln()).abs().max(2.0);
                assert!(
                    rel(a, b) < tol || (a - b).abs() < 1e-300,
                    "{x}^{y}: {a} {b}"
                );
            }
        }
        assert_eq!(pow(0.0, 2.0), 0.0);
        assert_eq!(pow(0.0, 0.0), 1.0);
        assert_eq!(pow(3.0, 1.0), 3.0);
        assert!(pow(-1.0, 0.5).is_nan());
        assert_eq!(pow_signed(-8.0, 1.0 / 3.0), -pow(8.0, 1.0 / 3.0));
    }

    #[test]
    fn round_split_gives_the_integer_too() {
        for i in -100_000..100_000 {
            let x = i as f64 * 0.37;
            let (f, k) = round_split(x);
            assert_eq!(f, round_small(x));
            assert_eq!(k as f64, f, "{x}");
        }
        // The fdlibm split: k * LN2_HI is exact for |k| < 2^21.
        assert_eq!(LN2_HI.to_bits() & ((1 << 21) - 1), 0);
        assert_eq!(LN2_HI + LN2_LO, std::f64::consts::LN_2);
    }

    #[test]
    fn ln_and_exp_are_close_to_libm() {
        // Against a correctly rounded reference (checked with 60-digit
        // decimal arithmetic) ln is within 2 ulp and exp within 1 ulp. The
        // platform's libm is itself up to 1 ulp off (the MSVC runtime's
        // exp(-145.03) is), so allow one more here.
        let ulps = |a: f64, b: f64| (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs();
        let mut x = 1e-300f64;
        while x < 1e300 {
            assert!(ulps(ln(x), x.ln()) <= 3, "ln {x}");
            x *= 1.000_7;
        }
        for i in 0..200_000 {
            let x = 0.5 + i as f64 * 1e-5;
            assert!(ulps(ln(x), x.ln()) <= 3, "ln {x}");
        }
        for i in -700_000..700_000 {
            let y = i as f64 * 1e-3;
            assert!(ulps(exp(y), y.exp()) <= 2, "exp {y}");
        }
    }

    #[test]
    fn round_small_rounds_to_nearest_even() {
        for i in -100_000..100_000 {
            let x = i as f64 * 0.013;
            let r = round_small(x);
            assert!((r - x).abs() <= 0.5 && r.fract() == 0.0, "{x} {r}");
        }
        assert_eq!(round_small(2.5), 2.0);
        assert_eq!(round_small(3.5), 4.0);
        assert_eq!(round_small(-2.5), -2.0);
        assert_eq!(round_small(1e15 + 0.75), 1e15 + 1.0);
    }

    #[test]
    fn atan2_matches_libm() {
        for i in -300..300 {
            for j in -300..300 {
                let (y, x) = (i as f64 * 0.37, j as f64 * 0.29);
                assert!((atan2(y, x) - y.atan2(x)).abs() < 1e-15, "{y} {x}");
            }
        }
        for x in [1e-300, 1e-10, 0.5, 1.0, 2.0, 1e10, 1e300] {
            assert!((atan(x) - x.atan()).abs() <= 2.0 * f64::EPSILON * x.atan().abs());
        }
        assert_eq!(atan2(0.0, 0.0), 0.0);
        assert_eq!(atan2(0.0, -1.0), PI);
        assert_eq!(atan2(1.0, 0.0), FRAC_PI_2);
        assert_eq!(atan2(-1.0, 0.0), -FRAC_PI_2);
    }
}
