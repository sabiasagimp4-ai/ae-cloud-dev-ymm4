//! Trigonometry and rounding without libm.

/// sin and cos of `x` (radians) without libm: reduction to [-pi/4, pi/4]
/// (Cody–Waite) and Taylor polynomials, error < 1e-11 there and about
/// 1e-15 relative for |x| up to a few thousand. Non-finite `x` gives
/// `(0, 1)`.
#[inline]
pub fn sin_cos(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (0.0, 1.0);
    }
    // pi/2 = PIO2_HI + PIO2_LO.
    const PIO2_HI: f64 = std::f64::consts::FRAC_PI_2;
    const PIO2_LO: f64 = 6.123_233_995_736_766e-17;
    let k = (x * std::f64::consts::FRAC_2_PI).round();
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362_880.0 + r2 * (-1.0 / 39_916_800.0))))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0 + r2 * (1.0 / 479_001_600.0))))));
    match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// `(-1)^n / (2n+1)!` and `(-1)^n / (2n)!`, n = 0..10: sin and cos up to
/// r^19 and r^20 (the next terms are below 1e-19 for |r| <= pi/4).
pub(crate) const SIN_C: [f64; 10] = factorial_series(1);
pub(crate) const COS_C: [f64; 10] = factorial_series(0);

const fn factorial_series(offset: usize) -> [f64; 10] {
    let mut c = [0.0; 10];
    let mut n = 0;
    while n < 10 {
        let mut f = 1.0;
        let mut i = 2;
        while i <= 2 * n + offset {
            f *= i as f64;
            i += 1;
        }
        c[n] = if n % 2 == 0 { 1.0 / f } else { -1.0 / f };
        n += 1;
    }
    c
}

#[inline(always)]
fn poly(c: &[f64; 10], x: f64) -> f64 {
    let mut p = c[9];
    let mut i = 9;
    while i > 0 {
        i -= 1;
        p = c[i] + x * p;
    }
    p
}

/// [`sin_cos`] with longer polynomials: error about 1 ulp (1e-16) instead of
/// 1e-11, at a few more multiplications. Use it where the result is inverted
/// again (polar coordinates of colour spaces); [`sin_cos`] keeps its bits
/// for the effects already using it.
#[inline]
pub fn sin_cos_precise(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (0.0, 1.0);
    }
    const PIO2_HI: f64 = std::f64::consts::FRAC_PI_2;
    const PIO2_LO: f64 = 6.123_233_995_736_766e-17;
    let k = crate::elementary::round_small(x * std::f64::consts::FRAC_2_PI);
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    let r2 = r * r;
    let s = r * poly(&SIN_C, r2);
    let c = poly(&COS_C, r2);
    match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Degrees to radians, written out so the rounding is pinned here
/// (`degrees * (pi / 180)`).
#[inline]
pub fn to_radians(degrees: f64) -> f64 {
    degrees * (std::f64::consts::PI / 180.0)
}

/// `x.floor() as i64` for |x| <= 1e6 without a call into libm (the baseline
/// x86-64 target has no rounding instruction): truncate, then step down for
/// negative non-integers. The same value as `floor`.
#[inline]
pub fn floor_small(x: f64) -> i64 {
    let t = x as i64;
    if (t as f64) > x {
        t - 1
    } else {
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sin_cos_matches_known_values() {
        for i in -400..=400 {
            let x = i as f64 * 0.0731;
            let (s, c) = sin_cos(x);
            assert!((s - x.sin()).abs() < 1e-10, "sin {x}");
            assert!((c - x.cos()).abs() < 1e-10, "cos {x}");
        }
        assert_eq!(sin_cos(0.0), (0.0, 1.0));
        assert_eq!(sin_cos(f64::NAN), (0.0, 1.0));
        assert_eq!(sin_cos(f64::INFINITY), (0.0, 1.0));
    }

    #[test]
    fn sin_cos_precise_matches_libm_closely() {
        for i in -20_000..=20_000 {
            let x = i as f64 * 0.000_731;
            let (s, c) = sin_cos_precise(x);
            assert!((s - x.sin()).abs() < 3e-16, "sin {x}");
            assert!((c - x.cos()).abs() < 3e-16, "cos {x}");
        }
        for d in [0.0, 30.0, 45.0, 60.0, 90.0, 180.0, 270.0, 359.0] {
            let (s, c) = sin_cos_precise(to_radians(d));
            assert!((s * s + c * c - 1.0).abs() < 4e-16, "{d}");
        }
        assert_eq!(sin_cos_precise(f64::NAN), (0.0, 1.0));
    }

    #[test]
    fn floor_small_is_floor() {
        for i in -5000..5000 {
            let x = i as f64 * 0.173;
            assert_eq!(floor_small(x), x.floor() as i64, "{x}");
        }
        assert_eq!(floor_small(-1.0), -1);
        assert_eq!(floor_small(-0.0), 0);
    }

    #[test]
    fn to_radians_matches_std() {
        for d in [-720.0, -90.0, 0.0, 30.0, 45.0, 180.0, 359.5] {
            assert_eq!(to_radians(d), d * (std::f64::consts::PI / 180.0));
            assert!((to_radians(d) - f64::to_radians(d)).abs() < 1e-15 * d.abs().max(1.0));
        }
    }
}
