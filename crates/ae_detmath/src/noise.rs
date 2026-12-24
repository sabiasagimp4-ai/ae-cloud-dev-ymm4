//! Smooth value noise: hashed values at the integer lattice points,
//! smoothstep-interpolated in between. Continuous, with a continuous first
//! derivative, and cheap; the same bits everywhere.

use crate::hash::{hash3, unit};
use crate::trig::floor_small;

/// `3t² - 2t³` (no clamping: callers pass `t` in [0, 1]).
#[inline]
pub fn smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

/// The hash of channel `channel` of `seed` that [`value1`] draws from.
#[inline]
fn channel_hash(seed: u64, channel: u64) -> u64 {
    seed ^ channel.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// 1-D value noise in [0, 1] of channel `channel` of `seed`. `x` is clamped
/// to ±1e6; non-finite `x` reads as 0.
#[inline]
pub fn value1(seed: u64, channel: u64, x: f64) -> f64 {
    let x = if x.is_finite() {
        x.clamp(-1.0e6, 1.0e6)
    } else {
        0.0
    };
    let i = x.floor();
    let f = x - i;
    let i = i as i64;
    let v = |k: i64| unit(channel_hash(seed, channel), k as u64);
    let s = f * f * (3.0 - 2.0 * f);
    v(i) + s * (v(i + 1) - v(i))
}

/// Lattice values of [`value1`] for a short range of `x`, looked up instead
/// of hashed: [`Lattice1::value`] gives the same bits as `value1`, which it
/// falls back to outside the range.
pub struct Lattice1 {
    seed: u64,
    channel: u64,
    k0: i64,
    n: usize,
    v: [f64; Self::MAX],
}

impl Lattice1 {
    /// Lattice points kept (`x` ranges up to 22 units wide are covered).
    pub const MAX: usize = 24;

    /// The lattice for `x` in `[lo, hi]` (as much of it as fits). An empty or
    /// non-finite range gives a lattice that always falls back.
    pub fn new(seed: u64, channel: u64, lo: f64, hi: f64) -> Self {
        let h = channel_hash(seed, channel);
        let mut l = Self {
            seed,
            channel,
            k0: 0,
            n: 0,
            v: [0.0; Self::MAX],
        };
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            let k0 = lo.clamp(-1.0e6, 1.0e6).floor() as i64;
            let k1 = hi.clamp(-1.0e6, 1.0e6).floor() as i64 + 1;
            l.k0 = k0;
            l.n = ((k1 - k0 + 1) as usize).min(Self::MAX);
            for i in 0..l.n {
                l.v[i] = unit(h, (k0 + i as i64) as u64);
            }
        }
        l
    }

    /// `value1(seed, channel, x)`.
    #[inline]
    pub fn value(&self, x: f64) -> f64 {
        let xc = if x.is_finite() {
            x.clamp(-1.0e6, 1.0e6)
        } else {
            0.0
        };
        let i = floor_small(xc);
        let j = i - self.k0;
        if !(j >= 0 && ((j + 1) as usize) < self.n) {
            return value1(self.seed, self.channel, x);
        }
        let f = xc - i as f64;
        let (a, b) = (self.v[j as usize], self.v[j as usize + 1]);
        let s = f * f * (3.0 - 2.0 * f);
        a + s * (b - a)
    }
}

/// 3-D value noise in [-1, 1] of channel `ch` of `seed` (lattice values
/// from [`hash3`]).
#[inline]
pub fn value3(seed: u64, x: f64, y: f64, z: f64, ch: u64) -> f64 {
    let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
    let (tx, ty, tz) = (smoothstep(x - fx), smoothstep(y - fy), smoothstep(z - fz));
    let (ix, iy, iz) = (fx as i64, fy as i64, fz as i64);
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let c = |dx: i64, dy: i64, dz: i64| hash3(seed, ix + dx, iy + dy, iz + dz, ch);
    let x00 = lerp(c(0, 0, 0), c(1, 0, 0), tx);
    let x10 = lerp(c(0, 1, 0), c(1, 1, 0), tx);
    let x01 = lerp(c(0, 0, 1), c(1, 0, 1), tx);
    let x11 = lerp(c(0, 1, 1), c(1, 1, 1), tx);
    lerp(lerp(x00, x10, ty), lerp(x01, x11, ty), tz)
}

/// [`value3`] (up to rounding: the interpolation is arranged differently)
/// and its exact partial derivatives in x and y: `(v, dv/dx, dv/dy)`.
#[inline]
pub fn value3_grad(seed: u64, x: f64, y: f64, z: f64, ch: u64) -> (f64, f64, f64) {
    let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
    let (ux, uy, uz) = (x - fx, y - fy, z - fz);
    let (sx, sy, sz) = (smoothstep(ux), smoothstep(uy), smoothstep(uz));
    let (dsx, dsy) = (6.0 * ux * (1.0 - ux), 6.0 * uy * (1.0 - uy));
    let (ix, iy, iz) = (fx as i64, fy as i64, fz as i64);
    let c = |dx: i64, dy: i64, dz: i64| hash3(seed, ix + dx, iy + dy, iz + dz, ch);
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let (c000, c100, c010, c110) = (c(0, 0, 0), c(1, 0, 0), c(0, 1, 0), c(1, 1, 0));
    let (c001, c101, c011, c111) = (c(0, 0, 1), c(1, 0, 1), c(0, 1, 1), c(1, 1, 1));
    let (e00, e10, e01, e11) = (c100 - c000, c110 - c010, c101 - c001, c111 - c011);
    let x00 = c000 + e00 * sx;
    let x10 = c010 + e10 * sx;
    let x01 = c001 + e01 * sx;
    let x11 = c011 + e11 * sx;
    let v = lerp(lerp(x00, x10, sy), lerp(x01, x11, sy), sz);
    let gx = dsx * lerp(lerp(e00, e10, sy), lerp(e01, e11, sy), sz);
    let gy = dsy * lerp(x10 - x00, x11 - x01, sz);
    (v, gx, gy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value1_hits_the_lattice_and_stays_in_range() {
        for k in -20..20 {
            let at = value1(3, 1, k as f64);
            assert_eq!(at, unit(channel_hash(3, 1), k as u64));
        }
        for i in 0..10_000 {
            let x = i as f64 * 0.0137 - 60.0;
            let v = value1(9, 2, x);
            assert!((0.0..=1.0).contains(&v), "{x} {v}");
        }
        assert_eq!(value1(1, 0, f64::NAN), value1(1, 0, 0.0));
        assert_eq!(value1(1, 0, 1e300), value1(1, 0, 1e6));
    }

    #[test]
    fn value1_is_continuous() {
        let mut prev = value1(5, 0, -3.0);
        for i in 1..=6000 {
            let v = value1(5, 0, -3.0 + i as f64 * 0.001);
            assert!((v - prev).abs() < 0.003);
            prev = v;
        }
    }

    #[test]
    fn the_lattice_gives_the_same_bits() {
        for (lo, hi) in [(-3.2, 4.7), (10.0, 10.5), (-30.0, 30.0), (2.0, 1.0)] {
            let l = Lattice1::new(77, 4, lo, hi);
            for i in 0..4000 {
                let x = -40.0 + i as f64 * 0.0213;
                assert_eq!(l.value(x).to_bits(), value1(77, 4, x).to_bits(), "{x}");
            }
            assert_eq!(l.value(f64::NAN), value1(77, 4, f64::NAN));
        }
    }

    #[test]
    fn value3_matches_its_gradient() {
        let h = 1e-6;
        for i in 0..500 {
            let (x, y, z) = (
                i as f64 * 0.37 - 90.0,
                i as f64 * 0.11 + 3.0,
                i as f64 * 0.05,
            );
            let v = value3(11, x, y, z, 7);
            let (vg, gx, gy) = value3_grad(11, x, y, z, 7);
            assert!((-1.0..=1.0).contains(&v));
            assert!((v - vg).abs() < 1e-12);
            let nx = (value3(11, x + h, y, z, 7) - value3(11, x - h, y, z, 7)) / (2.0 * h);
            let ny = (value3(11, x, y + h, z, 7) - value3(11, x, y - h, z, 7)) / (2.0 * h);
            assert!((gx - nx).abs() < 1e-5 && (gy - ny).abs() < 1e-5, "{x} {y}");
        }
    }

    #[test]
    fn value3_hits_the_lattice() {
        assert_eq!(value3(2, 3.0, -4.0, 5.0, 1), hash3(2, 3, -4, 5, 1));
    }
}
