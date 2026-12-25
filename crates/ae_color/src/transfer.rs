//! Transfer functions (gamma): encoded R'G'B' <-> linear RGB.
//!
//! Each curve is extended to negative values as an odd function, so values
//! outside 0..1 (32 bpc) survive a round trip.

use ae_detmath::pow;

/// How the RGB values of a pixel are encoded.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Transfer {
    /// Linear light (a linearized project).
    Linear,
    /// IEC 61966-2-1 sRGB.
    Srgb,
    /// ITU-R BT.709 / BT.2020 camera curve (OETF).
    Rec709,
    /// Pure power 2.2.
    Gamma22,
    /// Pure power 2.4 (BT.1886 display with black at 0).
    Gamma24,
}

/// BT.2020 precise constants of the BT.709 curve.
pub(crate) const REC_ALPHA: f64 = 1.099_296_826_809_44;
pub(crate) const REC_BETA: f64 = 0.018_053_968_510_807;

impl Transfer {
    pub const ALL: [Transfer; 5] = [
        Transfer::Linear,
        Transfer::Srgb,
        Transfer::Rec709,
        Transfer::Gamma22,
        Transfer::Gamma24,
    ];

    /// One encoded value to linear light.
    #[inline]
    pub fn decode(self, v: f64) -> f64 {
        let a = v.abs();
        let l = match self {
            Transfer::Linear => return v,
            Transfer::Srgb => {
                if a <= 0.040_45 {
                    a / 12.92
                } else {
                    pow((a + 0.055) / 1.055, 2.4)
                }
            }
            Transfer::Rec709 => {
                if a < 4.5 * REC_BETA {
                    a / 4.5
                } else {
                    pow((a + (REC_ALPHA - 1.0)) / REC_ALPHA, 1.0 / 0.45)
                }
            }
            Transfer::Gamma22 => pow(a, 2.2),
            Transfer::Gamma24 => pow(a, 2.4),
        };
        if v < 0.0 {
            -l
        } else {
            l
        }
    }

    /// One linear value to its encoding.
    #[inline]
    pub fn encode(self, l: f64) -> f64 {
        let a = l.abs();
        let v = match self {
            Transfer::Linear => return l,
            Transfer::Srgb => {
                if a <= 0.003_130_8 {
                    a * 12.92
                } else {
                    1.055 * pow(a, 1.0 / 2.4) - 0.055
                }
            }
            Transfer::Rec709 => {
                if a < REC_BETA {
                    a * 4.5
                } else {
                    REC_ALPHA * pow(a, 0.45) - (REC_ALPHA - 1.0)
                }
            }
            Transfer::Gamma22 => pow(a, 1.0 / 2.2),
            Transfer::Gamma24 => pow(a, 1.0 / 2.4),
        };
        if l < 0.0 {
            -v
        } else {
            v
        }
    }

    #[inline]
    pub fn decode3(self, v: [f64; 3]) -> [f64; 3] {
        v.map(|c| self.decode(c))
    }

    #[inline]
    pub fn encode3(self, l: [f64; 3]) -> [f64; 3] {
        l.map(|c| self.encode(c))
    }
}

/// Remembers recent [`Transfer::decode`] results. Images hold few distinct
/// channel values (256 in 8 bpc), so most decodes become a table lookup.
/// Direct mapped: a value always decodes to exactly `Transfer::decode`'s
/// result, whatever was cached before, so results do not depend on the
/// order of the pixels or on how the work is split between threads.
pub struct DecodeCache {
    tf: Transfer,
    keys: Vec<u64>,
    values: Vec<f64>,
}

impl DecodeCache {
    const BITS: u32 = 13;

    pub fn new(tf: Transfer) -> Self {
        let n = 1usize << Self::BITS;
        // Every slot starts as a valid entry (0 decodes to 0).
        Self {
            tf,
            keys: vec![0.0f64.to_bits(); n],
            values: vec![tf.decode(0.0); n],
        }
    }

    pub fn transfer(&self) -> Transfer {
        self.tf
    }

    /// `self.transfer().decode(v)`.
    #[inline]
    pub fn decode(&mut self, v: f64) -> f64 {
        if self.tf == Transfer::Linear {
            return v;
        }
        let key = v.to_bits();
        // f32-derived values have zero low bits: hash the high ones.
        let slot = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - Self::BITS)) as usize;
        if self.keys[slot] == key {
            return self.values[slot];
        }
        let l = self.tf.decode(v);
        self.keys[slot] = key;
        self.values[slot] = l;
        l
    }

    #[inline]
    pub fn decode3(&mut self, v: [f64; 3]) -> [f64; 3] {
        [self.decode(v[0]), self.decode(v[1]), self.decode(v[2])]
    }
}

/// SMPTE ST 2084 (PQ) constants.
pub(crate) const PQ_M1: f64 = 2610.0 / 16384.0;
pub(crate) const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
pub(crate) const PQ_C1: f64 = 3424.0 / 4096.0;
pub(crate) const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
pub(crate) const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

/// PQ inverse EOTF with exponent `m2`: linear `y` (1 = 10000 cd/m²) to the
/// signal. Odd extension for negative `y`.
#[inline]
pub(crate) fn pq_encode_with(y: f64, m2: f64) -> f64 {
    let p = pow(y.abs(), PQ_M1);
    let e = pow((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), m2);
    if y < 0.0 {
        -e
    } else {
        e
    }
}

/// The inverse of [`pq_encode_with`].
#[inline]
pub(crate) fn pq_decode_with(e: f64, m2: f64) -> f64 {
    let p = pow(e.abs(), 1.0 / m2);
    let y = pow(
        ((p - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * p)).max(0.0),
        1.0 / PQ_M1,
    );
    if e < 0.0 {
        -y
    } else {
        y
    }
}

/// PQ (BT.2100) inverse EOTF: linear (1 = 10000 cd/m²) to the PQ signal.
#[inline]
pub fn pq_encode(y: f64) -> f64 {
    pq_encode_with(y, PQ_M2)
}

/// PQ (BT.2100) EOTF: the PQ signal to linear (1 = 10000 cd/m²).
#[inline]
pub fn pq_decode(e: f64) -> f64 {
    pq_decode_with(e, PQ_M2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves_round_trip_and_are_odd() {
        for t in Transfer::ALL {
            for i in -300..=600 {
                let v = i as f64 * 0.005;
                let back = t.encode(t.decode(v));
                assert!((back - v).abs() < 1e-13, "{t:?} {v} {back}");
                assert_eq!(t.decode(-v), -t.decode(v));
            }
            assert_eq!(t.decode(0.0), 0.0);
            assert!((t.decode(1.0) - 1.0).abs() < 1e-15, "{t:?}");
        }
    }

    #[test]
    fn known_values() {
        // sRGB mid gray 0.5 -> 0.214 linear; 18 % gray -> ~0.46 encoded.
        assert!((Transfer::Srgb.decode(0.5) - 0.214_041_140_482_232_5).abs() < 1e-15);
        assert!((Transfer::Srgb.encode(0.18) - 0.461_356_129_500_441_6).abs() < 1e-13);
        // The curves are continuous at their knees.
        let k = 0.003_130_8;
        assert!((12.92 * k - (1.055 * pow(k, 1.0 / 2.4) - 0.055)).abs() < 1e-7);
        assert!(
            (4.5 * REC_BETA - (REC_ALPHA * pow(REC_BETA, 0.45) - (REC_ALPHA - 1.0))).abs() < 1e-12
        );
    }

    #[test]
    fn the_decode_cache_gives_the_same_bits() {
        for tf in Transfer::ALL {
            let mut c = DecodeCache::new(tf);
            for round in 0..3 {
                for i in -2000..6000 {
                    // Revisit values in a different order each round.
                    let v = ((i * (round * 2 + 1)) % 6000) as f32 / 4000.0;
                    let v = v as f64;
                    assert_eq!(c.decode(v).to_bits(), tf.decode(v).to_bits(), "{tf:?} {v}");
                }
            }
            assert_eq!(c.decode3([0.25, -0.5, 2.0]), tf.decode3([0.25, -0.5, 2.0]));
        }
    }

    #[test]
    fn pq_round_trips_and_hits_known_points() {
        assert!(pq_encode(0.0).abs() < 1e-6);
        assert!((pq_encode(1.0) - 1.0).abs() < 1e-14);
        // 100 cd/m² is about 0.508 in PQ.
        assert!((pq_encode(0.01) - 0.508_078).abs() < 1e-5);
        for i in 0..=1000 {
            let y = i as f64 / 1000.0;
            assert!((pq_decode(pq_encode(y)) - y).abs() < 1e-12, "{y}");
        }
        assert_eq!(pq_encode(-0.25), -pq_encode(0.25));
    }
}
