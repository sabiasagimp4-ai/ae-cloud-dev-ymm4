//! Integer hashing and uniform numbers.

/// The SplitMix64 finalizer: a well-mixed 64-bit hash of `z` (a bijection).
/// Chain it to hash several values: `mix64(a ^ mix64(b))`.
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A SplitMix64 stream: the state advances by the golden-ratio increment
/// and each output is [`mix64`] of the state before the advance, so the
/// whole stream is reproducible from shared code. (Track 25's private
/// `Rng` was exactly this stream; its `next_f64` is *not* [`unit`], which
/// is a different construction.)
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        let v = mix64(self.state);
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        v
    }

    /// Uniform in [0, 1) with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// The `n`-th uniform number in [0, 1) drawn from the hash `h` (53 bits).
#[inline]
pub fn unit(h: u64, n: u64) -> f64 {
    (mix64(h ^ n.wrapping_mul(0xd1b5_4a32_d192_ed03)) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// A uniform number in [-1, 1) for the lattice point `(ix, iy, iz)` and the
/// channel `ch` of the seed `seed` (the lattice values of [`crate::value3`]).
#[inline]
pub fn hash3(seed: u64, ix: i64, iy: i64, iz: i64, ch: u64) -> f64 {
    let mut h = seed ^ 0x9E37_79B9_7F4A_7C15;
    for v in [ix as u64, iy as u64, iz as u64, ch] {
        h ^= v.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h = h.rotate_left(27).wrapping_mul(0x9FB2_1C65_1E98_DF25);
        h ^= h >> 29;
    }
    (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values_never_change() {
        // Changing these changes every seeded frame of the effects using them.
        assert_eq!(mix64(0), 0xe220_a839_7b1d_cdaf);
        assert_eq!(mix64(1), 0x910a_2dec_8902_5cc1);
        assert_eq!(unit(0, 0).to_bits(), 0x3fec_4415_072f_63b9);
        assert_eq!(hash3(1, 2, 3, 4, 5).to_bits(), 0xbfea_2fbc_97c7_872a);
    }

    #[test]
    fn splitmix64_stream_known_values_never_change() {
        // Pins the stream track 25 (Physarum) draws from its seed 6: the
        // particles' initial placement and every sensor draw follow it.
        let mut rng = SplitMix64::new(6);
        assert_eq!(rng.next_u64(), 0xbd64_a5d9_adef_e000);
        assert_eq!(rng.next_u64(), 0x7241_9db2_3951_df99);
        assert_eq!(rng.next_u64(), 0x0e6c_7d03_72aa_2f46);
        assert_eq!(rng.next_u64(), 0x1b04_9812_edd0_da90);
        let mut rng = SplitMix64::new(6);
        assert_eq!(rng.next_f64().to_bits(), 0x3fe7_ac94_bb35_bdfc);
        let mut rng = SplitMix64::new(12345);
        for _ in 0..1000 {
            assert!((0.0..1.0).contains(&rng.next_f64()));
        }
    }

    #[test]
    fn units_are_uniform_in_range() {
        let n = 100_000;
        let mut sum = 0.0;
        let mut buckets = [0usize; 10];
        for i in 0..n {
            let u = unit(42, i);
            assert!((0.0..1.0).contains(&u));
            sum += u;
            buckets[(u * 10.0) as usize] += 1;
        }
        assert!((sum / n as f64 - 0.5).abs() < 0.01);
        assert!(buckets.iter().all(|&b| (b as f64 - 10_000.0).abs() < 500.0));
        for i in -50..50 {
            let v = hash3(7, i, -i, i * 3, 1);
            assert!((-1.0..1.0).contains(&v));
        }
    }
}
