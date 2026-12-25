//! The two streak blurs of rows that are bright nearly everywhere.
//!
//! The effect is `gain * (long + weight * short)`, each blur summed tap by
//! tap in f32: hundreds of ordered additions per value. What reaches the
//! screen is one byte, so here the same blur is computed with a fraction of
//! the taps together with a bound on its distance from the ordered sums. Only
//! where that distance could change a byte are the ordered sums needed.
//!
//! Both kernels are smooth except for the jump at their ends. A smooth kernel
//! is a sum of B-splines at every `step`-th tap: the row is blurred with one
//! B-spline, then summed at that distance. The taps near the ends of the
//! kernels, which the splines leave out, are added one by one.

/// Taps on both sides of a value: (distance, weight).
type Pairs = Vec<(usize, f32)>;

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub struct Streak {
    long: Vec<f32>,
    short: Vec<f32>,
    weight: f32,
    /// The B-spline and the sums of it, distance 0 first.
    spline: Pairs,
    nodes: Pairs,
    rest: Pairs,
    /// Largest relative distance from the ordered sums.
    error: f32,
}

/// Values computed side by side.
const BLOCK: usize = 64;

impl Streak {
    /// `long + weight * short`, two kernels of `gaussian_kernel` for these
    /// sigmas. `None` if they are too short to gain anything.
    pub fn new(sigmas: [f64; 2], long: &[f32], short: &[f32], weight: f32) -> Option<Self> {
        let reach = long.len() / 2;
        // Twice the step: 16 times the error of the splines.
        let step = ((reach as f64 / 8.0).sqrt() as usize).min((sigmas[1] / 4.0) as usize);
        if step < 2 || short.len() > long.len() {
            return None;
        }
        let kernels = [(sigmas[0], long, 1.0), (sigmas[1], short, weight as f64)];
        let side = |k: &[f32], i: usize| k.get(k.len() / 2 + i).map_or(0.0, |&v| v as f64);
        let mut nodes = vec![0.0f64; reach / step + 1];
        let mut exact = vec![0.0f64; reach + 1];
        for (sigma, k, weight) in kernels {
            // Splines that end inside the kernel.
            let count = ((k.len() / 2 + 1) / step).saturating_sub(1);
            for (j, node) in nodes.iter_mut().enumerate().take(count) {
                *node += weight * side(k, 0) * node_of_gaussian((j * step) as f64, sigma, step);
            }
            for (i, e) in exact.iter_mut().enumerate() {
                *e += weight * side(k, i);
            }
        }
        let spline: Vec<f64> = (0..2 * step)
            .map(|i| b_spline(i as f64 / step as f64))
            .collect();
        // In f32, as the row sees them.
        let pairs = |v: &[f64], step: usize| -> Pairs {
            let v = v.iter().enumerate().map(|(i, &v)| (i * step, v as f32));
            v.filter(|v| v.0 == 0 || v.1 != 0.0).collect()
        };
        let (spline, nodes) = (pairs(&spline, 1), pairs(&nodes, step));
        let mut fit = vec![0.0f64; reach + 1];
        for &(at, node) in &nodes {
            for &(d, v) in &spline {
                let v = v as f64 * node as f64;
                // Both sides of the spline, of the kernel's both sides.
                let mut add = |i: usize| fit[i] += v;
                add(at + d);
                if d > 0 && at >= d {
                    add(at - d);
                }
                if at > 0 && d >= at {
                    add(d - at);
                }
            }
        }
        // Largest error, and the largest sum of the terms' magnitudes, both
        // relative to the kernel.
        let (mut off, mut size) = (0.0f64, 0.0f64);
        let mut rest: Pairs = vec![(0, 0.0)];
        for (i, (&e, &f)) in exact.iter().zip(&fit).enumerate() {
            let mut left = e - f;
            let mut add = 0.0f32;
            if left.abs() > 2e-5 * e {
                add = left as f32;
                left -= add as f64;
                if i == 0 {
                    rest[0].1 = add;
                } else {
                    rest.push((i, add));
                }
            }
            off = off.max(left.abs() / e);
            size = size.max((f + add.abs() as f64) / e);
        }
        // Every f32 operation is off by at most 2^-24 of its result.
        let unit = 2.0f64.powi(-24);
        let sums = |n: usize| (n + 8) as f64 * unit;
        let terms = spline.len() + nodes.len() + rest.len();
        let error = 1.01 * (off + size * sums(terms) + sums(long.len())) + 8.0 * unit;
        (error < 2e-4).then(|| Streak {
            long: long.to_vec(),
            short: short.to_vec(),
            weight,
            spline,
            nodes,
            rest,
            error: error as f32,
        })
    }

    /// Whether [`Self::approach`] is faster than the ordered sums for a row
    /// of `w` values, `active` of them not zero.
    pub fn pays(&self, active: usize, w: usize) -> bool {
        let taps = self.long.len() + self.short.len();
        let pairs = self.spline.len() + self.nodes.len() + self.rest.len();
        w >= BLOCK && active * 4 * taps > w * (3 * pairs + taps / 10 + 60)
    }

    /// Values around a row that its blur reads.
    fn pad(&self) -> usize {
        self.long.len() / 2
    }

    /// The room `pad` needs for rows of `w` values.
    pub fn room(&self, w: usize) -> usize {
        2 * (w + 2 * self.pad() + BLOCK)
    }

    /// Replaces a row (no negative values) by nearly its streak times
    /// `gain`; `pad` receives the row with its edges repeated.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub fn approach(&self, gain: f32, pad: &mut [f32], row: &mut [f32]) {
        let (w, reach) = (row.len(), self.pad());
        let (padded, smooth) = pad.split_at_mut(w + 2 * reach + BLOCK);
        padded[..reach].fill(row[0]);
        padded[reach..reach + w].copy_from_slice(row);
        padded[reach + w..].fill(row[w - 1]);
        let far = self.nodes.last().map_or(0, |n| n.0);
        // The spline reaches no further than the kernel.
        let smooth = &mut smooth[..w + 2 * far];
        sum_pairs::<false>(padded, reach - far, &self.spline, smooth);
        sum_pairs::<false>(smooth, far, &self.nodes, row);
        sum_pairs::<true>(padded, reach, &self.rest, row);
        for v in row {
            *v *= gain;
        }
    }

    /// Replaces the values of `add`, computed by [`Self::approach`], by the
    /// ordered sums wherever `byte(lin + (add + bokeh * glow))` could come
    /// out differently.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub fn settle(
        &self,
        table: &super::rows::Quantizer,
        lin: &[f32],
        glow: Option<&[f32]>,
        [gain, bokeh]: [f32; 2],
        padded: &[f32],
        marks: &mut Vec<usize>,
        add: &mut [f32],
    ) {
        use std::arch::x86_64::*;
        let w = add.len();
        assert!(w >= 8 && lin.len() >= w && glow.is_none_or(|g| g.len() >= w));
        let set = |v: f32| _mm256_set1_ps(v);
        let (up, down) = (set(1.0 + self.error), set(1.0 - self.error));
        // Below this no product keeps its relative precision.
        let least = set(1e-30);
        marks.clear();
        let mut x = 0;
        while x < w {
            let at = x.min(w - 8);
            // SAFETY: eight values from `at` on, in all three.
            let (l, a, g) = unsafe {
                let glow = glow.map(|g| _mm256_loadu_ps(g.as_ptr().add(at)));
                (
                    _mm256_loadu_ps(lin.as_ptr().add(at)),
                    _mm256_loadu_ps(add.as_ptr().add(at)),
                    glow.map(|g| _mm256_mul_ps(set(bokeh), g)),
                )
            };
            // Rounding keeps the order of sums.
            let value = |a: __m256| {
                let a = match g {
                    Some(g) => _mm256_add_ps(a, g),
                    None => a,
                };
                _mm256_add_ps(l, a)
            };
            let low = _mm256_max_ps(
                _mm256_setzero_ps(),
                _mm256_sub_ps(_mm256_mul_ps(a, down), least),
            );
            let low = table.bytes(value(low));
            let high = table.bytes(value(_mm256_add_ps(_mm256_mul_ps(a, up), least)));
            if _mm256_movemask_epi8(_mm256_cmpeq_epi32(low, high)) != -1 {
                marks.push(at);
            }
            x += 8;
        }
        for at in marks.chunks(8) {
            let long = ordered(padded, &self.long, self.pad(), at);
            let short = ordered(padded, &self.short, self.pad(), at);
            for ((&at, long), short) in at.iter().zip(long).zip(short) {
                let sum = _mm256_add_ps(long, _mm256_mul_ps(set(self.weight), short));
                // SAFETY: `at` is at most w - 8.
                unsafe {
                    _mm256_storeu_ps(add.as_mut_ptr().add(at), _mm256_mul_ps(set(gain), sum));
                }
            }
        }
    }
}

/// The sums `0 + k[0] a + k[1] b + ..` of eight values from each of `at`
/// (at most eight) on.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn ordered(
    padded: &[f32],
    kernel: &[f32],
    pad: usize,
    at: &[usize],
) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;
    let mut sums = [_mm256_setzero_ps(); 8];
    let first: [usize; 8] =
        std::array::from_fn(|j| at.get(j).unwrap_or(&at[0]) + pad - kernel.len() / 2);
    assert!(first.iter().all(|x| x + kernel.len() + 7 <= padded.len()));
    for (i, k) in kernel.iter().enumerate() {
        let k = _mm256_broadcast_ss(k);
        for (sum, x) in sums.iter_mut().zip(first) {
            // SAFETY: checked above.
            let v = unsafe { _mm256_loadu_ps(padded.as_ptr().add(x + i)) };
            *sum = _mm256_add_ps(*sum, _mm256_mul_ps(k, v));
        }
    }
    sums
}

/// `out[x]` is (or, with `ADD`, grows by) the first tap times
/// `src[from + x]` and every other one times the sum of the two values at its
/// distance. At least `BLOCK` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sum_pairs<const ADD: bool>(src: &[f32], from: usize, taps: &[(usize, f32)], out: &mut [f32]) {
    use std::arch::x86_64::*;
    const N: usize = BLOCK / 8;
    let w = out.len();
    let far = taps.iter().map(|t| t.0).max().unwrap_or(0);
    assert!(w >= BLOCK && from >= far && from + w + far <= src.len() && taps[0].0 == 0);
    // What the last block shares with the one before it must be read first.
    let last: [f32; BLOCK] = std::array::from_fn(|i| out[w - BLOCK + i]);
    let mut x = 0;
    while x < w {
        let at = x.min(w - BLOCK);
        // SAFETY: every index is within the bounds checked above.
        unsafe {
            let p = src.as_ptr().add(from + at);
            let k = _mm256_set1_ps(taps[0].1);
            let start = if at < x {
                last.as_ptr()
            } else {
                out.as_ptr().add(at)
            };
            let mut sums = [_mm256_setzero_ps(); N];
            for (j, sum) in sums.iter_mut().enumerate() {
                *sum = _mm256_mul_ps(k, _mm256_loadu_ps(p.add(8 * j)));
                if ADD {
                    *sum = _mm256_add_ps(_mm256_loadu_ps(start.add(8 * j)), *sum);
                }
            }
            for &(d, k) in &taps[1..] {
                let k = _mm256_set1_ps(k);
                for (j, sum) in sums.iter_mut().enumerate() {
                    let a = _mm256_loadu_ps(p.sub(d).add(8 * j));
                    let v = _mm256_add_ps(a, _mm256_loadu_ps(p.add(d + 8 * j)));
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(k, v));
                }
            }
            for (j, sum) in sums.into_iter().enumerate() {
                _mm256_storeu_ps(out.as_mut_ptr().add(at + 8 * j), sum);
            }
        }
        x += BLOCK;
    }
}

/// The cubic B-spline with knots at the integers.
fn b_spline(t: f64) -> f64 {
    let t = t.abs();
    if t < 1.0 {
        2.0 / 3.0 - t * t + t * t * t / 2.0
    } else if t < 2.0 {
        (2.0 - t).powi(3) / 6.0
    } else {
        0.0
    }
}

/// How much of the B-spline `step` wide at `x` a sum of them needs to be
/// `exp(-x^2 / 2 sigma^2)`. In frequencies that is the Gaussian divided by
/// sinc^4; three terms of that series, as derivatives.
fn node_of_gaussian(x: f64, sigma: f64, step: usize) -> f64 {
    let t2 = (x / sigma).powi(2);
    let q = (step as f64 / sigma).powi(2);
    let second = t2 - 1.0;
    let fourth = t2 * t2 - 6.0 * t2 + 3.0;
    let sixth = t2 * t2 * t2 - 15.0 * t2 * t2 + 45.0 * t2 - 15.0;
    let series =
        1.0 - q / 6.0 * second + q * q * 11.0 / 720.0 * fourth - q * q * q * 31.0 / 30240.0 * sixth;
    (-t2 / 2.0).exp() * series
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use ae_plugin_kit::imaging::gaussian_kernel;

    /// The bound holds for flat, noisy and mostly dark rows, and only few
    /// values need the ordered sums.
    #[test]
    fn stays_within_its_error() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for (length, w) in [
            (28.0, 64),
            (55.0, 65),
            (55.0, 1003),
            (200.0, 700),
            (500.0, 1920),
        ] {
            let sigmas = [length, length * 16.0 / 55.0];
            let [long, short] = sigmas.map(gaussian_kernel);
            let streak = Streak::new(sigmas, &long, &short, 0.5).unwrap();
            assert!(
                streak.error < 6e-5 + long.len() as f32 * 1.3e-7,
                "{length}: {}",
                streak.error
            );
            let mut seed = 1u32;
            for kind in 0..4 {
                let row: Vec<f32> = (0..w)
                    .map(|x| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let v = (seed >> 8) as f32 / (1 << 24) as f32;
                        match kind {
                            0 => 1.0,
                            1 => v,
                            2 if seed % 64 != 0 => 0.0,
                            2 => v * v * v,
                            _ => (x % 97 == 0) as u8 as f32,
                        }
                    })
                    .collect();
                let mut near = row.clone();
                let mut pad = vec![0.0; streak.room(w)];
                // SAFETY: AVX2 is present.
                unsafe { streak.approach(0.7, &mut pad, &mut near) };
                for (x, near) in near.into_iter().enumerate() {
                    let sum = |k: &[f32]| {
                        let r = k.len() / 2;
                        let taps = k.iter().enumerate();
                        taps.fold(0.0f32, |acc, (i, k)| {
                            acc + k * row[(x + i).saturating_sub(r).min(w - 1)]
                        })
                    };
                    let exact = 0.7 * (sum(&long) + 0.5 * sum(&short));
                    let off = (exact - near).abs();
                    assert!(
                        off <= near * streak.error,
                        "{length} {kind} {x}: {exact} {near}"
                    );
                }
            }
        }
    }
}
