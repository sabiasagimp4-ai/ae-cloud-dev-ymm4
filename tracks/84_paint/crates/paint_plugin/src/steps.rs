//! The whole steps of 1/255 below a blurred picture, without the blur.
//!
//! Along y a wide Gaussian is close to a cubic spline through a few sums, at
//! a tenth of the work. How far the two can be apart is known, and nearly
//! everywhere far less than the distance to the next step; only the others
//! are weighed as the blur says.

/// How a kernel is taken apart: weights of the rows around every `every`-th
/// row, weights of those sums around such a row, the spline between them,
/// and what the kernel has at its ends, for a plain sum.
pub struct Plan {
    pub every: usize,
    /// Offsets `1 - 2 every ..= 2 every - 1`.
    pub near: Vec<f32>,
    /// Offsets `-reach ..= reach`, in sums.
    pub far: Vec<f32>,
    /// For every row between two sums: the weights of the sums around it.
    pub spline: Vec<[f32; 4]>,
    pub end: f32,
    /// Bound of the difference to the kernel, rounding included, for numbers
    /// up to 1; the part that grows with the number of rows apart.
    pub bound: f32,
    pub drift: f32,
}

/// The cubic B-spline.
fn b3(t: f64) -> f64 {
    let t = t.abs();
    if t < 1.0 {
        2.0 / 3.0 - t * t + t * t * t / 2.0
    } else if t < 2.0 {
        let u = 2.0 - t;
        u * u * u / 6.0
    } else {
        0.0
    }
}

/// Unit of rounding.
const U: f64 = 1.0 / (1u64 << 24) as f64;

impl Plan {
    pub fn reach(&self) -> usize {
        self.far.len() / 2
    }

    /// Rows looked at beyond the first and the last one.
    pub fn margin(&self) -> usize {
        (self.reach() + 4) * self.every
    }

    /// For a symmetric kernel of positive weights that falls from its centre
    /// on; none if it is too short for this to be worth it.
    pub fn new(kernel: &[f32]) -> Option<Self> {
        let r = kernel.len() / 2;
        // The kernel ends after four sigma.
        let d = r / 23;
        if d < 2 {
            return None;
        }
        let end = kernel[0];
        let reach = r.div_ceil(d);
        // Fit the sums' weights: least squares over all offsets and rows.
        let ext = (reach + 4) * d;
        let n = reach + 1;
        let width = 2 * ext + 1;
        let want = |i: usize| {
            let i = i as i64 - ext as i64 + r as i64;
            if (0..kernel.len() as i64).contains(&i) {
                kernel[i as usize] as f64 - end as f64
            } else {
                0.0
            }
        };
        let near: Vec<f32> = (1 - 2 * d as i64..2 * d as i64)
            .map(|i| (b3(i as f64 / d as f64) / d as f64) as f32)
            .collect();
        let spline: Vec<[f32; 4]> = (0..d)
            .map(|p| std::array::from_fn(|b| b3(p as f64 / d as f64 + 1.0 - b as f64) as f32))
            .collect();
        // Weight at offset i of the far weight j for the row p: few j each.
        let share = |p: usize, i: usize, out: &mut [f64]| {
            out.fill(0.0);
            let at = i as i64 - ext as i64 + p as i64;
            for (b, &s) in spline[p].iter().enumerate() {
                let first = (at - 2 * d as i64).div_euclid(d as i64) + 1;
                for m in first..first + 4 {
                    let j = m - (b as i64 - 1);
                    let o = at - m * d as i64 + 2 * d as i64 - 1;
                    if j.unsigned_abs() as usize <= reach && (0..near.len() as i64).contains(&o) {
                        out[(j + reach as i64) as usize] += s as f64 * near[o as usize] as f64;
                    }
                }
            }
        };
        let mut row = vec![0.0f64; 2 * reach + 1];
        // Normal equations of the weights at 0..=reach, both sides equal.
        let mut m = vec![vec![0.0f64; n + 1]; n];
        for p in 0..d {
            for i in 0..width {
                share(p, i, &mut row);
                let v = want(i);
                let some: Vec<(usize, f64)> = (0..n)
                    .map(|j| {
                        let a = row[reach + j];
                        (j, if j > 0 { a + row[reach - j] } else { a })
                    })
                    .filter(|a| a.1 != 0.0)
                    .collect();
                for &(j, a) in &some {
                    for &(k, b) in &some {
                        m[j][k] += a * b;
                    }
                    m[j][n] += a * v;
                }
            }
        }
        let half = solve(m)?;
        let far: Vec<f32> = (0..2 * reach + 1)
            .map(|j| half[j.abs_diff(reach)] as f32)
            .collect();
        // The largest sum of differences over the rows.
        let mut most = 0.0f64;
        for p in 0..d {
            let mut sum = 0.0;
            for i in 0..width {
                share(p, i, &mut row);
                let v: f64 = row.iter().zip(&far).map(|(a, &b)| a * b as f64).sum();
                sum += (v - want(i)).abs();
            }
            most = most.max(sum);
        }
        // Rounding: a sum of n products of weights that add up to s is at
        // most (n + 1) U s off, half of it for a symmetric kernel.
        let size: f64 = far.iter().map(|v| v.abs() as f64).sum::<f64>().max(1.0);
        let own = (near.len() + far.len() + 16) as f64 * U * size * 1.1;
        let exact = (kernel.len() as f64 / 2.0 + 4.0) * U * 1.1;
        Some(Self {
            every: d,
            near,
            far,
            spline,
            end,
            bound: ((most + own + exact) * 1.01) as f32,
            drift: (2.0 * kernel.len() as f64 * U * end as f64 * 1.01) as f32,
        })
    }
}

/// Solves the symmetric system `m[..][..n] x = m[..][n]`.
fn solve(mut m: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = m.len();
    for i in 0..n {
        let pivot = (i..n).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
        m.swap(i, pivot);
        if !(m[i][i].abs() > 0.0) {
            return None;
        }
        let (above, below) = m.split_at_mut(i + 1);
        let top = &above[i];
        for row in below {
            let f = row[i] / top[i];
            if f != 0.0 {
                for (a, b) in row.iter_mut().zip(top).skip(i) {
                    *a -= f * b;
                }
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let sum: f64 = (i + 1..n).map(|j| m[i][j] * x[j]).sum();
        x[i] = (m[i][n] - sum) / m[i][i];
    }
    Some(x)
}
