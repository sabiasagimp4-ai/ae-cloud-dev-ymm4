//! Building blocks for Kuwahara-type filters with a per-pixel size.
//!
//! Square windows (classic Kuwahara):
//! - [`Sat`]: summed-area table with `CH` f64 channels; any box sum costs
//!   four reads, so a pixel costs the same for every size. Boxes are clipped
//!   to the image (no padding values are invented).
//! - [`kuwahara`] / [`quadrants`]: the four (nx+1) x (ny+1) quadrants sharing a
//!   pixel, each mean weighted by `((v_min + EPS) / (v + EPS))^sharpness`
//!   ([`blend`]); the caller says how a region's variance follows from its
//!   channel means. `sharpness = 0` averages the regions, a large value picks
//!   the flattest one.
//! - [`interpolate_size`] / [`interpolate_size2`]: a fractional size as the mix
//!   of the neighbouring integer sizes, so sizes animate smoothly.
//!
//! Round and elliptical windows (eight overlapping sectors) are in
//! [`crate::sector`]; they share [`blend`].
//!
//! Only +, -, *, /, sqrt and integer powers are used (no libm calls): results
//! are bit-identical on every platform and compiler target, which keeps a
//! native preview and the plug-in identical.

// Channel loops index several arrays at once.
#![allow(clippy::needless_range_loop)]

use ae_plugin_kit::parallel::for_each_row_chunk;

/// Variance floor of the region weights (normalized units; ~ 1/300 sigma).
pub const EPS: f64 = 1e-5;

/// Summed-area table with `CH` f64 channels, (w + 1) x (h + 1) entries.
pub struct Sat<const CH: usize> {
    width: usize,
    height: usize,
    data: Vec<[f64; CH]>,
}

impl<const CH: usize> Sat<CH> {
    /// `value(i)` gives the channels of pixel `i` (row-major).
    pub fn build(width: usize, height: usize, value: impl Fn(usize) -> [f64; CH] + Sync) -> Self {
        Self::build_with_workers(width, height, 1, value)
    }

    /// [`Sat::build`] on up to `workers` threads. Bit-identical to the serial
    /// build: rows are prefix-summed in parallel, then each cell becomes
    /// `above + row prefix`, the same operations in the same order.
    pub fn build_with_workers(
        width: usize,
        height: usize,
        workers: usize,
        value: impl Fn(usize) -> [f64; CH] + Sync,
    ) -> Self {
        let stride = width + 1;
        let mut data = vec![[0.0f64; CH]; stride * (height + 1)];
        if width > 0 && height > 0 {
            // Row prefix sums into rows 1..=h.
            for_each_row_chunk(&mut data[stride..], stride, workers, |first_row, chunk| {
                for (r, row) in chunk.chunks_exact_mut(stride).enumerate() {
                    let y = first_row + r;
                    let mut acc = [0.0f64; CH];
                    for x in 0..width {
                        let v = value(y * width + x);
                        for c in 0..CH {
                            acc[c] += v[c];
                        }
                        row[x + 1] = acc;
                    }
                }
            });
            // Accumulate downwards; each worker owns a band of columns, so
            // every cell is still `above + row prefix`.
            accumulate_columns(&mut data, width, height, workers);
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Clipped bounds `(x0, y0, x1, y1)` (exclusive end) or `None` if empty.
    #[inline]
    fn clip(&self, x0: isize, y0: isize, x1: isize, y1: isize) -> Option<[usize; 4]> {
        let x0 = x0.max(0) as usize;
        let y0 = y0.max(0) as usize;
        let x1 = (x1 + 1).clamp(0, self.width as isize) as usize;
        let y1 = (y1 + 1).clamp(0, self.height as isize) as usize;
        (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
    }

    /// Sum over the inclusive rectangle, clipped to the image, and the pixel
    /// count of the clipped rectangle (0 when nothing is left).
    pub fn sum(&self, x0: isize, y0: isize, x1: isize, y1: isize) -> ([f64; CH], f64) {
        self.sum_of(x0, y0, x1, y1, std::array::from_fn(|i| i))
    }

    /// Like [`Sat::sum`] for the channels `idx` only.
    #[inline]
    pub fn sum_of<const K: usize>(
        &self,
        x0: isize,
        y0: isize,
        x1: isize,
        y1: isize,
        idx: [usize; K],
    ) -> ([f64; K], f64) {
        let Some([x0, y0, x1, y1]) = self.clip(x0, y0, x1, y1) else {
            return ([0.0; K], 0.0);
        };
        let stride = self.width + 1;
        let a = &self.data[y0 * stride + x0];
        let b = &self.data[y0 * stride + x1];
        let c = &self.data[y1 * stride + x0];
        let d = &self.data[y1 * stride + x1];
        let out = std::array::from_fn(|k| {
            let i = idx[k];
            (d[i] - b[i]) - (c[i] - a[i])
        });
        (out, ((x1 - x0) * (y1 - y0)) as f64)
    }
}

/// `data[y][x] = data[y - 1][x] + data[y][x]` for rows 1..=height and columns
/// 1..=width of a (width + 1)-wide table, columns split among `workers`.
fn accumulate_columns<const CH: usize>(
    data: &mut [[f64; CH]],
    width: usize,
    height: usize,
    workers: usize,
) {
    struct Shared<T>(*mut T);
    // SAFETY: each thread below writes a disjoint set of columns.
    unsafe impl<T> Sync for Shared<T> {}
    let stride = width + 1;
    assert!(data.len() >= stride * (height + 1));
    let band = |base: &Shared<[f64; CH]>, x0: usize, x1: usize| {
        for y in 1..=height {
            for x in x0..x1 {
                // SAFETY: indices are in bounds (asserted above) and no other
                // thread touches columns x0..x1.
                unsafe {
                    let a = *base.0.add((y - 1) * stride + x);
                    let cell = &mut *base.0.add(y * stride + x);
                    for c in 0..CH {
                        cell[c] += a[c];
                    }
                }
            }
        }
    };
    let base = Shared(data.as_mut_ptr());
    let workers = workers.clamp(1, width.max(1));
    if workers == 1 {
        band(&base, 1, width + 1);
        return;
    }
    let per = width.div_ceil(workers);
    ae_plugin_kit::scoped::scope(|scope| {
        for t in 0..workers {
            let x0 = 1 + t * per;
            let x1 = (1 + (t + 1) * per).min(width + 1);
            if x0 >= x1 {
                continue;
            }
            let (base, band) = (&base, &band);
            scope.spawn(move || band(base, x0, x1));
        }
    });
}

/// `base^exp` by repeated multiplication (no libm).
pub fn powi(mut base: f64, mut exp: u32) -> f64 {
    let mut acc = 1.0;
    while exp > 0 {
        if exp & 1 == 1 {
            acc *= base;
        }
        base *= base;
        exp >>= 1;
    }
    acc
}

/// Weighted mean of the region means: weight `((v_min + EPS) / (v + EPS))^k`.
/// `vars` must be >= 0 and finite.
pub fn blend<const CH: usize>(means: &[[f64; CH]], vars: &[f64], sharpness: u32) -> [f64; CH] {
    let vmin = vars.iter().copied().fold(f64::INFINITY, f64::min);
    let mut acc = [0.0f64; CH];
    let mut total = 0.0;
    for (m, &v) in means.iter().zip(vars) {
        let w = powi((vmin + EPS) / (v + EPS), sharpness);
        total += w;
        for c in 0..CH {
            acc[c] += m[c] * w;
        }
    }
    acc.map(|v| v / total)
}

/// Kuwahara over four quadrants of pixel `(x, y)`, `nx` pixels wide and `ny`
/// high beyond the pixel (both >= 1). `sum(x0, y0, x1, y1)` returns the channel
/// sums of an inclusive rectangle and its (clipped) pixel count; every
/// quadrant contains the pixel, so none is empty. `variance(means)` is a
/// quadrant's variance computed from its channel means.
pub fn quadrants<const K: usize>(
    x: usize,
    y: usize,
    nx: usize,
    ny: usize,
    sharpness: u32,
    sum: impl Fn(isize, isize, isize, isize) -> ([f64; K], f64),
    variance: impl Fn(&[f64; K]) -> f64,
) -> [f64; K] {
    let (x, y, nx, ny) = (x as isize, y as isize, nx as isize, ny as isize);
    let quads = [
        (x - nx, y - ny, x, y),
        (x, y - ny, x + nx, y),
        (x - nx, y, x, y + ny),
        (x, y, x + nx, y + ny),
    ];
    let mut means = [[0.0f64; K]; 4];
    let mut vars = [0.0f64; 4];
    for (q, &(x0, y0, x1, y1)) in quads.iter().enumerate() {
        let (s, count) = sum(x0, y0, x1, y1);
        means[q] = std::array::from_fn(|i| s[i] / count);
        vars[q] = variance(&means[q]).max(0.0);
    }
    blend(&means, &vars, sharpness)
}

/// [`quadrants`] over every channel of `sat`, square windows of size `n`.
pub fn kuwahara<const CH: usize>(
    sat: &Sat<CH>,
    x: usize,
    y: usize,
    n: usize,
    sharpness: u32,
    variance: impl Fn(&[f64; CH]) -> f64,
) -> [f64; CH] {
    quadrants(
        x,
        y,
        n,
        n,
        sharpness,
        |a, b, c, d| sat.sum(a, b, c, d),
        variance,
    )
}

/// Result at a fractional `size > 0`: `at(floor)` mixed linearly with
/// `at(floor + 1)` (`at(0)` is usually the pixel itself).
pub fn interpolate_size<const N: usize>(size: f64, at: impl Fn(usize) -> [f64; N]) -> [f64; N] {
    let n0 = size.floor() as usize;
    let t = size - n0 as f64;
    let a = at(n0);
    if t > 0.0 {
        let b = at(n0 + 1);
        std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
    } else {
        a
    }
}

/// Two sizes (horizontal, vertical; they differ when the host renders at a
/// different downsampling per axis). Equal sizes give exactly
/// `interpolate_size(sx, |n| at(n, n))`; otherwise the four neighbouring
/// integer pairs are mixed bilinearly.
pub fn interpolate_size2<const N: usize>(
    sx: f64,
    sy: f64,
    at: impl Fn(usize, usize) -> [f64; N],
) -> [f64; N] {
    if sx == sy {
        return interpolate_size(sx, |n| at(n, n));
    }
    let lerp = |a: [f64; N], b: [f64; N], t: f64| -> [f64; N] {
        if t > 0.0 {
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
        } else {
            a
        }
    };
    let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
    let (tx, ty) = (sx - x0 as f64, sy - y0 as f64);
    let row = |y: usize| {
        let a = at(x0, y);
        if tx > 0.0 {
            lerp(a, at(x0 + 1, y), tx)
        } else {
            a
        }
    };
    let top = row(y0);
    if ty > 0.0 {
        lerp(top, row(y0 + 1), ty)
    } else {
        top
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_sums_are_clipped() {
        // 3 x 2 image, value = index
        let sat = Sat::<1>::build(3, 2, |i| [i as f64]);
        assert_eq!(sat.sum(0, 0, 2, 1), ([15.0], 6.0));
        assert_eq!(sat.sum(1, 1, 1, 1), ([4.0], 1.0));
        assert_eq!(sat.sum(-5, -5, 0, 0), ([0.0], 1.0));
        assert_eq!(sat.sum(2, 0, 9, 9), ([7.0], 2.0));
        assert_eq!(sat.sum(5, 5, 9, 9), ([0.0], 0.0));
        let sat = Sat::<3>::build(3, 2, |i| [i as f64, 1.0, 10.0 * i as f64]);
        assert_eq!(sat.sum_of(0, 0, 2, 1, [2, 0]), ([150.0, 15.0], 6.0));
    }

    #[test]
    fn parallel_build_is_bit_identical() {
        let (w, h) = (37, 53);
        let v = |i: usize| [(i as f64 * 0.37).sin(), (i as f64).sqrt()];
        let serial = Sat::<2>::build(w, h, v);
        for workers in [2, 3, 8] {
            let par = Sat::<2>::build_with_workers(w, h, workers, v);
            let bits =
                |s: &Sat<2>| -> Vec<u64> { s.data.iter().flatten().map(|x| x.to_bits()).collect() };
            assert_eq!(bits(&serial), bits(&par));
        }
        let empty = Sat::<1>::build_with_workers(0, 4, 4, |_| [1.0]);
        assert_eq!(empty.sum(0, 0, 3, 3), ([0.0], 0.0));
    }

    #[test]
    fn powi_matches_repeated_multiplication() {
        assert_eq!(powi(0.5, 0), 1.0);
        assert_eq!(powi(0.5, 3), 0.125);
        assert_eq!(powi(3.0, 5), 243.0);
    }

    #[test]
    fn kuwahara_picks_the_flat_side_of_an_edge() {
        // Left 0, right 1; pixel on the right edge column: flat quadrants
        // (right side) win with a high sharpness.
        let (w, h) = (8, 5);
        let v = |i: usize| if i % w < 4 { 0.0 } else { 1.0 };
        let sat = Sat::<2>::build(w, h, |i| [v(i), v(i) * v(i)]);
        let var = |m: &[f64; 2]| m[1] - m[0] * m[0];
        let r = kuwahara(&sat, 4, 2, 2, 16, var);
        assert!((r[0] - 1.0).abs() < 1e-9);
        let l = kuwahara(&sat, 3, 2, 2, 16, var);
        assert!(l[0].abs() < 1e-9);
        // sharpness 0: plain mean of the four quadrant means
        let m = kuwahara(&sat, 4, 2, 2, 0, var);
        assert!(m[0] > 0.5 && m[0] < 1.0);
    }

    #[test]
    fn rectangular_quadrants() {
        // value = x; quadrants 1 wide and 3 high around (2, 3): means of x
        // are 1.5 (left) and 2.5 (right), sharpness 0 averages to 2.
        let sat = Sat::<2>::build(5, 7, |i| [(i % 5) as f64, 0.0]);
        let r = quadrants(2, 3, 1, 3, 0, |a, b, c, d| sat.sum(a, b, c, d), |_| 0.0);
        assert_eq!(r[0], 2.0);
    }

    #[test]
    fn interpolation() {
        let at = |n: usize| [n as f64 * 10.0];
        assert_eq!(interpolate_size(2.0, at), [20.0]);
        assert_eq!(interpolate_size(2.25, at), [22.5]);
        assert_eq!(interpolate_size(0.5, at), [5.0]);
        let at2 = |x: usize, y: usize| [x as f64 * 10.0 + y as f64];
        assert_eq!(interpolate_size2(2.5, 2.5, at2), [27.5]);
        assert_eq!(interpolate_size2(2.5, 1.0, at2), [26.0]);
        assert_eq!(interpolate_size2(2.0, 1.5, at2), [21.5]);
    }
}
