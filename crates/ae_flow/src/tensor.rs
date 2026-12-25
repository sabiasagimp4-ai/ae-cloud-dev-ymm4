//! The tangents of [`ae_kuwahara::sector::orientations`], bit for bit: the
//! same Sobel gradients and the same two summed area tables with the sums in
//! the same order. Only the tangents are computed here, and the three tensor
//! components lie apart, row by row, so that all loops but the prefix sums
//! run on whole vectors.

use crate::is_unit;
use ae_plugin_kit::parallel::{for_each_row_range, new_rows};
use ae_plugin_kit::simd::with_avx2;
use std::sync::atomic::{AtomicBool, Ordering};

/// Values that fit the L1 cache with the row above.
const BAND: usize = 1024;

/// The tangents with a border of one repeated pixel, and whether all of them
/// are [`is_unit`].
pub(crate) fn tangents<const CH: usize>(
    width: usize,
    height: usize,
    radius: usize,
    workers: usize,
    value: impl Fn(usize) -> [f64; CH] + Sync,
) -> (Vec<[f64; 2]>, bool) {
    if width == 0 || height == 0 {
        return (Vec::new(), true);
    }
    let (w, h, r) = (width, height, radius);
    // SAFETY: each closure writes the three rows it is given.
    let first = unsafe {
        Table::new(w, h, workers, |y0, rows, buffer| {
            sobel(w, h, y0, rows, buffer, &value)
        })
    };
    // SAFETY: as above.
    let second = unsafe {
        Table::new(w, h, workers, |y0, rows, _| {
            for (i, row) in rows.chunks_exact_mut(3 * w).enumerate() {
                first.box_mean(y0 + i, r, row);
            }
        })
    };
    drop(first);
    let stride = w + 2;
    let unit = AtomicBool::new(true);
    // SAFETY: every element of a row is written.
    let t = unsafe {
        new_rows(stride * (h + 2), stride, 16, workers, |y0, rows| {
            with_avx2(|| {
                let mut mean = vec![0.0; 3 * w];
                let mut all = true;
                for (i, row) in rows.chunks_exact_mut(stride).enumerate() {
                    let y = (y0 + i).clamp(1, h) - 1;
                    second.box_mean(y, r, &mut mean);
                    let (e, fg) = mean.split_at(w);
                    let (f, g) = fg.split_at(w);
                    for (((t, &e), &f), &g) in row[1..=w].iter_mut().zip(e).zip(f).zip(g) {
                        *t = tangent(e, f, g);
                    }
                    all &= row[1..=w].iter().fold(true, |all, t| all & is_unit(t));
                    row[0] = row[1];
                    row[w + 1] = row[w];
                }
                if !all {
                    unit.store(false, Ordering::Relaxed);
                }
            });
        })
    };
    (t, unit.into_inner())
}

/// The structure tensor of rows `y0 ..`: per row all `e`, all `f`, all `g`.
fn sobel<const CH: usize>(
    w: usize,
    h: usize,
    y0: usize,
    rows: &mut [f64],
    buffer: &mut Vec<f64>,
    value: &impl Fn(usize) -> [f64; CH],
) {
    // The values of three image rows, apart by channel, edges repeated.
    let line = w + 2;
    let size = CH * line;
    buffer.resize(3 * size, 0.0);
    let load = |buffer: &mut [f64], y: usize| {
        let to = &mut buffer[(y % 3) * size..][..size];
        // Row 0 and row h + 1 are the edges once more.
        let y = y.clamp(1, h) - 1;
        for x in 0..w {
            let v = value(y * w + x);
            for c in 0..CH {
                to[c * line + x + 1] = v[c];
            }
        }
        for c in 0..CH {
            to[c * line] = to[c * line + 1];
            to[c * line + w + 1] = to[c * line + w];
        }
    };
    load(buffer, y0);
    load(buffer, y0 + 1);
    for (i, row) in rows.chunks_exact_mut(3 * w).enumerate() {
        let y = y0 + i;
        load(buffer, y + 2);
        row.fill(0.0);
        let (e, fg) = row.split_at_mut(w);
        let (f, g) = fg.split_at_mut(w);
        for c in 0..CH {
            let line = |y: usize| &buffer[(y % 3) * size + c * line..][..w + 2];
            let (a, b, d) = (line(y), line(y + 1), line(y + 2));
            for x in 0..w {
                let gx = (a[x + 2] + 2.0 * b[x + 2] + d[x + 2]) - (a[x] + 2.0 * b[x] + d[x]);
                let gy = (d[x] + 2.0 * d[x + 1] + d[x + 2]) - (a[x] + 2.0 * a[x + 1] + a[x + 2]);
                let (gx, gy) = (gx * 0.25, gy * 0.25);
                e[x] += gx * gx;
                f[x] += gx * gy;
                g[x] += gy * gy;
            }
        }
    }
}

/// The tangent of `Orientation::from_tensor`. Its anisotropy can only be NaN
/// where the larger eigenvalue is infinite, and so is the tangent then, or
/// the smaller one is NaN, which makes it 0: it never decides anything.
#[inline(always)]
fn tangent(e: f64, f: f64, g: f64) -> [f64; 2] {
    let d = ((e - g) * (e - g) + 4.0 * f * f).sqrt();
    let l1 = 0.5 * (e + g + d);
    let (tx, ty) = (l1 - e, -f);
    let len = (tx * tx + ty * ty).sqrt();
    let (c, s) = (tx / len, ty / len);
    let finite = c.abs() <= f64::MAX && s.abs() <= f64::MAX;
    // Without a direction: across the larger gradient.
    let flat = !(len > 0.0);
    let up = flat && e > g;
    [
        if up {
            0.0
        } else if flat || !finite {
            1.0
        } else {
            c
        },
        if up {
            1.0
        } else if flat || !finite {
            0.0
        } else {
            s
        },
    ]
}

/// Summed area tables of three components: rows of `3 * (w + 1)` values, the
/// first row and each component's first value are 0.
struct Table {
    w: usize,
    h: usize,
    data: Vec<f64>,
}

impl Table {
    /// `fill(y0, rows, buffer)` writes rows `y0 ..` of `3 * w` values each.
    ///
    /// # Safety
    /// It must write all of them.
    unsafe fn new(
        w: usize,
        h: usize,
        workers: usize,
        fill: impl Fn(usize, &mut [f64], &mut Vec<f64>) + Sync,
    ) -> Self {
        let n = w + 1;
        let stride = 3 * n;
        // Each row's prefix sums first, then the sums down the columns: the
        // order of `ae_kuwahara::kuwahara::Sat`.
        let mut data = new_rows(stride * (h + 1), stride, 16, workers, |y0, rows| {
            with_avx2(|| {
                let rows = if y0 == 0 {
                    let (zero, rows) = rows.split_at_mut(stride);
                    zero.fill(0.0);
                    rows
                } else {
                    rows
                };
                let mut plain = vec![0.0; 3 * w];
                let mut buffer = Vec::new();
                for (i, row) in rows.chunks_exact_mut(stride).enumerate() {
                    fill(y0.max(1) - 1 + i, &mut plain, &mut buffer);
                    prefix_sums(&plain, row, w);
                }
            })
        });
        let columns = Columns(data.as_mut_ptr());
        for_each_row_range(stride.div_ceil(BAND), workers, |bands| {
            let from = bands.start * BAND;
            let n = (bands.end * BAND).min(stride) - from;
            with_avx2(|| {
                for y in 1..h {
                    // SAFETY: no other thread touches these columns.
                    let (above, row) = unsafe {
                        let above = columns.at(y * stride + from);
                        (
                            std::slice::from_raw_parts(above, n),
                            std::slice::from_raw_parts_mut(above.add(stride), n),
                        )
                    };
                    for (v, a) in row.iter_mut().zip(above) {
                        *v += *a;
                    }
                }
            })
        });
        Self { w, h, data }
    }

    /// The means of the boxes of `radius` around the pixels of row `y`,
    /// clipped to the image: `3 * w` values.
    #[inline(always)]
    fn box_mean(&self, y: usize, radius: usize, out: &mut [f64]) {
        let (w, r) = (self.w, radius.min(self.w));
        let n = w + 1;
        let (y0, y1) = (y.saturating_sub(radius), (y + radius + 1).min(self.h));
        let rows = (y1 - y0) as f64;
        // Pixels whose boxes are not clipped at the sides.
        let inner = r..w.saturating_sub(r).max(r);
        for (c, out) in out.chunks_exact_mut(w).enumerate() {
            let above = &self.data[(3 * y0 + c) * n..][..n];
            let below = &self.data[(3 * y1 + c) * n..][..n];
            let mean = |x0: usize, x1: usize| {
                let sum = (below[x1] - above[x1]) - (below[x0] - above[x0]);
                sum / ((x1 - x0) as f64 * rows)
            };
            for x in (0..inner.start.min(w)).chain(inner.end..w) {
                out[x] = mean(x.saturating_sub(r), (x + r + 1).min(w));
            }
            if inner.is_empty() {
                continue;
            }
            let count = (2 * r + 1) as f64 * rows;
            let k = inner.len();
            let (b, d) = (&above[2 * r + 1..][..k], &below[2 * r + 1..][..k]);
            let (a, c) = (&above[..k], &below[..k]);
            let out = &mut out[inner.clone()][..k];
            for x in 0..k {
                out[x] = ((d[x] - b[x]) - (c[x] - a[x])) / count;
            }
        }
    }
}

/// Values shared between threads that write different columns.
struct Columns(*mut f64);
// SAFETY: see its use.
unsafe impl Sync for Columns {}

impl Columns {
    fn at(&self, i: usize) -> *mut f64 {
        self.0.wrapping_add(i)
    }
}

/// The prefix sums of the three thirds of `v`, each behind a 0.
#[inline(always)]
fn prefix_sums(v: &[f64], out: &mut [f64], w: usize) {
    let (e, fg) = v.split_at(w);
    let (f, g) = fg.split_at(w);
    let (oe, ofg) = out.split_at_mut(w + 1);
    let (of, og) = ofg.split_at_mut(w + 1);
    let mut sum = [0.0; 3];
    (oe[0], of[0], og[0]) = (0.0, 0.0, 0.0);
    let to = oe[1..].iter_mut().zip(&mut of[1..]).zip(&mut og[1..]);
    for (((oe, of), og), ((e, f), g)) in to.zip(e.iter().zip(f).zip(g)) {
        sum[0] += e;
        sum[1] += f;
        sum[2] += g;
        (*oe, *of, *og) = (sum[0], sum[1], sum[2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_kuwahara::sector::{orientations, Orientation};

    #[test]
    fn matches_the_orientations_bit_for_bit() {
        let bits = |t: [f64; 2]| t.map(f64::to_bits);
        for (w, h) in [(1, 1), (7, 5), (3, 40), (61, 2), (70, 37)] {
            for r in [0, 1, 2, 9, 80] {
                let value = |i: usize| {
                    let (x, y) = ((i % w) as f64, (i / w) as f64);
                    // A flat patch, a ramp and texture.
                    if x < 20.0 && y < 20.0 {
                        [0.5, 0.25]
                    } else {
                        [(x * 1.7 + y * y * 0.3).sin(), x * 0.01 + (y * 0.9).cos()]
                    }
                };
                let o = orientations(w, h, (0, 0, w, h), r, 1, value);
                for workers in [1, 3] {
                    let (t, _) = tangents(w, h, r, workers, value);
                    assert_eq!(t.len(), (w + 2) * (h + 2));
                    for y in 0..h + 2 {
                        for x in 0..w + 2 {
                            let i = (y.clamp(1, h) - 1) * w + x.clamp(1, w) - 1;
                            let got = t[y * (w + 2) + x];
                            assert_eq!(bits(got), bits([o[i].c, o[i].s]), "{w}x{h} r{r} {x},{y}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tangents_of_any_tensor_match() {
        let v = [
            0.0,
            -0.0,
            1.0,
            2.5,
            1e-170,
            -3.0,
            1e160,
            -1e160,
            1.7e308,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for e in v {
            for f in v {
                for g in v {
                    let o = Orientation::from_tensor(e, f, g);
                    let t = tangent(e, f, g);
                    assert_eq!(
                        t.map(f64::to_bits),
                        [o.c, o.s].map(f64::to_bits),
                        "{e} {f} {g}"
                    );
                }
            }
        }
    }
}
