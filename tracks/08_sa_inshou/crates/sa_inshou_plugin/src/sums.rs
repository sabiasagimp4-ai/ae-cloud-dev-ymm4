//! Summed-area table of everything the strokes ask windows of the picture for.
//!
//! The sums are fixed-point integers with wrapping arithmetic, so a window's
//! sum is exact and does not depend on where the buffer starts or how the work
//! was split. The table is built in one pass over memory: every band of rows
//! starts from zero, and what the bands above add up to is kept beside it and
//! only looked at by windows that cross from one band to another.

use ae_plugin_kit::parallel::par_rows;
use ae_plugin_kit::pixels::Rgba;
use ae_plugin_kit::pool;

/// Channels: r g b a |gradient|, then the products of the structure tensor
/// (gx gx, gx gy, gy gy) and the squared luma.
pub const CHANNELS: usize = 9;
pub type Sum = [i64; CHANNELS];
pub const ALPHA: usize = 3;
pub const GRADIENT: usize = 4;
pub const TENSOR: usize = 5;
pub const LUMA2: usize = 8;

/// Fixed-point unit of the colours and the gradient magnitude.
pub const ONE: f64 = 65536.0;
/// Units of the gradient products (gradients clamped to +-`GRAD_CLAMP` per
/// rendered pixel) and of the squared luma.
pub const TENSOR_ONE: f64 = 4_294_967_296.0;
pub const LUMA2_ONE: f64 = 16_777_216.0;
const GRAD_CLAMP: f32 = 2.0;
/// Colours and lumas are clamped to +-this.
const CLAMP: f32 = 64.0;

pub struct Sums {
    stride: usize,
    /// Rows per band.
    band: usize,
    /// `(w + 1) x (h + 1)`; the first row and column are 0.
    table: Vec<Sum>,
    /// One row per band: what it lacks.
    carry: Vec<Sum>,
}

/// A value in the fixed point of the colours.
#[inline(always)]
pub fn fix(v: f32) -> i64 {
    fixed(v, CLAMP, ONE)
}

#[inline(always)]
fn fixed(v: f32, clamp: f32, unit: f64) -> i64 {
    if v.is_finite() {
        round(v.clamp(-clamp, clamp) as f64 * unit)
    } else {
        0
    }
}

/// `v.round() as i64` (half away from zero) for |v| < 2^51.
#[inline(always)]
fn round(v: f64) -> i64 {
    (v + 0.499_999_999_999_999_94_f64.copysign(v)) as i64
}

#[inline(always)]
pub fn luma(p: &Rgba) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

impl Sums {
    /// Builds the table and the picture from `row(y, pixels)`, which writes a
    /// premultiplied row.
    pub fn new(
        w: usize,
        h: usize,
        workers: usize,
        row: impl Fn(usize, &mut [Rgba]) + Sync,
    ) -> (Self, Vec<Rgba>) {
        let stride = w + 1;
        if w == 0 || h == 0 {
            let table = vec![[0; CHANNELS]; stride * (h + 1)];
            let carry = vec![[0; CHANNELS]; stride];
            return (
                Self {
                    stride,
                    band: 1,
                    table,
                    carry,
                },
                Vec::new(),
            );
        }
        let workers = workers.clamp(1, h);
        let band = h.div_ceil(if workers == 1 {
            1
        } else {
            pool::pieces(workers)
        });
        let mut table: Vec<Sum> = Vec::with_capacity(stride * (h + 1));
        let mut picture: Vec<Rgba> = Vec::with_capacity(w * h);
        {
            let (top, table) = table.spare_capacity_mut()[..stride * (h + 1)].split_at_mut(stride);
            for t in top {
                t.write([0; CHANNELS]);
            }
            // Both buffers split into the same bands.
            let mut bands: Vec<_> = table
                .chunks_mut(band * stride)
                .zip(picture.spare_capacity_mut()[..w * h].chunks_mut(band * w))
                .collect();
            par_rows(&mut bands, 1, 1, workers, |b, bands| {
                for (table, picture) in bands {
                    // SAFETY: numbers only, and `sum_band` writes all of them
                    // before it reads them.
                    let (table, picture) = unsafe {
                        (
                            &mut *(*table as *mut [_] as *mut [Sum]),
                            &mut *(*picture as *mut [_] as *mut [Rgba]),
                        )
                    };
                    sum_band(w, h, b * band, table, picture, &row);
                }
            });
        }
        // SAFETY: all bands were written.
        unsafe {
            table.set_len(stride * (h + 1));
            picture.set_len(w * h);
        }
        let bands = h.div_ceil(band);
        let mut carry = vec![[0i64; CHANNELS]; stride * bands];
        for b in 1..bands {
            let last = &table[b * band * stride..][..stride];
            let (above, cur) = carry.split_at_mut(b * stride);
            for ((c, a), l) in cur.iter_mut().zip(&above[(b - 1) * stride..]).zip(last) {
                *c = std::array::from_fn(|k| a[k].wrapping_add(l[k]));
            }
        }
        (
            Self {
                stride,
                band,
                table,
                carry,
            },
            picture,
        )
    }

    /// Sum over the pixels `[x0, x1) x [y0, y1)`.
    #[inline(always)]
    pub fn rect(&self, xs: (usize, usize), ys: (usize, usize)) -> Sum {
        self.corners(xs, ys, |a, b, c, d| {
            std::array::from_fn(|k| corner(a[k], b[k], c[k], d[k]))
        })
        .into_iter()
        .flatten()
        .reduce(|a, b| std::array::from_fn(|k| a[k].wrapping_add(b[k])))
        .unwrap_or([0; CHANNELS])
    }

    /// One channel of [`Self::rect`].
    #[inline(always)]
    pub fn one<const K: usize>(&self, xs: (usize, usize), ys: (usize, usize)) -> i64 {
        let [s, carry] = self.corners(xs, ys, |a, b, c, d| corner(a[K], b[K], c[K], d[K]));
        s.unwrap_or(0).wrapping_add(carry.unwrap_or(0))
    }

    /// `f` of the corners of a window: in the table, and in the rows it lacks
    /// if the window crosses bands.
    #[inline(always)]
    fn corners<T>(
        &self,
        (x0, x1): (usize, usize),
        (y0, y1): (usize, usize),
        f: impl Fn(&Sum, &Sum, &Sum, &Sum) -> T,
    ) -> [Option<T>; 2] {
        let at = |t: &[Sum], top: usize, low: usize| {
            f(&t[low + x1], &t[low + x0], &t[top + x1], &t[top + x0])
        };
        [
            Some(at(&self.table, y0 * self.stride, y1 * self.stride)),
            self.bands(y0, y1).map(|(b0, b1)| at(&self.carry, b0, b1)),
        ]
    }

    /// Where the carries of the table's rows `y0` and `y1` start, unless they
    /// are the same.
    #[inline(always)]
    fn bands(&self, y0: usize, y1: usize) -> Option<(usize, usize)> {
        // Table row y is the last of rows ..y: it belongs to the band of y - 1.
        let (y0, y1) = (y0.max(1) - 1, y1.max(1) - 1);
        if y1 < self.band {
            return None;
        }
        let (b0, b1) = (y0 / self.band, y1 / self.band);
        (b0 != b1).then_some((b0 * self.stride, b1 * self.stride))
    }
}

#[inline(always)]
fn corner(a: i64, b: i64, c: i64, d: i64) -> i64 {
    a.wrapping_sub(b).wrapping_sub(c).wrapping_add(d)
}

/// The rows `y0..` of the picture and of the table, the latter as if nothing
/// were above them.
fn sum_band(
    w: usize,
    h: usize,
    y0: usize,
    table: &mut [Sum],
    picture: &mut [Rgba],
    row: &impl Fn(usize, &mut [Rgba]),
) {
    let rows = picture.len() / w;
    let lumas = |px: &[Rgba], out: &mut [f32]| {
        for (o, p) in out.iter_mut().zip(px) {
            *o = luma(p);
        }
    };
    let mut outside = Vec::new();
    // Luma of the row above, this one and the one below.
    let mut l = [vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]];
    row(y0, &mut picture[..w]);
    lumas(&picture[..w], &mut l[1]);
    if y0 > 0 {
        outside.resize(w, [0.0; 4]);
        row(y0 - 1, &mut outside);
        lumas(&outside, &mut l[0]);
    } else {
        let (a, b) = l.split_at_mut(1);
        a[0].copy_from_slice(&b[0]);
    }
    let stride = w + 1;
    for r in 0..rows {
        let y = y0 + r;
        if r + 1 < rows {
            row(y + 1, &mut picture[(r + 1) * w..][..w]);
            lumas(&picture[(r + 1) * w..][..w], &mut l[2]);
        } else if y + 1 < h {
            outside.resize(w, [0.0; 4]);
            row(y + 1, &mut outside);
            lumas(&outside, &mut l[2]);
        } else {
            let (a, b) = l.split_at_mut(2);
            b[0].copy_from_slice(&a[1]);
        }
        let (above, cur) = table.split_at_mut(r * stride);
        let cur = &mut cur[..stride];
        cur[0] = [0; CHANNELS];
        if r > 0 {
            let above = &above[(r - 1) * stride..];
            sum_row(&picture[r * w..][..w], &l, cur, |x| &above[x]);
        } else {
            sum_row(&picture[r * w..][..w], &l, cur, |_| &[0; CHANNELS]);
        }
        l.rotate_left(1);
    }
}

/// `cur[x + 1]` = everything to the left of and above pixel x, with it.
#[inline(always)]
fn sum_row<'a>(
    px: &[Rgba],
    l: &[Vec<f32>; 3],
    cur: &mut [Sum],
    above: impl Fn(usize) -> &'a Sum + Copy,
) {
    let mut acc: Sum = [0; CHANNELS];
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut x = 0;
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        x = unsafe { avx2::sum_row(px, l, cur, &mut acc, above) };
    }
    let w = px.len();
    while x < w {
        let v = pixel(
            &px[x],
            l[1][x],
            (l[1][(x + 1).min(w - 1)] - l[1][x.saturating_sub(1)]) * 0.5,
            (l[2][x] - l[0][x]) * 0.5,
        );
        for k in 0..CHANNELS {
            acc[k] = acc[k].wrapping_add(v[k]);
            cur[x + 1][k] = acc[k].wrapping_add(above(x + 1)[k]);
        }
        x += 1;
    }
}

/// What one pixel adds.
#[inline(always)]
fn pixel(q: &Rgba, l: f32, gx: f32, gy: f32) -> Sum {
    let part = |g: f32| {
        if g.is_finite() {
            g.clamp(-GRAD_CLAMP, GRAD_CLAMP) as f64
        } else {
            0.0
        }
    };
    let (cx, cy) = (part(gx), part(gy));
    let l = if l.is_finite() {
        l.clamp(-CLAMP, CLAMP) as f64
    } else {
        0.0
    };
    [
        fix(q[0]),
        fix(q[1]),
        fix(q[2]),
        fix(q[3]),
        fix((gx * gx + gy * gy).sqrt()),
        round(cx * cx * TENSOR_ONE),
        round(cx * cy * TENSOR_ONE),
        round(cy * cy * TENSOR_ONE),
        round(l * l * LUMA2_ONE),
    ]
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// Whole numbers of eight values in the fixed point of the colours.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn fix8(v: __m256) -> __m256i {
        // v * ONE is exact in single precision; then round as `round` does.
        let v = _mm256_mul_ps(clamped(v, CLAMP), _mm256_set1_ps(ONE as f32));
        let half = _mm256_or_ps(
            _mm256_and_ps(v, _mm256_set1_ps(-0.0)),
            _mm256_set1_ps(0.499_999_97),
        );
        _mm256_cvttps_epi32(_mm256_add_ps(v, half))
    }

    /// Clamped, and 0 where not finite.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamped(v: __m256, limit: f32) -> __m256 {
        let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
        let finite = _mm256_cmp_ps::<_CMP_LT_OQ>(abs, _mm256_set1_ps(f32::INFINITY));
        let c = _mm256_min_ps(
            _mm256_max_ps(v, _mm256_set1_ps(-limit)),
            _mm256_set1_ps(limit),
        );
        _mm256_and_ps(c, finite)
    }

    impl Sums {
        /// Asks for the corners of a window.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub fn fetch(&self, (x0, x1): (usize, usize), (y0, y1): (usize, usize)) {
            for y in [y0, y1] {
                for x in [x0, x1] {
                    let at = self.table.as_ptr().wrapping_add(y * self.stride + x);
                    _mm_prefetch::<_MM_HINT_T0>(at.cast());
                }
            }
        }

        /// Four channels of [`Sums::rect`], from `FIRST` on.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub fn four<const FIRST: usize>(
            &self,
            (x0, x1): (usize, usize),
            (y0, y1): (usize, usize),
        ) -> __m256i {
            const { assert!(FIRST + 4 <= CHANNELS) };
            // SAFETY: four numbers of a sum.
            let at = |s: &Sum| unsafe { _mm256_loadu_si256(s.as_ptr().add(FIRST).cast()) };
            let corners = |t: &[Sum], top: usize, low: usize| {
                let across = |row: usize| _mm256_sub_epi64(at(&t[row + x1]), at(&t[row + x0]));
                _mm256_sub_epi64(across(low), across(top))
            };
            let mut s = corners(&self.table, y0 * self.stride, y1 * self.stride);
            if let Some((b0, b1)) = self.bands(y0, y1) {
                s = _mm256_add_epi64(s, corners(&self.carry, b0, b1));
            }
            s
        }
    }

    /// `round` of four values below 2^51.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn round4(v: __m256d) -> __m256i {
        let half = _mm256_or_pd(
            _mm256_and_pd(v, _mm256_set1_pd(-0.0)),
            _mm256_set1_pd(0.499_999_999_999_999_94),
        );
        let v =
            _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_pd(v, half));
        let magic = _mm256_set1_pd(6_755_399_441_055_744.0);
        _mm256_sub_epi64(
            _mm256_castpd_si256(_mm256_add_pd(v, magic)),
            _mm256_castpd_si256(magic),
        )
    }

    /// Whole eights of [`super::sum_row`]; returns the pixels done.
    #[target_feature(enable = "avx2")]
    pub fn sum_row<'a>(
        px: &[Rgba],
        l: &[Vec<f32>; 3],
        cur: &mut [Sum],
        acc: &mut Sum,
        above: impl Fn(usize) -> &'a Sum + Copy,
    ) -> usize {
        let w = px.len();
        let n = w / 8 * 8;
        assert!(cur.len() == w + 1 && l.iter().all(|l| l.len() == w));
        // SAFETY: [i64; 9] read and written as 4 + 4 + 1; every index is below
        // w (pixels) or w + 1 (sums), see the assertion.
        unsafe {
            let mut a0 = _mm256_loadu_si256(acc.as_ptr().cast());
            let mut a1 = _mm256_loadu_si256(acc.as_ptr().add(4).cast());
            let mut a2 = acc[8];
            for x in (0..n).step_by(8) {
                let row = l[1].as_ptr().add(x);
                let here = _mm256_loadu_ps(row);
                // The neighbours, the edge pixel standing in for its own.
                let left = if x > 0 {
                    _mm256_loadu_ps(row.sub(1))
                } else {
                    _mm256_permutevar8x32_ps(here, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6))
                };
                let right = if x + 8 < w {
                    _mm256_loadu_ps(row.add(1))
                } else {
                    _mm256_permutevar8x32_ps(here, _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7))
                };
                let half = _mm256_set1_ps(0.5);
                let gx = _mm256_mul_ps(_mm256_sub_ps(right, left), half);
                let up = _mm256_loadu_ps(l[0].as_ptr().add(x));
                let down = _mm256_loadu_ps(l[2].as_ptr().add(x));
                let gy = _mm256_mul_ps(_mm256_sub_ps(down, up), half);
                let size =
                    _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy)));
                let size = fix8(size);
                let (gx, gy) = (clamped(gx, GRAD_CLAMP), clamped(gy, GRAD_CLAMP));
                let lc = clamped(here, CLAMP);
                for part in 0..2 {
                    let wide = |v: __m256| {
                        _mm256_cvtps_pd(if part == 0 {
                            _mm256_castps256_ps128(v)
                        } else {
                            _mm256_extractf128_ps::<1>(v)
                        })
                    };
                    let (gx, gy, lc) = (wide(gx), wide(gy), wide(lc));
                    let unit = _mm256_set1_pd(TENSOR_ONE);
                    let product = |a, b| round4(_mm256_mul_pd(_mm256_mul_pd(a, b), unit));
                    let size = _mm256_cvtepi32_epi64(if part == 0 {
                        _mm256_castsi256_si128(size)
                    } else {
                        _mm256_extracti128_si256::<1>(size)
                    });
                    let (xx, xy, yy) = (product(gx, gx), product(gx, gy), product(gy, gy));
                    let l2: [i64; 4] = std::mem::transmute(round4(_mm256_mul_pd(
                        _mm256_mul_pd(lc, lc),
                        _mm256_set1_pd(LUMA2_ONE),
                    )));
                    // Four pixels' (size, xx, xy, yy).
                    let (s0, s1) = (
                        _mm256_unpacklo_epi64(size, xx),
                        _mm256_unpackhi_epi64(size, xx),
                    );
                    let (t0, t1) = (_mm256_unpacklo_epi64(xy, yy), _mm256_unpackhi_epi64(xy, yy));
                    let side = [
                        _mm256_permute2x128_si256::<0x20>(s0, t0),
                        _mm256_permute2x128_si256::<0x20>(s1, t1),
                        _mm256_permute2x128_si256::<0x31>(s0, t0),
                        _mm256_permute2x128_si256::<0x31>(s1, t1),
                    ];
                    let at = x + 4 * part;
                    let colours = [
                        fix8(_mm256_loadu_ps(px.as_ptr().add(at).cast())),
                        fix8(_mm256_loadu_ps(px.as_ptr().add(at + 2).cast())),
                    ];
                    for i in 0..4 {
                        let c = _mm256_cvtepi32_epi64(if i % 2 == 0 {
                            _mm256_castsi256_si128(colours[i / 2])
                        } else {
                            _mm256_extracti128_si256::<1>(colours[i / 2])
                        });
                        a0 = _mm256_add_epi64(a0, c);
                        a1 = _mm256_add_epi64(a1, side[i]);
                        a2 = a2.wrapping_add(l2[i]);
                        let up = above(at + i + 1).as_ptr();
                        let to = cur.as_mut_ptr().add(at + i + 1).cast::<i64>();
                        _mm256_storeu_si256(
                            to.cast(),
                            _mm256_add_epi64(a0, _mm256_loadu_si256(up.cast())),
                        );
                        _mm256_storeu_si256(
                            to.add(4).cast(),
                            _mm256_add_epi64(a1, _mm256_loadu_si256(up.add(4).cast())),
                        );
                        *to.add(8) = a2.wrapping_add(*up.add(8));
                    }
                }
            }
            _mm256_storeu_si256(acc.as_mut_ptr().cast(), a0);
            _mm256_storeu_si256(acc.as_mut_ptr().add(4).cast(), a1);
            acc[8] = a2;
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_are_the_sums_of_their_pixels_for_every_split() {
        let (w, h) = (37, 23);
        let odd = [f32::NAN, f32::INFINITY, -1e30, 77.0, -0.0];
        let img: Vec<Rgba> = (0..w * h)
            .map(|i| {
                std::array::from_fn(|c| {
                    if i % 97 == 5 {
                        odd[(i + c) % 5]
                    } else {
                        ((i * 7919 + c * 31) % 1000) as f32 / 700.0 - 0.2
                    }
                })
            })
            .collect();
        let l = |x: usize, y: usize| luma(&img[y * w + x]);
        let one: Vec<Sum> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let gx = (l((x + 1).min(w - 1), y) - l(x.saturating_sub(1), y)) * 0.5;
                let gy = (l(x, (y + 1).min(h - 1)) - l(x, y.saturating_sub(1))) * 0.5;
                pixel(&img[i], l(x, y), gx, gy)
            })
            .collect();
        for workers in [1, 2, 3, 7, 23, 40] {
            let (sums, picture) = Sums::new(w, h, workers, |y, row| {
                row.copy_from_slice(&img[y * w..(y + 1) * w])
            });
            let bits =
                |v: &[Rgba]| -> Vec<u32> { v.iter().flatten().map(|v| v.to_bits()).collect() };
            assert!(bits(&picture) == bits(&img));
            for (x0, x1, y0, y1) in [(0, 37, 0, 23), (3, 4, 9, 10), (5, 30, 2, 21), (7, 7, 3, 3)] {
                let mut want = [0i64; CHANNELS];
                for y in y0..y1 {
                    for x in x0..x1 {
                        for k in 0..CHANNELS {
                            want[k] += one[y * w + x][k];
                        }
                    }
                }
                assert_eq!(sums.rect((x0, x1), (y0, y1)), want, "workers {workers}");
            }
        }
    }
}
