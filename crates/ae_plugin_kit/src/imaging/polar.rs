//! Polar space (tracks 17/19): unwrap a frame around a centre into an
//! image whose rows are angle and columns are radius, blur along
//! either axis, and sample back.
//!
//! The functions on whole images define the values. [`Grid`] computes the
//! same ones row by row, only where the frame needs them.

use super::weigh::weigh_lines;
use super::{blur_channels_h, sample_bilinear, Edge};
use crate::parallel::{for_each_row_chunk, new_rows};

/// Angle samples for a polar image of `nr` radius columns: the
/// track's fixed count `n_theta`, thinned only when the polar
/// image would pass `cap` pixels. A zero radius gets one row.
pub fn theta_samples(nr: usize, n_theta: usize, cap: usize) -> usize {
    if nr == 0 {
        return 1;
    }
    n_theta.min(cap / nr).max(1)
}

/// Cosine and sine of every angle row. Deterministic trig (ae_detmath, no
/// libm): a one-ulp platform difference in sin/cos must not be able to
/// diverge the .aex from the preview.
fn directions(nt: usize) -> Vec<(f32, f32)> {
    (0..nt)
        .map(|j| {
            let t = std::f64::consts::TAU * j as f64 / nt as f64;
            let (s, c) = ae_detmath::sin_cos(t);
            (c as f32, s as f32)
        })
        .collect()
}

/// Unwrap `f` around (`cx`, `cy`): row `j` is the angle
/// `j * 2 * PI / nt`, column `i` is the integer radius `i`,
/// sampled bilinearly with edge extension.
#[allow(clippy::too_many_arguments)]
pub fn to_polar<const CH: usize>(
    f: &[[f32; CH]],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    nr: usize,
    nt: usize,
    workers: usize,
) -> Vec<[f32; CH]> {
    let trig = directions(nt);
    let mut polar = vec![[0.0f32; CH]; nr * nt];
    for_each_row_chunk(&mut polar, nr, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(nr).enumerate() {
            let (cos, sin) = trig[y0 + dy];
            for (i, px) in row.iter_mut().enumerate() {
                let r = i as f32;
                *px = sample_bilinear(f, w, h, cx + r * cos, cy + r * sin);
            }
        }
    });
    polar
}

/// `polar` convolved with `kernel` along the radius (each angle
/// row independently, reflected at the ends — scipy's default
/// mode). This smears light along the radius once mapped back.
pub fn blur_radius<const CH: usize>(
    polar: &[[f32; CH]],
    nr: usize,
    nt: usize,
    kernel: &[f32],
    workers: usize,
) -> Vec<[f32; CH]> {
    blur_channels_h(polar, nr, nt, kernel, Edge::Reflect101, workers)
}

/// `polar` convolved with `kernel` along the angle (each radius
/// column independently, wrapping — the angle is a circle). This
/// smears light along the tangent once mapped back.
pub fn blur_theta<const CH: usize>(
    polar: &[[f32; CH]],
    nr: usize,
    nt: usize,
    kernel: &[f32],
    workers: usize,
) -> Vec<[f32; CH]> {
    let mut out = vec![[0.0f32; CH]; nr * nt];
    for_each_row_chunk(&mut out, nr, workers, |y0, chunk| {
        let mut lines = Vec::new();
        for (dy, row) in chunk.chunks_mut(nr).enumerate() {
            blur_theta_row(polar, nr, nt, kernel, y0 + dy, 0, &mut lines, row);
        }
    });
    out
}

/// Row `t` of [`blur_theta`] from column `from` on, as far as `out` goes.
/// `lines` is a buffer to reuse between rows.
#[allow(clippy::too_many_arguments)]
pub fn blur_theta_row<'a, const CH: usize>(
    polar: &'a [[f32; CH]],
    nr: usize,
    nt: usize,
    kernel: &[f32],
    t: usize,
    from: usize,
    lines: &mut Vec<&'a [f32]>,
    out: &mut [[f32; CH]],
) {
    let r = kernel.len() / 2;
    lines.clear();
    lines.extend((0..kernel.len()).map(|i| {
        let row = (t as isize + i as isize - r as isize).rem_euclid(nt as isize) as usize;
        polar[row * nr + from..][..out.len()].as_flattened()
    }));
    weigh_lines(lines, kernel, out.as_flattened_mut());
}

/// Calls `f(row, a, b)` for every part of the ranges `a..b` of the rows,
/// strip after strip of `width` columns: what neighbouring rows read stays
/// in the cache.
pub fn strips(ranges: &[(usize, usize)], width: usize, mut f: impl FnMut(usize, usize, usize)) {
    let some = || ranges.iter().filter(|(a, b)| a < b);
    let from = some().map(|r| r.0).min().unwrap_or(0) / width * width;
    let to = some().map(|r| r.1).max().unwrap_or(0);
    for x in (from..to).step_by(width) {
        for (i, &(a, b)) in ranges.iter().enumerate() {
            let (a, b) = (a.max(x), b.min(x + width));
            if a < b {
                f(i, a, b);
            }
        }
    }
}

/// A polar image of `ranges.len()` rows and `width` columns, and one more row
/// of zeros. `f(t0, rows)` writes the rows from `t0` on in their columns
/// `a..b` of `ranges`; the others are 0.
pub fn polar_image<const CH: usize>(
    ranges: &[(usize, usize)],
    width: usize,
    workers: usize,
    f: impl Fn(usize, &mut [[f32; CH]]) + Sync,
) -> Vec<[f32; CH]> {
    let nt = ranges.len();
    // SAFETY: floats; every pixel is written, and `f` only writes.
    unsafe {
        new_rows((nt + 1) * width, width, 32, workers, |t0, rows| {
            for (t, row) in (t0..).zip(rows.chunks_exact_mut(width)) {
                let (a, b) = ranges.get(t).copied().unwrap_or((0, 0));
                row[..a].fill([0.0; CH]);
                row[b.max(a)..].fill([0.0; CH]);
            }
            let some = (nt - t0) * width;
            let n = rows.len().min(some);
            f(t0, &mut rows[..n]);
        })
    }
}

/// The rows of [`blur_theta`] from `t0` on, each in its columns `a..b` of
/// `ranges`; the others are left alone.
pub fn blur_theta_rows<const CH: usize>(
    polar: &[[f32; CH]],
    nr: usize,
    nt: usize,
    kernel: &[f32],
    t0: usize,
    ranges: &[(usize, usize)],
    rows: &mut [[f32; CH]],
) {
    let mut lines = Vec::new();
    strips(&ranges[..rows.len() / nr], 96, |i, a, b| {
        let out = &mut rows[i * nr + a..i * nr + b];
        blur_theta_row(polar, nr, nt, kernel, t0 + i, a, &mut lines, out);
    });
}

/// Bilinear sample of a polar image at angle row `ft` (in
/// samples, wrapping) and radius `r` (in samples, clamped to the
/// sampled range) — the backward map.
pub fn sample_polar<const CH: usize>(
    polar: &[[f32; CH]],
    nr: usize,
    nt: usize,
    ft: f32,
    r: f32,
) -> [f32; CH] {
    let floor_t = ft.floor();
    let t0 = (floor_t as isize).rem_euclid(nt as isize) as usize;
    let t1 = (t0 + 1) % nt;
    let fr_t = ft - floor_t;
    let r = r.clamp(0.0, (nr - 1) as f32);
    let r0 = r.floor() as usize;
    let r1 = (r0 + 1).min(nr - 1);
    let fr_r = r - r0 as f32;
    let mut out = [0.0f32; CH];
    for (c, o) in out.iter_mut().enumerate() {
        let top = polar[t0 * nr + r0][c] * (1.0 - fr_r) + polar[t0 * nr + r1][c] * fr_r;
        let bot = polar[t1 * nr + r0][c] * (1.0 - fr_r) + polar[t1 * nr + r1][c] * fr_r;
        *o = top * (1.0 - fr_t) + bot * fr_t;
    }
    out
}

/// A frame and the polar image around a centre of it.
pub struct Grid {
    pub w: usize,
    pub h: usize,
    pub cx: f32,
    pub cy: f32,
    /// Radius columns, one per pixel.
    pub nr: usize,
    /// Angle rows.
    pub nt: usize,
    trig: Vec<(f32, f32)>,
}

/// For every angle row the hull of the ranges in the `reach` rows before and
/// after it (around the circle): what a blur along the angle reads.
pub fn widen(ranges: &[(usize, usize)], reach: usize) -> Vec<(usize, usize)> {
    let nt = ranges.len();
    let hull = |from: usize| {
        let window = (0..(2 * reach + 1).min(nt)).map(|i| ranges[(from + i) % nt]);
        let some = window.filter(|(a, b)| a < b);
        some.fold((usize::MAX, 0), |(a, b), r| (a.min(r.0), b.max(r.1)))
    };
    (0..nt)
        .map(|t| match hull(t + nt - reach % nt) {
            (a, b) if a < b => (a, b),
            _ => (0, 0),
        })
        .collect()
}

/// Pixels located at once by [`Grid::locate`].
pub const SPAN: usize = 64;

/// [`Grid::unwrap_rows`] fetches the pixels of a row while this many rows
/// before it are computed: neighbouring angles read distant pixels.
#[cfg(target_arch = "x86_64")]
const AHEAD: usize = 2;

/// Where neighbouring pixels of a row lie in the polar image.
pub struct Spots {
    /// Distance from the centre, not limited to the columns.
    pub radius: [f32; SPAN],
    /// The angle rows and radius columns around the pixel ...
    pub t0: [i32; SPAN],
    pub t1: [i32; SPAN],
    pub r0: [i32; SPAN],
    pub r1: [i32; SPAN],
    /// ... and the position between them.
    pub fr_t: [f32; SPAN],
    pub fr_r: [f32; SPAN],
}

impl Default for Spots {
    fn default() -> Self {
        Self {
            radius: [0.0; SPAN],
            t0: [0; SPAN],
            t1: [0; SPAN],
            r0: [0; SPAN],
            r1: [0; SPAN],
            fr_t: [0.0; SPAN],
            fr_r: [0.0; SPAN],
        }
    }
}

impl Grid {
    pub fn new(w: usize, h: usize, cx: f32, cy: f32, nr: usize, nt: usize) -> Self {
        assert!(w > 0 && h > 0 && nr > 0 && nt > 0);
        let trig = directions(nt);
        Self {
            w,
            h,
            cx,
            cy,
            nr,
            nt,
            trig,
        }
    }

    /// For every angle row the columns that [`sample_polar`] reads for any
    /// pixel of the frame (some more; empty where it reads none).
    pub fn used(&self) -> Vec<(usize, usize)> {
        let (nr, nt) = (self.nr, self.nt);
        if nt < 16 {
            return vec![(0, nr); nt];
        }
        // The frame, one pixel larger on every side, around the centre.
        let (cx, cy) = (self.cx as f64, self.cy as f64);
        let (left, right) = (-1.0 - cx, self.w as f64 - cx);
        let (top, bottom) = (-1.0 - cy, self.h as f64 - cy);
        let per_angle = nt as f64 / std::f64::consts::TAU;
        let inside = left < 0.0 && right > 0.0 && top < 0.0 && bottom > 0.0;
        // Row `t` serves the angles from t - 1 to t + 1. The distances of the
        // frame's points in that wedge lie between those at the corners of
        // the wedge's part of the frame and the feet of the perpendiculars.
        let mut points = vec![(left, top), (left, bottom), (right, top), (right, bottom)];
        for x in [left, right] {
            if top < 0.0 && bottom > 0.0 {
                points.push((x, 0.0));
            }
        }
        for y in [top, bottom] {
            if left < 0.0 && right > 0.0 {
                points.push((0.0, y));
            }
        }
        let points: Vec<(f64, f64)> = points
            .iter()
            .map(|&(x, y)| (ae_detmath::atan2(y, x) * per_angle, (x * x + y * y).sqrt()))
            .collect();
        (0..nt)
            .map(|t| {
                let from = t as f64 - 1.01;
                let (mut near, mut far) = (f64::INFINITY, -1.0f64);
                for &(angle, distance) in &points {
                    if (angle - from).rem_euclid(nt as f64) <= 2.02 {
                        near = near.min(distance);
                        far = far.max(distance);
                    }
                }
                for angle in [from, from + 2.02] {
                    let (s, c) = ae_detmath::sin_cos(angle / per_angle);
                    // The part of the ray inside the frame.
                    let (mut a, mut b) = (0.0f64, f64::INFINITY);
                    for (d, lo, hi) in [(c, left, right), (s, top, bottom)] {
                        if d.abs() < 1e-12 {
                            if lo > 0.0 || hi < 0.0 {
                                b = -1.0;
                            }
                        } else {
                            let (p, q) = (lo / d, hi / d);
                            a = a.max(p.min(q));
                            b = b.min(p.max(q));
                        }
                    }
                    if a <= b {
                        near = near.min(a);
                        far = far.max(b);
                    }
                }
                if inside {
                    near = 0.0;
                }
                if far < 0.0 {
                    return (0, 0);
                }
                let last = nr - 1;
                let a = (near as usize).saturating_sub(2).min(last);
                (a, (far as usize + 3).clamp(a + 1, nr))
            })
            .collect()
    }

    /// [`to_polar`] of the first `CH` channels of `f`: angle row `t`, the
    /// columns from `from` on.
    pub fn unwrap_row<const CH: usize>(
        &self,
        f: &[[f32; 4]],
        t: usize,
        from: usize,
        out: &mut [[f32; CH]],
    ) {
        assert!(f.len() == self.w * self.h && CH <= 4);
        let (cos, sin) = self.trig[t];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { avx2::unwrap_row(self, f, (cos, sin), from, out) };
        }
        for (i, px) in out.iter_mut().enumerate() {
            let r = (from + i) as f32;
            let (x, y) = (self.cx + r * cos, self.cy + r * sin);
            let v = sample_bilinear(f, self.w, self.h, x, y);
            *px = std::array::from_fn(|c| v[c]);
        }
    }

    /// [`Self::unwrap_row`] for the rows from `t0` on, each in its columns
    /// `a..b` of `ranges`. Column `c` goes to `at(c)` of the row, which is
    /// `stride` pixels long; the others are left alone.
    pub fn unwrap_rows<const CH: usize>(
        &self,
        f: &[[f32; 4]],
        t0: usize,
        ranges: &[(usize, usize)],
        rows: &mut [[f32; CH]],
        stride: usize,
        at: impl Fn(usize) -> usize,
    ) {
        strips(&ranges[..rows.len() / stride], 64, |i, a, b| {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                let t = (t0 + i + AHEAD) % self.nt;
                // SAFETY: AVX2 is present.
                unsafe { avx2::fetch(self, f, self.trig[t], a, b) }
            }
            let out = &mut rows[i * stride..][at(a)..][..b - a];
            self.unwrap_row(f, t0 + i, a, out);
        });
    }

    /// Calls `f(row, spots)` with the places of the pixels `x0..x0 + n` of
    /// each of the rows. `ahead` gets the same some rows earlier, to
    /// [`fetch`](Columns::fetch) what `f` will read.
    pub fn walk(
        &self,
        x0: usize,
        n: usize,
        rows: std::ops::Range<usize>,
        mut ahead: impl FnMut(usize, &Spots),
        mut f: impl FnMut(usize, &Spots),
    ) {
        const N: usize = 4;
        let mut spots: [Spots; N] = Default::default();
        for y in rows.start..rows.end + N - 1 {
            if y < rows.end {
                self.locate(y, x0, n, &mut spots[y % N]);
                ahead(y, &spots[y % N]);
            }
            if let Some(y) = (y + 1).checked_sub(N).filter(|&y| y >= rows.start) {
                f(y, &spots[y % N]);
            }
        }
    }

    /// The places of the `n` pixels of row `y` from column `x0` on.
    pub fn locate(&self, y: usize, x0: usize, n: usize, spots: &mut Spots) {
        assert!(n <= SPAN);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { avx2::locate(self, y, x0, n, spots) };
        }
        let (nr, nt) = (self.nr, self.nt);
        for i in 0..n {
            let dx = (x0 + i) as f32 - self.cx;
            let dy = y as f32 - self.cy;
            let radius = (dx * dx + dy * dy).sqrt();
            // Deterministic atan2 (ae_detmath, no libm).
            let t = ae_detmath::atan2(dy as f64, dx as f64);
            let t = if t < 0.0 {
                t + std::f64::consts::TAU
            } else {
                t
            };
            let ft = (t / std::f64::consts::TAU * nt as f64) as f32;
            // As in `sample_polar`; `ft` is not negative.
            let t0 = ft as usize % nt;
            let r = radius.clamp(0.0, (nr - 1) as f32);
            let r0 = r as usize;
            spots.radius[i] = radius;
            spots.t0[i] = t0 as i32;
            spots.t1[i] = ((t0 + 1) % nt) as i32;
            spots.r0[i] = r0 as i32;
            spots.r1[i] = (r0 + 1).min(nr - 1) as i32;
            spots.fr_t[i] = ft - (ft as usize) as f32;
            spots.fr_r[i] = r - r0 as f32;
        }
    }
}

/// Brings neighbouring pixels into the cache.
pub fn fetch_pixels(pixels: &[[f32; 4]]) {
    #[cfg(target_arch = "x86_64")]
    for line in pixels.chunks(4) {
        use std::arch::x86_64::*;
        // SAFETY: only a hint.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = pixels;
}

/// Columns `from..from + width` of a polar image with three or four channels.
#[derive(Clone, Copy)]
pub struct Columns<'a, const CH: usize> {
    /// After the image there must be one more pixel if `CH` is 3.
    pub pixels: &'a [[f32; CH]],
    pub from: usize,
    pub width: usize,
}

impl<const CH: usize> Columns<'_, CH> {
    /// [`sample_polar`] at spot `i`; 0 in the channels that there are not.
    #[inline]
    pub fn at(&self, s: &Spots, i: usize) -> [f32; 4] {
        let index = |t: i32, r: i32| t as usize * self.width + (r as usize - self.from);
        let p = |t: i32, r: i32| self.pixels[index(t, r)];
        let (fr_r, fr_t) = (s.fr_r[i], s.fr_t[i]);
        let (p00, p01) = (p(s.t0[i], s.r0[i]), p(s.t0[i], s.r1[i]));
        let (p10, p11) = (p(s.t1[i], s.r0[i]), p(s.t1[i], s.r1[i]));
        std::array::from_fn(|c| {
            if c >= CH {
                return 0.0;
            }
            let top = p00[c] * (1.0 - fr_r) + p01[c] * fr_r;
            let bot = p10[c] * (1.0 - fr_r) + p11[c] * fr_r;
            top * (1.0 - fr_t) + bot * fr_t
        })
    }

    /// Brings the pixels around the first `n` spots into the cache.
    pub fn fetch(&self, s: &Spots, n: usize) {
        #[cfg(target_arch = "x86_64")]
        for i in 0..n {
            use std::arch::x86_64::*;
            let r = s.r0[i] as usize;
            if r < self.from || r - self.from >= self.width {
                continue;
            }
            let r = r - self.from;
            for t in [s.t0[i], s.t1[i]] {
                let p = self
                    .pixels
                    .as_ptr()
                    .wrapping_add(t as usize * self.width + r);
                // SAFETY: only a hint.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) };
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (s, n);
    }

    /// [`Self::at`] for the first `out.len()` spots.
    pub fn all(&self, s: &Spots, out: &mut [[f32; 4]]) {
        #[cfg(target_arch = "x86_64")]
        let done = if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            unsafe { avx2::all(self, s, out) }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        for (i, o) in out.iter_mut().enumerate().skip(done) {
            *o = self.at(s, i);
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// Two values, each in the four lanes of its half.
    ///
    /// # Safety
    /// `at` must point to two values.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn spread2(at: *const f32) -> __m256 {
        let both = _mm256_castpd_ps(_mm256_broadcast_sd(&*at.cast()));
        _mm256_permutevar_ps(both, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1))
    }

    /// Two pixels side by side. With three channels the fourth value is that
    /// of the next pixel.
    ///
    /// # Safety
    /// Both must be inside `f`, not at its end if `CH` is 3.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load2<const CH: usize>(f: *const [f32; CH], a: i32, b: i32) -> __m256 {
        let a = _mm256_castps128_ps256(_mm_loadu_ps(f.offset(a as isize).cast()));
        _mm256_insertf128_ps::<1>(a, _mm_loadu_ps(f.offset(b as isize).cast()))
    }

    /// `a * (1 - t) + b * t`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mix(a: __m256, b: __m256, t: __m256) -> __m256 {
        let u = _mm256_sub_ps(_mm256_set1_ps(1.0), t);
        _mm256_add_ps(_mm256_mul_ps(a, u), _mm256_mul_ps(b, t))
    }

    /// The four corners of eight bilinear samples.
    type Corners = [[i32; 8]; 4];

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn bilinear2<const CH: usize>(
        f: *const [f32; CH],
        at: &Corners,
        j: usize,
        fx: __m256,
        fy: __m256,
    ) -> __m256 {
        let p = |c: usize| load2(f, *at[c].get_unchecked(j), *at[c].get_unchecked(j + 1));
        mix(mix(p(0), p(1), fx), mix(p(2), p(3), fx), fy)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn corners(i00: __m256i, right: __m256i, down: __m256i) -> Corners {
        let i10 = _mm256_add_epi32(i00, down);
        let mut at = [[0i32; 8]; 4];
        for (to, v) in at.iter_mut().zip([
            i00,
            _mm256_add_epi32(i00, right),
            i10,
            _mm256_add_epi32(i10, right),
        ]) {
            // SAFETY: eight values.
            unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), v) };
        }
        at
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn unwrap_row<const CH: usize>(
        g: &Grid,
        f: &[[f32; 4]],
        (cos, sin): (f32, f32),
        from: usize,
        out: &mut [[f32; CH]],
    ) {
        let set = |v: f32| _mm256_set1_ps(v);
        let (w1, h1) = ((g.w - 1) as i32, (g.h - 1) as i32);
        let steps = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (b, out) in out.chunks_mut(8).enumerate() {
            let i = _mm256_add_epi32(_mm256_set1_epi32((from + b * 8) as i32), steps);
            let r = _mm256_cvtepi32_ps(i);
            // The position, the pixel before it and whether there is one
            // after that; no NaN here.
            let axis = |c: f32, d: f32, last: i32| {
                let v = _mm256_add_ps(set(c), _mm256_mul_ps(r, set(d)));
                let v = _mm256_min_ps(_mm256_max_ps(v, set(0.0)), set(last as f32));
                let v0 = _mm256_cvttps_epi32(v);
                let more = _mm256_cmpgt_epi32(_mm256_set1_epi32(last), v0);
                (v0, _mm256_sub_ps(v, _mm256_cvtepi32_ps(v0)), more)
            };
            let (x0, fx, right) = axis(g.cx, cos, w1);
            let (y0, fy, down) = axis(g.cy, sin, h1);
            let width = _mm256_set1_epi32(g.w as i32);
            let at = corners(
                _mm256_add_epi32(_mm256_mullo_epi32(y0, width), x0),
                _mm256_abs_epi32(right),
                _mm256_and_si256(down, width),
            );
            let (mut fxs, mut fys) = ([0.0f32; 8], [0.0f32; 8]);
            let mut eight = [[0.0f32; 4]; 8];
            // SAFETY: the coordinates are limited to the frame, whose
            // pixels `f` holds; eight values each.
            unsafe {
                _mm256_storeu_ps(fxs.as_mut_ptr(), fx);
                _mm256_storeu_ps(fys.as_mut_ptr(), fy);
                for j in [0, 2, 4, 6] {
                    let (fx, fy) = (spread2(&fxs[j]), spread2(&fys[j]));
                    let v = bilinear2(f.as_ptr(), &at, j, fx, fy);
                    _mm256_storeu_ps(eight.as_mut_ptr().add(j).cast(), v);
                }
            }
            for (o, v) in out.iter_mut().zip(&eight) {
                *o = *v.first_chunk().unwrap();
            }
        }
    }

    /// Brings what [`unwrap_row`] reads for the columns `a..b` into the cache.
    #[target_feature(enable = "avx2")]
    pub(super) fn fetch(g: &Grid, f: &[[f32; 4]], (cos, sin): (f32, f32), a: usize, b: usize) {
        let set = |v: f32| _mm256_set1_ps(v);
        let steps = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let width = _mm256_set1_epi32(g.w as i32);
        for i in (a..b).step_by(8) {
            let r = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_set1_epi32(i as i32), steps));
            let axis = |c: f32, d: f32, last: usize| {
                let v = _mm256_add_ps(set(c), _mm256_mul_ps(r, set(d)));
                let v = _mm256_min_ps(_mm256_max_ps(v, set(0.0)), set(last as f32));
                _mm256_cvttps_epi32(v)
            };
            let (x, y) = (axis(g.cx, cos, g.w - 1), axis(g.cy, sin, g.h - 1));
            let index = _mm256_add_epi32(_mm256_mullo_epi32(y, width), x);
            let mut at = [0i32; 8];
            // SAFETY: eight values.
            unsafe { _mm256_storeu_si256(at.as_mut_ptr().cast(), index) };
            for at in at {
                let p = f.as_ptr().wrapping_add(at as usize);
                _mm_prefetch::<_MM_HINT_T0>(p.cast());
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(g.w).cast());
            }
        }
    }

    /// May write up to the next multiple of eight spots.
    #[target_feature(enable = "avx2")]
    pub(super) fn locate(g: &Grid, y: usize, x0: usize, n: usize, s: &mut Spots) {
        let steps = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let dy = _mm256_set1_ps(y as f32 - g.cy);
        let dy64 = _mm256_set1_pd((y as f32 - g.cy) as f64);
        let tau = _mm256_set1_pd(std::f64::consts::TAU);
        let nt64 = _mm256_set1_pd(g.nt as f64);
        let nt = _mm256_set1_epi32(g.nt as i32);
        let one = _mm256_set1_epi32(1);
        let last = _mm256_set1_epi32((g.nr - 1) as i32);
        for i in (0..n).step_by(8) {
            let x = _mm256_add_epi32(_mm256_set1_epi32((x0 + i) as i32), steps);
            let dx = _mm256_sub_ps(_mm256_cvtepi32_ps(x), _mm256_set1_ps(g.cx));
            let radius =
                _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)));
            let ft = crate::imaging::avx2::in_f64(dx, |dx| {
                let t = ae_detmath::x4::avx2::atan2(dy64, dx);
                let below = _mm256_cmp_pd::<_CMP_LT_OQ>(t, _mm256_setzero_pd());
                let t = _mm256_blendv_pd(t, _mm256_add_pd(t, tau), below);
                _mm256_mul_pd(_mm256_div_pd(t, tau), nt64)
            });
            // `ft` is in 0..=nt.
            let floor = _mm256_cvttps_epi32(ft);
            let wrap = |t: __m256i| {
                let under = _mm256_cmpgt_epi32(nt, t);
                _mm256_and_si256(t, under)
            };
            let t0 = wrap(floor);
            let t1 = wrap(_mm256_add_epi32(t0, one));
            let r = _mm256_min_ps(radius, _mm256_cvtepi32_ps(last));
            let r0 = _mm256_cvttps_epi32(r);
            let r1 = _mm256_min_epi32(_mm256_add_epi32(r0, one), last);
            // SAFETY: `i` is a multiple of eight below SPAN.
            unsafe {
                let int = |to: &mut [i32; SPAN], v: __m256i| {
                    _mm256_storeu_si256(to.as_mut_ptr().add(i).cast(), v)
                };
                int(&mut s.t0, t0);
                int(&mut s.t1, t1);
                int(&mut s.r0, r0);
                int(&mut s.r1, r1);
                let real =
                    |to: &mut [f32; SPAN], v: __m256| _mm256_storeu_ps(to.as_mut_ptr().add(i), v);
                real(&mut s.radius, radius);
                real(&mut s.fr_t, _mm256_sub_ps(ft, _mm256_cvtepi32_ps(floor)));
                real(&mut s.fr_r, _mm256_sub_ps(r, _mm256_cvtepi32_ps(r0)));
            }
        }
    }

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub(super) fn all<const CH: usize>(
        columns: &Columns<CH>,
        s: &Spots,
        out: &mut [[f32; 4]],
    ) -> usize {
        let n = out.len() / 8 * 8;
        for (i, out) in out.chunks_exact_mut(8).enumerate() {
            let eight = columns.eight(s, i * 8);
            for j in [0, 2, 4, 6] {
                // SAFETY: from this image; two pixels at j.
                unsafe {
                    let v = columns.two(s, i * 8, &eight, j);
                    _mm256_storeu_ps(out.as_mut_ptr().add(j).cast(), v);
                }
            }
        }
        n
    }

    /// The pixels that [`Columns::at`] reads for eight spots.
    pub struct Eight(Corners);

    impl<const CH: usize> Columns<'_, CH> {
        /// Looks up the spots `i..i + 8`.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub fn eight(&self, s: &Spots, i: usize) -> Eight {
            assert!(i + 8 <= SPAN);
            // SAFETY: eight values each.
            let load = |v: &[i32; SPAN]| unsafe { _mm256_loadu_si256(v.as_ptr().add(i).cast()) };
            let (t0, r0) = (load(&s.t0), load(&s.r0));
            let width = _mm256_set1_epi32(self.width as i32);
            let from = _mm256_set1_epi32(self.from as i32);
            let row0 = _mm256_mullo_epi32(t0, width);
            let at = corners(
                _mm256_add_epi32(row0, _mm256_sub_epi32(r0, from)),
                _mm256_sub_epi32(load(&s.r1), r0),
                _mm256_sub_epi32(_mm256_mullo_epi32(load(&s.t1), width), row0),
            );
            let last = self.pixels.len() as i32 - if CH == 4 { 1 } else { 2 };
            let last = _mm256_set1_epi32(last);
            // Unsigned, so that a negative index fails too.
            let ok = at.iter().fold(CH >= 3 && self.pixels.len() > 1, |ok, v| {
                // SAFETY: eight values.
                let v = unsafe { _mm256_loadu_si256(v.as_ptr().cast()) };
                let in_range = _mm256_cmpeq_epi32(_mm256_min_epu32(v, last), v);
                ok & (_mm256_movemask_epi8(in_range) == -1)
            });
            assert!(ok, "polar sample outside the image");
            Eight(at)
        }

        /// The samples at spots `i + j` and `i + j + 1` of [`Self::eight`],
        /// `j` even. With three channels the fourth value is arbitrary.
        ///
        /// # Safety
        /// `eight` must come from the same image.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub unsafe fn two(&self, s: &Spots, i: usize, eight: &Eight, j: usize) -> __m256 {
            assert!(j < 7 && i + j + 1 < SPAN);
            // SAFETY: `eight` checked the indices.
            unsafe {
                let fx = spread2(s.fr_r.as_ptr().add(i + j));
                let fy = spread2(s.fr_t.as_ptr().add(i + j));
                bilinear2(self.pixels.as_ptr(), &eight.0, j, fx, fy)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Centres inside, on the border of and far outside the frame.
    const CASES: [(usize, usize, f32, f32); 9] = [
        (40, 23, 19.5, 11.0),
        (40, 23, 0.0, 0.0),
        (40, 23, 39.0, 5.3),
        (40, 23, 90.25, 11.0),
        (40, 23, -300.0, 500.0),
        (1, 1, 0.0, 0.0),
        (1, 30, 0.0, 14.5),
        (30, 1, 7.0, 0.0),
        (33, 9, 16.0, -120.0),
    ];

    fn grid(w: usize, h: usize, cx: f32, cy: f32, nt: usize) -> Grid {
        let dx = cx.abs().max((cx - (w - 1) as f32).abs());
        let dy = cy.abs().max((cy - (h - 1) as f32).abs());
        let nr = (dx * dx + dy * dy).sqrt().ceil() as usize + 1;
        Grid::new(w, h, cx, cy, nr, nt)
    }

    #[test]
    fn angular_rows_equal_the_whole_image() {
        let (nr, nt) = (211, 40);
        let polar: Vec<[f32; 3]> = (0..nr * nt)
            .map(|i| std::array::from_fn(|c| ((i * 7 + c * 13) % 31) as f32 * 0.37 - 2.0))
            .collect();
        let kernel: Vec<f32> = (0..23).map(|i| 0.01 + i as f32 * 0.003).collect();
        let all = blur_theta(&polar, nr, nt, &kernel, 1);
        let ranges: Vec<(usize, usize)> = (0..nt)
            .map(|t| (t * 5 % 17, [211, 0, 100, 97][t % 4]))
            .collect();
        let mut out = vec![[0.0f32; 3]; nr * nt];
        blur_theta_rows(&polar, nr, nt, &kernel, 0, &ranges, &mut out);
        for (i, (o, all)) in out.iter().zip(&all).enumerate() {
            let (a, b) = ranges[i / nr];
            let inside = (a..b).contains(&(i % nr));
            assert_eq!(*o, if inside { *all } else { [0.0; 3] });
        }
    }

    #[test]
    fn grid_rows_and_spots_equal_the_whole_images() {
        for (w, h, cx, cy) in CASES {
            for nt in [1, 7, 90, 1440] {
                let g = grid(w, h, cx, cy, nt);
                let f: Vec<[f32; 4]> = (0..w * h)
                    .map(|i| std::array::from_fn(|c| ((i * 7 + c * 13) % 31) as f32 * 0.37 - 2.0))
                    .collect();
                let all = to_polar(&f, w, h, cx, cy, g.nr, nt, 1);
                let used = g.used();
                let mut out = vec![[f32::NAN; 4]; g.nr * nt];
                for (t, &(a, b)) in used.iter().enumerate() {
                    g.unwrap_row(&f, t, a, &mut out[t * g.nr + a..t * g.nr + b]);
                    assert_eq!(
                        out[t * g.nr + a..t * g.nr + b],
                        all[t * g.nr + a..t * g.nr + b]
                    );
                }
                let columns = Columns {
                    pixels: &out,
                    from: 0,
                    width: g.nr,
                };
                // The same with three channels, all rows at once.
                let mut three = vec![[f32::NAN; 3]; g.nr * nt + 1];
                g.unwrap_rows(&f, 0, &used, &mut three[..g.nr * nt], g.nr, |c| c);
                let columns3 = Columns {
                    pixels: &three,
                    from: 0,
                    width: g.nr,
                };
                let mut all_spots3 = [[0.0f32; 4]; SPAN];
                let mut s = Spots::default();
                let mut all_spots = [[0.0f32; 4]; SPAN];
                for y in 0..h {
                    for x0 in (0..w).step_by(SPAN) {
                        let n = SPAN.min(w - x0);
                        g.locate(y, x0, n, &mut s);
                        columns.all(&s, &mut all_spots[..n]);
                        columns3.all(&s, &mut all_spots3[..n]);
                        for i in 0..n {
                            assert_eq!(all_spots[i], columns.at(&s, i));
                            assert_eq!(all_spots3[i][..3], all_spots[i][..3]);
                            assert_eq!(columns3.at(&s, i)[..3], all_spots[i][..3]);
                            let (dx, dy) = ((x0 + i) as f32 - cx, y as f32 - cy);
                            let t = ae_detmath::atan2(dy as f64, dx as f64);
                            let t = if t < 0.0 {
                                t + std::f64::consts::TAU
                            } else {
                                t
                            };
                            let ft = (t / std::f64::consts::TAU * nt as f64) as f32;
                            let r = (dx * dx + dy * dy).sqrt();
                            let want = sample_polar(&all, g.nr, nt, ft, r);
                            // The unused part is NaN: nothing reads it.
                            assert_eq!(
                                columns.at(&s, i),
                                want,
                                "{w}x{h} {cx} {cy} {nt} {x0}+{i} {y}"
                            );
                        }
                    }
                }
            }
        }
    }
}
