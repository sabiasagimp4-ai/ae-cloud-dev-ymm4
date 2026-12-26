//! Stroke directions: the smoothed structure tensor of a picture, and the
//! paths along it.

use super::frame::lumas;
use super::{blur, gaussian_kernel, gradient_at, products, Rgb};
use ae_plugin_kit::parallel::new_rows;
use ae_plugin_kit::simd::with_avx2;

/// The blurred luma of a picture.
pub fn blurred_luma(img: &[Rgb], w: usize, h: usize, sigma: f32, workers: usize) -> Vec<f32> {
    // SAFETY: floats, all written.
    unsafe {
        blur::blurred::<1, f32>(
            (w, h),
            &gaussian_kernel(sigma),
            workers,
            |y, x, out| lumas(&img[y * w + x..][..out.len()], out),
            |_, _, sums, out| out.copy_from_slice(sums),
        )
    }
}

/// [`products`] of the gradient of a plane.
pub fn gradient_products(plane: &[f32], w: usize, h: usize, workers: usize) -> Vec<Rgb> {
    // SAFETY: every pixel is written.
    unsafe {
        new_rows(w * h, w, 16, workers, |y0, rows: &mut [Rgb]| {
            for (k, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = y0 + k;
                #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
                let mut done = 0;
                #[cfg(target_arch = "x86_64")]
                if y > 0 && y + 1 < h && w > 2 && std::arch::is_x86_feature_detected!("avx2") {
                    row[0] = products(gradient_at(plane, w, h, 0, y));
                    done = 1 + (w - 2) / 8 * 8;
                    let line = |y: usize| plane[y * w..][..w].as_ptr();
                    // SAFETY: AVX2 is present; three rows, and a column on
                    // either side.
                    avx2::products(
                        [line(y - 1), line(y), line(y + 1)].map(|l| l.add(1)),
                        row[1..].as_mut_ptr().cast(),
                        done - 1,
                    );
                }
                for (x, o) in row.iter_mut().enumerate().skip(done) {
                    *o = products(gradient_at(plane, w, h, x, y));
                }
            }
        })
    }
}

/// Turns directions by an angle that is a smooth field.
pub struct Swirl<'a> {
    pub field: &'a [f32],
    /// What the field is divided by.
    pub most: f32,
    /// The angle for 1.
    pub amp: f64,
}

impl Swirl<'_> {
    #[inline(always)]
    fn angle(&self, i: usize) -> f64 {
        (self.field[i] / self.most) as f64 * self.amp
    }
}

/// A field of directions: the smoothed tensor (xx, xy, yy) at (x, y).
pub struct Flow<'a, T> {
    pub w: usize,
    pub h: usize,
    pub tensor: T,
    pub swirl: Option<Swirl<'a>>,
}

/// Stroke direction (perpendicular to the gradient) from the
/// Gaussian-smoothed structure tensor — the standard equivalent of the
/// paper's RBF orientation gathering. A unit vector whose sign is
/// arbitrary (a stroke direction is an axis, not an arrow).
#[inline(always)]
fn tensor_direction([jxx, jxy, jyy]: [f32; 3]) -> [f32; 2] {
    let theta =
        0.5 * ae_detmath::atan2(2.0 * jxy as f64, (jxx - jyy) as f64) + std::f64::consts::FRAC_PI_2;
    let (sin, cos) = ae_detmath::sin_cos(theta);
    [cos as f32, sin as f32]
}

/// [`tensor_direction`] of four tensors, turned by `phi`.
#[inline(always)]
fn directions(tensors: [[f32; 3]; 4], phi: Option<[f64; 4]>) -> [[f32; 2]; 4] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        return unsafe { avx2::directions(tensors, phi) };
    }
    let mut out = tensors.map(tensor_direction);
    if let Some(phi) = phi {
        for (d, phi) in out.iter_mut().zip(phi) {
            let (sin, cos) = ae_detmath::sin_cos(phi);
            let [x, y] = d.map(|v| v as f64);
            *d = [(x * cos - y * sin) as f32, (x * sin + y * cos) as f32];
        }
    }
    out
}

impl<T: Fn(usize, usize) -> [f32; 3]> Flow<'_, T> {
    /// The direction at a pixel.
    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> [f32; 2] {
        let phi = self.swirl.as_ref().map(|s| [s.angle(y * self.w + x); 4]);
        directions([(self.tensor)(x, y); 4], phi)[0]
    }

    /// The directions at (x0, y0), (x1, y0), (x0, y1), (x1, y1).
    #[inline(always)]
    fn four(&self, [x0, x1]: [usize; 2], [y0, y1]: [usize; 2]) -> [[f32; 2]; 4] {
        let t = &self.tensor;
        let tensors = [t(x0, y0), t(x1, y0), t(x0, y1), t(x1, y1)];
        let phi = self.swirl.as_ref().map(|s| {
            let phi = |x: usize, y: usize| s.angle(y * self.w + x);
            [phi(x0, y0), phi(x1, y0), phi(x0, y1), phi(x1, y1)]
        });
        directions(tensors, phi)
    }

    /// Bilinear sample at a continuous position, coordinates clamped to the
    /// frame (scipy `map_coordinates` order 1, mode "nearest").
    #[inline(always)]
    fn sample_bilinear(&self, sx: f64, sy: f64) -> [f32; 2] {
        let x = sx.clamp(0.0, (self.w - 1) as f64);
        let y = sy.clamp(0.0, (self.h - 1) as f64);
        // Not negative: the conversion rounds down.
        let (x0, y0) = (x as usize, y as usize);
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = (x - x0 as f64) as f32;
        let fy = (y - y0 as f64) as f32;
        let corners = self.four([x0, x1], [y0, y1]);
        std::array::from_fn(|c| {
            let top = corners[0][c] * (1.0 - fx) + corners[1][c] * fx;
            let bot = corners[2][c] * (1.0 - fx) + corners[3][c] * fx;
            top * (1.0 - fy) + bot * fy
        })
    }

    /// The unit direction at a position, heading like (dx, dy).
    #[inline(always)]
    fn sample(&self, cx: f64, cy: f64, dx: f64, dy: f64) -> Option<(f64, f64)> {
        let ix = cx.round_ties_even() as i64;
        let iy = cy.round_ties_even() as i64;
        if !(0 <= ix && ix < self.w as i64 && 0 <= iy && iy < self.h as i64) {
            return None;
        }
        let [vx, vy] = self.sample_bilinear(cx, cy);
        let (mut vx, mut vy) = (vx as f64, vy as f64);
        if vx * dx + vy * dy < 0.0 {
            vx = -vx;
            vy = -vy;
        }
        let n = (vx * vx + vy * vy).sqrt();
        if n < 1e-6 {
            return None;
        }
        Some((vx / n, vy / n))
    }

    #[inline(always)]
    fn walk(
        &self,
        (sx, sy): (f64, f64),
        (mut dx, mut dy): (f64, f64),
        step: f64,
        n_steps: usize,
        pts: &mut Vec<(f64, f64)>,
    ) {
        let (mut cx, mut cy) = (sx, sy);
        for _ in 0..n_steps {
            let Some(d) = self.sample(cx, cy, dx, dy) else {
                break;
            };
            dx = 0.8 * d.0 + 0.2 * dx;
            dy = 0.8 * d.1 + 0.2 * dy;
            let n = (dx * dx + dy * dy).sqrt();
            dx /= n;
            dy /= n;
            cx += dx * step;
            cy += dy * step;
            if !(0.0 <= cx && cx < self.w as f64 && 0.0 <= cy && cy < self.h as f64) {
                break;
            }
            pts.push((cx, cy));
        }
    }

    /// Walk the direction field from an anchor, both ways (the
    /// prototype's `trace_field` with back = true): each step
    /// samples the field bilinearly at the current position,
    /// flips it to keep heading, blends 0.8 new + 0.2 old, and
    /// advances. The anchor itself is part of the polyline.
    pub fn trace(&self, x: f64, y: f64, step: f64, n_steps: usize) -> Vec<(f64, f64)> {
        with_avx2(|| {
            let ix = (x.round_ties_even() as usize).min(self.w - 1);
            let iy = (y.round_ties_even() as usize).min(self.h - 1);
            let [dx, dy] = self.at(ix, iy).map(|v| v as f64);
            let mut pts = Vec::with_capacity(2 * n_steps + 1);
            self.walk((x, y), (-dx, -dy), step, n_steps, &mut pts);
            pts.reverse();
            pts.push((x, y));
            self.walk((x, y), (dx, dy), step, n_steps, &mut pts);
            pts
        })
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::super::frame::avx2::together;
    use ae_detmath::x4::avx2::{atan2, sin_cos};
    use std::arch::x86_64::*;

    /// (xx, xy, yy) of the central differences around the numbers of the
    /// middle one of three rows.
    ///
    /// # Safety
    /// Needs AVX2 and `n` (a multiple of 8) numbers, and one on either side.
    #[target_feature(enable = "avx2")]
    pub unsafe fn products([up, at, dn]: [*const f32; 3], out: *mut f32, n: usize) {
        let half = _mm256_set1_ps(0.5);
        for i in (0..n).step_by(8) {
            let diff = |a: *const f32, b: *const f32| {
                _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)), half)
            };
            let x = diff(at.add(i + 1), at.add(i).sub(1));
            let y = diff(dn.add(i), up.add(i));
            let p = [
                _mm256_mul_ps(x, x),
                _mm256_mul_ps(x, y),
                _mm256_mul_ps(y, y),
            ];
            for (k, v) in together(p).into_iter().enumerate() {
                _mm256_storeu_ps(out.add(3 * i + 8 * k), v);
            }
        }
    }

    /// [`super::tensor_direction`] of four tensors, turned by `phi`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn directions(j: [[f32; 3]; 4], phi: Option<[f64; 4]>) -> [[f32; 2]; 4] {
        let row = |c: usize| _mm_setr_ps(j[0][c], j[1][c], j[2][c], j[3][c]);
        let (xx, xy, yy) = (row(0), row(1), row(2));
        let set = |v| _mm256_set1_pd(v);
        let b = _mm256_mul_pd(set(2.0), _mm256_cvtps_pd(xy));
        let a = _mm256_cvtps_pd(_mm_sub_ps(xx, yy));
        let theta = _mm256_add_pd(
            _mm256_mul_pd(set(0.5), atan2(b, a)),
            set(std::f64::consts::FRAC_PI_2),
        );
        let (sin, cos) = sin_cos(theta);
        let (mut x, mut y) = (_mm256_cvtpd_ps(cos), _mm256_cvtpd_ps(sin));
        if let Some(p) = phi {
            let (sin, cos) = sin_cos(_mm256_setr_pd(p[0], p[1], p[2], p[3]));
            let (dx, dy) = (_mm256_cvtps_pd(x), _mm256_cvtps_pd(y));
            x = _mm256_cvtpd_ps(_mm256_sub_pd(
                _mm256_mul_pd(dx, cos),
                _mm256_mul_pd(dy, sin),
            ));
            y = _mm256_cvtpd_ps(_mm256_add_pd(
                _mm256_mul_pd(dx, sin),
                _mm256_mul_pd(dy, cos),
            ));
        }
        let mut out = [[0.0f32; 2]; 4];
        // SAFETY: eight floats.
        unsafe {
            _mm_storeu_ps(out[0].as_mut_ptr(), _mm_unpacklo_ps(x, y));
            _mm_storeu_ps(out[2].as_mut_ptr(), _mm_unpackhi_ps(x, y));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_corners_equal_the_single_ones() {
        let mut rng = ae_detmath::SplitMix64::new(3);
        let (w, h) = (61, 9);
        let plane: Vec<f32> = (0..w * h).map(|_| rng.next_f64() as f32).collect();
        let tensors = gradient_products(&plane, w, h, 2);
        for (i, p) in tensors.iter().enumerate() {
            assert_eq!(*p, products(gradient_at(&plane, w, h, i % w, i / w)));
        }
        let swirl = Swirl {
            field: &plane,
            most: 0.7,
            amp: 3.0,
        };
        let flow = Flow {
            w,
            h,
            tensor: |x: usize, y: usize| tensors[y * w + x],
            swirl: Some(swirl),
        };
        for i in 0..w * h {
            let [x, y] = tensor_direction(tensors[i]).map(|v| v as f64);
            let (sin, cos) = ae_detmath::sin_cos((plane[i] / 0.7) as f64 * 3.0);
            let want = [(x * cos - y * sin) as f32, (x * sin + y * cos) as f32];
            assert_eq!(flow.at(i % w, i / w), want);
        }
    }
}
