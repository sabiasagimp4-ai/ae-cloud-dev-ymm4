//! Moments of the likeness to the middle pixel, over square windows: four
//! windows side by side, because every sum has to keep its order.

use super::Rgb;

/// Sums of i, i x, i y, i x x, i y y and i x y over a window.
pub type Sums = [f64; 6];

/// numpy `pad(mode="reflect")` index mapping (mirror about
/// the edge sample, edge not repeated): the generalised
/// reflection for any pad width.
pub fn reflect_index(i: i64, n: i64) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * n - 2;
    let mut m = i.rem_euclid(period);
    if m >= n {
        m = period - m;
    }
    m as usize
}

/// How alike two colours are: 1 if equal, 0 from `d0` on.
#[inline(always)]
fn likeness(p: Rgb, c: Rgb, d0: f32) -> f32 {
    let d2 = ((p[0] - c[0]) * (p[0] - c[0])
        + (p[1] - c[1]) * (p[1] - c[1])
        + (p[2] - c[2]) * (p[2] - c[2]))
        / 3.0;
    let d = d2.sqrt();
    let t = d / d0;
    if d < d0 {
        (1.0 - t * t) * (1.0 - t * t)
    } else {
        0.0
    }
}

/// The sums over the windows of `2 r + 1` pixels around the spots; the
/// coordinates are relative to the spot, the picture is reflected.
pub fn sums(img: &[Rgb], w: usize, h: usize, spots: &[(i32, i32)], r: usize, d0: f32) -> Vec<Sums> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let mut out = Vec::with_capacity(spots.len() + 3);
        let mut room = vec![[0.0; 3]; 2 * r + 9];
        let mut rows = vec![0.0; 4 * (2 * r + 9)];
        for some in spots.chunks(4) {
            let four = std::array::from_fn(|k| some[k.min(some.len() - 1)]);
            // SAFETY: AVX2 is present; the room fits the window.
            out.extend(unsafe { avx2::four(img, (w, h), four, r, d0, &mut room, &mut rows) });
        }
        // Sums of repeated spots at the end.
        out.truncate(spots.len());
        return out;
    }
    let one = |&(jx, jy): &(i32, i32)| {
        let c = img[jy as usize * w + jx as usize];
        let mut s = [0.0; 6];
        for ky in 0..2 * r + 1 {
            let wy = ky as i64 - r as i64;
            let row = reflect_index(jy as i64 + wy, h as i64) * w;
            for kx in 0..2 * r + 1 {
                let wx = kx as i64 - r as i64;
                let i = likeness(img[row + reflect_index(jx as i64 + wx, w as i64)], c, d0);
                if i > 0.0 {
                    let (i, x, y) = (i as f64, wx as f64, wy as f64);
                    let terms = [i, i * x, i * y, i * x * x, i * y * y, i * x * y];
                    for (s, t) in s.iter_mut().zip(terms) {
                        *s += t;
                    }
                }
            }
        }
        s
    };
    spots.iter().map(one).collect()
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::super::frame::avx2::apart;
    use super::{reflect_index, Rgb, Sums};
    use std::arch::x86_64::*;

    /// [`super::likeness`] of `n` pixels (whole vectors of them) to `c`;
    /// false if it is 0 for all.
    ///
    /// # Safety
    /// Needs AVX2 and room for whole vectors in both.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn likeness(px: *const f32, c: [__m256; 3], d0: f32, out: *mut f32, n: usize) -> bool {
        let (one, three, d0v) = (_mm256_set1_ps(1.0), _mm256_set1_ps(3.0), _mm256_set1_ps(d0));
        // Certainly too far, with much room for rounding.
        let far = _mm256_set1_ps(3.001 * d0 * d0);
        let mut any = false;
        for i in (0..n).step_by(8) {
            let p = apart([0, 8, 16].map(|k| _mm256_loadu_ps(px.add(3 * i + k))));
            let square = |k: usize| {
                let d = _mm256_sub_ps(p[k], c[k]);
                _mm256_mul_ps(d, d)
            };
            let q = _mm256_add_ps(_mm256_add_ps(square(0), square(1)), square(2));
            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(q, far)) == 0 {
                _mm256_storeu_ps(out.add(i), _mm256_setzero_ps());
                continue;
            }
            any = true;
            let d = _mm256_sqrt_ps(_mm256_div_ps(q, three));
            let t = _mm256_div_ps(d, d0v);
            let u = _mm256_sub_ps(one, _mm256_mul_ps(t, t));
            let near = _mm256_cmp_ps::<_CMP_LT_OQ>(d, d0v);
            _mm256_storeu_ps(out.add(i), _mm256_and_ps(_mm256_mul_ps(u, u), near));
        }
        any
    }

    /// The sums of four windows. `room` holds a row of pixels, `rows` four
    /// rows of numbers, both of 2 r + 9.
    ///
    /// # Safety
    /// Needs AVX2 and spots inside the picture.
    #[target_feature(enable = "avx2")]
    pub unsafe fn four(
        img: &[Rgb],
        (w, h): (usize, usize),
        spots: [(i32, i32); 4],
        r: usize,
        d0: f32,
        room: &mut [Rgb],
        rows: &mut [f32],
    ) -> [Sums; 4] {
        let n = 2 * r + 1;
        let whole = n.next_multiple_of(8);
        assert!(room.len() >= whole && rows.len() >= 4 * whole);
        let middle =
            spots.map(|(x, y)| img[y as usize * w + x as usize].map(|v| _mm256_set1_ps(v)));
        let mut acc = [_mm256_setzero_pd(); 6];
        for ky in 0..n {
            let y = ky as i64 - r as i64;
            let mut any = false;
            for (k, &(sx, sy)) in spots.iter().enumerate() {
                let row = reflect_index(sy as i64 + y, h as i64) * w;
                let x0 = sx as i64 - r as i64;
                let inside =
                    x0 >= 0 && row + x0 as usize + whole <= img.len() && sx as usize + r < w;
                let px = if inside {
                    img.as_ptr().add(row + x0 as usize)
                } else {
                    for (i, p) in room[..n].iter_mut().enumerate() {
                        *p = img[row + reflect_index(x0 + i as i64, w as i64)];
                    }
                    room.as_ptr()
                };
                let out = rows.as_mut_ptr().add(k * whole);
                any |= likeness(px.cast(), middle[k], d0, out, whole);
                // What the last vector has too much.
                for i in n..whole {
                    *out.add(i) = 0.0;
                }
            }
            if !any {
                continue;
            }
            let y = _mm256_set1_pd(y as f64);
            let step = _mm256_set1_pd(1.0);
            let mut x = _mm256_set1_pd(-(r as f64));
            for i in (0..whole).step_by(4) {
                let l = [0, 1, 2, 3].map(|k| _mm_loadu_ps(rows.as_ptr().add(k * whole + i)));
                let (a, b) = (_mm_unpacklo_ps(l[0], l[1]), _mm_unpackhi_ps(l[0], l[1]));
                let (c, d) = (_mm_unpacklo_ps(l[2], l[3]), _mm_unpackhi_ps(l[2], l[3]));
                let columns = [
                    _mm_movelh_ps(a, c),
                    _mm_movehl_ps(c, a),
                    _mm_movelh_ps(b, d),
                    _mm_movehl_ps(d, b),
                ];
                // Zeros add nothing: the sums are never -0.
                for v in columns {
                    let i = _mm256_cvtps_pd(v);
                    let ix = _mm256_mul_pd(i, x);
                    let iy = _mm256_mul_pd(i, y);
                    let terms = [
                        i,
                        ix,
                        iy,
                        _mm256_mul_pd(ix, x),
                        _mm256_mul_pd(iy, y),
                        _mm256_mul_pd(ix, y),
                    ];
                    for (a, t) in acc.iter_mut().zip(terms) {
                        *a = _mm256_add_pd(*a, t);
                    }
                    x = _mm256_add_pd(x, step);
                }
            }
        }
        let mut out = [[0.0; 6]; 4];
        for (k, a) in acc.into_iter().enumerate() {
            let mut four = [0.0; 4];
            _mm256_storeu_pd(four.as_mut_ptr(), a);
            for (o, v) in out.iter_mut().zip(four) {
                o[k] = v;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_windows_equal_the_plain_loop() {
        let mut rng = ae_detmath::SplitMix64::new(8);
        let mut v = || rng.next_f64();
        for (w, h) in [(50, 40), (7, 5), (1, 1), (90, 2)] {
            let img: Vec<Rgb> = (0..w * h)
                .map(|i| [0, 1, 2].map(|c| ((i / 9 + c) % 4) as f32 * 0.05 + 0.1 * v() as f32))
                .collect();
            let spots: Vec<(i32, i32)> = (0..7)
                .map(|_| ((v() * w as f64) as i32, (v() * h as f64) as i32))
                .collect();
            for (r, d0) in [(3, 0.17f32), (11, 0.09), (4, 0.03)] {
                let got = sums(&img, w, h, &spots, r, d0);
                for (&(jx, jy), got) in spots.iter().zip(got) {
                    let c = img[jy as usize * w + jx as usize];
                    let mut s = [0.0f64; 6];
                    let r = r as i64;
                    for y in -r..=r {
                        let row = reflect_index(jy as i64 + y, h as i64) * w;
                        for x in -r..=r {
                            let p = img[row + reflect_index(jx as i64 + x, w as i64)];
                            let (i, x, y) = (likeness(p, c, d0) as f64, x as f64, y as f64);
                            if i > 0.0 {
                                s[0] += i;
                                s[1] += i * x;
                                s[2] += i * y;
                                s[3] += i * x * x;
                                s[4] += i * y * y;
                                s[5] += i * x * y;
                            }
                        }
                    }
                    assert_eq!(s, got, "{w} x {h}, r {r}, at {jx} {jy}");
                }
            }
        }
    }
}
