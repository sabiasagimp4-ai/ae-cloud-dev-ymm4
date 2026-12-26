//! 8-bit frames in and out, eight pixels at a time. Every value is that of
//! the pixel formulas in [`one_in`] and [`one_out`]; designed in
//! `blood/effects/84_paint/frame.blood`.

use super::{luma3, pack, unpack, unpremul, Rgb};
use ae_plugin_kit::host_pixels::{from_bgra8, to_bgra8};

/// Colours (premultiplied) and alpha of a pixel of a frame.
fn one_in(px: [u8; 4]) -> (Rgb, f32) {
    let [r, g, b, a] = from_bgra8(px);
    ([r * a, g * a, b * a], a)
}

/// The painting `to` blended with its source, in premultiplied space.
#[inline(always)]
pub fn blend(from: Rgb, to: Rgb, mix: f32, alpha: f32) -> [f32; 4] {
    let mut p = [0.0, 0.0, 0.0, alpha];
    for c in 0..3 {
        p[c] = from[c] + (to[c] - from[c]) * mix;
    }
    unpremul(p)
}

/// A row of a frame. Without `alpha` it is known to be 1 everywhere.
pub fn row_in(px: &[u8], out: &mut [Rgb], alpha: Option<&mut [f32]>) {
    let n = out.len();
    assert!(px.len() == 4 * n && alpha.as_ref().is_none_or(|a| a.len() == n));
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        done = n / 8 * 8;
        let alpha = alpha.as_ref().map(|a| a.as_ptr().cast_mut());
        // SAFETY: AVX2 is present, `done` pixels are in all the slices.
        unsafe { avx2::row_in(px.as_ptr(), out.as_mut_ptr().cast(), alpha, done) };
    }
    let mut alpha = alpha;
    for i in done..n {
        let (colour, a) = one_in([px[4 * i], px[4 * i + 1], px[4 * i + 2], px[4 * i + 3]]);
        out[i] = colour;
        if let Some(alpha) = &mut alpha {
            alpha[i] = a;
        }
    }
}

/// [`luma3`] of a row.
pub fn lumas(row: &[Rgb], out: &mut [f32]) {
    assert!(row.len() == out.len());
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        done = row.len() / 8 * 8;
        // SAFETY: AVX2 is present, `done` pixels are in both slices.
        unsafe { avx2::lumas(row.as_ptr().cast(), out.as_mut_ptr(), done) };
    }
    for (o, p) in out.iter_mut().zip(row).skip(done) {
        *o = luma3(*p);
    }
}

/// [`pack`] of a row of colours.
pub fn packs(colours: &[f32], out: &mut [u32]) {
    assert!(colours.len() == 3 * out.len());
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        done = out.len() / 8 * 8;
        // SAFETY: AVX2 is present, `done` pixels are in both slices.
        unsafe { avx2::packs(colours.as_ptr(), out.as_mut_ptr(), done) };
    }
    for (o, c) in out.iter_mut().zip(colours.chunks_exact(3)).skip(done) {
        *o = pack([c[0], c[1], c[2]]);
    }
}

/// The sums of the channels. The flag tells whether all numbers are whole
/// multiples of 2^-31 from 0 to 1, as those of 8-bit material are: then up
/// to 2^22 of them add up exactly, in any order.
pub fn sums(px: &[Rgb]) -> ([f64; 3], bool) {
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    let (mut sum, mut whole) = ([0.0f64; 3], true);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        done = px.len() / 8 * 8;
        // SAFETY: AVX2 is present, and so are the pixels.
        (sum, whole) = unsafe { avx2::sums(px.as_ptr().cast(), done) };
    }
    const UNIT: f32 = (1u32 << 31) as f32;
    for px in &px[done..] {
        for (s, v) in sum.iter_mut().zip(px) {
            let u = v * UNIT;
            whole &= (0.0..=UNIT).contains(&u) && u.floor() == u;
            *s += *v as f64;
        }
    }
    (sum, whole)
}

/// The colours of a painted row.
#[derive(Clone, Copy)]
pub enum Paint<'a> {
    /// [`super::pack`]ed.
    Flat(&'a [u32]),
    Shaded(&'a [Rgb]),
}

/// The bytes of [`blend`] for a row; without `alpha` it is 1 everywhere.
pub fn row_out(src: &[Rgb], paint: Paint, mix: f32, alpha: Option<&[f32]>, out: &mut [u8]) {
    let n = src.len();
    let len = match paint {
        Paint::Flat(p) => p.len(),
        Paint::Shaded(p) => p.len(),
    };
    assert!(out.len() == 4 * n && len == n && alpha.is_none_or(|a| a.len() == n));
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        done = n / 8 * 8;
        let alpha = alpha.map(|a| a.as_ptr());
        // SAFETY: AVX2 is present, `done` pixels are in all the slices.
        unsafe {
            avx2::row_out(
                src.as_ptr().cast(),
                paint,
                mix,
                alpha,
                out.as_mut_ptr(),
                done,
            )
        };
    }
    for i in done..n {
        let to = match paint {
            Paint::Flat(p) => unpack(p[i]),
            Paint::Shaded(p) => p[i],
        };
        let p = blend(src[i], to, mix, alpha.map_or(1.0, |a| a[i]));
        out[4 * i..][..4].copy_from_slice(&to_bgra8(p));
    }
}

/// A painted row of an opaque frame that is not mixed with its source. The
/// source and the painting are both whole steps of 1/255: what the
/// subtraction and the addition round away is far less than half a step.
pub fn row_plain(paint: &[u32], out: &mut [u8]) {
    for (p, o) in paint.iter().zip(out.chunks_exact_mut(4)) {
        let bgra = (p & 0xff) << 16 | p & 0xff00 | p >> 16 & 0xff | 0xff00_0000;
        o.copy_from_slice(&bgra.to_le_bytes());
    }
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::Paint;
    use std::arch::x86_64::*;

    /// Eight (r g b) apart.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn apart([a, b, c]: [__m256; 3]) -> [__m256; 3] {
        let pick = |v, i| _mm256_permutevar8x32_ps(v, i);
        [
            pick(
                _mm256_blend_ps::<0b0010_0100>(_mm256_blend_ps::<0b1001_0010>(a, b), c),
                _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5),
            ),
            pick(
                _mm256_blend_ps::<0b0100_1001>(_mm256_blend_ps::<0b0010_0100>(a, b), c),
                _mm256_setr_epi32(1, 4, 7, 2, 5, 0, 3, 6),
            ),
            pick(
                _mm256_blend_ps::<0b1001_0010>(_mm256_blend_ps::<0b0100_1001>(a, b), c),
                _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7),
            ),
        ]
    }

    /// Eight (r g b) side by side: [`apart`] backwards.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn together([r, g, b]: [__m256; 3]) -> [__m256; 3] {
        let pick = |v, i| _mm256_permutevar8x32_ps(v, i);
        // Every number goes to its place in the vector that it belongs to.
        let r = pick(r, _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5));
        let g = pick(g, _mm256_setr_epi32(5, 0, 3, 6, 1, 4, 7, 2));
        let b = pick(b, _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7));
        [
            _mm256_blend_ps::<0b0010_0100>(_mm256_blend_ps::<0b1001_0010>(r, g), b),
            _mm256_blend_ps::<0b0100_1001>(_mm256_blend_ps::<0b0010_0100>(r, g), b),
            _mm256_blend_ps::<0b1001_0010>(_mm256_blend_ps::<0b0100_1001>(r, g), b),
        ]
    }

    /// # Safety
    /// Needs AVX2 and `n` (a multiple of 8) pixels everywhere.
    #[target_feature(enable = "avx2")]
    pub unsafe fn row_in(px: *const u8, out: *mut f32, alpha: Option<*mut f32>, n: usize) {
        let byte = _mm256_set1_epi32(255);
        let full = _mm256_set1_ps(255.0);
        for i in (0..n).step_by(8) {
            let v = _mm256_loadu_si256(px.add(4 * i).cast());
            let part = |v| _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, byte)), full);
            let mut c = [
                part(_mm256_srli_epi32::<16>(v)),
                part(_mm256_srli_epi32::<8>(v)),
                part(v),
            ];
            if let Some(alpha) = alpha {
                let a = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(v)), full);
                let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
                // Straight as the host decodes it, then premultiplied.
                c = c.map(|c| _mm256_mul_ps(_mm256_and_ps(_mm256_div_ps(c, a), some), a));
                _mm256_storeu_ps(alpha.add(i), a);
            }
            for (k, v) in together(c).into_iter().enumerate() {
                _mm256_storeu_ps(out.add(3 * i + 8 * k), v);
            }
        }
    }

    /// # Safety
    /// Needs AVX2 and `n` (a multiple of 8) pixels and numbers.
    #[target_feature(enable = "avx2")]
    pub unsafe fn lumas(px: *const f32, out: *mut f32, n: usize) {
        let k = [0.2126, 0.7152, 0.0722].map(|v| _mm256_set1_ps(v));
        for i in (0..n).step_by(8) {
            let [r, g, b] = colours(px.add(3 * i));
            let v = _mm256_add_ps(_mm256_mul_ps(r, k[0]), _mm256_mul_ps(g, k[1]));
            _mm256_storeu_ps(out.add(i), _mm256_add_ps(v, _mm256_mul_ps(b, k[2])));
        }
    }

    /// # Safety
    /// Needs AVX2 and `n` (a multiple of 8) pixels in both.
    #[target_feature(enable = "avx2")]
    pub unsafe fn packs(colours: *const f32, out: *mut u32, n: usize) {
        for i in (0..n).step_by(8) {
            let [r, g, b] = self::colours(colours.add(3 * i)).map(|v| whole(v));
            let v = _mm256_or_si256(
                _mm256_or_si256(r, _mm256_slli_epi32::<8>(g)),
                _mm256_slli_epi32::<16>(b),
            );
            _mm256_storeu_si256(out.add(i).cast(), v);
        }
    }

    /// The steps of [`super::pack`].
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn whole(v: __m256) -> __m256i {
        // Not a number becomes 0.
        let v = _mm256_max_ps(v, _mm256_setzero_ps());
        let v = _mm256_min_ps(v, _mm256_set1_ps(1.0));
        _mm256_cvttps_epi32(_mm256_mul_ps(v, _mm256_set1_ps(255.0)))
    }

    /// # Safety
    /// Needs AVX2 and `n` (a multiple of 8) pixels.
    #[target_feature(enable = "avx2")]
    pub unsafe fn sums(px: *const f32, n: usize) -> ([f64; 3], bool) {
        let unit = _mm256_set1_ps((1u32 << 31) as f32);
        let mut whole = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        let mut acc = [_mm256_setzero_pd(); 6];
        for i in (0..n).step_by(8) {
            for k in 0..3 {
                let v = _mm256_loadu_ps(px.add(3 * i + 8 * k));
                let u = _mm256_mul_ps(v, unit);
                let least = _mm256_cmp_ps::<_CMP_GE_OQ>(u, _mm256_setzero_ps());
                let most = _mm256_cmp_ps::<_CMP_LE_OQ>(u, unit);
                let even = _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_floor_ps(u), u);
                whole = _mm256_and_ps(whole, _mm256_and_ps(even, _mm256_and_ps(least, most)));
                let (a, b) = (_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
                acc[2 * k] = _mm256_add_pd(acc[2 * k], _mm256_cvtps_pd(a));
                acc[2 * k + 1] = _mm256_add_pd(acc[2 * k + 1], _mm256_cvtps_pd(b));
            }
        }
        let mut all = [0.0f64; 24];
        for (o, a) in all.chunks_exact_mut(4).zip(acc) {
            _mm256_storeu_pd(o.as_mut_ptr(), a);
        }
        let mut sum = [0.0; 3];
        for (i, v) in all.iter().enumerate() {
            sum[i % 3] += v;
        }
        (sum, _mm256_movemask_ps(whole) == 255)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn colours(p: *const f32) -> [__m256; 3] {
        apart([0, 8, 16].map(|i| _mm256_loadu_ps(p.add(i))))
    }

    /// # Safety
    /// Needs AVX2 and `n` (a multiple of 8) pixels everywhere.
    #[target_feature(enable = "avx2")]
    pub unsafe fn row_out(
        src: *const f32,
        paint: Paint,
        mix: f32,
        alpha: Option<*const f32>,
        out: *mut u8,
        n: usize,
    ) {
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let (byte, full) = (_mm256_set1_epi32(255), _mm256_set1_ps(255.0));
        let mix = _mm256_set1_ps(mix);
        // `max` gives its second operand for NaN: 0.
        let step = |v| {
            let v = _mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(v, zero), one), full);
            _mm256_cvttps_epi32(_mm256_add_ps(v, _mm256_set1_ps(0.5)))
        };
        for i in (0..n).step_by(8) {
            let from = colours(src.add(3 * i));
            let to = match paint {
                Paint::Flat(p) => {
                    let v = _mm256_loadu_si256(p.as_ptr().add(i).cast());
                    let part =
                        |v| _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, byte)), full);
                    [
                        part(v),
                        part(_mm256_srli_epi32::<8>(v)),
                        part(_mm256_srli_epi32::<16>(v)),
                    ]
                }
                Paint::Shaded(p) => colours(p.as_ptr().add(i).cast()),
            };
            let mut c = [zero; 3];
            for ((c, from), to) in c.iter_mut().zip(from).zip(to) {
                *c = _mm256_add_ps(from, _mm256_mul_ps(_mm256_sub_ps(to, from), mix));
            }
            let mut a = one;
            if let Some(alpha) = alpha {
                a = _mm256_loadu_ps(alpha.add(i));
                let k = _mm256_div_ps(one, a);
                let whole = _mm256_cmp_ps::<_CMP_EQ_OQ>(a, one);
                let some = _mm256_cmp_ps::<_CMP_NLE_UQ>(a, _mm256_set1_ps(1e-6));
                for c in &mut c {
                    let straight = _mm256_blendv_ps(_mm256_mul_ps(*c, k), *c, whole);
                    *c = _mm256_mul_ps(_mm256_and_ps(straight, some), a);
                }
            }
            let [r, g, b] = c.map(step);
            let v = _mm256_or_si256(
                _mm256_or_si256(b, _mm256_slli_epi32::<8>(g)),
                _mm256_or_si256(_mm256_slli_epi32::<16>(r), _mm256_slli_epi32::<24>(step(a))),
            );
            _mm256_storeu_si256(out.add(4 * i).cast(), v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame of all bytes and alphas in and out, whole rows against
    /// single pixels.
    #[test]
    fn rows_equal_the_pixel_formulas() {
        let n = 256 * 7 + 5;
        for a in 0..=255u8 {
            let px: Vec<u8> = (0..n)
                .flat_map(|i| {
                    let v = |k: usize| ((i * k + i / 256) % 256) as u8;
                    [v(1), v(3), v(7), if i % 3 == 0 { v(5) } else { a }]
                })
                .collect();
            let (mut src, mut alpha) = (vec![[9.0; 3]; n], vec![9.0; n]);
            row_in(&px, &mut src, Some(&mut alpha));
            let paint: Vec<u32> = (0..n as u32)
                .map(|i| i * 40503 + a as u32 & 0xff_ffff)
                .collect();
            let shaded: Vec<Rgb> = paint.iter().map(|&p| unpack(p).map(|v| v * 1.1)).collect();
            let mut out = vec![0u8; 4 * n];
            for mix in [1.0, 0.5, 0.0] {
                row_out(&src, Paint::Flat(&paint), mix, Some(&alpha), &mut out);
                for i in 0..n {
                    let (c, a) = one_in(px[4 * i..][..4].try_into().unwrap());
                    assert_eq!((src[i], alpha[i]), (c, a));
                    assert_eq!(
                        out[4 * i..][..4],
                        to_bgra8(blend(c, unpack(paint[i]), mix, a))
                    );
                }
                row_out(&src, Paint::Shaded(&shaded), mix, Some(&alpha), &mut out);
                for i in 0..n {
                    assert_eq!(
                        out[4 * i..][..4],
                        to_bgra8(blend(src[i], shaded[i], mix, alpha[i]))
                    );
                }
            }
        }
    }

    #[test]
    fn painting_opaque_frames_needs_no_source() {
        for from in 0..256u32 {
            let src = [unpack(from | from << 8 | from << 16); 256];
            let paint: Vec<u32> = (0..256).map(|p| p | p << 8 | p << 16).collect();
            let (mut a, mut b) = (vec![0u8; 1024], vec![0u8; 1024]);
            row_out(&src, Paint::Flat(&paint), 1.0, None, &mut a);
            row_plain(&paint, &mut b);
            assert!(a == b);
        }
    }
}
