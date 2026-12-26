//! Frame conversion for the YMM4 FFI crates: premultiplied BGRA8 /
//! RGBA32F (what Direct2D hands over) to and from the straight RGBA
//! f32 [`Image`] the effect cores work on.
//!
//! The arithmetic per pixel is the one every `*_ffi` crate used to
//! carry itself; here it runs on several threads. On one thread the
//! round trip of a 1080p frame took about 20 ms, more than a whole
//! 60 fps frame before any effect had done its work. Rows are
//! independent, so the pixels do not depend on the thread count.

use crate::image::Image;
use crate::parallel::{new_rows, par_rows};
use crate::simd::with_avx2;

/// Threads for a conversion of `pixels` pixels. It is memory-bound:
/// more than eight threads cost more to start than they save.
fn threads(pixels: usize) -> usize {
    (pixels / 65_536).clamp(1, crate::parallel::cores().min(8))
}

/// The byte conversion used at every 8-bit boundary in this repo
/// (same rounding as `ae_preview::write_png`); NaN becomes 0.
pub fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// One premultiplied BGRA8 pixel as straight RGBA.
#[inline(always)]
pub fn from_bgra8([b, g, r, a]: [u8; 4]) -> [f32; 4] {
    let a = a as f32 / 255.0;
    let straight = |c: u8| if a > 0.0 { (c as f32 / 255.0) / a } else { 0.0 };
    [straight(r), straight(g), straight(b), a]
}

/// One straight RGBA pixel as premultiplied BGRA8.
#[inline(always)]
pub fn to_bgra8([r, g, b, a]: [f32; 4]) -> [u8; 4] {
    [to_u8(b * a), to_u8(g * a), to_u8(r * a), to_u8(a)]
}

/// Whether every pixel of a BGRA8 frame has alpha 255.
pub fn is_opaque(data: &[u8], stride: usize, w: usize, h: usize) -> bool {
    let opaque = std::sync::atomic::AtomicBool::new(true);
    crate::parallel::for_each_row_range(h, threads(w * h), |rows| {
        with_avx2(|| {
            for y in rows {
                let row = &data[y * stride..][..w * 4];
                if row.chunks_exact(4).fold(255, |m, p| m & p[3]) != 255 {
                    opaque.store(false, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
            }
        })
    });
    opaque.into_inner()
}

/// Writes a premultiplied BGRA8 frame pixel by pixel from straight
/// colours `get(pixel index)`, without an image in between.
pub fn write_bgra8(
    out: &mut [u8],
    stride: usize,
    w: usize,
    h: usize,
    get: impl Fn(usize) -> [f32; 4] + Sync,
) {
    encode(out, stride, w, h, |y, dst| {
        for (x, d) in dst.chunks_exact_mut(4).take(w).enumerate() {
            d.copy_from_slice(&to_bgra8(get(y * w + x)));
        }
    });
}

fn decode(w: usize, h: usize, row_into: impl Fn(usize, &mut [[f32; 4]]) + Sync) -> Image {
    // SAFETY: `row_into` writes every pixel of its row.
    let pixels = unsafe {
        new_rows(w * h, w, 32, threads(w * h), |first_row, rows| {
            with_avx2(|| {
                for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                    row_into(first_row + r, row);
                }
            })
        })
    };
    Image::new(w, h, pixels)
}

/// Runs `row_from(y, row)` for every row of `out`. The last row may be
/// shorter than `stride` (no padding after it).
fn encode<T: Send>(
    out: &mut [T],
    stride: usize,
    w: usize,
    h: usize,
    row_from: impl Fn(usize, &mut [T]) + Sync,
) {
    par_rows(out, stride, 32, threads(w * h), |y0, rows| {
        with_avx2(|| {
            for (y, row) in (y0..h).zip(rows.chunks_mut(stride)) {
                row_from(y, row);
            }
        })
    });
}

/// Decode premultiplied BGRA8 into a straight image. A fully
/// transparent pixel's hidden colour is not in the data; it becomes 0.
pub fn decode_bgra8(data: &[u8], stride: usize, w: usize, h: usize) -> Image {
    decode(w, h, |y, dst| {
        decode_row_bgra8(&data[y * stride..y * stride + w * 4], dst);
    })
}

/// [`from_bgra8`] of a row: `src` holds `dst.len()` pixels.
pub fn decode_row_bgra8(src: &[u8], dst: &mut [[f32; 4]]) {
    assert_eq!(src.len(), dst.len() * 4);
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::decode(src, dst) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (px, d) in src.chunks_exact(4).zip(dst).skip(done) {
        *d = from_bgra8([px[0], px[1], px[2], px[3]]);
    }
}

/// [`to_bgra8`] of a row: `dst` holds `src.len()` pixels.
pub fn encode_row_bgra8(src: &[[f32; 4]], dst: &mut [u8]) {
    assert_eq!(dst.len(), src.len() * 4);
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::encode(src, dst) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (px, d) in src.iter().zip(dst.chunks_exact_mut(4)).skip(done) {
        d.copy_from_slice(&to_bgra8(*px));
    }
}

/// Eight pixels per step, designed in `blood/shared/host_pixels.blood`; the
/// arithmetic per value is that of [`from_bgra8`] and [`to_bgra8`].
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub fn decode(src: &[u8], dst: &mut [[f32; 4]]) -> usize {
        let n = dst.len().min(src.len() / 4) / 8 * 8;
        let full = _mm256_set1_ps(255.0);
        // One pixel's bytes as four integers, in the order R G B A.
        let rgba = _mm256_setr_epi8(
            2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1, 3, -1, -1, -1, //
            6, -1, -1, -1, 5, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1,
        );
        let opaque = _mm256_set1_epi32(0xff00_0000u32 as i32);
        for i in (0..n).step_by(8) {
            // SAFETY: eight pixels at i are inside both slices.
            unsafe {
                let px = _mm256_loadu_si256(src.as_ptr().add(i * 4).cast());
                let all = _mm256_testc_si256(px, opaque) == 1;
                for j in 0..4 {
                    let two = _mm_loadl_epi64(src.as_ptr().add((i + 2 * j) * 4).cast());
                    let c = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(two), rgba);
                    let mut c = _mm256_div_ps(_mm256_cvtepi32_ps(c), full);
                    if !all {
                        let a = _mm256_permute_ps::<0xff>(c);
                        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
                        let straight = _mm256_and_ps(_mm256_div_ps(c, a), some);
                        c = _mm256_blend_ps::<0x88>(straight, c);
                    }
                    _mm256_storeu_ps(dst.as_mut_ptr().add(i + 2 * j).cast(), c);
                }
            }
        }
        n
    }

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub fn encode(src: &[[f32; 4]], dst: &mut [u8]) -> usize {
        let n = src.len().min(dst.len() / 4) / 8 * 8;
        let one = _mm256_set1_ps(1.0);
        let bgra = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15, //
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        );
        for i in (0..n).step_by(8) {
            // SAFETY: eight pixels at i are inside both slices.
            unsafe {
                let two = |j: usize| {
                    let p = _mm256_loadu_ps(src.as_ptr().add(i + 2 * j).cast());
                    let a = _mm256_blend_ps::<0x88>(_mm256_permute_ps::<0xff>(p), one);
                    // `max` gives its second operand for NaN: 0.
                    let v = _mm256_max_ps(_mm256_mul_ps(p, a), _mm256_setzero_ps());
                    let v = _mm256_mul_ps(_mm256_min_ps(v, one), _mm256_set1_ps(255.0));
                    _mm256_cvttps_epi32(_mm256_add_ps(v, _mm256_set1_ps(0.5)))
                };
                let (a, b) = (
                    _mm256_packs_epi32(two(0), two(1)),
                    _mm256_packs_epi32(two(2), two(3)),
                );
                let v = _mm256_packus_epi16(a, b);
                // Pixels 0 2 4 6 | 1 3 5 7 to their order.
                let v = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                let v = _mm256_shuffle_epi8(v, bgra);
                _mm256_storeu_si256(dst.as_mut_ptr().add(i * 4).cast(), v);
            }
        }
        n
    }
}

/// Encode a straight image as premultiplied BGRA8. HDR colour
/// saturates, as in any 8-bit format.
pub fn encode_bgra8(img: &Image, out: &mut [u8], stride: usize) {
    let w = img.width;
    encode(out, stride, w, img.height, |y, dst| {
        encode_row_bgra8(&img.pixels[y * w..(y + 1) * w], &mut dst[..w * 4]);
    });
}

/// Decode premultiplied RGBA32F. With alpha 1 this is an exact
/// identity; with alpha 0 the colour is 0. `stride` is in f32 units.
pub fn decode_rgba32f(data: &[f32], stride: usize, w: usize, h: usize) -> Image {
    decode(w, h, |y, dst| {
        let row = &data[y * stride..y * stride + w * 4];
        for (px, d) in row.chunks_exact(4).zip(dst) {
            let a = px[3];
            let straight = |c: f32| if a > 0.0 { c / a } else { 0.0 };
            *d = [straight(px[0]), straight(px[1]), straight(px[2]), a];
        }
    })
}

/// Encode as premultiplied RGBA32F. No clamping: HDR values survive.
/// `stride` is in f32 units.
pub fn encode_rgba32f(img: &Image, out: &mut [f32], stride: usize) {
    let w = img.width;
    encode(out, stride, w, img.height, |y, dst| {
        for (px, d) in img.pixels[y * w..(y + 1) * w]
            .iter()
            .zip(dst.chunks_exact_mut(4))
        {
            let a = px[3];
            d.copy_from_slice(&[px[0] * a, px[1] * a, px[2] * a, a]);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Threaded frames equal the plain per-pixel formula, padding is
    /// neither read into the image nor written.
    #[test]
    fn threaded_round_trip_matches_the_formula_and_keeps_padding() {
        for (w, h, pad) in [(1, 1, 0), (7, 3, 12), (700, 500, 0), (701, 503, 20)] {
            let stride = w * 4 + pad;
            let len = stride * (h - 1) + w * 4;
            let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 251) as u8).collect();
            let img = decode_bgra8(&src, stride, w, h);
            let mut out = vec![0xAB; len];
            encode_bgra8(&img, &mut out, stride);
            for y in 0..h {
                for x in 0..w {
                    let i = y * stride + x * 4;
                    let a = src[i + 3] as f32 / 255.0;
                    let s = |c: u8| if a > 0.0 { (c as f32 / 255.0) / a } else { 0.0 };
                    let want = [s(src[i + 2]), s(src[i + 1]), s(src[i]), a];
                    assert_eq!(img.pixels[y * w + x], want);
                    let b = [
                        to_u8(want[2] * a),
                        to_u8(want[1] * a),
                        to_u8(want[0] * a),
                        to_u8(a),
                    ];
                    assert_eq!(out[i..i + 4], b);
                }
                if y + 1 < h {
                    assert!(out[y * stride + w * 4..(y + 1) * stride]
                        .iter()
                        .all(|&b| b == 0xAB));
                }
            }
        }
        let mut frame = vec![255u8; 700 * 4 * 500];
        assert!(is_opaque(&frame, 700 * 4, 700, 500));
        frame[(499 * 700 + 699) * 4 + 3] = 254;
        assert!(!is_opaque(&frame, 700 * 4, 700, 500));
        assert_eq!(to_u8(f32::NAN), 0);
        assert_eq!(to_u8(7.0), 255);
    }

    #[test]
    fn rows_equal_the_pixel_formula_for_any_value() {
        let odd = [
            f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
            -0.0,
            0.0,
            1e-40,
            3e9,
            -2.0,
        ];
        let src: Vec<[f32; 4]> = (0..4099usize)
            .map(|i| {
                std::array::from_fn(|c| match (i * 7 + c * 3) % 11 {
                    k @ 0..=7 if i % 5 == 0 => odd[k],
                    _ => (i * 13 + c * 101) as f32 % 1021.0 / 900.0,
                })
            })
            .collect();
        let mut out = vec![0u8; src.len() * 4];
        encode_row_bgra8(&src, &mut out);
        for (p, o) in src.iter().zip(out.chunks_exact(4)) {
            assert_eq!(to_bgra8(*p), o, "{p:?}");
        }
    }

    #[test]
    fn float_keeps_hdr() {
        let (w, h) = (300, 300);
        let src: Vec<f32> = (0..w * h)
            .flat_map(|i| [i as f32 * 0.01, 2.0, -0.5, 1.0])
            .collect();
        let img = decode_rgba32f(&src, w * 4, w, h);
        let mut out = vec![0.0; src.len()];
        encode_rgba32f(&img, &mut out, w * 4);
        assert_eq!(src, out);
    }
}

#[cfg(target_arch = "x86_64")]
pub mod lanes;
