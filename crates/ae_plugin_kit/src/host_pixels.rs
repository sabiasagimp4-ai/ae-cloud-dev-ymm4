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
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    (pixels / 65_536).clamp(1, cores.min(8))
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
        let row = &data[y * stride..y * stride + w * 4];
        for (px, d) in row.chunks_exact(4).zip(dst) {
            *d = from_bgra8([px[0], px[1], px[2], px[3]]);
        }
    })
}

/// Encode a straight image as premultiplied BGRA8. HDR colour
/// saturates, as in any 8-bit format.
pub fn encode_bgra8(img: &Image, out: &mut [u8], stride: usize) {
    let w = img.width;
    encode(out, stride, w, img.height, |y, dst| {
        for (px, d) in img.pixels[y * w..(y + 1) * w]
            .iter()
            .zip(dst.chunks_exact_mut(4))
        {
            d.copy_from_slice(&to_bgra8(*px));
        }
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
