//! Frames as rows of linear light, and rows of linear light as frames:
//! what the effects that work in linear light do before and after their own
//! work, without a straight sRGB image in between.
//!
//! The values are those of `decode_bgra8` + [`srgb_to_linear`] and of
//! [`linear_to_srgb`] + `encode_bgra8`, from tables: 8-bit channels have
//! few values, and which byte a linear value becomes is a step function.

use super::{linear_to_srgb, linear_to_srgb_slice, srgb_to_linear_slice};
use crate::host_pixels::{from_bgra8, to_bgra8, to_u8};
use crate::image::finite_or_zero;
use std::borrow::Cow;
use std::sync::OnceLock;

/// The pixels an effect reads.
#[derive(Clone, Copy)]
pub enum Frame<'a> {
    /// The host's premultiplied BGRA8 rows, `stride` bytes apart.
    Bgra8 { data: &'a [u8], stride: usize },
    /// Straight sRGB pixels, row by row.
    Straight(&'a [[f32; 4]]),
}

impl Frame<'_> {
    /// Row `y` (of a frame as wide as `out`) in linear light with straight
    /// alpha. Non-finite values are read as 0, alpha is clipped to 0..1.
    pub fn linear_row(&self, y: usize, out: &mut [[f32; 4]]) {
        let w = out.len();
        match self {
            Frame::Bgra8 { data, stride } => bgra8_to_linear(&data[y * stride..][..w * 4], out),
            Frame::Straight(pixels) => {
                let src = &pixels[y * w..][..w];
                for (o, p) in out.iter_mut().zip(src) {
                    *o = p.map(finite_or_zero);
                }
                srgb_to_linear_slice(out.as_flattened_mut());
                for (o, p) in out.iter_mut().zip(src) {
                    o[3] = finite_or_zero(p[3]).clamp(0.0, 1.0);
                }
            }
        }
    }
}

/// Where an effect's rows of linear light go.
pub struct Rows<'a, T> {
    /// The rows, `row_len` items from one to the next.
    pub out: &'a mut [T],
    pub row_len: usize,
    /// Items per pixel.
    pub per: usize,
    /// Converts pixels to items.
    pub put: fn(&[[f32; 4]], &mut [T]),
}

impl<'a> Rows<'a, u8> {
    /// Premultiplied BGRA8 rows, `stride` bytes apart.
    pub fn bgra8(out: &'a mut [u8], stride: usize) -> Self {
        Rows {
            out,
            row_len: stride,
            per: 4,
            put: linear_to_bgra8,
        }
    }
}

impl<'a> Rows<'a, [f32; 4]> {
    /// Straight sRGB pixels of a frame `w` pixels wide.
    pub fn straight(out: &'a mut [[f32; 4]], w: usize) -> Self {
        Rows {
            out,
            row_len: w,
            per: 1,
            put: linear_to_straight,
        }
    }
}

/// A host's input and output buffer for a core that reads some rows while it
/// writes others: the input is copied if the two overlap (filtering in
/// place).
///
/// # Safety
/// The buffers must be valid for reads and writes of their lengths, and only
/// used through the result as long as that lives.
pub unsafe fn separate<'a>(
    input: *const u8,
    in_len: usize,
    output: *mut u8,
    out_len: usize,
) -> (Cow<'a, [u8]>, &'a mut [u8]) {
    let (a, b) = (input as usize, output as usize);
    let input = std::slice::from_raw_parts(input, in_len);
    let input = if a < b + out_len && b < a + in_len {
        Cow::Owned(input.to_vec())
    } else {
        Cow::Borrowed(input)
    };
    (input, std::slice::from_raw_parts_mut(output, out_len))
}

/// `srgb_to_linear` of the straight value of every byte: index
/// `alpha << 8 | channel`.
fn linear_of_byte() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t: Vec<f32> = (0..=0xffffu16)
            .map(|i| from_bgra8([i as u8, 0, 0, (i >> 8) as u8])[2])
            .collect();
        srgb_to_linear_slice(&mut t);
        t
    })
}

/// A row of premultiplied BGRA8 as linear light with straight alpha.
pub fn bgra8_to_linear(src: &[u8], out: &mut [[f32; 4]]) {
    let table: &[f32; 65536] = linear_of_byte().try_into().expect("65536 values");
    for (o, p) in out.iter_mut().zip(src.chunks_exact(4)) {
        let a = (p[3] as usize) << 8;
        *o = [
            table[a | p[2] as usize],
            table[a | p[1] as usize],
            table[a | p[0] as usize],
            p[3] as f32 / 255.0,
        ];
    }
}

/// A premultiplied BGRA8 row decoded and encoded again: a fully transparent
/// pixel loses its hidden colour, everything else stays.
pub fn copy_bgra8(src: &[u8], out: &mut [u8]) {
    for (o, p) in out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        o.copy_from_slice(if p[3] == 0 { &[0; 4] } else { p });
    }
}

/// The byte of an opaque pixel's linear value.
fn byte_of_linear(v: f32) -> u8 {
    to_u8(linear_to_srgb(v))
}

/// The bits of 2^-13, below which every byte is 0, and of 1.
const LOW: u32 = 0x3900_0000;
const HIGH: u32 = 0x3f80_0000;
/// Values with the same upper `32 - SHIFT` bits share a table entry.
const SHIFT: u32 = 15;
const STEPS: usize = ((HIGH - LOW) >> SHIFT) as usize + 1;

/// [`byte_of_linear`] for the bits `LOW..=HIGH`. An entry holds the byte at
/// its first value in the upper half, and in the lower half the offset at
/// which the next byte begins (`1 << SHIFT` if that is in a later entry).
///
/// The function never decreases: neighbouring f32 differ by 6e-8 relative,
/// which moves the f64 power far more than its error of about 1e-15, and
/// everything after it is rounding.
fn steps() -> &'static [u32; STEPS] {
    static TABLE: OnceLock<[u32; STEPS]> = OnceLock::new();
    TABLE.get_or_init(|| {
        // The first bits of every byte from 1.
        let mut first = [0u32; 256];
        for b in 1..256 {
            let (mut lo, mut hi) = (first[b - 1].max(LOW), HIGH);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if byte_of_linear(f32::from_bits(mid)) as usize >= b {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            first[b] = lo;
        }
        std::array::from_fn(|i| {
            let start = LOW + ((i as u32) << SHIFT);
            let byte = first[1..].iter().take_while(|&&f| f <= start).count();
            let next = first.get(byte + 1).map_or(1 << SHIFT, |f| f - start);
            assert!(first.get(byte + 2).is_none_or(|f| f - start >= 1 << SHIFT));
            (byte as u32) << 16 | next.min(1 << SHIFT)
        })
    })
}

/// A row of linear light with straight alpha as premultiplied BGRA8.
pub fn linear_to_bgra8(src: &[[f32; 4]], out: &mut [u8]) {
    assert_eq!(out.len(), src.len() * 4);
    let table = steps();
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::linear_to_bgra8(src, out, table) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (p, o) in src.iter().zip(out.chunks_exact_mut(4)).skip(done) {
        if p[3] == 1.0 {
            // NaN is 0.
            let byte = |v: f32| {
                let v = if v > f32::from_bits(LOW) {
                    v
                } else {
                    f32::from_bits(LOW)
                };
                let bits = v.min(1.0).to_bits();
                let e = table[((bits - LOW) >> SHIFT) as usize];
                ((e >> 16) + ((bits & ((1 << SHIFT) - 1)) >= (e & 0xffff)) as u32) as u8
            };
            o.copy_from_slice(&[byte(p[2]), byte(p[1]), byte(p[0]), 255]);
        } else {
            let [r, g, b, a] = *p;
            let rgba = [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b), a];
            o.copy_from_slice(&to_bgra8(rgba));
        }
    }
}

/// A row of linear light as straight sRGB pixels.
pub fn linear_to_straight(src: &[[f32; 4]], out: &mut [[f32; 4]]) {
    out.copy_from_slice(src);
    linear_to_srgb_slice(out.as_flattened_mut());
    for (o, p) in out.iter_mut().zip(src) {
        o[3] = p[3];
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::imaging::avx2::linear_to_srgb;
    use std::arch::x86_64::*;

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub fn linear_to_bgra8(src: &[[f32; 4]], out: &mut [u8], table: &[u32; STEPS]) -> usize {
        let n = src.len() / 8 * 8;
        let one = _mm256_set1_ps(1.0);
        let bgra = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15, //
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        );
        for (src, out) in src.chunks_exact(8).zip(out.chunks_exact_mut(32)) {
            // SAFETY: eight pixels each; the table index is at most
            // (HIGH - LOW) >> SHIFT.
            unsafe {
                let p: [__m256; 4] =
                    std::array::from_fn(|j| _mm256_loadu_ps(src.as_ptr().add(2 * j).cast()));
                let a = p.map(|p| _mm256_permute_ps::<0xff>(p));
                let all = _mm256_and_ps(_mm256_and_ps(a[0], a[1]), _mm256_and_ps(a[2], a[3]));
                let any = _mm256_or_ps(_mm256_or_ps(a[0], a[1]), _mm256_or_ps(a[2], a[3]));
                let opaque = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(all, one),
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(any, one),
                );
                let q: [__m256i; 4] = if _mm256_movemask_ps(opaque) == 0xff {
                    p.map(|p| {
                        // The second operand of `max` for NaN.
                        let v = _mm256_max_ps(p, _mm256_set1_ps(f32::from_bits(LOW)));
                        let bits = _mm256_castps_si256(_mm256_min_ps(v, one));
                        let low = _mm256_set1_epi32(LOW as i32);
                        let at = _mm256_srli_epi32::<{ SHIFT as i32 }>(_mm256_sub_epi32(bits, low));
                        let e = _mm256_i32gather_epi32::<4>(table.as_ptr().cast(), at);
                        let rest = _mm256_and_si256(bits, _mm256_set1_epi32((1 << SHIFT) - 1));
                        let next = _mm256_and_si256(e, _mm256_set1_epi32(0xffff));
                        let below = _mm256_cmpgt_epi32(next, rest);
                        // The byte, minus one where the next has not begun.
                        let byte = _mm256_add_epi32(
                            _mm256_srli_epi32::<16>(e),
                            _mm256_add_epi32(below, _mm256_set1_epi32(1)),
                        );
                        _mm256_blend_epi32::<0x88>(byte, _mm256_set1_epi32(255))
                    })
                } else {
                    std::array::from_fn(|j| {
                        let v = _mm256_blend_ps::<0x88>(linear_to_srgb(p[j]), one);
                        let v = _mm256_max_ps(_mm256_mul_ps(v, a[j]), _mm256_setzero_ps());
                        let v = _mm256_mul_ps(_mm256_min_ps(v, one), _mm256_set1_ps(255.0));
                        _mm256_cvttps_epi32(_mm256_add_ps(v, _mm256_set1_ps(0.5)))
                    })
                };
                let v = _mm256_packus_epi16(
                    _mm256_packs_epi32(q[0], q[1]),
                    _mm256_packs_epi32(q[2], q[3]),
                );
                // Pixels 0 2 4 6 | 1 3 5 7 to their order.
                let v = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_shuffle_epi8(v, bgra));
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imaging::srgb_to_linear;

    fn bytes() -> Vec<u8> {
        (0..=0xffffu16)
            .flat_map(|i| [i as u8, (i >> 3) as u8, (i as u8) ^ 0x5a, (i >> 8) as u8])
            .collect()
    }

    #[test]
    fn rows_equal_the_way_through_a_straight_image() {
        let src = bytes();
        let mut lin = vec![[0.0f32; 4]; src.len() / 4];
        bgra8_to_linear(&src, &mut lin);
        let straight: Vec<[f32; 4]> = src
            .chunks_exact(4)
            .map(|p| from_bgra8([p[0], p[1], p[2], p[3]]))
            .collect();
        let mut same = lin.clone();
        Frame::Straight(&straight).linear_row(0, &mut same);
        for ((l, s), m) in lin.iter().zip(&straight).zip(&same) {
            let [r, g, b, a] = *s;
            let want = [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a];
            assert_eq!(l.map(f32::to_bits), want.map(f32::to_bits));
            assert_eq!(m.map(f32::to_bits), want.map(f32::to_bits));
        }
        let mut copy = vec![0u8; src.len()];
        copy_bgra8(&src, &mut copy);
        for (c, s) in copy.chunks_exact(4).zip(&straight) {
            assert_eq!(c, to_bgra8(*s));
        }
    }

    /// Every `step`th f32 from below the first step to above 1.
    fn check_bytes(step: usize) {
        let special = [
            0.0,
            -0.0,
            -3.0,
            f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
            1e30,
        ];
        let values: Vec<f32> = (LOW - 0x10_0000..HIGH + 0x1000)
            .step_by(step)
            .map(f32::from_bits)
            .chain(special)
            .collect();
        for values in values.chunks(3 * 1001) {
            for alpha in [1.0, 0.4] {
                let src: Vec<[f32; 4]> = values
                    .chunks_exact(3)
                    .map(|v| [v[0], v[1], v[2], alpha])
                    .collect();
                let mut got = vec![0u8; src.len() * 4];
                linear_to_bgra8(&src, &mut got);
                let mut straight = src.clone();
                linear_to_straight(&src, &mut straight);
                for ((g, p), s) in got.chunks_exact(4).zip(&src).zip(&straight) {
                    let [r, g1, b, a] = *p;
                    let want = [linear_to_srgb(r), linear_to_srgb(g1), linear_to_srgb(b), a];
                    assert_eq!(want.map(f32::to_bits), s.map(f32::to_bits));
                    assert_eq!(g, to_bgra8(want), "{p:?}");
                }
            }
        }
    }

    #[test]
    fn bytes_equal_the_transfer_function() {
        check_bytes(997);
    }

    /// Takes a few seconds in a release build.
    #[test]
    #[ignore]
    fn bytes_equal_the_transfer_function_for_every_f32() {
        check_bytes(1);
    }
}
