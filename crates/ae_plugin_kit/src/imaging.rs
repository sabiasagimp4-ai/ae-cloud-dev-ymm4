//! Small f32 image helpers that the effect tracks used to copy from one
//! `effect.rs` to the next: the sRGB transfer pair, Rec. 709 luma, the
//! range form of smoothstep, Gaussian kernels, separable blurs and
//! bilinear sampling.
//!
//! Every function here reproduces, bit for bit, the copies the tracks
//! already ship (the unit tests pin the shared behaviour against the
//! original formulas). Tracks whose local copy *differs* — guarded or
//! drifted variants — keep their copy; see the cleanup audit.
//!
//! Transcendentals go through `ae_detmath`, like the copies did, so a
//! native preview matches the .aex pixel for pixel.

use weigh::{weigh_along, weigh_lines};

pub mod light;
pub mod polar;
pub mod weigh;

// ---------------------------------------------------------------------------
// sRGB transfer (the plain pair, as in tracks 15/17/20/21)

/// The f64 core of [`srgb_to_linear`]: the linear segment is divided
/// in f32 first (exactly as the plain pair computes it) and then
/// widened; the power segment is the f64 power itself. Guarded track
/// variants (tracks 16/18/19) wrap this core so their guards see
/// exactly the plain pair's values.
pub fn srgb_to_linear_f64(v: f32) -> f64 {
    if v <= 0.04045 {
        (v / 12.92) as f64
    } else {
        ae_detmath::pow((v as f64 + 0.055) / 1.055, 2.4)
    }
}

/// sRGB-encoded to linear light.
pub fn srgb_to_linear(v: f32) -> f32 {
    srgb_to_linear_f64(v) as f32
}

/// The f64 core of [`linear_to_srgb`]: negative light is clipped to
/// 0 first (as in the plain pair), the linear segment is multiplied
/// in f32 and then widened, and the power segment is evaluated in
/// f64 throughout.
pub fn linear_to_srgb_f64(v: f32) -> f64 {
    let v = v.max(0.0);
    if v <= 0.0031308 {
        (v * 12.92) as f64
    } else {
        1.055 * ae_detmath::pow(v as f64, 1.0 / 2.4) - 0.055
    }
}

/// Linear to sRGB-encoded. Negative light is clipped to 0 first; there is
/// no top clip, so HDR values encode to above 1.
pub fn linear_to_srgb(v: f32) -> f32 {
    linear_to_srgb_f64(v) as f32
}

/// [`srgb_to_linear`] of every value, eight at a time.
pub fn srgb_to_linear_slice(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if ae_detmath::x4::available() {
        // SAFETY: AVX2 is present.
        let done = unsafe { avx2::map(values, |v| avx2::srgb_to_linear(v)) };
        values[done..]
            .iter_mut()
            .for_each(|v| *v = srgb_to_linear(*v));
        return;
    }
    values.iter_mut().for_each(|v| *v = srgb_to_linear(*v));
}

/// [`linear_to_srgb`] of every value, eight at a time.
pub fn linear_to_srgb_slice(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if ae_detmath::x4::available() {
        // SAFETY: AVX2 is present.
        let done = unsafe { avx2::map(values, |v| avx2::linear_to_srgb(v)) };
        values[done..]
            .iter_mut()
            .for_each(|v| *v = linear_to_srgb(*v));
        return;
    }
    values.iter_mut().for_each(|v| *v = linear_to_srgb(*v));
}

/// Eight values at once, the same bits as the scalar functions.
#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use ae_detmath::x4::avx2::pow;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn map(values: &mut [f32], f: impl Fn(__m256) -> __m256) -> usize {
        let n = values.len() / 8 * 8;
        for c in values.chunks_exact_mut(8) {
            // SAFETY: eight values.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), f(_mm256_loadu_ps(c.as_ptr()))) };
        }
        n
    }

    /// `f` of the lanes as doubles, rounded back to f32.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn in_f64(v: __m256, f: impl Fn(__m256d) -> __m256d) -> __m256 {
        let lo = f(_mm256_cvtps_pd(_mm256_castps256_ps128(v)));
        let hi = f(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)));
        _mm256_set_m128(_mm256_cvtpd_ps(hi), _mm256_cvtpd_ps(lo))
    }

    /// [`super::srgb_to_linear`] of every lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn srgb_to_linear(v: __m256) -> __m256 {
        let line = _mm256_div_ps(v, _mm256_set1_ps(12.92));
        let low = _mm256_cmp_ps::<_CMP_LE_OQ>(v, _mm256_set1_ps(0.04045));
        if _mm256_movemask_ps(low) == 0xff {
            return line;
        }
        // 1 where the line is used, so that `pow` stays on its fast path.
        let x = _mm256_blendv_ps(v, _mm256_set1_ps(1.0), low);
        let curve = in_f64(x, |x| {
            let x = _mm256_add_pd(x, _mm256_set1_pd(0.055));
            pow(_mm256_div_pd(x, _mm256_set1_pd(1.055)), 2.4)
        });
        _mm256_blendv_ps(curve, line, low)
    }

    /// [`super::linear_to_srgb`] of every lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn linear_to_srgb(v: __m256) -> __m256 {
        // The second operand, 0, for NaN.
        let v = _mm256_max_ps(v, _mm256_setzero_ps());
        let line = _mm256_mul_ps(v, _mm256_set1_ps(12.92));
        let low = _mm256_cmp_ps::<_CMP_LE_OQ>(v, _mm256_set1_ps(0.0031308));
        if _mm256_movemask_ps(low) == 0xff {
            return line;
        }
        let x = _mm256_blendv_ps(v, _mm256_set1_ps(1.0), low);
        let curve = in_f64(x, |x| {
            let p = _mm256_mul_pd(_mm256_set1_pd(1.055), pow(x, 1.0 / 2.4));
            _mm256_sub_pd(p, _mm256_set1_pd(0.055))
        });
        _mm256_blendv_ps(curve, line, low)
    }
}

/// Rec. 709 luminance of a linear RGB triple.
pub fn luma709(p: [f32; 3]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

// ---------------------------------------------------------------------------
// Smoothstep, range form (the curve itself is `ae_detmath::smoothstep`)

/// 0 below `lo`, 1 above `hi`, a cubic ramp between.
pub fn smoothstep32(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0 below `lo`, 1 above `hi`, a cubic ramp between.
pub fn smoothstep64(lo: f64, hi: f64, x: f64) -> f64 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// Reflection

/// Mirror an out-of-range index into `0..n`, **reflect-101**: the edge
/// sample is *not* repeated (`-1 -> 0`, `-2 -> 1`, `n -> n - 1`), period
/// `2n`. This is scipy's `mode="reflect"` (half-sample symmetric).
///
/// Not to be confused with **reflect-100** (whole-sample symmetric, period
/// `2n - 2`), where the edge sample *is* repeated (`-1 -> 1`,
/// `n -> n - 2`): track 25 uses that different function under the name
/// `reflect`, and the two must never be merged.
pub fn reflect_index(i: isize, n: usize) -> usize {
    if (0..n as isize).contains(&i) {
        return i as usize;
    }
    if n <= 1 {
        return 0;
    }
    let period = (n * 2) as isize;
    let i = i.rem_euclid(period) as usize;
    if i < n {
        i
    } else {
        2 * n - 1 - i
    }
}

// ---------------------------------------------------------------------------
// Gaussian kernels

/// Which radius rule [`gaussian_kernel_ruled`] uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelRadius {
    /// `r = (3 sigma) as usize + 1` (tracks 10/15/17/21/23/27).
    Sigma3Plus1,
    /// `r = round(4 sigma)` (tracks 18/19/20; their three radius formulas
    /// agree on every input they can receive — pinned by a unit test).
    Sigma4Rounded,
}

/// Normalized Gaussian kernel of standard deviation `sigma`, taps
/// `-r..=r` with the [`KernelRadius::Sigma3Plus1`] rule, weights by
/// `ae_detmath::exp`. A sigma that is NaN or at most 0.05 is the identity
/// kernel.
pub fn gaussian_kernel(sigma: f64) -> Vec<f32> {
    gaussian_kernel_ruled(sigma, KernelRadius::Sigma3Plus1)
}

/// [`gaussian_kernel`] with an explicit radius rule. For
/// [`KernelRadius::Sigma4Rounded`] a non-finite sigma is also the
/// identity kernel (tracks 18/19 guard it that way; track 20's copy would
/// try to build an unbounded kernel for `sigma = inf`, which is not
/// behaviour worth preserving).
pub fn gaussian_kernel_ruled(sigma: f64, rule: KernelRadius) -> Vec<f32> {
    match rule {
        KernelRadius::Sigma3Plus1 => {
            if sigma.is_nan() || sigma <= 0.05 {
                return vec![1.0];
            }
            let r = (3.0 * sigma) as usize + 1;
            kernel_from_radius(sigma, r)
        }
        KernelRadius::Sigma4Rounded => {
            if !sigma.is_finite() || sigma <= 0.05 {
                return vec![1.0];
            }
            let r = (4.0 * sigma + 0.5) as usize;
            kernel_from_radius(sigma, r)
        }
    }
}

fn kernel_from_radius(sigma: f64, r: usize) -> Vec<f32> {
    let k: Vec<f64> = (0..=2 * r)
        .map(|i| {
            let d = i as f64 - r as f64;
            ae_detmath::exp(-d * d / (2.0 * sigma * sigma))
        })
        .collect();
    let sum: f64 = k.iter().sum();
    k.iter().map(|v| (v / sum) as f32).collect()
}

// ---------------------------------------------------------------------------
// Separable blur

/// How a blur pass reads outside the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// The edge sample continues (clamp to edge).
    Clamp,
    /// Mirror without repeating the edge sample ([`reflect_index`]).
    Reflect101,
}

fn edge_index(pos: usize, tap: usize, r: usize, n: usize, edge: Edge) -> usize {
    match edge {
        Edge::Clamp => (pos + tap).saturating_sub(r).min(n - 1),
        Edge::Reflect101 => reflect_index(pos as isize + tap as isize - r as isize, n),
    }
}

/// `f` convolved with `kernel` along x. Each row is copied once into an
/// edge-padded scratch row; every pixel still accumulates its taps in
/// kernel order with the same f32 operations.
pub fn blur_channels_h<const CH: usize>(
    f: &[[f32; CH]],
    w: usize,
    h: usize,
    kernel: &[f32],
    edge: Edge,
    workers: usize,
) -> Vec<[f32; CH]> {
    let r = kernel.len() / 2;
    if w == 0 || h == 0 {
        return vec![[0.0f32; CH]; w * h];
    }
    // The columns left and right of the frame.
    let outside: Vec<(usize, usize)> = (0..r)
        .chain(w + r..w + 2 * r)
        .map(|p| (p, edge_index(p, 0, r, w, edge)))
        .collect();
    // SAFETY: arrays of floats; every pixel is written.
    unsafe {
        blurred_rows(w, h, workers, |y0, chunk| {
            let mut padded = vec![[0.0f32; CH]; w + 2 * r];
            for (src, row) in f[y0 * w..].chunks_exact(w).zip(chunk.chunks_exact_mut(w)) {
                padded[r..r + w].copy_from_slice(src);
                for &(p, x) in &outside {
                    padded[p] = src[x];
                }
                weigh_along(padded.as_flattened(), CH, kernel, row.as_flattened_mut());
            }
        })
    }
}

/// A `w x h` image whose rows `f(first_row, rows)` writes completely, in one
/// piece per thread (or a few).
///
/// # Safety
/// As for [`crate::parallel::new_rows`].
unsafe fn blurred_rows<T: Copy + Send>(
    w: usize,
    h: usize,
    workers: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) -> Vec<T> {
    let workers = workers.clamp(1, h.max(1));
    let block = h.div_ceil(crate::pool::pieces(workers)).max(1);
    crate::parallel::new_rows(w * h, w, block, workers, f)
}

/// Bytes of source rows that a filter across rows may keep in use: more
/// would leave the second-level cache.
const ACROSS_BYTES: usize = 1 << 20;

/// `f` convolved with `kernel` along y; each pixel sees its taps in kernel
/// order with the same f32 operations as a per-pixel loop.
pub fn blur_channels_v<const CH: usize>(
    f: &[[f32; CH]],
    w: usize,
    h: usize,
    kernel: &[f32],
    edge: Edge,
    workers: usize,
) -> Vec<[f32; CH]> {
    if w == 0 || h == 0 {
        return vec![[0.0f32; CH]; w * h];
    }
    let r = kernel.len() / 2;
    let f = f.as_flattened();
    let row_len = w * CH;
    // With many taps, a strip of columns at a time.
    let strip = ACROSS_BYTES / 4 / kernel.len().max(1);
    let strip = strip.next_multiple_of(weigh::BLOCK).min(row_len);
    // SAFETY: arrays of floats; every pixel is written.
    unsafe {
        blurred_rows(w, h, workers, |y0, chunk| {
            let mut lines: Vec<&[f32]> = Vec::with_capacity(kernel.len());
            for x in (0..row_len).step_by(strip) {
                let n = strip.min(row_len - x);
                let rows = chunk.as_flattened_mut().chunks_exact_mut(row_len);
                for (dy, row) in rows.enumerate() {
                    lines.clear();
                    lines.extend((0..kernel.len()).map(|i| {
                        let sy = edge_index(y0 + dy, i, r, h, edge);
                        &f[sy * row_len + x..][..n]
                    }));
                    weigh_lines(&lines, kernel, &mut row[x..x + n]);
                }
            }
        })
    }
}

/// Separable convolution of the `CH`-channel field `f`: horizontal with
/// `kx`, then vertical with `ky` (the accumulation order of the tracks'
/// copies).
pub fn blur_channels<const CH: usize>(
    f: &[[f32; CH]],
    w: usize,
    h: usize,
    kx: &[f32],
    ky: &[f32],
    edge: Edge,
    workers: usize,
) -> Vec<[f32; CH]> {
    let tmp = blur_channels_h(f, w, h, kx, edge, workers);
    blur_channels_v(&tmp, w, h, ky, edge, workers)
}

/// `f` convolved with `kernel` along x (clamp to edge).
pub fn blur_plane_h(f: &[f32], w: usize, h: usize, kernel: &[f32], workers: usize) -> Vec<f32> {
    blur_channels_h(f.as_chunks::<1>().0, w, h, kernel, Edge::Clamp, workers).into_flattened()
}

/// `f` convolved with `kernel` along y (clamp to edge). Each pixel sees its
/// taps in kernel order.
pub fn blur_plane_v(f: &[f32], w: usize, h: usize, kernel: &[f32], workers: usize) -> Vec<f32> {
    blur_channels_v(f.as_chunks::<1>().0, w, h, kernel, Edge::Clamp, workers).into_flattened()
}

/// Separable convolution of the scalar field `f` with `kernel` (clamp to
/// edge), horizontal then vertical.
pub fn blur_plane(f: &[f32], w: usize, h: usize, kernel: &[f32], workers: usize) -> Vec<f32> {
    let tmp = blur_plane_h(f, w, h, kernel, workers);
    blur_plane_v(&tmp, w, h, kernel, workers)
}

// ---------------------------------------------------------------------------
// Sampling

/// Bilinear sample of the `CH`-channel field `src` at the fractional
/// position (`x`, `y`), clamped to the edge: outside the frame the edge
/// pixels continue, never black.
pub fn sample_bilinear<const CH: usize>(
    src: &[[f32; CH]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
) -> [f32; CH] {
    debug_assert!(w > 0 && h > 0);
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let mut out = [0.0f32; CH];
    for (c, o) in out.iter_mut().enumerate() {
        let top = src[y0 * w + x0][c] * (1.0 - fx) + src[y0 * w + x1][c] * fx;
        let bot = src[y1 * w + x0][c] * (1.0 - fx) + src[y1 * w + x1][c] * fx;
        *o = top * (1.0 - fy) + bot * fy;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- sRGB ---------------------------------------------------------------

    #[test]
    fn transfer_slices_equal_the_scalar_pair() {
        let mut v: Vec<f32> = (0..40_003).map(|i| (i as f32 - 2000.0) / 9000.0).collect();
        v.extend([f32::NAN, f32::INFINITY, -f32::INFINITY, -0.0, 1e-42, 3e38]);
        v.extend([0.04045, 0.0031308]);
        type Pair = (fn(&mut [f32]), fn(f32) -> f32);
        let pairs: [Pair; 2] = [
            (srgb_to_linear_slice, srgb_to_linear),
            (linear_to_srgb_slice, linear_to_srgb),
        ];
        for (many, one) in pairs {
            let mut a = v.clone();
            many(&mut a);
            for (x, a) in v.iter().zip(a) {
                let b = one(*x);
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "{x}"
                );
            }
        }
    }

    #[test]
    fn srgb_known_values_never_change() {
        // Bits produced by the tracks' copies (via ae_detmath::pow);
        // changing them changes every frame of the tracks using the pair.
        for (v, bits) in [
            (0.04045f32, 0x3b4d_2e31),
            (0.18, 0x3cde_eb3f),
            (0.5, 0x3e5b_2d9a),
            (1.0, 0x3f80_0000),
            (2.0, 0x409e_85e8),
        ] {
            assert_eq!(srgb_to_linear(v).to_bits(), bits, "srgb_to_linear({v})");
        }
        for (v, bits) in [
            (-1.0f32, 0x0000_0000),
            (0.0031308, 0x3d25_aed5),
            (0.18, 0x3eec_36df),
            (0.5, 0x3f3c_405b),
            (1.0, 0x3f80_0000),
            (2.0, 0x3fad_377e),
        ] {
            assert_eq!(linear_to_srgb(v).to_bits(), bits, "linear_to_srgb({v})");
        }
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert_eq!(linear_to_srgb(0.0), 0.0);
    }

    #[test]
    fn srgb_f64_cores_agree_with_the_plain_pair() {
        // The plain pair is the f64 core cast back to f32; the cast
        // must be lossless on the linear segments (f32 arithmetic,
        // widened) and a plain rounding on the power segments.
        for v in [
            -2.0f32, -0.01, 0.0, 0.02, 0.04045, 0.04046, 0.18, 0.5, 1.0, 2.0, 16.0, 1.0e6,
        ] {
            assert_eq!(
                srgb_to_linear_f64(v) as f32,
                srgb_to_linear(v),
                "decode {v}"
            );
            assert_eq!(
                linear_to_srgb_f64(v) as f32,
                linear_to_srgb(v),
                "encode {v}"
            );
        }
        // The decode core's linear segment is the f32 division, widened.
        assert_eq!(srgb_to_linear_f64(0.02), (0.02f32 / 12.92) as f64);
        // The encode core's linear segment is the f32 product, widened.
        assert_eq!(linear_to_srgb_f64(0.002), (0.002f32 * 12.92) as f64);
    }

    #[test]
    fn srgb_roundtrips() {
        for i in 0..=100 {
            let v = i as f32 / 100.0;
            assert!(
                (linear_to_srgb(srgb_to_linear(v)) - v).abs() < 1e-5,
                "at {v}"
            );
        }
    }

    // -- luma / smoothstep ---------------------------------------------------

    #[test]
    fn luma709_weights() {
        assert_eq!(luma709([1.0, 0.0, 0.0]), 0.2126);
        assert_eq!(luma709([0.0, 1.0, 0.0]), 0.7152);
        assert_eq!(luma709([0.0, 0.0, 1.0]), 0.0722);
        assert!((luma709([1.0, 1.0, 1.0]) - 1.0).abs() < 1e-6);
        assert_eq!(luma709([0.0, 0.0, 0.0]), 0.0);
    }

    #[test]
    fn smoothstep_range_form() {
        assert_eq!(smoothstep32(0.2, 0.8, 0.1), 0.0);
        assert_eq!(smoothstep32(0.2, 0.8, 0.2), 0.0);
        assert_eq!(smoothstep32(0.2, 0.8, 0.5), 0.5);
        assert_eq!(smoothstep32(0.2, 0.8, 0.8), 1.0);
        assert_eq!(smoothstep32(0.2, 0.8, 0.9), 1.0);
        assert_eq!(smoothstep64(0.0, 2.0, 1.0), 0.5);
        assert_eq!(smoothstep64(-1.0, 1.0, -2.0), 0.0);
        assert_eq!(smoothstep64(-1.0, 1.0, 2.0), 1.0);
    }

    // -- reflect --------------------------------------------------------------

    /// The loop form the tracks ship (track 21's text): the reference the
    /// shared `rem_euclid` form must agree with everywhere.
    fn reflect_loop(mut i: isize, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let n = n as isize;
        while i < 0 || i >= n {
            if i < 0 {
                i = -i - 1;
            }
            if i >= n {
                i = 2 * n - 1 - i;
            }
        }
        i as usize
    }

    #[test]
    fn reflect101_matches_the_loop_form() {
        for n in 1..=17usize {
            for i in -3 * (n as isize)..=3 * (n as isize) {
                assert_eq!(reflect_index(i, n), reflect_loop(i, n), "i={i} n={n}");
            }
        }
        // The defining property: the edge sample is not repeated.
        assert_eq!(reflect_index(-1, 8), 0);
        assert_eq!(reflect_index(-2, 8), 1);
        assert_eq!(reflect_index(8, 8), 7);
        assert_eq!(reflect_index(9, 8), 6);
        assert_eq!(reflect_index(5, 1), 0);
    }

    // -- kernels --------------------------------------------------------------

    #[test]
    fn kernel_sigma3_rule() {
        assert_eq!(gaussian_kernel(0.0), vec![1.0]);
        assert_eq!(gaussian_kernel(f64::NAN), vec![1.0]);
        assert_eq!(gaussian_kernel(0.05), vec![1.0]);
        let k = gaussian_kernel(2.0);
        assert_eq!(k.len(), 15);
        assert_eq!(k[7].to_bits(), 0x3e4c_4a15);
        assert_eq!(k[0].to_bits(), 0x39e4_cd9d);
        for i in 0..k.len() {
            assert_eq!(k[i], k[k.len() - 1 - i], "kernel is symmetric");
        }
        assert!((k.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    /// Track 18's formula (f64, radius `(4 sigma).round()`).
    fn kernel_ref18(sigma: f64) -> Vec<f32> {
        if !sigma.is_finite() || sigma <= 0.0 {
            return vec![1.0];
        }
        let radius = (4.0 * sigma).round() as usize;
        let mut weights = Vec::with_capacity(radius * 2 + 1);
        let mut sum = 0.0f64;
        for i in 0..=radius * 2 {
            let d = i as f64 - radius as f64;
            let weight = ae_detmath::exp(-(d * d) / (2.0 * sigma * sigma));
            weights.push(weight);
            sum += weight;
        }
        weights.into_iter().map(|v| (v / sum) as f32).collect()
    }

    /// Track 20's formula (f64, radius `(4 sigma + 0.5) as usize`).
    fn kernel_ref20(sigma: f64) -> Vec<f32> {
        if sigma.is_nan() || sigma <= 0.05 {
            return vec![1.0];
        }
        let r = (4.0 * sigma + 0.5) as usize;
        let k: Vec<f64> = (0..=2 * r)
            .map(|i| {
                let d = i as f64 - r as f64;
                ae_detmath::exp(-d * d / (2.0 * sigma * sigma))
            })
            .collect();
        let sum: f64 = k.iter().sum();
        k.iter().map(|v| (v / sum) as f32).collect()
    }

    /// Track 19's formula (sigma is f32 there; radius in f32 arithmetic).
    fn kernel_ref19(sigma: f32) -> Vec<f32> {
        if !sigma.is_finite() || sigma <= 0.0 {
            return vec![1.0];
        }
        let radius = (4.0 * sigma + 0.5).floor() as usize;
        let sigma64 = sigma as f64;
        let mut weights = Vec::with_capacity(radius * 2 + 1);
        let mut sum = 0.0f64;
        for k in 0..=radius * 2 {
            let d = k as f64 - radius as f64;
            let weight = ae_detmath::exp(-(d * d) / (2.0 * sigma64 * sigma64));
            weights.push(weight);
            sum += weight;
        }
        weights.into_iter().map(|v| (v / sum) as f32).collect()
    }

    fn bits(k: &[f32]) -> Vec<u32> {
        k.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn kernel_sigma4_matches_all_three_track_formulas() {
        // The sigma grid of the cleanup audit (0.01..40, incl. the 0.05
        // guard boundary and the radius rounding boundaries at k/8).
        let mut grid: Vec<f64> = (1..=100).map(|i| i as f64 * 0.01).collect();
        grid.extend((21..=800).map(|i| i as f64 * 0.05));
        grid.extend([0.05, 0.050_000_1, 0.125, 0.375, 0.625, 0.875, 1.125]);
        for sigma in grid {
            let shared = bits(&gaussian_kernel_ruled(sigma, KernelRadius::Sigma4Rounded));
            assert_eq!(shared, bits(&kernel_ref18(sigma)), "vs track 18 at {sigma}");
            assert_eq!(shared, bits(&kernel_ref20(sigma)), "vs track 20 at {sigma}");
            // Track 19 receives sigma as f32; on that domain all agree.
            let s32 = sigma as f32;
            if s32 > 0.0 {
                assert_eq!(
                    bits(&gaussian_kernel_ruled(
                        s32 as f64,
                        KernelRadius::Sigma4Rounded
                    )),
                    bits(&kernel_ref19(s32)),
                    "vs track 19 at {s32}"
                );
            }
        }
    }

    // -- blur -----------------------------------------------------------------

    fn pattern(w: usize, h: usize) -> Vec<[f32; 3]> {
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                [
                    ((x * 7 + y * 3) % 11) as f32 / 10.0,
                    ((x * 5 + y * 13) % 7) as f32 / 6.0,
                    ((x + y * 2) % 5) as f32 / 4.0,
                ]
            })
            .collect()
    }

    fn naive_blur(
        f: &[[f32; 3]],
        w: usize,
        h: usize,
        kx: &[f32],
        ky: &[f32],
        edge: Edge,
    ) -> Vec<[f32; 3]> {
        let idx = |pos: isize, n: usize| match edge {
            Edge::Clamp => pos.clamp(0, n as isize - 1) as usize,
            Edge::Reflect101 => reflect_loop(pos, n),
        };
        let (rx, ry) = (kx.len() / 2, ky.len() / 2);
        let mut tmp = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f32; 3];
                for (i, &k) in kx.iter().enumerate() {
                    let sx = idx(x as isize + i as isize - rx as isize, w);
                    for (a, v) in acc.iter_mut().zip(f[y * w + sx]) {
                        *a += k * v;
                    }
                }
                tmp[y * w + x] = acc;
            }
        }
        let mut out = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f32; 3];
                for (i, &k) in ky.iter().enumerate() {
                    let sy = idx(y as isize + i as isize - ry as isize, h);
                    for (a, v) in acc.iter_mut().zip(tmp[sy * w + x]) {
                        *a += k * v;
                    }
                }
                out[y * w + x] = acc;
            }
        }
        out
    }

    #[test]
    fn blur_matches_naive_reference_bit_for_bit() {
        let (w, h) = (9, 7);
        let f = pattern(w, h);
        let kx = gaussian_kernel(1.3);
        let ky = gaussian_kernel(0.7);
        for edge in [Edge::Clamp, Edge::Reflect101] {
            let want = naive_blur(&f, w, h, &kx, &ky, edge);
            for workers in [1, 4] {
                let got = blur_channels(&f, w, h, &kx, &ky, edge, workers);
                assert_eq!(got, want, "edge {edge:?} workers {workers}");
            }
        }
    }

    #[test]
    fn blur_identity_and_constant() {
        let (w, h) = (6, 5);
        let f = pattern(w, h);
        assert_eq!(blur_channels(&f, w, h, &[1.0], &[1.0], Edge::Clamp, 2), f);
        assert_eq!(
            blur_channels(&f, w, h, &[1.0], &[1.0], Edge::Reflect101, 2),
            f
        );
        let flat = vec![[0.25f32, 0.5, 0.75]; w * h];
        let k = gaussian_kernel(2.0);
        for edge in [Edge::Clamp, Edge::Reflect101] {
            let out = blur_channels(&flat, w, h, &k, &k, edge, 2);
            for p in out {
                for (v, want) in p.iter().zip(flat[0]) {
                    assert!((v - want).abs() < 1e-6, "edge {edge:?}");
                }
            }
        }
        let plane: Vec<f32> = (0..w * h).map(|i| i as f32 * 0.5).collect();
        assert_eq!(blur_plane(&plane, w, h, &[1.0], 2), plane);
    }

    #[test]
    fn blur_plane_is_blur_channels_1() {
        let (w, h) = (8, 6);
        let plane: Vec<f32> = (0..w * h).map(|i| ((i * 37) % 13) as f32 / 12.0).collect();
        let as_channels: Vec<[f32; 1]> = plane.iter().map(|&v| [v]).collect();
        let k = gaussian_kernel(1.1);
        let a = blur_plane(&plane, w, h, &k, 3);
        let b = blur_channels(&as_channels, w, h, &k, &k, Edge::Clamp, 3);
        assert_eq!(a, b.iter().map(|p| p[0]).collect::<Vec<_>>());
    }

    // -- bilinear ---------------------------------------------------------------

    #[test]
    fn bilinear_corners_centre_and_clamp() {
        // 2x2, values exact in binary so the lerp association is pinned.
        let f: Vec<[f32; 1]> = vec![[0.0], [1.0], [2.0], [3.0]];
        assert_eq!(sample_bilinear(&f, 2, 2, 0.0, 0.0), [0.0]);
        assert_eq!(sample_bilinear(&f, 2, 2, 1.0, 0.0), [1.0]);
        assert_eq!(sample_bilinear(&f, 2, 2, 0.0, 1.0), [2.0]);
        assert_eq!(sample_bilinear(&f, 2, 2, 1.0, 1.0), [3.0]);
        assert_eq!(sample_bilinear(&f, 2, 2, 0.5, 0.5), [1.5]);
        assert_eq!(sample_bilinear(&f, 2, 2, -5.0, 99.0), [2.0]);
        let rgb: Vec<[f32; 3]> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert_eq!(sample_bilinear(&rgb, 2, 1, 0.5, 0.0), [0.5, 0.5, 0.0]);
    }

    // -- polar ------------------------------------------------------------------

    #[test]
    fn polar_theta_samples_rules() {
        // Track 17's rule and cap (64M), track 19's cap (8M).
        assert_eq!(polar::theta_samples(0, 1440, 64_000_000), 1);
        assert_eq!(polar::theta_samples(671, 1440, 64_000_000), 1440);
        assert_eq!(polar::theta_samples(1_000_000, 1440, 64_000_000), 64);
        assert_eq!(polar::theta_samples(1_000_000, 1440, 8_000_000), 8);
    }

    #[test]
    fn polar_sample_wraps_angle_and_clamps_radius() {
        // nr = 3, nt = 4; value = 10 * row + col.
        let polar: Vec<[f32; 1]> = (0..12).map(|i| [(10 * (i / 3) + (i % 3)) as f32]).collect();
        // Exact grid point.
        assert_eq!(polar::sample_polar(&polar, 3, 4, 1.0, 2.0), [12.0]);
        // Angle wraps: row 4 is row 0; a negative angle wraps too.
        assert_eq!(polar::sample_polar(&polar, 3, 4, 4.0, 0.0), [0.0]);
        assert_eq!(polar::sample_polar(&polar, 3, 4, -1.0, 0.0), [30.0]);
        // Radius clamps to the last column.
        assert_eq!(polar::sample_polar(&polar, 3, 4, 0.0, 99.0), [2.0]);
        // Halfway between angle rows 0 and 1 at radius 0.
        assert_eq!(polar::sample_polar(&polar, 3, 4, 0.5, 0.0), [5.0]);
    }

    #[test]
    fn polar_blur_theta_wraps_and_blur_radius_reflects() {
        // nr = 2, nt = 4; a delta kernel is the identity both ways.
        let polar: Vec<[f32; 1]> = (0..8).map(|i| [i as f32]).collect();
        assert_eq!(polar::blur_theta(&polar, 2, 4, &[1.0], 1), polar);
        assert_eq!(polar::blur_radius(&polar, 2, 4, &[1.0], 1), polar);
        // A flat kernel over the angle averages each column over all
        // four rows (wrap): column values are (0,2,4,6) and (1,3,5,7).
        let flat = [0.25f32; 4];
        let out = polar::blur_theta(&polar, 2, 4, &flat, 1);
        assert_eq!(out[0], [3.0]);
        assert_eq!(out[1], [4.0]);
    }
}

/// Reflect the halo once per row, keeping each output's taps in source order.
pub fn blur_reflected_f64(src: &[f64], w: usize, h: usize, kernel: &[f64]) -> Vec<f64> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let r = kernel.len() / 2;
    let mut tmp = vec![0.; w * h];
    let mut padded = vec![0.; w + 2 * r];
    let halo: Vec<_> = (0..r)
        .map(|x| {
            (
                reflect_index(x as isize - r as isize, w),
                reflect_index((w + x) as isize, w),
            )
        })
        .collect();
    for (input, row) in src.chunks_exact(w).zip(tmp.chunks_exact_mut(w)) {
        padded[r..r + w].copy_from_slice(input);
        for (x, &(left, right)) in halo.iter().enumerate() {
            padded[x] = input[left];
            padded[r + w + x] = input[right];
        }
        for (tap, &weight) in kernel.iter().enumerate() {
            for (sum, &v) in row.iter_mut().zip(&padded[tap..tap + w]) {
                *sum += weight * v;
            }
        }
    }
    let mut out = vec![0.; w * h];
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        for (tap, &weight) in kernel.iter().enumerate() {
            let sy = reflect_index((y + tap) as isize - r as isize, h);
            for (sum, &v) in row.iter_mut().zip(&tmp[sy * w..][..w]) {
                *sum += weight * v;
            }
        }
    }
    out
}
