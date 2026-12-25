//! Eight straight channels at a time for fused row kernels.
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
pub fn decode(src: &[u8]) -> [__m256; 4] {
    let px = unsafe { _mm256_loadu_si256(src[..32].as_ptr().cast()) };
    let mask = _mm256_set1_epi32(255);
    let unit = |v| {
        _mm256_div_ps(
            _mm256_cvtepi32_ps(_mm256_and_si256(v, mask)),
            _mm256_set1_ps(255.),
        )
    };
    let mut rgb = [
        unit(_mm256_srli_epi32::<16>(px)),
        unit(_mm256_srli_epi32::<8>(px)),
        unit(px),
    ];
    let alpha = _mm256_srli_epi32::<24>(px);
    let a = if _mm256_testc_si256(alpha, mask) == 1 {
        _mm256_set1_ps(1.)
    } else {
        let a = unit(alpha);
        let keep = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
        for v in &mut rgb {
            *v = _mm256_and_ps(keep, _mm256_div_ps(*v, a));
        }
        a
    };
    [rgb[0], rgb[1], rgb[2], a]
}

#[target_feature(enable = "avx2")]
pub fn byte(v: __m256) -> __m256i {
    let v = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(1.));
    _mm256_cvttps_epi32(_mm256_add_ps(
        _mm256_mul_ps(v, _mm256_set1_ps(255.)),
        _mm256_set1_ps(0.5),
    ))
}

#[target_feature(enable = "avx2")]
pub fn encode(dst: &mut [u8], [r, g, b, a]: [__m256; 4]) {
    let pack = |v| byte(_mm256_mul_ps(v, a));
    let color = _mm256_or_si256(
        _mm256_or_si256(
            _mm256_slli_epi32::<16>(pack(r)),
            _mm256_slli_epi32::<8>(pack(g)),
        ),
        _mm256_or_si256(pack(b), _mm256_slli_epi32::<24>(byte(a))),
    );
    unsafe {
        _mm256_storeu_si256(dst[..32].as_mut_ptr().cast(), color);
    }
}
