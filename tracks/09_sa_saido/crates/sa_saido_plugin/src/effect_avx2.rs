//! Eight pixels at once: `ae_color::x4` between the pixel conversions, with
//! the bits of the scalar path.

use super::{colour, Entry, Job, Worker, BLOCK};
use ae_color::x4::{decode, encode, ordinary, saturate, V3};
use ae_color::Transfer;
use std::arch::x86_64::*;

/// `e` for each of the three channels. (`map` may stay a call, whose code is
/// not AVX2: that costs ten times as much.)
macro_rules! each {
    ($v:expr, |$c:ident| $e:expr) => {{
        let [a, b, c] = $v;
        [
            {
                let $c = a;
                $e
            },
            {
                let $c = b;
                $e
            },
            {
                let $c = c;
                $e
            },
        ]
    }};
}

/// Eight values of f32 as f64.
#[inline]
#[target_feature(enable = "avx2")]
fn halves(v: __m256) -> [__m256d; 2] {
    [
        _mm256_cvtps_pd(_mm256_castps256_ps128(v)),
        _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)),
    ]
}

/// The channels of eight colours as f32.
#[inline]
#[target_feature(enable = "avx2")]
fn join([v, w]: [V3; 2]) -> [__m256; 3] {
    each!([0, 1, 2], |c| {
        _mm256_set_m128(_mm256_cvtpd_ps(w[c]), _mm256_cvtpd_ps(v[c]))
    })
}

/// `o`, but the input channel of `rgb` where the result is not finite.
#[inline]
#[target_feature(enable = "avx2")]
fn or_input(o: [__m256; 3], rgb: [__m256; 3]) -> [__m256; 3] {
    each!([0, 1, 2], |c| {
        let zero = _mm256_sub_ps(o[c], o[c]);
        let finite = _mm256_cmp_ps::<_CMP_EQ_OQ>(zero, zero);
        _mm256_blendv_ps(rgb[c], o[c], finite)
    })
}

/// Results as the space gives them to stored RGB.
#[inline]
#[target_feature(enable = "avx2")]
fn stored(job: &Job, [v, w]: [V3; 2]) -> [V3; 2] {
    if job.linear {
        [encode(job.tf, v), encode(job.tf, w)]
    } else {
        [v, w]
    }
}

/// The byte of an opaque channel straight from its linear value, for curves
/// with a power: the byte only depends on which of its 255 thresholds the
/// value has passed. Values too close to one are computed.
pub(super) struct Bytes {
    /// By exponent and seven bits of mantissa from 2^-22 on: the threshold in
    /// that interval (f32 bits, `f32::MAX` for none) and the byte below it.
    steps: Vec<[u32; 2]>,
}

impl Bytes {
    const FIRST: i32 = (127 - 22) << 7;
    const LAST: i32 = 127 << 7;

    pub(super) fn new(tf: Transfer) -> Option<Self> {
        if tf == Transfer::Linear {
            return None; // nothing to save, and steps closer than intervals
        }
        let n = (Self::LAST - Self::FIRST) as usize + 1;
        let mut steps = vec![[f32::MAX.to_bits(), 0]; n];
        let mut from = 0;
        for byte in 0..255u32 {
            let t = tf.decode((byte as f64 + 0.5) / 255.0) as f32;
            let at = (t.to_bits() >> 16) as i32 - Self::FIRST;
            let at = usize::try_from(at)
                .ok()
                .filter(|&at| at >= from && at < n)?;
            for s in &mut steps[from..=at] {
                s[1] = byte;
            }
            steps[at][0] = t.to_bits();
            from = at + 1;
        }
        for s in &mut steps[from..] {
            s[1] = 255;
        }
        Some(Self { steps })
    }

    /// The bytes of eight linear values, and which of them are uncertain.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn of(&self, l: __m256) -> (__m256i, __m256) {
        let first = _mm256_set1_epi32(Self::FIRST);
        let i = _mm256_srai_epi32::<16>(_mm256_castps_si256(l));
        let i = _mm256_min_epi32(_mm256_max_epi32(i, first), _mm256_set1_epi32(Self::LAST));
        let i = _mm256_sub_epi32(i, first);
        // Lanes 0 1 4 5 and 2 3 6 7, so that the shuffles restore the order.
        let i = _mm256_permutevar8x32_epi32(i, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
        let p = self.steps.as_ptr().cast::<i64>();
        // SAFETY: `i` is at most LAST - FIRST, the last index.
        let (a, b) = unsafe {
            (
                _mm256_castsi256_ps(_mm256_i32gather_epi64::<8>(p, _mm256_castsi256_si128(i))),
                _mm256_castsi256_ps(_mm256_i32gather_epi64::<8>(
                    p,
                    _mm256_extracti128_si256::<1>(i),
                )),
            )
        };
        let t = _mm256_shuffle_ps::<0x88>(a, b);
        let below = _mm256_castps_si256(_mm256_shuffle_ps::<0xdd>(a, b));
        let passed = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(l, t));
        let abs = |v: __m256| _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
        // The conversions to f32 and to the byte move a threshold by less
        // than 1e-6 of its value.
        let near = _mm256_cmp_ps::<_CMP_LE_OQ>(
            abs(_mm256_sub_ps(l, t)),
            _mm256_mul_ps(t, _mm256_set1_ps(2e-6)),
        );
        let wild = _mm256_cmp_ps::<_CMP_NLT_UQ>(abs(l), _mm256_set1_ps(1e6));
        (_mm256_sub_epi32(below, passed), _mm256_or_ps(near, wild))
    }
}

/// Bytes with the alpha of `px`.
#[inline]
#[target_feature(enable = "avx2")]
fn pack([r, g, b]: [__m256i; 3], px: __m256i) -> __m256i {
    let a = _mm256_and_si256(px, _mm256_set1_epi32(0xff00_0000u32 as i32));
    _mm256_or_si256(
        _mm256_or_si256(a, b),
        _mm256_or_si256(_mm256_slli_epi32::<8>(g), _mm256_slli_epi32::<16>(r)),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn split(rgb: [__m256; 3]) -> [V3; 2] {
    let [r, g, b] = each!(rgb, |c| halves(c));
    [[r[0], g[0], b[0]], [r[1], g[1], b[1]]]
}

#[inline]
#[target_feature(enable = "avx2")]
fn eight_bgra8<const S: u8>(job: &Job, px: __m256i) -> __m256i {
    let low = _mm256_set1_epi32(255);
    let full = _mm256_set1_ps(255.0);
    let zero = _mm256_setzero_ps();
    let opaque = _mm256_set1_epi32(0xff00_0000u32 as i32);
    let unit = |v: __m256i| _mm256_div_ps(_mm256_cvtepi32_ps(v), full);
    let bytes = [
        _mm256_and_si256(_mm256_srli_epi32::<16>(px), low),
        _mm256_and_si256(_mm256_srli_epi32::<8>(px), low),
        _mm256_and_si256(px, low),
    ];
    let mut rgb = each!(bytes, |v| unit(v));
    let all = _mm256_testc_si256(px, opaque) == 1;
    let a = unit(_mm256_srli_epi32::<24>(px));
    let mut v = if all && job.linear {
        let get = |i: __m128i| {
            // SAFETY: bytes index the 256 entries.
            unsafe { _mm256_i32gather_pd::<8>(job.table.as_ptr(), i) }
        };
        [
            each!(bytes, |v| get(_mm256_castsi256_si128(v))),
            each!(bytes, |v| get(_mm256_extracti128_si256::<1>(v))),
        ]
    } else {
        if !all {
            let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, zero);
            rgb = each!(rgb, |c| _mm256_and_ps(_mm256_div_ps(c, a), some));
        }
        let v = split(rgb);
        if job.linear {
            [decode(job.tf, v[0]), decode(job.tf, v[1])]
        } else {
            v
        }
    };
    v = [saturate::<S>(v[0], job.k), saturate::<S>(v[1], job.k)];
    if let (true, true, Some(steps)) = (all, job.linear, &job.bytes) {
        let [r, g, b] = each!(join(v), |c| steps.of(c));
        let near = _mm256_or_ps(_mm256_or_ps(r.1, g.1), b.1);
        if _mm256_movemask_ps(near) == 0 {
            return pack([r.0, g.0, b.0], px);
        }
    }
    let o = or_input(join(stored(job, v)), rgb);
    let o = each!(o, |c| {
        let c = _mm256_max_ps(_mm256_mul_ps(c, a), zero);
        let c = _mm256_mul_ps(_mm256_min_ps(c, _mm256_set1_ps(1.0)), full);
        _mm256_cvttps_epi32(_mm256_add_ps(c, _mm256_set1_ps(0.5)))
    });
    pack(o, px)
}

/// One step of [`super::Memo::map`]: writes the remembered results of up to
/// [`BLOCK`] pixels from `start` on and lists the pixels that have none.
/// Returns their number.
#[target_feature(enable = "avx2")]
pub(super) fn recall(
    entries: &[Entry<[u8; 4]>],
    shift: u32,
    (src, dst): (&[[u8; 4]], &mut [[u8; 4]]),
    start: usize,
    missed: &mut [u32; BLOCK + 8],
) -> usize {
    /// The set lanes first.
    const PICK: [[u8; 16]; 16] = {
        let mut t = [[0x80; 16]; 16];
        let mut m = 0;
        while m < 16 {
            let (mut n, mut i) = (0, 0);
            while i < 16 {
                if m >> (i / 4) & 1 == 1 {
                    t[m][n] = i as u8;
                    n += 1;
                }
                i += 1;
            }
            m += 1;
        }
        t
    };
    assert!(entries.len() == 1 << (32 - shift) && src.len() == dst.len());
    let end = (start + BLOCK).min(src.len());
    let count = _mm_cvtsi32_si128(shift as i32);
    let p = entries.as_ptr().cast::<i64>();
    let mut n = 0;
    let mut i = start;
    while i + 8 <= end {
        // SAFETY: pixels i to i + 7 are inside both slices. The hashes have
        // 32 - shift bits, and an entry is a key and a value of four bytes.
        // `missed` has room for four more than the pixels listed before.
        unsafe {
            let px = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let h = _mm256_mullo_epi32(px, _mm256_set1_epi32(0x9E37_79B1u32 as i32));
            let h = _mm256_srl_epi32(h, count);
            let h = _mm256_permutevar8x32_epi32(h, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
            let a = _mm256_i32gather_epi64::<8>(p, _mm256_castsi256_si128(h));
            let b = _mm256_i32gather_epi64::<8>(p, _mm256_extracti128_si256::<1>(h));
            let (a, b) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
            let keys = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b));
            let values = _mm256_castps_si256(_mm256_shuffle_ps::<0xdd>(a, b));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), values);
            let known = _mm256_castsi256_ps(_mm256_cmpeq_epi32(keys, px));
            let m = _mm256_movemask_ps(known) as usize ^ 0xff;
            if m != 0 {
                let at = _mm_add_epi32(_mm_set1_epi32(i as i32), _mm_setr_epi32(0, 1, 2, 3));
                for (m, at) in [(m & 15, at), (m >> 4, _mm_add_epi32(at, _mm_set1_epi32(4)))] {
                    let pick = _mm_loadu_si128(PICK[m].as_ptr().cast());
                    let list = missed.as_mut_ptr().add(n).cast();
                    _mm_storeu_si128(list, _mm_shuffle_epi8(at, pick));
                    n += m.count_ones() as usize;
                }
            }
        }
        i += 8;
    }
    n + super::recall(entries, shift, (src, dst), i..end, &mut missed[n..])
}

/// Premultiplied BGRA8 pixels to their results.
#[target_feature(enable = "avx2")]
pub(super) fn bgra8<const S: u8>(job: &Job, src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
    assert_eq!(src.len(), dst.len());
    let whole = src.len() / 8 * 8;
    for i in (0..whole).step_by(8) {
        // SAFETY: pixels i to i + 7 are inside both slices.
        unsafe {
            let px = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), eight_bgra8::<S>(job, px));
        }
    }
    if whole < src.len() {
        let mut px = [[0u8; 4]; 8];
        let rest = src.len() - whole;
        px[..rest].copy_from_slice(&src[whole..]);
        // SAFETY: `px` holds eight pixels.
        unsafe {
            let p = px.as_mut_ptr().cast::<__m256i>();
            _mm256_storeu_si256(p, eight_bgra8::<S>(job, _mm256_loadu_si256(p)));
        }
        dst[whole..].copy_from_slice(&px[..rest]);
    }
}

/// Bits of straight finite colours to those of their results.
#[target_feature(enable = "avx2")]
pub(super) fn f32x3<const S: u8>(w: &mut Worker, src: &[[u32; 3]], dst: &mut [[u32; 3]]) {
    for (src, dst) in src.chunks(8).zip(dst.chunks_mut(8)) {
        let mut c = [[0u32; 8]; 3];
        for (i, p) in src.iter().enumerate() {
            for k in 0..3 {
                c[k][i] = p[k];
            }
        }
        // SAFETY: eight values each.
        let rgb = c.map(|c| unsafe { _mm256_loadu_ps(c.as_ptr().cast()) });
        if !(ordinary(rgb[0]) && ordinary(rgb[1]) && ordinary(rgb[2])) {
            for (o, p) in dst.iter_mut().zip(src) {
                *o = colour(w, p.map(f32::from_bits)).map(f32::to_bits);
            }
            continue;
        }
        let mut v = split(rgb);
        if w.job.linear {
            v = [decode(w.job.tf, v[0]), decode(w.job.tf, v[1])];
        }
        v = [saturate::<S>(v[0], w.job.k), saturate::<S>(v[1], w.job.k)];
        let o = or_input(join(stored(w.job, v)), rgb);
        for (c, o) in c.iter_mut().zip(o) {
            // SAFETY: eight values.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr().cast(), o) };
        }
        for (i, o) in dst.iter_mut().enumerate() {
            *o = [c[0][i], c[1][i], c[2][i]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_from_thresholds_equal_the_curves() {
        #[target_feature(enable = "avx2")]
        fn of(b: &Bytes, l: f32) -> Option<u8> {
            let (v, near) = b.of(_mm256_set1_ps(l));
            (_mm256_movemask_ps(near) == 0).then(|| _mm256_extract_epi8::<4>(v) as u8)
        }
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for tf in Transfer::ALL {
            let Some(bytes) = Bytes::new(tf) else {
                assert_eq!(tf, Transfer::Linear);
                continue;
            };
            let mut values = vec![-1.0, -1e-9, 0.0, 1e-30, 1.0, 1.0001, 7.0, 9e5];
            values.extend((0..200_000).map(|i| (i as f64 / 199_000.0).powi(3)));
            for b in 0..255 {
                let t = tf.decode((b as f64 + 0.5) / 255.0);
                values.extend((-60..=60).map(|i| t * (1.0 + i as f64 * 1e-7)));
            }
            let mut sure = 0;
            for &l in &values {
                let want = ae_plugin_kit::host_pixels::to_u8(tf.encode(l) as f32);
                // SAFETY: AVX2 is present.
                if let Some(v) = unsafe { of(&bytes, l as f32) } {
                    assert_eq!(v, want, "{tf:?} {l}");
                    sure += 1;
                }
            }
            assert!(sure > values.len() * 9 / 10);
            for l in [f32::NAN, f32::INFINITY, 2e6, -f32::NAN] {
                // SAFETY: AVX2 is present.
                assert_eq!(unsafe { of(&bytes, l) }, None);
            }
        }
    }
}
