//! [`super::apply_fast`] on eight pixels at once: the same operations in the
//! same order, so every lane has the scalar result's bits. Designed in
//! `blood/effects/85_csinvert/csinvert.blood`.

use super::*;
use std::arch::x86_64::*;

/// Red, green and blue (or a space's three components) of eight pixels.
pub type V3 = [__m256; 3];

const FLOOR: i32 = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;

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

#[inline]
#[target_feature(enable = "avx2")]
fn set(v: f32) -> __m256 {
    _mm256_set1_ps(v)
}

/// `m ? a : b`.
#[inline]
#[target_feature(enable = "avx2")]
fn sel(m: __m256, a: __m256, b: __m256) -> __m256 {
    _mm256_blendv_ps(b, a, m)
}

/// Linear interpolation in a gamma table, 0 <= x <= 4. The two neighbours
/// are read together as one 64-bit value.
#[inline]
#[target_feature(enable = "avx2")]
fn table(lut: &GammaLut, x: __m256) -> __m256 {
    let low = _mm256_cmp_ps::<_CMP_LE_OQ>(x, set(1.0));
    let high_step = GAMMA_LUT_HI_STEPS as f32 / (GAMMA_LUT_MAX - 1.0);
    let pos = sel(
        low,
        _mm256_mul_ps(x, set(GAMMA_LUT_LO_STEPS as f32)),
        _mm256_mul_ps(_mm256_sub_ps(x, set(1.0)), set(high_step)),
    );
    let low = _mm256_castps_si256(low);
    let last = _mm256_blendv_epi8(
        _mm256_set1_epi32(GAMMA_LUT_HI_STEPS as i32 - 1),
        _mm256_set1_epi32(GAMMA_LUT_LO_STEPS as i32 - 1),
        low,
    );
    let i = _mm256_min_epi32(_mm256_cvttps_epi32(pos), last);
    let frac = _mm256_sub_ps(pos, _mm256_cvtepi32_ps(i));
    let base = _mm256_andnot_si256(low, _mm256_set1_epi32(GAMMA_LUT_LO_STEPS as i32 + 1));
    let at = _mm256_add_epi32(i, base);
    // Lanes 0 1 4 5 and 2 3 6 7, so that the shuffles below restore the order.
    let at = _mm256_permutevar8x32_epi32(at, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
    let p = lut.values.as_ptr().cast::<i64>();
    // SAFETY: `at` is at most the last-but-one index of its part.
    let (a, b) = unsafe {
        (
            _mm256_i32gather_epi64::<4>(p, _mm256_castsi256_si128(at)),
            _mm256_i32gather_epi64::<4>(p, _mm256_extracti128_si256::<1>(at)),
        )
    };
    let (a, b) = (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
    let v = _mm256_shuffle_ps::<0x88>(a, b);
    let next = _mm256_shuffle_ps::<0xdd>(a, b);
    _mm256_add_ps(v, _mm256_mul_ps(_mm256_sub_ps(next, v), frac))
}

/// `v`, with `f` of `x` in the lanes where `x` is above the tables.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn above_table(x: __m256, v: __m256, f: fn(f64) -> f64) -> __m256 {
    let (mut a, mut o) = ([0.0f32; 8], [0.0f32; 8]);
    // SAFETY: eight values each.
    unsafe {
        _mm256_storeu_ps(a.as_mut_ptr(), x);
        _mm256_storeu_ps(o.as_mut_ptr(), v);
        for (o, x) in o.iter_mut().zip(a) {
            if x > GAMMA_LUT_MAX {
                *o = f(x as f64) as f32;
            }
        }
        _mm256_loadu_ps(o.as_ptr())
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn to_linear(lut: &GammaLut, c: __m256) -> __m256 {
    let line = _mm256_mul_ps(c, set(1.0 / 12.92));
    let low = _mm256_cmp_ps::<_CMP_LE_OQ>(c, set(0.04045));
    let over = _mm256_cmp_ps::<_CMP_GT_OQ>(c, set(GAMMA_LUT_MAX));
    let inside = _mm256_andnot_ps(_mm256_or_ps(low, over), c);
    let v = sel(low, line, table(lut, inside));
    if _mm256_movemask_ps(over) != 0 {
        return above_table(c, v, srgb_to_linear_ref);
    }
    v
}

#[inline]
#[target_feature(enable = "avx2")]
fn to_srgb(lut: &GammaLut, c: __m256) -> __m256 {
    let c = _mm256_max_ps(c, _mm256_setzero_ps());
    let line = _mm256_mul_ps(c, set(12.92));
    let low = _mm256_cmp_ps::<_CMP_LE_OQ>(c, set(0.0031308));
    let over = _mm256_cmp_ps::<_CMP_GT_OQ>(c, set(GAMMA_LUT_MAX));
    let v = sel(low, line, table(lut, _mm256_andnot_ps(over, c)));
    if _mm256_movemask_ps(over) != 0 {
        return above_table(c, v, linear_to_srgb_ref);
    }
    v
}

/// [`cbrt_f32`] of values >= 0.
#[inline]
#[target_feature(enable = "avx2")]
fn cbrt(x: __m256) -> __m256 {
    let bits = _mm256_castps_si256(x);
    let magic = _mm256_set1_epi32(0xAAAA_AAABu32 as i32);
    let even = _mm256_srli_epi64::<33>(_mm256_mul_epu32(bits, magic));
    let odd = _mm256_mul_epu32(_mm256_srli_epi64::<32>(bits), magic);
    let odd = _mm256_slli_epi64::<32>(_mm256_srli_epi64::<33>(odd));
    let third = _mm256_or_si256(even, odd);
    let mut z = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(0x54a0_0000), third));
    for _ in 0..3 {
        let z3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(x, z), z), z);
        z = _mm256_mul_ps(
            _mm256_mul_ps(z, _mm256_sub_ps(set(4.0), z3)),
            set(1.0 / 3.0),
        );
    }
    let v = _mm256_mul_ps(_mm256_mul_ps(x, z), z);
    _mm256_and_ps(_mm256_cmp_ps::<_CMP_NEQ_OQ>(x, _mm256_setzero_ps()), v)
}

/// `k[0] * v[0] + k[1] * v[1] + k[2] * v[2]`.
#[inline]
#[target_feature(enable = "avx2")]
fn dot(k: [f32; 3], v: V3) -> __m256 {
    let a = _mm256_add_ps(
        _mm256_mul_ps(set(k[0]), v[0]),
        _mm256_mul_ps(set(k[1]), v[1]),
    );
    _mm256_add_ps(a, _mm256_mul_ps(set(k[2]), v[2]))
}

#[inline]
#[target_feature(enable = "avx2")]
fn mat3(m: &[[f64; 3]; 3], v: V3) -> V3 {
    let k = each!(*m, |r| each!(r, |c| c as f32));
    [dot(k[0], v), dot(k[1], v), dot(k[2], v)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn lab_f(t: __m256) -> __m256 {
    let curve = _mm256_cmp_ps::<_CMP_GT_OQ>(t, set(LAB_EPSILON as f32));
    let line = _mm256_mul_ps(
        _mm256_add_ps(_mm256_mul_ps(set(LAB_KAPPA as f32), t), set(16.0)),
        set(1.0 / 116.0),
    );
    sel(curve, cbrt(_mm256_and_ps(curve, t)), line)
}

#[inline]
#[target_feature(enable = "avx2")]
fn lab_finv(f: __m256) -> __m256 {
    let f3 = _mm256_mul_ps(_mm256_mul_ps(f, f), f);
    let line = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_mul_ps(set(116.0), f), set(16.0)),
        set(27.0 / 24389.0),
    );
    sel(
        _mm256_cmp_ps::<_CMP_GT_OQ>(f3, set(LAB_EPSILON as f32)),
        f3,
        line,
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn abs(v: __m256) -> __m256 {
    _mm256_andnot_ps(set(-0.0), v)
}

/// Hue in turns, the largest and the smallest channel.
#[inline]
#[target_feature(enable = "avx2")]
fn hue([r, g, b]: V3) -> V3 {
    let zero = _mm256_setzero_ps();
    let mx = _mm256_max_ps(_mm256_max_ps(r, g), b);
    let mn = _mm256_min_ps(_mm256_min_ps(r, g), b);
    let d = _mm256_sub_ps(mx, mn);
    let is_r = _mm256_cmp_ps::<_CMP_EQ_OQ>(mx, r);
    let is_g = _mm256_cmp_ps::<_CMP_EQ_OQ>(mx, g);
    // One division: only the numerator differs between the sectors.
    let num = sel(
        is_r,
        _mm256_sub_ps(g, b),
        sel(is_g, _mm256_sub_ps(b, r), _mm256_sub_ps(r, g)),
    );
    let t = _mm256_div_ps(num, d);
    let turn = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(t, zero), set(6.0));
    // `t + 0` is `t` (a -0 becomes 0, which gives the same colour).
    let h = _mm256_add_ps(t, sel(is_r, turn, sel(is_g, set(2.0), set(4.0))));
    let h = _mm256_and_ps(h, _mm256_cmp_ps::<_CMP_NEQ_OQ>(d, zero));
    [_mm256_mul_ps(h, set(1.0 / 6.0)), mx, mn]
}

/// Per lane the entry `pick[sector]` of `v`, for sectors 0 to 6 (6 is 0).
#[inline]
#[target_feature(enable = "avx2")]
fn sector(i: __m256i, v: [__m256; 4], pick: [u8; 6]) -> __m256 {
    // Bits 0 and 1 of the choice become the sign bits of two masks.
    let bit = |b: u8| {
        let at = |k: usize| -(((pick[k] >> b) & 1) as i32);
        let t = _mm256_setr_epi32(at(0), at(1), at(2), at(3), at(4), at(5), at(0), 0);
        _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(t, i))
    };
    let (b0, b1) = (bit(0), bit(1));
    sel(b1, sel(b0, v[3], v[2]), sel(b0, v[1], v[0]))
}

#[inline]
#[target_feature(enable = "avx2")]
fn forward<const SPACE: u8>(tables: &GammaTables, p: V3) -> V3 {
    let one = set(1.0);
    match SPACE {
        1 => p,
        2 => {
            let [h, mx, mn] = hue(p);
            let some = _mm256_cmp_ps::<_CMP_NEQ_OQ>(mx, _mm256_setzero_ps());
            let s = _mm256_div_ps(_mm256_sub_ps(mx, mn), _mm256_max_ps(mx, set(1e-12)));
            [h, _mm256_and_ps(some, s), mx]
        }
        3 => {
            let [h, mx, mn] = hue(p);
            let l = _mm256_div_ps(_mm256_add_ps(mx, mn), set(2.0));
            let d = _mm256_sub_ps(mx, mn);
            let room = _mm256_sub_ps(one, abs(_mm256_sub_ps(_mm256_mul_ps(set(2.0), l), one)));
            // 0 / x is the 0 of the scalar code's branch.
            [h, _mm256_div_ps(d, _mm256_max_ps(room, set(1e-12))), l]
        }
        4 => mat3(&YIQ_FROM_RGB, p),
        5 => {
            let lin = each!(p, |c| to_linear(&tables.to_linear, c));
            let xyz = mat3(&XYZ_FROM_LINEAR, lin);
            let f = |i: usize| lab_f(_mm256_mul_ps(xyz[i], set((1.0 / D65[i]) as f32)));
            let (fx, fy, fz) = (f(0), f(1), f(2));
            [
                _mm256_mul_ps(
                    _mm256_sub_ps(_mm256_mul_ps(set(116.0), fy), set(16.0)),
                    set(0.01),
                ),
                _mm256_mul_ps(set(500.0), _mm256_sub_ps(fx, fy)),
                _mm256_mul_ps(set(200.0), _mm256_sub_ps(fy, fz)),
            ]
        }
        _ => {
            let lin = each!(p, |c| to_linear(&tables.to_linear, c));
            let root = |k: [f32; 3]| cbrt(_mm256_max_ps(dot(k, lin), _mm256_setzero_ps()));
            let lms = [
                root([0.4122214708, 0.5363325363, 0.0514459929]),
                root([0.2119034982, 0.6806995451, 0.1073969566]),
                root([0.0883024619, 0.2817188376, 0.6299787005]),
            ];
            // `a - k b` is `a + (-k) b`.
            [
                dot([0.2104542553, 0.7936177850, -0.0040720468], lms),
                dot([1.9779984951, -2.4285922050, 0.4505937099], lms),
                dot([0.0259040371, 0.7827717662, -0.8086757660], lms),
            ]
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn invert<const SPACE: u8>(s: &Settings, mut c: V3) -> V3 {
    let one = set(1.0);
    for k in 0..3 {
        if !s.invert[k] {
            continue;
        }
        if k == 0 && (SPACE == 2 || SPACE == 3) {
            let h = _mm256_add_ps(c[0], set(0.5 * s.amount[0]));
            let over = _mm256_cmp_ps::<_CMP_GE_OQ>(h, one);
            c[0] = _mm256_sub_ps(h, _mm256_and_ps(over, one));
            continue;
        }
        let to = if k > 0 && SPACE >= 4 {
            _mm256_xor_ps(c[k], set(-0.0))
        } else {
            _mm256_sub_ps(one, c[k])
        };
        c[k] = if s.amount[k] == 1.0 {
            to
        } else {
            _mm256_add_ps(
                c[k],
                _mm256_mul_ps(_mm256_sub_ps(to, c[k]), set(s.amount[k])),
            )
        };
    }
    c
}

#[inline]
#[target_feature(enable = "avx2")]
fn backward<const SPACE: u8>(tables: &GammaTables, c: V3) -> V3 {
    let one = set(1.0);
    let lin = match SPACE {
        1 => return c,
        2 => {
            let [h, s, v] = c;
            let h = _mm256_sub_ps(h, _mm256_round_ps::<FLOOR>(h));
            let h6 = _mm256_mul_ps(h, set(6.0));
            let k = _mm256_round_ps::<FLOOR>(h6);
            let f = _mm256_sub_ps(h6, k);
            let less = |x: __m256| _mm256_mul_ps(v, _mm256_sub_ps(one, x));
            let p = less(s);
            let q = less(_mm256_mul_ps(f, s));
            let t = less(_mm256_mul_ps(_mm256_sub_ps(one, f), s));
            let i = _mm256_cvttps_epi32(k);
            let of = [v, p, q, t];
            return [
                sector(i, of, [0, 2, 1, 1, 3, 0]),
                sector(i, of, [3, 0, 0, 2, 1, 1]),
                sector(i, of, [1, 1, 3, 0, 0, 2]),
            ];
        }
        3 => {
            let [h, s, l] = c;
            let full = abs(_mm256_sub_ps(_mm256_mul_ps(set(2.0), l), one));
            let c = _mm256_mul_ps(_mm256_sub_ps(one, full), s);
            let h6 = _mm256_mul_ps(h, set(6.0));
            let pairs = _mm256_round_ps::<FLOOR>(_mm256_mul_ps(h6, set(0.5)));
            let e = _mm256_sub_ps(_mm256_sub_ps(h6, _mm256_mul_ps(set(2.0), pairs)), one);
            let x = _mm256_mul_ps(c, _mm256_sub_ps(one, abs(e)));
            let m = _mm256_sub_ps(l, _mm256_div_ps(c, set(2.0)));
            let i = _mm256_cvttps_epi32(h6);
            let of = [_mm256_setzero_ps(), c, x, x];
            return [
                _mm256_add_ps(sector(i, of, [1, 2, 0, 0, 2, 1]), m),
                _mm256_add_ps(sector(i, of, [2, 1, 1, 2, 0, 0]), m),
                _mm256_add_ps(sector(i, of, [0, 0, 2, 1, 1, 2]), m),
            ];
        }
        4 => return mat3(&RGB_FROM_YIQ, c),
        5 => {
            let fy = _mm256_mul_ps(
                _mm256_add_ps(_mm256_mul_ps(c[0], set(100.0)), set(16.0)),
                set(1.0 / 116.0),
            );
            let fx = _mm256_add_ps(fy, _mm256_mul_ps(c[1], set(0.002)));
            let fz = _mm256_sub_ps(fy, _mm256_mul_ps(c[2], set(0.005)));
            let xyz = [
                _mm256_mul_ps(lab_finv(fx), set(D65[0] as f32)),
                _mm256_mul_ps(lab_finv(fy), set(D65[1] as f32)),
                _mm256_mul_ps(lab_finv(fz), set(D65[2] as f32)),
            ];
            mat3(&LINEAR_FROM_XYZ, xyz)
        }
        _ => {
            let cube = |k: [f32; 3]| {
                let v = dot(k, c);
                _mm256_mul_ps(_mm256_mul_ps(v, v), v)
            };
            let lms = [
                cube([1.0, 0.3963377774, 0.2158037573]),
                cube([1.0, -0.1055613458, -0.0638541728]),
                cube([1.0, -0.0894841775, -1.2914855480]),
            ];
            [
                dot([4.0767416621, -3.3077115913, 0.2309699292], lms),
                dot([-1.2684380046, 2.6097574011, -0.3413193965], lms),
                dot([-0.0041960863, -0.7034186147, 1.7076147010], lms),
            ]
        }
    };
    each!(lin, |c| to_srgb(&tables.to_srgb, c))
}

/// [`super::apply_fast`] of eight pixels with channels of at most
/// [`LIMIT`]: larger ones could overflow, where NaN rules would matter.
#[inline]
#[target_feature(enable = "avx2")]
fn apply<const SPACE: u8>(s: &Settings, tables: &GammaTables, rgb: V3) -> V3 {
    let back = backward::<SPACE>(tables, invert::<SPACE>(s, forward::<SPACE>(tables, rgb)));
    let m = set(s.mix);
    let mix = |k: usize| {
        let d = _mm256_mul_ps(_mm256_sub_ps(back[k], rgb[k]), m);
        _mm256_add_ps(rgb[k], d)
    };
    [mix(0), mix(1), mix(2)]
}

const LIMIT: f32 = 1.0e4;

/// Premultiplied BGRA8 pixels straight to the result; returns how many are
/// done. The conversions are `from_bgra8` and `to_bgra8` of `host_pixels`
/// (alpha survives them unchanged).
#[target_feature(enable = "avx2")]
pub fn row_bgra8<const SPACE: u8>(
    s: &Settings,
    tables: &GammaTables,
    src: &[u8],
    dst: &mut [u8],
) -> usize {
    let n = src.len().min(dst.len()) / 32;
    let low = _mm256_set1_epi32(255);
    let full = set(255.0);
    let zero = _mm256_setzero_ps();
    let opaque = _mm256_set1_epi32(0xff00_0000u32 as i32);
    for i in 0..n {
        // SAFETY: 32 bytes at 32 i are inside both slices.
        let px = unsafe { _mm256_loadu_si256(src.as_ptr().add(32 * i).cast()) };
        let unit = |v: __m256i| _mm256_div_ps(_mm256_cvtepi32_ps(v), full);
        let mut rgb = [
            unit(_mm256_and_si256(_mm256_srli_epi32::<16>(px), low)),
            unit(_mm256_and_si256(_mm256_srli_epi32::<8>(px), low)),
            unit(_mm256_and_si256(px, low)),
        ];
        let all = _mm256_testc_si256(px, opaque) == 1;
        let a = unit(_mm256_srli_epi32::<24>(px));
        if !all {
            let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, zero);
            rgb = each!(rgb, |c| _mm256_and_ps(_mm256_div_ps(c, a), some));
        }
        let o = each!(apply::<SPACE>(s, tables, rgb), |c| {
            // `max` gives its second operand for NaN: 0.
            let c = _mm256_max_ps(if all { c } else { _mm256_mul_ps(c, a) }, zero);
            let c = _mm256_mul_ps(_mm256_min_ps(c, set(1.0)), full);
            _mm256_cvttps_epi32(_mm256_add_ps(c, set(0.5)))
        });
        let v = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(px, opaque), o[2]),
            _mm256_or_si256(_mm256_slli_epi32::<8>(o[1]), _mm256_slli_epi32::<16>(o[0])),
        );
        // SAFETY: as above.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(32 * i).cast(), v) };
    }
    n * 8
}

/// Straight f32 pixels (made finite here); returns how many are done.
#[target_feature(enable = "avx2")]
pub fn row_f32<const SPACE: u8>(
    s: &Settings,
    tables: &GammaTables,
    src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
) -> usize {
    let n = src.len().min(dst.len()) / 8;
    for (src, dst) in src.chunks_exact(8).zip(dst.chunks_exact_mut(8)) {
        let mut tame = set(-1.0);
        let mut c = [_mm256_setzero_ps(); 4];
        // SAFETY: pixels 0 to 7 of `src`.
        for (j, c) in c.iter_mut().enumerate() {
            *c = unsafe {
                let p = src.as_ptr();
                let at = |k: usize| _mm_loadu_ps(p.add(k).cast());
                _mm256_set_m128(at(j + 4), at(j))
            };
            let whole = _mm256_cmp_ps::<_CMP_LT_OQ>(abs(*c), set(f32::INFINITY));
            *c = _mm256_and_ps(*c, whole);
            tame = _mm256_and_ps(tame, _mm256_cmp_ps::<_CMP_LE_OQ>(abs(*c), set(LIMIT)));
        }
        if _mm256_movemask_ps(tame) != 0xff {
            super::row_scalar::<SPACE>(s, tables, src, dst);
            continue;
        }
        let [r, g, b, a] = transpose(c);
        let [r, g, b] = apply::<SPACE>(s, tables, [r, g, b]);
        for (j, c) in transpose([r, g, b, a]).into_iter().enumerate() {
            // SAFETY: pixels 0 to 7 of `dst`.
            unsafe {
                let p = dst.as_mut_ptr();
                _mm_storeu_ps(p.add(j).cast(), _mm256_castps256_ps128(c));
                _mm_storeu_ps(p.add(j + 4).cast(), _mm256_extractf128_ps::<1>(c));
            }
        }
    }
    n * 8
}

/// The 4 x 4 transpose in each half.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose([a, b, c, d]: [__m256; 4]) -> [__m256; 4] {
    let (ab, cd) = (_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, d));
    let (ef, gh) = (_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, d));
    [
        _mm256_shuffle_ps::<0x44>(ab, cd),
        _mm256_shuffle_ps::<0xee>(ab, cd),
        _mm256_shuffle_ps::<0x44>(ef, gh),
        _mm256_shuffle_ps::<0xee>(ef, gh),
    ]
}
