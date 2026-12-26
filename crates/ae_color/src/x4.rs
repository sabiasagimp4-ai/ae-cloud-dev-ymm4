//! [`crate::Space::saturate`] on four colours at once with AVX2: from encoded
//! or linear RGB into the space, its saturation change, and back, with the
//! same operations in the same order as the scalar functions of
//! [`crate::space`], so every lane has the scalar result's bits. Branches
//! become selections. Designed in `blood/effects/09_sa_saido/space4.blood`.

use crate::matrix::Mat3;
use crate::space::*;
use crate::transfer::*;
use crate::{Space, Transfer, RGB_TO_XYZ, WHITE};
use ae_detmath::x4::avx2::{atan2, pow, sin_cos_precise as sin_cos};
use std::arch::x86_64::*;

/// The three channels of four colours.
pub type V3 = [__m256d; 3];
type V = __m256d;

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
fn set(v: f64) -> V {
    _mm256_set1_pd(v)
}
#[inline]
#[target_feature(enable = "avx2")]
fn add(a: V, b: V) -> V {
    _mm256_add_pd(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn sub(a: V, b: V) -> V {
    _mm256_sub_pd(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn times(a: V, b: V) -> V {
    _mm256_mul_pd(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn div(a: V, b: V) -> V {
    _mm256_div_pd(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn max(a: V, b: V) -> V {
    _mm256_max_pd(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn min(a: V, b: V) -> V {
    _mm256_min_pd(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn floor(v: V) -> V {
    _mm256_round_pd::<FLOOR>(v)
}
#[inline]
#[target_feature(enable = "avx2")]
fn abs(v: V) -> V {
    _mm256_andnot_pd(set(-0.0), v)
}
#[inline]
#[target_feature(enable = "avx2")]
fn neg(v: V) -> V {
    _mm256_xor_pd(set(-0.0), v)
}
#[inline]
#[target_feature(enable = "avx2")]
fn gt(a: V, b: V) -> V {
    _mm256_cmp_pd::<_CMP_GT_OQ>(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn ge(a: V, b: V) -> V {
    _mm256_cmp_pd::<_CMP_GE_OQ>(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn eq(a: V, b: V) -> V {
    _mm256_cmp_pd::<_CMP_EQ_OQ>(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn or(a: V, b: V) -> V {
    _mm256_or_pd(a, b)
}
#[inline]
#[target_feature(enable = "avx2")]
fn and(a: V, b: V) -> V {
    _mm256_and_pd(a, b)
}
/// `m ? a : b`.
#[inline]
#[target_feature(enable = "avx2")]
fn sel(m: V, a: V, b: V) -> V {
    _mm256_blendv_pd(b, a, m)
}
/// `v < 0 ? -r : r`.
#[inline]
#[target_feature(enable = "avx2")]
fn odd(v: V, r: V) -> V {
    _mm256_xor_pd(r, and(gt(set(0.0), v), set(-0.0)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn dot(k: &[f64; 3], v: V3) -> V {
    let a = add(times(set(k[0]), v[0]), times(set(k[1]), v[1]));
    add(a, times(set(k[2]), v[2]))
}

#[inline]
#[target_feature(enable = "avx2")]
fn mul(m: &Mat3, v: V3) -> V3 {
    [dot(&m[0], v), dot(&m[1], v), dot(&m[2], v)]
}

/// Saturation in a luma-chroma space of encoded RGB.
#[inline]
#[target_feature(enable = "avx2")]
fn luma(m: &Mat3, back: &Mat3, v: V3, k: f64) -> V3 {
    mul(back, chroma(mul(m, v), k))
}

/// `x / 3` of unsigned integers below 2^63.
#[inline]
#[target_feature(enable = "avx2")]
fn third(x: __m256i) -> __m256i {
    let by3 =
        |v: __m256i| _mm256_srli_epi64::<33>(_mm256_mul_epu32(v, _mm256_set1_epi64x(0xAAAA_AAAB)));
    // Long division: the high half, then its remainder with the low half
    // in two steps of 16 bits, which fit into 32 bits each.
    let hi = _mm256_srli_epi64::<32>(x);
    let q2 = by3(hi);
    let times3 = |q: __m256i| _mm256_add_epi64(q, _mm256_slli_epi64::<1>(q));
    let part = _mm256_set1_epi64x(0xffff);
    let r = _mm256_sub_epi64(hi, times3(q2));
    let next = _mm256_and_si256(_mm256_srli_epi64::<16>(x), part);
    let mid = _mm256_or_si256(_mm256_slli_epi64::<16>(r), next);
    let q1 = by3(mid);
    let r = _mm256_sub_epi64(mid, times3(q1));
    let low = _mm256_or_si256(_mm256_slli_epi64::<16>(r), _mm256_and_si256(x, part));
    let q = _mm256_or_si256(_mm256_slli_epi64::<32>(q2), _mm256_slli_epi64::<16>(q1));
    _mm256_or_si256(q, by3(low))
}

/// Cube root of normal x > 0.
#[inline]
#[target_feature(enable = "avx2")]
fn cbrt(x: V) -> V {
    let guess = _mm256_set1_epi64x(0x2A9F_7893_782D_A1CE);
    let mut y = _mm256_castsi256_pd(_mm256_add_epi64(third(_mm256_castpd_si256(x)), guess));
    let x2 = times(set(2.0), x);
    for _ in 0..3 {
        let y3 = times(times(y, y), y);
        y = times(y, div(add(y3, x2), add(times(set(2.0), y3), x)));
    }
    y
}

#[inline]
#[target_feature(enable = "avx2")]
fn cbrt_signed(x: V) -> V {
    let none = eq(x, set(0.0));
    let r = cbrt(sel(none, set(1.0), abs(x)));
    _mm256_andnot_pd(none, odd(x, r))
}

#[inline]
#[target_feature(enable = "avx2")]
fn lab_f(t: V) -> V {
    let curve = gt(t, set(DELTA * DELTA * DELTA));
    let line = add(div(t, set(3.0 * DELTA * DELTA)), set(4.0 / 29.0));
    sel(curve, cbrt(sel(curve, t, set(1.0))), line)
}

#[inline]
#[target_feature(enable = "avx2")]
fn lab_f_inv(f: V) -> V {
    let line = times(set(3.0 * DELTA * DELTA), sub(f, set(4.0 / 29.0)));
    sel(gt(f, set(DELTA)), times(times(f, f), f), line)
}

/// Degrees in (-360, 360] into [0, 360).
#[inline]
#[target_feature(enable = "avx2")]
fn wrap(h: V) -> V {
    let h = add(h, and(gt(set(0.0), h), set(360.0)));
    _mm256_andnot_pd(ge(h, set(360.0)), h)
}

#[inline]
#[target_feature(enable = "avx2")]
fn cos_degrees(d: V) -> V {
    sin_cos(times(d, set(std::f64::consts::PI / 180.0))).1
}

/// (a, b) through chroma and hue in degrees, the chroma times `k`.
#[inline]
#[target_feature(enable = "avx2")]
fn polar([l, a, b]: V3, k: f64) -> V3 {
    let c = _mm256_sqrt_pd(add(times(a, a), times(b, b)));
    let c = max(times(c, set(k)), set(0.0));
    let h = wrap(times(atan2(b, a), set(RAD_TO_DEG)));
    let (s, co) = sin_cos(times(h, set(std::f64::consts::PI / 180.0)));
    [l, times(c, co), times(c, s)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn scale(s: V, k: f64) -> V {
    let t = times(s, set(k));
    if k > 1.0 {
        min(t, max(s, set(1.0)))
    } else {
        t
    }
}

/// Max, min and the hexagonal hue (degrees).
#[inline]
#[target_feature(enable = "avx2")]
fn hex_hue([r, g, b]: V3) -> V3 {
    let hi = max(max(r, g), b);
    let lo = min(min(r, g), b);
    let c = sub(hi, lo);
    let (is_r, is_g) = (eq(hi, r), eq(hi, g));
    // One division: the sectors differ in the numerator and offset only.
    // `t + 0` turns -0 into 0, which gives the same colour.
    let num = sel(is_r, sub(g, b), sel(is_g, sub(b, r), sub(r, g)));
    let at = _mm256_andnot_pd(is_r, sel(is_g, set(2.0), set(4.0)));
    let h = times(set(60.0), add(div(num, c), at));
    [hi, lo, wrap(and(gt(c, set(0.0)), h))]
}

#[inline]
#[target_feature(enable = "avx2")]
fn hex_rgb(h: V, c: V, m: V) -> V3 {
    let hp = div(h, set(60.0));
    let pairs = times(set(2.0), floor(times(hp, set(0.5))));
    let x = times(c, sub(set(1.0), abs(sub(sub(hp, pairs), set(1.0)))));
    let k = floor(hp);
    let is = |n: f64| eq(k, set(n));
    let last = ge(k, set(5.0));
    let r = or(and(or(is(0.0), last), c), and(or(is(1.0), is(4.0)), x));
    let g = or(and(or(is(1.0), is(2.0)), c), and(or(is(0.0), is(3.0)), x));
    let b = or(and(or(is(3.0), is(4.0)), c), and(or(is(2.0), last), x));
    [add(r, m), add(g, m), add(b, m)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsv(rgb: V3, k: f64) -> V3 {
    let [hi, lo, h] = hex_hue(rgb);
    let s = and(gt(hi, set(0.0)), div(sub(hi, lo), hi));
    let c = times(hi, scale(s, k));
    hex_rgb(h, c, sub(hi, c))
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsl(rgb: V3, k: f64) -> V3 {
    let [hi, lo, h] = hex_hue(rgb);
    let l = times(set(0.5), add(hi, lo));
    let d = sub(set(1.0), abs(sub(times(set(2.0), l), set(1.0))));
    let s = and(gt(d, set(1e-12)), div(sub(hi, lo), d));
    let c = times(d, scale(s, k));
    hex_rgb(h, c, sub(l, times(set(0.5), c)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn hwb(rgb: V3, k: f64) -> V3 {
    let one = set(1.0);
    let [hi, lo, h] = hex_hue(rgb);
    let b = sub(one, hi);
    let chroma = sub(sub(one, lo), b);
    let t = times(chroma, set(k));
    let t = if k > 1.0 {
        min(t, max(chroma, sub(one, b)))
    } else {
        t
    };
    let w = sel(gt(chroma, set(0.0)), sub(sub(one, b), t), lo);
    let sum = add(w, b);
    let gray = and(gt(sum, set(0.0)), div(w, sum));
    let full = ge(sum, one);
    each!(hex_rgb(h, sub(sub(one, w), b), w), |c| sel(full, gray, c))
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsi([r, g, b]: V3, k: f64) -> V3 {
    let one = set(1.0);
    let i = div(add(add(r, g), b), set(3.0));
    let lo = min(min(r, g), b);
    let s = and(gt(i, set(0.0)), sub(one, div(lo, i)));
    let x = sub(r, times(set(0.5), add(g, b)));
    let a = atan2(times(set(SQRT3_2), sub(g, b)), x);
    let h = and(gt(s, set(0.0)), wrap(times(a, set(RAD_TO_DEG))));
    let s = scale(s, k);
    let first = gt(set(120.0), h);
    let second = gt(set(240.0), h);
    let hr = sub(
        h,
        _mm256_andnot_pd(first, sel(second, set(120.0), set(240.0))),
    );
    let low = times(i, sub(one, s));
    let ratio = div(times(s, cos_degrees(hr)), cos_degrees(sub(set(60.0), hr)));
    let high = times(i, add(one, ratio));
    let third = sub(sub(times(set(3.0), i), low), high);
    [
        sel(first, high, sel(second, low, third)),
        sel(first, third, sel(second, high, low)),
        sel(first, low, sel(second, third, high)),
    ]
}

/// `a + k (v - a)`.
#[inline]
#[target_feature(enable = "avx2")]
fn towards(v: V3, a: V3, k: f64) -> V3 {
    each!([0, 1, 2], |i| add(a[i], times(set(k), sub(v[i], a[i]))))
}

#[inline]
#[target_feature(enable = "avx2")]
fn grey(v: V3, k: f64) -> V3 {
    towards(v, [div(add(add(v[0], v[1]), v[2]), set(3.0)); 3], k)
}

/// Both chroma channels times `k`.
#[inline]
#[target_feature(enable = "avx2")]
fn chroma([l, a, b]: V3, k: f64) -> V3 {
    [l, times(a, set(k)), times(b, set(k))]
}

#[inline]
#[target_feature(enable = "avx2")]
fn to_lab(xyz: V3) -> V3 {
    let [fx, fy, fz] = each!([0, 1, 2], |i| lab_f(div(xyz[i], set(WHITE[i]))));
    [
        sub(times(set(116.0), fy), set(16.0)),
        times(set(500.0), sub(fx, fy)),
        times(set(200.0), sub(fy, fz)),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn from_lab([l, a, b]: V3) -> V3 {
    let fy = div(add(l, set(16.0)), set(116.0));
    let fx = add(fy, div(a, set(500.0)));
    let fz = sub(fy, div(b, set(200.0)));
    [
        times(lab_f_inv(fx), set(WHITE[0])),
        times(lab_f_inv(fy), set(WHITE[1])),
        times(lab_f_inv(fz), set(WHITE[2])),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn to_luv([x, y, z]: V3) -> V3 {
    let l = sub(times(set(116.0), lab_f(div(y, set(WHITE[1])))), set(16.0));
    let d = add(add(x, times(set(15.0), y)), times(set(3.0), z));
    let none = eq(d, set(0.0));
    let u = sel(none, set(WHITE_UV[0]), div(times(set(4.0), x), d));
    let v = sel(none, set(WHITE_UV[1]), div(times(set(9.0), y), d));
    let l13 = times(set(13.0), l);
    [
        l,
        times(l13, sub(u, set(WHITE_UV[0]))),
        times(l13, sub(v, set(WHITE_UV[1]))),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn from_luv([l, u, v]: V3) -> V3 {
    let y = times(lab_f_inv(div(add(l, set(16.0)), set(116.0))), set(WHITE[1]));
    let l13 = times(set(13.0), l);
    let up = add(div(u, l13), set(WHITE_UV[0]));
    let vp = add(div(v, l13), set(WHITE_UV[1]));
    let none = or(eq(l, set(0.0)), eq(vp, set(0.0)));
    let v4 = times(set(4.0), vp);
    let x = div(times(times(y, set(9.0)), up), v4);
    let rest = sub(sub(set(12.0), times(set(3.0), up)), times(set(20.0), vp));
    let z = div(times(y, rest), v4);
    [_mm256_andnot_pd(none, x), y, _mm256_andnot_pd(none, z)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn xyy([x, y, z]: V3, k: f64) -> V3 {
    let s = add(add(x, y), z);
    let none = eq(s, set(0.0));
    let d = [
        sub(sel(none, set(WHITE_XY[0]), div(x, s)), set(WHITE_XY[0])),
        sub(sel(none, set(WHITE_XY[1]), div(y, s)), set(WHITE_XY[1])),
    ];
    let mut kk = set(k);
    if k > 1.0 {
        // `xy_ray_limit`.
        let mut t = set(f64::INFINITY);
        for i in 0..3 {
            let p = SPECTRAL_TRIANGLE[i];
            let q = SPECTRAL_TRIANGLE[(i + 1) % 3];
            let n = [-(q[1] - p[1]), q[0] - p[0]];
            let nd = add(times(set(n[0]), d[0]), times(set(n[1]), d[1]));
            let inside = n[0] * (WHITE_XY[0] - p[0]) + n[1] * (WHITE_XY[1] - p[1]);
            let at = min(t, div(set(inside), neg(nd)));
            t = sel(gt(set(0.0), nd), at, t);
        }
        kk = min(kk, max(t, set(1.0)));
    }
    let cx = add(set(WHITE_XY[0]), times(kk, d[0]));
    let cy = add(set(WHITE_XY[1]), times(kk, d[1]));
    let flat = eq(cy, set(0.0));
    let rest = sub(sub(set(1.0), cx), cy);
    [
        _mm256_andnot_pd(flat, div(times(cx, y), cy)),
        y,
        _mm256_andnot_pd(flat, div(times(rest, y), cy)),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn encode_pq(y: V, m2: f64) -> V {
    let p = pow(abs(y), PQ_M1);
    let num = add(set(PQ_C1), times(set(PQ_C2), p));
    odd(y, pow(div(num, add(set(1.0), times(set(PQ_C3), p))), m2))
}

#[inline]
#[target_feature(enable = "avx2")]
fn decode_pq(e: V, m2: f64) -> V {
    let p = pow(abs(e), 1.0 / m2);
    let num = max(sub(p, set(PQ_C1)), set(0.0));
    let q = max(div(num, sub(set(PQ_C2), times(set(PQ_C3), p))), set(0.0));
    odd(e, pow(q, 1.0 / PQ_M1))
}

#[inline]
#[target_feature(enable = "avx2")]
fn ictcp(lin: V3, k: f64) -> V3 {
    let nits = REFERENCE_WHITE_NITS / 10000.0;
    let lms = each!(mul(&ICTCP_LMS, lin), |c| encode_pq(
        times(c, set(nits)),
        PQ_M2
    ));
    let v = chroma(mul(&ICTCP, lms), k);
    let nits = 10000.0 / REFERENCE_WHITE_NITS;
    mul(
        &ICTCP_LMS_INV,
        each!(mul(&ICTCP_INV, v), |c| times(
            decode_pq(c, PQ_M2),
            set(nits)
        )),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn jzazbz(xyz: V3, k: f64) -> V3 {
    let [x, y, z] = each!(xyz, |c| times(c, set(REFERENCE_WHITE_NITS)));
    let xp = sub(times(set(JZ_B), x), times(set(JZ_B - 1.0), z));
    let yp = sub(times(set(JZ_G), y), times(set(JZ_G - 1.0), x));
    let lms = each!(mul(&JZ_M1, [xp, yp, z]), |c| encode_pq(
        div(c, set(10000.0)),
        JZ_P
    ));
    let [iz, a, b] = chroma(mul(&JZ_M2, lms), k);
    let jz = div(
        times(set(1.0 + JZ_D), iz),
        add(set(1.0), times(set(JZ_D), iz)),
    );
    let j = add(sub(jz, set(JZ_D0)), set(JZ_D0));
    let iz = div(j, sub(set(1.0 + JZ_D), times(set(JZ_D), j)));
    let lms = each!(mul(&JZ_M2_INV, [iz, a, b]), |c| times(
        decode_pq(c, JZ_P),
        set(10000.0)
    ));
    let [xp, yp, z] = mul(&JZ_M1_INV, lms);
    let x = div(add(xp, times(set(JZ_B - 1.0), z)), set(JZ_B));
    let y = div(add(yp, times(set(JZ_G - 1.0), x)), set(JZ_G));
    each!([x, y, z], |c| div(c, set(REFERENCE_WHITE_NITS)))
}

/// `k * pow(a, y) - d`, or `line` where `low`.
#[inline]
#[target_feature(enable = "avx2")]
fn curve(low: V, line: V, a: V, y: f64, k: f64, d: f64) -> V {
    let p = pow(sel(low, set(1.0), a), y);
    sel(low, line, sub(times(set(k), p), set(d)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn encode1(tf: Transfer, l: V) -> V {
    let a = abs(l);
    let v = match tf {
        Transfer::Linear => return l,
        Transfer::Srgb => {
            let low = ge(set(0.003_130_8), a);
            curve(low, times(a, set(12.92)), a, 1.0 / 2.4, 1.055, 0.055)
        }
        Transfer::Rec709 => {
            let low = gt(set(REC_BETA), a);
            curve(low, times(a, set(4.5)), a, 0.45, REC_ALPHA, REC_ALPHA - 1.0)
        }
        Transfer::Gamma22 => pow(a, 1.0 / 2.2),
        Transfer::Gamma24 => pow(a, 1.0 / 2.4),
    };
    odd(l, v)
}

#[inline]
#[target_feature(enable = "avx2")]
fn decode1(tf: Transfer, v: V) -> V {
    let a = abs(v);
    let toe = |low: V, line: V, d: f64, s: f64, y: f64| {
        let x = div(add(a, set(d)), set(s));
        sel(low, line, pow(sel(low, set(1.0), x), y))
    };
    let l = match tf {
        Transfer::Linear => return v,
        Transfer::Srgb => toe(ge(set(0.040_45), a), div(a, set(12.92)), 0.055, 1.055, 2.4),
        Transfer::Rec709 => {
            let low = gt(set(4.5 * REC_BETA), a);
            toe(
                low,
                div(a, set(4.5)),
                REC_ALPHA - 1.0,
                REC_ALPHA,
                1.0 / 0.45,
            )
        }
        Transfer::Gamma22 => pow(a, 2.2),
        Transfer::Gamma24 => pow(a, 2.4),
    };
    odd(v, l)
}

/// [`Transfer::encode3`] of every lane.
#[inline]
#[target_feature(enable = "avx2")]
pub fn encode(tf: Transfer, v: V3) -> V3 {
    each!(v, |c| encode1(tf, c))
}

/// [`Transfer::decode3`] of every lane.
#[inline]
#[target_feature(enable = "avx2")]
pub fn decode(tf: Transfer, v: V3) -> V3 {
    each!(v, |c| decode1(tf, c))
}

/// Whether [`saturate`] may take these channels (four f32 each): zeros and
/// ordinary numbers only, so that nothing on the way overflows, becomes
/// subnormal or depends on the sign of a zero.
#[inline]
#[target_feature(enable = "avx2")]
pub fn ordinary(v: __m256) -> bool {
    let a = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
    let inside = _mm256_and_ps(
        _mm256_cmp_ps::<_CMP_GE_OQ>(a, _mm256_set1_ps(1e-30)),
        _mm256_cmp_ps::<_CMP_LE_OQ>(a, _mm256_set1_ps(1e6)),
    );
    let zero = _mm256_cmpeq_epi32(_mm256_castps_si256(v), _mm256_setzero_si256());
    _mm256_movemask_ps(_mm256_or_ps(inside, _mm256_castsi256_ps(zero))) == 0xff
}

/// `Space::saturate` between `from_rgb` and `to_rgb`, 0 <= k <= 4. `S` is the
/// `Space` as a number. `v` and the result are encoded RGB, or linear for the
/// [linear-light](Space::is_linear_light) spaces: the caller calls [`decode`]
/// and [`encode`], and checks for results that are not finite.
#[inline]
#[target_feature(enable = "avx2")]
pub fn saturate<const S: u8>(v: V3, k: f64) -> V3 {
    let space = const { Space::ALL[S as usize] };
    let xyz = || mul(&RGB_TO_XYZ, v);
    match space {
        Space::Rgb => grey(v, k),
        Space::Cmy => {
            let one = set(1.0);
            each!(grey(each!(v, |c| sub(one, c)), k), |c| sub(one, c))
        }
        Space::Yiq => luma(&YIQ, &YIQ_INV, v, k),
        Space::Yuv => luma(&YUV, &YUV_INV, v, k),
        Space::YDbDr => luma(&YDBDR, &YDBDR_INV, v, k),
        Space::YCbCr601 => luma(&YCBCR601, &YCBCR601_INV, v, k),
        Space::YCbCr709 => luma(&YCBCR709, &YCBCR709_INV, v, k),
        Space::YCbCr2020 => luma(&YCBCR2020, &YCBCR2020_INV, v, k),
        Space::YCoCg => luma(&YCOCG, &YCOCG_INV, v, k),
        Space::Hsv => hsv(v, k),
        Space::Hsl => hsl(v, k),
        Space::Hsi => hsi(v, k),
        Space::Hwb => hwb(v, k),
        Space::LinearRgb => grey(v, k),
        Space::Xyz => {
            let p = xyz();
            let t = div(p[1], set(WHITE[1]));
            let gray = [times(set(WHITE[0]), t), p[1], times(set(WHITE[2]), t)];
            mul(&XYZ_TO_RGB, towards(p, gray, k))
        }
        Space::XyY => mul(&XYZ_TO_RGB, xyy(xyz(), k)),
        Space::Lab => mul(&XYZ_TO_RGB, from_lab(chroma(to_lab(xyz()), k))),
        Space::LchAb => mul(&XYZ_TO_RGB, from_lab(polar(to_lab(xyz()), k))),
        Space::Luv => mul(&XYZ_TO_RGB, from_luv(chroma(to_luv(xyz()), k))),
        Space::LchUv => mul(&XYZ_TO_RGB, from_luv(polar(to_luv(xyz()), k))),
        Space::Oklab | Space::Oklch => {
            let lab = mul(&OK_M2, each!(mul(&OK_M1, v), |c| cbrt_signed(c)));
            let lab = if matches!(space, Space::Oklab) {
                chroma(lab, k)
            } else {
                polar(lab, k)
            };
            let lms = each!(mul(&OK_M2_INV, lab), |c| times(times(c, c), c));
            mul(&OK_M1_INV, lms)
        }
        Space::Lms => {
            let c = mul(&LMS_HPE, xyz());
            let white = WHITE_LMS[0] + WHITE_LMS[1] + WHITE_LMS[2];
            let t = div(add(add(c[0], c[1]), c[2]), set(white));
            let gray = each!(WHITE_LMS, |w| times(set(w), t));
            mul(&XYZ_TO_RGB, mul(&LMS_HPE_INV, towards(c, gray, k)))
        }
        Space::ICtCp => ictcp(v, k),
        Space::Jzazbz => mul(&XYZ_TO_RGB, jzazbz(xyz(), k)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[target_feature(enable = "avx2")]
    fn lanes(v: [[f64; 4]; 3]) -> V3 {
        v.map(|[a, b, c, d]| _mm256_setr_pd(a, b, c, d))
    }

    #[target_feature(enable = "avx2")]
    fn values(v: V3) -> [[f64; 4]; 3] {
        v.map(|v| {
            let mut o = [0.0; 4];
            // SAFETY: four values.
            unsafe { _mm256_storeu_pd(o.as_mut_ptr(), v) };
            o
        })
    }

    #[target_feature(enable = "avx2")]
    fn check<const S: u8>(colours: &[[f64; 3]]) {
        let space = Space::ALL[S as usize];
        for tf in Transfer::ALL {
            for k in [0.0, 0.3, 1.5, 1.7f32 as f64, 4.0] {
                for four in colours.chunks_exact(4) {
                    let v = lanes(std::array::from_fn(|c| std::array::from_fn(|i| four[i][c])));
                    let v = if space.is_linear_light() {
                        decode(tf, v)
                    } else {
                        v
                    };
                    let mut got = saturate::<S>(v, k);
                    if space.is_linear_light() {
                        got = encode(tf, got);
                    }
                    let got = values(got);
                    for (i, &rgb) in four.iter().enumerate() {
                        let want = crate::saturate_rgb(rgb, space, tf, k);
                        for c in 0..3 {
                            let (g, w) = (got[c][i], want[c]);
                            assert!(
                                g.to_bits() == w.to_bits() || !g.is_finite() && !w.is_finite(),
                                "{space:?} {tf:?} {k} {rgb:?}: {g} {w}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lanes_equal_the_scalar_functions() {
        if !ae_detmath::x4::available() {
            return;
        }
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            (h >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut colours = Vec::new();
        for i in 0..1200 {
            let mut c = [next(), next(), next()];
            match i % 6 {
                // Bytes, HDR, tiny and huge values.
                0 | 1 => c = c.map(|v| (v * 255.0).round() / 255.0),
                2 => c = c.map(|v| v * 6.0 - 1.5),
                3 => c = c.map(|v| if v < 0.5 { v * 2e-30 + 1e-30 } else { v * 1e6 }),
                _ => {}
            }
            colours.push(c.map(|v| v as f64));
        }
        let steps = [0.0, 1.0 / 255.0, 0.5, 1.0, 2.0, -1.0, -0.25];
        for r in steps {
            for g in steps {
                colours.extend(steps.map(|b| [r, g, b]));
            }
        }
        colours.extend([[0.0; 3]; 1]);
        macro_rules! all {
            ($($s:literal)*) => { $(
                // SAFETY: AVX2 is present.
                unsafe { check::<$s>(&colours) };
            )* };
        }
        all!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
    }

    #[test]
    fn integer_thirds() {
        if !ae_detmath::x4::available() {
            return;
        }
        #[target_feature(enable = "avx2")]
        fn of(x: u64) -> u64 {
            _mm256_extract_epi64::<2>(third(_mm256_set1_epi64x(x as i64))) as u64
        }
        let mut x = 1u64;
        for _ in 0..200_000 {
            x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(11);
            for v in [x >> 1, x >> 33, x & 0x7fff_ffff_0000_0001, x >> 20] {
                // SAFETY: AVX2 is present.
                assert_eq!(unsafe { of(v) }, v / 3);
            }
        }
    }
}
