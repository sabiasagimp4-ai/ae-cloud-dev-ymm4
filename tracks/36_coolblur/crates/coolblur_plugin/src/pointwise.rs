//! The per-pixel passes, a row at a time: with AVX2 eight pixels at once,
//! else one by one. Both perform the same IEEE operations in the same order
//! per value, so the bits are the same (the tests compare them).
//!
//! Designed in blood/effects/36_coolblur/pixels.blood.

#![allow(clippy::too_many_arguments)]

use super::{
    bin_bit, bracket, clamp01, isolate_mask, linear_to_srgb, srgb_to_linear, to_straight,
    unapply_boost, Boost, Facts, FusedEncode,
};
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use std::sync::OnceLock;

/// Three colour rows.
pub type Rgb<'a> = [&'a [f32]; 3];
pub type RgbMut<'a> = [&'a mut [f32]; 3];

#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

/// `$body(args)` with AVX2 if the CPU has it.
macro_rules! fast {
    ($body:ident($($arg:expr),*)) => {
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            // SAFETY: the feature was checked; the callee checks lengths.
            return unsafe { x86::$body($($arg),*) };
        }
    };
}

// ---------------------------------------------------------------------
// Input.
// ---------------------------------------------------------------------

/// The straight input as premultiplied planes, linearised if asked, and the
/// same with the highlight boost.
pub struct Decoder {
    linear: bool,
    boost: Option<Boost>,
    /// Linear and boosted values of `k / 255`.
    bytes: Vec<[f32; 2]>,
}

/// `srgb_to_linear(k / 255)`.
fn linear_bytes() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|k| srgb_to_linear(k as f32 / 255.0)))
}

impl Decoder {
    pub fn new(linear: bool, boost: Option<Boost>) -> Self {
        let byte = |k: usize| {
            let v = if linear {
                linear_bytes()[k]
            } else {
                k as f32 / 255.0
            };
            [v, boost.map_or(v, |b| b.apply(v))]
        };
        Self {
            linear,
            boost,
            bytes: (0..256).map(byte).collect(),
        }
    }

    /// The entry of `bytes` for `v`, if it is exactly on that grid (as every
    /// opaque 8-bit pixel is).
    fn byte(&self, v: f32) -> Option<[f32; 2]> {
        let k = (v * 255.0 + 0.5) as usize;
        let on = k < 256 && (k as f32 / 255.0).to_bits() == v.to_bits();
        on.then(|| self.bytes[k])
    }

    fn pixel(&self, p: &[f32; 4]) -> ([[f32; 2]; 3], f32) {
        let a = sanitize(p[3], 0.0, 1.0, 0.0);
        let rgb = std::array::from_fn(|c| {
            let v = finite_or_zero(p[c]) * a;
            if a == 1.0 {
                if let Some(pair) = self.byte(v) {
                    return pair;
                }
            }
            let v = if !self.linear {
                v
            } else if a > 1e-6 {
                srgb_to_linear(v * (1.0 / a)) * a
            } else {
                0.0
            };
            [v, self.boost.map_or(v, |b| b.apply(v))]
        });
        (rgb, a)
    }

    /// Decodes a row into the planes that are asked for.
    pub fn row(
        &self,
        px: &[[f32; 4]],
        plain: Option<RgbMut>,
        boosted: Option<RgbMut>,
        alpha: &mut [f32],
    ) {
        let n = px.len();
        assert_eq!(alpha.len(), n);
        for rows in [&plain, &boosted].into_iter().flatten() {
            assert!(rows.iter().all(|r| r.len() == n));
        }
        fast!(decode(self, px, plain, boosted, alpha));
        self.scalar(px, plain, boosted, alpha);
    }

    fn scalar(
        &self,
        px: &[[f32; 4]],
        mut plain: Option<RgbMut>,
        mut boosted: Option<RgbMut>,
        alpha: &mut [f32],
    ) {
        for (x, p) in px.iter().enumerate() {
            let (rgb, a) = self.pixel(p);
            alpha[x] = a;
            for c in 0..3 {
                if let Some(rows) = &mut plain {
                    rows[c][x] = rgb[c][0];
                }
                if let Some(rows) = &mut boosted {
                    rows[c][x] = rgb[c][1];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------
// Layers: which share of a pixel comes from which radius bin.
// ---------------------------------------------------------------------

/// What is true of a whole row; its alpha if that is `a0` everywhere.
pub fn facts(rgb: Rgb, alpha: &[f32], a0: f32) -> Facts {
    ae_plugin_kit::simd::with_avx2(|| {
        let (mut finite, mut small, mut same) = (true, true, true);
        for row in rgb {
            for &v in row {
                finite &= v.abs() < f32::INFINITY;
                small &= v.abs() <= 16.0;
            }
        }
        for &a in alpha {
            same &= a.to_bits() == a0.to_bits();
        }
        Facts {
            top: 0.0,
            alpha: same.then_some(a0),
            finite,
            small,
        }
    })
}

/// The radius of a tap: `(amount * max * scale)`, not negative.
#[derive(Clone, Copy)]
pub struct Tap {
    pub max: f32,
    pub scale: Option<f32>,
}

impl Tap {
    pub fn radius(&self, amount: f32) -> f32 {
        let r = amount.max(0.0) * self.max;
        self.scale.map_or(r, |s| (r * s).max(0.0))
    }
}

/// The bins some pixel of a row has a share of.
pub fn used_bins(amount: &[f32], tap: Tap, bins: &[f32]) -> u64 {
    fast!(used_bins(amount, tap, bins));
    used_bins_scalar(amount, tap, bins)
}

fn used_bins_scalar(amount: &[f32], tap: Tap, bins: &[f32]) -> u64 {
    amount.iter().fold(0, |mask, &a| {
        let (k, t) = bracket(tap.radius(a), bins);
        let lower = if 1.0 - t != 0.0 { bin_bit(k) } else { 0 };
        let upper = if t != 0.0 { bin_bit(k + 1) } else { 0 };
        mask | lower | upper
    })
}

/// Adds one bin's layer row to an output row: for each (tap, colour weight)
/// of the channel, the hat weight of this bin ((1 - t) at the lower bracket
/// bin, t at the upper) times the layer. Per-pixel order (bins ascending,
/// taps ascending) matches the original.
pub fn accumulate(
    dst: &mut [f32],
    layer: &[f32],
    amount: &[f32],
    bin: usize,
    bins: &[f32],
    taps: &[(Tap, f32)],
) {
    let n = dst.len();
    let (layer, amount) = (&layer[..n], &amount[..n]);
    fast!(accumulate(dst, layer, amount, bin, bins, taps));
    accumulate_scalar(dst, layer, amount, bin, bins, taps);
}

fn accumulate_scalar(
    dst: &mut [f32],
    layer: &[f32],
    amount: &[f32],
    bin: usize,
    bins: &[f32],
    taps: &[(Tap, f32)],
) {
    for &(tap, wgt) in taps {
        for ((d, &v), &a) in dst.iter_mut().zip(layer).zip(amount) {
            let (k, t) = bracket(tap.radius(a), bins);
            let f = if k == bin {
                1.0 - t
            } else if k + 1 == bin {
                t
            } else {
                continue;
            };
            *d += f * wgt * v;
        }
    }
}

/// What [`accumulate`] over all bins gives for layers that are all `v`.
pub fn accumulate_constant(dst: &mut [f32], v: f32, amount: &[f32], bins: &[f32], tap: Tap) {
    let amount = &amount[..dst.len()];
    fast!(accumulate_constant(dst, v, amount, bins, tap));
    accumulate_constant_scalar(dst, v, amount, bins, tap);
}

fn accumulate_constant_scalar(dst: &mut [f32], v: f32, amount: &[f32], bins: &[f32], tap: Tap) {
    for (d, &a) in dst.iter_mut().zip(amount) {
        let (_, t) = bracket(tap.radius(a), bins);
        *d = (1.0 - t) * v + t * v;
    }
}

// ---------------------------------------------------------------------
// Bokeh emphasis.
// ---------------------------------------------------------------------

/// isolateHighlight (Gather.hlsl): the premultiplied colour,
/// masked to the highlights above the boost pivot by a smoothstep
/// of the straight luminance. Input is the boosted linear image,
/// exactly as on the YMM4 path (its boost runs before the gather).
pub fn isolate(src: Rgb, alpha: &[f32], pivot: f32, out: RgbMut) {
    let n = alpha.len();
    let [r, g, b] = src.map(|s| &s[..n]);
    let [or, og, ob] = out.map(|s| &mut s[..n]);
    ae_plugin_kit::simd::with_avx2(|| {
        for x in 0..n {
            let mask = isolate_mask(r[x], g[x], b[x], alpha[x], pivot);
            let seen = alpha[x] > 1e-6;
            or[x] = if seen { r[x] * mask } else { 0.0 };
            og[x] = if seen { g[x] * mask } else { 0.0 };
            ob[x] = if seen { b[x] * mask } else { 0.0 };
        }
    })
}

/// Screens the straight colours of the blurred highlights over the result
/// (Gather.hlsl's enhanced composite) where the picture is out of focus.
pub fn screen(rgb: RgbMut, alpha: &mut [f32], light: Rgb, amount: &[f32], strength: f32) {
    let n = alpha.len();
    let [lr, lg, lb] = light.map(|s| &s[..n]);
    let [r, g, b] = rgb.map(|s| &mut s[..n]);
    let amount = &amount[..n];
    ae_plugin_kit::simd::with_avx2(|| {
        for x in 0..n {
            let a = alpha[x];
            let inv = 1.0 / a;
            let one = |v: f32, l: f32| {
                let base = v * inv;
                let bok = clamp01(l * strength * inv);
                (1.0 - (1.0 - base) * (1.0 - bok)) * a
            };
            let new = [one(r[x], lr[x]), one(g[x], lg[x]), one(b[x], lb[x])];
            let sharp = amount[x] <= 0.0;
            let clear = a <= 1e-6;
            let pick = |old: f32, new: f32| {
                if sharp {
                    old
                } else if clear {
                    0.0
                } else {
                    new
                }
            };
            r[x] = pick(r[x], new[0]);
            g[x] = pick(g[x], new[1]);
            b[x] = pick(b[x], new[2]);
            alpha[x] = pick(a, a);
        }
    })
}

/// `row = new` where the picture is out of focus.
pub fn replace_blurred(row: &mut [f32], new: &[f32], amount: &[f32]) {
    ae_plugin_kit::simd::with_avx2(|| {
        for ((v, &new), &a) in row.iter_mut().zip(new).zip(amount) {
            *v = if a <= 0.0 { *v } else { new };
        }
    })
}

/// `unapply_boost` of a row.
pub fn unboost(row: &mut [f32], boost: Boost) {
    fast!(unboost(row, boost));
    row.iter_mut()
        .for_each(|v| *v = unapply_boost(*v, boost.gamma, boost.pivot));
}

// ---------------------------------------------------------------------
// Output.
// ---------------------------------------------------------------------

/// What is left to do to the blurred planes.
#[derive(Clone, Copy)]
pub struct Encoder {
    /// Encode to sRGB.
    pub linear: bool,
    /// The colours are still boosted.
    pub boost: Option<Boost>,
    /// Undo the boost and encode in one step where the pixel is opaque.
    pub fused: Option<FusedEncode>,
}

impl Encoder {
    /// Premultiplied planes to straight pixels.
    pub fn row(&self, rgb: Rgb, alpha: &[f32], out: &mut [[f32; 4]]) {
        let n = out.len();
        assert!(alpha.len() == n && rgb.iter().all(|r| r.len() == n));
        fast!(encode(self, rgb, alpha, out));
        self.scalar(rgb, alpha, out);
    }

    fn scalar(&self, rgb: Rgb, alpha: &[f32], out: &mut [[f32; 4]]) {
        for (x, o) in out.iter_mut().enumerate() {
            let a = alpha[x];
            let mut v = [rgb[0][x], rgb[1][x], rgb[2][x]];
            if let (Some(f), true) = (&self.fused, a == 1.0) {
                *o = [f.encode(v[0]), f.encode(v[1]), f.encode(v[2]), 1.0];
                continue;
            }
            if let Some(b) = self.boost {
                v = v.map(|v| unapply_boost(v, b.gamma, b.pivot));
            }
            if self.linear {
                v = if a > 1e-6 {
                    let inv = 1.0 / a;
                    v.map(|v| linear_to_srgb(v * inv) * a)
                } else {
                    [0.0; 3]
                };
            }
            *o = to_straight(v, a);
        }
    }
}

/// Results for opaque 8-bit pixels, by channel and byte.
pub struct SharpTable([[f32; 256]; 3]);

impl SharpTable {
    /// From the results for the 256 opaque greys.
    pub fn new(greys: &[[f32; 4]]) -> Self {
        Self(std::array::from_fn(|c| {
            std::array::from_fn(|k| greys[k][c])
        }))
    }

    /// `false`, with anything in `out`, if a pixel is not opaque or not on
    /// the 8-bit grid.
    pub fn row(&self, px: &[[f32; 4]], out: &mut [[f32; 4]]) -> bool {
        assert_eq!(px.len(), out.len());
        fast!(sharp(self, px, out));
        self.scalar(px, out)
    }

    fn scalar(&self, px: &[[f32; 4]], out: &mut [[f32; 4]]) -> bool {
        px.iter().zip(out).all(|(p, o)| {
            let k = p.map(|v| (v * 255.0 + 0.5) as usize);
            let on = (0..4).all(|c| {
                k[c] < 256 && (k[c] as f32 / 255.0).to_bits() == p[c].to_bits() && k[3] == 255
            });
            if on {
                *o = [self.0[0][k[0]], self.0[1][k[1]], self.0[2][k[2]], 1.0];
            }
            on
        })
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use ae_detmath::x4::avx2::pow;
    use ae_plugin_kit::imaging::avx2::in_f64;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn set(v: f32) -> __m256 {
        _mm256_set1_ps(v)
    }

    /// Up to eight values from `x` on; zeros past the end.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(s: &[f32], x: usize) -> __m256 {
        if x + 8 <= s.len() {
            // SAFETY: in bounds.
            return unsafe { _mm256_loadu_ps(s.as_ptr().add(x)) };
        }
        let mut t = [0.0; 8];
        t[..s.len() - x].copy_from_slice(&s[x..]);
        // SAFETY: eight values.
        unsafe { _mm256_loadu_ps(t.as_ptr()) }
    }

    /// The counterpart of [`load`].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store(s: &mut [f32], x: usize, v: __m256) {
        if x + 8 <= s.len() {
            // SAFETY: in bounds.
            return unsafe { _mm256_storeu_ps(s.as_mut_ptr().add(x), v) };
        }
        let mut t = [0.0; 8];
        // SAFETY: eight values.
        unsafe { _mm256_storeu_ps(t.as_mut_ptr(), v) };
        let n = s.len() - x;
        s[x..].copy_from_slice(&t[..n]);
    }

    /// `if m { a } else { b }`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn select(m: __m256, a: __m256, b: __m256) -> __m256 {
        _mm256_blendv_ps(b, a, m)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn finite(v: __m256) -> __m256 {
        let abs = _mm256_andnot_ps(set(-0.0), v);
        _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_LT_OQ>(abs, set(f32::INFINITY)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn powf(v: __m256, y: f32) -> __m256 {
        in_f64(v, |v| pow(v, y as f64))
    }

    /// `srgb_to_linear`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn to_linear(v: __m256) -> __m256 {
        let line = _mm256_div_ps(v, set(12.92));
        let low = _mm256_cmp_ps::<_CMP_LE_OQ>(v, set(0.04045));
        if _mm256_movemask_ps(low) == 0xff {
            return line;
        }
        // 1 where the line is used, so that `pow` stays on its fast path.
        let x = _mm256_div_ps(_mm256_add_ps(v, set(0.055)), set(1.055));
        select(low, line, powf(select(low, set(1.0), x), 2.4))
    }

    /// `linear_to_srgb`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn to_srgb(v: __m256) -> __m256 {
        let line = _mm256_mul_ps(set(12.92), v);
        let low = _mm256_cmp_ps::<_CMP_LE_OQ>(v, set(0.0031308));
        if _mm256_movemask_ps(low) == 0xff {
            return line;
        }
        let p = powf(select(low, set(1.0), v), 1.0 / 2.4);
        select(
            low,
            line,
            _mm256_sub_ps(_mm256_mul_ps(set(1.055), p), set(0.055)),
        )
    }

    /// `pivot * pow(max(v, 0) / pivot, y)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn curve(v: __m256, pivot: f32, y: f32) -> __m256 {
        // The second operand, 0, for NaN.
        let v = _mm256_max_ps(v, _mm256_setzero_ps());
        if _mm256_testz_si256(_mm256_castps_si256(v), _mm256_castps_si256(v)) != 0 {
            return v;
        }
        _mm256_mul_ps(set(pivot), powf(_mm256_div_ps(v, set(pivot)), y))
    }

    /// Four rows of eight to eight pixels and back.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose4(v: [__m256; 4]) -> [__m256; 4] {
        let ab0 = _mm256_unpacklo_ps(v[0], v[1]);
        let ab1 = _mm256_unpackhi_ps(v[0], v[1]);
        let cd0 = _mm256_unpacklo_ps(v[2], v[3]);
        let cd1 = _mm256_unpackhi_ps(v[2], v[3]);
        [
            _mm256_shuffle_ps::<0x44>(ab0, cd0),
            _mm256_shuffle_ps::<0xee>(ab0, cd0),
            _mm256_shuffle_ps::<0x44>(ab1, cd1),
            _mm256_shuffle_ps::<0xee>(ab1, cd1),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn decode(
        d: &Decoder,
        px: &[[f32; 4]],
        mut plain: Option<RgbMut>,
        mut boosted: Option<RgbMut>,
        alpha: &mut [f32],
    ) {
        let one = set(1.0);
        let lut = d.bytes.as_ptr().cast::<f32>();
        for x in (0..px.len()).step_by(8) {
            let mut t = [[0.0f32; 4]; 8];
            let src = if x + 8 <= px.len() {
                px[x..].as_ptr()
            } else {
                t[..px.len() - x].copy_from_slice(&px[x..]);
                t.as_ptr()
            }
            .cast::<f32>();
            // Pixels (0, 4), (1, 5), (2, 6), (3, 7) in the halves.
            let two = |i: usize| {
                _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(_mm_loadu_ps(src.add(4 * i))),
                    _mm_loadu_ps(src.add(4 * i + 16)),
                )
            };
            let v = transpose4([two(0), two(1), two(2), two(3)]);
            // `sanitize(a, 0, 1, 0)`; keeps -0 like `clamp`.
            let a = finite(v[3]);
            let a = select(
                _mm256_cmp_ps::<_CMP_LT_OQ>(a, _mm256_setzero_ps()),
                _mm256_setzero_ps(),
                a,
            );
            let a = select(_mm256_cmp_ps::<_CMP_GT_OQ>(a, one), one, a);
            store(alpha, x, a);
            let opaque = _mm256_cmp_ps::<_CMP_EQ_OQ>(a, one);
            let rgb = [v[0], v[1], v[2]].map(|v| _mm256_mul_ps(finite(v), a));
            // Opaque 8-bit pixels, by table.
            let k = rgb.map(|v| {
                let v = _mm256_mul_ps(v, set(255.0));
                _mm256_cvttps_epi32(_mm256_add_ps(v, set(0.5)))
            });
            let mut on = _mm256_castps_si256(opaque);
            for c in 0..3 {
                let back = _mm256_div_ps(_mm256_cvtepi32_ps(k[c]), set(255.0));
                let same =
                    _mm256_cmpeq_epi32(_mm256_castps_si256(back), _mm256_castps_si256(rgb[c]));
                let range =
                    _mm256_cmpeq_epi32(_mm256_srli_epi32::<8>(k[c]), _mm256_setzero_si256());
                on = _mm256_and_si256(on, _mm256_and_si256(same, range));
            }
            let by_table = _mm256_movemask_ps(_mm256_castsi256_ps(on)) == 0xff;
            let seen = _mm256_cmp_ps::<_CMP_GT_OQ>(a, set(1e-6));
            let inv = _mm256_div_ps(one, a);
            for c in 0..3 {
                let v = if by_table {
                    _mm256_i32gather_ps::<8>(lut, k[c])
                } else if d.linear {
                    let v = _mm256_mul_ps(rgb[c], inv);
                    // Lanes without colour compute something harmless.
                    let v = _mm256_and_ps(v, seen);
                    _mm256_and_ps(_mm256_mul_ps(to_linear(v), a), seen)
                } else {
                    rgb[c]
                };
                if let Some(rows) = &mut plain {
                    store(rows[c], x, v);
                }
                if let Some(rows) = &mut boosted {
                    let v = match d.boost {
                        None => v,
                        Some(_) if by_table => _mm256_i32gather_ps::<8>(lut.add(1), k[c]),
                        Some(b) => curve(v, b.pivot, b.gamma),
                    };
                    store(rows[c], x, v);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sharp(t: &SharpTable, px: &[[f32; 4]], out: &mut [[f32; 4]]) -> bool {
        // Two pixels at a time; the channels' tables follow each other.
        let table = t.0.as_ptr().cast::<f32>();
        let first = _mm256_setr_epi32(0, 256, 512, 0, 0, 256, 512, 0);
        let opaque = _mm256_setr_epi32(0, 0, 0, 255, 0, 0, 0, 255);
        let whole = px.len() & !7;
        let one = set(1.0);
        for x in (0..whole).step_by(8) {
            let mut off = _mm256_setzero_si256();
            let mut k = [off; 4];
            for (i, k) in k.iter_mut().enumerate() {
                let v = _mm256_loadu_ps(px.as_ptr().add(x + 2 * i).cast());
                let at = _mm256_add_ps(_mm256_mul_ps(v, set(255.0)), set(0.5));
                *k = _mm256_cvttps_epi32(at);
                let back = _mm256_div_ps(_mm256_cvtepi32_ps(*k), set(255.0));
                // All bits as they should be, at most 255, and alpha 255.
                let differs = _mm256_xor_si256(_mm256_castps_si256(back), _mm256_castps_si256(v));
                let alpha = _mm256_blend_epi32::<0x88>(_mm256_setzero_si256(), *k);
                off = _mm256_or_si256(off, differs);
                off = _mm256_or_si256(off, _mm256_srli_epi32::<8>(*k));
                off = _mm256_or_si256(off, _mm256_xor_si256(alpha, opaque));
            }
            if _mm256_testz_si256(off, off) == 0 {
                return false;
            }
            for (i, k) in k.into_iter().enumerate() {
                let v = _mm256_i32gather_ps::<4>(table, _mm256_add_epi32(k, first));
                let v = _mm256_blend_ps::<0x88>(v, one);
                _mm256_storeu_ps(out.as_mut_ptr().add(x + 2 * i).cast(), v);
            }
        }
        t.scalar(&px[whole..], &mut out[whole..])
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn radius(tap: Tap, amount: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let r = _mm256_mul_ps(_mm256_max_ps(amount, zero), set(tap.max));
        match tap.scale {
            None => r,
            Some(s) => _mm256_max_ps(_mm256_mul_ps(r, set(s)), zero),
        }
    }

    /// `bracket` for eight radii, with the bins in registers and memory.
    struct Bins<'a> {
        edges: &'a [f32],
        spans: [f32; 64],
    }

    impl<'a> Bins<'a> {
        /// `None` if there are too few or too many bins for this.
        fn new(edges: &'a [f32]) -> Option<Self> {
            let mut spans = [0.0f32; 64];
            for (s, b) in spans.iter_mut().zip(edges.windows(2)) {
                *s = b[1] - b[0];
            }
            (2..=64)
                .contains(&edges.len())
                .then_some(Self { edges, spans })
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn bracket(&self, r: __m256) -> (__m256i, __m256) {
            // The lower bin: how many inner edges are below r.
            let mut k = _mm256_setzero_si256();
            for &b in &self.edges[1..self.edges.len() - 1] {
                let above = _mm256_cmp_ps::<_CMP_GT_OQ>(r, set(b));
                k = _mm256_sub_epi32(k, _mm256_castps_si256(above));
            }
            // SAFETY: k is at most the number of inner edges.
            let (lo, span) = unsafe {
                (
                    _mm256_i32gather_ps::<4>(self.edges.as_ptr(), k),
                    _mm256_i32gather_ps::<4>(self.spans.as_ptr(), k),
                )
            };
            // Past the last bin t is 1.
            let t = _mm256_div_ps(_mm256_sub_ps(r, lo), span);
            (k, _mm256_min_ps(t, set(1.0)))
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn accumulate_constant(
        dst: &mut [f32],
        v: f32,
        amount: &[f32],
        bins: &[f32],
        tap: Tap,
    ) {
        let Some(bins) = Bins::new(bins) else {
            return accumulate_constant_scalar(dst, v, amount, bins, tap);
        };
        let v = set(v);
        for x in (0..dst.len()).step_by(8) {
            let (_, t) = bins.bracket(radius(tap, load(amount, x)));
            let lower = _mm256_mul_ps(_mm256_sub_ps(set(1.0), t), v);
            store(dst, x, _mm256_add_ps(lower, _mm256_mul_ps(t, v)));
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn used_bins(amount: &[f32], tap: Tap, bins: &[f32]) -> u64 {
        let Some(bins) = Bins::new(bins) else {
            return used_bins_scalar(amount, tap, bins);
        };
        let one = set(1.0);
        let ones = _mm256_set1_epi64x(1);
        let mut mask = _mm256_setzero_si256();
        for x in (0..amount.len()).step_by(8) {
            // Past the end: the row's first value again.
            let v = if x + 8 <= amount.len() {
                load(amount, x)
            } else {
                let mut t = [amount[0]; 8];
                t[..amount.len() - x].copy_from_slice(&amount[x..]);
                _mm256_loadu_ps(t.as_ptr())
            };
            let (k, t) = bins.bracket(radius(tap, v));
            let zero = _mm256_setzero_ps();
            let lower = _mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_sub_ps(one, t), zero);
            let upper = _mm256_cmp_ps::<_CMP_NEQ_UQ>(t, zero);
            let bits = |k: __m128i, m: __m128, by: __m256i| {
                let bit = _mm256_sllv_epi64(by, _mm256_cvtepu32_epi64(k));
                _mm256_and_si256(bit, _mm256_cvtepi32_epi64(_mm_castps_si128(m)))
            };
            let (k0, k1) = (_mm256_castsi256_si128(k), _mm256_extracti128_si256::<1>(k));
            let two = _mm256_add_epi64(ones, ones);
            for b in [
                bits(k0, _mm256_castps256_ps128(lower), ones),
                bits(k1, _mm256_extractf128_ps::<1>(lower), ones),
                bits(k0, _mm256_castps256_ps128(upper), two),
                bits(k1, _mm256_extractf128_ps::<1>(upper), two),
            ] {
                mask = _mm256_or_si256(mask, b);
            }
        }
        let mut m = [0u64; 4];
        _mm256_storeu_si256(m.as_mut_ptr().cast(), mask);
        m[0] | m[1] | m[2] | m[3]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn accumulate(
        dst: &mut [f32],
        layer: &[f32],
        amount: &[f32],
        bin: usize,
        bins: &[f32],
        taps: &[(Tap, f32)],
    ) {
        if bins.len() < 2 {
            return accumulate_scalar(dst, layer, amount, bin, bins, taps);
        }
        let one = set(1.0);
        let last = bins.len() - 2;
        // Lanes whose bracket starts at bin s, and their t.
        let segment = |s: usize, r: __m256| {
            let lo = set(bins[s]);
            let span = set(bins[s + 1] - bins[s]);
            let mut mine = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            if s > 0 {
                mine = _mm256_cmp_ps::<_CMP_GT_OQ>(r, lo);
            }
            if s < last {
                let below = _mm256_cmp_ps::<_CMP_LE_OQ>(r, set(bins[s + 1]));
                mine = _mm256_and_ps(mine, below);
            }
            let t = _mm256_min_ps(_mm256_div_ps(_mm256_sub_ps(r, lo), span), one);
            (mine, t)
        };
        for x in (0..dst.len()).step_by(8) {
            let a = load(amount, x);
            let mut sum = load(dst, x);
            let mut any = 0;
            for &(tap, wgt) in taps {
                let r = radius(tap, a);
                let mut f = _mm256_setzero_ps();
                let mut mine = _mm256_setzero_ps();
                if bin <= last {
                    let (m, t) = segment(bin, r);
                    f = _mm256_and_ps(_mm256_sub_ps(one, t), m);
                    mine = m;
                }
                if bin > 0 {
                    let (m, t) = segment(bin - 1, r);
                    f = _mm256_or_ps(f, _mm256_and_ps(t, m));
                    mine = _mm256_or_ps(mine, m);
                }
                let m = _mm256_movemask_ps(mine);
                if m == 0 {
                    continue;
                }
                any |= m;
                let v = _mm256_mul_ps(_mm256_mul_ps(f, set(wgt)), load(layer, x));
                sum = select(mine, _mm256_add_ps(sum, v), sum);
            }
            if any != 0 {
                store(dst, x, sum);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn unboost(row: &mut [f32], b: Boost) {
        for x in (0..row.len()).step_by(8) {
            store(row, x, curve(load(row, x), b.pivot, 1.0 / b.gamma));
        }
    }

    /// `FusedEncode::encode`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn fused(f: &FusedEncode, v: __m256) -> __m256 {
        let v = finite(v);
        let toe = _mm256_cmp_ps::<_CMP_LE_OQ>(v, set(f.v_toe));
        let x = select(toe, set(1.0), _mm256_div_ps(v, set(f.pivot)));
        let mut o = set(0.0);
        let low = _mm256_movemask_ps(toe);
        if low != 0xff {
            o = _mm256_sub_ps(_mm256_mul_ps(set(f.k), powf(x, f.e)), set(0.055));
        }
        if low != 0 {
            let v = _mm256_and_ps(v, toe);
            o = select(toe, to_srgb(curve(v, f.pivot, 1.0 / f.gamma)), o);
        }
        o
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn encode(e: &Encoder, rgb: Rgb, alpha: &[f32], out: &mut [[f32; 4]]) {
        let (zero, one) = (_mm256_setzero_ps(), set(1.0));
        for x in (0..out.len()).step_by(8) {
            let a = load(alpha, x);
            let opaque = _mm256_cmp_ps::<_CMP_EQ_OQ>(a, one);
            let v = [load(rgb[0], x), load(rgb[1], x), load(rgb[2], x)];
            let mut o = [zero, zero, zero, one];
            let by_fused = match e.fused {
                Some(_) => _mm256_movemask_ps(opaque),
                None => 0,
            };
            if by_fused != 0xff {
                let seen = _mm256_cmp_ps::<_CMP_GT_OQ>(a, set(1e-6));
                let inv = _mm256_div_ps(one, a);
                // `to_straight`.
                let sa = finite(a);
                let sa = select(_mm256_cmp_ps::<_CMP_LT_OQ>(sa, zero), zero, sa);
                let sa = select(_mm256_cmp_ps::<_CMP_GT_OQ>(sa, one), one, sa);
                let full = _mm256_cmp_ps::<_CMP_EQ_OQ>(sa, one);
                let none = _mm256_cmp_ps::<_CMP_LE_OQ>(sa, set(1e-6));
                for c in 0..3 {
                    let mut v = v[c];
                    if let Some(b) = e.boost {
                        v = curve(v, b.pivot, 1.0 / b.gamma);
                    }
                    if e.linear {
                        let l = _mm256_and_ps(_mm256_mul_ps(v, inv), seen);
                        v = _mm256_and_ps(_mm256_mul_ps(to_srgb(l), a), seen);
                    }
                    let v = finite(v);
                    let v = select(full, v, _mm256_div_ps(v, sa));
                    o[c] = _mm256_andnot_ps(none, v);
                }
                o[3] = sa;
            }
            if let (Some(f), true) = (&e.fused, by_fused != 0) {
                for c in 0..3 {
                    o[c] = select(opaque, fused(f, v[c]), o[c]);
                }
            }
            let o = transpose4(o);
            let mut t = [[0.0f32; 4]; 8];
            let whole = x + 8 <= out.len();
            let to = if whole {
                out[x..].as_mut_ptr()
            } else {
                t.as_mut_ptr()
            }
            .cast::<f32>();
            for (i, o) in o.into_iter().enumerate() {
                _mm_storeu_ps(to.add(4 * i), _mm256_castps256_ps128(o));
                _mm_storeu_ps(to.add(4 * i + 16), _mm256_extractf128_ps::<1>(o));
            }
            if !whole {
                let n = out.len() - x;
                out[x..].copy_from_slice(&t[..n]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(v: &[f32]) -> Vec<u32> {
        let one = |v: &f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
        v.iter().map(one).collect()
    }

    /// Values around every branch, and random ones.
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let special = [
            0.0,
            -0.0,
            1.0,
            0.5,
            -0.3,
            2.5,
            0.04045,
            0.0031308,
            1e-6,
            1e-7,
            1e30,
            f32::NAN,
            f32::INFINITY,
        ];
        let mut r = ae_detmath::SplitMix64::new(seed);
        (0..n)
            .map(|i| match (r.next_u64() % 8, i) {
                (0, _) => special[(r.next_u64() % special.len() as u64) as usize],
                (1..=4, _) => (r.next_u64() % 256) as f32 / 255.0,
                _ => r.next_f64() as f32 * 1.2,
            })
            .collect()
    }

    #[test]
    fn eight_pixels_at_once_have_the_bits_of_one() {
        let boost = Boost {
            gamma: 2.2,
            pivot: 0.8,
        };
        for n in [1usize, 7, 8, 21, 400] {
            for (round, boost) in [None, Some(boost)].into_iter().enumerate() {
                let v: Vec<Vec<f32>> = (0..4).map(|c| values(n, (round * 9 + c) as u64)).collect();
                for opaque in [false, true] {
                    let alpha = |x: usize| if opaque { 1.0 } else { v[3][x] };
                    let px: Vec<[f32; 4]> = (0..n)
                        .map(|x| [v[0][x], v[1][x], v[2][x], alpha(x)])
                        .collect();
                    for linear in [false, true] {
                        let d = Decoder::new(linear, boost);
                        let run = |fast: bool| {
                            let mut o = vec![vec![0.0f32; n]; 7];
                            let [r, g, b, r2, g2, b2, a] = &mut o[..] else {
                                unreachable!()
                            };
                            let (plain, boosted) =
                                (Some([&mut r[..], g, b]), Some([&mut r2[..], g2, b2]));
                            if fast {
                                d.row(&px, plain, boosted, a);
                            } else {
                                d.scalar(&px, plain, boosted, a);
                            }
                            o
                        };
                        let (fast, slow) = (run(true), run(false));
                        for (f, s) in fast.iter().zip(&slow) {
                            assert_eq!(bits(f), bits(s), "decode n {n} linear {linear}");
                        }
                        let e = Encoder {
                            linear,
                            boost,
                            fused: boost
                                .filter(|_| linear)
                                .map(|b| FusedEncode::new(b.gamma, b.pivot)),
                        };
                        let rgb = [&fast[3][..], &v[1], &v[2]];
                        let (mut p, mut q) = (px.clone(), px.clone());
                        e.row(rgb, &fast[6], &mut p);
                        e.scalar(rgb, &fast[6], &mut q);
                        let flat = |p: &[[f32; 4]]| bits(p.as_flattened());
                        assert_eq!(flat(&p), flat(&q), "encode n {n} linear {linear}");
                    }
                }
            }
        }
    }

    #[test]
    fn table_rows_are_checked() {
        let table = SharpTable(std::array::from_fn(|c| {
            std::array::from_fn(|k| (k + 1000 * c) as f32)
        }));
        let grid = |k: usize| (k * 7 % 256) as f32 / 255.0;
        for n in [1usize, 8, 21, 64] {
            let px: Vec<[f32; 4]> = (0..n)
                .map(|x| [grid(x), grid(x + 3), grid(x + 50), 1.0])
                .collect();
            let (mut a, mut b) = (px.clone(), px.clone());
            assert!(table.row(&px, &mut a) && table.scalar(&px, &mut b));
            assert_eq!(a, b);
            assert!((0..n).all(|x| a[x][1] == ((x + 3) * 7 % 256 + 1000) as f32));
            for (c, v) in [
                (0, 0.3),
                (1, -0.0),
                (2, 2.0),
                (0, f32::NAN),
                (3, 0.0),
                (3, 2.0),
            ] {
                let mut px = px.clone();
                px[n - 1][c] = v;
                assert!(
                    !table.row(&px, &mut a) && !table.scalar(&px, &mut b),
                    "{c} {v}"
                );
            }
        }
    }

    #[test]
    fn layers_are_weighted_as_by_the_search() {
        let bins = [0.0, 1.0, 1.4, 1.96, 2.7, 3.3];
        let tap = |scale| Tap { max: 3.0, scale };
        let taps = [
            (tap(Some(0.8)), 0.3),
            (tap(None), 0.5),
            (tap(Some(1.1)), 0.2),
        ];
        for n in [1usize, 8, 29, 333] {
            let mut amount: Vec<f32> = values(n, 5).iter().map(|v| v.min(1.0)).collect();
            let edges = [0.0, 1.0 / 3.0, 1.4 / 3.0, 1.0];
            amount.iter_mut().zip(edges).for_each(|(a, e)| *a = e);
            let layer: Vec<f32> = (0..n).map(|x| x as f32 * 0.37 - 1.0).collect();
            for bins in [&bins[..], &bins[..2], &bins[..1]] {
                for (t, _) in taps {
                    assert_eq!(
                        used_bins(&amount, t, bins),
                        used_bins_scalar(&amount, t, bins)
                    );
                    let mut a = vec![0.0; n];
                    let mut b = vec![0.0; n];
                    accumulate_constant(&mut a, 0.7, &amount, bins, t);
                    for k in 0..bins.len() {
                        accumulate_scalar(&mut b, &vec![0.7; n], &amount, k, bins, &[(t, 1.0)]);
                    }
                    assert_eq!(bits(&a), bits(&b), "constant n {n}");
                }
                for k in 0..bins.len() {
                    let (mut a, mut b) = (vec![0.5; n], vec![0.5; n]);
                    accumulate(&mut a, &layer, &amount, k, bins, &taps);
                    accumulate_scalar(&mut b, &layer, &amount, k, bins, &taps);
                    assert_eq!(bits(&a), bits(&b), "bin {k} n {n}");
                }
            }
        }
    }
}
