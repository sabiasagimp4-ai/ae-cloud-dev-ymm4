//! Eight numbers at once for the kernels of `effect.rs`: AVX2 registers, or
//! plain arrays on other CPUs. Every number goes through the same IEEE
//! operations either way, so both give the same bits.

use ae_plugin_kit::host_pixels::{from_bgra8, to_bgra8};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};

/// Eight f32 in memory.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(align(32))]
pub struct Lane(pub [f32; 8]);

pub const ZERO: Lane = Lane([0.0; 8]);

/// The f32 of a slice of lanes.
#[inline(always)]
pub fn flat(v: &[Lane]) -> &[f32] {
    // SAFETY: a `Lane` is eight f32 without padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 8) }
}

/// [`flat`], writable.
#[inline(always)]
pub fn flat_mut(v: &mut [Lane]) -> &mut [f32] {
    // SAFETY: as in `flat`.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len() * 8) }
}

pub trait Vector: Copy {
    fn load(v: &Lane) -> Self;
    fn store(self, out: &mut Lane);
    /// `v[at..at + 8]`.
    fn load_at(v: &[f32], at: usize) -> Self;
    fn store_at(self, out: &mut [f32], at: usize);
    /// `v[i]` for each index.
    fn gather(v: &[f32], i: &[i32; 8]) -> Self;
    fn splat(v: f32) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn sqrt(self) -> Self;
    /// `f32::max(self, 0.0)`: 0 for NaN.
    fn above_zero(self) -> Self;
    /// `f32::clamp(self, 0.0, 1.0)`: NaN stays.
    fn clamp01(self) -> Self;
    /// `self` where `o` is above 0, else 0.
    fn where_positive(self, o: Self) -> Self;
    /// The larger number of each pair; `o` where `self` is NaN.
    fn larger(self, o: Self) -> Self;
    /// Rows become columns.
    fn transpose(m: [Self; 8]) -> [Self; 8];
    /// Numbers `4 k + j` of the 32, in the order [`Vector::in_order`] undoes.
    fn every_fourth(v: [Self; 4]) -> [Self; 4];
    fn in_order(self) -> Self;
    /// `self[0], o[0], self[1], o[1], ...`
    fn interleave(self, o: Self) -> [Self; 2];
    /// Straight R, G, B, A of premultiplied BGRA8.
    fn from_bytes(px: &[[u8; 4]; 8]) -> [Self; 4];
    /// The other way round; the bytes of alpha are the ones of `src`.
    fn to_bytes(rgba: [Self; 4], src: &[[u8; 4]; 8], out: &mut [[u8; 4]; 8]);
}

/// `c / 255.0` is `c * UNIT[0] + c * UNIT[1]` for the integers 0..=255: the
/// first product is exact and the second one small, so the sum rounds the
/// same way (the tests go through all 256).
#[cfg(target_arch = "x86_64")]
const UNIT: [f32; 2] = [f32::from_bits(0x3b80_8000), f32::from_bits(0x3380_8081)];

#[inline(always)]
fn each(f: impl Fn(usize) -> f32) -> Lane {
    let mut v = ZERO;
    for i in 0..8 {
        v.0[i] = f(i);
    }
    v
}

impl Vector for Lane {
    #[inline(always)]
    fn load(v: &Lane) -> Self {
        *v
    }
    #[inline(always)]
    fn store(self, out: &mut Lane) {
        *out = self;
    }
    #[inline(always)]
    fn load_at(v: &[f32], at: usize) -> Self {
        let v = &v[at..at + 8];
        each(|i| v[i])
    }
    #[inline(always)]
    fn store_at(self, out: &mut [f32], at: usize) {
        out[at..at + 8].copy_from_slice(&self.0);
    }
    #[inline(always)]
    fn gather(v: &[f32], at: &[i32; 8]) -> Self {
        each(|i| v[at[i] as usize])
    }
    #[inline(always)]
    fn splat(v: f32) -> Self {
        Lane([v; 8])
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        each(|i| self.0[i] + o.0[i])
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        each(|i| self.0[i] - o.0[i])
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        each(|i| self.0[i] * o.0[i])
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        each(|i| self.0[i] / o.0[i])
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        each(|i| self.0[i].sqrt())
    }
    #[inline(always)]
    fn above_zero(self) -> Self {
        each(|i| self.0[i].max(0.0))
    }
    #[inline(always)]
    fn clamp01(self) -> Self {
        each(|i| self.0[i].clamp(0.0, 1.0))
    }
    #[inline(always)]
    fn where_positive(self, o: Self) -> Self {
        each(|i| if o.0[i] > 0.0 { self.0[i] } else { 0.0 })
    }
    #[inline(always)]
    fn larger(self, o: Self) -> Self {
        each(|i| {
            if self.0[i] > o.0[i] {
                self.0[i]
            } else {
                o.0[i]
            }
        })
    }
    #[inline(always)]
    fn transpose(m: [Self; 8]) -> [Self; 8] {
        let mut t = [ZERO; 8];
        for i in 0..8 {
            for j in 0..8 {
                t[i].0[j] = m[j].0[i];
            }
        }
        t
    }
    #[inline(always)]
    fn every_fourth(v: [Self; 4]) -> [Self; 4] {
        let v = flat(&v);
        let mut t = [ZERO; 4];
        for j in 0..4 {
            t[j] = each(|k| v[4 * k + j]);
        }
        t
    }
    #[inline(always)]
    fn in_order(self) -> Self {
        self
    }
    #[inline(always)]
    fn interleave(self, o: Self) -> [Self; 2] {
        let pick = |i: usize| {
            if i % 2 == 0 {
                self.0[i / 2]
            } else {
                o.0[i / 2]
            }
        };
        [each(pick), each(|i| pick(i + 8))]
    }
    #[inline(always)]
    fn from_bytes(px: &[[u8; 4]; 8]) -> [Self; 4] {
        let mut v = [ZERO; 4];
        for i in 0..8 {
            let p = from_bgra8(px[i]);
            for c in 0..4 {
                v[c].0[i] = p[c];
            }
        }
        v
    }
    #[inline(always)]
    fn to_bytes([r, g, b, a]: [Self; 4], _: &[[u8; 4]; 8], out: &mut [[u8; 4]; 8]) {
        for i in 0..8 {
            out[i] = to_bgra8([r.0[i], g.0[i], b.0[i], a.0[i]]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub use avx2::Avx2;

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Lane, Vector, UNIT};
    use std::arch::x86_64::*;

    /// Made only by code that runs when the CPU has AVX2. The functions are
    /// inlined into it (no closures here: those would not be).
    #[derive(Clone, Copy)]
    pub struct Avx2(__m256);

    #[inline(always)]
    unsafe fn four(a: Avx2, b: Avx2, c: Avx2, d: Avx2) -> [__m256; 4] {
        let (ab, cd) = (_mm256_unpacklo_ps(a.0, b.0), _mm256_unpacklo_ps(c.0, d.0));
        let (ef, gh) = (_mm256_unpackhi_ps(a.0, b.0), _mm256_unpackhi_ps(c.0, d.0));
        [
            _mm256_shuffle_ps::<0x44>(ab, cd),
            _mm256_shuffle_ps::<0xee>(ab, cd),
            _mm256_shuffle_ps::<0x44>(ef, gh),
            _mm256_shuffle_ps::<0xee>(ef, gh),
        ]
    }

    #[inline(always)]
    unsafe fn unit(c: __m256i) -> __m256 {
        let c = _mm256_cvtepi32_ps(c);
        let high = _mm256_mul_ps(c, _mm256_set1_ps(UNIT[0]));
        _mm256_add_ps(high, _mm256_mul_ps(c, _mm256_set1_ps(UNIT[1])))
    }

    /// `host_pixels::to_u8(v * a)` in each 32-bit lane.
    #[inline(always)]
    unsafe fn level(v: Avx2, a: Avx2) -> __m256i {
        // `max` gives its second operand for NaN: 0.
        let v = _mm256_max_ps(_mm256_mul_ps(v.0, a.0), _mm256_setzero_ps());
        let v = _mm256_min_ps(v, _mm256_set1_ps(1.0));
        let v = _mm256_mul_ps(v, _mm256_set1_ps(255.0));
        _mm256_cvttps_epi32(_mm256_add_ps(v, _mm256_set1_ps(0.5)))
    }

    // SAFETY (all blocks): see `Avx2`; a `Lane` is 32 aligned bytes, eight
    // pixels are 32 bytes, slices are checked.
    impl Vector for Avx2 {
        #[inline(always)]
        fn load(v: &Lane) -> Self {
            Avx2(unsafe { _mm256_load_ps(v.0.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, out: &mut Lane) {
            unsafe { _mm256_store_ps(out.0.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn load_at(v: &[f32], at: usize) -> Self {
            Avx2(unsafe { _mm256_loadu_ps(v[at..at + 8].as_ptr()) })
        }
        #[inline(always)]
        fn store_at(self, out: &mut [f32], at: usize) {
            unsafe { _mm256_storeu_ps(out[at..at + 8].as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn gather(v: &[f32], i: &[i32; 8]) -> Self {
            unsafe {
                let i = _mm256_loadu_si256(i.as_ptr().cast());
                let bad = _mm256_cmpgt_epi32(i, _mm256_set1_epi32(v.len() as i32 - 1));
                let bad = _mm256_or_si256(bad, i);
                assert!(_mm256_movemask_ps(_mm256_castsi256_ps(bad)) == 0);
                Avx2(_mm256_i32gather_ps::<4>(v.as_ptr(), i))
            }
        }
        #[inline(always)]
        fn splat(v: f32) -> Self {
            Avx2(unsafe { _mm256_set1_ps(v) })
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Avx2(unsafe { _mm256_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Avx2(unsafe { _mm256_sub_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            Avx2(unsafe { _mm256_mul_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn div(self, o: Self) -> Self {
            Avx2(unsafe { _mm256_div_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            Avx2(unsafe { _mm256_sqrt_ps(self.0) })
        }
        #[inline(always)]
        fn above_zero(self) -> Self {
            // The second operand is the result for NaN.
            Avx2(unsafe { _mm256_max_ps(self.0, _mm256_setzero_ps()) })
        }
        #[inline(always)]
        fn clamp01(self) -> Self {
            unsafe {
                let v = _mm256_max_ps(_mm256_setzero_ps(), self.0);
                Avx2(_mm256_min_ps(_mm256_set1_ps(1.0), v))
            }
        }
        #[inline(always)]
        fn where_positive(self, o: Self) -> Self {
            unsafe {
                let some = _mm256_cmp_ps::<_CMP_GT_OQ>(o.0, _mm256_setzero_ps());
                Avx2(_mm256_and_ps(self.0, some))
            }
        }
        #[inline(always)]
        fn larger(self, o: Self) -> Self {
            Avx2(unsafe { _mm256_max_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn transpose(m: [Self; 8]) -> [Self; 8] {
            unsafe {
                let l = four(m[0], m[1], m[2], m[3]);
                let r = four(m[4], m[5], m[6], m[7]);
                [
                    Avx2(_mm256_permute2f128_ps::<0x20>(l[0], r[0])),
                    Avx2(_mm256_permute2f128_ps::<0x20>(l[1], r[1])),
                    Avx2(_mm256_permute2f128_ps::<0x20>(l[2], r[2])),
                    Avx2(_mm256_permute2f128_ps::<0x20>(l[3], r[3])),
                    Avx2(_mm256_permute2f128_ps::<0x31>(l[0], r[0])),
                    Avx2(_mm256_permute2f128_ps::<0x31>(l[1], r[1])),
                    Avx2(_mm256_permute2f128_ps::<0x31>(l[2], r[2])),
                    Avx2(_mm256_permute2f128_ps::<0x31>(l[3], r[3])),
                ]
            }
        }
        #[inline(always)]
        fn every_fourth(v: [Self; 4]) -> [Self; 4] {
            let v = unsafe { four(v[0], v[1], v[2], v[3]) };
            [Avx2(v[0]), Avx2(v[1]), Avx2(v[2]), Avx2(v[3])]
        }
        #[inline(always)]
        fn in_order(self) -> Self {
            unsafe {
                // `four` leaves the groups 0 2 4 6 | 1 3 5 7.
                let i = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                Avx2(_mm256_permutevar8x32_ps(self.0, i))
            }
        }
        #[inline(always)]
        fn interleave(self, o: Self) -> [Self; 2] {
            unsafe {
                let lo = _mm256_unpacklo_ps(self.0, o.0);
                let hi = _mm256_unpackhi_ps(self.0, o.0);
                [
                    Avx2(_mm256_permute2f128_ps::<0x20>(lo, hi)),
                    Avx2(_mm256_permute2f128_ps::<0x31>(lo, hi)),
                ]
            }
        }
        #[inline(always)]
        fn from_bytes(px: &[[u8; 4]; 8]) -> [Self; 4] {
            unsafe {
                let px = _mm256_loadu_si256(px.as_ptr().cast());
                let byte = _mm256_set1_epi32(255);
                let r = unit(_mm256_and_si256(_mm256_srli_epi32::<16>(px), byte));
                let g = unit(_mm256_and_si256(_mm256_srli_epi32::<8>(px), byte));
                let b = unit(_mm256_and_si256(px, byte));
                if _mm256_testc_si256(px, _mm256_set1_epi32(0xff00_0000u32 as i32)) == 1 {
                    return [Avx2(r), Avx2(g), Avx2(b), Avx2(_mm256_set1_ps(1.0))];
                }
                let a = unit(_mm256_srli_epi32::<24>(px));
                let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
                [
                    Avx2(_mm256_and_ps(_mm256_div_ps(r, a), some)),
                    Avx2(_mm256_and_ps(_mm256_div_ps(g, a), some)),
                    Avx2(_mm256_and_ps(_mm256_div_ps(b, a), some)),
                    Avx2(a),
                ]
            }
        }
        #[inline(always)]
        fn to_bytes([r, g, b, a]: [Self; 4], src: &[[u8; 4]; 8], out: &mut [[u8; 4]; 8]) {
            unsafe {
                let src = _mm256_loadu_si256(src.as_ptr().cast());
                let px = _mm256_and_si256(src, _mm256_set1_epi32(0xff00_0000u32 as i32));
                let px = _mm256_or_si256(px, level(b, a));
                let px = _mm256_or_si256(px, _mm256_slli_epi32::<8>(level(g, a)));
                let px = _mm256_or_si256(px, _mm256_slli_epi32::<16>(level(r, a)));
                _mm256_storeu_si256(out.as_mut_ptr().cast(), px);
            }
        }
    }
}

/// A pixel format to read and write. `clean` means straight RGBA, colours
/// finite and alpha in 0..=1.
pub trait Pixel: Copy + Send + Sync {
    fn clean(self) -> [f32; 4];
    /// Eight clean pixels.
    fn read<V: Vector>(px: &[Self; 8]) -> [V; 4];
    /// Eight clean pixels; `src` are the ones their alpha comes from.
    fn write<V: Vector>(rgba: [V; 4], src: &[Self; 8], out: &mut [Self; 8]);
    /// What reading and writing makes of the pixel.
    fn copied(self) -> Self;
    /// The same with a flare of 0 added in between: -0 becomes 0.
    fn unlit(self) -> Self;
}

/// Straight RGBA.
impl Pixel for [f32; 4] {
    #[inline(always)]
    fn clean(self) -> [f32; 4] {
        [
            finite_or_zero(self[0]),
            finite_or_zero(self[1]),
            finite_or_zero(self[2]),
            sanitize(self[3], 0.0, 1.0, 0.0),
        ]
    }
    #[inline(always)]
    fn read<V: Vector>(px: &[Self; 8]) -> [V; 4] {
        let mut v = [ZERO; 4];
        for i in 0..8 {
            let p = px[i].clean();
            for c in 0..4 {
                v[c].0[i] = p[c];
            }
        }
        [
            V::load(&v[0]),
            V::load(&v[1]),
            V::load(&v[2]),
            V::load(&v[3]),
        ]
    }
    #[inline(always)]
    fn write<V: Vector>(rgba: [V; 4], _: &[Self; 8], out: &mut [Self; 8]) {
        let mut v = [ZERO; 4];
        for c in 0..4 {
            rgba[c].store(&mut v[c]);
        }
        for i in 0..8 {
            out[i] = [v[0].0[i], v[1].0[i], v[2].0[i], v[3].0[i]];
        }
    }
    #[inline(always)]
    fn copied(self) -> Self {
        self.clean()
    }
    #[inline(always)]
    fn unlit(self) -> Self {
        let [r, g, b, a] = self.clean();
        [r + 0.0, g + 0.0, b + 0.0, a]
    }
}

/// Premultiplied BGRA8, converted as `ae_plugin_kit::host_pixels` does.
impl Pixel for [u8; 4] {
    #[inline(always)]
    fn clean(self) -> [f32; 4] {
        from_bgra8(self)
    }
    #[inline(always)]
    fn read<V: Vector>(px: &[Self; 8]) -> [V; 4] {
        V::from_bytes(px)
    }
    #[inline(always)]
    fn write<V: Vector>(rgba: [V; 4], src: &[Self; 8], out: &mut [Self; 8]) {
        V::to_bytes(rgba, src, out)
    }
    /// Every byte survives, except the hidden colour of transparent pixels.
    #[inline(always)]
    fn copied(self) -> Self {
        let p = u32::from_le_bytes(self);
        (if p >> 24 == 0 { 0 } else { p }).to_le_bytes()
    }
    #[inline(always)]
    fn unlit(self) -> Self {
        self.copied()
    }
}

/// A source frame; `stride` counts pixels.
#[derive(Clone, Copy)]
pub struct Frame<'a, P> {
    pub data: &'a [P],
    pub stride: usize,
    pub w: usize,
    pub h: usize,
}

impl<'a> From<&'a Image> for Frame<'a, [f32; 4]> {
    fn from(img: &'a Image) -> Self {
        Frame {
            data: &img.pixels,
            stride: img.width,
            w: img.width,
            h: img.height,
        }
    }
}

impl<'a, P> Frame<'a, P> {
    #[inline(always)]
    pub fn row(&self, y: usize) -> &'a [P] {
        &self.data[y * self.stride..][..self.w]
    }
}

/// The pixels `x..x + 8` of a row, the last one repeated.
#[inline(always)]
pub fn eight<P: Copy>(row: &[P], x: usize) -> [P; 8] {
    if x + 8 <= row.len() {
        // SAFETY: inside the row.
        return unsafe { row.as_ptr().add(x).cast::<[P; 8]>().read() };
    }
    std::array::from_fn(|i| row[(x + i).min(row.len() - 1)])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the copied rows of BGRA8 frames rely on.
    #[test]
    fn bytes_survive_the_way_through_f32() {
        for c in 0..=255u8 {
            for a in 0..=255u8 {
                let p = [c, c ^ 85, 255 - c, a];
                assert_eq!(to_bgra8(from_bgra8(p)), p.copied());
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn registers_equal_plain_arrays() {
        #[target_feature(enable = "avx2")]
        fn compare() {
            fn bits<V: Vector>(v: V) -> [u32; 8] {
                let mut out = ZERO;
                v.store(&mut out);
                out.0
                    .map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() })
            }
            fn all<V: Vector>(v: &[Lane; 8]) -> Vec<[u32; 8]> {
                let m = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| V::load(&v[i]));
                let (a, b) = (m[0], m[1]);
                let mut r = vec![a.add(b), a.sub(b), a.mul(b), a.div(b), a.sqrt()];
                r.extend([a.above_zero(), a.clamp01(), a.where_positive(b)]);
                r.extend(V::transpose(m));
                r.extend(a.interleave(b));
                r.extend(V::every_fourth([m[0], m[1], m[2], m[3]]).map(V::in_order));
                r.push(V::gather(flat(v), &[63, 0, 7, 12, 8, 40, 1, 2]));
                r.push(V::load_at(flat(v), 13));
                r.into_iter().map(bits).collect()
            }
            let odd = [
                f32::NAN,
                f32::INFINITY,
                -f32::INFINITY,
                -0.0,
                0.0,
                1e-40,
                -3.0,
                1.0,
            ];
            let mut m = [ZERO; 8];
            for i in 0..64 {
                m[i / 8].0[i % 8] = (i * 37 % 64) as f32 / 40.0 - 0.4;
            }
            assert_eq!(all::<Avx2>(&m), all::<Lane>(&m));
            for shift in 0..8 {
                m[0] = Lane(odd);
                m[1] = each(|i| odd[(i + shift) % 8]);
                assert_eq!(all::<Avx2>(&m), all::<Lane>(&m));
            }
            for a in 0..=255u8 {
                for c in (0..=255u8).step_by(8) {
                    let px: [[u8; 4]; 8] = std::array::from_fn(|i| {
                        let c = c + i as u8;
                        [c, c ^ 85, 255 - c, if i % 3 == 0 { a } else { a / 2 }]
                    });
                    let (v, p) = (Avx2::from_bytes(&px), Lane::from_bytes(&px));
                    assert_eq!(v.map(bits), p.map(bits));
                    for f in [1.0, 0.7, -1.0, 1.9, f32::NAN, f32::INFINITY] {
                        let (mut x, mut y) = ([[0; 4]; 8], [[0; 4]; 8]);
                        let k = Avx2::splat(f);
                        let q = [v[0].mul(k), v[1].mul(k), v[2].mul(k), v[3]];
                        Avx2::to_bytes(q, &px, &mut x);
                        let k = Lane::splat(f);
                        let q = [p[0].mul(k), p[1].mul(k), p[2].mul(k), p[3]];
                        Lane::to_bytes(q, &px, &mut y);
                        assert_eq!(x, y, "{px:?} {f}");
                    }
                }
            }
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            unsafe { compare() }
        }
    }
}
