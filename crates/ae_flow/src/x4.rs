//! Four streamlines at once (AVX2): the arithmetic of [`TangentField::direction`]
//! and [`crate::bilinear`], bit for bit, on four positions. Designed in
//! blood/effects/12_lic/lic.blood.

// Clippy takes `target_feature` for `unsafe`: AVX2 is all they ask for.
#![allow(clippy::missing_safety_doc)]

use crate::TangentField;
use std::arch::x86_64::*;
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// Positions and directions of four streamlines.
#[derive(Clone, Copy)]
pub struct Walk {
    pub x: __m256d,
    pub y: __m256d,
    pub dx: __m256d,
    pub dy: __m256d,
}

impl Walk {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn inside(&self) -> Inside {
        let half = _mm256_set1_pd(0.5);
        Inside {
            x: self.x,
            y: self.y,
            hx: _mm256_mul_pd(half, self.dx),
            hy: _mm256_mul_pd(half, self.dy),
        }
    }
}

/// The four pixels around a position.
#[derive(Clone, Copy)]
pub struct Cell {
    /// Position of the upper left one, from the first pixel of the border.
    first: __m256d,
    /// Fractions: 0 at the left (upper) pixels, 1 at the right (lower) ones.
    pub ax: __m256d,
    pub ay: __m256d,
}

/// The layout of a field and of every other table [`crate::bordered`] makes
/// for an image of its width.
#[derive(Clone, Copy)]
pub struct Grid {
    stride: f64,
}

/// Below this the squares of a mix may underflow and its direction may not
/// have length 1 within a few ulp.
const TINY: f64 = super::TINY;

/// Each lane's pixel in a table of `T`s with the size and border of a
/// [`Grid`].
#[derive(Clone, Copy)]
pub struct Pixels<T> {
    /// Byte offsets, with the exponent of the number they were read from.
    at: [u64; 4],
    of: PhantomData<T>,
}

/// The lanes of `v`, by way of memory. Volatile keeps them away from the
/// ports the arithmetic needs: four extractions cost seven operations there,
/// a store and four loads none.
#[inline]
#[target_feature(enable = "avx2")]
fn lanes(v: __m256i) -> [u64; 4] {
    let mut stored = MaybeUninit::<__m256i>::uninit();
    // SAFETY: `stored` has room for the register.
    unsafe {
        stored.as_mut_ptr().write_volatile(v);
        let p: *const u64 = stored.as_ptr().cast();
        std::array::from_fn(|k| p.add(k).read_volatile())
    }
}

impl<T> Pixels<T> {
    /// Adding this to a whole number `n` puts `n * size_of::<T>()` into the
    /// low bits.
    const MAGIC: f64 = (1u64 << 52) as f64 / size_of::<T>() as f64;

    /// `index + ahead`, both whole numbers.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(index: __m256d, ahead: f64) -> Self {
        let bits = _mm256_add_pd(index, _mm256_set1_pd(Self::MAGIC + ahead));
        Pixels {
            at: lanes(_mm256_castpd_si256(bits)),
            of: PhantomData,
        }
    }

    /// Lane `k`'s pixel in the table that starts at `base`.
    #[inline(always)]
    pub fn get(&self, base: *const T, k: usize) -> *const T {
        base.wrapping_byte_sub(Self::MAGIC.to_bits() as usize)
            .wrapping_byte_add(self.at[k] as usize)
    }
}

impl Grid {
    pub fn new(field: &TangentField) -> Self {
        Self::with_width(field.width)
    }

    pub fn with_width(width: usize) -> Self {
        Grid {
            stride: (width + 2) as f64,
        }
    }

    /// The pixels around `(x, y)`, which must be inside the image.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn cell(&self, x: __m256d, y: __m256d) -> Cell {
        let half = _mm256_set1_pd(0.5);
        let (fx, fy) = (_mm256_sub_pd(x, half), _mm256_sub_pd(y, half));
        let (x0, y0) = (_mm256_floor_pd(fx), _mm256_floor_pd(fy));
        Cell {
            first: _mm256_add_pd(_mm256_mul_pd(y0, _mm256_set1_pd(self.stride)), x0),
            ax: _mm256_sub_pd(fx, x0),
            ay: _mm256_sub_pd(fy, y0),
        }
    }

    /// The upper left pixel of each lane's cell.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn first<T>(&self, c: &Cell) -> Pixels<T> {
        Pixels::new(c.first, self.stride + 1.0)
    }

    /// The pixel each position is in: the nearest of the four.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn nearest<T>(&self, c: &Cell) -> Pixels<T> {
        let half = _mm256_set1_pd(0.5);
        let right = _mm256_cmp_pd::<_CMP_GE_OQ>(c.ax, half);
        let lower = _mm256_cmp_pd::<_CMP_GE_OQ>(c.ay, half);
        let step = _mm256_add_pd(
            _mm256_and_pd(right, _mm256_set1_pd(1.0)),
            _mm256_and_pd(lower, _mm256_set1_pd(self.stride)),
        );
        Pixels::new(_mm256_add_pd(c.first, step), self.stride + 1.0)
    }
}

impl Cell {
    /// The weights of the pixels in the order of [`crate::bilinear`].
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn weights(&self) -> [__m256d; 4] {
        let one = _mm256_set1_pd(1.0);
        let (bx, by) = (_mm256_sub_pd(one, self.ax), _mm256_sub_pd(one, self.ay));
        [
            _mm256_mul_pd(bx, by),
            _mm256_mul_pd(self.ax, by),
            _mm256_mul_pd(bx, self.ay),
            _mm256_mul_pd(self.ax, self.ay),
        ]
    }
}

/// The tangents of four pixels, `skip` bytes behind `o`.
///
/// # Safety
/// They must be inside `t`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tangents(t: *const [f64; 2], o: &Pixels<[f64; 2]>, skip: usize) -> (__m256d, __m256d) {
    let p = |k: usize| o.get(t, k).wrapping_byte_add(skip).cast::<f64>();
    let a = _mm256_insertf128_pd::<1>(
        _mm256_castpd128_pd256(_mm_loadu_pd(p(0))),
        _mm_loadu_pd(p(2)),
    );
    let b = _mm256_insertf128_pd::<1>(
        _mm256_castpd128_pd256(_mm_loadu_pd(p(1))),
        _mm_loadu_pd(p(3)),
    );
    (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b))
}

/// All ones where the dot product of `t` and the direction is negative.
#[inline]
#[target_feature(enable = "avx2")]
fn against(t: (__m256d, __m256d), w: &Walk) -> __m256d {
    let dot = _mm256_add_pd(_mm256_mul_pd(t.0, w.dx), _mm256_mul_pd(t.1, w.dy));
    _mm256_cmp_pd::<_CMP_LT_OQ>(dot, _mm256_setzero_pd())
}

/// Sets each lane's direction to [`TangentField::direction`] at its position,
/// whose cell is `c` with its first pixels at `o` and weights `k`. (The sign
/// of a zero may differ, which no later step can tell.) Returns whether every
/// new direction has length 1 within a few ulp, given that the tangents have.
///
/// # Safety
/// Every position must be inside the image of `field`.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn turn(
    field: &TangentField,
    w: &mut Walk,
    o: &Pixels<[f64; 2]>,
    k: &[__m256d; 4],
) -> bool {
    let base = field.t.as_ptr();
    let below = (field.width + 2) * 16;
    let t = [
        tangents(base, o, 0),
        tangents(base, o, 16),
        tangents(base, o, below),
        tangents(base, o, below + 16),
    ];
    // Turning a tangent and turning its weight give the same products.
    let sign = _mm256_set1_pd(-0.0);
    let turned = |i: usize| _mm256_xor_pd(k[i], _mm256_and_pd(against(t[i], w), sign));
    let k = [turned(0), turned(1), turned(2), turned(3)];
    let mix = |p: [__m256d; 4]| {
        let a = _mm256_add_pd(_mm256_mul_pd(k[0], p[0]), _mm256_mul_pd(k[1], p[1]));
        let a = _mm256_add_pd(a, _mm256_mul_pd(k[2], p[2]));
        _mm256_add_pd(a, _mm256_mul_pd(k[3], p[3]))
    };
    let u = mix([t[0].0, t[1].0, t[2].0, t[3].0]);
    let v = mix([t[0].1, t[1].1, t[2].1, t[3].1]);
    let len = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(u, u), _mm256_mul_pd(v, v)));
    if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(len, _mm256_set1_pd(TINY))) == 15 {
        w.dx = _mm256_div_pd(u, len);
        w.dy = _mm256_div_pd(v, len);
        return true;
    }
    vanished(field, w, u, v, len)
}

/// [`turn`] where a mix vanishes (almost): such a lane takes the tangent of
/// the pixel it is in. Returns `false` if a lane's length is not certain.
///
/// # Safety
/// As for [`turn`].
#[cold]
#[target_feature(enable = "avx2")]
unsafe fn vanished(
    field: &TangentField,
    w: &mut Walk,
    u: __m256d,
    v: __m256d,
    len: __m256d,
) -> bool {
    let grid = Grid::new(field);
    let near = grid.nearest(&grid.cell(w.x, w.y));
    let t = tangents(field.t.as_ptr(), &near, 0);
    let flip = _mm256_and_pd(against(t, w), _mm256_set1_pd(-0.0));
    let some = _mm256_cmp_pd::<_CMP_GT_OQ>(len, _mm256_setzero_pd());
    let sure = _mm256_cmp_pd::<_CMP_GT_OQ>(len, _mm256_set1_pd(TINY));
    let pick = |p: __m256d, t: __m256d| {
        _mm256_blendv_pd(_mm256_xor_pd(t, flip), _mm256_div_pd(p, len), some)
    };
    w.dx = pick(u, t.0);
    w.dy = pick(v, t.1);
    _mm256_movemask_pd(sure) == _mm256_movemask_pd(some)
}

/// Four streamlines that stay at least 1 pixel away from the edges of a
/// field that [`TangentField::is_unit`]. The same positions and directions as
/// with [`Walk`], from fewer operations.
#[derive(Clone, Copy)]
pub struct Inside {
    pub x: __m256d,
    pub y: __m256d,
    /// Half the direction, i.e. the next step (halving is exact here: the
    /// directions of such a field have no tiny parts).
    pub hx: __m256d,
    pub hy: __m256d,
}

/// The four pixels around each position of an [`Inside`].
#[derive(Clone, Copy)]
pub struct Corners {
    /// `WHOLE`'s bits plus the index of the upper left one in a bordered
    /// table.
    first: __m256i,
    /// Position relative to the middle of the four, within -0.5 ..= 0.5.
    rx: __m256d,
    ry: __m256d,
}

/// Adding this rounds a number to a whole one and puts it into the low bits.
const WHOLE: f64 = (3u64 << 51) as f64;

impl Inside {
    /// One [`crate::STEP`] along the direction.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn advance(&mut self) {
        self.x = _mm256_add_pd(self.x, self.hx);
        self.y = _mm256_add_pd(self.y, self.hy);
    }

    /// The other way.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn reversed(&self) -> Self {
        let sign = _mm256_set1_pd(-0.0);
        Self {
            hx: _mm256_xor_pd(self.hx, sign),
            hy: _mm256_xor_pd(self.hy, sign),
            ..*self
        }
    }

    /// The pixels around the positions in the tables of a field `width`
    /// pixels wide. On a pixel's centre, which has the weight 1, either
    /// neighbour (weight 0) may be the other one: that changes no sum.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn corners(&self, width: usize) -> Corners {
        let whole = _mm256_set1_pd(WHOLE);
        let (nx, ny) = (_mm256_add_pd(self.x, whole), _mm256_add_pd(self.y, whole));
        // 32 bits of the row are enough: the upper halves are multiplied
        // away. The border moves the index by one row and one pixel.
        let row = _mm256_mul_epu32(
            _mm256_castpd_si256(ny),
            _mm256_set1_epi64x((width + 2) as i64),
        );
        Corners {
            first: _mm256_add_epi64(row, _mm256_castpd_si256(nx)),
            rx: _mm256_sub_pd(self.x, _mm256_sub_pd(nx, whole)),
            ry: _mm256_sub_pd(self.y, _mm256_sub_pd(ny, whole)),
        }
    }

    /// Mixes the tangents around each position with `k`, the weights of its
    /// corners, and turns the direction there: [`TangentField::direction`].
    /// Returns the length of the mix; if it is not above [`TINY`], neither
    /// the direction nor its length can be relied on.
    ///
    /// # Safety
    /// `at` must be the [`Corners::first`] in `field` of positions inside its
    /// image.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn turn(&mut self, field: &TangentField, at: &First, k: &[__m256d; 4]) -> __m256d {
        let base = field.t.as_ptr();
        let stride = 2 * (field.width + 2);
        let corner = |skip: usize| {
            let p = |k: usize| _mm_loadu_pd(at.get(base, k).cast::<f64>().wrapping_add(skip));
            let a = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(p(0)), p(2));
            let b = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(p(1)), p(3));
            (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b))
        };
        let t = [corner(0), corner(2), corner(stride), corner(stride + 2)];
        let turned = |i: usize| {
            let dot = _mm256_add_pd(
                _mm256_mul_pd(t[i].0, self.hx),
                _mm256_mul_pd(t[i].1, self.hy),
            );
            // Its sign, unless it is -0. (Not a comparison of floats, which
            // needs one of the two ports all the sums and products need.)
            let bits = _mm256_castpd_si256(dot);
            let some = _mm256_cmpgt_epi64(bits, _mm256_set1_epi64x(i64::MIN));
            let sign = _mm256_and_si256(_mm256_and_si256(bits, some), _mm256_set1_epi64x(i64::MIN));
            _mm256_xor_pd(k[i], _mm256_castsi256_pd(sign))
        };
        let k = [turned(0), turned(1), turned(2), turned(3)];
        let mix = |p: [__m256d; 4]| {
            let a = _mm256_add_pd(_mm256_mul_pd(k[0], p[0]), _mm256_mul_pd(k[1], p[1]));
            let a = _mm256_add_pd(a, _mm256_mul_pd(k[2], p[2]));
            _mm256_add_pd(a, _mm256_mul_pd(k[3], p[3]))
        };
        let u = mix([t[0].0, t[1].0, t[2].0, t[3].0]);
        let v = mix([t[0].1, t[1].1, t[2].1, t[3].1]);
        let len = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(u, u), _mm256_mul_pd(v, v)));
        let twice = _mm256_add_pd(len, len);
        self.hx = _mm256_div_pd(u, twice);
        self.hy = _mm256_div_pd(v, twice);
        len
    }
}

/// Which of the lengths [`Inside::turn`] returned for some walks are fine:
/// one bit per lane, all set if every one is.
#[inline]
#[target_feature(enable = "avx2")]
pub fn sure<const N: usize>(len: &[__m256d; N]) -> bool {
    // Lengths are positive, so their bits compare like the numbers.
    let tiny = _mm256_set1_epi64x(TINY.to_bits() as i64);
    let ok = len.iter().fold(_mm256_set1_epi64x(-1), |ok, l| {
        _mm256_and_si256(ok, _mm256_cmpgt_epi64(_mm256_castpd_si256(*l), tiny))
    });
    _mm256_movemask_pd(_mm256_castsi256_pd(ok)) == 15
}

impl Corners {
    /// The weights of the pixels in the order of [`crate::bilinear`].
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn weights(&self) -> [__m256d; 4] {
        // All exact: positions beyond 1 are multiples of 2^-52.
        let half = _mm256_set1_pd(0.5);
        let (ax, ay) = (_mm256_add_pd(half, self.rx), _mm256_add_pd(half, self.ry));
        let (bx, by) = (_mm256_sub_pd(half, self.rx), _mm256_sub_pd(half, self.ry));
        [
            _mm256_mul_pd(bx, by),
            _mm256_mul_pd(ax, by),
            _mm256_mul_pd(bx, ay),
            _mm256_mul_pd(ax, ay),
        ]
    }

    /// The upper left pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn first(&self) -> First {
        First(lanes(_mm256_add_epi64(self.first, self.first)))
    }

    /// The pixels the positions are in, in a table like that. `width` is that
    /// of the field.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn nearest<T>(&self, base: *const T, width: usize) -> [*const T; 4] {
        // Down and right unless the position is above or left of the middle.
        let zero = _mm256_setzero_si256();
        let left = _mm256_cmpgt_epi64(zero, _mm256_castpd_si256(self.rx));
        let above = _mm256_cmpgt_epi64(zero, _mm256_castpd_si256(self.ry));
        let stride = _mm256_set1_epi64x((width + 2) as i64);
        let up = _mm256_and_si256(above, stride);
        let i = _mm256_sub_epi64(_mm256_add_epi64(self.first, left), up);
        lanes(i).map(|i| at(base, i).wrapping_add(width + 3))
    }
}

/// Upper left pixels of [`Corners`]: twice their numbers in a bordered table
/// (an address has no factor beyond 8).
#[derive(Clone, Copy)]
pub struct First([u64; 4]);

impl First {
    /// That of lane `k` in the table of 16-byte pixels that starts at `base`.
    #[inline(always)]
    pub fn get<T>(&self, base: *const T, k: usize) -> *const T {
        const { assert!(size_of::<T>() == 16) }
        let half = base.cast::<[u8; 8]>();
        half.wrapping_sub((WHOLE.to_bits() as usize).wrapping_mul(2))
            .wrapping_add(self.0[k] as usize)
            .cast()
    }
}

/// Element `i - WHOLE.to_bits()` of the table at `base`.
#[inline(always)]
fn at<T>(base: *const T, i: u64) -> *const T {
    base.wrapping_sub(WHOLE.to_bits() as usize)
        .wrapping_add(i as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_directions_match_the_scalar_ones() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let (w, h) = (13, 7);
        let mut s = 1u64;
        let mut unit = || (xorshift(&mut s) >> 11) as f64 / (1u64 << 53) as f64;
        // Axis-aligned tangents of both signs too: exact cancellations.
        let t: Vec<[f64; 2]> = (0..w * h)
            .map(|i| match i % 5 {
                0 => [1.0, 0.0],
                1 => [-1.0, 0.0],
                2 => [0.0, -1.0],
                _ => {
                    let (a, b) = (unit() - 0.5, unit() - 0.5);
                    let l = (a * a + b * b).sqrt();
                    [a / l, b / l]
                }
            })
            .collect();
        let f = TangentField::from_vectors(w, h, t);
        let grid = Grid::new(&f);
        for i in 0..2000 {
            let half = i % 2 == 0;
            let mut pos = |n: usize| {
                let p = unit() * n as f64;
                if half {
                    (p * 2.0).floor() / 2.0
                } else {
                    p
                }
            };
            let x: [f64; 4] = std::array::from_fn(|_| pos(w));
            let y: [f64; 4] = std::array::from_fn(|_| pos(h));
            let d = f.get(i % (w * h));
            let got = unsafe { directions(&f, &grid, &x, &y, d) };
            for k in 0..4 {
                let n = f.index(x[k], y[k]).unwrap();
                let e = f.direction(x[k], y[k], n, d);
                assert_eq!(got.0[k] + 0.0, e[0] + 0.0);
                assert_eq!(got.1[k] + 0.0, e[1] + 0.0);
                let first = (n / w + 1) * (w + 2) + n % w + 1;
                assert_eq!(got.2[k] as usize, first * 16);
            }
        }
    }

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[target_feature(enable = "avx2")]
    unsafe fn directions(
        f: &TangentField,
        grid: &Grid,
        x: &[f64; 4],
        y: &[f64; 4],
        d: [f64; 2],
    ) -> ([f64; 4], [f64; 4], [u64; 4]) {
        let mut w = Walk {
            x: _mm256_loadu_pd(x.as_ptr()),
            y: _mm256_loadu_pd(y.as_ptr()),
            dx: _mm256_set1_pd(d[0]),
            dy: _mm256_set1_pd(d[1]),
        };
        let c = grid.cell(w.x, w.y);
        turn(f, &mut w, &grid.first(&c), &c.weights());
        let at = grid.nearest::<[f64; 2]>(&c).at;
        let mut out = (
            [0.0; 4],
            [0.0; 4],
            at.map(|a| a - Pixels::<[f64; 2]>::MAGIC.to_bits()),
        );
        _mm256_storeu_pd(out.0.as_mut_ptr(), w.dx);
        _mm256_storeu_pd(out.1.as_mut_ptr(), w.dy);
        out
    }
}
