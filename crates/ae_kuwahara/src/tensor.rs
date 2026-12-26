//! The structure tensor of an image and the edge direction it gives: Sobel
//! gradients (edge pixels repeated), box-smoothed twice, row by row with
//! [`Smooth`] and [`Lane`]s.
//!
//! Designed in `blood/effects/05_channel_kuwahara/tensor.blood`.

use crate::lane::{run, Kernel, Lane};
use crate::sector::{Orientation, ANISOTROPY_LEVELS, DIRECTIONS};
use crate::squares::{Pieces, Rows, Smooth};
use ae_plugin_kit::parallel::new_rows;

/// Whose orientation is computed.
pub struct Field<'a, R> {
    pub width: usize,
    pub height: usize,
    /// The part of the image to compute: x, y, width, height.
    pub region: [usize; 4],
    /// The channels (premultiplied R, G, B, say), at most 13.
    pub rows: &'a R,
    /// Of the two box means, in pixels.
    pub radius: usize,
    pub workers: usize,
}

/// The tensor's three planes (and an empty one) of every pixel.
struct Tensors<'a, R> {
    rows: &'a R,
    width: usize,
    height: usize,
}

impl<R: Rows> Rows for Tensors<'_, R> {
    fn planes(&self) -> usize {
        3
    }

    fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize) {
        if n == 0 {
            return;
        }
        let planes = self.rows.planes();
        // Columns x - 1 ..= x + n of the rows above, here and below.
        let (first, end) = (x.saturating_sub(1), (x + n + 1).min(self.width));
        let left = first + 1 - x;
        let len = n + 2 + SLACK;
        std::thread_local! {
            static ROWS: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        ROWS.with_borrow_mut(|buffer| {
            buffer.resize(3 * planes * len, 0.0);
            for (j, rows) in buffer.chunks_exact_mut(planes * len).enumerate() {
                let y = (y + j).saturating_sub(1).min(self.height - 1);
                self.rows.row(y, first, end - first, &mut rows[left..], len);
                for row in rows.chunks_exact_mut(len) {
                    if left == 1 {
                        row[0] = row[1];
                    }
                    if end - first + left < n + 2 {
                        row[n + 1] = row[n];
                    }
                }
            }
            run(Gradients {
                rows: buffer,
                len,
                planes,
                n,
                out,
                stride,
            });
        });
    }
}

const SLACK: usize = 4;

/// Products of the Sobel gradients, summed over the planes.
struct Gradients<'a> {
    /// Three rows of planes of `len` values, from the column before the first.
    rows: &'a [f64],
    len: usize,
    planes: usize,
    n: usize,
    out: &'a mut [f64],
    stride: usize,
}
impl Kernel for Gradients<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let Self { len, planes, n, .. } = self;
        assert!(self.rows.len() >= 3 * planes * len && n + 2 + SLACK <= len);
        assert!(self.out.len() >= 2 * self.stride + n);
        let (two, quarter) = (L::splat(2.0), L::splat(0.25));
        for i in (0..n).step_by(4) {
            let mut sums = [L::splat(0.0); 3];
            for p in 0..planes {
                // SAFETY: i + 2 + 4 <= n + 5 <= len, inside each row.
                macro_rules! at {
                    ($x:literal, $y:literal) => {
                        unsafe { L::load(self.rows.as_ptr().add(($y * planes + p) * len + i + $x)) }
                    };
                }
                let (a, b, c) = (at!(0, 0), at!(1, 0), at!(2, 0));
                let (d, e) = (at!(0, 1), at!(2, 1));
                let (f, g, h) = (at!(0, 2), at!(1, 2), at!(2, 2));
                let gx = (c + two * e + h) - (a + two * d + f);
                let gy = (f + two * g + h) - (a + two * b + c);
                let (gx, gy) = (gx * quarter, gy * quarter);
                sums[0] = sums[0] + gx * gx;
                sums[1] = sums[1] + gx * gy;
                sums[2] = sums[2] + gy * gy;
            }
            for (sum, out) in sums.iter().zip(self.out.chunks_mut(self.stride)) {
                put(*sum, &mut out[i..], n - i);
            }
        }
    }
}

/// Stores the first `n` values.
#[inline(always)]
fn put<L: Lane>(v: L, out: &mut [f64], n: usize) {
    if n >= 4 {
        let out = &mut out[..4];
        // SAFETY: four values.
        unsafe { v.store(out.as_mut_ptr()) };
    } else {
        let mut all = [0.0; 4];
        // SAFETY: four values.
        unsafe { v.store(all.as_mut_ptr()) };
        out[..n].copy_from_slice(&all[..n]);
    }
}

/// Rows stored as three planes.
struct Stored<'a> {
    data: &'a [f64],
    width: usize,
}
impl Rows for Stored<'_> {
    fn planes(&self) -> usize {
        3
    }
    fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize) {
        for p in 0..3 {
            out[p * stride..][..n].copy_from_slice(&self.data[(3 * y + p) * self.width + x..][..n]);
        }
    }
}

/// [`Orientation::from_tensor`] of rows of e, f, g, `stride` apart: calls
/// `put` with c, s and the anisotropy of four pixels at a time.
struct Directions<'a, T, F> {
    tensor: &'a [f64],
    stride: usize,
    out: &'a mut [T],
    turn: F,
}

/// What four orientations are turned into.
trait Turn<T> {
    fn turn<L: Lane>(&self, c: L, s: L, anisotropy: L, out: &mut [T]);
}

impl<T, F: Turn<T>> Kernel for Directions<'_, T, F> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let n = self.out.len().next_multiple_of(4);
        assert!(self.tensor.len() >= 2 * self.stride + n);
        let (zero, one, half) = (L::splat(0.0), L::splat(1.0), L::splat(0.5));
        for (i, out) in self.out.chunks_mut(4).enumerate() {
            // SAFETY: checked above.
            let [e, f, g]: [L; 3] = unsafe {
                let p = self.tensor.as_ptr().add(4 * i);
                [
                    L::load(p),
                    L::load(p.add(self.stride)),
                    L::load(p.add(2 * self.stride)),
                ]
            };
            let d = ((e - g) * (e - g) + L::splat(4.0) * f * f).sqrt();
            let l1 = half * (e + g + d);
            let l2 = half * (e + g - d);
            let (tx, ty) = (l1 - e, f * L::splat(-1.0));
            let len = (tx * tx + ty * ty).sqrt();
            let long = len.gt(zero);
            let across = e.gt(g);
            let c = (tx / len).or(long, zero.or(across, one));
            let s = (ty / len).or(long, one.or(across, zero));
            let sum = l1 + l2;
            let a = (l1 - l2) / sum;
            let a = zero.or(zero.gt(a), one.or(a.gt(one), a));
            let a = a.only(sum.gt(zero));
            // Infinite and undefined numbers (0 times them is not 0) give no
            // direction.
            let finite = one.gt(c * zero + s * zero + a * zero);
            let (c, s, a) = (c.or(finite, one), s.only(finite), a.only(finite));
            self.turn.turn(c, s, a, out);
        }
    }
}

struct AsOrientation;
impl Turn<Orientation> for AsOrientation {
    #[inline(always)]
    fn turn<L: Lane>(&self, c: L, s: L, anisotropy: L, out: &mut [Orientation]) {
        let mut v = [[0.0f64; 4]; 3];
        for (v, l) in v.iter_mut().zip([c, s, anisotropy]) {
            // SAFETY: four values.
            unsafe { l.store(v.as_mut_ptr()) };
        }
        for (i, o) in out.iter_mut().enumerate() {
            *o = Orientation {
                c: v[0][i],
                s: v[1][i],
                anisotropy: v[2][i],
            };
        }
    }
}

/// The number of the kernel of [`crate::sector::OrientedKernels`].
struct AsBin;
impl Turn<u16> for AsBin {
    #[inline(always)]
    fn turn<L: Lane>(&self, c: L, s: L, anisotropy: L, out: &mut [u16]) {
        use std::f64::consts::{FRAC_PI_2, PI};
        let (zero, one, pi) = (L::splat(0.0), L::splat(1.0), L::splat(PI));
        // Values from 0 on, rounded half up.
        let round = |v: L| (v + L::splat(0.499_999_999_999_999_94)).floor();
        // `half_turn`: atan2(s, c) in the upper half plane.
        let flip = L::splat(-1.0);
        let below = zero.gt(s);
        // s = 0 and c < 0 is the direction of c > 0.
        let flat = one.only(s.gt(zero)).or(below, one);
        let back = zero.gt(c).only(one.gt(flat));
        let turned = below.any_of(back);
        let (c, s) = ((c * flip).or(turned, c), (s * flip).or(turned, s));
        let behind = zero.gt(c);
        let ac = (c * flip).or(behind, c);
        let steep = s.gt(ac);
        let (num, den) = (ac.or(steep, s), s.or(steep, ac));
        let t = num / den;
        let t2 = t * t;
        let k = |v: f64| L::splat(v);
        let a = t
            * (k(0.999_866_0)
                + t2 * (k(-0.330_299_5)
                    + t2 * (k(0.180_141_0) + t2 * (k(-0.085_133_0) + t2 * k(0.020_835_1)))));
        let a = (k(FRAC_PI_2) - a).or(steep, a);
        let a = (pi - a).or(behind, a);
        let turn = (a / pi).max(zero).min(one).only(den.gt(zero));
        let d = round(turn * k(DIRECTIONS as f64));
        let l = round(anisotropy * k((ANISOTROPY_LEVELS - 1) as f64));
        let (mut ds, mut ls) = ([0.0f64; 4], [0.0f64; 4]);
        // SAFETY: four values each.
        unsafe {
            d.store(ds.as_mut_ptr());
            l.store(ls.as_mut_ptr());
        }
        for (i, o) in out.iter_mut().enumerate() {
            let d = ds[i] as u32 % DIRECTIONS as u32;
            *o = (d * ANISOTROPY_LEVELS as u32 + ls[i] as u32) as u16;
        }
    }
}

impl<R: Rows> Field<'_, R> {
    /// The orientation of every pixel of the region.
    pub fn orientations(&self) -> Vec<Orientation> {
        self.compute(&AsOrientation)
    }

    /// The bin of every pixel of the region, see
    /// [`crate::sector::OrientedKernels::shape`].
    pub fn bins(&self) -> Vec<u16> {
        self.compute(&AsBin)
    }

    fn compute<T: Copy + Send>(&self, turn: &(impl Turn<T> + Sync)) -> Vec<T> {
        let [rx, ry, rw, rh] = self.region;
        let (w, h, r) = (self.width, self.height, self.radius);
        if w == 0 || h == 0 || rw == 0 || rh == 0 {
            return Vec::new();
        }
        // The first means, for the sums of the second from the image's edge.
        let bottom = (ry + rh + r).min(h);
        let right = (rx + rw + r).min(w);
        let tensors = Tensors {
            rows: self.rows,
            width: w,
            height: h,
        };
        let smooth = Smooth {
            width: w,
            height: h,
            region: [0, 0, right, bottom],
            rows: &tensors,
            radius: (r, r),
            workers: self.workers,
        };
        // SAFETY: `run` writes every element.
        let first = unsafe {
            whole(3 * bottom * right, |out| {
                let out = Pieces::new(out, [0, 0, right, 3 * bottom]);
                smooth.run(|y, x, n, means, stride| {
                    for (p, means) in means.chunks_exact(stride).enumerate() {
                        // SAFETY: every piece is another part of the image.
                        let out = out.piece(3 * y + p, x, n);
                        out.copy_from_slice(&means[..n]);
                    }
                });
            })
        };
        let stored = Stored {
            data: &first,
            width: right,
        };
        // The image ends where the means were left out: no box reaches there.
        let second = Smooth {
            width: w,
            height: h,
            region: self.region,
            rows: &stored,
            radius: (r, r),
            workers: self.workers,
        };
        // SAFETY: `run` writes every element.
        unsafe {
            whole(rw * rh, |out| {
                let out = Pieces::new(out, self.region);
                second.run(|y, x, n, tensor, stride| {
                    run(Directions {
                        tensor,
                        stride,
                        // SAFETY: every piece is another part of the region.
                        out: out.piece(y, x, n),
                        turn: Ref(turn),
                    });
                });
            })
        }
    }
}

struct Ref<'a, F>(&'a F);
impl<T, F: Turn<T>> Turn<T> for Ref<'_, F> {
    #[inline(always)]
    fn turn<L: Lane>(&self, c: L, s: L, anisotropy: L, out: &mut [T]) {
        self.0.turn(c, s, anisotropy, out)
    }
}

/// `len` values that `f` writes, without clearing them first.
/// # Safety
/// `f` must write all of them and read none, and `T` must be valid for any
/// bits.
pub unsafe fn whole<T: Copy + Send>(len: usize, f: impl Fn(&mut [T]) + Sync) -> Vec<T> {
    // SAFETY: the caller's.
    unsafe { new_rows(len, len.max(1), 1, 1, |_, out| f(out)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kuwahara::Sat;
    use crate::sector::OrientedKernels;

    struct Planes<'a>(&'a [[f64; 3]], usize);
    impl Rows for Planes<'_> {
        fn planes(&self) -> usize {
            3
        }
        fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize) {
            for (i, v) in self.0[y * self.1 + x..][..n].iter().enumerate() {
                for (p, v) in v.iter().enumerate() {
                    out[p * stride + i] = *v;
                }
            }
        }
    }

    /// Pixel by pixel from whole summed-area tables.
    fn reference(w: usize, h: usize, r: usize, data: &[[f64; 3]]) -> Vec<Orientation> {
        let at = |x: isize, y: isize| {
            data[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize]
        };
        let tensor = |i: usize| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            let mut t = [0.0f64; 3];
            for c in 0..3 {
                let p = |dx: isize, dy: isize| at(x + dx, y + dy)[c];
                let gx =
                    (p(1, -1) + 2.0 * p(1, 0) + p(1, 1)) - (p(-1, -1) + 2.0 * p(-1, 0) + p(-1, 1));
                let gy =
                    (p(-1, 1) + 2.0 * p(0, 1) + p(1, 1)) - (p(-1, -1) + 2.0 * p(0, -1) + p(1, -1));
                let (gx, gy) = (gx * 0.25, gy * 0.25);
                t[0] += gx * gx;
                t[1] += gx * gy;
                t[2] += gy * gy;
            }
            t
        };
        let mean = |sat: &Sat<3>, i: usize| {
            let (x, y, r) = ((i % w) as isize, (i / w) as isize, r as isize);
            let (s, n) = sat.sum(x - r, y - r, x + r, y + r);
            s.map(|v| v / n)
        };
        let first = Sat::<3>::build(w, h, tensor);
        let second = Sat::<3>::build(w, h, |i| mean(&first, i));
        (0..w * h)
            .map(|i| {
                let t = mean(&second, i);
                Orientation::from_tensor(t[0], t[1], t[2])
            })
            .collect()
    }

    #[test]
    fn same_bits_as_the_summed_area_tables() {
        for (w, h) in [(1, 1), (7, 5), (3, 60), (613, 37)] {
            let mut seed = 5u64;
            let mut next = |i: usize| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = (seed >> 40) as f64 / (1u64 << 24) as f64;
                // Flat areas, exact edges and noise.
                match (i / 40) % 4 {
                    0 => 0.5,
                    1 => f64::from(u8::from(i % 20 > 10)),
                    2 => (i / w) as f64,
                    _ => noise,
                }
            };
            let data: Vec<[f64; 3]> = (0..w * h).map(|i| [next(i), next(i), next(i)]).collect();
            let full = reference(w, h, 2, &data);
            for region in [[0, 0, w, h], [w / 3, h / 4, w - w / 3, h.div_ceil(2)]] {
                let field = Field {
                    width: w,
                    height: h,
                    region,
                    rows: &Planes(&data, w),
                    radius: 2,
                    workers: 3,
                };
                let kernels = OrientedKernels::new(5.0, (1.0, 1.0));
                let bits = |o: &Orientation| [o.c, o.s, o.anisotropy].map(f64::to_bits);
                let (got, bins) = (field.orientations(), field.bins());
                for (i, (o, b)) in got.iter().zip(&bins).enumerate() {
                    let at = (region[1] + i / region[2]) * w + region[0] + i % region[2];
                    assert_eq!(bits(o), bits(&full[at]), "{w}x{h} {i} {o:?} {:?}", full[at]);
                    assert_eq!(usize::from(*b), kernels.bin(*o), "{o:?}");
                }
            }
        }
    }
}
