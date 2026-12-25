//! Square Kuwahara windows with another size for every pixel.
//!
//! The results have the bits of [`crate::kuwahara::quadrants`] over a
//! [`crate::kuwahara::Sat`], mixed by [`crate::kuwahara::interpolate_size2`],
//! but only the newest rows of the table are kept, strip by strip, and the
//! four quadrants of a pixel are computed at once.
//!
//! Designed in `blood/effects/04_color_kuwahara/varied.blood`.

use crate::kuwahara::EPS;
use crate::lane::{powi, run, transpose, Kernel, Lane};
use crate::squares::{Rows, Strips, SLACK};
use ae_plugin_kit::parallel::par_map;

pub struct Varied<'a, R> {
    pub width: usize,
    pub height: usize,
    /// The part of the image to compute: x, y, width, height.
    pub region: [usize; 4],
    /// Three planes to average, the value whose variance counts, its square
    /// (plus that of alpha), and alpha unless it is 1 everywhere.
    pub rows: &'a R,
    /// The size of every pixel of the region, finite.
    pub sizes: &'a [f32],
    /// Pixels per unit of size, across and down.
    pub stretch: (f64, f64),
    pub sharpness: u32,
    pub workers: usize,
}

/// Values per pixel of the table.
const CELL: usize = 6;

/// A row of the table: running sums plus the row above.
struct Grow<'a> {
    /// Eight planes of `stride` values.
    values: &'a [f64],
    stride: usize,
    acc: &'a [f64],
    above: &'a [f64],
    cur: &'a mut [f64],
    /// Number of pixels, a multiple of four.
    n: usize,
}
impl Kernel for Grow<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let Self { stride, n, .. } = self;
        assert!(n.is_multiple_of(4) && n <= stride);
        assert!(self.values.len() >= 8 * stride && self.acc.len() >= 8);
        let len = CELL * (n + 1) + 2;
        assert!(self.above.len() >= len && self.cur.len() >= len);
        // SAFETY: inside the slices, see above. The last two values of the
        // second lane fall into the next pixel and are written again.
        unsafe {
            let (above, cur) = (self.above.as_ptr(), self.cur.as_mut_ptr());
            let mut a = L::load(self.acc.as_ptr());
            let mut b = L::load(self.acc.as_ptr().add(4));
            (L::load(above) + a).store(cur);
            (L::load(above.add(4)) + b).store(cur.add(4));
            for i in (0..n).step_by(4) {
                let at = |p: usize| L::load(self.values.as_ptr().add(p * stride + i));
                let first = transpose([at(0), at(1), at(2), at(3)]);
                let second = transpose([at(4), at(5), at(6), at(7)]);
                for k in 0..4 {
                    a = a + first[k];
                    b = b + second[k];
                    let to = CELL * (i + k + 1);
                    (L::load(above.add(to)) + a).store(cur.add(to));
                    (L::load(above.add(to + 4)) + b).store(cur.add(to + 4));
                }
            }
        }
    }
}

/// The pixels of a row of one strip.
struct Pixels<'a> {
    table: &'a [f64],
    /// Where the rows `y - down ..= y + down + 1` of the table begin in it
    /// (those outside the image are its first and last).
    lines: &'a [usize],
    /// Values in a row of the table.
    line: usize,
    down: usize,
    /// The first pixel's column in the table, and in the image.
    column: usize,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    /// The planes of these pixels.
    own: &'a [f64],
    own_stride: usize,
    sizes: &'a [f32],
    stretch: (f64, f64),
    sharpness: u32,
    alpha: bool,
    /// Four rows: the means (NaN: the pixel is kept) and alpha.
    out: &'a mut [f64],
    stride: usize,
}

impl Pixels<'_> {
    /// Means and alpha with quadrants of `nx` by `ny` pixels beyond the
    /// centre (not both 0).
    #[inline(always)]
    fn at<L: Lane>(&self, i: usize, nx: usize, ny: usize) -> L {
        let c = self.column + i;
        assert!(nx <= c && ny <= self.down && CELL * (c + nx + 2) <= self.line);
        let count = |at: usize, end: usize, n: usize| (at.min(n) + 1, (end - 1 - at).min(n) + 1);
        let (left, right) = count(self.x + i, self.width, nx);
        let (upper, lower) = count(self.y, self.height, ny);
        let counts = if left + right + upper + lower == 2 * (nx + ny + 2) {
            L::splat(((nx + 1) * (ny + 1)) as f64)
        } else {
            let n = [upper * left, lower * left, upper * right, lower * right];
            let n = n.map(
                #[inline(always)]
                |n| n as f64,
            );
            // SAFETY: four values.
            unsafe { L::load(n.as_ptr()) }
        };
        // Quadrants in the order upper left, lower left, upper right, lower
        // right: four sums of the first planes, then pairs of the others.
        // SAFETY: the rows of the table are `line` long and the columns
        // c - nx ..= c + nx + 1 inside them.
        let (sums, [ul_ur, ll_lr]) = unsafe {
            let base = self.table.as_ptr().add(CELL * c);
            let row = |d: usize| base.add(self.lines[d]);
            let (top, bottom) = (row(self.down - ny), row(self.down + ny + 1));
            let (here, next) = (row(self.down), row(self.down + 1));
            let (back, on) = (-((CELL * nx) as isize), (CELL * (nx + 1)) as isize);
            let one = CELL as isize;
            macro_rules! first {
                ($hi:ident, $lo:ident, $x:expr) => {
                    L::load($hi.offset($x)) - L::load($lo.offset($x))
                };
            }
            macro_rules! pairs {
                ($hi:ident, $lo:ident, $x:expr, $y:expr) => {
                    L::load_pairs($hi.offset($x + 4), $hi.offset($y + 4))
                        - L::load_pairs($lo.offset($x + 4), $lo.offset($y + 4))
                };
            }
            (
                [
                    first!(next, top, one) - first!(next, top, back),
                    first!(bottom, here, one) - first!(bottom, here, back),
                    first!(next, top, on) - first!(next, top, 0),
                    first!(bottom, here, on) - first!(bottom, here, 0),
                ],
                [
                    pairs!(next, top, one, on) - pairs!(next, top, back, 0),
                    pairs!(bottom, here, one, on) - pairs!(bottom, here, back, 0),
                ],
            )
        };
        let [r, g, b, value] = transpose(sums);
        let (square, alpha) = ul_ur.unzip(ll_lr);
        let (value, square) = (value / counts, square / counts);
        let one = L::splat(1.0);
        let a = if self.alpha { alpha / counts } else { one };
        let var = (square - value * value - a * a).max(L::splat(0.0));
        let mut v = [0.0f64; 4];
        // SAFETY: four values.
        unsafe { var.store(v.as_mut_ptr()) };
        let least = v[1..].iter().fold(v[0], |m, v| if *v < m { *v } else { m });
        let eps = L::splat(EPS);
        let w = powi(L::splat(least + EPS) / (var + eps), self.sharpness);
        // SAFETY: four values.
        unsafe { w.store(v.as_mut_ptr()) };
        let total = v[0] + v[2] + v[1] + v[3];
        let [q0, q2, q1, q3] = transpose([
            r / counts * w,
            g / counts * w,
            b / counts * w,
            if self.alpha { a * w } else { w },
        ]);
        (L::splat(0.0) + q0 + q1 + q2 + q3) / L::splat(total)
    }

    #[inline(always)]
    fn size<L: Lane>(&self, i: usize, nx: usize, ny: usize) -> L {
        if nx + ny > 0 {
            return self.at(i, nx, ny);
        }
        let own = |p: usize| self.own[p * self.own_stride + i];
        let a = if self.alpha { own(5) } else { 1.0 };
        let v = [own(0), own(1), own(2), a];
        // SAFETY: four values.
        unsafe { L::load(v.as_ptr()) }
    }
}

impl Kernel for Pixels<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let n = self.sizes.len();
        assert!(n.next_multiple_of(4) <= self.stride && 4 * self.stride <= self.out.len());
        let last = self.lines.iter().max().map_or(0, |l| l + self.line);
        assert!(last <= self.table.len() && self.lines.len() == 2 * self.down + 2);
        let kept = L::splat(f64::NAN);
        for i in (0..n).step_by(4) {
            let mut four = [kept; 4];
            for (k, (four, size)) in four.iter_mut().zip(&self.sizes[i..]).enumerate() {
                let size = f64::from(*size);
                if !(size > 0.0) {
                    continue;
                }
                let i = i + k;
                let (sx, sy) = (size * self.stretch.0, size * self.stretch.1);
                let (nx, ny) = (sx as usize, sy as usize);
                let (tx, ty) = (sx - nx as f64, sy - ny as f64);
                let mix = |a: L, b: L, t: f64| a + (b - a) * L::splat(t);
                let mut v: L = self.size(i, nx, ny);
                if sx == sy {
                    if tx > 0.0 {
                        v = mix(v, self.at(i, nx + 1, ny + 1), tx);
                    }
                } else {
                    if tx > 0.0 {
                        v = mix(v, self.at(i, nx + 1, ny), tx);
                    }
                    if ty > 0.0 {
                        let mut lower: L = self.at(i, nx, ny + 1);
                        if tx > 0.0 {
                            lower = mix(lower, self.at(i, nx + 1, ny + 1), tx);
                        }
                        v = mix(v, lower, ty);
                    }
                }
                *four = v;
            }
            for (c, v) in transpose(four).iter().enumerate() {
                // SAFETY: i + 4 <= stride, in one of four rows.
                unsafe { v.store(self.out.as_mut_ptr().add(c * self.stride + i)) };
            }
        }
    }
}

impl<R: Rows> Varied<'_, R> {
    /// Calls `emit(y, x, n, means, stride)` for every piece of a row: `means`
    /// holds the three means and alpha in rows `stride` apart, the first NaN
    /// for a pixel of size 0, which is to be kept. Pieces are handed out to
    /// threads in any order.
    pub fn run(&self, emit: impl Fn(usize, usize, usize, &[f64], usize) + Sync) {
        let [rx, ry, rw, rh] = self.region;
        if rw == 0 || rh == 0 {
            return;
        }
        assert!(self.sizes.len() >= rw * rh);
        let largest = self.sizes.iter().fold(0.0f32, |m, &s| m.max(s));
        let most = |d: f64| (f64::from(largest) * d).floor() as usize + 1;
        let (reach, down) = (most(self.stretch.0), most(self.stretch.1));
        let bottom = (ry + rh + down).min(self.height);
        let strips = Strips::new(self.rows, bottom, (rx, rw), reach, self.workers);
        assert!(strips.planes == 8);
        par_map(strips.count(), self.workers, |i| {
            self.strip(&strips, i, (reach, down), &emit);
        });
    }

    fn strip(
        &self,
        strips: &Strips,
        index: usize,
        (reach, down): (usize, usize),
        emit: &impl Fn(usize, usize, usize, &[f64], usize),
    ) {
        let (w, h) = (self.width, self.height);
        let [rx, ry, rw, rh] = self.region;
        let (x0, x1) = (strips.bounds[index], strips.bounds[index + 1]);
        let n = x1 - x0;
        // The table's column c is column x0 - reach + c of the image's; the
        // values outside the image are 0.
        let columns = (n + 2 * reach).next_multiple_of(4);
        let stride = columns + SLACK;
        let left = reach.saturating_sub(x0);
        let from = x0 + left - reach;
        let count = (n + 2 * reach - left).min(w - from);
        let line = CELL * (columns + 2);
        let ring = 2 * down + 2;
        let mut table = vec![0.0f64; ring * line];
        let mut values = vec![0.0f64; 8 * stride];
        let planes = self.rows.planes();
        let lanes = n.next_multiple_of(4);
        let mut own = vec![0.0f64; planes * lanes];
        let mut out = vec![0.0f64; 4 * lanes];
        let mut lines = vec![0; ring];
        let mut built = 0;
        for y in ry..ry + rh {
            while built < (y + down + 1).min(h) {
                self.rows
                    .row(built, from, count, &mut values[left..], stride);
                let (above, cur) = (built % ring, (built + 1) % ring);
                // SAFETY: two different rows of the ring.
                let (above, cur) = unsafe {
                    let p = table.as_mut_ptr();
                    (
                        std::slice::from_raw_parts(p.add(above * line), line),
                        std::slice::from_raw_parts_mut(p.add(cur * line), line),
                    )
                };
                run(Grow {
                    values: &values,
                    stride,
                    acc: strips.sums(index, built),
                    above,
                    cur,
                    n: columns,
                });
                built += 1;
            }
            for (d, l) in lines.iter_mut().enumerate() {
                *l = (y + d).saturating_sub(down).min(h) % ring * line;
            }
            let sizes = &self.sizes[(y - ry) * rw + x0 - rx..][..n];
            // Only sizes below 1 need them.
            if sizes.iter().any(|&s| {
                let s = f64::from(s);
                s > 0.0 && s * self.stretch.0 < 1.0 && s * self.stretch.1 < 1.0
            }) {
                self.rows.row(y, x0, n, &mut own, lanes);
            }
            run(Pixels {
                table: &table,
                lines: &lines,
                line,
                down,
                column: reach,
                x: x0,
                y,
                width: w,
                height: h,
                own: &own,
                own_stride: lanes,
                sizes,
                stretch: self.stretch,
                sharpness: self.sharpness,
                alpha: planes > 5,
                out: &mut out,
                stride: lanes,
            });
            emit(y, x0, n, &out, lanes);
        }
    }
}
