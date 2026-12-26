//! Elliptical Kuwahara windows of a size and direction of their own for every
//! pixel.
//!
//! The results have the bits of [`crate::sector::sector_kuwahara`] with the
//! pixel's [`crate::sector::Shape`], but
//! - the windows of four neighbours are computed at once;
//! - opposite taps have the same weights with opposite sectors, so only half
//!   of the window's weights are computed;
//! - more than half of the eight sector weights of a tap are 0 and add
//!   nothing: the others are listed sector by sector before anything is added.
//!
//! All values must be finite (0 times anything else is not 0).
//!
//! Designed in `blood/effects/04_color_kuwahara/fitted.blood`.

// The loops index several arrays at once.
#![allow(clippy::needless_range_loop)]

use crate::lane::{run, Kernel, Lane};
use crate::rounds::{Finish, Tile};
use crate::sector::{Orientation, ETA, MAX_TAP_RADIUS, ZETA};
use crate::squares::Rows;
use ae_plugin_kit::parallel::par_map;

pub struct Fitted<'a, R> {
    pub width: usize,
    pub height: usize,
    /// The part of the image to compute: x, y, width, height.
    pub region: [usize; 4],
    /// Three planes to average, the value whose variance counts, its square
    /// (plus that of alpha), and alpha unless it is 1 everywhere.
    pub rows: &'a R,
    /// The size ("radius" of [`crate::sector::Shape::oriented`]) and direction of every
    /// pixel of the region.
    pub sizes: &'a [f32],
    pub orientations: &'a [Orientation],
    /// Pixels per unit of size, across and down.
    pub stretch: (f64, f64),
    /// No window reaches further (across, down).
    pub reach: (usize, usize),
    pub sharpness: u32,
    pub workers: usize,
}

/// Taps on one side of the centre, at most: those of the rows before it and
/// the ones before it in its row.
const HALF: usize = {
    let side = 2 * MAX_TAP_RADIUS as usize + 1;
    side * side / 2 + side
};

/// The nonzero weights of the taps before the centre, sector by sector.
struct Taps {
    /// Pixels from the centre; as many for every sector as there can be.
    offset: Vec<i32>,
    /// Weights of four windows.
    weight: Vec<f64>,
    /// Weights that differ on the other side of the centre, where the
    /// opposite tap is in the opposite sector: the position in `weight` and
    /// that weight.
    other: Vec<(usize, [f64; 4])>,
    /// Weights every sector has.
    counts: [usize; 8],
    /// Step, sizes and orientations of the windows listed: in flat areas all
    /// pixels have the same.
    windows: [[f64; 4]; 5],
}

impl Taps {
    fn new() -> Self {
        Self {
            offset: vec![0; 8 * HALF],
            weight: vec![0.0; 8 * HALF * 4 + 4],
            other: Vec::with_capacity(8 * HALF),
            counts: [0; 8],
            windows: [[0.0; 4]; 5],
        }
    }
}

/// Four neighbours over `K` planes, or `K - 1` and the weights themselves
/// where no window reaches over the border.
struct Four<'a, const K: usize, const BORDER: bool> {
    planes: [&'a [f64]; K],
    /// The first pixel in the planes, and values in a row.
    at: usize,
    stride: usize,
    /// Pixels around it that may be read.
    reach: (usize, usize),
    sizes: [f64; 4],
    /// c, s and the anisotropy.
    orientations: [[f64; 4]; 3],
    stretch: (f64, f64),
    finish: Finish<'a>,
    taps: &'a mut Taps,
    /// Results of every pixel; those that are to be kept stay as they are.
    out: &'a mut [[f64; 4]; 4],
}

/// [`crate::sector::Shape::oriented`] for four pixels.
struct Shapes<L> {
    m: [L; 4],
    bx: L,
    by: L,
    step: L,
    /// Set where there is a window.
    exists: L,
}

#[inline(always)]
fn shapes<L: Lane>(size: L, [c, s, anisotropy]: [L; 3], ds: (f64, f64)) -> Shapes<L> {
    let k = L::splat;
    let (dx, dy, one) = (k(ds.0), k(ds.1), k(1.0));
    let e = one + anisotropy.max(k(0.0)).min(one);
    let (a, b) = (size * e, size / e);
    let bx = (dx * (a * a * c * c + b * b * s * s).sqrt()).floor();
    let by = (dy * (a * a * s * s + b * b * c * c).sqrt()).floor();
    let most = k(MAX_TAP_RADIUS as f64);
    let step = ((bx.max(by) + most - one) / most).floor().max(one);
    Shapes {
        m: [
            c / (a * dx),
            s / (a * dy),
            s * k(-1.0) / (b * dx),
            c / (b * dy),
        ],
        bx,
        by,
        step,
        exists: bx.max(by).gt(k(0.5)).only(size.gt(k(0.0))),
    }
}

#[inline(always)]
fn array<L: Lane>(v: L) -> [f64; 4] {
    let mut o = [0.0; 4];
    // SAFETY: four values.
    unsafe { v.store(o.as_mut_ptr()) };
    o
}

impl<const K: usize, const BORDER: bool> Kernel for Four<'_, K, BORDER> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        // SAFETY: four values each.
        let (size, turn) = unsafe {
            (
                L::load(self.sizes.as_ptr()),
                [
                    L::load(self.orientations[0].as_ptr()),
                    L::load(self.orientations[1].as_ptr()),
                    L::load(self.orientations[2].as_ptr()),
                ],
            )
        };
        let shapes = shapes(size, turn, self.stretch);
        let exists = array(L::splat(1.0).only(shapes.exists));
        let steps = array(shapes.step);
        let (bx, by) = (array(shapes.bx), array(shapes.by));
        let mut done = 0.0;
        // Windows with other distances between their taps one after the other.
        loop {
            let mut step = f64::INFINITY;
            for i in 0..4 {
                if exists[i] > 0.0 && steps[i] > done && steps[i] < step {
                    step = steps[i];
                }
            }
            if step == f64::INFINITY {
                break;
            }
            done = step;
            let (mut kx, mut ky) = (0, 0);
            for i in 0..4 {
                if exists[i] > 0.0 && steps[i] == step {
                    kx = kx.max((bx[i] / step) as usize);
                    ky = ky.max((by[i] / step) as usize);
                }
            }
            let tap = step as usize;
            let most = MAX_TAP_RADIUS as usize;
            assert!(kx <= most && ky <= most);
            assert!(kx * tap <= self.reach.0 && ky * tap <= self.reach.1);
            let far = ky * tap * self.stride + kx * tap;
            assert!(self.at >= far);
            assert!(self.planes.iter().all(|p| self.at + far + 4 <= p.len()));
            let other = shapes.step.gt(L::splat(step - 0.5));
            let same = L::splat(step + 0.5).gt(shapes.step).only(other);
            let on = shapes.exists.only(same);

            // SAFETY: all taps are inside the planes, see above.
            let results = unsafe {
                let [c, s, a] = self.orientations;
                let windows = [[step; 4], self.sizes, c, s, a];
                if self.taps.windows != windows {
                    self.taps.windows = windows;
                    list(&shapes, on, step, (kx, ky), self.stride, self.taps);
                }
                let sums = add::<L, K, BORDER>(&self.planes, self.at, self.taps);
                self.finish.run(&sums)
            };
            for (r, o) in results.iter().zip(self.out.iter_mut()) {
                // SAFETY: four values.
                unsafe { r.or(on, L::load(o.as_ptr())).store(o.as_mut_ptr()) };
            }
        }
    }
}

/// Lists the weights of [`crate::sector::sector_weights`] for the taps before
/// the centre, a multiple of `step` and at most `kx`, `ky` steps away.
/// Windows not in `on` get weight 0.
/// # Safety
/// `kx` and `ky` must be at most [`MAX_TAP_RADIUS`].
#[inline(always)]
unsafe fn list<L: Lane>(
    shapes: &Shapes<L>,
    on: L,
    step: f64,
    (kx, ky): (usize, usize),
    stride: usize,
    taps: &mut Taps,
) {
    let k = L::splat;
    let (zero, one) = (k(0.0), k(1.0));
    let [m0, m1, m2, m3] = shapes.m;
    // Where a row of taps enters and leaves the ellipse: at
    // middle dy +- sqrt(1 / a - thin dy^2), about.
    let a = one / (m0 * m0 + m2 * m2);
    let middle = zero - (m0 * m1 + m2 * m3) * a;
    let det = (m0 * m3 - m1 * m2) * a;
    let thin = det * det;
    let per_step = k(1.0 / step);
    // Volatile, or the compiler counts in vectors, which is slower.
    let mut counts = [0usize; 8];
    let n = counts.as_mut_ptr();
    let offset = taps.offset.as_mut_ptr();
    let weight = taps.weight.as_mut_ptr();
    taps.other.clear();
    for j in 0..=ky {
        // Rows from the top.
        let up = ((ky - j) as f64) * step;
        let fy = k(-up);
        let row = on.only(shapes.by.gt(k(up - 0.5)));
        let (lo, hi) = {
            let half = (a - thin * fy * fy).max(zero).sqrt();
            let middle = middle * fy;
            // A little more on both sides, for what rounding might do.
            let far = k(kx as f64);
            let more = k(1e-3);
            let lo = zero - ((half - middle) * per_step + more).floor();
            let lo = lo.or(row, far + one);
            let hi = ((middle + half) * per_step + more).floor();
            let hi = hi.or(row, zero - far - one);
            let (lo, hi) = (array(lo), array(hi));
            let mut ends = (lo[0], hi[0]);
            for i in 1..4 {
                ends.0 = if lo[i] < ends.0 { lo[i] } else { ends.0 };
                ends.1 = if hi[i] > ends.1 { hi[i] } else { ends.1 };
            }
            let kx = kx as isize;
            let last = if j == ky { -1 } else { kx };
            ((ends.0 as isize).max(-kx), (ends.1 as isize).min(last))
        };
        let line = -((ky - j) as isize) * stride as isize;
        let (xr, yr) = (m1 * fy, m3 * fy);
        for i in lo..=hi {
            let across = i as f64 * step;
            let fx = k(across);
            let x = m0 * fx + xr;
            let y = m2 * fx + yr;
            let r2 = x * x + y * y;
            let inside = row
                .only(one.gt(r2))
                .only(shapes.bx.gt(k(across.abs() - 0.5)));
            let falloff = (one - r2) * (one - r2);
            let half = k(std::f64::consts::FRAC_1_SQRT_2);
            let (u, v) = ((x - y) * half, (x + y) * half);
            let mut z = [zero; 8];
            // Bit i: the weight may not be 0 in lane i.
            let lanes = inside.signs();
            let mut used = [0u32; 8];
            macro_rules! sectors {
                ($q:literal, $along:ident, $across:ident) => {
                    let bend = k(ETA) * $across * $across;
                    let a = $along + k(ZETA) - bend;
                    let b = k(ZETA) - $along - bend;
                    used[$q] = !a.signs() & lanes;
                    used[$q + 1] = !b.signs() & lanes;
                    let (a, b) = (a.max(zero), b.max(zero));
                    z[$q] = a * a;
                    z[$q + 1] = b * b;
                };
            }
            sectors!(0, y, x);
            sectors!(2, x, y);
            sectors!(4, v, u);
            sectors!(6, u, v);
            let two = z[0] + z[1];
            let total = two + z[2] + z[3] + z[4] + z[5] + z[6] + z[7];
            let scale = |total: L| (falloff / total).only(total.gt(zero)).only(inside);
            let there = scale(total);
            let at = ((line + i) as f64 * step) as i32;
            // The opposite tap adds the sectors in another order, which matters
            // near the centre only, where both of a pair are not 0.
            if (used[2] & used[3]) | (used[4] & used[5]) | (used[6] & used[7]) != 0 {
                let turned = two + z[3] + z[2] + z[5] + z[4] + z[7] + z[6];
                let opposite = scale(turned);
                for q in 0..8 {
                    if used[q] != 0 {
                        let to = q * HALF + n.add(q).read_volatile();
                        taps.other.push((4 * to, array(z[q] * opposite)));
                    }
                }
            }
            for q in 0..8 {
                let count = n.add(q).read_volatile();
                let to = q * HALF + count;
                *offset.add(to) = at;
                (z[q] * there).store(weight.add(4 * to));
                n.add(q).write_volatile(count + usize::from(used[q] != 0));
            }
        }
    }
    taps.counts = counts;
}

/// Adds the listed taps, those of the centre and the opposite ones to the
/// eight sectors' sums, in the order of [`crate::sector::Taps`].
/// # Safety
/// All taps of four pixels from `at` on must be inside the planes.
#[inline(always)]
unsafe fn add<L: Lane, const K: usize, const BORDER: bool>(
    planes: &[&[f64]; K],
    at: usize,
    taps: &mut Taps,
) -> [[L; K]; 8] {
    let n = taps.counts;
    // The centre is a little in every sector; the eight weights are equal.
    let z = ZETA * ZETA;
    let centre = L::splat(z * (1.0 / (z + z + z + z + z + z + z + z)));
    let mut sums = [[L::splat(0.0); K]; 8];
    macro_rules! tap {
        ($acc:ident, $base:ident, $w:expr, $o:expr) => {
            let (w, o) = ($w, $o);
            for p in 0..K - 1 {
                $acc[p] = $acc[p] + w * L::load($base[p].offset(o));
            }
            $acc[K - 1] = if BORDER {
                $acc[K - 1] + w * L::load($base[K - 1].offset(o))
            } else {
                $acc[K - 1] + w
            };
        };
    }
    let base = planes.map(
        #[inline(always)]
        |p| p.as_ptr().add(at),
    );
    for q in 0..8 {
        let mut acc = [L::splat(0.0); K];
        let offset = taps.offset.as_ptr().add(q * HALF);
        let weight = taps.weight.as_ptr().add(4 * q * HALF);
        for i in 0..n[q] {
            tap!(
                acc,
                base,
                L::load(weight.add(4 * i)),
                *offset.add(i) as isize
            );
        }
        tap!(acc, base, centre, 0);
        sums[q] = acc;
    }
    turn(taps);
    // -o is !o + 1, which can be an index as it is.
    let base = planes.map(
        #[inline(always)]
        |p| p.as_ptr().add(at + 1),
    );
    for q in 0..8 {
        let mut acc = sums[q];
        let from = q ^ 1;
        let offset = taps.offset.as_ptr().add(from * HALF);
        let weight = taps.weight.as_ptr().add(4 * from * HALF);
        for i in (0..n[from]).rev() {
            tap!(
                acc,
                base,
                L::load(weight.add(4 * i)),
                !*offset.add(i) as isize
            );
        }
        sums[q] = acc;
    }
    turn(taps);
    sums
}

/// Changes the listed weights to those of the opposite taps, or back.
#[inline(always)]
fn turn(taps: &mut Taps) {
    for (at, w) in &mut taps.other {
        taps.weight[*at..*at + 4].swap_with_slice(w);
    }
}

impl<R: Rows> Fitted<'_, R> {
    /// Calls `emit(y, x, n, means, stride)` for every piece of a row: `means`
    /// holds the three means and (if there is one) alpha in rows `stride`
    /// apart, the first NaN for a pixel whose window reaches no neighbour,
    /// which is to be kept. Pieces are handed out to threads in any order.
    pub fn run(&self, emit: impl Fn(usize, usize, usize, &[f64], usize) + Sync) {
        let [rx, ry, rw, rh] = self.region;
        if rw == 0 || rh == 0 {
            return;
        }
        assert!(self.sizes.len() >= rw * rh && self.orientations.len() >= rw * rh);
        let side = |reach: usize| (2 * reach).clamp(64, 256);
        let (tw, th) = (side(self.reach.0), side(self.reach.1));
        let columns = rw.div_ceil(tw);
        par_map(columns * rh.div_ceil(th), self.workers, |i| {
            let (x, y) = (i % columns * tw, i / columns * th);
            let tile = Tile {
                x: rx + x,
                y: ry + y,
                w: tw.min(rw - x),
                h: th.min(rh - y),
            };
            self.tile(&tile, &emit);
        });
    }

    fn tile(&self, tile: &Tile, emit: &impl Fn(usize, usize, usize, &[f64], usize)) {
        let (w, h) = (self.width, self.height);
        let [rx, ry, rw, _] = self.region;
        let reach = self.reach;
        let lanes = tile.w.next_multiple_of(4);
        let stride = lanes + 2 * reach.0 + 4;
        let (data, area) = tile.read(self.rows, (w, h), reach, stride);
        let plane = |p: usize| &data[p * area..][..area];
        let planes = self.rows.planes();
        let alpha = planes > 5;
        let mut taps = Taps::new();
        let mut out = vec![0.0f64; 4 * lanes];
        for y in 0..tile.h {
            let first = (tile.y + y - ry) * rw + tile.x - rx;
            let sizes = &self.sizes[first..][..tile.w];
            let orientations = &self.orientations[first..][..tile.w];
            let mut x = 0;
            while x < tile.w {
                let n = (tile.w - x).min(4);
                let mut four = [0.0; 4];
                let mut turn = [[1.0; 4], [0.0; 4], [0.0; 4]];
                for i in 0..n {
                    let o = orientations[x + i];
                    four[i] = f64::from(sizes[x + i]);
                    turn[0][i] = o.c;
                    turn[1][i] = o.s;
                    turn[2][i] = o.anisotropy;
                }
                // One more than the largest window reaches.
                let far =
                    four.iter().fold(0.0f64, |m, s| m.max(*s)) * crate::sector::MAX_ELONGATION;
                let far = |d: f64| (far * d) as usize + 1;
                let far = (far(self.stretch.0), far(self.stretch.1));
                let (ix, iy) = (tile.x + x, tile.y + y);
                let border = ix < far.0 || iy < far.1 || ix + 3 + far.0 >= w || iy + far.1 >= h;
                let mut results = [[f64::NAN; 4]; 4];
                let finish = Finish {
                    means: 3,
                    alpha,
                    border: true,
                    totals: &[0.0; 8],
                    sharpness: self.sharpness,
                };
                macro_rules! go {
                    ($k:literal, $border:literal) => {
                        run(Four::<$k, $border> {
                            planes: std::array::from_fn(|p| plane(p.min(planes))),
                            at: (y + reach.1) * stride + reach.0 + x,
                            stride,
                            reach,
                            sizes: four,
                            orientations: turn,
                            stretch: self.stretch,
                            finish,
                            taps: &mut taps,
                            out: &mut results,
                        })
                    };
                }
                match (alpha, border) {
                    (false, false) => go!(6, false),
                    (false, true) => go!(6, true),
                    (true, false) => go!(7, false),
                    (true, true) => go!(7, true),
                }
                for (c, r) in results.iter().enumerate() {
                    out[c * lanes + x..][..4].copy_from_slice(r);
                }
                x += 4;
            }
            emit(tile.y + y, tile.x, tile.w, &out, lanes);
        }
    }
}
