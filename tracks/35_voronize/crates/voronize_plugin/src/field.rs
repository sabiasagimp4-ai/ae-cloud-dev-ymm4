//! All sites a frame can see, and the search for the nearest one and for the
//! nearest cell edge, for boxes of pixels at a time.
//!
//! Sites lie in a grid of bins, at most one in each: a bin is a cell of the
//! Uniform grid or a subcell of the scatter. Where a site is depends only on its
//! bin, so every site is computed once per frame.
//!
//! For a box of pixels only few sites can be the nearest one, and only few can
//! have an edge closer than the distance up to which the output depends on it.
//! These are listed once per box; the pixels then go through the lists eight at
//! a time, with the operations of `edge_from_uniform_tile` and its siblings.
//! Designed in blood/effects/35_voronize.

use super::lanes::{first, Lanes, WIDTH};

/// Rows per box at most.
pub const PATCH_ROWS: usize = 8;

/// The sites, in a grid of bins.
pub struct Field {
    /// The first bin (column and row), and the number of bins.
    pub first: (i32, i32),
    pub cols: usize,
    pub rows: usize,
    /// Bins per side of a block: a pixel sees the sites of the 5x5 blocks
    /// around its own.
    pub block: i32,
    /// Where the sites are, in search units (pixels, or cells for the
    /// normalized search); infinite in an empty bin. Rows are `stride` apart.
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub stride: usize,
    /// Another site is so close that the edge between the two is decided by
    /// rounding: `true` sends a box to the per-pixel search.
    pub close: Vec<bool>,
    /// Size of a bin in search units.
    pub bin: f32,
    /// Cell size in pixels; `Some` for the normalized search.
    pub metric: Option<(f32, f32)>,
}

/// Values per row for `cols` bins: room for the lanes past the last one.
pub fn stride(cols: usize) -> usize {
    cols + WIDTH
}

/// The pixels' coordinates along one axis.
pub struct Axis {
    /// From the centre of the frame in pixels, and in search units.
    pub pixel: Vec<f32>,
    pub at: Vec<f32>,
    /// The bin each lies in.
    pub bin: Vec<i32>,
    /// The number of the bin's block.
    pub block: Vec<f32>,
}

impl Axis {
    /// `n` pixels, and the last one again up to a multiple of the lanes.
    pub fn new(n: usize, centre: f32, cell: f32, metric: bool, block: i32) -> Self {
        let pixel: Vec<f32> = (0..n.next_multiple_of(WIDTH))
            .map(|i| i.min(n - 1) as f32 + 0.5 - centre)
            .collect();
        let bin: Vec<i32> = pixel.iter().map(|l| (l / cell).floor() as i32).collect();
        Self {
            at: if metric {
                pixel.iter().map(|l| l / cell).collect()
            } else {
                pixel.clone()
            },
            block: bin.iter().map(|b| b.div_euclid(block) as f32).collect(),
            pixel,
            bin,
        }
    }
}

/// Some sites, in the order in which ties are decided.
#[derive(Default)]
struct Sites {
    x: Vec<f32>,
    y: Vec<f32>,
    /// Their blocks.
    bx: Vec<f32>,
    by: Vec<f32>,
    /// Their bins.
    bin: Vec<u32>,
}

/// The lists for one box.
#[derive(Default)]
pub struct Lists {
    /// The sites whose edges can matter, and which of them can be nearest.
    all: Sites,
    near: Vec<u32>,
    keys: Vec<(u64, u32)>,
    /// Some pixel of the box does not see all of the sites.
    partly: bool,
}

/// What the search found for the pixels of one row of a box.
#[derive(Clone, Copy)]
pub struct Found {
    /// Bins of the nearest site and of the one across the nearest edge.
    pub site: [u32; WIDTH],
    pub other: [u32; WIDTH],
    /// Distance to the nearest edge; just "not below the limit" where `edge`
    /// has no bit.
    pub border: [f32; WIDTH],
    /// Squared distance to the nearest site in search units.
    pub near2: [f32; WIDTH],
    pub edge: u32,
}

impl Found {
    pub const NONE: Self = Self {
        site: [0; WIDTH],
        other: [0; WIDTH],
        border: [0.0; WIDTH],
        near2: [0.0; WIDTH],
        edge: 0,
    };
}

/// How the lists for a box turned out.
#[derive(Clone, Copy, PartialEq)]
pub enum Listed {
    /// All pixels have the site with this bin, and no edge matters.
    One(u32),
    Some,
    /// Leave the box to the per-pixel search.
    Unsafe,
}

/// A box of pixels: columns `x..x + 8` (the last ones may be repeated pixels), rows `y`.
pub struct Patch<'a> {
    pub cols: &'a Axis,
    pub rows: &'a Axis,
    pub x: usize,
    pub y: std::ops::Range<usize>,
}

/// Pixels with their nearest sites: at `p`, the site `m` from there, at `n`.
#[derive(Clone, Copy)]
struct Place<L> {
    p: [L; 2],
    m: [L; 2],
    n: [L; 2],
    cell: [L; 2],
}

impl<L: Lanes> Place<L> {
    /// Of the edge between the nearest site and site `k`: the distance, still
    /// to be divided by a length, and that length squared.
    #[inline(always)]
    unsafe fn edge(&self, metric: bool, s: &Sites, k: usize) -> (L, L) {
        let half = L::splat(0.5);
        let at = [
            L::splat(*s.x.get_unchecked(k)),
            L::splat(*s.y.get_unchecked(k)),
        ];
        let mut over = [half; 2];
        let mut len = [half; 2];
        for i in 0..2 {
            if metric {
                let v = at[i].sub(self.n[i]);
                over[i] = v.mul(self.p[i].sub(half.mul(self.n[i].add(at[i]))));
                len[i] = v.div(self.cell[i]);
            } else {
                let r = at[i].sub(self.p[i]);
                let e = r.sub(self.m[i]);
                over[i] = self.m[i].add(r).mul(half).mul(e);
                len[i] = e;
            }
        }
        let sum = over[0].add(over[1]);
        let len2 = len[0].mul(len[0]).add(len[1].mul(len[1]));
        (if metric { sum.abs() } else { sum }, len2)
    }
}

/// The larger and the smaller distance (0 inside) of `s` to `a..=b`.
#[inline(always)]
unsafe fn far<L: Lanes>(s: L, a: f32, b: f32) -> L {
    s.sub(L::splat(a)).abs().max(s.sub(L::splat(b)).abs())
}
#[inline(always)]
unsafe fn gap<L: Lanes>(s: L, a: f32, b: f32) -> L {
    let outside = L::splat(a).sub(s).max(s.sub(L::splat(b)));
    outside.max(L::splat(0.0))
}

impl Field {
    /// Lists the sites for a box. `limit`: up to which distance in pixels an
    /// edge matters (0: not at all).
    #[inline(always)]
    pub unsafe fn list<L: Lanes>(&self, b: &Patch, limit: f32, lists: &mut Lists) -> Listed {
        let (x0, x1) = (b.cols.at[b.x], b.cols.at[b.x + WIDTH - 1]);
        let (y0, y1) = (b.rows.at[b.y.start], b.rows.at[b.y.end - 1]);
        let (gx0, gx1) = (b.cols.bin[b.x], b.cols.bin[b.x + WIDTH - 1]);
        let (gy0, gy1) = (b.rows.bin[b.y.start], b.rows.bin[b.y.end - 1]);
        // A site that has all of the box within the smallest radius: the
        // nearest site of any pixel is not farther than that.
        let mut grow = 1;
        let radius2 = loop {
            let (cols, whole_x) = self.clip(gx0 - grow, gx1 + grow, self.first.0, self.cols);
            let (rows, whole_y) = self.clip(gy0 - grow, gy1 + grow, self.first.1, self.rows);
            let mut least = L::splat(f32::INFINITY);
            for r in rows {
                let at = r * self.stride;
                for c in cols.clone().step_by(WIDTH) {
                    let (sx, sy) = (L::load(&self.x, at + c), L::load(&self.y, at + c));
                    let (dx, dy) = (far(sx, x0, x1), far(sy, y0, y1));
                    least = least.min(dx.mul(dx).add(dy.mul(dy)));
                }
            }
            let mut lanes = [0.0; WIDTH];
            least.store(&mut lanes);
            let least = lanes.into_iter().fold(f32::INFINITY, f32::min);
            if least < f32::INFINITY {
                break least;
            }
            if whole_x && whole_y {
                return Listed::Unsafe;
            }
            grow *= 2;
        };
        let radius = radius2.sqrt();
        // An edge with a site at distance R is at least (R - radius) / 2 away
        // (times the smaller side of a cell). The margins cover the rounding.
        let small = self.metric.map_or(1.0, |(cx, cy)| cx.min(cy));
        let mut reach = radius * 1.0001;
        if limit > 0.0 {
            let size = x0.abs().max(x1.abs()) + y0.abs().max(y1.abs());
            reach += 2.0 * (limit * 1.05 + 0.05) / small + 0.02 * self.bin + size * 1e-6;
        }
        let radius2 = radius2 * 1.0001;
        let reach2 = reach * reach;
        let block = |g: i32| g.div_euclid(self.block);
        let low = |at: f32, g: i32| {
            let by_reach = ((at - reach) / self.bin - 0.02).floor() as i32;
            by_reach.max((block(g) - 2) * self.block)
        };
        let high = |at: f32, g: i32| {
            let by_reach = ((at + reach) / self.bin + 0.02).floor() as i32;
            by_reach.min((block(g) + 3) * self.block - 1)
        };
        let (cols, _) = self.clip(low(x0, gx0), high(x1, gx1), self.first.0, self.cols);
        let (rows, _) = self.clip(low(y0, gy0), high(y1, gy1), self.first.1, self.rows);
        let keys = &mut lists.keys;
        keys.clear();
        let mut close = false;
        for r in rows {
            let at = r * self.stride;
            for c in cols.clone().step_by(WIDTH) {
                let (sx, sy) = (L::load(&self.x, at + c), L::load(&self.y, at + c));
                let (dx, dy) = (gap(sx, x0, x1), gap(sy, y0, y1));
                let d2 = dx.mul(dx).add(dy.mul(dy));
                let near = d2.le(L::splat(radius2)).bits();
                let mut bits = d2.le(L::splat(reach2)).bits() & first(cols.end - c);
                while bits != 0 {
                    let i = bits.trailing_zeros();
                    bits &= bits - 1;
                    let bin = at + c + i as usize;
                    close |= *self.close.get_unchecked(bin);
                    // Blocks by rows, then the bins of a block by rows.
                    let (gx, gy) = ((c + i as usize) as u64, r as u64);
                    let k = self.block as u64;
                    let key = (gy / k) << 40 | (gx / k) << 16 | (gy % k) << 8 | (gx % k) << 1;
                    keys.push((key | u64::from(near >> i & 1), bin as u32));
                }
            }
        }
        if close {
            return Listed::Unsafe;
        }
        if self.block > 1 {
            keys.sort_unstable();
        }
        let all = &mut lists.all;
        all.x.clear();
        all.y.clear();
        all.bx.clear();
        all.by.clear();
        all.bin.clear();
        lists.near.clear();
        let (first_bx, first_by) = (block(self.first.0), block(self.first.1));
        let (mut bx0, mut bx1) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut by0, mut by1) = (f32::INFINITY, f32::NEG_INFINITY);
        for &(key, bin) in keys.iter() {
            if key & 1 == 1 {
                lists.near.push(all.x.len() as u32);
            }
            all.x.push(self.x[bin as usize]);
            all.y.push(self.y[bin as usize]);
            all.bin.push(bin);
            let bx = (first_bx + (key >> 16 & 0xff_ffff) as i32) as f32;
            let by = (first_by + (key >> 40) as i32) as f32;
            (bx0, bx1) = (bx0.min(bx), bx1.max(bx));
            (by0, by1) = (by0.min(by), by1.max(by));
            all.bx.push(bx);
            all.by.push(by);
        }
        let (cols, rows) = (&b.cols.block, &b.rows.block);
        lists.partly = cols[b.x + WIDTH - 1] - bx0 > 2.0
            || bx1 - cols[b.x] > 2.0
            || rows[b.y.end - 1] - by0 > 2.0
            || by1 - rows[b.y.start] > 2.0;
        if let [one] = &all.bin[..] {
            return Listed::One(*one);
        }
        Listed::Some
    }

    /// Marks the sites that lie almost on another one.
    pub fn mark_close(&mut self) {
        let near2 = (self.bin * 1e-3) * (self.bin * 1e-3);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let i = r * self.stride + c;
                let down = i + self.stride;
                // Each pair of neighbouring bins once.
                let below = r + 1 < self.rows;
                let others = [
                    (c + 1 < self.cols, i + 1),
                    (below && c > 0, down.wrapping_sub(1)),
                    (below, down),
                    (below && c + 1 < self.cols, down + 1),
                ];
                for j in others.into_iter().filter(|o| o.0).map(|o| o.1) {
                    let (dx, dy) = (self.x[i] - self.x[j], self.y[i] - self.y[j]);
                    if dx * dx + dy * dy < near2 {
                        self.close[i] = true;
                        self.close[j] = true;
                    }
                }
            }
        }
    }

    /// Bins `from..=to` as places in the grid, and whether that is all of it.
    #[inline(always)]
    fn clip(&self, from: i32, to: i32, first: i32, n: usize) -> (std::ops::Range<usize>, bool) {
        let a = (from.saturating_sub(first)).max(0) as usize;
        let b = (to.saturating_sub(first) as i64 + 1).clamp(0, n as i64) as usize;
        (a..b, a == 0 && b == n)
    }

    /// Searches the lists for the pixels of row `y` of a box.
    #[inline(always)]
    pub unsafe fn search<L: Lanes>(&self, b: &Patch, y: usize, limit: f32, lists: &Lists) -> Found {
        let s = &lists.all;
        let zero = L::splat(0.0);
        let px = L::load(&b.cols.at, b.x);
        let py = b.rows.at[y];
        let mut best = L::splat(1e30);
        let (mut site, mut mx, mut my) = (zero, zero, zero);
        let (mut nx, mut ny) = (zero, zero);
        for &k in &lists.near {
            let k = k as usize;
            let (sx, sy) = (*s.x.get_unchecked(k), *s.y.get_unchecked(k));
            let dx = L::splat(sx).sub(px);
            let dy = sy - py;
            let d = dx.mul(dx).add(L::splat(dy * dy));
            let less = d.lt(best);
            best = less.pick(d, best);
            site = less.pick(L::splat(k as f32), site);
            mx = less.pick(dx, mx);
            my = less.pick(L::splat(dy), my);
            if self.metric.is_some() {
                nx = less.pick(L::splat(sx), nx);
                ny = less.pick(L::splat(sy), ny);
            }
        }
        let mut found = Found::NONE;
        best.store(&mut found.near2);
        let mut lanes = [0.0; WIDTH];
        site.store(&mut lanes);
        found.site = lanes.map(|k| s.bin[k as usize]);
        if limit <= 0.0 {
            return found;
        }
        let py = L::splat(py);
        let (cx, cy) = self.metric.unwrap_or((1.0, 1.0));
        let (cx, cy) = (L::splat(cx), L::splat(cy));
        let at = Place {
            p: [px, py],
            m: [mx, my],
            n: [nx, ny],
            cell: [cx, cy],
        };
        // Is any edge closer than the limit? Without roots and divisions, and
        // with more room than their rounding needs.
        let room = L::splat(limit * limit * 1.001);
        let mut clear = zero.le(zero);
        for k in 0..s.x.len() {
            let (over, len2) = at.edge(self.metric.is_some(), s, k);
            clear = clear
                .and(zero.le(over))
                .and(len2.mul(room).le(over.mul(over)));
        }
        if clear.bits() == 0xff {
            return found;
        }
        let (blocks, row) = (L::load(&b.cols.block, b.x), b.rows.block[y]);
        let two = L::splat(2.0);
        let mut least = L::splat(1e30);
        let mut other = site;
        for k in 0..s.x.len() {
            if lists.partly && (s.by[k] - row).abs() > 2.0 {
                continue;
            }
            let (over, len2) = at.edge(self.metric.is_some(), s, k);
            let id = L::splat(k as f32);
            let d = over.div(len2.sqrt());
            let mut less = d.lt(least);
            less = less.except(id.eq(site));
            less = if self.metric.is_some() {
                less.except(len2.eq(zero))
            } else {
                less.except(len2.lt(L::splat(1e-8)))
            };
            if lists.partly {
                less = less.and(L::splat(s.bx[k]).sub(blocks).abs().le(two));
            }
            least = less.pick(d, least);
            other = less.pick(id, other);
        }
        other.store(&mut lanes);
        found.other = lanes.map(|k| s.bin[k as usize]);
        least.store(&mut found.border);
        found.edge = least.lt(L::splat(limit)).bits();
        found
    }
}
