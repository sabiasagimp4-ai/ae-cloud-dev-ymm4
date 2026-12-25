//! All sites a frame can see, and the search for the nearest one and for the
//! nearest cell edge, for boxes of pixels at a time.
//!
//! Sites lie in a grid of bins, at most one in each: a bin is a cell of the
//! Uniform grid or a subcell of the scatter. Where a site is depends only on its
//! bin, so every site is computed once per frame.
//!
//! For a box of pixels only few sites can be the nearest one, and only few can
//! have an edge closer than the distance up to which the output depends on it.
//! These are listed once per box, by bounds for the box as a whole; the pixels
//! then go through the lists eight at a time, with the operations of `edge_from_uniform_tile` and its siblings.
//! Designed in blood/effects/35_voronize.

use super::lanes::{Lanes, WIDTH};
use super::SCATTER_SUBDIV;

/// Bins per block side at most.
const SUBDIV: usize = SCATTER_SUBDIV as usize;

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

/// More sites than a box can have within reach.
const CAP: usize = 1024;

/// A place for list entries past the last one: farther away than any site, but
/// still good for products.
const FAR: f32 = 1e9;

/// A bin's number among the bits of ordinary floats: these can be compared and
/// picked together with the distances.
#[inline(always)]
fn id(bin: usize) -> f32 {
    f32::from_bits(1f32.to_bits() + bin as u32)
}
#[inline(always)]
fn bin_of(id: f32) -> u32 {
    id.to_bits() - 1f32.to_bits()
}

/// The lists for one box: the sites within reach in the order in which ties are
/// decided, and which of them can be nearest or have an edge that matters.
pub struct Lists {
    x: [f32; CAP],
    y: [f32; CAP],
    /// Their blocks.
    bx: [f32; CAP],
    by: [f32; CAP],
    /// Their bins, as `id` has them.
    id: [f32; CAP],
    near: [u32; CAP],
    nears: usize,
    edge: [u32; CAP],
    edges: usize,
    /// Some pixel of the box does not see all of the sites.
    partly: bool,
}

impl Lists {
    pub const EMPTY: Self = Self {
        x: [0.0; CAP],
        y: [0.0; CAP],
        bx: [0.0; CAP],
        by: [0.0; CAP],
        id: [0.0; CAP],
        near: [0; CAP],
        nears: 0,
        edge: [0; CAP],
        edges: 0,
        partly: false,
    };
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
    unsafe fn edge(&self, metric: bool, s: &Lists, k: usize) -> (L, L) {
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

/// A box of pixels from `at` on, of the size `size`, in search units.
struct Extent {
    at: [f32; 2],
    size: [f32; 2],
    /// 1 / cell size for the normalized search.
    scale: Option<[f32; 2]>,
}

impl Extent {
    /// How far the box is on the side of site `m` of the edge to the sites `k`
    /// at least, and the square of the length that is to be divided by, both as
    /// `Place::edge` has them; the squared distance of the sites.
    #[inline(always)]
    unsafe fn bound<L: Lanes>(&self, m: [f32; 2], k: [L; 2]) -> (L, L, L) {
        let zero = L::splat(0.0);
        let half = L::splat(0.5);
        let mut over = [zero; 2];
        let mut e = [zero; 2];
        for i in 0..2 {
            e[i] = k[i].sub(L::splat(m[i]));
            let to_k = k[i].sub(L::splat(self.at[i]));
            let middle = half.mul(to_k.add(L::splat(m[i] - self.at[i])));
            let widest = e[i].mul(L::splat(self.size[i])).max(zero);
            over[i] = e[i].mul(middle).sub(widest);
        }
        let over = over[0].add(over[1]);
        let apart = e[0].mul(e[0]).add(e[1].mul(e[1]));
        let Some(scale) = self.scale else {
            return (over, apart, apart);
        };
        let qx = e[0].mul(L::splat(scale[0]));
        let qy = e[1].mul(L::splat(scale[1]));
        (over, qx.mul(qx).add(qy.mul(qy)), apart)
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
        let reach2 = L::splat(reach * reach);
        // Pixels see the blocks around their own. The columns start with a block.
        let block = |g: i32| g >> self.block.trailing_zeros();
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
        // Bins per block side: 1 or 4.
        let k = self.block as usize;
        let shift = self.block.trailing_zeros();
        let c0 = cols.start >> shift << shift;
        if cols.end <= c0 || cols.end - c0 > 56 {
            return Listed::Unsafe;
        }
        let (first_bx, first_by) = (block(self.first.0), block(self.first.1));
        let (mut bx0, mut bx1) = (i32::MAX, i32::MIN);
        let (mut by0, mut by1) = (i32::MAX, i32::MIN);
        let mut n = 0;
        let mut close = false;
        // Row by row which sites are within reach, then block by block, the bins
        // of each by rows: the order in which ties are decided.
        let mut r = rows.start;
        while r < rows.end {
            let q = r >> shift;
            let end = ((q + 1) << shift).min(rows.end);
            let mut hits = [0u64; SUBDIV];
            let mut any = 0;
            for (hits, r) in hits.iter_mut().zip(r..end) {
                let at = r * self.stride;
                for c in (c0..cols.end).step_by(WIDTH) {
                    let (sx, sy) = (L::load(&self.x, at + c), L::load(&self.y, at + c));
                    let (dx, dy) = (gap(sx, x0, x1), gap(sy, y0, y1));
                    let d2 = dx.mul(dx).add(dy.mul(dy));
                    *hits |= u64::from(d2.le(reach2).bits()) << (c - c0);
                }
                *hits &= (1 << (cols.end - c0)) - 1;
                any |= *hits;
            }
            let by = first_by + q as i32;
            if any != 0 {
                (by0, by1) = (by0.min(by), by1.max(by));
            }
            while any != 0 {
                let at = any.trailing_zeros() as usize >> shift << shift;
                let mask = ((1u64 << k) - 1) << at;
                any &= !mask;
                let bx = first_bx + ((c0 + at) >> shift) as i32;
                (bx0, bx1) = (bx0.min(bx), bx1.max(bx));
                for (hits, r) in hits.iter().zip(r..end) {
                    let mut hits = hits & mask;
                    while hits != 0 {
                        let bin = r * self.stride + c0 + hits.trailing_zeros() as usize;
                        hits &= hits - 1;
                        if n == CAP - WIDTH {
                            return Listed::Unsafe;
                        }
                        close |= self.close[bin];
                        lists.x[n] = self.x[bin];
                        lists.y[n] = self.y[bin];
                        lists.bx[n] = bx as f32;
                        lists.by[n] = by as f32;
                        lists.id[n] = id(bin);
                        n += 1;
                    }
                }
            }
            r = end;
        }
        if close || n == 0 {
            return Listed::Unsafe;
        }
        lists.x[n..n + WIDTH].fill(FAR);
        lists.y[n..n + WIDTH].fill(FAR);
        // The site with the smallest farthest pixel, and those it does not beat
        // for all of the box: these can be nearest.
        let (mut best, mut least) = (0, f32::INFINITY);
        for i in (0..n).step_by(WIDTH) {
            let dx = far(L::load(&lists.x, i), x0, x1);
            let dy = far(L::load(&lists.y, i), y0, y1);
            let d = dx.mul(dx).add(dy.mul(dy));
            if d.lt(L::splat(least)).bits() != 0 {
                let mut lanes = [0.0; WIDTH];
                d.store(&mut lanes);
                for (lane, &d) in lanes.iter().enumerate() {
                    if d < least {
                        (best, least) = (i + lane, d);
                    }
                }
            }
        }
        let extent = Extent {
            at: [x0, y0],
            size: [x1 - x0, y1 - y0],
            scale: self.metric.map(|(cx, cy)| [1.0 / cx, 1.0 / cy]),
        };
        let best = [lists.x[best], lists.y[best]];
        lists.nears = 0;
        for i in (0..n).step_by(WIDTH) {
            let k = [L::load(&lists.x, i), L::load(&lists.y, i)];
            let (over, _, apart) = extent.bound(best, k);
            let room = L::splat(1e-4 * least).add(L::splat(1e-5).mul(apart));
            let mut maybe = over.le(room).bits();
            while maybe != 0 {
                lists.near[lists.nears] = i as u32 + maybe.trailing_zeros();
                lists.nears += 1;
                maybe &= maybe - 1;
            }
        }
        // The sites whose edge with one of those comes nearer than the limit.
        lists.edges = 0;
        if limit > 0.0 {
            let to = limit * 1.01 + 0.01;
            let room = L::splat(to * to);
            let zero = L::splat(0.0);
            for i in (0..n).step_by(WIDTH) {
                let k = [L::load(&lists.x, i), L::load(&lists.y, i)];
                let mut maybe = 0;
                for &m in &lists.near[..lists.nears] {
                    let m = [lists.x[m as usize], lists.y[m as usize]];
                    let (over, len2, apart) = extent.bound(m, k);
                    let away = zero.le(over).and(room.mul(len2).le(over.mul(over)));
                    maybe |= zero.lt(apart).except(away).bits();
                }
                while maybe != 0 {
                    lists.edge[lists.edges] = i as u32 + maybe.trailing_zeros();
                    lists.edges += 1;
                    maybe &= maybe - 1;
                }
            }
        }
        let (cols, rows) = (&b.cols.block, &b.rows.block);
        lists.partly = cols[b.x + WIDTH - 1] - bx0 as f32 > 2.0
            || bx1 as f32 - cols[b.x] > 2.0
            || rows[b.y.end - 1] - by0 as f32 > 2.0
            || by1 as f32 - rows[b.y.start] > 2.0;
        if lists.nears == 1 && lists.edges == 0 {
            return Listed::One(bin_of(lists.id[lists.near[0] as usize]));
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
        let s = lists;
        let zero = L::splat(0.0);
        let px = L::load(&b.cols.at, b.x);
        let py = b.rows.at[y];
        let mut best = L::splat(1e30);
        let (mut site, mut mx, mut my) = (L::splat(id(0)), zero, zero);
        let (mut nx, mut ny) = (zero, zero);
        for &k in &s.near[..s.nears] {
            let k = k as usize;
            let (sx, sy) = (*s.x.get_unchecked(k), *s.y.get_unchecked(k));
            let dx = L::splat(sx).sub(px);
            let dy = sy - py;
            let d = dx.mul(dx).add(L::splat(dy * dy));
            let less = d.lt(best);
            best = less.pick(d, best);
            site = less.pick(L::splat(*s.id.get_unchecked(k)), site);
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
        found.site = lanes.map(bin_of);
        if s.edges == 0 {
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
        for k in s.edge[..s.edges].iter().map(|&k| k as usize) {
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
        for k in s.edge[..s.edges].iter().map(|&k| k as usize) {
            if lists.partly && (s.by[k] - row).abs() > 2.0 {
                continue;
            }
            let (over, len2) = at.edge(self.metric.is_some(), s, k);
            let id = L::splat(*s.id.get_unchecked(k));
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
        found.other = lanes.map(bin_of);
        least.store(&mut found.border);
        found.edge = least.lt(L::splat(limit)).bits();
        found
    }
}
