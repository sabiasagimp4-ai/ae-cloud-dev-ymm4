//! Vectorizing a region map.
//!
//! 1. The boundaries between regions (and between a region and the outside of
//!    the image) are the unit edges of the pixel lattice. They are followed
//!    into **chains**: runs of edges between lattice vertices where three or
//!    more boundary edges meet. A chain is shared by the two regions on its
//!    sides, so neighbours never get a gap or an overlap from tracing.
//! 2. Each chain is simplified and fitted once (Douglas-Peucker importance
//!    ranking, then Bezier handles), and both neighbours use the same anchors.
//! 3. Each region's outer contour is stitched from its chains.
//!
//! Direction convention (y down): every boundary edge is directed so that the
//! region with the smaller id is on its left; the outside is `NONE`, the
//! largest id. Directions: 0 = +x, 1 = +y, 2 = -x, 3 = -y.

use std::sync::atomic::{AtomicU8, Ordering};

use ae_plugin_kit::parallel::{new_rows, par_map};
use ae_plugin_kit::pool::pieces;

use super::kernels;
use super::regions::NONE;

pub type Pt = [f64; 2];

/// An anchor with its two handles as offsets from the anchor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    pub p: Pt,
    pub hin: Pt,
    pub hout: Pt,
}

#[derive(Clone, Debug)]
pub struct Chain {
    /// Region on the left / right of the travel direction (`NONE` = outside).
    pub left: u32,
    pub right: u32,
    /// Lattice vertices. A closed loop does not repeat its first vertex.
    pub pts: Vec<(i32, i32)>,
    /// A closed loop with no junction on it.
    pub closed: bool,
    pub start_v: u32,
    pub first_dir: u8,
    pub end_v: u32,
    pub last_dir: u8,
    /// Which junctions (in raster order) an open chain runs between.
    pub start_j: u32,
    pub end_j: u32,
    /// Sum of `x_i * y_j - x_j * y_i` over the chain's edges.
    pub cross: i64,
    /// Where the chain's first and last point are drawn. The lattice vertices
    /// unless `collapse_clusters` moved them.
    pub start_pos: Pt,
    pub end_pos: Pt,
    /// A short chain whose two ends were pulled together: it draws nothing.
    pub collapsed: bool,
    /// Fitted anchors (a closed loop repeats its first anchor at the end).
    pub anchors: Vec<Anchor>,
}

const DX: [i32; 4] = [1, 0, -1, 0];
const DY: [i32; 4] = [0, 1, 0, -1];

/// Three or more boundary edges meet at the vertex (see `kernels::corner_row`).
const JUNCTION: u8 = 16;

/// Follow all region boundaries of the component map `comp` into chains: first
/// those that start at a junction, then the closed loops without one, each in
/// raster order of the start.
pub fn trace(comp: &[u32], w: usize, h: usize, workers: usize) -> Vec<Chain> {
    let vw = w + 1;
    let workers = workers.max(1);
    let per = (h + 1).div_ceil(pieces(workers));
    // Per lattice vertex the boundary edges that leave it, and whether it is a
    // junction.
    // SAFETY: every element is written, none is read.
    let mut flags: Vec<u8> = unsafe {
        new_rows(vw * (h + 1), vw, per, workers, |first, chunk| {
            // The rows above and below the vertices, with the outside around.
            let mut rows = [vec![NONE; w + 2], vec![NONE; w + 2]];
            if first > 0 {
                rows[1][1..=w].copy_from_slice(&comp[(first - 1) * w..][..w]);
            }
            for (y, line) in (first..).zip(chunk.chunks_mut(vw)) {
                rows.swap(0, 1);
                if y < h {
                    rows[1][1..=w].copy_from_slice(&comp[y * w..][..w]);
                } else {
                    rows[1].fill(NONE);
                }
                kernels::corner_row(&rows[0], &rows[1], line);
            }
        })
    };
    let starts: Vec<Vec<u32>> = par_map((h + 1).div_ceil(per), workers, |b| {
        let from = b * per * vw;
        let to = ((b + 1) * per * vw).min(flags.len());
        let mut out = Vec::new();
        find_flags(&flags[from..to], JUNCTION, |i| out.push((from + i) as u32));
        out
    });
    let junctions = starts.concat();
    let mut row_first = vec![0u32; h + 2];
    for &v in &junctions {
        row_first[v as usize / vw + 1] += 1;
    }
    for y in 0..=h {
        row_first[y + 1] += row_first[y];
    }
    // SAFETY: same layout, and the bytes are only used through this until the
    // last use of it.
    let cells =
        unsafe { std::slice::from_raw_parts(flags.as_mut_ptr().cast::<AtomicU8>(), flags.len()) };
    let walk = Walk {
        comp,
        flags: cells,
        w,
        h,
        junctions: &junctions,
        row_first: &row_first,
    };
    // Every boundary edge belongs to one chain, so the chains that leave the
    // junctions can be followed side by side.
    let block = junctions.len().div_ceil(8 * pieces(workers)).max(64);
    let parts = par_map(junctions.len().div_ceil(block), workers, |b| {
        let first = b * block;
        let mut out = Vec::new();
        for (j, &v) in (first..).zip(junctions[first..].iter().take(block)) {
            let dirs = cells[v as usize].load(Ordering::Relaxed);
            for d in (0..4u8).filter(|d| dirs >> d & 1 == 1) {
                out.push(walk.follow(v, d, Some(j as u32)));
            }
        }
        out
    });
    let mut chains = Vec::with_capacity(parts.iter().map(Vec::len).sum::<usize>() + 1024);
    for p in parts {
        chains.extend(p);
    }
    // What is left are loops; only their first vertex is known.
    let mut at = 0;
    while let Some(v) = walk.next_loop(at) {
        let d = cells[v].load(Ordering::Relaxed).trailing_zeros() as u8;
        chains.push(walk.follow(v as u32, d, None));
        at = v;
    }
    chains
}

/// Calls `found` with the places of all bytes that have a bit of `mask`.
fn find_flags(bytes: &[u8], mask: u8, mut found: impl FnMut(usize)) {
    let wide = u64::from_ne_bytes([mask; 8]);
    let words = bytes.chunks_exact(8);
    let tail = bytes.len() - words.remainder().len();
    for (i, word) in words.enumerate() {
        if u64::from_ne_bytes(word.try_into().expect("eight bytes")) & wide != 0 {
            for (k, _) in word.iter().enumerate().filter(|(_, &b)| b & mask != 0) {
                found(8 * i + k);
            }
        }
    }
    for (k, _) in (tail..).zip(&bytes[tail..]).filter(|(_, &b)| b & mask != 0) {
        found(k);
    }
}

struct Walk<'a> {
    comp: &'a [u32],
    /// Per vertex: the edges that leave it and `JUNCTION`; 0 once a chain has
    /// run through it. No two chains visit the same vertex other than a
    /// junction, and those stay as they are.
    flags: &'a [AtomicU8],
    w: usize,
    h: usize,
    junctions: &'a [u32],
    row_first: &'a [u32],
}

impl Walk<'_> {
    /// The first vertex from `at` on that no chain has run through.
    fn next_loop(&self, mut at: usize) -> Option<usize> {
        let open = |i: usize| {
            let f = self.flags[i].load(Ordering::Relaxed);
            f != 0 && f & JUNCTION == 0
        };
        while at < self.flags.len() {
            if at + 8 <= self.flags.len() {
                let word: [u8; 8] =
                    std::array::from_fn(|k| self.flags[at + k].load(Ordering::Relaxed));
                if u64::from_ne_bytes(word) == 0 {
                    at += 8;
                    continue;
                }
            }
            if open(at) {
                return Some(at);
            }
            at += 1;
        }
        None
    }

    fn region(&self, x: i32, y: i32) -> u32 {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h {
            NONE
        } else {
            self.comp[y as usize * self.w + x as usize]
        }
    }

    fn junction_at(&self, v: usize) -> u32 {
        let y = v / (self.w + 1);
        let (a, b) = (self.row_first[y] as usize, self.row_first[y + 1] as usize);
        (a + self.junctions[a..b].partition_point(|&j| (j as usize) < v)) as u32
    }

    /// The chain that leaves vertex `v0` in direction `d0`. `junction`: which
    /// one `v0` is, if any.
    fn follow(&self, v0: u32, d0: u8, junction: Option<u32>) -> Chain {
        let vw = self.w + 1;
        let v0 = v0 as usize;
        let (x0, y0) = ((v0 % vw) as i32, (v0 / vw) as i32);
        let (left, right) = {
            let (tl, tr) = ((x0 - 1, y0 - 1), (x0, y0 - 1));
            let (bl, br) = ((x0 - 1, y0), (x0, y0));
            let (a, b) = match d0 {
                0 => (tr, br),
                1 => (br, bl),
                2 => (bl, tl),
                _ => (tl, tr),
            };
            (self.region(a.0, a.1), self.region(b.0, b.1))
        };
        let step = [1isize, vw as isize, -1, -(vw as isize)];
        let mut pts = Vec::with_capacity(16);
        pts.push((x0, y0));
        let (mut v, mut d) = (v0, d0);
        let (mut x, mut y) = (x0, y0);
        let mut cross = 0i64;
        if junction.is_none() {
            self.flags[v0].store(0, Ordering::Relaxed);
        }
        loop {
            // `x0 * y1 - x1 * y0` of a unit step.
            let (dx, dy) = (DX[d as usize], DY[d as usize]);
            cross += x as i64 * dy as i64 - dx as i64 * y as i64;
            (x, y) = (x + dx, y + dy);
            v = v.wrapping_add_signed(step[d as usize]);
            pts.push((x, y));
            if v == v0 {
                break;
            }
            let out = self.flags[v].load(Ordering::Relaxed);
            if out & JUNCTION != 0 {
                break;
            }
            debug_assert_eq!(out.count_ones(), 1);
            self.flags[v].store(0, Ordering::Relaxed);
            d = out.trailing_zeros() as u8;
        }
        // A loop through a junction keeps its closing point (it is a vertex
        // the other chains meet at); a loop with no junction does not repeat it.
        if junction.is_none() {
            pts.pop();
        }
        Chain {
            left,
            right,
            pts,
            closed: junction.is_none(),
            start_v: v0 as u32,
            first_dir: d0,
            end_v: v as u32,
            last_dir: d,
            start_j: junction.unwrap_or(NONE),
            end_j: junction.map_or(NONE, |_| self.junction_at(v)),
            cross,
            start_pos: [x0 as f64, y0 as f64],
            end_pos: [x as f64, y as f64],
            collapsed: false,
            anchors: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Simplification and Bezier handles
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct FitParams<'a> {
    /// Douglas-Peucker tolerance in pixels.
    pub eps: f64,
    /// Fraction of the anchors to keep (1 = all that the tolerance leaves).
    pub keep: f64,
    /// Bezier handles (true) or straight segments (false).
    pub smooth: bool,
    /// Image size in pixels (its corners are always kept).
    pub size: (i32, i32),
    /// Edge strength of the picture, and how far (pixels) a smoothed chain
    /// point may move along its normal onto the strongest edge (0 = never).
    pub edges: Option<&'a EdgeField>,
    pub snap: f64,
}

/// Colour gradient strength at the pixel corners (the lattice the chains run
/// on): squared differences across each 2x2 block, summed over R, G and B.
pub struct EdgeField {
    w: usize,
    h: usize,
    g: Vec<f32>,
}

impl EdgeField {
    pub fn new(img: &ae_plugin_kit::image::Image) -> Self {
        let (iw, ih) = (img.width, img.height);
        let (w, h) = (iw + 1, ih + 1);
        let mut g = vec![0.0f32; w * h];
        if iw > 0 && ih > 0 {
            let px = |x: usize, y: usize| {
                let v = img.pixels[y.min(ih - 1) * iw + x.min(iw - 1)];
                [
                    v[0].clamp(0.0, 1.0),
                    v[1].clamp(0.0, 1.0),
                    v[2].clamp(0.0, 1.0),
                ]
            };
            for y in 0..h {
                for x in 0..w {
                    let (x0, y0) = (x.saturating_sub(1), y.saturating_sub(1));
                    let (a, b, c, d) = (px(x0, y0), px(x, y0), px(x0, y), px(x, y));
                    let mut s = 0.0;
                    for k in 0..3 {
                        let gx = (b[k] + d[k] - a[k] - c[k]) * 0.5;
                        let gy = (c[k] + d[k] - a[k] - b[k]) * 0.5;
                        s += gx * gx + gy * gy;
                    }
                    g[y * w + x] = s;
                }
            }
        }
        Self { w, h, g }
    }

    /// Bilinear between the corners; 0 outside the picture.
    fn at(&self, p: Pt) -> f32 {
        let (x, y) = (p[0], p[1]);
        if !(x >= 0.0 && y >= 0.0 && x <= (self.w - 1) as f64 && y <= (self.h - 1) as f64) {
            return 0.0;
        }
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let g = |x: usize, y: usize| self.g[y * self.w + x];
        let top = g(x0, y0) + (g(x1, y0) - g(x0, y0)) * fx;
        let bot = g(x0, y1) + (g(x1, y1) - g(x0, y1)) * fx;
        top + (bot - top) * fy
    }
}

/// Weakest edge (squared colour difference) a point is snapped to.
const SNAP_MIN_EDGE: f32 = 1e-3;
const SNAP_STEP: f64 = 0.25;
/// How much (relative) a peak must stand above its neighbouring samples.
const SNAP_PEAK: f32 = 0.02;

/// Local edge snapping: every free point looks along its normal, up to `r`
/// pixels each way, for the strongest edge of the picture and moves there
/// (to the vertex of a parabola through the best sample and its neighbours).
/// A peak at the end of the search range (the edge is farther away, or there
/// is none) moves nothing. The offsets are smoothed along the chain so the
/// path stays calm. Fixed points (ends, corners, the border) do not move, so
/// both regions sharing the chain still meet exactly.
fn snap_to_edges(ext: &mut [Pt], closed: bool, fixed: &[bool], field: &EdgeField, r: f64) {
    let m = ext.len();
    let n = if closed { m - 1 } else { m };
    let steps = (r / SNAP_STEP).round() as i64;
    if n < 3 || steps < 1 {
        return;
    }
    let idx = |i: i64| -> Option<usize> {
        if closed {
            Some(i.rem_euclid(n as i64) as usize)
        } else if i >= 0 && i < n as i64 {
            Some(i as usize)
        } else {
            None
        }
    };
    let mut off = vec![0.0f64; n];
    let mut normal = vec![[0.0f64; 2]; n];
    for i in 0..n {
        if fixed[i] {
            continue;
        }
        let (Some(a), Some(b)) = (idx(i as i64 - 1), idx(i as i64 + 1)) else {
            continue;
        };
        let t = [ext[b][0] - ext[a][0], ext[b][1] - ext[a][1]];
        let len = (t[0] * t[0] + t[1] * t[1]).sqrt();
        if len < 1e-9 {
            continue;
        }
        let nv = [-t[1] / len, t[0] / len];
        normal[i] = nv;
        let vals: Vec<f32> = (-steps..=steps)
            .map(|k| {
                let d = k as f64 * SNAP_STEP;
                field.at([ext[i][0] + nv[0] * d, ext[i][1] + nv[1] * d])
            })
            .collect();
        // The nearest local maximum, not the strongest one: across a thin
        // line the other side of the line is a strong edge too.
        let mut best: Option<usize> = None;
        for j in 1..vals.len() - 1 {
            let v = vals[j];
            // A clear peak only: between two close edges (both sides of a
            // thin line) the field is a plateau and nothing should move.
            let side = vals[j - 1].max(vals[j + 1]);
            if v < SNAP_MIN_EDGE || v < vals[j - 1] || v < vals[j + 1] || v - side < SNAP_PEAK * v {
                continue;
            }
            let dj = (j as i64 - steps).abs();
            if best.is_none_or(|b| {
                let db = (b as i64 - steps).abs();
                dj < db || (dj == db && v > vals[b])
            }) {
                best = Some(j);
            }
        }
        let Some(best) = best else {
            continue;
        };
        let (l, c, rr) = (
            vals[best - 1] as f64,
            vals[best] as f64,
            vals[best + 1] as f64,
        );
        let den = l - 2.0 * c + rr;
        let frac = if den < 0.0 {
            (0.5 * (l - rr) / den).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        off[i] = ((best as i64 - steps) as f64 + frac) * SNAP_STEP;
    }
    for i in 0..n {
        if fixed[i] {
            continue;
        }
        let get = |j: i64| idx(j).map_or(0.0, |j| off[j]);
        let o = ((get(i as i64 - 1) + 2.0 * off[i] + get(i as i64 + 1)) * 0.25).clamp(-r, r);
        ext[i] = [ext[i][0] + normal[i][0] * o, ext[i][1] + normal[i][1] * o];
    }
    if closed {
        ext[m - 1] = ext[0];
    }
}

/// Below this tolerance the lattice is followed point by point (the curve
/// fit would only add noise).
const MIN_FIT_EPS: f64 = 0.5;

/// A turn sharper than this (cos of the turning angle) stays a corner.
const CORNER_COS: f64 = 0.5;

pub fn seg_dist(p: Pt, a: Pt, b: Pt) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (qx, qy) = (a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
    (qx * qx + qy * qy).sqrt()
}

/// Douglas-Peucker importance of every point: the distance at which it was
/// chosen (forced points are infinite).
fn importance(pts: &[Pt], forced: &[usize], ranges: &[(usize, usize)]) -> Vec<f64> {
    let mut imp = vec![0.0; pts.len()];
    for &i in forced {
        imp[i] = f64::INFINITY;
    }
    let mut stack: Vec<(usize, usize)> = ranges.to_vec();
    while let Some((lo, hi)) = stack.pop() {
        if hi - lo < 2 {
            continue;
        }
        let mut best = lo + 1;
        let mut best_d = -1.0;
        for i in lo + 1..hi {
            let d = seg_dist(pts[i], pts[lo], pts[hi]);
            if d > best_d {
                best_d = d;
                best = i;
            }
        }
        imp[best] = best_d;
        stack.push((lo, best));
        stack.push((best, hi));
    }
    imp
}

/// Anchors of a closed polygon: its corners, with smooth handles where the
/// outline turns gently (`smooth`) and straight segments otherwise.
pub fn polygon_anchors(pts: &[Pt], smooth: bool) -> Vec<Anchor> {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let (hin, hout) = handles_with(
                pts[i],
                Some(pts[(i + n - 1) % n]),
                Some(pts[(i + 1) % n]),
                smooth,
                POLYGON_SMOOTH_COS,
            );
            Anchor {
                p: pts[i],
                hin,
                hout,
            }
        })
        .collect()
}

/// A polygon's corner is only smoothed if it bends by less than about 25
/// degrees: the round end of a stroke stays a corner, its long sides curve.
const POLYGON_SMOOTH_COS: f64 = 0.9;

fn handles(a: Pt, prev: Option<Pt>, next: Option<Pt>, smooth: bool) -> (Pt, Pt) {
    handles_with(a, prev, next, smooth, CORNER_COS)
}

fn handles_with(a: Pt, prev: Option<Pt>, next: Option<Pt>, smooth: bool, min_cos: f64) -> (Pt, Pt) {
    let to = |q: Pt| [q[0] - a[0], q[1] - a[1]];
    let third = |v: Pt| [v[0] / 3.0, v[1] / 3.0];
    let lin_in = prev.map_or([0.0, 0.0], |p| third(to(p)));
    let lin_out = next.map_or([0.0, 0.0], |n| third(to(n)));
    if !smooth {
        return (lin_in, lin_out);
    }
    if let (Some(p), Some(n)) = (prev, next) {
        let (u, v) = (to(p), to(n));
        let (lu, lv) = (
            (u[0] * u[0] + u[1] * u[1]).sqrt(),
            (v[0] * v[0] + v[1] * v[1]).sqrt(),
        );
        if lu > 0.0 && lv > 0.0 {
            let din = [-u[0] / lu, -u[1] / lu];
            let dout = [v[0] / lv, v[1] / lv];
            if din[0] * dout[0] + din[1] * dout[1] >= min_cos {
                let t = [din[0] + dout[0], din[1] + dout[1]];
                let lt = (t[0] * t[0] + t[1] * t[1]).sqrt();
                if lt > 0.0 {
                    let t = [t[0] / lt, t[1] / lt];
                    return (
                        [-t[0] * lu / 3.0, -t[1] * lu / 3.0],
                        [t[0] * lv / 3.0, t[1] * lv / 3.0],
                    );
                }
            }
        }
    }
    (lin_in, lin_out)
}

/// Simplify and fit one chain.
pub fn fit(chain: &Chain, p: &FitParams) -> Vec<Anchor> {
    let mut ext: Vec<Pt> = chain
        .pts
        .iter()
        .map(|&(x, y)| [x as f64, y as f64])
        .collect();
    if chain.closed {
        ext.push(ext[0]);
    } else if ext.len() >= 2 {
        let last = ext.len() - 1;
        ext[0] = chain.start_pos;
        ext[last] = chain.end_pos;
    }
    let m = ext.len();
    if m < 2 {
        return Vec::new();
    }
    if chain.collapsed {
        let a = Anchor {
            p: ext[0],
            hin: [0.0; 2],
            hout: [0.0; 2],
        };
        return vec![a, a];
    }
    // Points that always stay: the ends, the far point of a closed loop (so it
    // has something to split at) and the corners of the image, which a
    // tolerance must never cut off.
    let mut forced: Vec<usize> = vec![0, m - 1];
    if chain.closed {
        let mut mid = 1;
        let mut far = -1.0;
        for (i, q) in ext.iter().enumerate().take(m - 1).skip(1) {
            let d = (q[0] - ext[0][0]).powi(2) + (q[1] - ext[0][1]).powi(2);
            if d > far {
                far = d;
                mid = i;
            }
        }
        forced.push(mid);
    }
    let (bw, bh) = (p.size.0 as f64, p.size.1 as f64);
    for (i, q) in ext.iter().enumerate() {
        if (q[0] == 0.0 || q[0] == bw) && (q[1] == 0.0 || q[1] == bh) {
            forced.push(i);
        }
    }
    forced.sort_unstable();
    forced.dedup();
    if p.smooth && p.eps >= MIN_FIT_EPS {
        // Take the lattice's stair steps out first (corners, ends and the
        // image border stay where they are); the chain is shared by both
        // neighbours, so they still meet exactly.
        let mut fixed = vec![false; m];
        for &i in &forced {
            fixed[i] = true;
        }
        for i in corner_points(&ext, chain.closed) {
            fixed[i] = true;
        }
        for (i, q) in ext.iter().enumerate() {
            fixed[i] |= q[0] == 0.0 || q[0] == bw || q[1] == 0.0 || q[1] == bh;
        }
        let mut ext = taubin(&ext, chain.closed, &fixed);
        if let Some(field) = p.edges.filter(|_| p.snap > 0.0) {
            snap_to_edges(&mut ext, chain.closed, &fixed, field, p.snap);
        }
        return fit_curves(chain, &ext, forced, p);
    }
    let ranges: Vec<(usize, usize)> = forced.windows(2).map(|w| (w[0], w[1])).collect();
    let imp = importance(&ext, &forced, &ranges);
    let mut cand: Vec<usize> = (0..m).filter(|&i| imp[i] >= p.eps).collect();
    let loop_like = chain.closed || chain.start_v == chain.end_v;
    let min_keep = if loop_like { 4 } else { 2 };
    // Forced points (infinite importance) are never dropped.
    let n_forced = cand.iter().filter(|&&i| imp[i].is_infinite()).count();
    let target = ((cand.len() as f64 * p.keep.clamp(0.0, 1.0)).ceil() as usize)
        .max(min_keep.min(cand.len()))
        .max(n_forced);
    if target < cand.len() {
        cand.sort_unstable_by(|&a, &b| imp[b].total_cmp(&imp[a]).then(a.cmp(&b)));
        cand.truncate(target);
        cand.sort_unstable();
    }
    let pos: Vec<Pt> = cand.iter().map(|&i| ext[i]).collect();
    let k = pos.len();
    (0..k)
        .map(|i| {
            let prev = if i > 0 {
                Some(pos[i - 1])
            } else if chain.closed && k >= 3 {
                Some(pos[k - 2])
            } else {
                None
            };
            let next = if i + 1 < k {
                Some(pos[i + 1])
            } else if chain.closed && k >= 3 {
                Some(pos[1])
            } else {
                None
            };
            let (hin, hout) = handles(pos[i], prev, next, p.smooth);
            Anchor {
                p: pos[i],
                hin,
                hout,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Clusters of junctions
// ---------------------------------------------------------------------------

/// Several junctions a few pixels apart (where noise makes many tiny regions
/// meet) leave a cluster of anchors. Short chains between two junctions are
/// contracted: the junctions are drawn at the centre of their cluster and the
/// chain between them draws nothing. Every chain ending at a junction moves
/// with it, and a chain is shared by its two regions, so no gap opens. A
/// cluster never grows wider than `radius`, and junctions on the image border
/// stay where they are.
pub fn collapse_clusters(chains: &mut [Chain], radius: f64, size: (usize, usize)) {
    if radius <= 0.0 {
        return;
    }
    let (w, h) = (size.0 as f64, size.1 as f64);
    let on_border = |p: Pt| p[0] <= 0.0 || p[0] >= w || p[1] <= 0.0 || p[1] >= h;
    let count = chains
        .iter()
        .filter(|c| !c.closed)
        .map(|c| c.start_j.max(c.end_j) as usize + 1)
        .max()
        .unwrap_or(0);
    let mut parent: Vec<u32> = (0..count as u32).collect();
    // Bounding box of each cluster root: (min x, min y, max x, max y).
    let mut bbox = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); count];
    // A chain is made of unit steps, so its length is their number.
    let mut order: Vec<(usize, usize)> = Vec::new();
    for (i, c) in chains.iter().enumerate().filter(|(_, c)| !c.closed) {
        for (j, p) in [(c.start_j, c.start_pos), (c.end_j, c.end_pos)] {
            bbox[j as usize] = (p[0], p[1], p[0], p[1]);
        }
        let len = c.pts.len() - 1;
        if c.start_j != c.end_j && len as f64 <= radius {
            order.push((len, i));
        }
    }
    fn find(parent: &mut [u32], mut v: u32) -> u32 {
        while parent[v as usize] != v {
            let up = parent[parent[v as usize] as usize];
            parent[v as usize] = up;
            v = up;
        }
        v
    }
    order.sort_unstable();
    for (_, i) in order {
        let c = &chains[i];
        if on_border(c.start_pos) || on_border(c.end_pos) {
            continue;
        }
        let ra = find(&mut parent, c.start_j);
        let rb = find(&mut parent, c.end_j);
        if ra == rb {
            continue;
        }
        let (a, b) = (bbox[ra as usize], bbox[rb as usize]);
        let m = (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3));
        if (m.2 - m.0).max(m.3 - m.1) > radius {
            continue;
        }
        let (keep, drop) = (ra.min(rb), ra.max(rb));
        parent[drop as usize] = keep;
        bbox[keep as usize] = m;
    }
    for c in chains.iter_mut().filter(|c| !c.closed) {
        let (ra, rb) = (find(&mut parent, c.start_j), find(&mut parent, c.end_j));
        // A junction in no cluster stays: the centre of its box is itself.
        let centre = |r: u32| {
            let b = bbox[r as usize];
            [(b.0 + b.2) * 0.5, (b.1 + b.3) * 0.5]
        };
        c.start_pos = centre(ra);
        c.end_pos = centre(rb);
        c.collapsed = ra == rb && c.start_j != c.end_j;
    }
}

// ---------------------------------------------------------------------------
// Curve fitting (Schneider's algorithm, from the published description)
// ---------------------------------------------------------------------------

/// Points either side that give a direction (a staircase has none at one step).
const WIN: usize = 4;

fn vsub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}
fn vdot(a: Pt, b: Pt) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn vunit(a: Pt) -> Pt {
    let l = vdot(a, a).sqrt();
    if l > 1e-12 {
        [a[0] / l, a[1] / l]
    } else {
        [0.0, 0.0]
    }
}

/// Point `i` of the chain (indices wrap on a closed loop, clamp on an open one).
fn at(ext: &[Pt], i: isize, closed: bool) -> Pt {
    let m = ext.len() as isize;
    if closed {
        let n = m - 1;
        ext[i.rem_euclid(n) as usize]
    } else {
        ext[i.clamp(0, m - 1) as usize]
    }
}

/// Indices where the path turns by more than 60 degrees over `WIN` points
/// either side (the local sharpest ones).
fn corner_points(ext: &[Pt], closed: bool) -> Vec<usize> {
    let m = ext.len();
    let n = if closed { m - 1 } else { m };
    if n < 2 * WIN + 1 && !closed {
        return Vec::new();
    }
    let w = WIN as isize;
    let cos_at = |i: usize| -> f64 {
        let i = i as isize;
        let (p, c, q) = (
            at(ext, i - w, closed),
            at(ext, i, closed),
            at(ext, i + w, closed),
        );
        let (a, b) = (vunit(vsub(c, p)), vunit(vsub(q, c)));
        vdot(a, b)
    };
    let range: Vec<usize> = if closed {
        (0..n).collect()
    } else {
        (WIN..n.saturating_sub(WIN)).collect()
    };
    let cos: Vec<f64> = range.iter().map(|&i| cos_at(i)).collect();
    let mut out = Vec::new();
    for (k, &i) in range.iter().enumerate() {
        if cos[k] >= CORNER_COS {
            continue;
        }
        // Keep only the sharpest within the window (first on a tie).
        let better = (1..=WIN).all(|d| {
            let lo = if k >= d {
                Some(cos[k - d])
            } else if closed {
                Some(cos[(k + range.len() - d) % range.len()])
            } else {
                None
            };
            let hi = if k + d < range.len() {
                Some(cos[k + d])
            } else if closed {
                Some(cos[(k + d) % range.len()])
            } else {
                None
            };
            lo.is_none_or(|v| v > cos[k]) && hi.is_none_or(|v| v >= cos[k])
        });
        if better {
            out.push(i);
        }
    }
    out
}

/// Taubin's lambda|mu smoothing (1995): a Laplacian step that shrinks the
/// curve followed by a slightly stronger inverse step that inflates it again,
/// so stair steps flatten out without the path pulling inwards. Points marked
/// `fixed` do not move. A closed path repeats its first point at the end.
fn taubin(ext: &[Pt], closed: bool, fixed: &[bool]) -> Vec<Pt> {
    const LAMBDA: f64 = 0.5;
    const MU: f64 = -0.53;
    const ROUNDS: usize = 3;
    let m = ext.len();
    let n = if closed { m - 1 } else { m };
    if n < 3 {
        return ext.to_vec();
    }
    let mut cur: Vec<Pt> = ext[..n].to_vec();
    let mut next = cur.clone();
    for _ in 0..ROUNDS {
        for k in [LAMBDA, MU] {
            for i in 0..n {
                if fixed[i] || (!closed && (i == 0 || i == n - 1)) {
                    next[i] = cur[i];
                    continue;
                }
                let (a, b) = (cur[(i + n - 1) % n], cur[(i + 1) % n]);
                next[i] = [
                    cur[i][0] + k * ((a[0] + b[0]) * 0.5 - cur[i][0]),
                    cur[i][1] + k * ((a[1] + b[1]) * 0.5 - cur[i][1]),
                ];
            }
            std::mem::swap(&mut cur, &mut next);
        }
    }
    if closed {
        cur.push(cur[0]);
    }
    cur
}

fn bez(q: &[Pt; 4], t: f64) -> Pt {
    let u = 1.0 - t;
    let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    [
        w0 * q[0][0] + w1 * q[1][0] + w2 * q[2][0] + w3 * q[3][0],
        w0 * q[0][1] + w1 * q[1][1] + w2 * q[2][1] + w3 * q[3][1],
    ]
}

fn bez_d1(q: &[Pt; 4], t: f64) -> Pt {
    let u = 1.0 - t;
    let d = [vsub(q[1], q[0]), vsub(q[2], q[1]), vsub(q[3], q[2])];
    [
        3.0 * (u * u * d[0][0] + 2.0 * u * t * d[1][0] + t * t * d[2][0]),
        3.0 * (u * u * d[0][1] + 2.0 * u * t * d[1][1] + t * t * d[2][1]),
    ]
}

fn bez_d2(q: &[Pt; 4], t: f64) -> Pt {
    let u = 1.0 - t;
    let a = [
        q[2][0] - 2.0 * q[1][0] + q[0][0],
        q[2][1] - 2.0 * q[1][1] + q[0][1],
    ];
    let b = [
        q[3][0] - 2.0 * q[2][0] + q[1][0],
        q[3][1] - 2.0 * q[2][1] + q[1][1],
    ];
    [6.0 * (u * a[0] + t * b[0]), 6.0 * (u * a[1] + t * b[1])]
}

/// The two handle lengths that make the cubic with end tangents `t1` (forward
/// at the start) and `t2` (backward at the end) closest to `pts` at the
/// parameters `u`, in the least-squares sense.
fn handle_lengths(pts: &[Pt], u: &[f64], t1: Pt, t2: Pt) -> (f64, f64) {
    let n = pts.len();
    let (p0, p3) = (pts[0], pts[n - 1]);
    let seg = vdot(vsub(p3, p0), vsub(p3, p0)).sqrt();
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let t = u[i];
        let s = 1.0 - t;
        let (b0, b1, b2, b3) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
        let a1 = [t1[0] * b1, t1[1] * b1];
        let a2 = [t2[0] * b2, t2[1] * b2];
        c00 += vdot(a1, a1);
        c01 += vdot(a1, a2);
        c11 += vdot(a2, a2);
        let tmp = [
            pts[i][0] - (p0[0] * (b0 + b1) + p3[0] * (b2 + b3)),
            pts[i][1] - (p0[1] * (b0 + b1) + p3[1] * (b2 + b3)),
        ];
        x0 += vdot(a1, tmp);
        x1 += vdot(a2, tmp);
    }
    let det = c00 * c11 - c01 * c01;
    let fallback = (seg / 3.0, seg / 3.0);
    if det.abs() < 1e-9 * (1.0 + c00 * c11) {
        return fallback;
    }
    let (a1, a2) = ((x0 * c11 - c01 * x1) / det, (c00 * x1 - c01 * x0) / det);
    let floor = 1e-6 * seg;
    if a1 < floor || a2 < floor || a1 > seg * 3.0 || a2 > seg * 3.0 {
        return fallback;
    }
    (a1, a2)
}

fn chord_params(pts: &[Pt]) -> Vec<f64> {
    let mut u = vec![0.0; pts.len()];
    for i in 1..pts.len() {
        let d = vsub(pts[i], pts[i - 1]);
        u[i] = u[i - 1] + vdot(d, d).sqrt();
    }
    let total = u[pts.len() - 1];
    if total > 0.0 {
        for v in &mut u {
            *v /= total;
        }
    }
    u
}

fn cubic(pts: &[Pt], u: &[f64], t1: Pt, t2: Pt) -> [Pt; 4] {
    let (a1, a2) = handle_lengths(pts, u, t1, t2);
    let (p0, p3) = (pts[0], pts[pts.len() - 1]);
    [
        p0,
        [p0[0] + t1[0] * a1, p0[1] + t1[1] * a1],
        [p3[0] + t2[0] * a2, p3[1] + t2[1] * a2],
        p3,
    ]
}

/// Largest squared distance from a point to the cubic at its parameter, and
/// which point it is.
fn max_error(pts: &[Pt], u: &[f64], q: &[Pt; 4]) -> (f64, usize) {
    let mut worst = (0.0, pts.len() / 2);
    for i in 1..pts.len() - 1 {
        let d = vsub(bez(q, u[i]), pts[i]);
        let e = vdot(d, d);
        if e > worst.0 {
            worst = (e, i);
        }
    }
    worst
}

fn reparameterize(pts: &[Pt], u: &[f64], q: &[Pt; 4]) -> Vec<f64> {
    u.iter()
        .zip(pts)
        .enumerate()
        .map(|(i, (&t, &p))| {
            if i == 0 || i == pts.len() - 1 {
                return t;
            }
            let d = vsub(bez(q, t), p);
            let (d1, d2) = (bez_d1(q, t), bez_d2(q, t));
            let den = vdot(d1, d1) + vdot(d, d2);
            if den.abs() < 1e-12 {
                t
            } else {
                (t - vdot(d, d1) / den).clamp(0.0, 1.0)
            }
        })
        .collect()
}

/// Split points (indices into `ext`, between `lo` and `hi`) that let cubics
/// follow `ext[lo..=hi]` within `eps2` (squared). `t1` leaves `lo`, `t2`
/// leaves `hi` backwards.
struct Split<'a> {
    ext: &'a [Pt],
    eps2: f64,
}

fn split_points(
    sp: &Split,
    (lo, hi): (usize, usize),
    (t1, t2): (Pt, Pt),
    out: &mut Vec<usize>,
    depth: u32,
) {
    let ext = sp.ext;
    if hi - lo < 2 {
        return;
    }
    let pts = &ext[lo..=hi];
    let mut u = chord_params(pts);
    let mut q = cubic(pts, &u, t1, t2);
    let (mut err, mut at_i) = max_error(pts, &u, &q);
    if err <= sp.eps2 {
        return;
    }
    if err <= sp.eps2 * 16.0 {
        for _ in 0..4 {
            u = reparameterize(pts, &u, &q);
            q = cubic(pts, &u, t1, t2);
            (err, at_i) = max_error(pts, &u, &q);
            if err <= sp.eps2 {
                return;
            }
        }
    }
    let k = (lo + at_i).clamp(lo + 1, hi - 1);
    out.push(k);
    if depth >= 40 {
        return;
    }
    let f = vunit(vsub(ext[k + 1], ext[k - 1]));
    split_points(sp, (lo, k), (t1, [-f[0], -f[1]]), out, depth + 1);
    split_points(sp, (k, hi), (f, t2), out, depth + 1);
}

/// Fit one chain with Bezier curves: corners are found first, each stretch
/// between them is fitted within the tolerance, the least important anchors
/// are dropped for Decimate, and the handles are recomputed for what is left.
fn fit_curves(chain: &Chain, ext: &[Pt], mut forced: Vec<usize>, p: &FitParams) -> Vec<Anchor> {
    let m = ext.len();
    let closed = chain.closed;
    let corners = corner_points(ext, closed);
    // Where the direction is one-sided: chain ends, image corners, corners.
    let mut sharp: Vec<usize> = vec![];
    if !closed {
        sharp.push(0);
        sharp.push(m - 1);
    }
    let (bw, bh) = (p.size.0 as f64, p.size.1 as f64);
    for (i, q) in ext.iter().enumerate() {
        if (q[0] == 0.0 || q[0] == bw) && (q[1] == 0.0 || q[1] == bh) {
            sharp.push(i);
        }
    }
    sharp.extend(corners.iter().copied());
    if closed && corners.contains(&0) {
        sharp.push(m - 1);
    }
    forced.extend(sharp.iter().copied());
    forced.sort_unstable();
    forced.dedup();
    let is_sharp = |i: usize| sharp.contains(&i);
    let tangent = |i: usize, prev: usize, next: usize, forward: bool| -> Pt {
        let (back, fwd) = (
            (i - prev.min(i)).min(WIN),
            (next.saturating_sub(i)).min(WIN),
        );
        let (ii, bi, fi) = (i as isize, back as isize, fwd as isize);
        let wrap_in = closed && (i == 0 || i == m - 1);
        let (bi, fi) = if wrap_in {
            (WIN as isize, WIN as isize)
        } else {
            (bi, fi)
        };
        if is_sharp(i) {
            if forward {
                vunit(vsub(at(ext, ii + fi, closed), ext[i]))
            } else {
                vunit(vsub(ext[i], at(ext, ii - bi, closed)))
            }
        } else {
            vunit(vsub(at(ext, ii + fi, closed), at(ext, ii - bi, closed)))
        }
    };
    let sp = Split {
        ext,
        eps2: p.eps * p.eps,
    };
    let mut cand: Vec<usize> = forced.clone();
    for w in forced.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let t1 = tangent(lo, lo, hi, true);
        let f2 = tangent(hi, lo, hi, false);
        split_points(&sp, (lo, hi), (t1, [-f2[0], -f2[1]]), &mut cand, 0);
    }
    cand.sort_unstable();
    cand.dedup();
    // Importance of an anchor: how far it sits from the line between its
    // neighbours. Forced and sharp ones are never dropped.
    let k = cand.len();
    let imp: Vec<f64> = (0..k)
        .map(|j| {
            if forced.binary_search(&cand[j]).is_ok() || j == 0 || j + 1 == k {
                f64::INFINITY
            } else {
                seg_dist(ext[cand[j]], ext[cand[j - 1]], ext[cand[j + 1]])
            }
        })
        .collect();
    let loop_like = chain.closed || chain.start_v == chain.end_v;
    let min_keep = if loop_like { 4 } else { 2 };
    let n_forced = imp.iter().filter(|v| v.is_infinite()).count();
    let target = ((k as f64 * p.keep.clamp(0.0, 1.0)).ceil() as usize)
        .max(min_keep.min(k))
        .max(n_forced);
    let mut keep_idx: Vec<usize> = (0..k).collect();
    if target < k {
        keep_idx.sort_unstable_by(|&a, &b| imp[b].total_cmp(&imp[a]).then(a.cmp(&b)));
        keep_idx.truncate(target);
        keep_idx.sort_unstable();
    }
    let kept: Vec<usize> = keep_idx.iter().map(|&j| cand[j]).collect();
    let n = kept.len();
    let mut anchors: Vec<Anchor> = kept
        .iter()
        .map(|&i| Anchor {
            p: ext[i],
            hin: [0.0; 2],
            hout: [0.0; 2],
        })
        .collect();
    for j in 0..n.saturating_sub(1) {
        let (lo, hi) = (kept[j], kept[j + 1]);
        let prev_lo = if j > 0 { kept[j - 1] } else { lo };
        let next_hi = if j + 2 < n { kept[j + 2] } else { hi };
        let t1 = tangent(lo, prev_lo, hi, true);
        let f2 = tangent(hi, lo, next_hi, false);
        let t2 = [-f2[0], -f2[1]];
        let pts = &ext[lo..=hi];
        let u = chord_params(pts);
        let (a1, a2) = handle_lengths(pts, &u, t1, t2);
        anchors[j].hout = [t1[0] * a1, t1[1] * a1];
        anchors[j + 1].hin = [t2[0] * a2, t2[1] * a2];
    }
    anchors
}

// ---------------------------------------------------------------------------
// Region contours
// ---------------------------------------------------------------------------

/// One region's outer contour: the chains to walk, and `true` for a chain
/// walked backwards.
#[derive(Clone, Debug)]
pub struct Contour {
    pub comp: u32,
    /// Enclosed area in pixels.
    pub area: f64,
    pub chains: Vec<(u32, bool)>,
}

/// Stitch the chains into closed loops with their region on the left, and keep
/// the outer loop (largest enclosed area) of every region.
pub fn contours(chains: &[Chain]) -> Vec<Contour> {
    // A traversal is `chain * 2 + reversed`.
    let comp_of = |t: usize| {
        let c = &chains[t / 2];
        if t % 2 == 0 {
            c.left
        } else {
            c.right
        }
    };
    let start_of = |t: usize| {
        let c = &chains[t / 2];
        if t % 2 == 0 {
            c.start_j
        } else {
            c.end_j
        }
    };
    let end_of = |t: usize| {
        let c = &chains[t / 2];
        if t % 2 == 0 {
            c.end_j
        } else {
            c.start_j
        }
    };
    let first_dir = |t: usize| {
        let c = &chains[t / 2];
        if t % 2 == 0 {
            c.first_dir
        } else {
            (c.last_dir + 2) % 4
        }
    };
    let last_dir = |t: usize| {
        let c = &chains[t / 2];
        if t % 2 == 0 {
            c.last_dir
        } else {
            (c.first_dir + 2) % 4
        }
    };
    // The traversal that leaves each junction in each direction: an edge end
    // belongs to one chain, so there is at most one.
    let count = chains
        .iter()
        .filter(|c| !c.closed)
        .map(|c| c.start_j.max(c.end_j) as usize + 1)
        .max()
        .unwrap_or(0);
    let total = chains.len() * 2;
    let mut leaving = vec![[NONE; 4]; count];
    for t in (0..total).filter(|t| !chains[t / 2].closed) {
        leaving[start_of(t) as usize][first_dir(t) as usize] = t as u32;
    }
    let mut used = vec![false; total];
    let comps = (0..total).map(comp_of).filter(|&c| c != NONE).max();
    // Per region its loop with the largest area: that (negative), and where
    // the loop is in `seqs`.
    let mut best = vec![(0.0f64, 0usize, 0usize); comps.map_or(0, |c| c as usize + 1)];
    let mut seqs: Vec<u32> = Vec::with_capacity(total);
    for t0 in 0..total {
        let comp = comp_of(t0);
        if comp == NONE || used[t0] {
            continue;
        }
        let from = seqs.len();
        let mut cross = 0i64;
        let mut cur = t0;
        loop {
            used[cur] = true;
            seqs.push(cur as u32);
            let c = &chains[cur / 2];
            cross += if cur % 2 == 0 { c.cross } else { -c.cross };
            if c.closed {
                break;
            }
            let ld = last_dir(cur);
            let ways = &leaving[end_of(cur) as usize];
            // The turn to the left first.
            let next = [(ld + 3) % 4, ld, (ld + 1) % 4]
                .iter()
                .map(|&d| ways[d as usize])
                .find(|&t| t != NONE && comp_of(t as usize) == comp);
            match next {
                Some(n) if !used[n as usize] => cur = n as usize,
                _ => break,
            }
        }
        let signed = cross as f64 / 2.0;
        let e = &mut best[comp as usize];
        if signed < e.0 {
            *e = (signed, from, seqs.len());
        }
    }
    (0..)
        .zip(best)
        .filter(|(_, e)| e.0 < 0.0)
        .map(|(comp, (signed, from, to))| Contour {
            comp,
            area: -signed,
            chains: seqs[from..to]
                .iter()
                .map(|&t| (t / 2, t % 2 == 1))
                .collect(),
        })
        .collect()
}

/// The closed path of a contour: its chains' anchors joined end to end.
pub fn contour_path(chains: &[Chain], contour: &Contour) -> Vec<Anchor> {
    let mut path: Vec<Anchor> = Vec::new();
    for &(ci, rev) in &contour.chains {
        let mut a = chains[ci as usize].anchors.clone();
        if rev {
            a.reverse();
            for x in &mut a {
                std::mem::swap(&mut x.hin, &mut x.hout);
            }
        }
        if a.is_empty() {
            continue;
        }
        match path.last_mut() {
            None => path.push(a[0]),
            Some(last) => last.hout = a[0].hout,
        }
        path.extend_from_slice(&a[1..]);
    }
    if path.len() > 1 {
        let last = path.pop().unwrap();
        path[0].hin = last.hin;
    }
    // Contracted chains leave anchors at the same place: keep one.
    let mut out: Vec<Anchor> = Vec::with_capacity(path.len());
    for a in path {
        match out.last_mut() {
            Some(prev) if prev.p == a.p => prev.hout = a.hout,
            _ => out.push(a),
        }
    }
    if out.len() > 1 && out[0].p == out[out.len() - 1].p {
        let last = out.pop().unwrap();
        out[0].hin = last.hin;
    }
    out
}

#[cfg(test)]
mod taubin_tests {
    use super::*;

    #[test]
    fn stair_steps_flatten_and_fixed_points_stay() {
        // A staircase along the diagonal, ends fixed.
        let mut pts: Vec<Pt> = Vec::new();
        for i in 0..20 {
            pts.push([i as f64, i as f64]);
            pts.push([i as f64 + 1.0, i as f64]);
        }
        let mut fixed = vec![false; pts.len()];
        fixed[0] = true;
        let last = pts.len() - 1;
        fixed[last] = true;
        let out = taubin(&pts, false, &fixed);
        assert_eq!(out[0], pts[0]);
        assert_eq!(out[last], pts[last]);
        // Mid-way points end up much closer to the ideal line y = x - 0.5.
        let dev = |v: &[Pt]| {
            v[10..30]
                .iter()
                .map(|p| (p[1] - (p[0] - 0.5)).abs())
                .sum::<f64>()
        };
        assert!(
            dev(&out) < dev(&pts) * 0.5,
            "{} vs {}",
            dev(&out),
            dev(&pts)
        );
    }

    #[test]
    fn a_straight_line_does_not_move() {
        let pts: Vec<Pt> = (0..10).map(|i| [i as f64, 3.0]).collect();
        let out = taubin(&pts, false, &[false; 10]);
        for (a, b) in pts.iter().zip(&out) {
            assert!((a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
        }
    }
}
