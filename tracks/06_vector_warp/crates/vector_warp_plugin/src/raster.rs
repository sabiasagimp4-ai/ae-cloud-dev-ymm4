//! Drawing the paths back into an image.
//!
//! Every region is a closed outer contour with a stacking rank (larger regions
//! below smaller ones). The picture is resolved on a 4x4 sub-sample grid: each
//! sub-sample belongs to the topmost region containing it, and a pixel is the
//! average of its 16 sub-samples. So neighbours that share an edge never leave
//! a seam, and the anti-aliasing is exact area coverage up to 1/16.
//!
//! Sub-samples are decided by their centres with a half-open rule, from edge
//! crossings computed the same way for every polygon, so two polygons that
//! share an edge split its sub-samples exactly between them.

use std::borrow::Cow;

use super::kernels::{self, Columns, Plane};
use super::shape_ops::{CopyMap, MergeMode};
use super::trace::{Anchor, Pt};
use ae_plugin_kit::parallel::{new_rows, par_map};
use ae_plugin_kit::pixels::Rgba;

pub const SS: usize = 4;

/// A region's colour as a plane over the picture: `centre` colour plus
/// `gx` / `gy` per pixel of distance (`on` = false: the flat colour).
#[derive(Clone, Copy, Debug, Default)]
pub struct Grad {
    pub on: bool,
    pub centre: Pt,
    pub gx: [f32; 3],
    pub gy: [f32; 3],
}

/// Gradient fills: `grads[rank]`, and the map from a position of the output
/// back to the picture the regions were traced on (Repeater copies are moved,
/// their gradients move with them).
pub struct Shading<'a> {
    pub grads: &'a [Grad],
    pub map: &'a CopyMap,
}
const BAND: usize = 8;
const SUB_ROWS: usize = BAND * SS;

pub struct Poly<'a> {
    pub rank: u32,
    /// Merge Paths group (0 = none): polygons of one group are combined.
    pub group: u32,
    /// 0: filled where the winding number is odd (even-odd). +1 / -1: filled
    /// where the winding number has that sign, so a loop that Offset Paths
    /// turned inside out is not drawn (the sign of the outline's own area
    /// decides which direction counts; see `positive_winding`).
    pub sign: i32,
    pub pts: Cow<'a, [Pt]>,
}

impl<'a> Poly<'a> {
    pub fn new(rank: u32, pts: impl Into<Cow<'a, [Pt]>>) -> Self {
        Self {
            rank,
            group: 0,
            sign: 0,
            pts: pts.into(),
        }
    }

    /// Fill by the sign of the winding number instead of its parity. The
    /// scanline crosses a downward edge as +1, so a polygon with a positive
    /// shoelace area has winding -1 inside.
    pub fn positive_winding(mut self) -> Self {
        let n = self.pts.len();
        let area: f64 = (0..n)
            .map(|i| {
                let (p, q) = (self.pts[i], self.pts[(i + 1) % n]);
                p[0] * q[1] - q[0] * p[1]
            })
            .sum();
        self.sign = if area > 0.0 { -1 } else { 1 };
        self
    }

    pub fn in_group(mut self, group: u32) -> Self {
        self.group = group;
        self
    }
}

/// The closed path as a polygon: every segment is a cubic Bezier cut into a
/// fixed number of straight pieces (1 for a straight segment).
pub fn flatten(path: &[Anchor]) -> Vec<Pt> {
    if path.iter().all(|a| a.hin == [0.0; 2] && a.hout == [0.0; 2]) {
        return path.iter().map(|a| a.p).collect();
    }
    let n = path.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = (&path[i], &path[(i + 1) % n]);
        out.push(a.p);
        let q0 = a.p;
        let q3 = b.p;
        let q1 = [q0[0] + a.hout[0], q0[1] + a.hout[1]];
        let q2 = [q3[0] + b.hin[0], q3[1] + b.hin[1]];
        // A chain shared by two regions is walked in opposite directions by
        // them. Cut every curve from its lexicographically smaller end, so both
        // get bit-identical points (and the same number of them).
        let rev = (q3[0], q3[1]) < (q0[0], q0[1]);
        let (p0, p1, p2, p3) = if rev {
            (q3, q2, q1, q0)
        } else {
            (q0, q1, q2, q3)
        };
        let chord = [p3[0] - p0[0], p3[1] - p0[1]];
        let off = |q: Pt| ((q[0] - p0[0]) * chord[1] - (q[1] - p0[1]) * chord[0]).abs();
        let clen = (chord[0] * chord[0] + chord[1] * chord[1]).sqrt();
        let straight = off(p1) <= 1e-9 * (1.0 + clen) && off(p2) <= 1e-9 * (1.0 + clen);
        if straight {
            continue;
        }
        let len = dist(p0, p1) + dist(p1, p2) + dist(p2, p3);
        let steps = ((len / 2.0).ceil() as usize).clamp(3, 48);
        out.extend((1..steps).map(|j| {
            let j = if rev { steps - j } else { j };
            let t = j as f64 / steps as f64;
            let u = 1.0 - t;
            let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            [
                w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
                w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
            ]
        }));
    }
    out
}

fn dist(a: Pt, b: Pt) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Resolve the polygons into an image. `colors[rank]` is straight RGBA with
/// alpha 0 (clear) or 1. A sub-sample no polygon covers (a gap the warp
/// opened) takes the rank `backing` gives for its pixel: the region that was
/// there before the warp (0 = nothing: transparent).
#[cfg(test)]
pub fn rasterize(
    w: usize,
    h: usize,
    polys: &[Poly],
    colors: &[[f32; 4]],
    backing: &[u32],
    workers: usize,
) -> Vec<Rgba> {
    rasterize_merged(w, h, polys, colors, backing, MergeMode::Off, None, workers)
}

/// `rasterize` with Merge Paths: the polygons of each group (`Poly::group`
/// above 0) are combined per sub-sample instead of stacked. Add keeps what
/// any of them covers, Subtract what only the lowest covers, Intersect what
/// all cover, Exclude Intersections what an odd number cover. What is kept is
/// drawn at the rank of the topmost polygon covering it (Subtract: the lowest).
#[allow(clippy::too_many_arguments)]
pub fn rasterize_merged(
    w: usize,
    h: usize,
    polys: &[Poly],
    colors: &[[f32; 4]],
    backing: &[u32],
    merge: MergeMode,
    shading: Option<&Shading>,
    workers: usize,
) -> Vec<Rgba> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    // What any path of a group covers, at the rank of the topmost: that is the
    // same as painting all of them in rising rank.
    let merge = if merge == MergeMode::Add {
        MergeMode::Off
    } else {
        merge
    };
    let bands = h.div_ceil(BAND);
    let scan: Vec<ScanPoly> = in_blocks(polys.len(), workers, |i| ScanPoly::new(&polys[i], h * SS));
    // Painted in rising rank; group by group for Merge Paths.
    let mut order: Vec<u32> = (0..polys.len() as u32).collect();
    let group_of = |i: u32| {
        if merge == MergeMode::Off {
            0
        } else {
            polys[i as usize].group
        }
    };
    order.sort_by_key(|&i| (group_of(i), polys[i as usize].rank));
    let by_band = Lists::new(bands, || {
        order
            .iter()
            .flat_map(|&i| scan[i as usize].bands.clone().map(move |b| (b, i)))
    });
    // Per group its number of paths and its lowest rank.
    let groups = if merge == MergeMode::Off {
        Vec::new()
    } else {
        let mut groups =
            vec![(0u32, u32::MAX); order.last().map_or(0, |&i| group_of(i) as usize) + 1];
        for p in polys {
            let g = &mut groups[p.group as usize];
            *g = (g.0 + 1, g.1.min(p.rank));
        }
        groups
    };
    let plane = CopyMap::default();
    let shade = Shade::new(
        w,
        colors,
        shading.map_or(&[], |s| s.grads),
        shading.map_or(&plane, |s| s.map),
    );
    let block_rows = if workers == 1 { h } else { 4 * BAND };
    // SAFETY: every pixel is written (`resolve_row`), none is read.
    unsafe {
        new_rows(w * h, w, block_rows, workers, |first_row, chunk| {
            let sw = w * SS;
            let mut canvas = Canvas::new(sw);
            let mut hits: [Vec<u32>; SUB_ROWS] = std::array::from_fn(|_| Vec::new());
            let mut merging = Merging::default();
            for (b, rows) in chunk.chunks_mut(BAND * w).enumerate() {
                let band = first_row / BAND + b;
                let sub_rows = rows.len() / w * SS;
                let members = by_band.get(band);
                canvas.clear();
                let mut paint = |canvas: &mut Canvas, i: u32| {
                    let (poly, scan) = (&polys[i as usize], &scan[i as usize]);
                    fill(poly, scan, band, sub_rows, sw, &mut hits, |row, a, b| {
                        canvas.paint(row, a, b, poly.rank);
                    });
                };
                if merge == MergeMode::Off {
                    for &i in members {
                        paint(&mut canvas, i);
                    }
                } else {
                    merging.spans.clear();
                    for part in members.chunk_by(|&a, &b| group_of(a) == group_of(b)) {
                        let group = group_of(part[0]);
                        for &i in part {
                            let (poly, scan) = (&polys[i as usize], &scan[i as usize]);
                            fill(poly, scan, band, sub_rows, sw, &mut hits, |row, a, b| {
                                merging.add(row, a, b, poly.rank);
                            });
                        }
                        let (count, low) = groups[group as usize];
                        let mode = if group == 0 { MergeMode::Off } else { merge };
                        merging.combine(mode, count, low);
                    }
                    // The groups are stacked by the ranks that are left.
                    merging.spans.sort_unstable();
                    for &(rank, row, a, b) in &merging.spans {
                        canvas.paint(row as usize, a as usize, b as usize, rank);
                    }
                }
                for (r, line) in rows.chunks_mut(w).enumerate() {
                    let y = band * BAND + r;
                    let back = if backing.is_empty() {
                        backing
                    } else {
                        &backing[y * w..][..w]
                    };
                    shade.resolve_row(&canvas, r * SS, y, back, line);
                }
            }
        })
    }
}

/// `f(0) .. f(n - 1)` in order, in blocks: for many cheap items.
pub fn in_blocks<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let per = n.div_ceil(8 * ae_plugin_kit::pool::pieces(workers)).max(1);
    let parts = par_map(n.div_ceil(per), workers, |b| {
        (b * per..((b + 1) * per).min(n))
            .map(&f)
            .collect::<Vec<T>>()
    });
    let mut out = Vec::with_capacity(n);
    for p in parts {
        out.extend(p);
    }
    out
}

/// Lists of numbers, end to end in one buffer.
#[derive(Default)]
struct Lists {
    starts: Vec<u32>,
    items: Vec<u32>,
}

impl Lists {
    /// `n` lists from pairs (list, item), which are gone through twice.
    fn new<I: Iterator<Item = (usize, u32)>>(n: usize, pairs: impl Fn() -> I) -> Self {
        let mut starts = vec![0u32; n + 1];
        for (l, _) in pairs() {
            starts[l + 1] += 1;
        }
        for l in 0..n {
            starts[l + 1] += starts[l];
        }
        let mut items = vec![0u32; starts[n] as usize];
        let mut at = starts.clone();
        for (l, item) in pairs() {
            items[at[l] as usize] = item;
            at[l] += 1;
        }
        Self { starts, items }
    }

    fn get(&self, l: usize) -> &[u32] {
        &self.items[self.starts[l] as usize..self.starts[l + 1] as usize]
    }
}

/// The sub-sample rows of one band: which rank is on top where. Only the places
/// where it changes are kept: a bit per sub-sample, and the rank that starts
/// there. So painting a long run costs a few words, not all its sub-samples.
struct Canvas {
    sw: usize,
    words: usize,
    marks: Vec<u64>,
    ranks: Vec<u32>,
}

impl Canvas {
    fn new(sw: usize) -> Self {
        let words = sw.div_ceil(64);
        Self {
            sw,
            words,
            marks: vec![0; words * SUB_ROWS],
            ranks: vec![0; sw * SUB_ROWS],
        }
    }

    fn clear(&mut self) {
        self.marks.fill(0);
        for row in 0..SUB_ROWS {
            self.marks[row * self.words] = 1;
            self.ranks[row * self.sw] = 0;
        }
    }

    /// Sub-samples `a..b` (not empty) of `row` become `rank`.
    fn paint(&mut self, row: usize, a: usize, b: usize, rank: u32) {
        let marks = &mut self.marks[row * self.words..][..self.words];
        let ranks = &mut self.ranks[row * self.sw..][..self.sw];
        if b < self.sw && marks[b / 64] >> (b % 64) & 1 == 0 {
            // What was there goes on behind the run.
            let mut i = b / 64;
            let mut word = marks[i] & ((1 << (b % 64)) - 1);
            while word == 0 {
                i -= 1;
                word = marks[i];
            }
            ranks[b] = ranks[i * 64 + 63 - word.leading_zeros() as usize];
            marks[b / 64] |= 1 << (b % 64);
        }
        let (first, last) = (a / 64, (b - 1) / 64);
        let from = u64::MAX << (a % 64);
        let to = u64::MAX >> (63 - (b - 1) % 64);
        if first == last {
            marks[first] &= !(from & to);
        } else {
            marks[first] &= !from;
            marks[first + 1..last].fill(0);
            marks[last] &= !to;
        }
        marks[first] |= 1 << (a % 64);
        ranks[a] = rank;
    }
}

/// Merge Paths within one band.
#[derive(Default)]
struct Merging {
    /// Per sub-row the starts and ends of the runs of one group's paths:
    /// column, 1 for a start, rank.
    events: [Vec<u64>; SUB_ROWS],
    /// What is left of the groups: rank, sub-row, from, to.
    spans: Vec<(u32, u32, u32, u32)>,
    ranks: Vec<u32>,
}

impl Merging {
    fn add(&mut self, row: usize, a: usize, b: usize, rank: u32) {
        self.events[row].push((a as u64) << 33 | 1 << 32 | rank as u64);
        self.events[row].push((b as u64) << 33 | rank as u64);
    }

    /// Combines the runs added since the last time. `count` paths are in the
    /// group, `low` is its lowest rank.
    fn combine(&mut self, mode: MergeMode, count: u32, low: u32) {
        for (row, events) in self.events.iter_mut().enumerate() {
            events.sort_unstable();
            // The paths that cover the place, by rising rank.
            let ranks = &mut self.ranks;
            let (mut shown, mut from) = (0u32, 0u32);
            for at in events.chunk_by(|a, b| a >> 33 == b >> 33) {
                for e in at {
                    let rank = *e as u32;
                    let i = ranks.partition_point(|&r| r < rank);
                    if e >> 32 & 1 == 1 {
                        ranks.insert(i, rank);
                    } else {
                        ranks.remove(i);
                    }
                }
                let top = ranks.last().copied().unwrap_or(0);
                let now = match mode {
                    MergeMode::Subtract if ranks[..] != [low] => 0,
                    MergeMode::Intersect if ranks.len() as u32 != count => 0,
                    MergeMode::Exclude if ranks.len() % 2 == 0 => 0,
                    _ => top,
                };
                if now != shown {
                    let column = (at[0] >> 33) as u32;
                    if shown != 0 {
                        self.spans.push((shown, row as u32, from, column));
                    }
                    (shown, from) = (now, column);
                }
            }
            events.clear();
        }
    }
}

/// From ranks to colours.
struct Shade<'a> {
    colors: &'a [[f32; 4]],
    grads: &'a [Grad],
    map: &'a CopyMap,
    /// The columns' part of the way back to the picture: at the pixel centres
    /// and at the sub-samples.
    centres: Columns,
    samples: Columns,
}

impl<'a> Shade<'a> {
    fn new(w: usize, colors: &'a [[f32; 4]], grads: &'a [Grad], map: &'a CopyMap) -> Self {
        let used = grads.iter().any(|g| g.on);
        let columns = |n: usize, x: &dyn Fn(usize) -> f64| {
            Columns::new((0..if used { n } else { 0 }).map(|i| map.column(x(i))))
        };
        let s = SS as f64;
        Self {
            colors,
            grads,
            map,
            centres: columns(w, &|x| x as f64 + 0.5),
            samples: columns(w * SS, &|i| (i / SS) as f64 + ((i % SS) as f64 + 0.5) / s),
        }
    }

    fn plane(&self, rank: u32) -> Option<&Grad> {
        self.grads.get(rank as usize).filter(|g| g.on)
    }

    /// Pixel row `y` into `out`: sub-rows `row..row + SS` of the canvas.
    fn resolve_row(&self, canvas: &Canvas, row: usize, y: usize, back: &[u32], out: &mut [Rgba]) {
        let marks: [&[u64]; SS] =
            std::array::from_fn(|j| &canvas.marks[(row + j) * canvas.words..][..canvas.words]);
        let ranks: [&[u32]; SS] =
            std::array::from_fn(|j| &canvas.ranks[(row + j) * canvas.sw..][..canvas.sw]);
        let line = Line {
            shade: self,
            back,
            centre: self.map.row(y as f64 + 0.5),
            samples: std::array::from_fn(|j| self.map.row(y as f64 + (j as f64 + 0.5) / SS as f64)),
        };
        // The ranks that go on from the left, and the first pixel that is
        // still to be drawn: up to the next change they are all alike.
        let mut now = [0u32; SS];
        let mut next = 0usize;
        for i in 0..canvas.words {
            let mut any = marks[0][i] | marks[1][i] | marks[2][i] | marks[3][i];
            while any != 0 {
                let p = any.trailing_zeros() as usize / SS;
                let nibble = any >> (p * SS) & 15;
                any &= !(15 << (p * SS));
                let x = i * (64 / SS) + p;
                if x > next {
                    line.run(now, next..x, out);
                }
                next = x;
                let mut cells = [[0u32; SS]; SS];
                for j in 0..SS {
                    let bits = marks[j][i] >> (p * SS) & 15;
                    for (s, cell) in cells[j].iter_mut().enumerate() {
                        if bits >> s & 1 == 1 {
                            now[j] = ranks[j][x * SS + s];
                        }
                        *cell = now[j];
                    }
                }
                if nibble != 1 {
                    // It changes within the pixel.
                    out[x] = line.pixel(&cells, x);
                    next = x + 1;
                }
            }
        }
        if next < out.len() {
            line.run(now, next..out.len(), out);
        }
    }
}

/// One pixel row on its way from ranks to colours.
struct Line<'a> {
    shade: &'a Shade<'a>,
    back: &'a [u32],
    /// The row's part of the way back to the picture: at the pixel centres and
    /// at the sub-sample rows.
    centre: Pt,
    samples: [Pt; SS],
}

impl Line<'_> {
    /// Pixels `xs`, whose sub-rows all have the ranks `now` throughout.
    fn run(&self, now: [u32; SS], xs: std::ops::Range<usize>, out: &mut [Rgba]) {
        if now != [now[0]; SS] {
            let cells = now.map(|r| [r; SS]);
            for x in xs {
                out[x] = self.pixel(&cells, x);
            }
        } else if now[0] != 0 || self.back.is_empty() {
            self.flat(now[0], xs.start, &mut out[xs]);
        } else {
            let mut x = xs.start;
            for same in self.back[xs].chunk_by(|a, b| a == b) {
                self.flat(same[0], x, &mut out[x..x + same.len()]);
                x += same.len();
            }
        }
    }

    /// The pixels from `x` on, all of `rank`: the colour at each centre.
    fn flat(&self, rank: u32, x: usize, out: &mut [Rgba]) {
        let s = self.shade;
        let c = s.colors[rank as usize];
        if c[3] <= 0.5 || c[3].is_nan() {
            out.fill([0.0; 4]);
        } else if let Some(g) = s.plane(rank) {
            let plane = Plane {
                colour: c,
                at: g.centre,
                gx: g.gx,
                gy: g.gy,
            };
            kernels::shade_run(&s.centres, x, self.centre, s.map.centre(), &plane, out);
        } else {
            out.fill(c);
        }
    }

    /// The mean colour of the sub-samples of pixel `x`.
    fn pixel(&self, cells: &[[u32; SS]; SS], x: usize) -> Rgba {
        let s = self.shade;
        let back = self.back.get(x).copied().unwrap_or(0);
        let ranks = cells.map(|r| r.map(|r| if r == 0 { back } else { r }));
        let first = ranks[0][0];
        if ranks == [[first; SS]; SS] {
            let mut one = [[0.0; 4]];
            self.flat(first, x, &mut one);
            return one[0];
        }
        let mut sum = [0.0f32; 4];
        let mut opaque = 0u32;
        let centre = s.map.centre();
        for (j, row) in ranks.iter().enumerate() {
            for (i, &rank) in row.iter().enumerate() {
                let mut c = s.colors[rank as usize];
                if c[3] <= 0.5 || c[3].is_nan() {
                    continue;
                }
                if let Some(g) = s.plane(rank) {
                    let col = s.samples.at(x * SS + i);
                    let at = self.samples[j];
                    let dx = (centre[0] + (col[0] + at[0]) - g.centre[0]) as f32;
                    let dy = (centre[1] + (col[1] + at[1]) - g.centre[1]) as f32;
                    for k in 0..3 {
                        c[k] = (c[k] + g.gx[k] * dx + g.gy[k] * dy).clamp(0.0, 1.0);
                    }
                }
                for k in 0..4 {
                    sum[k] += c[k];
                }
                opaque += 1;
            }
        }
        if opaque == 0 {
            return [0.0; 4];
        }
        let o = opaque as f32;
        [sum[0] / o, sum[1] / o, sum[2] / o, o / (SS * SS) as f32]
    }
}

/// First sub-sample centre at or past a coordinate, clipped to the frame.
#[inline]
fn sample_index(x: f64, limit: usize) -> usize {
    let x = x * SS as f64 - 0.5;
    if x <= 0.0 {
        return 0;
    }
    let i = x as usize;
    if i >= limit {
        limit
    } else {
        i + usize::from(x > i as f64)
    }
}

struct ScanPoly {
    bands: std::ops::Range<usize>,
    /// Which edges to look at in each band (no lists: all of them).
    short_edges: Lists,
    long_edges: Vec<u32>,
}

impl ScanPoly {
    fn new(poly: &Poly, sub_height: usize) -> Self {
        let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in poly.pts.iter() {
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
        let first = sample_index(min_y, sub_height);
        let last = sample_index(max_y, sub_height);
        let start = first / SUB_ROWS;
        let end = if last > first {
            last.div_ceil(SUB_ROWS)
        } else {
            start
        };
        let bands = start..end;
        let mut short_edges = Lists::default();
        let mut long_edges = Vec::new();
        // Long contours (in particular after turbulence) can have millions
        // of small edges. Each band walks only the edges that cross it.
        // Keep long edges in one list to bound the size of the index.
        if poly.pts.len() >= 96 && bands.len() >= 3 {
            let mut crossed = Vec::with_capacity(poly.pts.len());
            for (i, (p, q)) in edges(&poly.pts).enumerate() {
                let a = sample_index(p[1].min(q[1]), sub_height);
                let b = sample_index(p[1].max(q[1]), sub_height);
                if a >= b {
                    continue;
                }
                let lo = (a / SUB_ROWS - start) as u32;
                let hi = (b.div_ceil(SUB_ROWS) - start) as u32;
                if hi - lo <= 4 {
                    crossed.push((lo, hi, i as u32));
                } else {
                    long_edges.push(i as u32);
                }
            }
            short_edges = Lists::new(bands.len(), || {
                crossed
                    .iter()
                    .flat_map(|&(lo, hi, i)| (lo..hi).map(move |b| (b as usize, i)))
            });
        }
        Self {
            bands,
            short_edges,
            long_edges,
        }
    }
}

fn edges(pts: &[Pt]) -> impl Iterator<Item = (Pt, Pt)> + '_ {
    let steps = pts.windows(2).map(|w| (w[0], w[1]));
    let last = pts.first().map(|&p| (pts[pts.len() - 1], p));
    steps.chain(last)
}

/// Calls `sink(row, x0, x1)` for every run of sub-samples the polygon covers.
fn fill(
    poly: &Poly,
    scan: &ScanPoly,
    band: usize,
    sub_rows: usize,
    sw: usize,
    hits: &mut [Vec<u32>; SUB_ROWS],
    mut sink: impl FnMut(usize, usize, usize),
) {
    let base_y = band * SUB_ROWS;
    let mut edge = |mut p: Pt, mut q: Pt| {
        if p[1] == q[1] {
            return;
        }
        let up = p[1] > q[1];
        if up {
            std::mem::swap(&mut p, &mut q);
        }
        let end = base_y + sub_rows;
        let first = sample_index(p[1], end).max(base_y);
        let last = sample_index(q[1], end);
        let dx = q[0] - p[0];
        let dy = q[1] - p[1];
        for (r, row) in (first..last).zip(hits.iter_mut().skip(first - base_y)) {
            let yc = (r as f64 + 0.5) / SS as f64;
            let x = p[0] + (yc - p[1]) * dx / dy;
            // Crossings quantized to the same column can be ordered either
            // way: any spans between them contain zero sub-sample centres.
            row.push((sample_index(x, sw) as u32) << 1 | u32::from(!up));
        }
    };
    let pts = &poly.pts;
    if scan.short_edges.starts.is_empty() {
        for (p, q) in edges(pts) {
            edge(p, q);
        }
    } else {
        let short = scan.short_edges.get(band - scan.bands.start);
        for &i in short.iter().chain(&scan.long_edges) {
            let i = i as usize;
            let next = if i + 1 == pts.len() { 0 } else { i + 1 };
            edge(pts[i], pts[next]);
        }
    }

    for (r, row) in hits[..sub_rows].iter_mut().enumerate() {
        row.sort_unstable();
        let mut winding = 0;
        let mut start = 0;
        let mut inside = false;
        for &hit in row.iter() {
            winding += if hit & 1 != 0 { 1 } else { -1 };
            let now = if poly.sign == 0 {
                winding & 1 != 0
            } else {
                winding * poly.sign > 0
            };
            let column = hit >> 1;
            if now && !inside {
                start = column;
            } else if !now && inside && column > start {
                sink(r, start as usize, column as usize);
            }
            inside = now;
        }
        row.clear();
    }
}
