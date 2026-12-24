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

use super::shape_ops::{CopyMap, MergeMode};
use super::trace::{Anchor, Pt};
use ae_plugin_kit::parallel::par_rows;
use ae_plugin_kit::pixels::Rgba;
use std::collections::BTreeMap;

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

pub struct Poly {
    pub rank: u32,
    /// Merge Paths group (0 = none): polygons of one group are combined.
    pub group: u32,
    /// 0: filled where the winding number is odd (even-odd). +1 / -1: filled
    /// where the winding number has that sign, so a loop that Offset Paths
    /// turned inside out is not drawn (the sign of the outline's own area
    /// decides which direction counts; see `positive_winding`).
    pub sign: i32,
    pub pts: Vec<Pt>,
}

impl Poly {
    pub fn new(rank: u32, pts: Vec<Pt>) -> Self {
        Self {
            rank,
            group: 0,
            sign: 0,
            pts,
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
    let mut out = vec![[0.0f32; 4]; w * h];
    if w == 0 || h == 0 {
        return out;
    }
    let mut plain: Vec<usize> = Vec::new();
    let mut by_group: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, p) in polys.iter().enumerate() {
        if merge == MergeMode::Off || p.group == 0 {
            plain.push(i);
        } else {
            by_group.entry(p.group).or_default().push(i);
        }
    }
    let groups: Vec<(Vec<usize>, u32)> = by_group
        .into_values()
        .map(|m| {
            let low = m.iter().map(|&i| polys[i].rank).min().unwrap_or(0);
            (m, low)
        })
        .collect();
    let scan: Vec<_> = polys.iter().map(|p| ScanPoly::new(p, h * SS)).collect();
    plain.sort_unstable_by_key(|&i| polys[i].rank);
    let mut plain_bands = vec![Vec::new(); h.div_ceil(BAND)];
    for i in plain {
        for band in &mut plain_bands[scan[i].bands.clone()] {
            band.push(i);
        }
    }
    let block_rows = if workers == 1 { h } else { 4 * BAND };
    par_rows(&mut out, w, block_rows, workers, |first_row, chunk| {
        let rows = chunk.len() / w;
        let sw = w * SS;
        let cells = SUB_ROWS * sw;
        let mut z = vec![0u32; cells];
        let (mut cnt, mut top, mut has_low) = if groups.is_empty() {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            (vec![0u32; cells], vec![0u32; cells], vec![false; cells])
        };
        let mut hits: [Vec<usize>; SUB_ROWS] = std::array::from_fn(|_| Vec::new());
        for y0 in (first_row..first_row + rows).step_by(BAND) {
            let band = y0 / BAND;
            let y1 = (y0 + BAND).min(first_row + rows);
            let sub_rows = (y1 - y0) * SS;
            let used = sub_rows * sw;
            let plain = &plain_bands[band];
            if plain.is_empty() && groups.is_empty() && backing.is_empty() {
                continue;
            }
            z[..used].fill(0);
            for &i in plain {
                let poly = &polys[i];
                // Plain paths are painted in ascending rank.
                fill(
                    poly,
                    &scan[i],
                    band,
                    sub_rows,
                    sw,
                    &mut hits,
                    |row, a, b| {
                        z[row * sw + a..row * sw + b].fill(poly.rank);
                    },
                );
            }
            for (members, low) in &groups {
                if !members.iter().any(|&i| scan[i].bands.contains(&band)) {
                    continue;
                }
                cnt[..used].fill(0);
                top[..used].fill(0);
                has_low[..used].fill(false);
                for &i in members {
                    let poly = &polys[i];
                    if !scan[i].bands.contains(&band) {
                        continue;
                    }
                    fill(
                        poly,
                        &scan[i],
                        band,
                        sub_rows,
                        sw,
                        &mut hits,
                        |row, a, b| {
                            for k in row * sw + a..row * sw + b {
                                cnt[k] += 1;
                                top[k] = top[k].max(poly.rank);
                                has_low[k] |= poly.rank == *low;
                            }
                        },
                    );
                }
                let n = members.len() as u32;
                for k in 0..used {
                    let c = cnt[k];
                    let rank = match merge {
                        _ if c == 0 => 0,
                        MergeMode::Subtract => {
                            if c == 1 && has_low[k] {
                                *low
                            } else {
                                0
                            }
                        }
                        MergeMode::Intersect => {
                            if c == n {
                                top[k]
                            } else {
                                0
                            }
                        }
                        MergeMode::Exclude => {
                            if c % 2 == 1 {
                                top[k]
                            } else {
                                0
                            }
                        }
                        _ => top[k],
                    };
                    z[k] = z[k].max(rank);
                }
            }
            for py in y0..y1 {
                for px in 0..w {
                    chunk[(py - first_row) * w + px] = resolve(
                        &z,
                        sw,
                        (py - y0) * SS,
                        px * SS,
                        colors,
                        if backing.is_empty() {
                            0
                        } else {
                            backing[py * w + px]
                        },
                        (px, py),
                        shading,
                    );
                }
            }
        }
    });
    out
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
    short_edges: Vec<Vec<usize>>,
    long_edges: Vec<usize>,
}

impl ScanPoly {
    fn new(poly: &Poly, sub_height: usize) -> Self {
        let min_y = poly.pts.iter().fold(f64::INFINITY, |m, p| m.min(p[1]));
        let max_y = poly.pts.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p[1]));
        let first = sample_index(min_y, sub_height);
        let last = sample_index(max_y, sub_height);
        let start = first / SUB_ROWS;
        let end = if last > first {
            last.div_ceil(SUB_ROWS)
        } else {
            start
        };
        let bands = start..end;
        let mut short_edges = Vec::new();
        let mut long_edges = Vec::new();
        // Long contours (in particular after turbulence) can have millions
        // of small edges. Each band walks only the edges that cross it.
        // Keep long edges in one list to bound the size of the index.
        if poly.pts.len() >= 96 && bands.len() >= 3 {
            short_edges = vec![Vec::new(); bands.len()];
            for (i, (p, q)) in edges(&poly.pts).enumerate() {
                let a = sample_index(p[1].min(q[1]), sub_height);
                let b = sample_index(p[1].max(q[1]), sub_height);
                if a >= b {
                    continue;
                }
                let lo = a / SUB_ROWS - start;
                let hi = b.div_ceil(SUB_ROWS) - start;
                if hi - lo <= 4 {
                    for bin in &mut short_edges[lo..hi] {
                        bin.push(i);
                    }
                } else {
                    long_edges.push(i);
                }
            }
        }
        Self {
            bands,
            short_edges,
            long_edges,
        }
    }
}

fn edges(pts: &[Pt]) -> impl Iterator<Item = (Pt, Pt)> + '_ {
    pts.iter().copied().zip(pts.iter().copied().cycle().skip(1))
}

/// Calls `sink(row, x0, x1)` for every run of sub-samples the polygon covers.
fn fill(
    poly: &Poly,
    scan: &ScanPoly,
    band: usize,
    sub_rows: usize,
    sw: usize,
    hits: &mut [Vec<usize>; SUB_ROWS],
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
            row.push((sample_index(x, sw) << 1) | usize::from(!up));
        }
    };
    let pts = &poly.pts;
    if scan.short_edges.is_empty() {
        for (p, q) in edges(pts) {
            edge(p, q);
        }
    } else {
        let short = &scan.short_edges[band - scan.bands.start];
        for &i in short.iter().chain(&scan.long_edges) {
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
                sink(r, start, column);
            }
            inside = now;
        }
        row.clear();
    }
}

/// Colour of `rank` at the output position `at` (a sub-sample or pixel centre).
fn colour_at(colors: &[[f32; 4]], rank: u32, at: Pt, shading: Option<&Shading>) -> [f32; 4] {
    let c = colors[rank as usize];
    if let Some(sh) = shading {
        if let Some(g) = sh.grads.get(rank as usize).filter(|g| g.on) {
            let p = sh.map.invert(at);
            let (dx, dy) = ((p[0] - g.centre[0]) as f32, (p[1] - g.centre[1]) as f32);
            let ch = |k: usize| (c[k] + g.gx[k] * dx + g.gy[k] * dy).clamp(0.0, 1.0);
            return [ch(0), ch(1), ch(2), c[3]];
        }
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn resolve(
    z: &[u32],
    sw: usize,
    sy: usize,
    sx: usize,
    colors: &[[f32; 4]],
    back: u32,
    (px, py): (usize, usize),
    shading: Option<&Shading>,
) -> Rgba {
    let at = |j: usize, i: usize| match z[(sy + j) * sw + sx + i] {
        0 => back,
        r => r,
    };
    let raw = z[sy * sw + sx];
    let first = if raw == 0 { back } else { raw };
    let same = (0..SS).all(|j| z[(sy + j) * sw + sx..][..SS] == [raw; SS])
        || (back == first && (0..SS).all(|j| (0..SS).all(|i| at(j, i) == first)));
    if same {
        let c = colour_at(colors, first, [px as f64 + 0.5, py as f64 + 0.5], shading);
        return if c[3] > 0.5 { c } else { [0.0; 4] };
    }
    let mut sum = [0.0f32; 3];
    let mut opaque = 0u32;
    let s = SS as f64;
    for j in 0..SS {
        for i in 0..SS {
            let pos = [
                px as f64 + (i as f64 + 0.5) / s,
                py as f64 + (j as f64 + 0.5) / s,
            ];
            let c = colour_at(colors, at(j, i), pos, shading);
            if c[3] > 0.5 {
                sum[0] += c[0];
                sum[1] += c[1];
                sum[2] += c[2];
                opaque += 1;
            }
        }
    }
    if opaque == 0 {
        return [0.0; 4];
    }
    let o = opaque as f32;
    [sum[0] / o, sum[1] / o, sum[2] / o, o / (SS * SS) as f32]
}
