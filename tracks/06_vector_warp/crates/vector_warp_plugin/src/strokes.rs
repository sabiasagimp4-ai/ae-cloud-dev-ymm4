//! Thin lines as strokes: a centre line with a width, drawn as one closed
//! outline per branch (offset both sides by the local half-width, round caps).
//!
//! A line that is only one or two pixels wide would otherwise be traced as a
//! sliver region whose two edges wander separately, or merged away. The skeleton
//! of the line (Zhang-Suen thinning), traced between end points and junctions,
//! gives the centre line; the distance transform gives the width. Every step is
//! deterministic and works on the line's own bounding box.

use ae_plugin_kit::parallel::new_rows;

use super::trace::{polygon_anchors, Anchor, Pt};

/// The label of dark lines in the components of [`line_bits`].
pub const DARK: u16 = 1;
/// The label of bright lines.
pub const BRIGHT: u16 = 2;

/// The pixels of thin lines, as bitmaps of whole words per row.
pub struct LineBits {
    pub dark: Vec<u64>,
    pub bright: Vec<u64>,
}

/// Thin lines, whatever colours the posterizing gave them: dark where a pixel
/// is darker than both sides of it, `k` pixels away, along some direction by at
/// least `min_drop` (the valley test along the four main directions), bright
/// where it is brighter by as much (the ridge test). A pixel that passes both
/// is dark; transparent pixels (`luma` is NaN) are neither.
pub fn line_bits(
    luma: &[f32],
    w: usize,
    h: usize,
    k: usize,
    min_drop: f32,
    workers: usize,
) -> LineBits {
    let k = k.max(1);
    let words = w.div_ceil(64);
    let rows = h.div_ceil(ae_plugin_kit::pool::pieces(workers));
    // One buffer with the two bitmaps of a row side by side, split below.
    // SAFETY: every element is written, none is read.
    let both: Vec<u64> = unsafe {
        new_rows(2 * words * h, 2 * words, rows, workers, |first, chunk| {
            for (y, row) in (first..).zip(chunk.chunks_mut(2 * words)) {
                let (dark, bright) = row.split_at_mut(words);
                // The rows `k` above and below, if both are inside.
                let v = if y >= k && y + k < h { k * w } else { 0 };
                super::kernels::line_row(luma, y * w, v, w, k, min_drop, dark, bright);
            }
        })
    };
    let half = |i: usize| {
        let rows = both.chunks_exact(2 * words);
        rows.flat_map(|r| &r[i * words..][..words])
            .copied()
            .collect()
    };
    LineBits {
        dark: half(0),
        bright: half(1),
    }
}

const NB: [(i32, i32); 8] = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
];

/// Bit `s` of entry `code`: sub-step `s` of the thinning takes a pixel out
/// whose neighbours are `code` (bit `i`: the one in direction `NB[i]`). The
/// conditions are written as in the paper, hence the allow.
#[allow(clippy::nonminimal_bool)]
const THIN: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut code = 0usize;
    while code < 256 {
        // The number of neighbours, and of steps from none to one around it.
        let b = (code as u8).count_ones();
        let a = (!(code as u8) & (code as u8).rotate_right(1)).count_ones();
        let n = code & 1 != 0;
        let e = code & 4 != 0;
        let s = code & 16 != 0;
        let w = code & 64 != 0;
        if b >= 2 && b <= 6 && a == 1 {
            let first = !(n && e && s) && !(e && s && w);
            let second = !(n && e && w) && !(n && s && w);
            table[code] = first as u8 | (second as u8) << 1;
        }
        code += 1;
    }
    table
};

/// Offsets of the neighbours in an image `w` wide.
fn around(w: usize) -> [isize; 8] {
    NB.map(|(dx, dy)| dy as isize * w as isize + dx as isize)
}

/// Zhang-Suen thinning: the pixels of `pix` (indices, none at the border of
/// the `w`-wide image of `cells`) that stay, in the same order.
fn thin(mut pix: Vec<u32>, w: usize, cells: usize) -> Vec<u32> {
    let nb = around(w);
    // For every pixel the neighbours that are left, kept up to date.
    let mut code = vec![0u8; cells];
    for &p in &pix {
        for (i, d) in nb.iter().enumerate() {
            code[(p as isize + d) as usize] |= 1 << (i ^ 4);
        }
    }
    let mut kill: Vec<u32> = Vec::new();
    loop {
        let before = pix.len();
        for step in 0..2 {
            kill.clear();
            pix.retain(|&p| {
                let out = THIN[code[p as usize] as usize] >> step & 1 == 1;
                if out {
                    kill.push(p);
                }
                !out
            });
            for &p in &kill {
                for (i, d) in nb.iter().enumerate() {
                    code[(p as isize + d) as usize] &= !(1 << (i ^ 4));
                }
            }
        }
        if pix.len() == before {
            return pix;
        }
    }
}

/// Centre lines of a skeleton: repeatedly the longest path through a connected
/// piece (found by two breadth-first searches), then the same on what is left
/// once the pixels next to that path are set aside, so side branches become
/// paths of their own. Short leftovers (corner pixels of the thinning) are
/// dropped unless nothing else was found. `skel`: indices in raster order,
/// none at the border.
fn branches(skel: &[u32], w: usize, cells: usize) -> Vec<Vec<(i32, i32)>> {
    let nb = around(w);
    let mut free = vec![false; cells];
    for &p in skel {
        free[p as usize] = true;
    }
    // Parents of a search, plus two: 0 = not visited, 1 = the start.
    let mut parent = vec![0u32; cells];
    let mut order: Vec<u32> = Vec::new();
    // Breadth-first search over free pixels from `s`; `order` is the visit
    // order.
    let bfs = |free: &[bool], parent: &mut [u32], order: &mut Vec<u32>, s: u32| {
        order.clear();
        order.push(s);
        parent[s as usize] = 1;
        let mut i = 0;
        while i < order.len() {
            let p = order[i];
            i += 1;
            for d in nb {
                let q = (p as isize + d) as usize;
                if free[q] && parent[q] == 0 {
                    parent[q] = p + 2;
                    order.push(q as u32);
                }
            }
        }
    };
    let mut out: Vec<Vec<(i32, i32)>> = Vec::new();
    for &s in skel {
        if !free[s as usize] {
            continue;
        }
        bfs(&free, &mut parent, &mut order, s);
        let a = order[order.len() - 1];
        for &p in &order {
            parent[p as usize] = 0;
        }
        bfs(&free, &mut parent, &mut order, a);
        let mut path = vec![order[order.len() - 1]];
        while parent[path[path.len() - 1] as usize] >= 2 {
            path.push(parent[path[path.len() - 1] as usize] - 2);
        }
        for &p in &order {
            parent[p as usize] = 0;
        }
        // Take the path and its neighbours out of play; the rest of the
        // piece is looked at again later.
        for &p in &path {
            free[p as usize] = false;
            for d in nb {
                free[(p as isize + d) as usize] = false;
            }
        }
        if path.len() >= 4 || out.is_empty() {
            let at = |&p: &u32| ((p as usize % w) as i32, (p as usize / w) as i32);
            out.push(path.iter().map(at).collect());
        }
    }
    out
}

/// `v.floor() as i64`, without the call that `floor` is on plain x86-64.
fn floor(v: f64) -> i64 {
    let i = v as i64;
    i - i64::from(v < i as f64)
}

fn dist(a: Pt, b: Pt) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Douglas-Peucker on the indices of `pts`; returns the kept indices.
fn simplify(pts: &[Pt], eps: f64) -> Vec<usize> {
    let n = pts.len();
    if n <= 2 {
        return (0..n).collect();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((a, b)) = stack.pop() {
        let (far, at) = super::kernels::farthest(&pts[a + 1..b], pts[a], pts[b], 0.0);
        if far > eps {
            let at = a + 1 + at.expect("farther than 0");
            keep[at] = true;
            stack.push((a, at));
            stack.push((at, b));
        }
    }
    (0..n).filter(|&i| keep[i]).collect()
}

/// Stroke outlines of one thin component given by its `pixels` (indices into a
/// `w`-wide image). Each outline is a closed anchor path; `smooth` gives
/// curved sides, otherwise straight ones.
pub fn stroke_outlines(
    pixels: impl Iterator<Item = u32>,
    w: usize,
    smooth: bool,
) -> Vec<Vec<Anchor>> {
    let pix: Vec<(i32, i32)> = pixels
        .map(|p| ((p as usize % w) as i32, (p as usize / w) as i32))
        .collect();
    if pix.is_empty() {
        return Vec::new();
    }
    let (x0, y0) = (
        pix.iter().map(|p| p.0).min().unwrap() - 2,
        pix.iter().map(|p| p.1).min().unwrap() - 2,
    );
    let (x1, y1) = (
        pix.iter().map(|p| p.0).max().unwrap() + 3,
        pix.iter().map(|p| p.1).max().unwrap() + 3,
    );
    let (bw, bh) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut mask = vec![false; bw * bh];
    let mut inner: Vec<u32> = pix
        .iter()
        .map(|&(x, y)| (y - y0) as u32 * bw as u32 + (x - x0) as u32)
        .collect();
    inner.sort_unstable();
    for &p in &inner {
        mask[p as usize] = true;
    }
    let skel = thin(inner, bw, bw * bh);
    let chains = branches(&skel, bw, bw * bh);
    // Across the line at a point: how far the mask extends on each side, in
    // steps of a quarter pixel. That centres the point and gives the half
    // width, whether the line is an odd or an even number of pixels wide.
    let cell = |x: f64, y: f64| {
        let (cx, cy) = (floor(x), floor(y));
        cx >= 0
            && cy >= 0
            && (cx as usize) < bw
            && (cy as usize) < bh
            && mask[cy as usize * bw + cx as usize]
    };
    let reach = |p: Pt, n: Pt| -> f64 {
        let mut t = 0.0;
        while t < 8.0 && cell(p[0] + n[0] * (t + 0.25), p[1] + n[1] * (t + 0.25)) {
            t += 0.25;
        }
        t + 0.125
    };
    let mut out = Vec::new();
    for c in chains {
        let raw: Vec<Pt> = c
            .iter()
            .map(|&(x, y)| [x as f64 + 0.5, y as f64 + 0.5])
            .collect();
        let mut pts: Vec<Pt> = Vec::with_capacity(raw.len());
        let mut half: Vec<f64> = Vec::with_capacity(raw.len());
        for i in 0..raw.len() {
            let (a, b) = (raw[i.saturating_sub(2)], raw[(i + 2).min(raw.len() - 1)]);
            let d = [b[0] - a[0], b[1] - a[1]];
            let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
            if l < 1e-9 {
                pts.push(raw[i]);
                half.push(0.5);
                continue;
            }
            let nrm = [-d[1] / l, d[0] / l];
            let (up, down) = (reach(raw[i], nrm), reach(raw[i], [-nrm[0], -nrm[1]]));
            let shift = (up - down) / 2.0;
            pts.push([raw[i][0] + nrm[0] * shift, raw[i][1] + nrm[1] * shift]);
            half.push(((up + down) / 2.0).max(0.45));
        }
        for p in pts.iter_mut() {
            p[0] += x0 as f64;
            p[1] += y0 as f64;
        }
        let n = pts.len();
        if n == 1 {
            pts.push(pts[0]);
            half.push(half[0]);
        }
        // Smooth the stair steps of the skeleton and its width.
        let (mut p0, mut h0) = (pts.clone(), half.clone());
        for _ in 0..6 {
            p0.copy_from_slice(&pts);
            h0.copy_from_slice(&half);
            for i in 1..p0.len().saturating_sub(1) {
                pts[i] = [
                    (p0[i - 1][0] + 2.0 * p0[i][0] + p0[i + 1][0]) / 4.0,
                    (p0[i - 1][1] + 2.0 * p0[i][1] + p0[i + 1][1]) / 4.0,
                ];
                half[i] = (h0[i - 1] + 2.0 * h0[i] + h0[i + 1]) / 4.0;
            }
        }
        let kept = simplify(&pts, 0.8);
        let p: Vec<Pt> = kept.iter().map(|&i| pts[i]).collect();
        let hw: Vec<f64> = kept.iter().map(|&i| half[i]).collect();
        let m = p.len();
        if m < 2
            || dist(p[0], p[m - 1]) + (0..m - 1).map(|i| dist(p[i], p[i + 1])).sum::<f64>() < 1e-6
        {
            continue;
        }
        let dir = |i: usize| -> Pt {
            let (a, b) = (p[i.saturating_sub(1)], p[(i + 1).min(m - 1)]);
            let d = [b[0] - a[0], b[1] - a[1]];
            let l = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-9);
            [d[0] / l, d[1] / l]
        };
        let mut left: Vec<Pt> = Vec::new();
        let mut right: Vec<Pt> = Vec::new();
        for i in 0..m {
            let t = dir(i);
            let nrm = [-t[1], t[0]];
            left.push([p[i][0] + nrm[0] * hw[i], p[i][1] + nrm[1] * hw[i]]);
            right.push([p[i][0] - nrm[0] * hw[i], p[i][1] - nrm[1] * hw[i]]);
        }
        let mut poly: Vec<Pt> = left;
        // Round cap at the far end: from the left side round to the right side.
        let cap = |c: Pt, t: Pt, r: f64, from_left: bool| -> Vec<Pt> {
            let nrm = [-t[1], t[0]];
            // One point at the tip: the smooth handles round the end off.
            (2..3)
                .map(|k| {
                    let a = std::f64::consts::PI * k as f64 / 4.0;
                    let (cs, sn) = (a.cos(), a.sin());
                    let s = if from_left { 1.0 } else { -1.0 };
                    [
                        c[0] + r * (s * nrm[0] * cs + t[0] * sn),
                        c[1] + r * (s * nrm[1] * cs + t[1] * sn),
                    ]
                })
                .collect()
        };
        poly.extend(cap(p[m - 1], dir(m - 1), hw[m - 1], true));
        poly.extend(right.into_iter().rev());
        let t0 = dir(0);
        poly.extend(cap(p[0], [-t0[0], -t0[1]], hw[0], true));
        out.push(polygon_anchors(&poly, smooth));
    }
    out
}

#[cfg(test)]
mod stroke_tests {
    use super::*;

    #[test]
    fn a_curved_line_gives_a_tight_outline() {
        let w = 200usize;
        let mut px = Vec::new();
        for x in 20..180usize {
            let y = 40.0 + 30.0 * ((x as f64 - 20.0) / 160.0 * std::f64::consts::PI).sin();
            for dy in 0..2 {
                px.push(((y as usize + dy) * w + x) as u32);
            }
        }
        let outs = stroke_outlines(px.into_iter(), w, true);
        assert_eq!(outs.len(), 1, "one branch");
        let a = &outs[0];
        // every anchor and handle tip stays near the line (|y - centre| < 6)
        for q in a {
            let x = q.p[0];
            let cy = 41.0 + 30.0 * ((x - 20.0) / 160.0 * std::f64::consts::PI).sin();
            assert!((q.p[1] - cy).abs() < 4.0, "anchor {:?} off the line", q.p);
            assert!(
                q.hin[0].abs() < 70.0 && q.hin[1].abs() < 30.0,
                "handle {:?}",
                q.hin
            );
        }
    }
}
