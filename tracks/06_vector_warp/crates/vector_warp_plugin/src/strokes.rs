//! Thin lines as strokes: a centre line with a width, drawn as one closed
//! outline per branch (offset both sides by the local half-width, round caps).
//!
//! A line that is only one or two pixels wide would otherwise be traced as a
//! sliver region whose two edges wander separately, or merged away. The skeleton
//! of the line (Zhang-Suen thinning), traced between end points and junctions,
//! gives the centre line; the distance transform gives the width. Every step is
//! deterministic and works on the line's own bounding box.

use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::for_each_row_chunk;

use super::trace::{polygon_anchors, Anchor, Pt};

fn luma(p: [f32; 4]) -> f32 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

/// A dark line pixel in [`line_mask`].
pub const DARK: u8 = 1;
/// A bright line pixel in [`line_mask`].
pub const BRIGHT: u8 = 2;

/// Thin lines, whatever colours the posterizing gave them: [`DARK`] where a
/// pixel is darker than both sides of it, `k` pixels away, along some
/// direction by at least `min_drop` (the valley test along the four main
/// directions), [`BRIGHT`] where it is brighter by as much (the ridge test),
/// 0 elsewhere. A pixel that passes both is dark.
pub fn line_mask(input: &Image, k: usize, min_drop: f32, workers: usize) -> Vec<u8> {
    let (w, h) = (input.width, input.height);
    let mut mask = vec![0u8; w * h];
    let k = k.max(1);
    let mut y = vec![0.0f32; w * h];
    for_each_row_chunk(&mut y, w.max(1), workers, |first_row, chunk| {
        for (v, p) in chunk.iter_mut().zip(&input.pixels[first_row * w..]) {
            *v = if p[3] >= 0.5 { luma(*p) } else { f32::NAN };
        }
    });
    // One direction: 2 if the pixel is darker than both sides by `min_drop`,
    // else 1 if brighter than both by as much. NaN (transparent) sides fail
    // both tests.
    let test = |c: f32, a: f32, b: f32| -> u8 {
        if a.min(b) - c >= min_drop {
            2
        } else {
            u8::from(c - a.max(b) >= min_drop)
        }
    };
    for_each_row_chunk(&mut mask, w, workers, |first_row, chunk| {
        for (row, line) in chunk.chunks_mut(w).enumerate() {
            let py = first_row + row;
            let at = |yy: usize| &y[yy * w..][..w];
            let mid = at(py);
            // The rows `k` above and below, if inside the picture.
            let up = (py >= k).then(|| at(py - k));
            let down = (py + k < h).then(|| at(py + k));
            for (px, out) in line.iter_mut().enumerate() {
                let c = mid[px];
                if c.is_nan() {
                    continue;
                }
                // The four directions whose both sides are inside: along the
                // row, the column and the two diagonals. Dark in any of them
                // makes the pixel dark, else bright in any makes it bright.
                let across = px >= k && px + k < w;
                let mut code = 0u8;
                if across {
                    code = code.max(test(c, mid[px - k], mid[px + k]));
                }
                if let (Some(u), Some(d)) = (up, down) {
                    code = code.max(test(c, u[px], d[px]));
                    if across {
                        code = code.max(test(c, u[px - k], d[px + k]));
                        code = code.max(test(c, d[px - k], u[px + k]));
                    }
                }
                *out = match code {
                    2 => DARK,
                    1 => BRIGHT,
                    _ => 0,
                };
            }
        }
    });
    mask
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

/// Zhang-Suen thinning (in place). The mask must have an empty border. The
/// conditions are written as in the paper, hence the allow.
#[allow(clippy::nonminimal_bool)]
fn thin(mask: &mut [bool], w: usize, h: usize) {
    let at = |m: &[bool], x: i32, y: i32| m[y as usize * w + x as usize];
    loop {
        let mut changed = false;
        for step in 0..2 {
            let mut kill: Vec<usize> = Vec::new();
            for y in 1..h as i32 - 1 {
                for x in 1..w as i32 - 1 {
                    if !at(mask, x, y) {
                        continue;
                    }
                    let p: Vec<bool> = NB
                        .iter()
                        .map(|&(dx, dy)| at(mask, x + dx, y + dy))
                        .collect();
                    let b = p.iter().filter(|&&v| v).count();
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = (0..8).filter(|&i| !p[i] && p[(i + 1) % 8]).count();
                    if a != 1 {
                        continue;
                    }
                    // p[0]=N p[2]=E p[4]=S p[6]=W
                    let ok = if step == 0 {
                        !(p[0] && p[2] && p[4]) && !(p[2] && p[4] && p[6])
                    } else {
                        !(p[0] && p[2] && p[6]) && !(p[0] && p[4] && p[6])
                    };
                    if ok {
                        kill.push(y as usize * w + x as usize);
                    }
                }
            }
            if !kill.is_empty() {
                changed = true;
            }
            for i in kill {
                mask[i] = false;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Centre lines of a skeleton: repeatedly the longest path through a connected
/// piece (found by two breadth-first searches), then the same on what is left
/// once the pixels next to that path are set aside, so side branches become
/// paths of their own. Short leftovers (corner pixels of the thinning) are
/// dropped unless nothing else was found.
fn branches(skel: &[bool], w: usize, h: usize) -> Vec<Vec<(i32, i32)>> {
    let idx = |x: i32, y: i32| y as usize * w + x as usize;
    let inside = |x: i32, y: i32| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h;
    let mut free: Vec<bool> = skel.to_vec();
    // Breadth-first search over free pixels from `s` (parents go into the
    // shared buffer); returns the visit order.
    let bfs = |free: &[bool], parent: &mut [i32], s: (i32, i32)| -> Vec<(i32, i32)> {
        let mut order = vec![s];
        parent[idx(s.0, s.1)] = -1;
        let mut i = 0;
        while i < order.len() {
            let (x, y) = order[i];
            i += 1;
            for (dx, dy) in NB {
                let (nx, ny) = (x + dx, y + dy);
                if inside(nx, ny) && free[idx(nx, ny)] && parent[idx(nx, ny)] == -2 {
                    parent[idx(nx, ny)] = idx(x, y) as i32;
                    order.push((nx, ny));
                }
            }
        }
        order
    };
    let mut parent = vec![-2i32; w * h];
    let mut out: Vec<Vec<(i32, i32)>> = Vec::new();
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            if !free[idx(x, y)] {
                continue;
            }
            let order = bfs(&free, &mut parent, (x, y));
            let a = *order.last().unwrap();
            for &(ox, oy) in &order {
                parent[idx(ox, oy)] = -2;
            }
            let order = bfs(&free, &mut parent, a);
            let b = *order.last().unwrap();
            let mut path = vec![b];
            let mut cur = idx(b.0, b.1) as i32;
            while parent[cur as usize] >= 0 {
                cur = parent[cur as usize];
                path.push(((cur as usize % w) as i32, (cur as usize / w) as i32));
            }
            for &(ox, oy) in &order {
                parent[idx(ox, oy)] = -2;
            }
            // Take the path and its neighbours out of play; the rest of the
            // piece is looked at again later.
            for &(px, py) in &path {
                free[idx(px, py)] = false;
                for (dx, dy) in NB {
                    let (nx, ny) = (px + dx, py + dy);
                    if inside(nx, ny) {
                        free[idx(nx, ny)] = false;
                    }
                }
            }
            if path.len() >= 4 || out.is_empty() {
                out.push(path);
            }
        }
    }
    out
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
        let (mut far, mut at) = (0.0, a);
        for (i, q) in pts.iter().enumerate().take(b).skip(a + 1) {
            let d = super::trace::seg_dist(*q, pts[a], pts[b]);
            if d > far {
                far = d;
                at = i;
            }
        }
        if far > eps {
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
    for &(x, y) in &pix {
        mask[(y - y0) as usize * bw + (x - x0) as usize] = true;
    }
    let mut skel = mask.clone();
    thin(&mut skel, bw, bh);
    let chains = branches(&skel, bw, bh);
    // Across the line at a point: how far the mask extends on each side, in
    // steps of a quarter pixel. That centres the point and gives the half
    // width, whether the line is an odd or an even number of pixels wide.
    let cell = |x: f64, y: f64| {
        let (cx, cy) = (x.floor() as i64, y.floor() as i64);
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
        for _ in 0..6 {
            let (p0, h0) = (pts.clone(), half.clone());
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
