//! How deep every pixel is inside its region, the ridges of that, and their
//! skeletons: all regions of a segmentation at once.

use super::blur::{each, Shared};
use super::segment::{Area, Run};
use ae_plugin_kit::parallel::{new_rows, par_map};
use ae_plugin_kit::simd::with_avx2;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Rows without a pixel of another region.
const NONE: u16 = u16::MAX;

/// For every pixel the distance up or down to the nearest one of another
/// region, if there is one between the first and the last row of its own.
fn heights(labels: &[i32], areas: &[Area], runs: &[Run], w: usize, workers: usize) -> Vec<u16> {
    let h = labels.len() / w;
    // The runs in the first and in the last row of their region.
    let ends = |row: fn(&Area) -> usize| {
        let mut out = vec![Vec::new(); h];
        for r in runs {
            let (x, y) = (r.start as usize % w, r.start as usize / w);
            if row(&areas[r.label as usize]) == y {
                out[y].push((x, x + (r.end - r.start) as usize));
            }
        }
        out
    };
    let (tops, lows) = (ends(|a| a.y0), ends(|a| a.y1));
    let mut out: Vec<u16> = Vec::with_capacity(w * h);
    let to = Shared(out.as_mut_ptr());
    const STRIP: usize = 256;
    each(w.div_ceil(STRIP), workers, |s| {
        let (x0, n) = (s * STRIP, STRIP.min(w - s * STRIP));
        let labels = |y: usize| &labels[y * w + x0..][..n];
        let patch = |row: &mut [u16], ends: &[(usize, usize)]| {
            for &(a, b) in ends {
                let (a, b) = (a.max(x0), b.min(x0 + n));
                if a < b {
                    row[a - x0..b - x0].fill(NONE);
                }
            }
        };
        with_avx2(|| {
            let mut last = [0u16; STRIP];
            for y in 0..h {
                let (own, above) = (labels(y), labels(y.max(1) - 1));
                for ((d, a), b) in last.iter_mut().zip(own).zip(above) {
                    *d = if a == b { d.saturating_add(1) } else { 1 };
                }
                patch(&mut last, &tops[y]);
                // SAFETY: these columns are this thread's.
                unsafe { to.part(y * w + x0, n) }.copy_from_slice(&last[..n]);
            }
            for y in (0..h).rev() {
                let (own, below) = (labels(y), labels((y + 1).min(h - 1)));
                for ((d, a), b) in last.iter_mut().zip(own).zip(below) {
                    *d = if a == b { d.saturating_add(1) } else { 1 };
                }
                patch(&mut last, &lows[y]);
                // SAFETY: as above; written before.
                let row = unsafe { to.part(y * w + x0, n) };
                for (o, d) in row.iter_mut().zip(&last) {
                    *o = (*o).min(*d);
                }
            }
        })
    });
    // SAFETY: every strip was written.
    unsafe { out.set_len(w * h) };
    out
}

/// Working memory of [`depth_row`].
#[derive(Default)]
struct Room {
    squares: Vec<i32>,
    depths: Vec<i32>,
    /// Column, square of the height, and where it begins to be the nearest.
    stack: Vec<(i32, i32, i32)>,
}

/// Columns further away than this are left to the parabolas.
const NEAR: i32 = 32;

/// The distances of a run to its region's edge from the heights of its
/// columns. `left` and `right`: whether something else is beside it within
/// the region's columns.
#[inline(always)]
fn depth_row(heights: &[u16], left: bool, right: bool, out: &mut [f32], room: &mut Room) {
    let n = heights.len();
    let Room {
        squares,
        depths,
        stack,
    } = room;
    const FAR: i32 = 1 << 30;
    if left {
        // Look at the columns around, nearest first, while that helps. (Not
        // for the first column: there the parabolas are what they are.)
        squares.clear();
        squares.resize(n + 2 * NEAR as usize, FAR);
        depths.clear();
        depths.resize(n, 0);
        let mid = &mut squares[NEAR as usize..][..n];
        for (s, &v) in mid.iter_mut().zip(heights) {
            *s = if v == NONE { FAR } else { v as i32 * v as i32 };
        }
        let mut most = 0;
        for (x, d) in depths.iter_mut().enumerate() {
            let (a, b) = (
                x as i32 + 1,
                if right { n as i32 - x as i32 } else { 1 << 15 },
            );
            let e = a.min(b);
            *d = mid[x].min(e * e);
            most = most.max(*d);
        }
        if most <= NEAR * NEAR {
            let mut k = 1;
            while k * k < most {
                let at = |i: i32| &squares[(NEAR + i) as usize..][..n];
                let (a, b) = (at(-k), at(k));
                most = 0;
                for ((d, a), b) in depths.iter_mut().zip(a).zip(b) {
                    *d = (*d).min((*a).min(*b) + k * k);
                    most = most.max(*d);
                }
                k += 1;
            }
            for (o, d) in out.iter_mut().zip(depths.iter()) {
                *o = (*d as f32).sqrt();
            }
            return;
        }
    }
    // The lower envelope of parabolas (Meijster et al. 2000), one per
    // column. With `left`, column 0 is the one beside the run.
    stack.clear();
    let first = left as i32;
    if left {
        stack.push((0, 0, i32::MIN / 2));
    }
    let columns = heights.iter().zip(first..).filter(|c| *c.0 != NONE);
    let columns = columns.map(|(&v, x)| (x, v as i32 * v as i32));
    for (x, g) in columns.chain(right.then_some((first + n as i32, 0))) {
        let start = loop {
            let Some(&(sx, gs, t)) = stack.last() else {
                break i32::MIN / 2;
            };
            let over = (x * x + g) - (sx * sx + gs);
            // SAFETY: no larger than the numerator. The quotient of such
            // small integers never rounds up to the next one.
            let sep = unsafe { (over as f64 / (2 * (x - sx)) as f64).to_int_unchecked::<i32>() };
            if sep >= t {
                break sep + 1;
            }
            stack.pop();
        };
        stack.push((x, g, start));
    }
    if stack.is_empty() {
        out.fill((i32::MAX as f32).sqrt());
        return;
    }
    let mut end = n as i32 + first;
    for &(sx, gs, t) in stack.iter().rev() {
        let from = t.max(first);
        if from < end {
            for (o, x) in out[(from - first) as usize..(end - first) as usize]
                .iter_mut()
                .zip(from..)
            {
                *o = (((x - sx) * (x - sx) + gs) as f32).sqrt();
            }
            end = from;
        }
    }
}

/// Euclidean distance of every pixel to the nearest one that is not in its
/// region, looking only at the smallest rectangle around the region.
pub fn depths(
    labels: &[i32],
    areas: &[Area],
    (runs, rows): (&[Run], &[u32]),
    w: usize,
    workers: usize,
) -> Vec<f32> {
    let heights = heights(labels, areas, runs, w, workers);
    // SAFETY: floats, and every pixel is in a run.
    unsafe {
        new_rows(labels.len(), w, 16, workers, |y0, chunk: &mut [f32]| {
            let mut room = Room::default();
            let some = rows[y0] as usize..rows[y0 + chunk.len() / w] as usize;
            with_avx2(|| {
                for r in &runs[some] {
                    let (a, b) = (r.start as usize, r.end as usize);
                    let area = &areas[r.label as usize];
                    let (left, right) = (a % w > area.x0, (b - 1) % w < area.x1);
                    let out = &mut chunk[a - y0 * w..b - y0 * w];
                    depth_row(&heights[a..b], left, right, out, &mut room);
                }
            })
        })
    }
}

/// The pixels of every region that are at least as deep as their eight
/// neighbours of the same region: where each region's begin, and the pixels
/// in rows.
pub fn ridges(
    labels: &[i32],
    depths: &[f32],
    n: usize,
    w: usize,
    workers: usize,
) -> (Vec<u32>, Vec<u32>) {
    let h = labels.len() / w;
    const ROWS: usize = 16;
    let found = par_map(h.div_ceil(ROWS), workers, |k| {
        let mut out: Vec<u32> = Vec::new();
        with_avx2(|| {
            for y in k * ROWS..((k + 1) * ROWS).min(h) {
                let around = [y.max(1) - 1, y, (y + 1).min(h - 1)];
                let single = |x: usize| {
                    let i = y * w + x;
                    let near = around
                        .iter()
                        .flat_map(|y| [x.max(1) - 1, x, (x + 1).min(w - 1)].map(|x| y * w + x));
                    near.into_iter()
                        .all(|j| labels[j] != labels[i] || depths[j] <= depths[i])
                };
                let mut x = 0;
                while x < w {
                    if x > 0 && x + 32 < w {
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx2") {
                            let at = around.map(|y| y * w + x);
                            // SAFETY: AVX2 is present; 32 pixels and those
                            // around them are inside.
                            let mut top = unsafe { avx2::tops(labels, depths, at) };
                            while top != 0 {
                                out.push((y * w + x) as u32 + top.trailing_zeros());
                                top &= top - 1;
                            }
                            x += 32;
                            continue;
                        }
                    }
                    if single(x) {
                        out.push((y * w + x) as u32);
                    }
                    x += 1;
                }
            }
        });
        out
    });
    let mut first = vec![0u32; n + 2];
    let all = || {
        found
            .iter()
            .flatten()
            .map(|&i| (i, labels[i as usize] as usize))
    };
    for (_, l) in all() {
        first[l + 2] += 1;
    }
    for l in 0..n {
        first[l + 2] += first[l + 1];
    }
    let mut pixels = vec![0u32; first[n + 1] as usize];
    for (i, l) in all() {
        pixels[first[l + 1] as usize] = i;
        first[l + 1] += 1;
    }
    first.pop();
    (first, pixels)
}

/// A bitmap with an empty frame around it, so that every pixel has
/// eight neighbours. Empty between the uses.
#[derive(Default)]
pub struct Framed {
    /// With the frame.
    w: usize,
    px: Vec<u8>,
}

thread_local! {
    static FRAMED: RefCell<Framed> = RefCell::default();
}

impl Framed {
    /// Runs `f` with an empty bitmap, which `f` leaves empty.
    pub fn with<R>(w: usize, h: usize, f: impl FnOnce(&mut Framed) -> R) -> R {
        let mut framed = FRAMED.take();
        if framed.w != w + 2 || framed.px.len() < (w + 2) * (h + 2) {
            framed = Framed {
                w: w + 2,
                px: vec![0; (w + 2) * (h + 2)],
            };
        }
        let r = f(&mut framed);
        FRAMED.set(framed);
        r
    }

    /// Sets pixels of the picture; returns them as places in here.
    pub fn set(&mut self, pixels: &[u32]) -> Vec<u32> {
        let w = self.w as u32 - 2;
        let mut out = Vec::with_capacity(pixels.len());
        for &i in pixels {
            let at = (i / w + 1) * (w + 2) + i % w + 1;
            self.px[at as usize] = 1;
            out.push(at);
        }
        out
    }
}

/// Whether thinning takes a pixel away in the first and in the second step,
/// for the eight neighbours clockwise from north as bits.
const GOES: [[bool; 256]; 2] = {
    let mut out = [[false; 256]; 2];
    let mut n = 0;
    while n < 256 {
        let (mut turns, mut k) = (0, 0);
        while k < 8 {
            turns += (n >> k & 1 == 0 && n >> ((k + 1) % 8) & 1 == 1) as u32;
            k += 1;
        }
        let count = (n as u32).count_ones();
        if turns == 1 && count >= 2 && count <= 6 {
            // North 1, east 4, south 16, west 64.
            out[0][n] = n & 21 != 21 && n & 84 != 84;
            out[1][n] = n & 69 != 69 && n & 81 != 81;
        }
        n += 1;
    }
    out
};

/// Zhang-Suen thinning (at most 200 iterations) of the pixels `set`; returns
/// those that stay.
pub fn thin(img: &mut Framed, mut set: Vec<u32>, workers: usize) -> Vec<u32> {
    let fw = img.w;
    for _ in 0..200 {
        let mut changed = false;
        for goes in &GOES {
            let px = &img.px;
            let gone = |i: u32| {
                let i = i as usize;
                let around = [
                    i - fw,
                    i - fw + 1,
                    i + 1,
                    i + fw + 1,
                    i + fw,
                    i + fw - 1,
                    i - 1,
                    i - fw - 1,
                ];
                let mut n = 0;
                for (k, j) in around.into_iter().enumerate() {
                    n |= (px[j] as usize) << k;
                }
                goes[n & 255]
            };
            const PIECE: usize = 4096;
            let workers = if set.len() < 2 * PIECE { 1 } else { workers };
            let delete = par_map(set.len().div_ceil(PIECE), workers, |k| {
                let some = set[k * PIECE..].iter().take(PIECE);
                some.copied().filter(|&i| gone(i)).collect::<Vec<u32>>()
            })
            .concat();
            for &i in &delete {
                img.px[i as usize] = 0;
                changed = true;
            }
            if !delete.is_empty() {
                set.retain(|&i| img.px[i as usize] == 1);
            }
        }
        if !changed {
            break;
        }
    }
    set
}

/// Ordered pixel chains of a skeleton (x, y): start at the
/// remaining pixel with the fewest neighbours (ties:
/// topmost, leftmost), walk preferring to keep direction. Leaves the bitmap
/// empty.
pub fn skeleton_paths(img: &mut Framed, set: &[u32]) -> Vec<Vec<(f64, f64)>> {
    let fw = img.w as i32;
    let offs: [(i32, i32); 8] = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];
    let degree = |img: &Framed, i: i32| {
        offs.iter()
            .map(|o| img.px[(i + o.0 * fw + o.1) as usize] as u32)
            .sum::<u32>()
    };
    // Degrees only fall: a pixel is queued again when its degree does,
    // and an entry counts if it is still the pixel's degree.
    let mut queue: BinaryHeap<Reverse<(u32, u32)>> = set
        .iter()
        .map(|&i| Reverse((degree(img, i as i32), i)))
        .collect();
    let mut paths = Vec::new();
    while let Some(Reverse((d, i))) = queue.pop() {
        if img.px[i as usize] == 0 || degree(img, i as i32) != d {
            continue;
        }
        let mut cur = i as i32;
        let mut heading: Option<(i32, i32)> = None;
        let mut path = Vec::new();
        loop {
            path.push((((cur % fw) - 1) as f64, ((cur / fw) - 1) as f64));
            img.px[cur as usize] = 0;
            let mut best: Option<(i32, (i32, i32))> = None;
            for o in offs {
                let q = cur + o.0 * fw + o.1;
                if img.px[q as usize] == 0 {
                    continue;
                }
                queue.push(Reverse((degree(img, q), q as u32)));
                let dot = heading.map_or(0, |d| o.0 * d.0 + o.1 * d.1);
                if best.is_none_or(|b| dot > b.0) {
                    best = Some((dot, o));
                }
            }
            let Some((_, o)) = best else { break };
            heading = Some(o);
            cur += o.0 * fw + o.1;
        }
        paths.push(path);
    }
    paths
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// A bit for each of 32 pixels that no neighbour with its label is
    /// deeper than. `at`: the first one of them in the rows above, at and
    /// below.
    ///
    /// # Safety
    /// Needs AVX2, and a pixel on either side of the 32 in each row.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn tops(labels: &[i32], depths: &[f32], at: [usize; 3]) -> u32 {
        let mut bits = 0;
        for k in (0..32).step_by(8) {
            let own = _mm256_loadu_si256(labels.as_ptr().add(at[1] + k).cast());
            let deep = _mm256_loadu_ps(depths.as_ptr().add(at[1] + k));
            let mut any = _mm256_setzero_ps();
            for y in at {
                for x in [0, 1, 2] {
                    let i = y + k + x;
                    let l = _mm256_loadu_si256(labels.as_ptr().add(i).sub(1).cast());
                    let d = _mm256_loadu_ps(depths.as_ptr().add(i).sub(1));
                    let same = _mm256_castsi256_ps(_mm256_cmpeq_epi32(l, own));
                    let deeper = _mm256_cmp_ps::<_CMP_GT_OQ>(d, deep);
                    any = _mm256_or_ps(any, _mm256_and_ps(same, deeper));
                }
            }
            bits |= (_mm256_movemask_ps(any) as u32) << k;
        }
        !bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distance transform of a single mask that the depths come from.
    fn edt_squared(mask: &[bool], w: usize, h: usize) -> Vec<i32> {
        const INF: i32 = 1 << 28;
        let mut g = vec![INF; w * h];
        for x in 0..w {
            for up in [false, true] {
                let mut d = INF;
                for k in 0..h {
                    let y = if up { h - 1 - k } else { k };
                    d = if mask[y * w + x] { (d + 1).min(INF) } else { 0 };
                    g[y * w + x] = g[y * w + x].min(d);
                }
            }
        }
        let mut out = vec![0i32; w * h];
        for (row, out) in g.chunks(w).zip(out.chunks_mut(w)) {
            let (mut s, mut t): (Vec<usize>, Vec<i32>) = Default::default();
            for x in (0..w).filter(|&x| row[x] < INF) {
                let start = loop {
                    let Some(&sx) = s.last() else {
                        break i32::MIN / 2;
                    };
                    let (a, b) = (x as i32, sx as i32);
                    let over = (a * a + row[x] * row[x]) - (b * b + row[sx] * row[sx]);
                    let sep = over / (2 * (a - b));
                    if sep >= t[t.len() - 1] {
                        break sep + 1;
                    }
                    (s.pop(), t.pop());
                };
                s.push(x);
                t.push(start);
            }
            for (x, o) in out.iter_mut().enumerate() {
                let Some(k) = (0..s.len()).rev().find(|&k| k == 0 || t[k] <= x as i32) else {
                    *o = i32::MAX;
                    continue;
                };
                let d = x as i32 - s[k] as i32;
                *o = d * d + row[s[k]] * row[s[k]];
            }
        }
        out
    }

    #[test]
    fn depths_and_ridges_equal_those_of_single_regions() {
        let mut rng = ae_detmath::SplitMix64::new(42);
        for round in 0..60 {
            let (w, h) = [(97, 61), (130, 90), (13, 11), (1, 9), (9, 1), (40, 33)][round % 6];
            let few = 1 + round % 4;
            // Blocks of labels, now and then a pixel of another one.
            let size = 1 + round / 2;
            let many: Vec<i32> = (0..400)
                .map(|_| (rng.next_f64() * few as f64) as i32)
                .collect();
            let labels: Vec<i32> = (0..w * h)
                .map(|i| {
                    if rng.next_f64() < 0.03 && round % 3 > 0 {
                        return (rng.next_f64() * few as f64) as i32;
                    }
                    many[(i % w / size + i / w / size * 17) % 400]
                })
                .collect();
            let (mut runs, mut rows) = (Vec::new(), vec![0u32]);
            let mut areas = vec![Area::EMPTY; few];
            for y in 0..h {
                let mut x = 0;
                while x < w {
                    let a = x;
                    while x < w && labels[y * w + x] == labels[y * w + a] {
                        x += 1;
                    }
                    let run = Run {
                        start: (y * w + a) as u32,
                        end: (y * w + x) as u32,
                        label: labels[y * w + a] as u32,
                    };
                    areas[run.label as usize].add(&run, w);
                    runs.push(run);
                }
                rows.push(runs.len() as u32);
            }
            let got = depths(&labels, &areas, (&runs, &rows), w, 3);
            let (first, ridge) = ridges(&labels, &got, few, w, 3);
            for (l, a) in areas.iter().enumerate().filter(|a| a.1.size > 0.0) {
                let (bw, bh) = (a.x1 - a.x0 + 1, a.y1 - a.y0 + 1);
                let place = |i: usize| (a.y0 + i / bw) * w + a.x0 + i % bw;
                let mask: Vec<bool> = (0..bw * bh).map(|i| labels[place(i)] == l as i32).collect();
                let want = edt_squared(&mask, bw, bh);
                let dt: Vec<f32> = want.iter().map(|&d| (d as f32).sqrt()).collect();
                let mut tops = Vec::new();
                for i in (0..bw * bh).filter(|&i| mask[i]) {
                    assert_eq!(dt[i], got[place(i)], "round {round} label {l} at {i}");
                    let (x, y) = (i % bw, i / bw);
                    let mut m = 0.0f32;
                    for y in y.max(1) - 1..=(y + 1).min(bh - 1) {
                        for x in x.max(1) - 1..=(x + 1).min(bw - 1) {
                            m = m.max(dt[y * bw + x]);
                        }
                    }
                    if dt[i] == m {
                        tops.push(place(i) as u32);
                    }
                }
                assert_eq!(tops, ridge[first[l] as usize..first[l + 1] as usize]);
            }
        }
    }

    fn thinned(set: &[u32], w: usize, h: usize) -> Vec<u32> {
        Framed::with(w, h, |img| {
            let set = img.set(set);
            let set = thin(img, set, 1);
            let paths = skeleton_paths(img, &set);
            assert!(img.px.iter().all(|&p| p == 0));
            let mut out: Vec<u32> = paths
                .iter()
                .flatten()
                .map(|p| (p.1 as usize * w + p.0 as usize) as u32)
                .collect();
            out.sort_unstable();
            out
        })
    }

    #[test]
    fn thinning_keeps_a_line_and_shrinks_a_block() {
        // A 1-px horizontal line is already a skeleton.
        let line: Vec<u32> = (2..14).map(|x| 8 * 16 + x).collect();
        assert_eq!(thinned(&line, 16, 16), line);
        // A solid 9x9 block thins to something strictly inside
        // with far fewer pixels.
        let block: Vec<u32> = (0..81).map(|i| (3 + i / 9) * 16 + 3 + i % 9).collect();
        let skel = thinned(&block, 16, 16);
        assert!(!skel.is_empty() && skel.len() < 20, "{}", skel.len());
        for i in skel {
            assert!((4..11).contains(&(i % 16)) && (4..11).contains(&(i / 16)));
        }
    }
}
