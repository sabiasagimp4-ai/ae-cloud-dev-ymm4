//! Flat-colour segmentation, distance transform and skeletons for
//! Artistic Vision and Composition.
//!
//! Regions are kept as horizontal runs of pixels, of which there are far
//! fewer than pixels. Region numbers, merge order and every sum follow
//! the prototype's (numpy's) order, whatever the number of workers.

use super::{gauss_rgb, Rgb};
use ae_plugin_kit::parallel::{for_each_row_chunk, par_map, par_rows};
use ae_plugin_kit::simd::with_avx2;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Pixels `start..end` of the image, all in one row and one region.
#[derive(Clone, Copy)]
pub struct Run {
    pub start: u32,
    pub end: u32,
    pub label: u32,
}

/// A labelled segmentation with per-region statistics.
pub struct Segmentation {
    pub n: usize,
    /// Row-major.
    runs: Vec<Run>,
    /// First run of each row (and the end).
    rows: Vec<u32>,
    pub sizes: Vec<f64>,
    pub means: Vec<Rgb>,
}

fn dist2(a: Rgb, b: Rgb) -> f64 {
    (0..3)
        .map(|c| {
            let d = a[c] as f64 - b[c] as f64;
            d * d
        })
        .sum()
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let up = parent[parent[i as usize] as usize];
        parent[i as usize] = up;
        i = up;
    }
    i
}

/// The smaller index becomes the root.
fn unite(parent: &mut [u32], a: u32, b: u32) {
    let (a, b) = (find(parent, a), find(parent, b));
    if a != b {
        parent[a.max(b) as usize] = a.min(b);
    }
}

/// Calls `f(i, j)` for the runs `i` of one row and `j` of the next whose
/// columns touch, up to `reach` columns apart (1: diagonally).
fn touching(
    runs: &[Run],
    upper: std::ops::Range<usize>,
    lower: std::ops::Range<usize>,
    w: u32,
    reach: u32,
    mut f: impl FnMut(usize, usize),
) {
    let (mut i, mut j) = (upper.start, lower.start);
    while i < upper.end && j < lower.end {
        let (a0, a1) = (runs[i].start + w, runs[i].end + w);
        let (b0, b1) = (runs[j].start, runs[j].end);
        if a0 < b1 + reach && b0 < a1 + reach {
            f(i, j);
        }
        if a1 < b1 {
            i += 1;
        } else if b1 < a1 {
            j += 1;
        } else {
            // both end here; diagonal contact with the next ones
            if reach > 0 {
                if j + 1 < lower.end {
                    f(i, j + 1);
                }
                if i + 1 < upper.end {
                    f(i + 1, j);
                }
            }
            i += 1;
            j += 1;
        }
    }
}

impl Segmentation {
    /// Measures the regions; every label in 0..n is in use.
    fn new(runs: Vec<Run>, rows: Vec<u32>, n: usize, src: &[Rgb], workers: usize) -> Self {
        // Each worker sums its own regions over the image in order.
        let parts = if src.len() < 100_000 || workers < 8 {
            1
        } else {
            16usize
        };
        let bits = parts.trailing_zeros();
        let sums = par_map(parts, parts, |t| {
            let mut acc = vec![[0.0f64; 4]; n.div_ceil(parts)];
            for r in runs.iter().filter(|r| r.label as usize & (parts - 1) == t) {
                let a = &mut acc[r.label as usize >> bits];
                a[3] += (r.end - r.start) as f64;
                for p in &src[r.start as usize..r.end as usize] {
                    for c in 0..3 {
                        a[c] += p[c] as f64;
                    }
                }
            }
            acc
        });
        let of = |r: usize| sums[r & (parts - 1)][r >> bits];
        let sizes = (0..n).map(|r| of(r)[3]).collect();
        let means = (0..n)
            .map(|r| {
                let s = of(r);
                let k = s[3].max(1.0);
                [(s[0] / k) as f32, (s[1] / k) as f32, (s[2] / k) as f32]
            })
            .collect();
        Self {
            n,
            runs,
            rows,
            sizes,
            means,
        }
    }

    /// One label per pixel.
    pub fn labels(&self, workers: usize) -> Vec<i32> {
        self.per_pixel(workers, |l| l as i32)
    }

    /// A value of the pixel's region per pixel.
    pub fn per_pixel<T: Copy + Default + Send>(
        &self,
        workers: usize,
        f: impl Fn(usize) -> T + Sync,
    ) -> Vec<T> {
        let h = self.rows.len() - 1;
        let w = self.runs.last().map_or(0, |r| r.end as usize) / h.max(1);
        let mut out = vec![T::default(); w * h];
        for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
            let (a, b) = (
                self.rows[y0] as usize,
                self.rows[y0 + chunk.len() / w] as usize,
            );
            for r in &self.runs[a..b] {
                chunk[r.start as usize - y0 * w..r.end as usize - y0 * w].fill(f(r.label as usize));
            }
        });
        out
    }

    /// The runs of every region, in row-major order.
    pub fn members(&self) -> Vec<Vec<Run>> {
        let mut out = vec![Vec::new(); self.n];
        for r in &self.runs {
            out[r.label as usize].push(*r);
        }
        out
    }

    /// Regions sharing an edge, as `neighbours[first[r]..first[r + 1]]`,
    /// possibly with repeats.
    fn neighbours(&self, workers: usize) -> (Vec<u32>, Vec<u32>) {
        let h = self.rows.len() - 1;
        let w = self.runs.last().map_or(0, |r| r.end) / h.max(1) as u32;
        let parts = workers.clamp(1, h.max(1));
        let per = h.div_ceil(parts).max(1);
        let pairs = par_map(h.div_ceil(per), parts, |t| {
            let mut out: Vec<(u32, u32)> = Vec::new();
            for y in t * per..((t + 1) * per).min(h) {
                let row = self.rows[y] as usize..self.rows[y + 1] as usize;
                let mut last = (u32::MAX, u32::MAX);
                let mut link = |i: usize, j: usize| {
                    let (a, b) = (self.runs[i].label, self.runs[j].label);
                    if a != b && (a, b) != last {
                        last = (a, b);
                        out.push((a, b));
                    }
                };
                for i in row.start + 1..row.end {
                    link(i - 1, i);
                }
                if y + 1 < h {
                    touching(
                        &self.runs,
                        row.clone(),
                        row.end..self.rows[y + 2] as usize,
                        w,
                        0,
                        link,
                    );
                }
            }
            out
        });
        let mut first = vec![0u32; self.n + 1];
        for &(a, b) in pairs.iter().flatten() {
            first[a as usize] += 1;
            first[b as usize] += 1;
        }
        let mut sum = 0;
        for f in first.iter_mut() {
            sum += *f;
            *f = sum;
        }
        let mut flat = vec![0u32; sum as usize];
        for &(a, b) in pairs.iter().flatten() {
            for (r, o) in [(a, b), (b, a)] {
                first[r as usize] -= 1;
                flat[first[r as usize] as usize] = o;
            }
        }
        (first, flat)
    }

    /// Relabels through the merge forest: the surviving regions keep
    /// their order, and runs that now belong together become one.
    fn merged(self, parent: &mut [u32], src: &[Rgb], workers: usize) -> Self {
        let mut n = 0;
        let mut ids = vec![0u32; self.n];
        for i in 0..self.n as u32 {
            if parent[i as usize] == i {
                ids[i as usize] = n;
                n += 1;
            }
        }
        for i in 0..self.n as u32 {
            ids[i as usize] = ids[find(parent, i) as usize];
        }
        let h = self.rows.len() - 1;
        let per = h.div_ceil(workers.max(1)).max(1);
        let parts = par_map(h.div_ceil(per), workers, |t| {
            let (mut runs, mut rows): (Vec<Run>, Vec<u32>) = Default::default();
            for y in t * per..((t + 1) * per).min(h) {
                rows.push(runs.len() as u32);
                let mut open: Option<Run> = None;
                for r in &self.runs[self.rows[y] as usize..self.rows[y + 1] as usize] {
                    let label = ids[r.label as usize];
                    match &mut open {
                        Some(o) if o.label == label => o.end = r.end,
                        _ => runs.extend(open.replace(Run { label, ..*r })),
                    }
                }
                runs.extend(open);
            }
            (runs, rows)
        });
        let (mut runs, mut rows) = (
            Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum()),
            Vec::with_capacity(h + 1),
        );
        for (part, starts) in parts {
            let base = runs.len() as u32;
            rows.extend(starts.iter().map(|s| base + s));
            runs.extend(part);
        }
        rows.push(runs.len() as u32);
        Self::new(runs, rows, n as usize, src, workers)
    }

    /// Region `r` becomes part of `t`: size and mean.
    fn absorb(&mut self, r: usize, t: usize) {
        let (sr, st) = (self.sizes[r], self.sizes[t]);
        for c in 0..3 {
            self.means[t][c] =
                ((self.means[t][c] as f64 * st + self.means[r][c] as f64 * sr) / (st + sr)) as f32;
        }
        self.sizes[t] += sr;
        self.sizes[r] = 0.0;
    }
}

/// 8-connected components of the quantised colours, numbered by colour
/// and then by their first pixel.
fn components(
    blurred: &[Rgb],
    w: usize,
    h: usize,
    step: f32,
    workers: usize,
) -> (Vec<Run>, Vec<u32>, usize) {
    let parts = workers.clamp(1, h);
    let per = h.div_ceil(parts);
    let chunks = par_map(h.div_ceil(per), parts, |t| {
        let (mut runs, mut keys, mut rows): (Vec<Run>, Vec<i64>, Vec<usize>) = Default::default();
        let mut row = vec![0i64; w];
        for y in t * per..((t + 1) * per).min(h) {
            with_avx2(|| {
                for (k, p) in row.iter_mut().zip(&blurred[y * w..(y + 1) * w]) {
                    let q = p.map(|v| (v / step).round_ties_even() as i64);
                    *k = (q[0] * 512 + q[1]) * 512 + q[2];
                }
            });
            rows.push(runs.len());
            let mut x = 0;
            while x < w {
                let x0 = x;
                while x < w && row[x] == row[x0] {
                    x += 1;
                }
                runs.push(Run {
                    start: (y * w + x0) as u32,
                    end: (y * w + x) as u32,
                    label: 0,
                });
                keys.push(row[x0]);
            }
        }
        rows.push(runs.len());
        let mut parent: Vec<u32> = (0..runs.len() as u32).collect();
        for r in rows.windows(3) {
            touching(&runs, r[0]..r[1], r[1]..r[2], w as u32, 1, |i, j| {
                if keys[i] == keys[j] {
                    unite(&mut parent, i as u32, j as u32);
                }
            });
        }
        rows.pop();
        (runs, keys, rows, parent)
    });
    let total = chunks.iter().map(|c| c.0.len()).sum();
    let (mut runs, mut keys, mut parent) = (
        Vec::with_capacity(total),
        Vec::with_capacity(total),
        Vec::with_capacity(total),
    );
    let mut rows: Vec<u32> = Vec::with_capacity(h + 1);
    let mut seams = Vec::new();
    for (r, k, y, p) in chunks {
        let base = runs.len() as u32;
        seams.push(rows.len());
        runs.extend(r);
        keys.extend(k);
        rows.extend(y.iter().map(|&i| base + i as u32));
        parent.extend(p.iter().map(|&i| base + i));
    }
    rows.push(total as u32);
    for &y in &seams[1..] {
        let r = [y - 1, y, y + 1].map(|y| rows[y] as usize);
        touching(&runs, r[0]..r[1], r[1]..r[2], w as u32, 1, |i, j| {
            if keys[i] == keys[j] {
                unite(&mut parent, i as u32, j as u32);
            }
        });
    }
    let mut roots: Vec<(i64, u32)> = (0..total)
        .filter(|&i| parent[i] == i as u32)
        .map(|i| (keys[i], i as u32))
        .collect();
    roots.sort_unstable();
    let mut number = vec![0u32; total];
    for (n, &(_, i)) in roots.iter().enumerate() {
        number[i as usize] = n as u32;
    }
    for (i, r) in runs.iter_mut().enumerate() {
        r.label = number[find(&mut parent, i as u32) as usize];
    }
    (runs, rows, roots.len())
}

/// Asks for `items[i]` to be brought into the cache.
#[inline(always)]
fn fetch<T>(items: &[T], i: u32) {
    #[cfg(target_arch = "x86_64")]
    if let Some(item) = items.get(i as usize) {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: a hint about a live reference; SSE is part of x86_64.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(item as *const T as *const i8) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (items, i);
}

/// Flat-colour segmentation: connected components of the
/// quantised, slightly blurred image; regions below
/// `min_size` merge into the most similar neighbour (ties:
/// lowest label), in rounds.
pub fn segment(
    src: &[Rgb],
    w: usize,
    h: usize,
    step: f32,
    min_size: f64,
    blur: f32,
    workers: usize,
) -> Segmentation {
    const END: u32 = u32::MAX;
    let blurred = gauss_rgb(src, w, h, blur, workers);
    let (runs, rows, n) = components(&blurred, w, h, step, workers);
    let seg = Segmentation::new(runs, rows, n, src, workers);
    let (first, flat) = seg.neighbours(workers);
    // Everything about a region side by side: the merging jumps around.
    // The neighbours of a merged region are the lists of its parts: a
    // chain through `next`, whose end is `tail` of the surviving region.
    #[derive(Clone, Copy)]
    struct Region {
        size: f64,
        mean: Rgb,
        parent: u32,
        next: u32,
        tail: u32,
    }
    let mut regions: Vec<Region> = (0..n)
        .map(|i| Region {
            size: seg.sizes[i],
            mean: seg.means[i],
            parent: i as u32,
            next: END,
            tail: i as u32,
        })
        .collect();
    let root = |regions: &mut [Region], mut i: u32| {
        while regions[i as usize].parent != i {
            let up = regions[regions[i as usize].parent as usize].parent;
            regions[i as usize].parent = up;
            i = up;
        }
        i
    };
    let mut small: Vec<u32> = (0..n as u32).collect();
    // Merge rounds (the prototype caps at 40).
    for _ in 0..40 {
        small.retain(|&r| {
            let size = regions[r as usize].size;
            size > 0.0 && size < min_size
        });
        if small.is_empty() {
            break;
        }
        let mut merged_any = false;
        for (k, &r) in small.iter().enumerate() {
            // The next regions and their neighbours are all over memory:
            // have them on their way before they are needed.
            if let Some(&next) = small.get(k + 24) {
                fetch(&regions, next);
                fetch(&first, next);
            }
            if let Some(&next) = small.get(k + 16) {
                fetch(&flat, first[next as usize]);
            }
            if let Some(&next) = small.get(k + 8) {
                for &o in flat[first[next as usize] as usize..first[next as usize + 1] as usize]
                    .iter()
                    .take(12)
                {
                    fetch(&regions, o);
                }
            }
            let ru = r as usize;
            let own = regions[ru];
            if own.size == 0.0 || own.size >= min_size {
                continue;
            }
            let mut best: Option<(f64, u32)> = None;
            let mut part = r;
            while part != END {
                for &o in &flat[first[part as usize] as usize..first[part as usize + 1] as usize] {
                    let t = root(&mut regions, o);
                    if t == r || best.is_some_and(|b| b.1 == t) {
                        continue;
                    }
                    let d = dist2(own.mean, regions[t as usize].mean);
                    if best.is_none_or(|b| d < b.0 || (d == b.0 && t < b.1)) {
                        best = Some((d, t));
                    }
                }
                part = regions[part as usize].next;
            }
            let Some((_, t)) = best else { continue };
            let into = &mut regions[t as usize];
            for c in 0..3 {
                into.mean[c] = ((into.mean[c] as f64 * into.size + own.mean[c] as f64 * own.size)
                    / (into.size + own.size)) as f32;
            }
            into.size += own.size;
            let end = std::mem::replace(&mut into.tail, own.tail);
            regions[end as usize].next = r;
            regions[ru].size = 0.0;
            regions[ru].parent = t;
            merged_any = true;
        }
        if !merged_any {
            break;
        }
    }
    let mut parent: Vec<u32> = regions.iter().map(|r| r.parent).collect();
    seg.merged(&mut parent, src, workers)
}

/// Merges the most similar neighbours while they are closer than
/// `dist_thresh` and more than `max_regions` are left (ties: the
/// smallest pair).
pub fn agglomerative(
    mut seg: Segmentation,
    src: &[Rgb],
    dist_thresh: f64,
    max_regions: usize,
    workers: usize,
) -> Segmentation {
    /// Orders by distance, then by the pair.
    #[derive(PartialEq)]
    struct Pair(f64, u32, u32, u32, u32);
    impl Eq for Pair {}
    impl PartialOrd for Pair {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Pair {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            self.0
                .total_cmp(&o.0)
                .then((self.1, self.2).cmp(&(o.1, o.2)))
        }
    }
    let limit = dist_thresh * dist_thresh;
    let (first, flat) = seg.neighbours(workers);
    let mut near: Vec<Vec<u32>> = first
        .windows(2)
        .map(|f| flat[f[0] as usize..f[1] as usize].to_vec())
        .collect();
    let mut parent: Vec<u32> = (0..seg.n as u32).collect();
    // A pair is out of date once one of its regions has changed.
    let mut version = vec![0u32; seg.n];
    let mut heap = BinaryHeap::new();
    for (a, ns) in near.iter_mut().enumerate() {
        ns.sort_unstable();
        ns.dedup();
        for &b in ns.iter().filter(|&&b| b > a as u32) {
            let d = dist2(seg.means[a], seg.means[b as usize]);
            if d < limit {
                heap.push(Reverse(Pair(d, a as u32, b, 0, 0)));
            }
        }
    }
    let mut alive = seg.n;
    while alive > max_regions {
        let Some(Reverse(Pair(_, a, b, va, vb))) = heap.pop() else {
            break;
        };
        if version[a as usize] != va || version[b as usize] != vb {
            continue;
        }
        let (big, small) = if seg.sizes[a as usize] >= seg.sizes[b as usize] {
            (a, b)
        } else {
            (b, a)
        };
        seg.absorb(small as usize, big as usize);
        parent[small as usize] = big;
        version[small as usize] += 1;
        version[big as usize] += 1;
        alive -= 1;
        let mut ns = std::mem::take(&mut near[big as usize]);
        ns.append(&mut near[small as usize]);
        for o in ns.iter_mut() {
            *o = find(&mut parent, *o);
        }
        ns.sort_unstable();
        ns.dedup();
        ns.retain(|&o| o != big);
        for &o in &ns {
            let d = dist2(seg.means[big as usize], seg.means[o as usize]);
            if d < limit {
                let (a, b) = (big.min(o), big.max(o));
                heap.push(Reverse(Pair(
                    d,
                    a,
                    b,
                    version[a as usize],
                    version[b as usize],
                )));
            }
        }
        near[big as usize] = ns;
    }
    seg.merged(&mut parent, src, workers)
}

// ---------------------------------------------------------------------------
// Distance transform and skeleton of one region

/// Exact squared Euclidean distance to the nearest `false`
/// pixel (Meijster et al. 2000).
pub fn edt_squared(mask: &[bool], w: usize, h: usize, workers: usize) -> Vec<i32> {
    const INF: i32 = 1 << 28;
    // Phase 1: distance to the nearest `false` in the column. The rows
    // of a block of columns are swept together.
    let mut g = vec![INF; w * h];
    let mut prev = vec![INF; w];
    let sweep = |prev: &mut [i32], row: &mut [i32], mask: &[bool]| {
        with_avx2(|| {
            for ((d, g), &m) in prev.iter_mut().zip(row).zip(mask) {
                *d = if m { (*d + 1).min(INF) } else { 0 };
                *g = (*g).min(*d);
            }
        })
    };
    for y in 0..h {
        sweep(
            &mut prev,
            &mut g[y * w..(y + 1) * w],
            &mask[y * w..(y + 1) * w],
        );
    }
    prev.fill(INF);
    for y in (0..h).rev() {
        sweep(
            &mut prev,
            &mut g[y * w..(y + 1) * w],
            &mask[y * w..(y + 1) * w],
        );
    }
    // Phase 2: per row, the lower envelope of parabolas.
    let mut out = vec![0i32; w * h];
    par_rows(&mut out, w, 16, workers, |y0, chunk| {
        let mut s: Vec<usize> = Vec::with_capacity(w);
        let mut t: Vec<i32> = Vec::with_capacity(w);
        for (dy, out) in chunk.chunks_mut(w).enumerate() {
            s.clear();
            t.clear();
            let row = &g[(y0 + dy) * w..(y0 + dy + 1) * w];
            for x in 0..w {
                let gx = row[x];
                if gx >= INF {
                    continue;
                }
                loop {
                    if let Some(&sx) = s.last() {
                        let gs = row[sx];
                        // Intersection of parabolas sx and x.
                        let sep = ((x as i32 * x as i32 + gx * gx)
                            - (sx as i32 * sx as i32 + gs * gs))
                            / (2 * (x as i32 - sx as i32));
                        if sep < *t.last().unwrap() {
                            s.pop();
                            t.pop();
                            continue;
                        }
                        s.push(x);
                        t.push(sep + 1);
                    } else {
                        s.push(x);
                        t.push(i32::MIN / 2);
                    }
                    break;
                }
            }
            if s.is_empty() {
                // No `false` in any column of this row.
                for (o, g) in out.iter_mut().zip(row) {
                    *o = (*g).min(INF).saturating_mul((*g).min(INF));
                }
                continue;
            }
            let mut k = s.len() - 1;
            for x in (0..w).rev() {
                while k > 0 && t[k] > x as i32 {
                    k -= 1;
                }
                let dx = x as i32 - s[k] as i32;
                let gs = row[s[k]];
                out[x] = dx * dx + gs * gs;
            }
        }
    });
    out
}

/// A bitmap with an empty frame around it, so that every pixel has
/// eight neighbours.
struct Framed {
    w: usize,
    px: Vec<u8>,
}

impl Framed {
    fn new(src: &[bool], w: usize, h: usize) -> (Self, Vec<u32>) {
        let fw = w + 2;
        let mut px = vec![0u8; fw * (h + 2)];
        let mut set = Vec::new();
        for y in 0..h {
            // Few pixels are set: look at many together first.
            for (k, some) in src[y * w..(y + 1) * w].chunks(64).enumerate() {
                if !some.iter().fold(false, |any, &p| any | p) {
                    continue;
                }
                for (x, _) in some.iter().enumerate().filter(|p| *p.1) {
                    let i = (y + 1) * fw + k * 64 + x + 1;
                    px[i] = 1;
                    set.push(i as u32);
                }
            }
        }
        (Self { w: fw, px }, set)
    }
}

/// Zhang-Suen thinning (at most 200 iterations).
pub fn thin(binary: &[bool], w: usize, h: usize, workers: usize) -> Vec<bool> {
    let (mut img, mut set) = Framed::new(binary, w, h);
    let fw = img.w;
    for _ in 0..200 {
        let mut changed = false;
        for step in 0..2 {
            let goes = |i: u32| {
                let i = i as usize;
                // P2..P9 clockwise from north.
                let p = [
                    i - fw,
                    i - fw + 1,
                    i + 1,
                    i + fw + 1,
                    i + fw,
                    i + fw - 1,
                    i - 1,
                    i - fw - 1,
                ]
                .map(|j| img.px[j]);
                let a = (0..8).filter(|&k| p[k] == 0 && p[(k + 1) % 8] == 1).count();
                let b: u32 = p.iter().map(|&v| v as u32).sum();
                let cond = if step == 0 {
                    (p[0] * p[2] * p[4] == 0) && (p[2] * p[4] * p[6] == 0)
                } else {
                    (p[0] * p[2] * p[6] == 0) && (p[0] * p[4] * p[6] == 0)
                };
                (2..=6).contains(&b) && a == 1 && cond
            };
            const PIECE: usize = 4096;
            let workers = if set.len() < 2 * PIECE { 1 } else { workers };
            let delete = par_map(set.len().div_ceil(PIECE), workers, |k| {
                set[k * PIECE..]
                    .iter()
                    .take(PIECE)
                    .copied()
                    .filter(|&i| goes(i))
                    .collect::<Vec<u32>>()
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
    let mut out = vec![false; w * h];
    for i in set {
        let i = i as usize;
        out[(i / fw - 1) * w + i % fw - 1] = true;
    }
    out
}

/// Ordered pixel chains of a skeleton (x, y): start at the
/// remaining pixel with the fewest neighbours (ties:
/// topmost, leftmost), walk preferring to keep direction.
pub fn skeleton_paths(skel: &[bool], w: usize, h: usize) -> Vec<Vec<(f64, f64)>> {
    let (mut img, set) = Framed::new(skel, w, h);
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
            .filter(|o| img.px[(i + o.0 * fw + o.1) as usize] == 1)
            .count() as u32
    };
    // Degrees only fall: a pixel is queued again when its degree does,
    // and an entry counts if it is still the pixel's degree.
    let mut queue: BinaryHeap<Reverse<(u32, u32)>> = set
        .iter()
        .map(|&i| Reverse((degree(&img, i as i32), i)))
        .collect();
    let mut paths = Vec::new();
    while let Some(Reverse((d, i))) = queue.pop() {
        if img.px[i as usize] == 0 || degree(&img, i as i32) != d {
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
                queue.push(Reverse((degree(&img, q), q as u32)));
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
