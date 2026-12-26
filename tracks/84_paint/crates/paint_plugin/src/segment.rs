//! Flat-colour segmentation for Artistic Vision and Composition.
//!
//! Regions are kept as horizontal runs of pixels, of which there are far
//! fewer than pixels. Region numbers, merge order and every sum follow
//! the prototype's (numpy's) order, whatever the number of workers.

use super::blur::blurred;
use super::frame::sums;
use super::{gauss_rgb, gaussian_kernel, Rgb};
use ae_plugin_kit::parallel::{for_each_row_chunk, par_map};
use ae_plugin_kit::simd::with_avx2;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering};

/// Pixels `start..end` of the image, all in one row and one region.
#[derive(Clone, Copy)]
pub struct Run {
    pub start: u32,
    pub end: u32,
    pub label: u32,
}

/// The rectangle around a region, and the sums over its pixels.
#[derive(Clone, Copy)]
pub struct Area {
    /// First and last column and row.
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
    pub size: f64,
    /// Sums of the columns and of the rows.
    pub x: f64,
    pub y: f64,
}

impl Area {
    pub const EMPTY: Self = Self {
        x0: usize::MAX,
        x1: 0,
        y0: usize::MAX,
        y1: 0,
        size: 0.0,
        x: 0.0,
        y: 0.0,
    };

    /// Adds a run of a `w`-wide picture. All sums are exact.
    pub fn add(&mut self, r: &Run, w: usize) {
        let (a, y) = (r.start as usize % w, r.start as usize / w);
        let n = (r.end - r.start) as usize;
        self.x0 = self.x0.min(a);
        self.x1 = self.x1.max(a + n - 1);
        self.y0 = self.y0.min(y);
        self.y1 = self.y1.max(y);
        self.size += n as f64;
        self.x += (n * (2 * a + n - 1) / 2) as f64;
        self.y += (n * y) as f64;
    }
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
    /// Of the colours, and whether their order does not matter.
    sums: Vec<[f64; 3]>,
    whole: bool,
}

/// Rows of runs under new labels; runs that now belong together become one.
/// Returns also the first run of each row.
fn join<'a>(rows: impl Iterator<Item = &'a [Run]>, ids: &[u32]) -> (Vec<Run>, Vec<u32>) {
    let (mut runs, mut starts): (Vec<Run>, Vec<u32>) = Default::default();
    for row in rows {
        starts.push(runs.len() as u32);
        let mut open: Option<Run> = None;
        for r in row {
            let label = ids[r.label as usize];
            match &mut open {
                Some(o) if o.label == label => o.end = r.end,
                _ => runs.extend(open.replace(Run { label, ..*r })),
            }
        }
        runs.extend(open);
    }
    (runs, starts)
}

/// The parts of [`join`] one after the other.
fn glue(parts: Vec<(Vec<Run>, Vec<u32>)>) -> (Vec<Run>, Vec<u32>) {
    let mut runs = Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum());
    let mut rows = Vec::with_capacity(parts.iter().map(|p| p.1.len()).sum::<usize>() + 1);
    for (part, starts) in parts {
        let base = runs.len() as u32;
        rows.extend(starts.iter().map(|s| base + s));
        runs.extend(part);
    }
    rows.push(runs.len() as u32);
    (runs, rows)
}

/// Up to so many colours that [`sums`] calls whole add up exactly.
const EXACT: u32 = 1 << 22;

/// Adds the colours of a run.
#[inline(always)]
fn add(sum: &mut [f64; 3], run: &Run, src: &[Rgb]) {
    for p in &src[run.start as usize..run.end as usize] {
        for (s, v) in sum.iter_mut().zip(p) {
            *s += *v as f64;
        }
    }
}

fn mean(sum: [f64; 3], size: f64) -> Rgb {
    sum.map(|s| (s / size.max(1.0)) as f32)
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

    /// The runs, and the first one of each row (and the end).
    pub fn runs(&self) -> (&[Run], &[u32]) {
        (&self.runs, &self.rows)
    }

    /// Where the regions are.
    pub fn areas(&self, w: usize) -> Vec<Area> {
        let mut out = vec![Area::EMPTY; self.n];
        for r in &self.runs {
            out[r.label as usize].add(r, w);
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
        let row = |y: usize| &self.runs[self.rows[y] as usize..self.rows[y + 1] as usize];
        let parts = par_map(h.div_ceil(per), workers, |t| {
            join((t * per..((t + 1) * per).min(h)).map(row), &ids)
        });
        let (runs, rows) = glue(parts);
        let (mut sizes, mut sums) = (vec![0.0; n as usize], vec![[0.0f64; 3]; n as usize]);
        for (i, &id) in ids.iter().enumerate() {
            sizes[id as usize] += self.sizes[i];
        }
        if self.whole && sizes.iter().all(|&s| s <= EXACT as f64) {
            for (sum, &id) in self.sums.iter().zip(&ids) {
                for (a, b) in sums[id as usize].iter_mut().zip(sum) {
                    *a += b;
                }
            }
        } else {
            for r in &runs {
                add(&mut sums[r.label as usize], r, src);
            }
        }
        let means = sums.iter().zip(&sizes).map(|(s, n)| mean(*s, *n)).collect();
        Self {
            n: n as usize,
            runs,
            rows,
            sizes,
            means,
            sums,
            whole: self.whole,
        }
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

/// The quantised colours, one number per pixel that sorts like (r, g, b).
fn colour_keys(src: &[Rgb], w: usize, h: usize, step: f32, blur: f32, workers: usize) -> Vec<u32> {
    let odd = AtomicBool::new(false);
    // SAFETY: numbers, all written.
    let keys = unsafe {
        blurred::<3, u32>(
            (w, h),
            &gaussian_kernel(blur),
            workers,
            |y, x, out| {
                out.copy_from_slice(src[y * w + x..][..out.len() / 3].as_flattened());
            },
            |_, _, sums, out| {
                if !with_avx2(|| quantise(sums, step, out)) {
                    odd.store(true, Ordering::Relaxed);
                }
            },
        )
    };
    if !odd.into_inner() {
        return keys;
    }
    // More than 32 steps or negative ones: number the colours there are.
    let blurred = gauss_rgb(src, w, h, blur, workers);
    let wide: Vec<i64> = blurred
        .iter()
        .map(|p| {
            let q = p.map(|v| (v / step).round_ties_even() as i64);
            (q[0].wrapping_mul(512).wrapping_add(q[1]))
                .wrapping_mul(512)
                .wrapping_add(q[2])
        })
        .collect();
    let mut all = wide.clone();
    all.sort_unstable();
    all.dedup();
    wide.iter()
        .map(|k| all.partition_point(|a| a < k) as u32)
        .collect()
}

/// Steps of up to 32 per channel; false if there are others.
#[inline(always)]
fn quantise(colours: &[f32], step: f32, out: &mut [u32]) -> bool {
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    let mut fits = true;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        done = out.len() / 8 * 8;
        assert!(colours.len() >= 3 * done);
        // SAFETY: AVX2 is present, the lengths were checked.
        fits = unsafe { avx2::quantise(colours.as_ptr(), step, out.as_mut_ptr(), done) };
    }
    for (o, p) in out.iter_mut().zip(colours.chunks_exact(3)).skip(done) {
        let mut key = 0;
        for v in p {
            let q = (v / step).round_ties_even();
            fits &= (0.0..32.0).contains(&q);
            key = key << 5 | (q as i32 as u32 & 31);
        }
        *o = key;
    }
    fits
}

/// Some rows cut into runs of one colour, and the 8-connected parts of a
/// colour in these rows, numbered by their first pixel.
struct Chunk {
    /// Labelled with the numbers of the parts.
    runs: Vec<Run>,
    /// First run of each row (and the end).
    rows: Vec<u32>,
    parts: Vec<Part>,
    /// Whether all source numbers can be added in any order: see [`sums`].
    whole: bool,
}

#[derive(Clone, Copy)]
struct Part {
    key: u32,
    size: u32,
    sum: [f64; 3],
}

impl Chunk {
    fn row(&self, y: usize) -> &[Run] {
        &self.runs[self.rows[y] as usize..self.rows[y + 1] as usize]
    }

    /// The rows `ys` of the picture.
    fn new(src: &[Rgb], keys: &[u32], w: usize, ys: std::ops::Range<usize>) -> Self {
        let mut runs: Vec<Run> = Vec::with_capacity(ys.len() * w / 2 + 1);
        let mut rows = vec![0u32];
        let mut parent: Vec<u32> = Vec::with_capacity(runs.capacity());
        let mut whole = true;
        for y in ys.clone() {
            whole &= sums(&src[y * w..][..w]).1;
            let key = |r: &Run| keys[r.start as usize];
            let from = runs.len();
            with_avx2(|| cut(&keys[y * w..][..w], y * w, &mut runs));
            parent.extend(from as u32..runs.len() as u32);
            if y > ys.start {
                let above = rows[rows.len() - 2] as usize..from;
                touching(&runs, above, from..runs.len(), w as u32, 1, |i, j| {
                    if key(&runs[i]) == key(&runs[j]) {
                        unite(&mut parent, i as u32, j as u32);
                    }
                });
            }
            rows.push(runs.len() as u32);
        }
        // A part's first run is its root, and comes before the others.
        let mut parts: Vec<Part> = Vec::new();
        for i in 0..runs.len() {
            let root = find(&mut parent, i as u32) as usize;
            let run = runs[i];
            let label = if root == i {
                parts.push(Part {
                    key: keys[run.start as usize],
                    size: 0,
                    sum: [0.0; 3],
                });
                parts.len() as u32 - 1
            } else {
                runs[root].label
            };
            runs[i].label = label;
            let part = &mut parts[label as usize];
            part.size += run.end - run.start;
            add(&mut part.sum, &run, src);
        }
        Self {
            runs,
            rows,
            parts,
            whole,
        }
    }

    /// The neighbours (4-connected) of every part once each: where its list
    /// starts, and all lists, each closed by [`END`]. The parts of this chunk
    /// are numbered from `bases[1]` on, those of the ones above and below
    /// from the other two.
    fn neighbours(
        &self,
        above: Option<&Chunk>,
        below: Option<&Chunk>,
        bases: [u32; 3],
        w: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(4 * self.runs.len());
        let height = self.rows.len() - 1;
        for y in 0..height {
            for r in self.row(y).windows(2) {
                let (a, b) = (r[0].label, r[1].label);
                pairs.push((a, bases[1] + b));
                pairs.push((b, bases[1] + a));
            }
            if y + 1 < height {
                let mut last = (u32::MAX, u32::MAX);
                facing(self.row(y), self.row(y + 1), w as u32, |a, b| {
                    if a != b && (a, b) != last {
                        last = (a, b);
                        pairs.push((a, bases[1] + b));
                        pairs.push((b, bases[1] + a));
                    }
                });
            }
        }
        if let Some(o) = above {
            facing(o.row(o.rows.len() - 2), self.row(0), w as u32, |a, b| {
                pairs.push((b, bases[0] + a))
            });
        }
        if let Some(o) = below {
            facing(self.row(height - 1), o.row(0), w as u32, |a, b| {
                pairs.push((a, bases[2] + b))
            });
        }
        let (first, mut flat) = gather(self.parts.len(), &pairs);
        let mut starts = Vec::with_capacity(self.parts.len());
        let mut lists = Vec::with_capacity(flat.len() + self.parts.len());
        for f in first.windows(2) {
            let list = &mut flat[f[0] as usize..f[1] as usize];
            let start = lists.len();
            starts.push(start as u32);
            if list.len() > 24 {
                list.sort_unstable();
                let new = |k: usize| k == 0 || list[k] != list[k - 1];
                lists.extend((0..list.len()).filter(|&k| new(k)).map(|k| list[k]));
            } else {
                for &o in list.iter() {
                    if !lists[start..].contains(&o) {
                        lists.push(o);
                    }
                }
            }
            lists.push(END);
        }
        (starts, lists)
    }
}

/// `flat[first[a]..first[a + 1]]`: the second numbers of the pairs (a, _).
fn gather(n: usize, pairs: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let mut first = vec![0u32; n + 1];
    for p in pairs {
        first[p.0 as usize] += 1;
    }
    let mut sum = 0;
    for f in first.iter_mut() {
        sum += *f;
        *f = sum;
    }
    let mut flat = vec![0u32; sum as usize];
    for &(a, b) in pairs {
        first[a as usize] -= 1;
        flat[first[a as usize] as usize] = b;
    }
    (first, flat)
}

/// Calls `f(label, label)` for the runs of a row and of the next one that
/// share an edge.
fn facing(upper: &[Run], lower: &[Run], w: u32, mut f: impl FnMut(u32, u32)) {
    let (mut i, mut j) = (0, 0);
    while i < upper.len() && j < lower.len() {
        f(upper[i].label, lower[j].label);
        let (a, b) = (upper[i].end + w, lower[j].end);
        i += (a <= b) as usize;
        j += (b <= a) as usize;
    }
}

/// Appends the runs of equal keys in a row that starts at pixel `at`.
#[inline(always)]
fn cut(keys: &[u32], at: usize, runs: &mut Vec<Run>) {
    let w = keys.len();
    let mut start = at as u32;
    let mut end_at = |x: usize| {
        let end = (at + x) as u32;
        runs.push(Run {
            start,
            end,
            label: 0,
        });
        start = end;
    };
    let mut x = 1;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        while x + 32 <= w {
            // SAFETY: AVX2 is present; x - 1 .. x + 32 is in the row.
            let mut ends = unsafe { avx2::changes(keys.as_ptr().add(x)) };
            while ends != 0 {
                end_at(x + ends.trailing_zeros() as usize);
                ends &= ends - 1;
            }
            x += 32;
        }
    }
    while x < w {
        if keys[x] != keys[x - 1] {
            end_at(x);
        }
        x += 1;
    }
    end_at(w);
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

/// Everything about a region side by side: the merging jumps around. The
/// neighbours of a merged region are the lists of its parts: a chain through
/// `next`.
#[derive(Clone, Copy)]
struct Region {
    mean: Rgb,
    /// 0 once it is part of another one.
    size: u32,
    /// The end of the chain, or the region that this one is part of.
    link: u32,
    next: u32,
    key: u32,
    /// Its own list of neighbours.
    list: u32,
}

/// The end of a chain, or of a list.
const END: u32 = u32::MAX;

/// The regions before anything is merged by size.
struct Regions {
    chunks: Vec<Chunk>,
    /// Number of each chunk's first part.
    bases: Vec<u32>,
    all: Vec<Region>,
    sums: Vec<[f64; 3]>,
    /// All lists of neighbours, each closed by [`END`].
    lists: Vec<u32>,
    /// Whether sums do not depend on their order.
    whole: bool,
}

/// The region that `i` is part of now.
#[inline(always)]
fn root(regions: &mut [Region], mut i: u32) -> u32 {
    while regions[i as usize].size == 0 {
        let up = regions[i as usize].link;
        let above = &regions[up as usize];
        if above.size == 0 {
            regions[i as usize].link = above.link;
        }
        i = up;
    }
    i
}

/// Region `r` becomes part of `t`.
#[inline(always)]
fn absorb(regions: &mut [Region], r: u32, t: u32) {
    let own = regions[r as usize];
    let into = &mut regions[t as usize];
    into.size += own.size;
    let end = std::mem::replace(&mut into.link, own.link);
    regions[end as usize].next = r;
    regions[r as usize].size = 0;
    regions[r as usize].link = t;
}

impl Regions {
    fn new(src: &[Rgb], keys: &[u32], w: usize, h: usize, workers: usize) -> Self {
        // Some more than workers; what they are does not show in the result.
        let per = h.div_ceil(4 * workers.max(1)).max(16);
        let chunks = par_map(h.div_ceil(per), workers, |c| {
            Chunk::new(src, keys, w, c * per..((c + 1) * per).min(h))
        });
        let mut bases = vec![0u32];
        for c in &chunks {
            bases.push(bases[bases.len() - 1] + c.parts.len() as u32);
        }
        let lists = par_map(chunks.len(), workers, |c| {
            let above = c.checked_sub(1).map(|c| &chunks[c]);
            let around = [c.saturating_sub(1), c, c + 1].map(|c| bases[c]);
            chunks[c].neighbours(above, chunks.get(c + 1), around, w)
        });
        let n = bases[chunks.len()] as usize;
        let (mut all, mut sums) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut flat = Vec::with_capacity(lists.iter().map(|l| l.1.len()).sum());
        for (c, (starts, list)) in chunks.iter().zip(&lists) {
            let base = flat.len() as u32;
            flat.extend_from_slice(list);
            for (p, start) in c.parts.iter().zip(starts) {
                all.push(Region {
                    mean: mean(p.sum, p.size as f64),
                    size: p.size,
                    link: all.len() as u32,
                    next: END,
                    key: p.key,
                    list: base + start,
                });
                sums.push(p.sum);
            }
        }
        // Parts of one region that are in several chunks.
        let mut grown = Vec::new();
        for (c, two) in chunks.windows(2).enumerate() {
            let (a, b) = (&two[0], &two[1]);
            let (upper, lower) = (a.row(a.rows.len() - 2), b.row(0));
            let seam: Vec<Run> = upper.iter().chain(lower).copied().collect();
            let k = upper.len();
            touching(&seam, 0..k, k..seam.len(), w as u32, 1, |i, j| {
                let x = root(&mut all, bases[c] + seam[i].label);
                let y = root(&mut all, bases[c + 1] + seam[j].label);
                if x != y && all[x as usize].key == all[y as usize].key {
                    let (x, y) = (x.min(y), x.max(y));
                    absorb(&mut all, y, x);
                    let sum = std::mem::take(&mut sums[y as usize]);
                    for (a, b) in sums[x as usize].iter_mut().zip(sum) {
                        *a += b;
                    }
                    grown.push(x);
                }
            });
        }
        let whole = chunks.iter().all(|c| c.whole);
        let mut out = Self {
            chunks,
            bases,
            all,
            sums,
            lists: flat,
            whole,
        };
        if out.in_order(src) {
            for (r, s) in out.all.iter_mut().zip(&out.sums) {
                r.mean = mean(*s, r.size as f64);
            }
        } else {
            for r in grown {
                let r = r as usize;
                out.all[r].mean = mean(out.sums[r], out.all[r].size as f64);
            }
        }
        out
    }

    /// Adds all colours up again, pixel by pixel, if that makes a difference.
    fn in_order(&mut self, src: &[Rgb]) -> bool {
        if self.whole && self.all.iter().all(|r| r.size <= EXACT) {
            return false;
        }
        self.sums.fill([0.0; 3]);
        for (c, &base) in self.chunks.iter().zip(&self.bases) {
            for run in &c.runs {
                let r = root(&mut self.all, base + run.label) as usize;
                add(&mut self.sums[r], run, src);
            }
        }
        true
    }

    /// The regions there are, by colour and then by their first pixel.
    fn sorted(&self) -> Vec<u32> {
        let real = || (0..self.all.len() as u32).filter(|&i| self.all[i as usize].size > 0);
        let top = self.all.iter().map(|r| r.key as usize).max().unwrap_or(0);
        let mut at = vec![0u32; top + 2];
        for i in real() {
            at[self.all[i as usize].key as usize + 1] += 1;
        }
        for k in 0..=top {
            at[k + 1] += at[k];
        }
        let mut out = vec![0u32; at[top + 1] as usize];
        for i in real() {
            let at = &mut at[self.all[i as usize].key as usize];
            out[*at as usize] = i;
            *at += 1;
        }
        out
    }

    /// Regions below `min_size` merge into the most similar neighbour
    /// (ties: the first by colour and position), in rounds.
    fn merge(&mut self, order: &[u32], min_size: f64) {
        let (regions, lists) = (&mut self.all[..], &mut self.lists);
        // Who has seen a region last, and what it has seen.
        let mut seen = vec![END; regions.len()];
        let mut near: Vec<u32> = Vec::new();
        let mut small = order.to_vec();
        // Merge rounds (the prototype caps at 40).
        for _ in 0..40 {
            small.retain(|&r| {
                let size = regions[r as usize].size;
                size > 0 && (size as f64) < min_size
            });
            if small.is_empty() {
                break;
            }
            let mut merged_any = false;
            for (k, &r) in small.iter().enumerate() {
                // The next regions and their neighbours are all over memory:
                // have them on their way before they are needed.
                if let Some(&next) = small.get(k + 24) {
                    fetch(regions, next);
                }
                if let Some(&next) = small.get(k + 16) {
                    fetch(lists, regions[next as usize].list);
                }
                if let Some(&next) = small.get(k + 8) {
                    let list = &lists[regions[next as usize].list as usize..];
                    for &o in list.iter().take(8).take_while(|&&o| o != END) {
                        fetch(regions, o);
                        fetch(&seen, o);
                    }
                }
                let own = regions[r as usize];
                if own.size == 0 || own.size as f64 >= min_size {
                    continue;
                }
                seen[r as usize] = r;
                near.clear();
                let mut best: Option<(f64, u32, u32)> = None;
                let mut part = r;
                while part != END {
                    let mut at = regions[part as usize].list as usize;
                    while lists[at] != END {
                        let t = root(regions, lists[at]);
                        at += 1;
                        if std::mem::replace(&mut seen[t as usize], r) == r {
                            continue;
                        }
                        near.push(t);
                        let to = &regions[t as usize];
                        let d = dist2(own.mean, to.mean);
                        if best.is_none_or(|b| d < b.0 || (d == b.0 && (to.key, t) < (b.1, b.2))) {
                            best = Some((d, to.key, t));
                        }
                    }
                    part = regions[part as usize].next;
                }
                let Some((_, _, t)) = best else { continue };
                if own.next != END {
                    // One short list instead of the whole chain.
                    regions[r as usize].list = lists.len() as u32;
                    regions[r as usize].next = END;
                    regions[r as usize].link = r;
                    lists.extend(near.iter().filter(|&&o| o != t));
                    lists.push(END);
                }
                let into = &mut regions[t as usize];
                let (a, b) = (into.size as f64, own.size as f64);
                for c in 0..3 {
                    into.mean[c] =
                        ((into.mean[c] as f64 * a + own.mean[c] as f64 * b) / (a + b)) as f32;
                }
                absorb(regions, r, t);
                merged_any = true;
            }
            if !merged_any {
                break;
            }
        }
    }

    /// The regions that are left; runs that belong together become one.
    fn finish(mut self, order: &[u32], src: &[Rgb], workers: usize) -> Segmentation {
        if !self.in_order(src) {
            for i in 0..self.all.len() {
                if self.all[i].size == 0 {
                    let r = root(&mut self.all, i as u32) as usize;
                    let sum = self.sums[i];
                    for (a, b) in self.sums[r].iter_mut().zip(sum) {
                        *a += b;
                    }
                }
            }
        }
        // The survivors keep their order.
        let left = order.iter().filter(|&&i| self.all[i as usize].size > 0);
        let left: Vec<usize> = left.map(|&i| i as usize).collect();
        let mut ids = vec![0u32; self.all.len()];
        for (n, &i) in left.iter().enumerate() {
            ids[i] = n as u32;
        }
        for i in 0..self.all.len() {
            ids[i] = ids[root(&mut self.all, i as u32) as usize];
        }
        let parts = par_map(self.chunks.len(), workers, |c| {
            let (chunk, ids) = (&self.chunks[c], &ids[self.bases[c] as usize..]);
            join((0..chunk.rows.len() - 1).map(|y| chunk.row(y)), ids)
        });
        let (runs, rows) = glue(parts);
        Segmentation {
            n: left.len(),
            runs,
            rows,
            sizes: left.iter().map(|&i| self.all[i].size as f64).collect(),
            means: left
                .iter()
                .map(|&i| mean(self.sums[i], self.all[i].size as f64))
                .collect(),
            sums: left.iter().map(|&i| self.sums[i]).collect(),
            whole: self.whole,
        }
    }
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
    let keys = colour_keys(src, w, h, step, blur, workers);
    let mut regions = Regions::new(src, &keys, w, h, workers);
    drop(keys);
    let order = regions.sorted();
    regions.merge(&order, min_size);
    regions.finish(&order, src, workers)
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

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::super::frame::avx2::apart;
    use std::arch::x86_64::*;

    /// See [`super::quantise`].
    ///
    /// # Safety
    /// Needs AVX2 and `n` (a multiple of 8) pixels.
    #[target_feature(enable = "avx2")]
    pub unsafe fn quantise(colours: *const f32, step: f32, out: *mut u32, n: usize) -> bool {
        let step = _mm256_set1_ps(step);
        let mut all = _mm256_setzero_si256();
        for i in (0..n).step_by(8) {
            let c = apart([0, 8, 16].map(|k| _mm256_loadu_ps(colours.add(3 * i + k))));
            // To the nearest, ties to even; what is out of range is negative.
            let [r, g, b] = c.map(|v| _mm256_cvtps_epi32(_mm256_div_ps(v, step)));
            all = _mm256_or_si256(all, _mm256_or_si256(r, _mm256_or_si256(g, b)));
            let v = _mm256_or_si256(_mm256_slli_epi32::<10>(r), _mm256_slli_epi32::<5>(g));
            _mm256_storeu_si256(out.add(i).cast(), _mm256_or_si256(v, b));
        }
        _mm256_testz_si256(all, _mm256_set1_epi32(!31)) == 1
    }

    /// A bit for each of 32 keys that differs from the one before it.
    ///
    /// # Safety
    /// Needs AVX2 and the keys -1 ..= 31.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn changes(keys: *const u32) -> u32 {
        let mut bits = 0;
        for k in 0..4 {
            let at = keys.add(8 * k).cast::<__m256i>();
            let same = _mm256_cmpeq_epi32(
                _mm256_loadu_si256(at),
                _mm256_loadu_si256(at.cast::<i32>().sub(1).cast()),
            );
            bits |= (_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u32) << (8 * k);
        }
        !bits
    }
}
