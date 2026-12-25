//! Round and elliptical Kuwahara windows for a whole image, tile by tile.
//!
//! The results have the bits of [`crate::sector::sector_kuwahara`], but
//! - more than half of the eight sector weights of a tap are 0 and add
//!   nothing: a window is stored as one list of taps per sector;
//! - several pixels with the same window are computed at once: neighbours when
//!   the whole tile shares one window, else the tile's pixels sorted by window;
//! - tiles hold what the taps read as f64, with a frame of zeros around the
//!   image, so windows across the border need no tests, only their own sum of
//!   weights.
//!
//! All values must be finite (0 times anything else is not 0).
//!
//! Designed in `blood/effects/05_channel_kuwahara/rounds.blood`.

// The loops index several arrays at once.
#![allow(clippy::needless_range_loop)]

use crate::kuwahara::EPS;
use crate::lane::{powi, run, transpose, Kernel, Lane};
use crate::sector::{Shape, Taps};
use crate::squares::Rows;
use ae_plugin_kit::parallel::par_map;
use std::sync::OnceLock;

/// One filter: which planes to average with which windows, and how a sector's
/// variance follows from its means: `m[square] - m[value]^2 - m[alpha]^2`, at
/// least 0.
pub struct Job<'a> {
    /// The planes wanted, at most three. `value` is the first, or none of them.
    pub means: Vec<usize>,
    pub value: usize,
    pub square: usize,
    /// The window of every bin; `None` keeps the pixel.
    pub shape: &'a (dyn Fn(usize) -> Option<Shape> + Sync),
}

pub struct Rounds<'a, R> {
    pub width: usize,
    pub height: usize,
    /// The part of the image to compute: x, y, width, height.
    pub region: [usize; 4],
    pub rows: &'a R,
    /// The plane of alpha, averaged by every job after its `means`; `None`
    /// when alpha is 1 everywhere, whose mean is exactly 1.
    pub alpha: Option<usize>,
    pub jobs: &'a [Job<'a>],
    /// The window (bin) of every pixel of the region, or bin 0 for all.
    pub bins: Option<&'a [u16]>,
    pub bin_count: usize,
    /// No window reaches further (across, down).
    pub reach: (usize, usize),
    pub sharpness: u32,
    pub workers: usize,
}

/// The nonzero taps of one window, sector by sector, in tap order.
struct Lists {
    /// Sector k's taps are `start[k]..start[k + 1]`.
    start: [usize; 9],
    /// Pixels from the centre in a tile.
    offset: Vec<i32>,
    weight: Vec<f64>,
    /// Sum of each sector's weights.
    totals: [f64; 8],
    /// Largest distance from the centre, across and down.
    reach: (usize, usize),
    /// Smallest and largest `offset`.
    span: (isize, isize),
    step: usize,
}

impl Lists {
    /// Taps that miss a `width` x `height` image from everywhere are left out.
    fn new(shape: &Shape, stride: usize, width: usize, height: usize) -> Self {
        let mut taps = Vec::new();
        shape.for_each_tap(|dx, dy, w| {
            if dx.unsigned_abs() < width && dy.unsigned_abs() < height {
                taps.push((dx, dy, *w));
            }
        });
        let mut lists = Self {
            start: [0; 9],
            offset: Vec::new(),
            weight: Vec::new(),
            totals: [0.0; 8],
            reach: (0, 0),
            span: (0, 0),
            step: shape.step(),
        };
        for k in 0..8 {
            for (dx, dy, w) in &taps {
                if w[k] != 0.0 {
                    let offset = dy * stride as isize + dx;
                    lists.offset.push(offset as i32);
                    lists.weight.push(w[k]);
                    lists.totals[k] += w[k];
                    lists.span.0 = lists.span.0.min(offset);
                    lists.span.1 = lists.span.1.max(offset);
                    lists.reach.0 = lists.reach.0.max(dx.unsigned_abs());
                    lists.reach.1 = lists.reach.1.max(dy.unsigned_abs());
                }
            }
            lists.start[k + 1] = lists.offset.len();
        }
        lists
    }
}

/// How the sums of a group of pixels become its results.
#[derive(Clone, Copy)]
pub(crate) struct Finish<'a> {
    /// Planes: the wanted means, the value if it is none of them, the square,
    /// alpha if `alpha`, 1 inside the image if `border`.
    pub means: usize,
    pub alpha: bool,
    pub border: bool,
    pub totals: &'a [f64; 8],
    pub sharpness: u32,
}

impl Finish<'_> {
    /// Results of four pixels from the sums of `K` planes in 8 sectors: the
    /// wanted means, then alpha.
    #[inline(always)]
    pub fn run<L: Lane, const K: usize>(&self, sums: &[[L; K]; 8]) -> [L; 4] {
        let mut means = *sums;
        let mut vars = [L::splat(0.0); 8];
        let alpha = K - 1 - usize::from(self.border);
        let square = alpha - usize::from(self.alpha);
        let value = square - 1;
        for k in 0..8 {
            let total = if self.border {
                sums[k][K - 1]
            } else {
                L::splat(self.totals[k])
            };
            let used = K - usize::from(self.border);
            for m in &mut means[k][..used] {
                *m = *m / total;
            }
            let m = &means[k];
            let a = if self.alpha {
                m[alpha] * m[alpha]
            } else {
                L::splat(1.0)
            };
            // A window's centre is in every sector, so no total is 0.
            vars[k] = (m[square] - m[value] * m[value] - a).max(L::splat(0.0));
        }
        let least = vars[1..].iter().fold(vars[0], |a, v| a.min(*v)) + L::splat(EPS);
        let mut acc = [L::splat(0.0); 4];
        let mut total = L::splat(0.0);
        for k in 0..8 {
            let w = powi(least / (vars[k] + L::splat(EPS)), self.sharpness);
            total = total + w;
            for c in 0..self.means {
                acc[c] = acc[c] + means[k][c] * w;
            }
            if self.alpha {
                acc[self.means] = acc[self.means] + means[k][alpha] * w;
            }
        }
        acc.map(
            #[inline(always)]
            |v| v / total,
        )
    }
}

/// `4 * M` neighbours with the same window, over `K` planes.
struct Neighbours<'a, const K: usize, const M: usize> {
    lists: &'a Lists,
    planes: [&'a [f64]; K],
    /// The first pixel in the planes.
    at: usize,
    finish: Finish<'a>,
    out: &'a mut [f64],
    stride: usize,
}
impl<const K: usize, const M: usize> Kernel for Neighbours<'_, K, M> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let Self { lists, .. } = self;
        let (low, high) = lists.span;
        assert!(self.at as isize + low >= 0);
        let end = (self.at as isize + high) as usize + 4 * M;
        assert!(self.planes.iter().all(|p| end <= p.len()));
        let kinds = self.finish.means + usize::from(self.finish.alpha);
        assert!(self.out.len() >= (kinds - 1) * self.stride + 4 * M);
        // SAFETY: every tap of every pixel is inside the planes, see above.
        unsafe {
            let planes = self.planes.map(
                #[inline(always)]
                |p| p.as_ptr().add(self.at),
            );
            let mut sums = [[[L::splat(0.0); K]; 8]; M];
            for k in 0..8 {
                let mut acc = [[L::splat(0.0); K]; M];
                for i in lists.start[k]..lists.start[k + 1] {
                    let w = L::splat(*lists.weight.get_unchecked(i));
                    let o = *lists.offset.get_unchecked(i) as isize;
                    for p in 0..K {
                        for m in 0..M {
                            acc[m][p] = acc[m][p] + w * L::load(planes[p].offset(o).add(4 * m));
                        }
                    }
                }
                for m in 0..M {
                    sums[m][k] = acc[m];
                }
            }
            for m in 0..M {
                let r = self.finish.run(&sums[m]);
                for (c, r) in r.iter().enumerate().take(kinds) {
                    r.store(self.out.as_mut_ptr().add(c * self.stride + 4 * m));
                }
            }
        }
    }
}

/// `4 * G` pixels anywhere in the tile with the same window. A pixel's `K`
/// planes lie together, `CELL` apart: whole lanes, then if one or two are left
/// a pair.
struct Scattered<'a, const K: usize, const G: usize> {
    lists: &'a Lists,
    cells: &'a [f64],
    at: [[usize; 4]; G],
    finish: Finish<'a>,
    /// Results of every pixel.
    out: &'a mut [[[f64; 4]; 4]; G],
}

/// Values from one pixel to the next in [`Scattered::cells`].
const fn cell(planes: usize) -> usize {
    match planes {
        0..=2 => 2,
        3..=4 => 4,
        5..=6 => 6,
        _ => 8,
    }
}

impl<const K: usize, const G: usize> Kernel for Scattered<'_, K, G> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let Self { lists, at, .. } = self;
        let size = cell(K);
        let (low, high) = lists.span;
        for at in at.iter().flatten() {
            assert!(*at as isize + low >= 0);
            assert!(((*at as isize + high) as usize + 1) * size <= self.cells.len());
        }
        let (whole, pair) = (size / 4, !size.is_multiple_of(4));
        let zero = L::splat(0.0);
        // SAFETY: every tap of every pixel is inside the cells, see above.
        unsafe {
            let mut sums = [[[zero; K]; 8]; G];
            for k in 0..8 {
                let mut acc = [[[zero; 2]; 4]; G];
                let mut pairs = [[zero; 2]; G];
                let base = self.cells.as_ptr();
                let px = at.map(
                    #[inline(always)]
                    |at| {
                        at.map(
                            #[inline(always)]
                            |at| base.add(at * size),
                        )
                    },
                );
                for i in lists.start[k]..lists.start[k + 1] {
                    let w = L::splat(*lists.weight.get_unchecked(i));
                    let o = *lists.offset.get_unchecked(i) as isize * size as isize;
                    for g in 0..G {
                        for q in 0..whole {
                            for n in 0..4 {
                                let v = L::load(px[g][n].offset(o).add(4 * q));
                                acc[g][n][q] = acc[g][n][q] + w * v;
                            }
                        }
                        if pair {
                            for n in 0..2 {
                                let a = px[g][2 * n].offset(o).add(4 * whole);
                                let b = px[g][2 * n + 1].offset(o).add(4 * whole);
                                pairs[g][n] = pairs[g][n] + w * L::load_pairs(a, b);
                            }
                        }
                    }
                }
                for g in 0..G {
                    for q in 0..whole {
                        let [a, b, c, d] = acc[g];
                        let t = transpose([a[q], b[q], c[q], d[q]]);
                        for (p, v) in sums[g][k][4 * q..].iter_mut().zip(t) {
                            *p = v;
                        }
                    }
                    if pair {
                        // [a0 a1 b0 b1] [c0 c1 d0 d1]
                        let (ab, cd) = pairs[g][0].halves(pairs[g][1]);
                        // [a0 a1 c0 c1] [b0 b1 d0 d1]
                        let (first, second) = ab.unzip(cd);
                        sums[g][k][4 * whole] = first;
                        if 4 * whole + 1 < K {
                            sums[g][k][4 * whole + 1] = second;
                        }
                    }
                }
            }
            for g in 0..G {
                let r = self.finish.run(&sums[g]);
                for (r, o) in r.iter().zip(self.out[g].iter_mut()) {
                    r.store(o.as_mut_ptr());
                }
            }
        }
    }
}

/// A tile: the pixels `x..x + w`, `y..y + h` to compute and what they read.
pub(crate) struct Tile {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Tile {
    /// The planes of the pixels a tile reads, `reach` around it, in rows of
    /// `stride` values, and the length of a plane. Outside the image they are
    /// 0; one more plane is 1 inside it.
    pub fn read<R: Rows>(
        &self,
        rows: &R,
        (w, h): (usize, usize),
        reach: (usize, usize),
        stride: usize,
    ) -> (Vec<f64>, usize) {
        let planes = rows.planes();
        // A line more than the rows so that the planes do not meet in the
        // same sets of the cache.
        let area = (stride * (self.h + 2 * reach.1) + 24).next_multiple_of(4);
        let mut data = vec![0.0f64; (planes + 1) * area];
        let x0 = self.x.saturating_sub(reach.0);
        let x1 = (self.x + self.w + reach.0).min(w);
        for y in self.y.saturating_sub(reach.1)..(self.y + self.h + reach.1).min(h) {
            let at = (y + reach.1 - self.y) * stride + x0 + reach.0 - self.x;
            rows.row(y, x0, x1 - x0, &mut data[at..], area);
            data[planes * area + at..][..x1 - x0].fill(1.0);
        }
        (data, area)
    }
}

impl<R: Rows> Rounds<'_, R> {
    /// Calls `emit(y, x, n, means, stride)` for every piece of a row: `means`
    /// holds, `stride` apart, the rows of each job's `means` and alpha; the
    /// first is NaN for a pixel that is to be kept. Pieces are handed out to
    /// threads in any order.
    pub fn run(&self, emit: impl Fn(usize, usize, usize, &[f64], usize) + Sync) {
        let [rx, ry, rw, rh] = self.region;
        if rw == 0 || rh == 0 {
            return;
        }
        let reach = (
            self.reach.0.min(self.width - 1),
            self.reach.1.min(self.height - 1),
        );
        // Small enough for the cache, larger than what is around it, and with
        // enough pixels per window when they are sorted.
        let side = |reach: usize| match self.bins {
            None => (2 * reach).clamp(64, 256),
            Some(_) => (2 * reach).clamp(128, 256),
        };
        let (tw, th) = (side(reach.0), side(reach.1));
        let stride = tw + 2 * reach.0 + SLACK;
        let windows: Vec<Vec<OnceLock<Option<Lists>>>> = self
            .jobs
            .iter()
            .map(|_| (0..self.bin_count).map(|_| OnceLock::new()).collect())
            .collect();
        let window = |job: usize, bin: usize| {
            windows[job][bin]
                .get_or_init(|| {
                    (self.jobs[job].shape)(bin)
                        .map(|s| Lists::new(&s, stride, self.width, self.height))
                })
                .as_ref()
        };
        let columns = rw.div_ceil(tw);
        par_map(columns * rh.div_ceil(th), self.workers, |i| {
            let (x, y) = (i % columns * tw, i / columns * th);
            let tile = Tile {
                x: rx + x,
                y: ry + y,
                w: tw.min(rw - x),
                h: th.min(rh - y),
            };
            self.tile(&tile, reach, stride, &window, &emit);
        });
    }

    fn tile<'w>(
        &self,
        tile: &Tile,
        reach: (usize, usize),
        stride: usize,
        window: &impl Fn(usize, usize) -> Option<&'w Lists>,
        emit: &impl Fn(usize, usize, usize, &[f64], usize),
    ) {
        let (w, h) = (self.width, self.height);
        let planes = self.rows.planes();
        let (data, area) = tile.read(self.rows, (w, h), reach, stride);
        let plane = |p: usize| &data[p * area..][..area];

        let kinds = |job: &Job| job.means.len() + usize::from(self.alpha.is_some());
        let all: usize = self.jobs.iter().map(kinds).sum();
        let row = tile.w.next_multiple_of(4) + 4 * MOST;
        // Results: rows of `row` values for every kind, for every pixel row.
        let mut out = vec![0.0f64; all * row * tile.h];

        let [rx, ry, rw, _] = self.region;
        let bin = |x: usize, y: usize| match self.bins {
            Some(b) => b[(tile.y + y - ry) * rw + tile.x + x - rx],
            None => 0,
        };
        let first = bin(0, 0);
        let same = self.bins.is_none()
            || (0..tile.h).all(|y| {
                let b = &self.bins.unwrap_or(&[])[(tile.y + y - ry) * rw + tile.x - rx..];
                b[..tile.w].iter().all(|b| *b == first)
            });
        // The pixels by bin, and in a bin by row.
        let mut order = Order::default();
        if !same {
            order = Order::new(self.bin_count, tile.w, tile.h, bin);
        }

        let mut kind = 0;
        for (j, job) in self.jobs.iter().enumerate() {
            let mut used: Vec<usize> = job.means.clone();
            if used.first() != Some(&job.value) {
                used.push(job.value);
            }
            used.push(job.square);
            used.extend(self.alpha);
            let work = Work {
                planes: used,
                one: planes,
                means: job.means.len(),
                alpha: self.alpha.is_some(),
                sharpness: self.sharpness,
                stride,
                centre: reach.1 * stride + reach.0,
                // Pixels whose window is inside the image are `margin.0..` of
                // the tile in from the left, and so on.
                tile,
                size: (w, h),
            };
            let out = &mut out[kind * row..];
            kind += kinds(job);
            if same {
                match window(j, usize::from(first)) {
                    Some(lists) => work.neighbours(lists, &plane, out, row, all),
                    None => {
                        for out in out.chunks_mut(all * row) {
                            out[..row].fill(f64::NAN);
                        }
                    }
                }
            } else {
                work.scattered(&order, |bin| window(j, bin), &plane, out, row, all);
            }
        }
        for (y, out) in out.chunks_exact(all * row).enumerate() {
            emit(tile.y + y, tile.x, tile.w, out, row);
        }
    }
}

/// The pixels (y, x) of a tile sorted by bin.
#[derive(Default)]
struct Order {
    pixels: Vec<(u8, u8)>,
    /// Bin b's pixels end at `ends[b]`, where the next bin's begin.
    ends: Vec<u32>,
}

impl Order {
    fn new(bins: usize, w: usize, h: usize, bin: impl Fn(usize, usize) -> u16) -> Self {
        let each = |f: &mut dyn FnMut(usize, u8, u8)| {
            for y in 0..h {
                for x in 0..w {
                    f(usize::from(bin(x, y)), y as u8, x as u8);
                }
            }
        };
        let mut ends = vec![0u32; bins + 1];
        each(&mut |b, _, _| ends[b + 1] += 1);
        for b in 0..bins {
            ends[b + 1] += ends[b];
        }
        let mut pixels = vec![(0, 0); w * h];
        // Counts up from where the bin begins to where it ends.
        each(&mut |b, y, x| {
            pixels[ends[b] as usize] = (y, x);
            ends[b] += 1;
        });
        Self { pixels, ends }
    }

    /// Bins that have pixels, and those.
    fn bins(&self) -> impl Iterator<Item = (usize, &[(u8, u8)])> {
        let mut begin = 0;
        self.ends.iter().enumerate().filter_map(move |(b, &end)| {
            let pixels = &self.pixels[begin..end as usize];
            begin = end as usize;
            (!pixels.is_empty()).then_some((b, pixels))
        })
    }
}

/// Planes to cells (see [`Scattered`]).
struct Interleave<'a> {
    planes: &'a [&'a [f64]],
    /// Values per pixel.
    size: usize,
    out: &'a mut [f64],
}
impl Kernel for Interleave<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let Self { size, .. } = self;
        let n = self.planes[0].len();
        assert!(n.is_multiple_of(4) && self.out.len() >= n * size);
        for (g, planes) in self.planes.chunks(4).enumerate() {
            let get = |p: usize| *planes.get(p).unwrap_or(&planes[0]);
            let p = [get(0), get(1), get(2), get(3)];
            assert!(p.iter().all(|p| p.len() == n));
            let pair = size - 4 * g < 4;
            for i in (0..n).step_by(4) {
                // SAFETY: four values of every plane, and `size` of `out` for
                // each of four pixels, are inside.
                unsafe {
                    let out = self.out.as_mut_ptr().add(i * size + 4 * g);
                    let at = |p: &[f64]| L::load(p.as_ptr().add(i));
                    if size == 2 {
                        let (even, odd) = at(p[0]).unzip(at(p[1]));
                        let (first, second) = even.halves(odd);
                        first.store(out);
                        second.store(out.add(4));
                        continue;
                    }
                    let cells = transpose([at(p[0]), at(p[1]), at(p[2]), at(p[3])]);
                    for (n, c) in cells.iter().enumerate() {
                        if pair {
                            let mut v = [0.0; 4];
                            c.store(v.as_mut_ptr());
                            *out.add(n * size) = v[0];
                            *out.add(n * size + 1) = v[1];
                        } else {
                            c.store(out.add(n * size));
                        }
                    }
                }
            }
        }
    }
}

/// Values after the last one a row is read, for whole lanes.
const SLACK: usize = 4 * MOST;
/// Most lanes of neighbours at once.
const MOST: usize = 4;

/// One job on one tile.
struct Work<'a> {
    /// Planes of the job as [`Finish`] wants them.
    planes: Vec<usize>,
    /// The plane that is 1 inside the image.
    one: usize,
    means: usize,
    alpha: bool,
    sharpness: u32,
    stride: usize,
    /// The tile's first pixel in the planes.
    centre: usize,
    tile: &'a Tile,
    size: (usize, usize),
}

impl Work<'_> {
    fn finish<'l>(&self, lists: &'l Lists, border: bool) -> Finish<'l> {
        Finish {
            means: self.means,
            alpha: self.alpha,
            border,
            totals: &lists.totals,
            sharpness: self.sharpness,
        }
    }

    /// The columns and rows of the tile whose window is inside the image.
    fn inside(&self, lists: &Lists) -> [std::ops::Range<usize>; 2] {
        let range = |from: usize, n: usize, reach: usize, size: usize| {
            let a = reach.saturating_sub(from).min(n);
            a..size.saturating_sub(reach).saturating_sub(from).clamp(a, n)
        };
        let Tile { x, y, w, h } = *self.tile;
        [
            range(x, w, lists.reach.0, self.size.0),
            range(y, h, lists.reach.1, self.size.1),
        ]
    }

    fn neighbours<'p>(
        &self,
        lists: &Lists,
        plane: &impl Fn(usize) -> &'p [f64],
        out: &mut [f64],
        row: usize,
        all: usize,
    ) {
        let [columns, rows] = self.inside(lists);
        // Rows a step apart read the same rows of the tile.
        for phase in 0..lists.step {
            for y in (phase..self.tile.h).step_by(lists.step) {
                let out = &mut out[y * all * row..];
                let line = self.centre + y * self.stride;
                let ranges = if rows.contains(&y) {
                    [
                        (0..columns.start, true),
                        (columns.clone(), false),
                        (columns.end..self.tile.w, true),
                    ]
                } else {
                    [(0..self.tile.w, true), (0..0, false), (0..0, false)]
                };
                for (range, border) in ranges {
                    let mut x = range.start;
                    while x < range.end {
                        // Whole lanes: too many only touch the slack or what
                        // is written again afterwards.
                        let lanes = (range.end - x).div_ceil(4);
                        let finish = self.finish(lists, border);
                        x += 4 * self.group(
                            lists,
                            plane,
                            finish,
                            lanes,
                            line + x,
                            &mut out[x..],
                            row,
                        );
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn group<'p>(
        &self,
        lists: &Lists,
        plane: &impl Fn(usize) -> &'p [f64],
        finish: Finish,
        lanes: usize,
        at: usize,
        out: &mut [f64],
        stride: usize,
    ) -> usize {
        let count = self.planes.len() + usize::from(finish.border);
        macro_rules! go {
            ($k:literal, $m:literal) => {{
                run(Neighbours::<$k, $m> {
                    lists,
                    planes: std::array::from_fn(|i| {
                        plane(self.planes.get(i).copied().unwrap_or(self.one))
                    }),
                    at,
                    finish,
                    out,
                    stride,
                });
                $m
            }};
        }
        match (count, lanes) {
            (2, 4..) => go!(2, 4),
            (2, 2..) => go!(2, 2),
            (2, _) => go!(2, 1),
            (3, 3..) => go!(3, 3),
            (3, _) => go!(3, 1),
            (4, 2..) => go!(4, 2),
            (4, _) => go!(4, 1),
            (5, 2..) => go!(5, 2),
            (5, _) => go!(5, 1),
            (6, 2..) => go!(6, 2),
            (6, _) => go!(6, 1),
            (7, _) => go!(7, 1),
            _ => unreachable!("three means, value, square, alpha and one"),
        }
    }

    /// The pixels bin by bin.
    fn scattered<'p, 'w>(
        &self,
        order: &Order,
        window: impl Fn(usize) -> Option<&'w Lists>,
        plane: &impl Fn(usize) -> &'p [f64],
        out: &mut [f64],
        row: usize,
        all: usize,
    ) {
        let cells = |border: bool| {
            let mut planes: Vec<&[f64]> = self.planes.iter().map(|p| plane(*p)).collect();
            if border {
                planes.push(plane(self.one));
            }
            let size = cell(planes.len());
            let mut cells = vec![0.0f64; planes[0].len() * size];
            run(Interleave {
                planes: &planes,
                size,
                out: &mut cells,
            });
            (cells, planes.len())
        };
        let (mut plain, mut border) = (None, None);
        let mut group: [Vec<(u8, u8)>; 2] = Default::default();
        for (bin, pixels) in order.bins() {
            let Some(lists) = window(bin) else {
                for (y, x) in pixels {
                    out[usize::from(*y) * all * row + usize::from(*x)] = f64::NAN;
                }
                continue;
            };
            let [columns, rows] = self.inside(lists);
            group.iter_mut().for_each(Vec::clear);
            for &(y, x) in pixels {
                let inside = rows.contains(&usize::from(y)) && columns.contains(&usize::from(x));
                group[usize::from(!inside)].push((y, x));
            }
            for (on_border, pixels) in group.iter().enumerate() {
                if pixels.is_empty() {
                    continue;
                }
                let on_border = on_border == 1;
                let store = if on_border { &mut border } else { &mut plain };
                let (cells, planes) = store.get_or_insert_with(|| cells(on_border));
                let mut sink = |(y, x): (u8, u8), c: usize, v: f64| {
                    out[(usize::from(y) * all + c) * row + usize::from(x)] = v;
                };
                self.pixels(
                    lists,
                    self.finish(lists, on_border),
                    cells,
                    *planes,
                    pixels,
                    &mut sink,
                );
            }
        }
    }

    fn pixels(
        &self,
        lists: &Lists,
        finish: Finish,
        cells: &[f64],
        planes: usize,
        pixels: &[(u8, u8)],
        sink: &mut impl FnMut((u8, u8), usize, f64),
    ) {
        let kinds = finish.means + usize::from(finish.alpha);
        let mut from = 0;
        macro_rules! go {
            ($k:literal, $g:literal) => {{
                // The last pixel again where there are none left.
                let pixel = |i: usize| pixels[(from + i).min(pixels.len() - 1)];
                let mut out = [[[0.0f64; 4]; 4]; $g];
                run(Scattered::<$k, $g> {
                    lists,
                    cells,
                    at: std::array::from_fn(|g| {
                        std::array::from_fn(|n| {
                            let (y, x) = pixel(4 * g + n);
                            self.centre + usize::from(y) * self.stride + usize::from(x)
                        })
                    }),
                    finish,
                    out: &mut out,
                });
                for i in 0..(4 * $g).min(pixels.len() - from) {
                    for c in 0..kinds {
                        sink(pixel(i), c, out[i / 4][c][i % 4]);
                    }
                }
                4 * $g
            }};
        }
        while from < pixels.len() {
            let many = pixels.len() - from > 4;
            from += match planes {
                2 if many => go!(2, 2),
                2 => go!(2, 1),
                3 if many => go!(3, 2),
                3 => go!(3, 1),
                4 if many => go!(4, 2),
                4 => go!(4, 1),
                5 => go!(5, 1),
                6 => go!(6, 1),
                7 => go!(7, 1),
                _ => unreachable!("three means, value, square, alpha and one"),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sector::sector_kuwahara;
    use std::sync::Mutex;

    struct Planes<'a>(&'a [[f64; 6]], usize);
    impl Rows for Planes<'_> {
        fn planes(&self) -> usize {
            6
        }
        fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize) {
            for (i, v) in self.0[y * self.1 + x..][..n].iter().enumerate() {
                for (p, v) in v.iter().enumerate() {
                    out[p * stride + i] = *v;
                }
            }
        }
    }

    /// One value or three means, one window or a mixture, alpha or none.
    #[test]
    fn same_bits_as_pixel_by_pixel() {
        for (w, h, region) in [
            (1, 1, [0, 0, 1, 1]),
            (7, 5, [0, 0, 7, 5]),
            (331, 43, [0, 0, 331, 43]),
            (331, 43, [40, 9, 270, 31]),
        ] {
            let mut seed = 1u64;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 40) as f64 / (1u64 << 24) as f64
            };
            for opaque in [true, false] {
                let data: Vec<[f64; 6]> = (0..w * h)
                    .map(|_| {
                        let a = if opaque { 1.0 } else { next() };
                        let [r, g, b] = [next() * a, next() * a - 0.5, next() * a];
                        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        [r, g, b, a, y, y * y + a * a]
                    })
                    .collect();
                let bins: Vec<u16> = (0..region[2] * region[3])
                    .map(|_| (next() * 7.0) as u16)
                    .collect();
                for scale in [1.0, 5.0] {
                    let size = |bin: usize| (bin as f64 * 0.7 + 0.1) * scale;
                    let shape = |bin: usize| Shape::circle(size(bin + 3), (1.0, 0.7));
                    let mixed = |bin: usize| Shape::circle(size(bin), (1.0, 0.7));
                    for (many, bins) in [
                        (true, None),
                        (false, None),
                        (true, Some(&bins)),
                        (false, Some(&bins)),
                    ] {
                        let jobs = [Job {
                            means: if many { vec![0, 1, 2] } else { vec![4] },
                            value: 4,
                            square: 5,
                            shape: if bins.is_some() { &mixed } else { &shape },
                        }];
                        let kinds = jobs[0].means.len();
                        let out = Mutex::new(vec![[0.0; 4]; region[2] * region[3]]);
                        let filter = Rounds {
                            width: w,
                            height: h,
                            region,
                            rows: &Planes(&data, w),
                            alpha: (!opaque).then_some(3),
                            jobs: &jobs,
                            bins: bins.map(|b| &b[..]),
                            bin_count: 7,
                            reach: (size(10) as usize + 1, size(10) as usize + 1),
                            sharpness: 5,
                            workers: 3,
                        };
                        filter.run(|y, x, n, means, stride| {
                            let mut out = out.lock().unwrap();
                            for i in 0..n {
                                let o = &mut out[(y - region[1]) * region[2] + x + i - region[0]];
                                *o = [1.0; 4];
                                for c in 0..kinds + usize::from(!opaque) {
                                    o[c] = means[c * stride + i];
                                }
                            }
                        });
                        let out = out.into_inner().unwrap();
                        for (j, got) in out.iter().enumerate() {
                            let (x, y) = (region[0] + j % region[2], region[1] + j / region[2]);
                            let shape = match bins {
                                Some(b) => mixed(b[j] as usize),
                                None => shape(0),
                            };
                            let mut want = [1.0; 4];
                            match shape {
                                None => {
                                    assert!(got[0].is_nan());
                                    continue;
                                }
                                Some(s) => {
                                    let variance = |m: &[f64; 6]| m[5] - m[4] * m[4] - m[3] * m[3];
                                    let m =
                                        sector_kuwahara(w, h, x, y, 5, &s, |i| data[i], variance);
                                    for (c, p) in jobs[0].means.iter().enumerate() {
                                        want[c] = m[*p];
                                    }
                                    want[kinds] = m[3];
                                }
                            }
                            for c in 0..=kinds {
                                assert_eq!(
                                    got[c].to_bits(),
                                    want[c].to_bits(),
                                    "{w}x{h} {x},{y} {many} {opaque} {scale} {c}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
