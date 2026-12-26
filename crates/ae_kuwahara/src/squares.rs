//! Square Kuwahara windows of one size for the whole image, row by row.
//!
//! The results have the bits of [`crate::kuwahara::quadrants`] over a
//! [`crate::kuwahara::Sat`], but
//! - the image is cut into upright strips, each of which keeps only the rows
//!   of the summed-area table it still needs (the running sums where a strip
//!   begins are computed first, so every entry is the same sum in the same
//!   order);
//! - the four quadrants of a pixel are also quadrants of its neighbours, so
//!   the means and the variance of every box are computed once;
//! - rows of values go through [`Lane`]s.
//!
//! Designed in `blood/effects/05_channel_kuwahara/squares.blood`.

use crate::kuwahara::EPS;
use crate::lane::{powi, run, transpose, Kernel, Lane};
use ae_plugin_kit::parallel::{new_rows, par_map};

/// The image as rows of planes (what the summed-area table adds up).
pub trait Rows: Sync {
    /// Number of planes.
    fn planes(&self) -> usize;
    /// Plane p of pixels `x..x + n` of row `y` into `out[p * stride..][..n]`.
    fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize);
}

/// One filter: which planes to average, and how a quadrant's variance follows
/// from its means: `m[square] - m[value]^2 - m[alpha]^2`, at least 0.
pub struct Job {
    /// The planes wanted, `value` first if it is among them.
    pub means: Vec<usize>,
    pub value: usize,
    pub square: usize,
    /// Size in pixels beyond the centre, across and down (> 0).
    pub size: (f64, f64),
}

pub struct Squares<'a, R> {
    pub width: usize,
    pub height: usize,
    /// The part of the image to compute: x, y, width, height.
    pub region: [usize; 4],
    pub rows: &'a R,
    /// The plane of alpha, averaged by every job after its `means`; `None`
    /// when alpha is 1 everywhere, whose mean is exactly 1.
    pub alpha: Option<usize>,
    pub jobs: &'a [Job],
    pub sharpness: u32,
    pub workers: usize,
}

/// An image that is written in pieces by several threads.
pub struct Pieces<'a, T> {
    first: *mut T,
    /// The image's first pixel, and its size.
    region: [usize; 4],
    image: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: threads write different pieces (`Pieces::piece`).
unsafe impl<T: Send> Sync for Pieces<'_, T> {}

impl<'a, T> Pieces<'a, T> {
    /// `image` holds the pixels of `region` (x, y, width, height).
    pub fn new(image: &'a mut [T], region: [usize; 4]) -> Self {
        assert!(image.len() >= region[2] * region[3]);
        Self {
            first: image.as_mut_ptr(),
            region,
            image: std::marker::PhantomData,
        }
    }

    /// Pixels `x..x + n` of row `y`.
    /// # Safety
    /// No other piece with one of these pixels is alive.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn piece(&self, y: usize, x: usize, n: usize) -> &mut [T] {
        let [rx, ry, rw, rh] = self.region;
        assert!(x >= rx && y >= ry && x - rx + n <= rw && y - ry < rh);
        // SAFETY: inside the image, which is borrowed; the caller sees to it
        // that nothing else refers to the pixels.
        unsafe { std::slice::from_raw_parts_mut(self.first.add((y - ry) * rw + x - rx), n) }
    }
}

/// Values after the last one a row is read or written, for whole lanes.
pub(crate) const SLACK: usize = 8;

/// `out[i] = a[i] + (b[i] - a[i]) * t`.
struct Lerp<'a> {
    a: &'a mut [f64],
    b: &'a [f64],
    t: f64,
}
impl Kernel for Lerp<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let t = L::splat(self.t);
        for (a, b) in self.a.chunks_exact_mut(4).zip(self.b.chunks_exact(4)) {
            // SAFETY: four values each.
            unsafe {
                let v = L::load(a.as_ptr());
                (v + (L::load(b.as_ptr()) - v) * t).store(a.as_mut_ptr());
            }
        }
    }
}

/// A row of the summed-area table: `cur[i + 1] = above[i + 1] + (acc + v[0] +
/// ... + v[i])` for planes in groups of four, `stride` apart.
struct SatRow<'a> {
    values: &'a [f64],
    acc: &'a [f64],
    above: &'a [f64],
    cur: &'a mut [f64],
    stride: usize,
    /// Number of values, a multiple of four.
    n: usize,
}
impl Kernel for SatRow<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let Self { stride, n, .. } = self;
        let planes = self.acc.len();
        assert!(planes.is_multiple_of(4) && n.is_multiple_of(4) && n < stride);
        let len = planes * stride;
        assert!(self.values.len() >= len && self.above.len() >= len && self.cur.len() >= len);
        for g in (0..planes).step_by(4) {
            for p in g..g + 4 {
                self.cur[p * stride] = self.above[p * stride] + self.acc[p];
            }
            // SAFETY: rows g to g + 3 of `stride` > n values are inside every
            // slice (asserted above), and `acc` has four values from g on.
            unsafe {
                let v = self.values.as_ptr().add(g * stride);
                let above = self.above.as_ptr().add(g * stride + 1);
                let cur = self.cur.as_mut_ptr().add(g * stride + 1);
                let mut acc = L::load(self.acc.as_ptr().add(g));
                for i in (0..n).step_by(4) {
                    let at = |p: usize| L::load(v.add(p * stride + i));
                    let [a, b, c, d] = transpose([at(0), at(1), at(2), at(3)]);
                    let a = acc + a;
                    let b = a + b;
                    let c = b + c;
                    acc = c + d;
                    let sums = transpose([a, b, c, acc]);
                    let add = |p: usize, s: L| {
                        (L::load(above.add(p * stride + i)) + s).store(cur.add(p * stride + i));
                    };
                    add(0, sums[0]);
                    add(1, sums[1]);
                    add(2, sums[2]);
                    add(3, sums[3]);
                }
            }
        }
    }
}

/// `acc` after adding the first `n` values of every plane.
struct Prefix<'a> {
    values: &'a [f64],
    stride: usize,
    range: std::ops::Range<usize>,
    acc: &'a mut [f64],
}
impl Kernel for Prefix<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let (stride, range) = (self.stride, self.range);
        assert!(range.end + 4 <= stride && self.values.len() >= self.acc.len() * stride);
        for (g, acc) in self.acc.chunks_exact_mut(4).enumerate() {
            // SAFETY: rows 4 g to 4 g + 3 are inside `values`, and at most
            // four values after the range are read of each.
            unsafe {
                let v = self.values.as_ptr().add(4 * g * stride);
                let mut sum = L::load(acc.as_ptr());
                let mut i = range.start;
                while i < range.end {
                    let at = |p: usize| L::load(v.add(p * stride + i));
                    let cols = transpose([at(0), at(1), at(2), at(3)]);
                    for c in cols.iter().take(range.end - i) {
                        sum = sum + *c;
                    }
                    i += 4;
                }
                sum.store(acc.as_mut_ptr());
            }
        }
    }
}

/// The rows of the table above and below a row of boxes, for one plane, and
/// where a box begins (`left`) and ends (`right`) in them.
#[derive(Clone, Copy)]
struct Boxes<'a> {
    top: &'a [f64],
    bottom: &'a [f64],
    left: usize,
    right: usize,
    /// Boxes in the row, a multiple of four.
    n: usize,
    /// Pixels across of every box, and down.
    across: &'a [f64],
    down: f64,
}
impl Boxes<'_> {
    #[inline(always)]
    fn check(&self) {
        let end = self.left.max(self.right) + self.n;
        assert!(self.n.is_multiple_of(4) && end <= self.top.len() && end <= self.bottom.len());
        assert!(self.n <= self.across.len());
    }
    /// The means of boxes i to i + 3.
    /// # Safety
    /// `check` passed and `i + 4 <= n`.
    #[inline(always)]
    unsafe fn mean<L: Lane>(&self, i: usize) -> L {
        // SAFETY: the caller's.
        unsafe {
            let at = |row: &[f64], x: usize| L::load(row.as_ptr().add(x + i));
            let upper = at(self.bottom, self.right) - at(self.top, self.right);
            let sum = upper - (at(self.bottom, self.left) - at(self.top, self.left));
            sum / (L::load(self.across.as_ptr().add(i)) * L::splat(self.down))
        }
    }
}

struct Means<'a> {
    boxes: Boxes<'a>,
    out: &'a mut [f64],
}
impl Kernel for Means<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        self.boxes.check();
        assert!(self.boxes.n <= self.out.len());
        for i in (0..self.boxes.n).step_by(4) {
            // SAFETY: checked above.
            unsafe {
                let m: L = self.boxes.mean(i);
                m.store(self.out.as_mut_ptr().add(i));
            }
        }
    }
}

/// `max(mean - value^2 - alpha^2, 0)` of every box, with the means of the
/// value and of alpha (1 if `None`).
struct Variances<'a> {
    boxes: Boxes<'a>,
    value: &'a [f64],
    alpha: Option<&'a [f64]>,
    out: &'a mut [f64],
}
impl Kernel for Variances<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        self.boxes.check();
        let n = self.boxes.n;
        assert!(n <= self.out.len() && n <= self.value.len());
        assert!(self.alpha.is_none_or(|a| n <= a.len()));
        for i in (0..n).step_by(4) {
            // SAFETY: checked above.
            unsafe {
                let m: L = self.boxes.mean(i);
                let v = L::load(self.value.as_ptr().add(i));
                let a = match self.alpha {
                    Some(a) => {
                        let a = L::load(a.as_ptr().add(i));
                        a * a
                    }
                    None => L::splat(1.0),
                };
                let v = (m - v * v - a).max(L::splat(0.0));
                v.store(self.out.as_mut_ptr().add(i));
            }
        }
    }
}

/// The weights of the four quadrants of a row of pixels, whose boxes are
/// `[upper[i], upper[i + right], lower[i], lower[i + right]]`, and their sums:
/// five rows of `stride` values.
struct Weights<'a> {
    upper: &'a [f64],
    lower: &'a [f64],
    right: usize,
    sharpness: u32,
    out: &'a mut [f64],
    stride: usize,
    n: usize,
}
impl Kernel for Weights<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let Self { stride, n, .. } = self;
        let end = self.right + n;
        assert!(n.is_multiple_of(4) && n <= stride && self.out.len() >= 5 * stride);
        assert!(end <= self.upper.len() && end <= self.lower.len());
        let eps = L::splat(EPS);
        for i in (0..n).step_by(4) {
            // SAFETY: checked above.
            unsafe {
                let at = |row: &[f64], x: usize| L::load(row.as_ptr().add(x + i));
                let v = [
                    at(self.upper, 0),
                    at(self.upper, self.right),
                    at(self.lower, 0),
                    at(self.lower, self.right),
                ];
                let least = v[0].min(v[1]).min(v[2].min(v[3])) + eps;
                let mut total = L::splat(0.0);
                for (q, &v) in v.iter().enumerate() {
                    let w = powi(least / (v + eps), self.sharpness);
                    total = total + w;
                    w.store(self.out.as_mut_ptr().add(q * stride + i));
                }
                total.store(self.out.as_mut_ptr().add(4 * stride + i));
            }
        }
    }
}

/// The weighted mean of the quadrants' means.
struct Mix<'a> {
    upper: &'a [f64],
    lower: &'a [f64],
    right: usize,
    weights: &'a [f64],
    stride: usize,
    out: &'a mut [f64],
}
impl Kernel for Mix<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let (stride, n) = (self.stride, self.out.len());
        let end = self.right + n;
        assert!(n.is_multiple_of(4) && n <= stride && self.weights.len() >= 5 * stride);
        assert!(end <= self.upper.len() && end <= self.lower.len());
        for i in (0..n).step_by(4) {
            // SAFETY: checked above.
            unsafe {
                let at = |row: &[f64], x: usize| L::load(row.as_ptr().add(x + i));
                let acc = L::splat(0.0) + at(self.upper, 0) * at(self.weights, 0);
                let acc = acc + at(self.upper, self.right) * at(self.weights, stride);
                let acc = acc + at(self.lower, 0) * at(self.weights, 2 * stride);
                let acc = acc + at(self.lower, self.right) * at(self.weights, 3 * stride);
                (acc / at(self.weights, 4 * stride)).store(self.out.as_mut_ptr().add(i));
            }
        }
    }
}

/// Integer sizes to compute and how to mix them, like
/// [`crate::kuwahara::interpolate_size2`].
struct Sizes {
    /// (nx, ny): the first alone, or two rows of one or two.
    at: Vec<(usize, usize)>,
    columns: usize,
    tx: f64,
    ty: f64,
}

impl Sizes {
    fn new((sx, sy): (f64, f64)) -> Self {
        let (x, y) = (sx.floor() as usize, sy.floor() as usize);
        let (tx, ty) = (sx - x as f64, sy - y as f64);
        if sx == sy {
            let n = 1 + usize::from(tx > 0.0);
            return Self {
                at: (0..n).map(|i| (x + i, x + i)).collect(),
                columns: n,
                tx,
                ty: 0.0,
            };
        }
        let columns = 1 + usize::from(tx > 0.0);
        let rows = 1 + usize::from(ty > 0.0);
        Self {
            at: (0..rows)
                .flat_map(|j| (0..columns).map(move |i| (x + i, y + j)))
                .collect(),
            columns,
            tx,
            ty,
        }
    }
}

/// Everything a strip keeps for one job and integer size.
struct Filter<'a> {
    job: &'a Job,
    nx: usize,
    ny: usize,
    /// Boxes in a row (rounded up).
    n: usize,
    /// Rows y to y + ny of the boxes with these bottom rows: the planes of
    /// `means`, alpha, and the variance.
    boxes: Vec<f64>,
    across: Vec<f64>,
    /// The means of `job.value` in the newest row, when not kept above.
    value: Vec<f64>,
}

/// Which strips an area is cut into, and what their tables start with.
pub(crate) struct Strips {
    /// First column of every strip, and the end of the last.
    pub bounds: Vec<usize>,
    pub planes: usize,
    /// The running sums of every row where the strips' tables begin, for
    /// every strip; empty when all of them begin at the image's edge.
    sums: Vec<f64>,
}

impl Strips {
    /// Strips over columns `x..x + n` of the image that read `reach` columns
    /// on both sides and the first `height` rows.
    pub fn new<R: Rows>(
        rows: &R,
        height: usize,
        (x, n): (usize, usize),
        reach: usize,
        workers: usize,
    ) -> Self {
        // Strips overlap by the reach on both sides; wide ones leave the cache.
        let least = n.div_ceil(workers.max(1) * 2).max(64);
        let strip = (4 * reach).clamp(256, 1024).min(least.max(2 * reach));
        let strips = n.div_ceil(strip);
        let bounds: Vec<usize> = (0..=strips).map(|i| x + (i * strip).min(n)).collect();
        let planes = rows.planes().next_multiple_of(4);
        assert!(planes <= MOST_PLANES);
        let starts: Vec<usize> = bounds[..strips]
            .iter()
            .map(|x| x.saturating_sub(reach))
            .collect();
        let last = starts[strips - 1];
        let mut sums = Vec::new();
        if last > 0 {
            let len = strips * planes;
            let fill = |y0: usize, out: &mut [f64]| {
                let stride = last + SLACK;
                let mut values = vec![0.0; planes * stride];
                for (y, out) in (y0..).zip(out.chunks_exact_mut(len)) {
                    rows.row(y, 0, last, &mut values, stride);
                    let mut acc = [0.0; MOST_PLANES];
                    let mut from = 0;
                    for (&to, out) in starts.iter().zip(out.chunks_exact_mut(planes)) {
                        run(Prefix {
                            values: &values,
                            stride,
                            range: from..to,
                            acc: &mut acc[..planes],
                        });
                        out.copy_from_slice(&acc[..planes]);
                        from = to;
                    }
                }
            };
            // SAFETY: every row is written completely.
            sums = unsafe { new_rows(height * len, len, 16, workers, fill) };
        }
        Self {
            bounds,
            planes,
            sums,
        }
    }

    pub fn count(&self) -> usize {
        self.bounds.len() - 1
    }

    /// The sums of row `y` before strip `i`'s table.
    pub fn sums(&self, i: usize, y: usize) -> &[f64] {
        if self.sums.is_empty() {
            return &[0.0; MOST_PLANES][..self.planes];
        }
        &self.sums[(y * self.count() + i) * self.planes..][..self.planes]
    }
}

const MOST_PLANES: usize = 16;

/// The newest rows of the summed-area table of one strip.
///
/// Its column c is column `x0 - reach + c` of the image's. Outside the image
/// all values are 0: the table goes on with its last column, which is where
/// clipped boxes end.
struct Table<'a, R> {
    rows: &'a R,
    strips: &'a Strips,
    strip: usize,
    /// The image columns read, and the empty columns before them.
    from: usize,
    count: usize,
    left: usize,
    columns: usize,
    stride: usize,
    row_len: usize,
    /// Rows kept.
    ring: usize,
    table: Vec<f64>,
    values: Vec<f64>,
    /// The number of the newest row (row 0 is all 0).
    built: usize,
}

impl<'a, R: Rows> Table<'a, R> {
    fn new(
        rows: &'a R,
        strips: &'a Strips,
        strip: usize,
        width: usize,
        reach: usize,
        ring: usize,
    ) -> Self {
        let (x0, x1) = (strips.bounds[strip], strips.bounds[strip + 1]);
        let n = x1 - x0;
        let columns = (n + 2 * reach).next_multiple_of(4);
        let stride = columns + SLACK;
        let left = reach.saturating_sub(x0);
        let from = x0 + left - reach;
        let row_len = strips.planes * stride;
        Self {
            rows,
            strips,
            strip,
            from,
            count: (n + 2 * reach - left).min(width - from),
            left,
            columns,
            stride,
            row_len,
            ring,
            table: vec![0.0; ring * row_len],
            values: vec![0.0; row_len],
            built: 0,
        }
    }

    /// Adds the next row.
    fn grow(&mut self) {
        let (y, stride) = (self.built, self.stride);
        self.rows.row(
            y,
            self.from,
            self.count,
            &mut self.values[self.left..],
            stride,
        );
        self.built += 1;
        let (above, cur) = (y % self.ring, self.built % self.ring);
        assert!(above != cur && self.table.len() == self.ring * self.row_len);
        // SAFETY: two different rows of the ring.
        let (above, cur) = unsafe {
            let p = self.table.as_mut_ptr();
            (
                std::slice::from_raw_parts(p.add(above * self.row_len), self.row_len),
                std::slice::from_raw_parts_mut(p.add(cur * self.row_len), self.row_len),
            )
        };
        run(SatRow {
            values: &self.values,
            acc: self.strips.sums(self.strip, y),
            above,
            cur,
            stride,
            n: self.columns,
        });
    }

    /// Row `y` of the table of one plane.
    fn row(&self, y: usize, plane: usize) -> &[f64] {
        &self.table[(y % self.ring) * self.row_len + plane * self.stride..][..self.stride]
    }
}

/// Means over the box of `radius` pixels (across, down) around every pixel,
/// clipped to the image.
pub struct Smooth<'a, R> {
    pub width: usize,
    pub height: usize,
    /// The part of the image to compute: x, y, width, height.
    pub region: [usize; 4],
    pub rows: &'a R,
    pub radius: (usize, usize),
    pub workers: usize,
}

impl<R: Rows> Smooth<'_, R> {
    /// Calls `emit(y, x, n, means, stride)` for every piece of a row: `means`
    /// holds the planes' means `stride` apart. Pieces are handed out to
    /// threads in any order.
    pub fn run(&self, emit: impl Fn(usize, usize, usize, &[f64], usize) + Sync) {
        let [rx, ry, rw, rh] = self.region;
        if rw == 0 || rh == 0 {
            return;
        }
        let (w, h) = (self.width, self.height);
        // Nothing is further away than that.
        let (nx, ny) = (self.radius.0.min(w), self.radius.1.min(h));
        let bottom = (ry + rh + ny).min(h);
        let strips = Strips::new(self.rows, bottom, (rx, rw), nx, self.workers);
        par_map(strips.count(), self.workers, |i| {
            let (x0, x1) = (strips.bounds[i], strips.bounds[i + 1]);
            let n = x1 - x0;
            let mut table = Table::new(self.rows, &strips, i, w, nx, 2 * ny + 2);
            let lanes = n.next_multiple_of(4);
            let across: Vec<f64> = (x0..x0 + lanes)
                .map(|x| ((x + nx + 1).min(w) - x.saturating_sub(nx).min(w)) as f64)
                .collect();
            let planes = self.rows.planes();
            let mut out = vec![0.0; planes * lanes];
            for y in ry..ry + rh {
                let (top, end) = (y.saturating_sub(ny), (y + ny + 1).min(h));
                while table.built < end {
                    table.grow();
                }
                for (plane, out) in out.chunks_exact_mut(lanes).enumerate() {
                    let boxes = Boxes {
                        top: table.row(top, plane),
                        bottom: table.row(end, plane),
                        left: 0,
                        right: 2 * nx + 1,
                        n: lanes,
                        across: &across,
                        down: (end - top) as f64,
                    };
                    run(Means { boxes, out });
                }
                emit(y, x0, n, &out, lanes);
            }
        });
    }
}

impl<R: Rows> Squares<'_, R> {
    /// Calls `emit(y, x, n, means, stride)` for every piece of a row: `means`
    /// holds, `stride` apart, the rows of each job's `means` and alpha.
    /// Pieces are handed out to threads in any order.
    pub fn run(&self, emit: impl Fn(usize, usize, usize, &[f64], usize) + Sync) {
        let [rx, ry, rw, rh] = self.region;
        if rw == 0 || rh == 0 {
            return;
        }
        let sizes: Vec<Sizes> = self.jobs.iter().map(|j| Sizes::new(j.size)).collect();
        let all = || sizes.iter().flat_map(|s| &s.at);
        let reach = all().map(|n| n.0).max().unwrap_or(0);
        let down = all().map(|n| n.1).max().unwrap_or(0);
        let bottom = (ry + rh + down).min(self.height);
        let strips = Strips::new(self.rows, bottom, (rx, rw), reach, self.workers);
        par_map(strips.count(), self.workers, |i| {
            self.strip(&strips, i, (reach, down), &sizes, &emit);
        });
    }

    fn strip(
        &self,
        strips: &Strips,
        index: usize,
        (reach, down): (usize, usize),
        sizes: &[Sizes],
        emit: &impl Fn(usize, usize, usize, &[f64], usize),
    ) {
        let (w, h) = (self.width, self.height);
        let [_, ry, _, rh] = self.region;
        let bottom = (ry + rh + down).min(h);
        let (x0, x1) = (strips.bounds[index], strips.bounds[index + 1]);
        let n = x1 - x0;
        let planes = strips.planes;
        let mut table = Table::new(self.rows, strips, index, w, reach, down + 2);

        let out = n.next_multiple_of(4);
        let mut filters: Vec<Vec<Filter>> = Vec::new();
        for (job, s) in self.jobs.iter().zip(sizes) {
            let kinds = job.means.len() + usize::from(self.alpha.is_some());
            let make = |&(nx, ny): &(usize, usize)| {
                let boxes = (n + nx).next_multiple_of(4) + SLACK;
                let width = |i: usize| {
                    let x = x0 + i;
                    ((x + 1).min(w) - x.saturating_sub(nx).min(w)) as f64
                };
                Filter {
                    job,
                    nx,
                    ny,
                    n: boxes,
                    boxes: match (nx, ny) {
                        (0, 0) => Vec::new(),
                        _ => vec![0.0; (ny + 1) * (kinds + 1) * boxes],
                    },
                    across: (0..boxes).map(width).collect(),
                    value: vec![0.0; boxes],
                }
            };
            filters.push(s.at.iter().map(make).collect());
        }
        let own = sizes.iter().any(|s| s.at.contains(&(0, 0)));
        let mut pixels = vec![0.0f64; if own { planes * out } else { 0 }];
        let mut weights = vec![0.0f64; 5 * out];
        let results: usize = filters.iter().map(|f| self.kinds(f[0].job)).sum();
        let mut result = vec![0.0f64; results * out];
        let mut other = vec![0.0f64; 2 * results * out];

        for y in ry..ry + rh {
            while table.built < (y + down + 1).min(bottom) {
                table.grow();
                let last = table.built - 1;
                // The first pixel row needs ny + 1 rows of boxes at once, and
                // the ring forgets the table's rows for them.
                for f in filters.iter_mut().flatten() {
                    if (ry..ry + f.ny).contains(&last) {
                        self.boxes(f, &table, reach, last);
                    }
                }
            }
            if y == ry {
                for f in filters.iter_mut().flatten() {
                    for y in h.max(ry)..ry + f.ny {
                        self.boxes(f, &table, reach, y);
                    }
                }
            }
            if own {
                self.rows.row(y, x0, n, &mut pixels, out);
            }
            let mut rest = &mut result[..];
            for (filters, s) in filters.iter_mut().zip(sizes) {
                let kinds = self.kinds(filters[0].job);
                let (here, after) = rest.split_at_mut(kinds * out);
                rest = after;
                let (row, single) = other.split_at_mut(results * out);
                let (row, single) = (&mut row[..kinds * out], &mut single[..kinds * out]);
                for (i, f) in filters.iter_mut().enumerate() {
                    if f.nx + f.ny > 0 {
                        self.boxes(f, &table, reach, y + f.ny);
                    }
                    // Mixed across first, then down, like `interpolate_size2`.
                    let (column, line) = (i % s.columns, i / s.columns);
                    let into = match (line, column) {
                        (0, 0) => &mut *here,
                        (_, 0) => &mut *row,
                        _ => &mut *single,
                    };
                    self.pixels(f, y, &pixels, &mut weights, into, out);
                    if column == 1 {
                        let a = if line == 0 { &mut *here } else { &mut *row };
                        let b = &*single;
                        run(Lerp { a, b, t: s.tx });
                    }
                    if line == 1 && column + 1 == s.columns {
                        let (a, b) = (&mut *here, &*row);
                        run(Lerp { a, b, t: s.ty });
                    }
                }
            }
            emit(y, x0, n, &result, out);
        }
    }

    /// Rows of means a job has.
    fn kinds(&self, job: &Job) -> usize {
        job.means.len() + usize::from(self.alpha.is_some())
    }

    /// The boxes of `f` with bottom row `y` from the table's rows.
    fn boxes(&self, f: &mut Filter, table: &Table<R>, reach: usize, y: usize) {
        let (top, bottom) = (y.saturating_sub(f.ny), (y + 1).min(self.height));
        let n = f.n;
        let boxes = |plane: usize| Boxes {
            top: table.row(top, plane),
            bottom: table.row(bottom, plane),
            left: reach - f.nx,
            right: reach + 1,
            n: n - SLACK,
            across: &f.across,
            down: (bottom - top) as f64,
        };
        let kinds = self.kinds(f.job);
        let slot = y % (f.ny + 1);
        let out = &mut f.boxes[slot * (kinds + 1) * n..][..(kinds + 1) * n];
        let (means, variance) = out.split_at_mut(kinds * n);
        let planes = f.job.means.iter().copied().chain(self.alpha);
        for (plane, out) in planes.zip(means.chunks_exact_mut(n)) {
            let boxes = boxes(plane);
            run(Means { boxes, out });
        }
        let value = if f.job.means.first() == Some(&f.job.value) {
            &means[..n]
        } else {
            let boxes = boxes(f.job.value);
            run(Means {
                boxes,
                out: &mut f.value,
            });
            &f.value[..]
        };
        run(Variances {
            boxes: boxes(f.job.square),
            value,
            alpha: self.alpha.map(|_| &means[(kinds - 1) * n..]),
            out: variance,
        });
    }

    /// One integer size of row `y`: the job's means and alpha into rows of
    /// `stride` values of `out`.
    fn pixels(
        &self,
        f: &Filter,
        y: usize,
        own: &[f64],
        weights: &mut [f64],
        out: &mut [f64],
        stride: usize,
    ) {
        if f.nx + f.ny == 0 {
            let planes = f.job.means.iter().copied().chain(self.alpha);
            for (plane, out) in planes.zip(out.chunks_exact_mut(stride)) {
                out.copy_from_slice(&own[plane * stride..][..stride]);
            }
            return;
        }
        let kinds = self.kinds(f.job);
        let rows = |kind: usize| {
            let row = |y: usize| &f.boxes[((y % (f.ny + 1)) * (kinds + 1) + kind) * f.n..][..f.n];
            (row(y), row(y + f.ny))
        };
        let (upper, lower) = rows(kinds);
        run(Weights {
            upper,
            lower,
            right: f.nx,
            sharpness: self.sharpness,
            out: weights,
            stride,
            n: stride,
        });
        for (kind, out) in out.chunks_exact_mut(stride).enumerate() {
            let (upper, lower) = rows(kind);
            run(Mix {
                upper,
                lower,
                right: f.nx,
                weights,
                stride,
                out,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kuwahara::{interpolate_size2, quadrants, Sat};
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

    #[test]
    fn same_bits_as_the_summed_area_table() {
        for (w, h, region) in [
            (1, 1, [0, 0, 1, 1]),
            (7, 5, [0, 0, 7, 5]),
            (7, 5, [2, 1, 3, 4]),
            (3, 40, [0, 0, 3, 40]),
            (331, 23, [0, 0, 331, 23]),
            (331, 23, [40, 9, 270, 11]),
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
                        let [r, g, b] = [next() * a, next() * a, next() * a];
                        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        [r, g, b, a, y, y * y + a * a]
                    })
                    .collect();
                let sat = Sat::<6>::build(w, h, |i| data[i]);
                for size in [
                    (6.0, 6.0),
                    (0.4, 0.4),
                    (2.25, 2.25),
                    (9.5, 0.3),
                    (0.5, 3.0),
                    (40.0, 7.5),
                ] {
                    for workers in [1, 3] {
                        let out = Mutex::new(vec![[f64::NAN; 4]; region[2] * region[3]]);
                        let rows = Planes(&data, w);
                        let jobs = [Job {
                            means: vec![0, 1, 2],
                            value: 4,
                            square: 5,
                            size,
                        }];
                        let filter = Squares {
                            width: w,
                            height: h,
                            region,
                            rows: &rows,
                            alpha: (!opaque).then_some(3),
                            jobs: &jobs,
                            sharpness: 4,
                            workers,
                        };
                        filter.run(|y, x, n, means, stride| {
                            let mut out = out.lock().unwrap();
                            for i in 0..n {
                                let o = &mut out[(y - region[1]) * region[2] + x + i - region[0]];
                                *o = std::array::from_fn(|c| match c {
                                    3 if opaque => 1.0,
                                    c => means[c * stride + i],
                                });
                            }
                        });
                        let out = out.into_inner().unwrap();
                        for (j, got) in out.iter().enumerate() {
                            let (x, y) = (region[0] + j % region[2], region[1] + j / region[2]);
                            let want = interpolate_size2(size.0, size.1, |nx, ny| {
                                if (nx, ny) == (0, 0) {
                                    return std::array::from_fn(|c| data[y * w + x][c]);
                                }
                                let sum = |a, b, c, d| sat.sum(a, b, c, d);
                                let variance = |m: &[f64; 6]| m[5] - m[4] * m[4] - m[3] * m[3];
                                let m = quadrants(x, y, nx, ny, 4, sum, variance);
                                std::array::from_fn::<f64, 4, _>(|c| m[c])
                            });
                            assert_eq!(
                                got.map(f64::to_bits),
                                want.map(f64::to_bits),
                                "{w}x{h} {size:?} {x},{y}"
                            );
                        }
                    }
                }
            }
        }
    }
}
