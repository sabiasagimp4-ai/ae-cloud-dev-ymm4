//! Blurs with clamped edges, computed only as far as somebody looks.
//!
//! Every sample is `((0 + s0 k0) + s1 k1) + ...` in f32, first along x, then
//! along y. Vector width, blocks, workers and what is asked for in which
//! order change the speed only, never a bit of the result.

#[cfg(target_arch = "x86_64")]
use super::steps::Plan;
use super::Rgb;
use ae_plugin_kit::pool;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Runs `f(0..n)`, each once, on up to `workers` threads.
pub fn each(n: usize, workers: usize, f: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    pool::run(workers.clamp(1, n.max(1)), &|_| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    });
}

/// A buffer whose parts are written by different threads.
pub struct Shared<T>(pub *mut T);
// SAFETY: the users write disjoint parts.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    /// # Safety
    /// `at..at + len` is inside the allocation, and nobody else has it.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, at: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(at), len)
    }
}

thread_local! {
    /// Working memory kept by every thread.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    /// The end of a band and what lies beyond it.
    static BAND: RefCell<Vec<Eight>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` with `n` floats of any content.
fn with_scratch<R>(n: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    // Taken out meanwhile, in case `f` blurs something itself.
    let mut v = SCRATCH.take();
    if v.len() < n {
        v.resize(n, 0.0);
    }
    let r = f(&mut v[..n]);
    SCRATCH.set(v);
    r
}

/// Where the rows of a filter's input and output are.
#[derive(Clone, Copy)]
struct Shape {
    /// Numbers in a row of the output, and rows.
    across: usize,
    rows: usize,
    /// From a row of the input to the next, and of the output.
    from: usize,
    to: usize,
}

/// `out[j to + i] = sum over k of src[j from + i + k step] kernel[k]`.
fn weigh(src: &[f32], step: usize, kernel: &[f32], out: &mut [f32], s: Shape) {
    if s.across == 0 || s.rows == 0 {
        return;
    }
    assert!((s.rows - 1) * s.from + s.across + (kernel.len() - 1) * step <= src.len());
    assert!((s.rows - 1) * s.to + s.across <= out.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present; the lengths were checked.
        unsafe { avx2::weigh(src.as_ptr(), step, kernel, out.as_mut_ptr(), s) };
        return;
    }
    for j in 0..s.rows {
        let out = &mut out[j * s.to..][..s.across];
        out.fill(0.0);
        for (k, &kw) in kernel.iter().enumerate() {
            for (o, v) in out.iter_mut().zip(&src[j * s.from + k * step..]) {
                *o += v * kw;
            }
        }
    }
}

/// Pixels per cell in both directions.
pub const SIDE: usize = 8;
/// Numbers in a row of a cell.
const ROW: usize = 3 * SIDE;
/// Of a finished cell: colours, then lumas.
const DONE_ROW: usize = 4 * SIDE;

/// Cells of a picture, `row` numbers in each of their rows; a cell is below
/// the previous one, a strip of them beside the previous one.
struct Cells {
    row: usize,
    /// Cells in a strip.
    down: usize,
    data: Vec<f32>,
    state: Vec<AtomicU8>,
}

const EMPTY: u8 = 0;
const BUSY: u8 = 1;
const DONE: u8 = 2;

impl Cells {
    fn new(w: usize, h: usize, row: usize) -> Self {
        let (across, down) = (w.div_ceil(SIDE), h.div_ceil(SIDE));
        Self {
            row,
            down,
            // Only reserved: most of it may never be touched.
            data: Vec::with_capacity(across * down * SIDE * row),
            state: (0..across * down).map(|_| AtomicU8::new(EMPTY)).collect(),
        }
    }

    fn at(&self, strip: usize, y: usize) -> *const f32 {
        debug_assert!(strip * self.down * SIDE + y < self.state.len() * SIDE);
        // SAFETY: inside the allocation.
        unsafe {
            self.data
                .as_ptr()
                .add((strip * self.down * SIDE + y) * self.row)
        }
    }

    /// Makes sure of a cell: `make` writes it, once.
    #[inline(always)]
    fn want(&self, strip: usize, cell: usize, make: impl FnOnce(&mut [f32])) {
        let state = &self.state[strip * self.down + cell];
        if state.load(Ordering::Acquire) != DONE {
            self.make(state, strip, cell, make);
        }
    }

    #[inline(never)]
    fn make(&self, state: &AtomicU8, strip: usize, cell: usize, make: impl FnOnce(&mut [f32])) {
        if state
            .compare_exchange(EMPTY, BUSY, Ordering::Acquire, Ordering::Acquire)
            .is_ok()
        {
            let to = self.at(strip, cell * SIDE) as *mut f32;
            // SAFETY: only the thread that made it busy has it; `make` only
            // writes.
            make(unsafe { std::slice::from_raw_parts_mut(to, SIDE * self.row) });
            state.store(DONE, Ordering::Release);
            return;
        }
        // Another thread is at it: a matter of microseconds.
        let mut turns = 0;
        while state.load(Ordering::Acquire) != DONE {
            turns += 1;
            if turns < 1000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// Eight numbers below each other.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Eight([f32; SIDE]);

/// A picture in bands of eight rows: for every pixel along a band the eight
/// first numbers below each other, then the second and the third ones. Along
/// x that makes a filter's vectors aligned ones, whatever pixel they start at.
pub struct Bands {
    w: usize,
    h: usize,
    data: Vec<Eight>,
}

impl Bands {
    pub fn new(src: &[Rgb], w: usize, h: usize, workers: usize) -> Self {
        assert!(src.len() == w * h && w * h > 0);
        let n = 3 * w * h.div_ceil(SIDE);
        let mut data = Vec::with_capacity(n);
        let to = Shared(data.as_mut_ptr());
        each(h.div_ceil(SIDE), workers, |b| {
            // Below the picture its last row again.
            let rows: [&[Rgb]; SIDE] =
                std::array::from_fn(|k| &src[(b * SIDE + k).min(h - 1) * w..][..w]);
            // SAFETY: a band is one thread's, and gets written.
            let to = unsafe { to.part(b * 3 * w, 3 * w) };
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let mut done = 0;
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is present, `done` pixels are everywhere.
                done = w / SIDE * SIDE;
                unsafe { avx2::to_band(&rows, to, done) };
            }
            for x in done..w {
                for c in 0..3 {
                    to[3 * x + c] = Eight(rows.map(|row| row[x][c]));
                }
            }
        });
        // SAFETY: all bands were written.
        unsafe { data.set_len(n) };
        Self { w, h, data }
    }

    /// `kernel` along x for the pixels from `x` on of a band, as many as
    /// there are in `out`; the ends of the rows are repeated.
    #[inline(always)]
    fn along_x(&self, band: usize, x: usize, kernel: &[f32], out: &mut [Eight]) {
        let (r, n) = (kernel.len() / 2, out.len() / 3);
        let len = n + 2 * r;
        let shape = Shape {
            across: ROW,
            rows: n,
            from: ROW,
            to: ROW,
        };
        let band = &self.data[band * 3 * self.w..][..3 * self.w];
        if x >= r && x - r + len <= self.w {
            let src = numbers(&band[3 * (x - r)..]);
            weigh(src, ROW, kernel, numbers_mut(out), shape);
            return;
        }
        BAND.with_borrow_mut(|line| {
            line.clear();
            line.reserve(3 * len);
            let from = (x.max(r) - r).min(self.w - 1);
            for _ in 0..r.saturating_sub(x) {
                line.extend_from_slice(&band[..3]);
            }
            let inner = (self.w - from).min(len - line.len() / 3);
            line.extend_from_slice(&band[3 * from..][..3 * inner]);
            while line.len() < 3 * len {
                line.extend_from_slice(&band[3 * (self.w - 1)..]);
            }
            weigh(numbers(line), ROW, kernel, numbers_mut(out), shape);
        });
    }
}

/// A cell's rows of numbers from its columns of eight.
#[inline(always)]
fn from_band(v: &[Eight; ROW], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::from_band(v, out) };
        return;
    }
    for (k, row) in out.chunks_exact_mut(ROW).enumerate() {
        for (o, v) in row.iter_mut().zip(v) {
            *o = v.0[k];
        }
    }
}

fn numbers(v: &[Eight]) -> &[f32] {
    // SAFETY: eight numbers each, and nothing else.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * SIDE) }
}

fn numbers_mut(v: &mut [Eight]) -> &mut [f32] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len() * SIDE) }
}

/// The blur of a picture, made cell by cell when needed. May be asked by
/// several threads.
pub struct Blur<'a> {
    src: &'a Bands,
    w: usize,
    h: usize,
    kernel: Vec<f32>,
    /// After the pass along x.
    half: Cells,
    done: Cells,
}

impl<'a> Blur<'a> {
    /// `kernel` has an odd length.
    pub fn new(src: &'a Bands, kernel: Vec<f32>) -> Self {
        assert!(kernel.len() % 2 == 1);
        let (w, h) = (src.w, src.h);
        Self {
            src,
            w,
            h,
            kernel,
            half: Cells::new(w, h, ROW),
            done: Cells::new(w, h, DONE_ROW),
        }
    }

    fn radius(&self) -> usize {
        self.kernel.len() / 2
    }

    /// Makes sure of the pass along x for a cell.
    #[inline(always)]
    fn half_cell(&self, strip: usize, cell: usize) {
        self.half.want(strip, cell, |out| {
            let mut v = [Eight([0.0; SIDE]); ROW];
            self.src.along_x(cell, strip * SIDE, &self.kernel, &mut v);
            from_band(&v, out);
        });
    }

    /// Makes sure of the pass along x around the rows `y0..y1` of a strip.
    fn halves(&self, strip: usize, y0: usize, y1: usize) {
        let r = self.radius();
        for cell in y0.saturating_sub(r) / SIDE..=(y1 - 1 + r).min(self.h - 1) / SIDE {
            self.half_cell(strip, cell);
        }
    }

    /// The rows of a cell into `out`, `to` numbers apart.
    fn along_y(&self, strip: usize, cell: usize, out: &mut [f32], to: usize) {
        let (r, y0) = (self.radius(), cell * SIDE);
        let rows = SIDE.min(self.h - y0);
        self.halves(strip, y0, y0 + rows);
        let shape = Shape {
            across: ROW,
            rows,
            from: ROW,
            to,
        };
        let lines = rows + 2 * r;
        // SAFETY: the strip's rows, all of them written in the cells just made
        // sure of.
        let row = |y: usize| unsafe { std::slice::from_raw_parts(self.half.at(strip, y), ROW) };
        if y0 >= r && y0 + rows + r <= self.h {
            // SAFETY: as above, one after the other.
            let src =
                unsafe { std::slice::from_raw_parts(self.half.at(strip, y0 - r), lines * ROW) };
            weigh(src, ROW, &self.kernel, out, shape);
        } else {
            with_scratch(lines * ROW, |all| {
                for (k, line) in all.chunks_exact_mut(ROW).enumerate() {
                    line.copy_from_slice(row((y0 + k).saturating_sub(r).min(self.h - 1)));
                }
                weigh(all, ROW, &self.kernel, out, shape);
            });
        }
    }

    /// Makes sure of a finished cell.
    #[inline(always)]
    fn cell(&self, strip: usize, cell: usize) {
        self.done.want(strip, cell, |out| {
            self.along_y(strip, cell, out, DONE_ROW);
            for row in out.chunks_exact_mut(DONE_ROW) {
                let (p, l) = row.split_at_mut(ROW);
                for (l, p) in l.iter_mut().zip(p.chunks_exact(3)) {
                    *l = super::luma3([p[0], p[1], p[2]]);
                }
            }
        });
    }

    /// The colour at a pixel; keeps its cell.
    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> Rgb {
        assert!(x < self.w && y < self.h);
        let strip = x / SIDE;
        self.cell(strip, y / SIDE);
        // SAFETY: the cell is done.
        unsafe {
            self.done
                .at(strip, y)
                .add(x % SIDE * 3)
                .cast::<Rgb>()
                .read()
        }
    }

    /// The lumas of the 11 x 11 pixels around (x, y), the picture's edges
    /// repeated; the last number of each row is 0.
    #[inline(always)]
    pub fn lumas(&self, x: usize, y: usize) -> [[f32; 12]; 11] {
        assert!(x < self.w && y < self.h);
        let mut out = [[0.0f32; 12]; 11];
        let strips = x.saturating_sub(5) / SIDE..=(x + 5).min(self.w - 1) / SIDE;
        let cells = y.saturating_sub(5) / SIDE..=(y + 5).min(self.h - 1) / SIDE;
        for strip in strips.clone() {
            for cell in cells.clone() {
                self.cell(strip, cell);
            }
        }
        if x >= 5 && y >= 5 && x + 5 < self.w && y + 5 < self.h {
            let (x, first) = (x - 5, *strips.start());
            for (k, out) in out.iter_mut().enumerate() {
                let mut line = [0.0f32; 3 * SIDE];
                for (strip, line) in strips.clone().zip(line.chunks_exact_mut(SIDE)) {
                    // SAFETY: the cells are done.
                    let l = unsafe {
                        self.done
                            .at(strip, y - 5 + k)
                            .add(ROW)
                            .cast::<[f32; SIDE]>()
                    };
                    line.copy_from_slice(unsafe { &*l });
                }
                out[..11].copy_from_slice(&line[x - first * SIDE..][..11]);
            }
            return out;
        }
        for (k, out) in out.iter_mut().enumerate() {
            for (i, o) in out[..11].iter_mut().enumerate() {
                let x = (x + i).saturating_sub(5).min(self.w - 1);
                let y = (y + k).saturating_sub(5).min(self.h - 1);
                // SAFETY: the cells are done.
                *o = unsafe { *self.done.at(x / SIDE, y).add(ROW + x % SIDE) };
            }
        }
        out
    }

    /// The colour at a pixel, for a few pixels only: keeps nothing but the
    /// pass along x of the cells above and below.
    pub fn once(&self, x: usize, y: usize) -> Rgb {
        assert!(x < self.w && y < self.h);
        let (strip, r) = (x / SIDE, self.radius());
        self.halves(strip, y, y + 1);
        let mut acc = [0.0f32; 3];
        #[cfg(target_arch = "x86_64")]
        if y >= r && y + r < self.h && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present, the cells of these rows are done.
            return unsafe {
                avx2::one(self.half.at(strip, y - r).add(x % SIDE * 3), &self.kernel)
            };
        }
        for (k, &kw) in self.kernel.iter().enumerate() {
            let line = self
                .half
                .at(strip, (y + k).saturating_sub(r).min(self.h - 1));
            // SAFETY: the cell is done.
            let p = unsafe { line.add(x % SIDE * 3).cast::<Rgb>().read() };
            for (a, v) in acc.iter_mut().zip(p) {
                *a += v * kw;
            }
        }
        acc
    }

    /// The colour at a pixel, for scattered ones: keeps nothing at all.
    pub fn point(&self, x: usize, y: usize) -> Rgb {
        assert!(x < self.w && y < self.h);
        let (r, len) = (self.radius(), self.kernel.len());
        with_scratch(4 * len, |rows| {
            // The rows that are in the picture, along x.
            let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(self.h));
            let first = y0 + r - y;
            self.along_x(x, y0..y1, &mut rows[4 * first..], 4);
            for k in 0..first {
                rows.copy_within(4 * first..4 * first + 4, 4 * k);
            }
            let end = first + y1 - y0;
            for k in end..len {
                rows.copy_within(4 * end - 4..4 * end, 4 * k);
            }
            let mut sum = [0.0f32; 4];
            let shape = Shape {
                across: 4,
                rows: 1,
                from: 0,
                to: 0,
            };
            weigh(rows, 4, &self.kernel, &mut sum, shape);
            [sum[0], sum[1], sum[2]]
        })
    }

    /// The pass along x at one column: three numbers and an idle one per
    /// row, `to` apart.
    #[inline(always)]
    fn along_x(&self, x: usize, ys: std::ops::Range<usize>, out: &mut [f32], to: usize) {
        for band in ys.start / SIDE..ys.end.div_ceil(SIDE) {
            let mut rows = [Eight([0.0; SIDE]); 3];
            self.src.along_x(band, x, &self.kernel, &mut rows);
            let [r, g, b] = &rows;
            let first = (band * SIDE).max(ys.start);
            for y in first..((band + 1) * SIDE).min(ys.end) {
                let k = y % SIDE;
                let at = (y - ys.start) * to;
                out[at..at + 4].copy_from_slice(&[r.0[k], g.0[k], b.0[k], 0.0]);
            }
        }
    }

    /// The colours at `xs` by `ys`, row by row, keeping nothing: for grids
    /// wider than a few pixels.
    pub fn grid(&self, xs: &[usize], ys: &[usize], workers: usize) -> Vec<Rgb> {
        let (r, n) = (self.radius(), 4 * xs.len());
        let mut out = vec![[0.0f32; 3]; xs.len() * ys.len()];
        if out.is_empty() {
            return out;
        }
        // The rows that any of `ys` looks at, along x.
        let mut rows = vec![0.0f32; n * self.h];
        let to = Shared(rows.as_mut_ptr());
        each(self.h.div_ceil(8), workers, |b| {
            let y0 = 8 * b;
            let count = 8.min(self.h - y0);
            let looked = ys.iter().any(|&y| y + r + 1 > y0 && y < y0 + count + r);
            if !looked {
                return;
            }
            // SAFETY: these rows are this thread's.
            let out = unsafe { to.part(y0 * n, count * n) };
            for (i, &x) in xs.iter().enumerate() {
                self.along_x(x, y0..y0 + count, &mut out[4 * i..], n);
            }
        });
        let to = Shared(out.as_mut_ptr());
        each(ys.len(), workers, |j| {
            let y = ys[j];
            // SAFETY: this row is this thread's.
            let out = unsafe { to.part(j * xs.len(), xs.len()) };
            let shape = Shape {
                across: n,
                rows: 1,
                from: 0,
                to: 0,
            };
            with_scratch(n * (2 * r + 2), |all| {
                let (sums, lines) = all.split_at_mut(n);
                if y >= r && y + r < self.h {
                    weigh(&rows[(y - r) * n..], n, &self.kernel, sums, shape);
                } else {
                    for (k, line) in lines.chunks_exact_mut(n).enumerate() {
                        let y = (y + k).saturating_sub(r).min(self.h - 1);
                        line.copy_from_slice(&rows[y * n..][..n]);
                    }
                    weigh(lines, n, &self.kernel, sums, shape);
                }
                for (o, p) in out.iter_mut().zip(sums.chunks_exact(4)) {
                    *o = [p[0], p[1], p[2]];
                }
            });
        });
        out
    }

    /// Calls `put(x, y, colours)` with the [`super::pack`]ed rows of all
    /// cells (of up to [`SIDE`] pixels) for which `wanted(x, y)` (of the
    /// cell's first pixel), and maybe of some between them.
    pub fn packed(
        &self,
        workers: usize,
        wanted: impl Fn(usize, usize) -> bool + Sync,
        put: impl Fn(usize, usize, &[u32]) + Sync,
    ) {
        #[cfg(target_arch = "x86_64")]
        if let Some(plan) = Some(std::arch::is_x86_feature_detected!("avx2"))
            .filter(|&v| v)
            .and_then(|_| Plan::new(&self.kernel))
        {
            let (r, margin) = (self.radius(), plan.margin());
            each(self.w.div_ceil(SIDE), workers, |strip| {
                let x = strip * SIDE;
                let n = SIDE.min(self.w - x);
                let mut some = (0..self.h).step_by(SIDE).filter(|&y| wanted(x, y));
                let mut next = some.next();
                while let Some(first) = next {
                    // Rows that share most of what they look at are one piece.
                    let (mut last, mut cells) = (first, 1);
                    next = some.next();
                    while let Some(y) = next.filter(|&y| y < last + r) {
                        last = y;
                        cells += 1;
                        next = some.next();
                    }
                    let end = (last + SIDE).min(self.h);
                    // Few cells far apart are cheaper as the kernel says:
                    // the sums look further and cost about `STEP` weights a
                    // row.
                    const STEP: usize = 24;
                    let taps = self.kernel.len();
                    let more = 2 * (margin - r) * taps;
                    if more + (end - first + 2 * margin) * STEP > cells * SIDE * taps {
                        for y in (first..end).step_by(SIDE).filter(|&y| wanted(x, y)) {
                            self.exact(strip, y / SIDE, &put);
                        }
                        continue;
                    }
                    self.halves(
                        strip,
                        first.saturating_sub(margin - r),
                        (end + margin - r).min(self.h),
                    );
                    // SAFETY: AVX2 is present; what is looked at around these
                    // rows is done.
                    unsafe {
                        avx2::steps(
                            self.half.at(strip, 0),
                            self.h,
                            first..end,
                            &self.kernel,
                            &plan,
                            |y, row| put(x, y, &row[..n]),
                        );
                    }
                }
            });
            return;
        }
        // Strips of cells: what is made along x is used soon.
        const DOWN: usize = 16;
        let (across, down) = (self.half.state.len() / self.half.down, self.half.down);
        let blocks = down.div_ceil(DOWN);
        each(across * blocks, workers, |i| {
            let (strip, block) = (i / blocks, i % blocks);
            for cell in block * DOWN..((block + 1) * DOWN).min(down) {
                if wanted(strip * SIDE, cell * SIDE) {
                    self.exact(strip, cell, &put);
                }
            }
        });
    }

    /// [`Blur::packed`] of one cell, by the kernel alone.
    fn exact(&self, strip: usize, cell: usize, put: &impl Fn(usize, usize, &[u32])) {
        let (x, y) = (strip * SIDE, cell * SIDE);
        let mut out = [0.0f32; SIDE * ROW];
        self.along_y(strip, cell, &mut out, ROW);
        let n = SIDE.min(self.w - x);
        for (k, row) in out.chunks_exact(ROW).enumerate().take(self.h - y) {
            let mut px = [0; SIDE];
            super::frame::packs(row, &mut px);
            put(x, y + k, &px[..n]);
        }
    }
}

/// The blur of a whole picture with a short kernel: `get(y, x, row)` writes
/// the `C` numbers of the pixels from (x, y) on, `put(y, x, blurred, out)`
/// takes them again.
///
/// # Safety
/// `T` is made of numbers, and `put` writes all of `out`.
pub unsafe fn blurred<const C: usize, T: Copy + Send>(
    (w, h): (usize, usize),
    kernel: &[f32],
    workers: usize,
    get: impl Fn(usize, usize, &mut [f32]) + Sync,
    put: impl Fn(usize, usize, &[f32], &mut [T]) + Sync,
) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(w * h);
    // A tile and the rows around it fit into the second-level cache.
    let (tw, th) = (256, 96);
    let r = kernel.len() / 2;
    let to = Shared(out.as_mut_ptr());
    let across = w.div_ceil(tw);
    each(across * h.div_ceil(th), workers, |i| {
        let (x0, y0) = (i % across * tw, i / across * th);
        let (cw, ch) = (tw.min(w - x0), th.min(h - y0));
        let n = cw * C;
        with_scratch((ch + 2 * r + 1) * n + (cw + 2 * r) * C, |all| {
            let (line, rows) = all.split_at_mut((cw + 2 * r) * C);
            let (sums, rows) = rows.split_at_mut(n);
            let shape = Shape {
                across: n,
                rows: 1,
                from: 0,
                to: 0,
            };
            // Pixels of the line that are in the picture.
            let (a, b) = (x0.saturating_sub(r), (x0 + cw + r).min(w));
            let pad = (a + r - x0) * C;
            let mut last = usize::MAX;
            for k in 0..ch + 2 * r {
                let y = (y0 + k).saturating_sub(r).min(h - 1);
                if y == last {
                    rows.copy_within((k - 1) * n..k * n, k * n);
                    continue;
                }
                last = y;
                let end = pad + (b - a) * C;
                get(y, a, &mut line[pad..end]);
                for i in (0..pad).rev() {
                    line[i] = line[i + C];
                }
                for i in end..line.len() {
                    line[i] = line[i - C];
                }
                weigh(line, C, kernel, &mut rows[k * n..][..n], shape);
            }
            for k in 0..ch {
                weigh(&rows[k * n..], n, kernel, sums, shape);
                // SAFETY: this tile's pixels.
                put(y0 + k, x0, sums, unsafe { to.part((y0 + k) * w + x0, cw) });
            }
        });
    });
    out.set_len(w * h);
    out
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::super::frame::avx2::{apart, whole};
    use super::{with_scratch, Eight, Plan, Rgb, Shape, ROW, SIDE};
    use std::arch::x86_64::*;

    /// The steps of a strip after the pass along x, eight pixels at a time:
    /// `put(y, pixels)` for the rows `ys` of `height`. See [`Plan`].
    ///
    /// # Safety
    /// Needs AVX2, and the rows up to [`Plan::margin`] around `ys`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn steps(
        rows: *const f32,
        height: usize,
        ys: std::ops::Range<usize>,
        kernel: &[f32],
        plan: &Plan,
        mut put: impl FnMut(usize, &[u32; SIDE]),
    ) {
        let h = ys.len();
        let (d, margin, r) = (plan.every, plan.margin(), kernel.len() / 2);
        let tall = h + 2 * margin;
        // Sums at the rows (s - reach - 1) d, and those of the sums at
        // (s - 1) d.
        let knots = (h - 1) / d + 4;
        let sums = knots + 2 * plan.reach();
        let need = (tall + sums + knots + h) * ROW;
        with_scratch(need, |all| {
            let (all, found) = all.split_at_mut((tall + sums + knots) * ROW);
            let (lines, all) = all.split_at_mut(tall * ROW);
            let (near, far) = all.split_at_mut(sums * ROW);
            let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
            let mut most = _mm256_setzero_ps();
            let mut odd = _mm256_setzero_ps();
            for (k, line) in lines.chunks_exact_mut(ROW).enumerate() {
                let y = (ys.start + k).saturating_sub(margin).min(height - 1);
                let row = rows.add(y * ROW);
                for (i, o) in line.chunks_exact_mut(8).enumerate() {
                    let v = _mm256_loadu_ps(row.add(8 * i));
                    _mm256_storeu_ps(o.as_mut_ptr(), v);
                    let v = _mm256_and_ps(v, abs);
                    odd = _mm256_or_ps(odd, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
                    most = _mm256_max_ps(most, v);
                }
            }
            let mut m = [0.0f32; 8];
            _mm256_storeu_ps(m.as_mut_ptr(), most);
            let mut m = m.iter().fold(0.0f32, |a, &v| a.max(v));
            if _mm256_movemask_ps(odd) != 0 {
                // With something that is not a number, all are in doubt.
                m = f32::INFINITY;
            }
            let slack = m * (plan.bound + tall as f32 * plan.drift);
            weigh(
                lines[(margin - (plan.reach() + 1) * d - (2 * d - 1)) * ROW..].as_ptr(),
                ROW,
                &plan.near,
                near.as_mut_ptr(),
                Shape {
                    across: ROW,
                    rows: sums,
                    from: d * ROW,
                    to: ROW,
                },
            );
            weigh(
                near.as_ptr(),
                ROW,
                &plan.far,
                far.as_mut_ptr(),
                Shape {
                    across: ROW,
                    rows: knots,
                    from: ROW,
                    to: ROW,
                },
            );
            // The plain sum over the kernel's length.
            let mut sum = [_mm256_setzero_ps(); 3];
            for k in margin - r..margin + r {
                for (i, s) in sum.iter_mut().enumerate() {
                    *s = _mm256_add_ps(*s, _mm256_loadu_ps(lines.as_ptr().add(k * ROW + 8 * i)));
                }
            }
            let end = _mm256_set1_ps(plan.end);
            let slack = _mm256_set1_ps(slack);
            // Vectors in doubt, weighed eight together.
            let mut open = [0usize; 8];
            let mut n = 0;
            let from = lines.as_ptr().add((margin - r) * ROW);
            let found = found.as_mut_ptr().cast::<i32>();
            let close = |open: &[usize; 8], n: usize| {
                let sums = eight(from, kernel, open);
                for (at, s) in open.iter().zip(sums).take(n) {
                    _mm256_storeu_si256(found.add(*at).cast(), whole(s));
                }
            };
            for y in 0..h {
                let knot = far.as_ptr().add(y / d * ROW);
                let w = plan.spline[y % d].map(|w| _mm256_set1_ps(w));
                for (i, s) in sum.iter_mut().enumerate() {
                    let at = y * ROW + 8 * i;
                    let line = |k: usize| _mm256_loadu_ps(lines.as_ptr().add(k * ROW + 8 * i));
                    *s = _mm256_add_ps(*s, line(y + margin + r));
                    let part =
                        |b: usize| _mm256_mul_ps(w[b], _mm256_loadu_ps(knot.add(b * ROW + 8 * i)));
                    let v = _mm256_add_ps(
                        _mm256_add_ps(part(0), part(1)),
                        _mm256_add_ps(part(2), part(3)),
                    );
                    let v = _mm256_add_ps(v, _mm256_mul_ps(*s, end));
                    let (lo, hi) = (
                        whole(_mm256_sub_ps(v, slack)),
                        whole(_mm256_add_ps(v, slack)),
                    );
                    *s = _mm256_sub_ps(*s, line(y + margin - r));
                    _mm256_storeu_si256(found.add(at).cast(), lo);
                    // The steps are the same if they are at both ends.
                    let sure = _mm256_and_si256(
                        _mm256_cmpeq_epi32(lo, hi),
                        _mm256_castps_si256(_mm256_cmp_ps::<_CMP_ORD_Q>(v, slack)),
                    );
                    if _mm256_movemask_epi8(sure) != -1 {
                        open[n] = at;
                        n += 1;
                        if n == 8 {
                            close(&open, n);
                            n = 0;
                        }
                    }
                }
            }
            if n > 0 {
                close(&open, n);
            }
            for y in 0..h {
                let v = [0, 1, 2].map(|i| {
                    _mm256_castsi256_ps(_mm256_loadu_si256(found.add(y * ROW + 8 * i).cast()))
                });
                let [r, g, b] = apart(v).map(|v| _mm256_castps_si256(v));
                let mut px = [0u32; SIDE];
                let v = _mm256_or_si256(
                    _mm256_or_si256(r, _mm256_slli_epi32::<8>(g)),
                    _mm256_slli_epi32::<16>(b),
                );
                _mm256_storeu_si256(px.as_mut_ptr().cast(), v);
                put(ys.start + y, &px);
            }
        });
    }

    /// The kernel over three numbers in the rows of a strip.
    ///
    /// # Safety
    /// Needs AVX2 and these rows.
    #[target_feature(enable = "avx2")]
    pub unsafe fn one(src: *const f32, kernel: &[f32]) -> [f32; 3] {
        let three = _mm_setr_epi32(-1, -1, -1, 0);
        let mut acc = _mm_setzero_ps();
        for (k, kw) in kernel.iter().enumerate() {
            let v = _mm_maskload_ps(src.add(k * ROW), three);
            acc = _mm_add_ps(acc, _mm_mul_ps(v, _mm_broadcast_ss(kw)));
        }
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), acc);
        [out[0], out[1], out[2]]
    }

    /// Rows and columns exchanged.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn turned(v: [__m256; 8]) -> [__m256; 8] {
        let lo = |a, b| _mm256_unpacklo_ps(a, b);
        let hi = |a, b| _mm256_unpackhi_ps(a, b);
        let (a, b, c, d) = (
            lo(v[0], v[2]),
            hi(v[0], v[2]),
            lo(v[1], v[3]),
            hi(v[1], v[3]),
        );
        let (e, f, g, h) = (
            lo(v[4], v[6]),
            hi(v[4], v[6]),
            lo(v[5], v[7]),
            hi(v[5], v[7]),
        );
        let near = [lo(a, c), hi(a, c), lo(b, d), hi(b, d)];
        let far = [lo(e, g), hi(e, g), lo(f, h), hi(f, h)];
        std::array::from_fn(|i| {
            if i < 4 {
                _mm256_permute2f128_ps::<0x20>(near[i], far[i])
            } else {
                _mm256_permute2f128_ps::<0x31>(near[i - 4], far[i - 4])
            }
        })
    }

    /// The first `n` pixels (whole eights) of eight rows.
    ///
    /// # Safety
    /// Needs AVX2 and as many pixels in all of them.
    #[target_feature(enable = "avx2")]
    pub unsafe fn to_band(rows: &[&[Rgb]; SIDE], to: &mut [Eight], n: usize) {
        for i in (0..3 * n).step_by(8) {
            let v = std::array::from_fn(|k| unsafe {
                _mm256_loadu_ps(rows[k].as_ptr().cast::<f32>().add(i))
            });
            for (k, v) in turned(v).into_iter().enumerate() {
                _mm256_store_ps(to.as_mut_ptr().add(i + k).cast(), v);
            }
        }
    }

    /// A cell's rows of numbers.
    ///
    /// # Safety
    /// Needs AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn from_band(v: &[Eight], out: &mut [f32]) {
        assert!(v.len() == ROW && out.len() == SIDE * ROW);
        for i in (0..ROW).step_by(8) {
            let v = std::array::from_fn(|k| unsafe { _mm256_load_ps(v[i + k].0.as_ptr()) });
            for (k, v) in turned(v).into_iter().enumerate() {
                _mm256_storeu_ps(out.as_mut_ptr().add(k * ROW + i), v);
            }
        }
    }

    /// The kernel over the rows from `at[i]` numbers after `src` on.
    ///
    /// # Safety
    /// Needs AVX2 and all of those rows.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn eight(src: *const f32, kernel: &[f32], at: &[usize; 8]) -> [__m256; 8] {
        let mut acc = [_mm256_setzero_ps(); 8];
        let from = at.map(|a| src.add(a));
        for (k, kw) in kernel.iter().enumerate() {
            let kw = _mm256_broadcast_ss(kw);
            for (a, from) in acc.iter_mut().zip(from) {
                *a = _mm256_add_ps(*a, _mm256_mul_ps(_mm256_loadu_ps(from.add(k * ROW)), kw));
            }
        }
        acc
    }

    /// `R` rows of `V` vectors.
    ///
    /// # Safety
    /// Needs AVX2 and the memory that [`super::weigh`] checks.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn block<const V: usize, const R: usize>(
        src: *const f32,
        step: usize,
        kernel: &[f32],
        out: *mut f32,
        (from, to): (usize, usize),
    ) {
        let mut acc = [[_mm256_setzero_ps(); V]; R];
        let mut src = src;
        for kw in kernel {
            let kw = _mm256_broadcast_ss(kw);
            for (j, acc) in acc.iter_mut().enumerate() {
                for (i, a) in acc.iter_mut().enumerate() {
                    let v = _mm256_loadu_ps(src.add(j * from + 8 * i));
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(v, kw));
                }
            }
            src = src.add(step);
        }
        for (j, acc) in acc.iter().enumerate() {
            for (i, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(out.add(j * to + 8 * i), *a);
            }
        }
    }

    /// Four numbers in each of four rows.
    ///
    /// # Safety
    /// As [`block`].
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fours<const R: usize>(
        src: *const f32,
        step: usize,
        kernel: &[f32],
        out: *mut f32,
        (from, to): (usize, usize),
    ) {
        let mut acc = [_mm_setzero_ps(); R];
        let mut src = src;
        for kw in kernel {
            let kw = _mm_broadcast_ss(kw);
            for (j, a) in acc.iter_mut().enumerate() {
                *a = _mm_add_ps(*a, _mm_mul_ps(_mm_loadu_ps(src.add(j * from)), kw));
            }
            src = src.add(step);
        }
        for (j, a) in acc.iter().enumerate() {
            _mm_storeu_ps(out.add(j * to), *a);
        }
    }

    /// Four numbers in each of eight rows, two rows in a vector.
    ///
    /// # Safety
    /// As [`block`].
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pairs(
        src: *const f32,
        step: usize,
        kernel: &[f32],
        out: *mut f32,
        (from, to): (usize, usize),
    ) {
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut src = src;
        for kw in kernel {
            let kw = _mm256_broadcast_ss(kw);
            for (j, a) in acc.iter_mut().enumerate() {
                let two = src.add(2 * j * from);
                let v = _mm256_castps128_ps256(_mm_loadu_ps(two));
                let v = _mm256_insertf128_ps::<1>(v, _mm_loadu_ps(two.add(from)));
                *a = _mm256_add_ps(*a, _mm256_mul_ps(v, kw));
            }
            src = src.add(step);
        }
        for (j, a) in acc.iter().enumerate() {
            _mm_storeu_ps(out.add(2 * j * to), _mm256_castps256_ps128(*a));
            _mm_storeu_ps(out.add((2 * j + 1) * to), _mm256_extractf128_ps::<1>(*a));
        }
    }

    /// `R` rows of three vectors, each made of the lines `ROW` numbers apart
    /// from its own on: a line is read once for all of them, and that is a
    /// little faster than [`block`].
    ///
    /// # Safety
    /// Needs AVX2, `kernel.len() + R - 1` lines, more weights than rows, and
    /// room for the rows `to` numbers apart.
    #[target_feature(enable = "avx2")]
    unsafe fn lines<const R: usize>(src: *const f32, kernel: &[f32], out: *mut f32, to: usize) {
        let n = kernel.len();
        let mut acc = [[_mm256_setzero_ps(); 3]; R];
        let mut add = |m: usize, rows: std::ops::Range<usize>| {
            let line: [__m256; 3] =
                std::array::from_fn(|v| unsafe { _mm256_loadu_ps(src.add(m * ROW + 8 * v)) });
            for j in rows {
                let kw = unsafe { _mm256_broadcast_ss(kernel.get_unchecked(m - j)) };
                for (a, l) in acc[j].iter_mut().zip(line) {
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(l, kw));
                }
            }
        };
        for m in 0..R - 1 {
            add(m, 0..m + 1);
        }
        for m in R - 1..n {
            add(m, 0..R);
        }
        for m in n..n + R - 1 {
            add(m, m + 1 - n..R);
        }
        for (j, a) in acc.iter().enumerate() {
            for (v, a) in a.iter().enumerate() {
                _mm256_storeu_ps(out.add(j * to + 8 * v), *a);
            }
        }
    }

    /// # Safety
    /// As [`block`].
    #[target_feature(enable = "avx2")]
    pub unsafe fn weigh(src: *const f32, step: usize, kernel: &[f32], out: *mut f32, s: Shape) {
        if (step, s.from, s.across) == (ROW, ROW, ROW) && kernel.len() >= 8 {
            let mut j = 0;
            while j < s.rows {
                let (src, out) = (src.add(j * ROW), out.add(j * s.to));
                match s.rows - j {
                    1 => lines::<1>(src, kernel, out, s.to),
                    2 | 4 => lines::<2>(src, kernel, out, s.to),
                    _ => lines::<3>(src, kernel, out, s.to),
                }
                j += match s.rows - j {
                    1 => 1,
                    2 | 4 => 2,
                    _ => 3,
                };
            }
            return;
        }
        let gaps = (s.from, s.to);
        let mut j = 0;
        while s.across == 4 && j + 8 <= s.rows {
            pairs(src.add(j * s.from), step, kernel, out.add(j * s.to), gaps);
            j += 8;
        }
        while j < s.rows {
            // Twelve sums at a time keep the adders busy.
            let four = s.rows - j >= 4 && s.across < 96;
            let (src, out) = (src.add(j * s.from), out.add(j * s.to));
            let mut i = 0;
            macro_rules! run {
                ($n:expr, $f:expr) => {
                    while i + $n <= s.across {
                        $f(src.add(i), step, kernel, out.add(i), gaps);
                        i += $n;
                    }
                };
            }
            if four {
                run!(24, block::<3, 4>);
                run!(8, block::<1, 4>);
                run!(4, fours::<4>);
                j += 4;
            } else {
                run!(96, block::<12, 1>);
                run!(24, block::<3, 1>);
                run!(8, block::<1, 1>);
                run!(4, fours::<1>);
                j += 1;
            }
            for r in 0..if four { 4 } else { 1 } {
                for i in i..s.across {
                    let mut a = 0.0f32;
                    for (k, kw) in kernel.iter().enumerate() {
                        a += *src.add(r * s.from + i + k * step) * kw;
                    }
                    *out.add(r * s.to + i) = a;
                }
            }
        }
    }
}
