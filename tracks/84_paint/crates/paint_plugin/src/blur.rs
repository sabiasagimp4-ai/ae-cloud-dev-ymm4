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
    /// Where the numbers for a filter are.
    static AT: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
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
pub const ROW: usize = 3 * SIDE;
/// Lumas of a finished cell, row by row; its colours are after them.
const LUMAS: usize = SIDE * SIDE;
/// As many numbers for each of its rows.
const DONE_ROW: usize = SIDE + ROW;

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
pub struct Eight([f32; SIDE]);

/// A picture in bands of eight rows: for every pixel along a band the eight
/// first numbers below each other, after them the same of the second and of
/// the third numbers. Along x that makes a filter's vectors aligned ones,
/// whatever pixel they start at, and next to each other.
pub struct Bands {
    pub w: usize,
    pub h: usize,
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
                    to[c * w + x] = Eight(rows.map(|row| row[x][c]));
                }
            }
        });
        // SAFETY: all bands were written.
        unsafe { data.set_len(n) };
        Self { w, h, data }
    }

    pub fn band(&self, band: usize) -> &[Eight] {
        &self.data[band * 3 * self.w..][..3 * self.w]
    }

    /// `kernel` along x at the pixel `x` of some bands, for the `V` colours
    /// from `first` on: `V` times eight numbers a band.
    #[inline(always)]
    fn columns<const V: usize>(
        &self,
        bands: std::ops::Range<usize>,
        x: usize,
        first: usize,
        kernel: &[f32],
        out: &mut [f32],
    ) {
        let r = kernel.len() / 2;
        assert!(out.len() >= bands.len() * V * SIDE && bands.end <= self.h.div_ceil(SIDE));
        assert!(x < self.w && first + V <= 3);
        let plane = self.w * SIDE;
        let from = &numbers(&self.data)[bands.start * 3 * plane..bands.end * 3 * plane];
        let at = |k: usize| first * plane + (x + k).saturating_sub(r).min(self.w - 1) * SIDE;
        AT.with_borrow_mut(|places| {
            places.clear();
            places.extend((0..kernel.len()).map(at));
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is present; the places are in every band.
                unsafe { avx2::columns::<V>(from, plane, places, kernel, out) };
                return;
            }
            let bands = from.chunks_exact(3 * plane);
            for (from, out) in bands.zip(out.chunks_exact_mut(V * SIDE)) {
                for (c, out) in out.chunks_exact_mut(SIDE).enumerate() {
                    out.fill(0.0);
                    for (&at, kw) in places.iter().zip(kernel) {
                        for (o, v) in out.iter_mut().zip(&from[c * plane + at..]) {
                            *o += v * kw;
                        }
                    }
                }
            }
        });
    }

    /// `kernel` along x for the pixels from `x` on of a band, as many as
    /// there are in `out`: for each the eight numbers of every colour. The
    /// ends of the rows are repeated.
    #[inline(always)]
    fn along_x(&self, band: usize, x: usize, kernel: &[f32], out: &mut [Eight]) {
        let (r, n) = (kernel.len() / 2, out.len() / 3);
        let len = n + 2 * r;
        let band = self.band(band);
        if x >= r && x - r + len <= self.w {
            strip(
                &numbers(band)[(x - r) * SIDE..],
                self.w * SIDE,
                kernel,
                numbers_mut(out),
            );
            return;
        }
        BAND.with_borrow_mut(|line| {
            line.clear();
            for plane in band.chunks_exact(self.w) {
                let at = |k: usize| (x + k).saturating_sub(r).min(self.w - 1);
                line.extend((0..len).map(|k| plane[at(k)]));
            }
            strip(numbers(line), len * SIDE, kernel, numbers_mut(out));
        });
    }
}

/// `out[8 (3 j + c) + i] = sum over k of src[c plane + 8 (j + k) + i] kernel[k]`.
fn strip(src: &[f32], plane: usize, kernel: &[f32], out: &mut [f32]) {
    let rows = out.len() / ROW;
    let need = (rows + kernel.len() - 1) * SIDE;
    assert!(rows > 0 && need <= plane && 2 * plane + need <= src.len());
    #[cfg(target_arch = "x86_64")]
    if kernel.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present; the lengths were checked.
        unsafe {
            avx2::rows(
                src.as_ptr(),
                (SIDE, plane),
                kernel,
                out.as_mut_ptr(),
                rows,
                ROW,
            )
        };
        return;
    }
    for (c, src) in src.chunks(plane).enumerate().take(3) {
        let shape = Shape {
            across: SIDE,
            rows,
            from: SIDE,
            to: ROW,
        };
        weigh(src, SIDE, kernel, &mut out[c * SIDE..], shape);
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

pub fn numbers(v: &[Eight]) -> &[f32] {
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
    pub kernel: Vec<f32>,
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

    pub fn radius(&self) -> usize {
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
    pub fn halves(&self, strip: usize, y0: usize, y1: usize) {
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
            let (lumas, colours) = out.split_at_mut(LUMAS);
            self.along_y(strip, cell, colours, ROW);
            // SAFETY: a colour is three numbers.
            let colours = unsafe { std::slice::from_raw_parts(colours.as_ptr().cast(), LUMAS) };
            super::frame::lumas(colours, lumas);
        });
    }

    /// Where the lumas of a pixel's cell are.
    #[inline(always)]
    fn lumas_at(&self, strip: usize, y: usize) -> *const f32 {
        self.done.at(strip, y / SIDE * SIDE)
    }

    /// The colour at a pixel; keeps its cell.
    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> Rgb {
        assert!(x < self.w && y < self.h);
        let strip = x / SIDE;
        self.cell(strip, y / SIDE);
        // SAFETY: the cell is done.
        unsafe {
            self.lumas_at(strip, y)
                .add(LUMAS + y % SIDE * ROW + x % SIDE * 3)
                .cast::<Rgb>()
                .read()
        }
    }

    /// Fetches what [`Blur::at`] and [`Blur::around`] would read near a place,
    /// if there is one: a stroke is mostly far from what was used last.
    #[inline(always)]
    pub fn fetch(&self, x: f64, y: f64) {
        #[cfg(target_arch = "x86_64")]
        if x >= 5.0 && y >= 5.0 && x < (self.w - 1) as f64 - 5.0 && y < (self.h - 1) as f64 - 5.0 {
            let (x, y) = (x as usize, y as usize);
            for strip in (x - 5) / SIDE..=(x + 5) / SIDE {
                let lumas = self.lumas_at(strip, y - 5);
                let (first, last) = ((y - 5) % SIDE / 2, ((y - 5) % SIDE + 10) / 2);
                for line in first..=last {
                    // Lumas of two rows; the next cell's are after the
                    // colours of this one.
                    let at = line / 4 * SIDE * DONE_ROW + line % 4 * 16;
                    // SAFETY: a hint, wherever it is.
                    unsafe {
                        std::arch::x86_64::_mm_prefetch::<3>(lumas.wrapping_add(at).cast());
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (x, y);
    }

    /// `kernel` over the lumas around the pixels right of (x, y), left of it,
    /// below and above it, first along x, then along y. At an edge that is
    /// the pixel itself, and the picture's edges are repeated.
    #[inline(always)]
    pub fn around(&self, x: usize, y: usize, kernel: &[f32; 9]) -> [f32; 4] {
        assert!(x < self.w && y < self.h);
        let strips = x.saturating_sub(5) / SIDE..=(x + 5).min(self.w - 1) / SIDE;
        let cells = y.saturating_sub(5) / SIDE..=(y + 5).min(self.h - 1) / SIDE;
        for strip in strips.clone() {
            for cell in cells.clone() {
                self.cell(strip, cell);
            }
        }
        #[cfg(target_arch = "x86_64")]
        if x >= 5
            && y >= 5
            && x + 5 < self.w
            && y + 5 < self.h
            && std::arch::is_x86_feature_detected!("avx2")
        {
            let first = (x - 5) / SIDE;
            // The third strip may be the second one again, unused.
            let strips = [first, first + 1, (x + 5) / SIDE];
            let rows = std::array::from_fn(|k| {
                let y = y - 5 + k;
                // SAFETY: the cells are done.
                strips.map(|s| unsafe { self.lumas_at(s, y).add(y % SIDE * SIDE) })
            });
            // SAFETY: AVX2 is present, and there are eight lumas each.
            return unsafe { avx2::around(&rows, (x - 5) % SIDE, kernel) };
        }
        // The 11 x 11 lumas; the last number of each row is 0.
        let mut lumas = [[0.0f32; 12]; 11];
        for (k, out) in lumas.iter_mut().enumerate() {
            for (i, o) in out[..11].iter_mut().enumerate() {
                let x = (x + i).saturating_sub(5).min(self.w - 1);
                let y = (y + k).saturating_sub(5).min(self.h - 1);
                // SAFETY: the cells are done.
                *o = unsafe { *self.lumas_at(x / SIDE, y).add(y % SIDE * SIDE + x % SIDE) };
            }
        }
        // Along x for the columns before, at and after x.
        let mut rows = [[0.0f32; 4]; 11];
        for (row, l) in rows.iter_mut().zip(&lumas) {
            for (k, &kw) in kernel.iter().enumerate() {
                for (a, v) in row.iter_mut().zip(&l[k..k + 4]) {
                    *a += v * kw;
                }
            }
        }
        let (l, r) = (x.saturating_sub(1), (x + 1).min(self.w - 1));
        let (up, dn) = (y.saturating_sub(1), (y + 1).min(self.h - 1));
        // The columns and the first rows of the four neighbours.
        let at = [
            (r + 1 - x, 1),
            (l + 1 - x, 1),
            (1, dn + 1 - y),
            (1, up + 1 - y),
        ];
        let mut near = [0.0f32; 4];
        for (k, &kw) in kernel.iter().enumerate() {
            for (a, (x, y)) in near.iter_mut().zip(at) {
                *a += rows[y + k][x] * kw;
            }
        }
        near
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
        // Some bands side by side keep the adders busy.
        const SOME: usize = 4;
        let mut rows = [0.0f32; SOME * ROW];
        let end = ys.end.div_ceil(SIDE);
        for first in (ys.start / SIDE..end).step_by(SOME) {
            let bands = first..(first + SOME).min(end);
            self.src
                .columns::<3>(bands.clone(), x, 0, &self.kernel, &mut rows);
            for (band, rows) in bands.zip(rows.chunks_exact(ROW)) {
                for y in (band * SIDE).max(ys.start)..((band + 1) * SIDE).min(ys.end) {
                    let k = y % SIDE;
                    let at = (y - ys.start) * to;
                    out[at..at + 4].copy_from_slice(&[rows[k], rows[8 + k], rows[16 + k], 0.0]);
                }
            }
        }
    }

    /// The pass along x of one colour at a column, for the rows of a range of
    /// bands.
    pub fn column(&self, x: usize, colour: usize, bands: std::ops::Range<usize>, out: &mut [f32]) {
        self.src.columns::<1>(bands, x, colour, &self.kernel, out);
    }

    /// The rows of a cell's strip after the pass along x: where row 0 of the
    /// pixel column `x` is, `ROW` numbers a row. Only the rows made sure of
    /// by [`Blur::halves`] may be read.
    pub fn half_at(&self, x: usize) -> *const f32 {
        // SAFETY: inside the allocation.
        unsafe { self.half.at(x / SIDE, 0).add(x % SIDE * 3) }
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
        each(self.h.div_ceil(32), workers, |b| {
            let y0 = 32 * b;
            let count = 32.min(self.h - y0);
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
    pub fn exact(&self, strip: usize, cell: usize, put: &impl Fn(usize, usize, &[u32])) {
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
pub use avx2::turned;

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

    /// The kernel over the vectors at the places `at` in `V` of the three
    /// planes of `plane` numbers that every band has.
    ///
    /// # Safety
    /// Needs AVX2, these numbers, and room for `V` vectors a band.
    #[target_feature(enable = "avx2")]
    pub unsafe fn columns<const V: usize>(
        src: &[f32],
        plane: usize,
        at: &[usize],
        kernel: &[f32],
        out: &mut [f32],
    ) {
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn some<const V: usize, const R: usize>(
            src: *const f32,
            plane: usize,
            at: &[usize],
            kernel: &[f32],
            out: *mut f32,
        ) {
            let mut acc = [[_mm256_setzero_ps(); V]; R];
            for (&at, kw) in at.iter().zip(kernel) {
                let kw = _mm256_broadcast_ss(kw);
                let src = src.add(at);
                for (j, acc) in acc.iter_mut().enumerate() {
                    for (i, a) in acc.iter_mut().enumerate() {
                        let v = _mm256_loadu_ps(src.add((3 * j + i) * plane));
                        *a = _mm256_add_ps(*a, _mm256_mul_ps(v, kw));
                    }
                }
            }
            for (j, acc) in acc.iter().enumerate() {
                for (i, a) in acc.iter().enumerate() {
                    _mm256_storeu_ps(out.add(8 * (j * V + i)), *a);
                }
            }
        }
        let n = src.len() / (3 * plane);
        let mut j = 0;
        while j < n {
            let (src, out) = (
                src.as_ptr().add(3 * j * plane),
                out.as_mut_ptr().add(j * V * 8),
            );
            j += match n - j {
                8.. if V == 1 => {
                    some::<V, 8>(src, plane, at, kernel, out);
                    8
                }
                4.. => {
                    some::<V, 4>(src, plane, at, kernel, out);
                    4
                }
                2.. => {
                    some::<V, 2>(src, plane, at, kernel, out);
                    2
                }
                _ => {
                    some::<V, 1>(src, plane, at, kernel, out);
                    1
                }
            };
        }
    }

    /// The sums of [`super::Blur::around`] inside the picture: `rows` are the
    /// eleven rows' lumas in three strips, the first one of them at `from`.
    ///
    /// # Safety
    /// Needs AVX2 and eight numbers at each place.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn around(rows: &[[*const f32; 3]; 11], from: usize, kernel: &[f32; 9]) -> [f32; 4] {
        // The lumas 0..8 and 4..12 of every row, so that four from any one
        // on are read from where they were written at once.
        let mut lumas = [[_mm256_setzero_ps(); 2]; 12];
        let turn = _mm256_add_epi32(
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
            _mm256_set1_epi32(from as i32),
        );
        let next = _mm256_castsi256_ps(_mm256_cmpgt_epi32(turn, _mm256_set1_epi32(7)));
        for (row, out) in rows.iter().zip(&mut lumas) {
            // The permutation looks at the lowest three bits only.
            let [a, b, c] =
                row.map(|p| unsafe { _mm256_permutevar8x32_ps(_mm256_loadu_ps(p), turn) });
            let (low, high) = (_mm256_blendv_ps(a, b, next), _mm256_blendv_ps(b, c, next));
            *out = [low, _mm256_permute2f128_ps::<0x21>(low, high)];
        }
        let lumas = lumas.as_ptr().cast::<f32>();
        // Along x for the columns before, at and after x, two rows at a time;
        // the last one is nobody's.
        let mut acc = [_mm256_setzero_ps(); 6];
        for (k, kw) in kernel.iter().enumerate() {
            let kw = _mm256_broadcast_ss(kw);
            let at = lumas.add(if k < 5 { k } else { k + 4 });
            for (j, a) in acc.iter_mut().enumerate() {
                let v = _mm256_castps128_ps256(_mm_loadu_ps(at.add(32 * j)));
                let v = _mm256_insertf128_ps::<1>(v, _mm_loadu_ps(at.add(32 * j + 16)));
                *a = _mm256_add_ps(*a, _mm256_mul_ps(v, kw));
            }
        }
        let rows: [__m128; 12] = std::array::from_fn(|j| {
            if j % 2 == 0 {
                _mm256_castps256_ps128(acc[j / 2])
            } else {
                _mm256_extractf128_ps::<1>(acc[j / 2])
            }
        });
        let mut near = _mm_setzero_ps();
        for (k, kw) in kernel.iter().enumerate() {
            // Right and left from the middle row, the middle ones of the
            // rows below and above.
            let sides = _mm_shuffle_ps::<0b00_00_00_10>(rows[k + 1], rows[k + 1]);
            let ends = _mm_unpacklo_ps(rows[k + 2], rows[k]);
            let v = _mm_shuffle_ps::<0b11_10_01_00>(sides, ends);
            near = _mm_add_ps(near, _mm_mul_ps(v, _mm_broadcast_ss(kw)));
        }
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), near);
        out
    }

    /// Rows and columns exchanged.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn turned(v: [__m256; 8]) -> [__m256; 8] {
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
        let w = to.len() / 3;
        for i in (0..3 * n).step_by(8) {
            let v = std::array::from_fn(|k| unsafe {
                _mm256_loadu_ps(rows[k].as_ptr().cast::<f32>().add(i))
            });
            for (k, v) in turned(v).into_iter().enumerate() {
                let (x, c) = ((i + k) / 3, (i + k) % 3);
                _mm256_store_ps(to.as_mut_ptr().add(c * w + x).cast(), v);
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

    /// `R` rows of three vectors, each made of the lines `step` numbers apart
    /// from its own on: a line is read once for all of them, and that is a
    /// little faster than [`block`]. The vectors of a line are `gap` numbers
    /// apart.
    ///
    /// # Safety
    /// Needs AVX2, `kernel.len() + R - 1` lines, more weights than rows, and
    /// room for the rows `to` numbers apart.
    #[target_feature(enable = "avx2")]
    unsafe fn lines<const R: usize>(
        src: *const f32,
        (step, gap): (usize, usize),
        kernel: &[f32],
        out: *mut f32,
        to: usize,
    ) {
        let n = kernel.len();
        let mut acc = [[_mm256_setzero_ps(); 3]; R];
        let mut add = |m: usize, rows: std::ops::Range<usize>| {
            let line: [__m256; 3] =
                std::array::from_fn(|v| unsafe { _mm256_loadu_ps(src.add(m * step + v * gap)) });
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

    /// Rows of [`lines`].
    ///
    /// # Safety
    /// As there.
    #[target_feature(enable = "avx2")]
    pub unsafe fn rows(
        src: *const f32,
        gaps: (usize, usize),
        kernel: &[f32],
        out: *mut f32,
        rows: usize,
        to: usize,
    ) {
        let mut j = 0;
        while j < rows {
            let (src, out) = (src.add(j * gaps.0), out.add(j * to));
            j += match rows - j {
                1 => {
                    lines::<1>(src, gaps, kernel, out, to);
                    1
                }
                2 | 4 => {
                    lines::<2>(src, gaps, kernel, out, to);
                    2
                }
                _ => {
                    lines::<3>(src, gaps, kernel, out, to);
                    3
                }
            };
        }
    }

    /// # Safety
    /// As [`block`].
    #[target_feature(enable = "avx2")]
    pub unsafe fn weigh(src: *const f32, step: usize, kernel: &[f32], out: *mut f32, s: Shape) {
        if (step, s.from, s.across) == (ROW, ROW, ROW) && kernel.len() >= 8 {
            rows(src, (ROW, 8), kernel, out, s.rows, s.to);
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
