//! The ground of a painting: a blurred picture in steps of 1/255, made only
//! where it shows.

#[cfg(target_arch = "x86_64")]
use super::blur::{each, ROW};
use super::blur::{Bands, Blur, Shared, SIDE};
#[cfg(target_arch = "x86_64")]
use super::smooth::{Open, Smooth};
use super::{pack, Rgb, BARE};
use ae_plugin_kit::parallel::par_map;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

pub struct Ground<'a> {
    w: usize,
    h: usize,
    blur: Blur<'a>,
    /// Made when it is worth it.
    #[cfg(target_arch = "x86_64")]
    smooth: OnceLock<Option<Smooth>>,
    #[cfg(target_arch = "x86_64")]
    from: (&'a [Rgb], &'a Bands),
}

impl<'a> Ground<'a> {
    /// `bands` are of `src`.
    pub fn new(src: &'a [Rgb], bands: &'a Bands, kernel: Vec<f32>) -> Self {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = src;
        Self {
            w: bands.w,
            h: bands.h,
            #[cfg(target_arch = "x86_64")]
            smooth: OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            from: (src, bands),
            blur: Blur::new(bands, kernel),
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn smooth(&self, workers: usize) -> Option<&Smooth> {
        let (src, bands) = self.from;
        self.smooth
            .get_or_init(|| Smooth::new(src, bands, &self.blur.kernel, workers))
            .as_ref()
    }

    /// The painted colours at `xs` by `ys`, row by row, or the ground's: by
    /// the surface if it is worth to make it.
    pub fn grid(
        &self,
        px: &[u32],
        (xs, ys): (&[usize], &[usize]),
        surface: bool,
        workers: usize,
    ) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::with_capacity(xs.len() * ys.len());
        for &y in ys {
            out.extend(xs.iter().map(|&x| px[y * self.w + x]));
        }
        if !out.contains(&BARE) {
            return out;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = surface;
        #[cfg(target_arch = "x86_64")]
        if let Some(smooth) = surface.then(|| self.smooth(workers)).flatten() {
            let n = xs.len();
            let to = Shared(out.as_mut_ptr());
            let open = par_map(ys.len(), workers, |j| {
                // SAFETY: this row is this thread's.
                let out = unsafe { to.part(j * n, n) };
                let mut line = vec![0; self.w];
                for (&x, &o) in xs.iter().zip(out.iter()) {
                    line[x] = o;
                }
                let mut open = Vec::new();
                smooth.fill(ys[j], &mut line, &mut open);
                for (&x, o) in xs.iter().zip(out.iter_mut()) {
                    *o = line[x];
                }
                open
            })
            .concat();
            // SAFETY: every pixel comes once.
            self.settle(open, workers, |x, y, c| unsafe {
                if let (Ok(i), Ok(j)) = (xs.binary_search(&x), ys.binary_search(&y)) {
                    to.part(j * n + i, 1)[0] = c;
                }
            });
            return out;
        }
        let ground = self.blur.grid(xs, ys, workers);
        for (o, c) in out.iter_mut().zip(ground) {
            if *o == BARE {
                *o = pack(c);
            }
        }
        out
    }

    /// Which part of the picture nothing has been painted on.
    pub fn bare(px: &[u32], workers: usize) -> f64 {
        const PIECE: usize = 1 << 16;
        let count = |k: usize| {
            let some = px[k * PIECE..].iter().take(PIECE);
            some.fold(0u32, |n, &p| n + (p == BARE) as u32) as f64
        };
        let parts = par_map(px.len().div_ceil(PIECE), workers, count);
        parts.iter().sum::<f64>() / px.len() as f64
    }

    /// Puts the ground where nothing has been painted.
    pub fn fill(&self, px: &mut [u32], workers: usize) {
        let (w, h) = (self.w, self.h);
        // For every strip of cells: whether something of them shows.
        let shows = par_map(w.div_ceil(SIDE), workers, |strip| {
            let x = strip * SIDE;
            let row = |y: usize| &px[y * w + x..][..SIDE.min(w - x)];
            let bare = |y: usize| row(y).iter().fold(false, |any, &p| any | (p == BARE));
            (0..h)
                .step_by(SIDE)
                .map(|y| (y..(y + SIDE).min(h)).any(bare))
                .collect::<Vec<bool>>()
        });
        // The surface costs about `SURFACE` weights in vectors a pixel at
        // first and then something for every bare one; a few cells on their
        // own cost less, and so do most of the picture's.
        #[cfg(target_arch = "x86_64")]
        const SURFACE: usize = 15;
        #[cfg(target_arch = "x86_64")]
        let surface = Self::bare(px, workers) < 0.5 && {
            let reach = self.blur.radius().div_ceil(SIDE);
            let cells: usize = shows
                .iter()
                .map(|shows| {
                    let (mut sum, mut end) = (0, 0);
                    for y in (0..shows.len()).filter(|&y| shows[y]) {
                        let last = (y + reach + 1).min(shows.len());
                        sum += 1 + last - end.max(y.saturating_sub(reach));
                        end = last;
                    }
                    sum
                })
                .sum();
            cells * 3 * SIDE * self.blur.kernel.len() > w * h * SURFACE
        };
        #[cfg(target_arch = "x86_64")]
        if let Some(smooth) = surface.then(|| self.smooth(workers)).flatten() {
            const ROWS: usize = 16;
            let to = Shared(px.as_mut_ptr());
            let open = par_map(h.div_ceil(ROWS), workers, |b| {
                let mut open = Vec::new();
                for y in b * ROWS..(b * ROWS + ROWS).min(h) {
                    // SAFETY: this row is this thread's.
                    smooth.fill(y, unsafe { to.part(y * w, w) }, &mut open);
                }
                open
            })
            .concat();
            // SAFETY: every pixel comes once.
            self.settle(open, workers, |x, y, c| unsafe {
                let px = &mut to.part(y * w + x, 1)[0];
                if *px == BARE {
                    *px = c;
                }
            });
            return;
        }
        let to = Shared(px.as_mut_ptr());
        self.blur.packed(
            workers,
            |x, y| shows[x / SIDE][y / SIDE],
            |x, y, colours| {
                // SAFETY: every row of a cell comes once.
                let row = unsafe { to.part(y * w + x, SIDE.min(w - x)) };
                for (p, c) in row.iter_mut().zip(colours) {
                    if *p == BARE {
                        *p = *c;
                    }
                }
            },
        );
    }

    /// Decides the pixels that are in doubt by the blur itself; `put(x, y,
    /// steps)` may get others of their cells as well, every pixel once.
    #[cfg(target_arch = "x86_64")]
    fn settle(&self, open: Vec<Open>, workers: usize, put: impl Fn(usize, usize, u32) + Sync) {
        let strips = self.w.div_ceil(SIDE);
        let strip = |o: &Open| o.x as usize / SIDE;
        let mut first = vec![0usize; strips + 1];
        for o in &open {
            first[strip(o) + 1] += 1;
        }
        for s in 0..strips {
            first[s + 1] += first[s];
        }
        let mut next = first.clone();
        let mut sorted = open.clone();
        for o in open {
            let at = &mut next[strip(&o)];
            sorted[*at] = o;
            *at += 1;
        }
        let order: Vec<usize> = (0..strips).filter(|&s| first[s] < first[s + 1]).collect();
        each(order.len(), workers, |k| {
            let s = order[k];
            self.settle_strip(s, &sorted[first[s]..first[s + 1]], &put);
        });
    }

    #[cfg(target_arch = "x86_64")]
    fn settle_strip(&self, strip: usize, open: &[Open], put: &impl Fn(usize, usize, u32)) {
        let (h, r) = (self.h, self.blur.radius());
        // A whole cell costs as much as this many sums on their own.
        const MANY: u32 = 18;
        let mut count = vec![0u32; h.div_ceil(SIDE)];
        for o in open {
            count[o.y as usize / SIDE] += o.which.count_ones();
        }
        for (cell, &n) in count.iter().enumerate() {
            if n >= MANY {
                self.blur.exact(strip, cell, &|x, y, row: &[u32]| {
                    for (k, &c) in row.iter().enumerate() {
                        put(x + k, y, c);
                    }
                });
            }
        }
        let mut few: Vec<Open> = open.to_vec();
        few.retain(|o| count[o.y as usize / SIDE] < MANY);
        few.sort_unstable_by_key(|o| (o.x, o.y));
        // The bands of rows that the columns need after the pass along x.
        let bands = |o: &Open| {
            let y = o.y as usize;
            y.saturating_sub(r) / SIDE..(y + r).min(h - 1) / SIDE + 1
        };
        let column = |o: &Open, c: usize| o.x as usize % SIDE * 3 + c;
        let mut runs: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
        let mut all = vec![false; count.len()];
        for c in 0..3 {
            for o in few.iter().filter(|o| o.which >> c & 1 != 0) {
                let (at, need) = (column(o, c), bands(o));
                all[need.clone()].fill(true);
                match runs.last_mut() {
                    Some((last, run)) if *last == at && run.end >= need.start => run.end = need.end,
                    _ => runs.push((at, need)),
                }
            }
        }
        // The columns on their own, or the strip as a whole.
        let alone: usize = runs.iter().map(|r| r.1.len()).sum();
        let whole = all.iter().filter(|&&v| v).count();
        let mut columns = Vec::new();
        let mut place = vec![usize::MAX; 3 * SIDE];
        let single = alone < whole * 16;
        if single {
            let tall = count.len() * SIDE;
            columns.reserve_exact(tall * 3 * SIDE);
            for (at, _) in &runs {
                if place[*at] == usize::MAX {
                    place[*at] = columns.len();
                    columns.resize(columns.len() + tall, 0.0f32);
                }
            }
            // A few bands at a time, that most columns look at.
            for first in (0..count.len()).step_by(16) {
                for (at, run) in &runs {
                    let run = run.start.max(first)..run.end.min(first + 16);
                    if run.is_empty() {
                        continue;
                    }
                    let out = &mut columns[place[*at] + run.start * SIDE..][..run.len() * SIDE];
                    self.blur.column(strip * SIDE + at / 3, at % 3, run, out);
                }
            }
        } else {
            for o in &few {
                self.blur.halves(strip, o.y as usize, o.y as usize + 1);
            }
        }
        // Sums along y, some side by side.
        let mut found: Vec<u32> = few.iter().map(|o| o.px).collect();
        let sums: Vec<(usize, usize)> = (0..3)
            .flat_map(|c| (0..few.len()).map(move |i| (i, c)))
            .filter(|&(i, c)| few[i].which >> c & 1 != 0)
            .collect();
        for some in sums.chunks(8) {
            let mut at: [(*const f32, usize, usize); 8] = [(std::ptr::null(), 0, 0); 8];
            for (k, at) in at.iter_mut().enumerate() {
                let (i, c) = some[k.min(some.len() - 1)];
                let o = &few[i];
                *at = if single {
                    (columns[place[column(o, c)]..].as_ptr(), 1, o.y as usize)
                } else {
                    let row = self.blur.half_at(o.x as usize);
                    (row.wrapping_add(c), ROW, o.y as usize)
                };
            }
            // SAFETY: the rows around these pixels were made just now.
            let v = unsafe { along_y(&at, &self.blur.kernel, h) };
            for (&(i, c), v) in some.iter().zip(v) {
                let step = pack([v, 0.0, 0.0]);
                found[i] = found[i] & !(255 << (8 * c)) | step << (8 * c);
            }
        }
        for (o, px) in few.iter().zip(found) {
            put(o.x as usize, o.y as usize, px);
        }
    }
}

/// The kernel along y at eight places: where the column begins, from a row to
/// the next, and the row.
///
/// # Safety
/// The rows of the picture that the kernel covers can be read.
#[cfg(target_arch = "x86_64")]
unsafe fn along_y(at: &[(*const f32, usize, usize); 8], kernel: &[f32], h: usize) -> [f32; 8] {
    let r = kernel.len() / 2;
    let mut acc = [0.0f32; 8];
    if at.iter().all(|a| a.2 >= r && a.2 + r < h) {
        let from = at.map(|(p, step, y)| (p.add((y - r) * step), step));
        for (k, kw) in kernel.iter().enumerate() {
            for (a, (p, step)) in acc.iter_mut().zip(&from) {
                *a += *p.add(k * step) * kw;
            }
        }
        return acc;
    }
    for (k, kw) in kernel.iter().enumerate() {
        for (a, &(p, step, y)) in acc.iter_mut().zip(at) {
            *a += *p.add((y + k).saturating_sub(r).min(h - 1) * step) * kw;
        }
    }
    acc
}
