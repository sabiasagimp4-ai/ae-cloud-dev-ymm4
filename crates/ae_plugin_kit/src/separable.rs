//! Separable convolution with clamped edges, for long kernels.
//!
//! Every output sample is `((0 + s0*k0) + s1*k1) + ...` in kernel
//! order, in f32 without fused operations. Vector width, blocking and
//! worker count change the speed only, never a bit of the result.

use crate::pool;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Numbers computed side by side: three AVX registers for each of four
/// output lines keep both adders busy, and a tall kernel's lines still
/// fit the first-level cache.
const LANES: usize = 24;

#[derive(Clone, Copy)]
#[repr(align(32))]
struct Line([f32; LANES]);

thread_local! {
    /// Working lines kept by every thread: with a fresh allocation per
    /// filter the threads queue up for the system's page tables.
    static SCRATCH: RefCell<Vec<Line>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` with `n` lines of any content.
fn with_lines<R>(n: usize, f: impl FnOnce(&mut [Line]) -> R) -> R {
    // Taken out meanwhile, in case `f` filters something itself.
    let mut lines = SCRATCH.take();
    if lines.len() < n {
        lines.resize(n, Line([0.0; LANES]));
    }
    let r = f(&mut lines[..n]);
    SCRATCH.set(lines);
    r
}

/// Convolves a `w x h` image with `kernel` (odd length) along x, then
/// along y; samples outside the image repeat the edge.
pub fn convolve_clamped<const C: usize>(
    img: &[[f32; C]],
    w: usize,
    h: usize,
    kernel: &[f32],
    workers: usize,
) -> Vec<[f32; C]> {
    assert_eq!(img.len(), w * h);
    // SAFETY: arrays of floats.
    unsafe { convolve_map(w, h, kernel, workers, |i| img[i], |v| v) }
}

/// [`convolve_clamped`] of the image `get(pixel index)`, returning
/// `put(result)` for every pixel: what comes before and after the filter
/// without extra passes over memory.
///
/// # Safety
/// `T` must be valid for any bit pattern (see [`crate::parallel::new_rows`]).
pub unsafe fn convolve_map<const C: usize, T: Copy + Send>(
    w: usize,
    h: usize,
    kernel: &[f32],
    workers: usize,
    get: impl Fn(usize) -> [f32; C] + Sync,
    put: impl Fn([f32; C]) -> T + Sync,
) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(w * h);
    let to = Shared(out.as_mut_ptr());
    convolve_spans(
        w,
        h,
        kernel,
        workers,
        |y, x, span| {
            for (i, v) in span.iter_mut().enumerate() {
                *v = get(y * w + x + i);
            }
        },
        |y, x, span| {
            for (i, v) in span.iter().enumerate() {
                // SAFETY: inside the image; every pixel comes once.
                unsafe { to.at(y * w + x + i).write(put(*v)) };
            }
        },
    );
    out.set_len(w * h);
    out
}

/// [`convolve_clamped`] of an image that `fill(y, x, pixels)` computes from
/// (x, y) on, `pixels.len()` at a time. `emit(y, x, results)` receives the
/// result in pieces of up to `24 / C` pixels, each pixel once and from any
/// thread. `fill` may be asked for a pixel more than once.
pub fn convolve_spans<const C: usize>(
    w: usize,
    h: usize,
    kernel: &[f32],
    workers: usize,
    fill: impl Fn(usize, usize, &mut [[f32; C]]) + Sync,
    emit: impl Fn(usize, usize, &[[f32; C]]) + Sync,
) {
    assert_eq!(kernel.len() % 2, 1, "the kernel needs a centre");
    assert!(C > 0 && LANES.is_multiple_of(C));
    if w == 0 || h == 0 {
        return;
    }
    let r = kernel.len() / 2;
    // Pixels side by side in a line.
    let per = LANES / C;
    // Between the passes the image is kept as strips of `per` columns,
    // one line per row and `r` repeated ones above and below: what the
    // second pass reads, in order.
    let strips = w.div_ceil(per);
    if r <= TILE_RADIUS {
        return convolve_tiles(w, h, kernel, workers.max(1), fill, emit);
    }
    let tall = h + 2 * r;
    let workers = workers.max(1);
    let mut tmp = along_x(w, h, kernel, r, workers, fill);
    let mid = Shared(tmp.as_mut_ptr());
    // Along y: every strip in one go.
    let next = AtomicUsize::new(0);
    pool::run(workers.min(strips), &|_| loop {
        let strip = next.fetch_add(1, Ordering::Relaxed);
        if strip >= strips {
            break;
        }
        let x0 = strip * per;
        let n = per.min(w - x0);
        // SAFETY: this thread's strip, whose rows are written.
        unsafe {
            for y in 0..r {
                *mid.at(strip * tall + y) = *mid.at(strip * tall + r);
                *mid.at(strip * tall + r + h + y) = *mid.at(strip * tall + r + h - 1);
            }
            let lines = std::slice::from_raw_parts(mid.at(strip * tall), tall);
            weigh(lines, kernel, |y, line| emit(y, x0, &pixels(line)[..n]));
        }
    });
}

/// The pixels of a line of numbers.
#[inline(always)]
fn pixels<const C: usize>(line: &[f32; LANES]) -> &[[f32; C]] {
    line.as_chunks().0
}

/// The first pass: strips of `LANES / C` columns, one line per row with
/// room for `pad` lines above and below, which are not written yet (the
/// length of the vector is 0 if there are any).
fn along_x<const C: usize>(
    w: usize,
    h: usize,
    kernel: &[f32],
    pad: usize,
    workers: usize,
    fill: impl Fn(usize, usize, &mut [[f32; C]]) + Sync,
) -> Vec<Line> {
    let (r, per, tall) = (kernel.len() / 2, LANES / C, h + 2 * pad);
    let strips = w.div_ceil(per);
    let mut tmp: Vec<Line> = Vec::with_capacity(strips * tall);
    let mid = Shared(tmp.as_mut_ptr());
    let next = AtomicUsize::new(0);
    // `per` rows at a time, one line per column.
    pool::run(workers.min(h.div_ceil(per)), &|_| {
        let mut row = vec![[0.0f32; C]; w];
        with_lines(w + 2 * r, |lines| {
            loop {
                let y0 = next.fetch_add(per, Ordering::Relaxed);
                if y0 >= h {
                    break;
                }
                let count = per.min(h - y0);
                for y in 0..count {
                    fill(y0 + y, 0, &mut row);
                    for (line, v) in lines[r..r + w].iter_mut().zip(&row) {
                        line.0[y * C..][..C].copy_from_slice(v);
                    }
                }
                let (first, last) = (lines[r], lines[r + w - 1]);
                lines[..r].fill(first);
                lines[r + w..].fill(last);
                weigh(lines, kernel, |x, line| {
                    let (strip, at) = (x / per, x % per * C);
                    for y in 0..count {
                        // SAFETY: inside the strip; rows y0.. belong to this
                        // thread. No reference to unwritten memory is made.
                        unsafe {
                            let to = mid.at(strip * tall + pad + y0 + y) as *mut f32;
                            std::ptr::copy_nonoverlapping(line.as_ptr().add(y * C), to.add(at), C);
                        }
                    }
                });
            }
        })
    });
    // SAFETY: inside the allocation; afterwards every line but the
    // padding is written.
    unsafe {
        // The part of the last strip beyond the image.
        let rest = strips * per - w;
        if rest > 0 {
            for y in 0..h {
                let to = mid.at((strips - 1) * tall + pad + y) as *mut f32;
                std::ptr::write_bytes(to.add((per - rest) * C), 0, rest * C);
            }
        }
        if pad == 0 {
            tmp.set_len(strips * tall);
        }
    }
    tmp
}

/// A convolution whose second pass runs only for the pixels asked for:
/// the same numbers as [`convolve_clamped`], for about half the time if
/// a few percent of the pixels are needed.
pub struct Sampled<const C: usize> {
    lines: Vec<Line>,
    kernel: Vec<f32>,
    w: usize,
    h: usize,
}

impl<const C: usize> Sampled<C> {
    pub fn new(
        w: usize,
        h: usize,
        kernel: Vec<f32>,
        workers: usize,
        get: impl Fn(usize) -> [f32; C] + Sync,
    ) -> Self {
        assert_eq!(kernel.len() % 2, 1, "the kernel needs a centre");
        assert!(C > 0 && LANES.is_multiple_of(C));
        let lines = if w * h == 0 {
            Vec::new()
        } else {
            along_x(w, h, &kernel, 0, workers.max(1), |y, x, span| {
                for (i, v) in span.iter_mut().enumerate() {
                    *v = get(y * w + x + i);
                }
            })
        };
        Self {
            lines,
            kernel,
            w,
            h,
        }
    }

    /// The result at pixel `i`.
    pub fn at(&self, i: usize) -> [f32; C] {
        let (x, y, per, r) = (i % self.w, i / self.w, LANES / C, self.kernel.len() / 2);
        let strip = &self.lines[x / per * self.h..][..self.h];
        let mut acc = [0.0f32; C];
        for (k, &kw) in self.kernel.iter().enumerate() {
            let line = &strip[(y + k).saturating_sub(r).min(self.h - 1)].0[x % per * C..][..C];
            for (a, v) in acc.iter_mut().zip(line) {
                *a += v * kw;
            }
        }
        acc
    }
}

/// Largest radius for which [`convolve_tiles`] is worth its overlap.
const TILE_RADIUS: usize = 24;

/// [`convolve_spans`] for short kernels: both passes of a tile run in the
/// second-level cache, so that memory only sees the input and the output.
/// The rows shared by two tiles are computed twice.
fn convolve_tiles<const C: usize>(
    w: usize,
    h: usize,
    kernel: &[f32],
    workers: usize,
    fill: impl Fn(usize, usize, &mut [[f32; C]]) + Sync,
    emit: impl Fn(usize, usize, &[[f32; C]]) + Sync,
) {
    let r = kernel.len() / 2;
    let per = LANES / C;
    let (tw, th) = (40 * per, (4 * r).clamp(64, 160));
    let (across, down) = (w.div_ceil(tw), h.div_ceil(th));
    let next = AtomicUsize::new(0);
    let tall = th + 2 * r;
    pool::run(workers.min(across * down), &|_| {
        let mut row = vec![[0.0f32; C]; tw + 2 * r];
        with_lines(tw + 2 * r + tall * 40, |lines| {
            let (lines, mid) = lines.split_at_mut(tw + 2 * r);
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= across * down {
                    break;
                }
                let (x0, y0) = (i % across * tw, i / across * th);
                let (cw, ch) = (tw.min(w - x0), th.min(h - y0));
                // The columns read, and how many lie beyond the image.
                let (left, right) = (x0.saturating_sub(r), (x0 + cw + r).min(w));
                let before = left + r - x0;
                // Line k of `mid` is row y0 - r + k, repeated beyond the image.
                let (top, end) = (y0.saturating_sub(r), (y0 + ch + r).min(h));
                let line_of = |y: usize| y + r - y0;
                for y1 in (top..end).step_by(per) {
                    let count = per.min(end - y1);
                    let lines = &mut lines[..cw + 2 * r];
                    for y in 0..count {
                        let row = &mut row[..right - left];
                        fill(y1 + y, left, row);
                        for (line, v) in lines[before..].iter_mut().zip(&*row) {
                            line.0[y * C..][..C].copy_from_slice(v);
                        }
                    }
                    let last = before + right - left;
                    let (a, b) = (lines[before], lines[last - 1]);
                    lines[..before].fill(a);
                    lines[last..].fill(b);
                    weigh(lines, kernel, |x, line| {
                        let strip = &mut mid[x / per * tall + line_of(y1)..][..count];
                        for (y, o) in strip.iter_mut().enumerate() {
                            o.0[x % per * C..][..C].copy_from_slice(&line[y * C..][..C]);
                        }
                    });
                }
                for (s, strip) in mid
                    .chunks_exact_mut(tall)
                    .take(cw.div_ceil(per))
                    .enumerate()
                {
                    let (a, b) = (line_of(top), line_of(end));
                    let (first, last) = (strip[a], strip[b - 1]);
                    strip[..a].fill(first);
                    strip[b..].fill(last);
                    let x1 = x0 + s * per;
                    let n = per.min(w - x1);
                    weigh(&strip[..ch + 2 * r], kernel, |y, line| {
                        emit(y0 + y, x1, &pixels(line)[..n])
                    });
                }
            }
        })
    });
}

/// A buffer whose parts are written by different threads.
struct Shared<T>(*mut T);
// SAFETY: the users write disjoint parts.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    /// # Safety
    /// `i` must be inside the allocation.
    unsafe fn at(&self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// `put(i, sum over k of lines[i + k] * kernel[k])` for every `i`.
#[inline(always)]
fn weigh(lines: &[Line], kernel: &[f32], mut put: impl FnMut(usize, &[f32; LANES])) {
    let n = lines.len() + 1 - kernel.len();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        let mut i = 0;
        let mut out = [Line([0.0; LANES]); 4];
        while i + 4 <= n {
            // SAFETY: AVX is present; `lines` reaches the last sample.
            unsafe { four_lines(&lines[i..i + 3 + kernel.len()], kernel, &mut out) };
            for (j, o) in out.iter().enumerate() {
                put(i + j, &o.0);
            }
            i += 4;
        }
        for i in i..n {
            put(i, &one_line(&lines[i..], kernel));
        }
        return;
    }
    for i in 0..n {
        put(i, &one_line(&lines[i..], kernel));
    }
}

fn one_line(lines: &[Line], kernel: &[f32]) -> [f32; LANES] {
    let mut acc = [0.0f32; LANES];
    for (line, &kw) in lines.iter().zip(kernel) {
        for (a, v) in acc.iter_mut().zip(&line.0) {
            *a += v * kw;
        }
    }
    acc
}

/// Four consecutive outputs; every line read serves all of them.
///
/// # Safety
/// Needs AVX and `lines.len() == kernel.len() + 3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn four_lines(lines: &[Line], kernel: &[f32], out: &mut [Line; 4]) {
    use std::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_ps(); 3]; 4];
    let at = |m: usize, j: usize| _mm256_load_ps((lines.as_ptr().add(m) as *const f32).add(j * 8));
    let n = kernel.len();
    // Lines that only some of the outputs use.
    let some = |acc: &mut [[__m256; 3]; 4], m: usize| {
        for (o, a) in acc.iter_mut().enumerate() {
            if m >= o && m - o < n {
                let kw = _mm256_set1_ps(kernel[m - o]);
                for (j, a) in a.iter_mut().enumerate() {
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(at(m, j), kw));
                }
            }
        }
    };
    let full = 3..n.max(3);
    for m in 0..3 {
        some(&mut acc, m);
    }
    let k = kernel.as_ptr();
    for m in full.clone() {
        for (o, a) in acc.iter_mut().enumerate() {
            let kw = _mm256_broadcast_ss(&*k.add(m - o));
            for (j, a) in a.iter_mut().enumerate() {
                *a = _mm256_add_ps(*a, _mm256_mul_ps(at(m, j), kw));
            }
        }
    }
    for m in full.end..n + 3 {
        some(&mut acc, m);
    }
    for (o, a) in out.iter_mut().zip(&acc) {
        for (j, a) in a.iter().enumerate() {
            _mm256_store_ps(o.0.as_mut_ptr().add(j * 8), *a);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_pixels_equal_the_whole_convolution() {
        for (w, h, r) in [(61, 40, 3), (24, 90, 30), (8, 8, 0), (130, 7, 12)] {
            let img: Vec<[f32; 3]> = (0..w * h)
                .map(|i| [0.3, 1.7, 0.9].map(|f| ((i * i) as f32 * f).sin()))
                .collect();
            let kernel: Vec<f32> = (0..2 * r + 1).map(|k| 0.01 + k as f32 * 0.003).collect();
            let whole = convolve_clamped(&img, w, h, &kernel, 3);
            let some = Sampled::new(w, h, kernel, 3, |i| img[i]);
            for (i, v) in whole.iter().enumerate() {
                assert_eq!(
                    some.at(i).map(f32::to_bits),
                    v.map(f32::to_bits),
                    "{w}x{h} r {r} at {i}"
                );
            }
        }
    }

    fn direct<const C: usize>(
        img: &[[f32; C]],
        w: usize,
        h: usize,
        kernel: &[f32],
    ) -> Vec<[f32; C]> {
        let r = kernel.len() as i64 / 2;
        let pass = |src: &[[f32; C]], sx: i64, sy: i64| -> Vec<[f32; C]> {
            (0..w * h)
                .map(|i| {
                    let mut acc = [0.0f32; C];
                    for (k, &kw) in kernel.iter().enumerate() {
                        let d = k as i64 - r;
                        let x = ((i % w) as i64 + d * sx).clamp(0, w as i64 - 1) as usize;
                        let y = ((i / w) as i64 + d * sy).clamp(0, h as i64 - 1) as usize;
                        for (a, v) in acc.iter_mut().zip(src[y * w + x]) {
                            *a += v * kw;
                        }
                    }
                    acc
                })
                .collect()
        };
        pass(&pass(img, 1, 0), 0, 1)
    }

    fn check<const C: usize>() {
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 1e7 - 0.5
        };
        for (w, h, len) in [
            (1, 1, 3),
            (5, 40, 31),
            (70, 9, 1),
            (131, 37, 25),
            (16, 16, 9),
            (29, 30, 3),
            (24, 6, 5),
            (150, 200, 91),
            (400, 170, 41),
            (500, 210, 49),
            (330, 70, 9),
        ] {
            let img: Vec<[f32; C]> = (0..w * h)
                .map(|_| std::array::from_fn(|_| next()))
                .collect();
            let kernel: Vec<f32> = (0..len).map(|_| next()).collect();
            let want = direct(&img, w, h, &kernel);
            for workers in [1, 3, 16] {
                let got = convolve_clamped(&img, w, h, &kernel, workers);
                assert!(
                    got.as_flattened()
                        .iter()
                        .zip(want.as_flattened())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{w}x{h} {len} {workers}"
                );
            }
        }
    }

    #[test]
    fn matches_the_direct_sum_bit_for_bit() {
        check::<1>();
        check::<3>();
        check::<4>();
    }
}
