//! Colour reduction: median cut on a 6-bit-per-channel histogram, refined by a
//! few weighted k-means rounds. Integer arithmetic only, fixed tie-breaks, no
//! randomness: the same input always gives the same palette and labels.
//!
//! Alpha is binary here: a pixel with alpha >= 0.5 is opaque and takes part in
//! the palette (so a colour hidden under alpha 0 never pulls it); the others
//! are `CLEAR`. RGB is clamped to 0..1 (HDR and negative values are not kept).

use std::sync::atomic::{AtomicBool, Ordering};

use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::for_each_row_chunk;

/// Label of the transparent region.
pub const CLEAR: u16 = u16::MAX;
pub const MAX_COLORS: usize = 256;

const BITS: u32 = 6;
const BINS: usize = 1 << (3 * BITS);
const KMEANS_ROUNDS: usize = 3;
/// Fixed-point scale of the integer centroids (bin centres are 0..255).
const FIX: i64 = 16;

pub struct Quantized {
    /// Palette index per pixel, or `CLEAR`.
    pub labels: Vec<u16>,
    /// Straight RGB of each palette entry (mean of its pixels).
    pub palette: Vec<[f32; 3]>,
}

fn clamp01(v: f32) -> f32 {
    if v > 0.0 {
        v.min(1.0)
    } else {
        0.0
    }
}

fn bin_of(rgb: [f32; 3]) -> usize {
    let q = |v: f32| ((clamp01(v) * 255.0 + 0.5) as usize) >> 2;
    (q(rgb[0]) << (2 * BITS)) | (q(rgb[1]) << BITS) | q(rgb[2])
}

fn chan(bin: u32, axis: usize) -> u32 {
    match axis {
        0 => (bin >> (2 * BITS)) & 63,
        1 => (bin >> BITS) & 63,
        _ => bin & 63,
    }
}

/// Bin centre per channel, fixed point.
fn centre(bin: u32) -> [i64; 3] {
    let c = |a| (((chan(bin, a) as i64) << 2) + 2) * FIX;
    [c(0), c(1), c(2)]
}

fn dist(a: [i64; 3], b: [i64; 3]) -> i64 {
    let d = |i: usize| (a[i] - b[i]) * (a[i] - b[i]);
    2 * d(0) + 4 * d(1) + 3 * d(2)
}

fn nearest(c: [i64; 3], centroids: &[[i64; 3]]) -> usize {
    let mut best = 0;
    let mut best_d = i64::MAX;
    for (i, k) in centroids.iter().enumerate() {
        let d = dist(c, *k);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

/// `bin_of + 1` of every pixel for which `take(p)` holds, else 0 (each pixel
/// on its own: the same for every worker count).
fn bins(image: &Image, workers: usize, take: impl Fn(usize) -> bool + Sync) -> Vec<u32> {
    let w = image.width.max(1);
    let mut out = vec![0u32; image.pixels.len()];
    for_each_row_chunk(&mut out, w, workers, |first_row, chunk| {
        let first = first_row * w;
        for (i, (b, px)) in chunk.iter_mut().zip(&image.pixels[first..]).enumerate() {
            if take(first + i) {
                *b = bin_of([px[0], px[1], px[2]]) as u32 + 1;
            }
        }
    });
    out
}

#[derive(Clone, Copy)]
struct Entry {
    bin: u32,
    count: u32,
}

/// A median-cut box. Its bounds and population stay valid until it splits.
struct ColorBox {
    start: usize,
    end: usize,
    axis: usize,
    population: u64,
    priority: u64,
}

impl ColorBox {
    fn new(entries: &[Entry], start: usize, end: usize) -> Self {
        let mut low = [63; 3];
        let mut high = [0; 3];
        let mut population = 0;
        for entry in &entries[start..end] {
            for a in 0..3 {
                let c = chan(entry.bin, a);
                low[a] = low[a].min(c);
                high[a] = high[a].max(c);
            }
            population += entry.count as u64;
        }
        let mut axis = 1;
        let mut best_range = 0;
        for a in [1, 0, 2] {
            let range = high[a] - low[a];
            if range > best_range {
                axis = a;
                best_range = range;
            }
        }
        let priority = if end - start >= 2 {
            population * (best_range as u64 + 1)
        } else {
            0
        };
        Self {
            start,
            end,
            axis,
            population,
            priority,
        }
    }
}

/// Give every opaque pixel of `image` the label of the nearest palette colour
/// (squared RGB distance; the lowest index on a tie). The palette is kept.
pub fn assign(q: &mut Quantized, image: &Image, workers: usize) {
    if q.palette.is_empty() {
        return;
    }
    // Pixels of the same 6-bit-per-channel bin share one answer (the nearest
    // palette colour to the bin centre), found once per bin that occurs, so a
    // big palette costs one search per distinct bin instead of one per pixel.
    let labels = &q.labels;
    let bins = bins(image, workers, |p| labels[p] != CLEAR);
    let used: Vec<AtomicBool> = (0..=BINS).map(|_| AtomicBool::new(false)).collect();
    let w = image.width.max(1);
    for_each_row_chunk(&mut vec![(); bins.len()], w, workers, |first_row, chunk| {
        for &b in &bins[first_row * w..][..chunk.len()] {
            if b != 0 && !used[b as usize].load(Ordering::Relaxed) {
                used[b as usize].store(true, Ordering::Relaxed);
            }
        }
    });
    let palette = &q.palette;
    let mut lut = vec![0u16; BINS];
    for_each_row_chunk(&mut lut, 1 << BITS, workers, |first_row, chunk| {
        let first = first_row << BITS;
        for (i, l) in chunk.iter_mut().enumerate() {
            let bin = first + i;
            if !used[bin + 1].load(Ordering::Relaxed) {
                continue;
            }
            let c = centre(bin as u32).map(|v| v as f32 / (255 * FIX) as f32);
            let mut best = (f32::INFINITY, 0usize);
            for (i, p) in palette.iter().enumerate() {
                let d = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                if d < best.0 {
                    best = (d, i);
                }
            }
            *l = best.1 as u16;
        }
    });
    for_each_row_chunk(&mut q.labels, w, workers, |first_row, chunk| {
        for (l, &b) in chunk.iter_mut().zip(&bins[first_row * w..]) {
            if b != 0 {
                *l = lut[b as usize - 1];
            }
        }
    });
}

/// Reduce `image` to at most `colors` colours.
pub fn quantize(image: &Image, colors: usize, workers: usize) -> Quantized {
    let colors = colors.clamp(1, MAX_COLORS);
    let n = image.width * image.height;
    let bins = bins(image, workers, |p| image.pixels[p][3] >= 0.5);
    // Bands of rows count side by side; whole-number counts add up the same
    // in any order.
    let w = image.width.max(1);
    let parts = bands(image.height, workers, |y0, y1| {
        let mut hist = vec![0u32; BINS + 1];
        for &b in &bins[y0 * w..y1 * w] {
            hist[b as usize] += 1;
        }
        hist
    });
    let mut hist = vec![0u32; BINS];
    for_each_row_chunk(&mut hist, 1 << BITS, workers, |first_row, chunk| {
        let first = (first_row << BITS) + 1;
        for part in &parts {
            for (h, &c) in chunk.iter_mut().zip(&part[first..]) {
                *h += c;
            }
        }
    });
    let mut entries: Vec<Entry> = hist
        .iter()
        .enumerate()
        .filter(|(_, c)| **c > 0)
        .map(|(b, c)| Entry {
            bin: b as u32,
            count: *c,
        })
        .collect();
    if entries.is_empty() {
        return Quantized {
            labels: vec![CLEAR; n],
            palette: Vec::new(),
        };
    }

    // Median cut. Only the two changed boxes need to rescan their entries.
    let mut boxes = vec![ColorBox::new(&entries, 0, entries.len())];
    while boxes.len() < colors {
        let Some((i, b)) = boxes.iter().enumerate().max_by_key(|(i, b)| {
            // The earliest box wins a tie, in the original box order.
            (b.priority, std::cmp::Reverse(*i))
        }) else {
            break;
        };
        if b.priority == 0 {
            break;
        }
        let (s, e, axis, pop) = (b.start, b.end, b.axis, b.population);
        entries[s..e].sort_unstable_by_key(|x| (chan(x.bin, axis), x.bin));
        let mut acc = 0u64;
        let mut m = s + 1;
        for (j, x) in entries[s..e].iter().enumerate() {
            acc += x.count as u64;
            if acc * 2 >= pop {
                m = s + j + 1;
                break;
            }
        }
        let m = m.clamp(s + 1, e - 1);
        boxes[i] = ColorBox::new(&entries, s, m);
        boxes.push(ColorBox::new(&entries, m, e));
    }

    let mut centroids: Vec<[i64; 3]> = boxes
        .iter()
        .map(|b| mean_centre(&entries[b.start..b.end]))
        .collect();

    // Weighted k-means on the histogram bins.
    let mut assign = vec![0usize; entries.len()];
    for round in 0..=KMEANS_ROUNDS {
        // Each bin on its own (integer distances): any split gives the same.
        let cs = &centroids;
        for_each_row_chunk(&mut assign, 1, workers, |first, chunk| {
            for (a, e) in chunk.iter_mut().zip(&entries[first..]) {
                *a = nearest(centre(e.bin), cs);
            }
        });
        if round == KMEANS_ROUNDS {
            break;
        }
        let mut sums = vec![[0i64; 3]; centroids.len()];
        let mut pops = vec![0i64; centroids.len()];
        for (a, e) in assign.iter().zip(&entries) {
            let c = centre(e.bin);
            for k in 0..3 {
                sums[*a][k] += c[k] * e.count as i64;
            }
            pops[*a] += e.count as i64;
        }
        for (i, c) in centroids.iter_mut().enumerate() {
            if pops[i] > 0 {
                for k in 0..3 {
                    c[k] = (sums[i][k] + pops[i] / 2) / pops[i];
                }
            }
        }
    }

    let mut lut = vec![0u16; BINS];
    for (a, e) in assign.iter().zip(&entries) {
        lut[e.bin as usize] = *a as u16;
    }

    // Labels, and the palette as the exact mean of each label's pixels
    // (f64 sums in raster order: deterministic, and a flat colour stays exact).
    let k = centroids.len();
    let mut sums = vec![[0f64; 3]; k];
    let mut counts = vec![0u64; k];
    let mut labels = vec![0u16; n];
    for_each_row_chunk(&mut labels, w, workers, |first_row, chunk| {
        for (l, &b) in chunk.iter_mut().zip(&bins[first_row * w..]) {
            *l = if b != 0 { lut[b as usize - 1] } else { CLEAR };
        }
    });
    palette_sums(image, &labels, workers, &mut sums, &mut counts);
    let palette = (0..k)
        .map(|l| {
            if counts[l] > 0 {
                let d = counts[l] as f64;
                [
                    (sums[l][0] / d) as f32,
                    (sums[l][1] / d) as f32,
                    (sums[l][2] / d) as f32,
                ]
            } else {
                let f = (255 * FIX) as f32;
                [
                    centroids[l][0] as f32 / f,
                    centroids[l][1] as f32 / f,
                    centroids[l][2] as f32 / f,
                ]
            }
        })
        .collect();
    Quantized { labels, palette }
}

/// The smallest `q` for which `v * 2^q` is a whole number (`v` finite, >= 0).
fn frac_bits(v: f32) -> u32 {
    if v == 0.0 {
        return 0;
    }
    let b = v.to_bits();
    let e = ((b >> 23) & 0xff) as i32;
    let (m, e) = if e == 0 {
        (b & 0x7f_ffff, 1)
    } else {
        ((b & 0x7f_ffff) | 0x80_0000, e)
    };
    // v = m * 2^(e - 150)
    (150 - e - m.trailing_zeros() as i32).max(0) as u32
}

/// `f(y0, y1)` for bands of rows `0..h`, in band order.
fn bands<T: Send>(h: usize, workers: usize, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let workers = workers.clamp(1, h.max(1));
    let per = h.div_ceil(workers).max(1);
    if workers == 1 {
        return vec![f(0, h)];
    }
    std::thread::scope(|scope| {
        let f = &f;
        let handles: Vec<_> = (0..h)
            .step_by(per)
            .map(|y0| scope.spawn(move || f(y0, (y0 + per).min(h))))
            .collect();
        ae_plugin_kit::scoped::join_all(handles)
    })
}

/// Per label: the sum of its pixels' clamped colours, added up in f64 in
/// raster order, and the pixel count.
///
/// When every value is a multiple of `2^-q` and no label has more than
/// `2^(53 - q)` pixels, every partial sum is exact in f64, so the raster-order
/// sum equals the whole-number sum of `v * 2^q`, which bands of rows may add
/// up side by side. (Pictures from 8- or 16-bit sources at sizes up to about
/// 4 megapixels qualify.) Otherwise the sum runs in raster order.
fn palette_sums(
    image: &Image,
    labels: &[u16],
    workers: usize,
    sums: &mut [[f64; 3]],
    counts: &mut [u64],
) {
    let (w, h) = (image.width, image.height);
    let k = sums.len();
    let px = |p: usize| {
        let v = image.pixels[p];
        [clamp01(v[0]), clamp01(v[1]), clamp01(v[2])]
    };
    // Every band adds up `v * 2^q` as whole numbers, raising its `q` (and
    // shifting what it has so far) when a value needs more bits; `None` once a
    // value needs more than 53.
    let parts = bands(h, workers, |y0, y1| {
        let mut q = 0u32;
        let mut n = vec![0u64; k];
        let mut s = vec![[0u64; 3]; k];
        let mut ok = true;
        for p in y0 * w..y1 * w {
            let l = labels[p];
            if l == CLEAR {
                continue;
            }
            let l = l as usize;
            n[l] += 1;
            if !ok {
                continue;
            }
            for (c, v) in px(p).into_iter().enumerate() {
                let f = frac_bits(v);
                if f > q {
                    if f > 53 {
                        ok = false;
                        break;
                    }
                    for e in s.iter_mut().flatten() {
                        *e = e.wrapping_shl(f - q);
                    }
                    q = f;
                }
                let scale = f32::from_bits((127 + q) << 23); // 2^q, exactly
                s[l][c] = s[l][c].wrapping_add((v * scale) as u64);
            }
        }
        (ok.then_some(q), n, s)
    });
    for (_, n, _) in &parts {
        for (c, m) in counts.iter_mut().zip(n) {
            *c += m;
        }
    }
    let q = parts
        .iter()
        .try_fold(0u32, |q, part| part.0.map(|b| q.max(b)));
    let exact = q.filter(|&q| q <= 53 && counts.iter().all(|&c| c <= 1u64 << (53 - q)));
    let Some(q) = exact else {
        for (p, &l) in labels.iter().enumerate() {
            if l != CLEAR {
                let rgb = px(p);
                for c in 0..3 {
                    sums[l as usize][c] += rgb[c] as f64;
                }
            }
        }
        return;
    };
    // Within the limits no band sum wrapped; bring them all to `q`.
    let unscale = f64::from_bits((1023 - q as u64) << 52); // 2^-q, exactly
    for l in 0..k {
        for c in 0..3 {
            let total: u64 = parts
                .iter()
                .map(|(b, _, s)| s[l][c] << (q - b.unwrap_or(0)))
                .sum();
            sums[l][c] = total as f64 * unscale;
        }
    }
}

fn mean_centre(entries: &[Entry]) -> [i64; 3] {
    let mut sum = [0i64; 3];
    let mut pop = 0i64;
    for e in entries {
        let c = centre(e.bin);
        for k in 0..3 {
            sum[k] += c[k] * e.count as i64;
        }
        pop += e.count as i64;
    }
    [
        (sum[0] + pop / 2) / pop,
        (sum[1] + pop / 2) / pop,
        (sum[2] + pop / 2) / pop,
    ]
}
