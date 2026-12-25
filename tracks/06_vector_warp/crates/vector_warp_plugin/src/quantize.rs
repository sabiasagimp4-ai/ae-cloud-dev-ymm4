//! Colour reduction: median cut on a 6-bit-per-channel histogram, refined by a
//! few weighted k-means rounds. Integer arithmetic only, fixed tie-breaks, no
//! randomness: the same input always gives the same palette and labels.
//!
//! Alpha is binary here: a pixel with alpha >= 0.5 is opaque and takes part in
//! the palette (so a colour hidden under alpha 0 never pulls it); the others
//! are `CLEAR`. RGB is clamped to 0..1 (HDR and negative values are not kept).

use std::sync::atomic::Ordering;

use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::{for_each_row_chunk, new_rows};

use super::kernels as k;
use super::prepare::Prepared;

/// Label of the transparent region.
pub const CLEAR: u16 = u16::MAX;
pub const MAX_COLORS: usize = 256;

const BITS: u32 = 6;
pub const BINS: usize = 1 << (3 * BITS);
const KMEANS_ROUNDS: usize = 3;
/// Fixed-point scale of the integer centroids (bin centres are 0..255).
const FIX: i64 = 16;

pub struct Quantized {
    /// Palette index per pixel, or `CLEAR`.
    pub labels: Vec<u16>,
    /// Straight RGB of each palette entry (mean of its pixels).
    #[allow(dead_code)]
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

/// The nearest palette colour (squared RGB distance; the lowest index on a
/// tie) to the centre of every bin that occurs. Pixels of the same
/// 6-bit-per-channel bin share one answer.
fn nearest_palette(p: &Prepared, palette: &[[f32; 3]], workers: usize) -> Vec<(u32, u16)> {
    let keys: Vec<u32> = (0..BINS as u32)
        .filter(|&b| p.used[b as usize + 1].load(Ordering::Relaxed))
        .collect();
    let to = k::Palette::new(palette.iter().copied(), 1e6);
    let mut best = vec![0u16; keys.len()];
    for_each_row_chunk(&mut best, 1, workers, |first, chunk| {
        for (l, &b) in chunk.iter_mut().zip(&keys[first..]) {
            let c = centre(b).map(|v| v as f32 / (255 * FIX) as f32);
            *l = to.nearest(c) as u16;
        }
    });
    keys.into_iter().zip(best).collect()
}

/// Reduce the prepared picture to at most `colors` colours. The palette is
/// that of the picture itself (`image`), so smoothing never changes a colour;
/// the smoothed picture only decides which colour each pixel gets.
pub fn quantize(p: &Prepared, image: &Image, colors: usize, workers: usize) -> Quantized {
    let colors = colors.clamp(1, MAX_COLORS);
    let n = image.width * image.height;
    let w = image.width.max(1);
    let mut entries: Vec<Entry> = p
        .tally
        .iter()
        .map(|(b, s)| Entry {
            bin: b - 1,
            count: s[3] as u32,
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
    let mut assign = vec![0u16; entries.len()];
    for round in 0..=KMEANS_ROUNDS {
        // Each bin on its own (integer distances): any split gives the same.
        let to = k::Centroids8::new(centroids.iter().map(|c| c.map(|v| v as i32)), 10_000);
        for_each_row_chunk(&mut assign, 1, workers, |first, chunk| {
            for (a, e) in chunk.iter_mut().zip(&entries[first..]) {
                *a = to.nearest(centre(e.bin).map(|v| v as i32)) as u16;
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
                sums[*a as usize][k] += c[k] * e.count as i64;
            }
            pops[*a as usize] += e.count as i64;
        }
        for (i, c) in centroids.iter_mut().enumerate() {
            if pops[i] > 0 {
                for k in 0..3 {
                    c[k] = (sums[i][k] + pops[i] / 2) / pops[i];
                }
            }
        }
    }

    // By bin + 1; transparent pixels have 0.
    let mut lut = vec![CLEAR; BINS + 1];
    for (a, e) in assign.iter().zip(&entries) {
        lut[e.bin as usize + 1] = *a;
    }

    // The palette is the exact mean of each label's pixels (f64 sums in
    // raster order: deterministic, and a flat colour stays exact).
    let k = centroids.len();
    let mut sums = vec![[0f64; 3]; k];
    let mut counts = vec![0u64; k];
    for (a, e) in assign.iter().zip(&entries) {
        counts[*a as usize] += e.count as u64;
    }
    // When every value is a multiple of `2^-q` and no label has more than
    // `2^(53 - q)` pixels, every partial sum is exact in f64, so the
    // raster-order sum equals the sum over the label's bins. (Pictures from 8-
    // or 16-bit sources at sizes up to about 4 megapixels qualify.)
    let exact = p.unit
        && p.grain
            .is_some_and(|q| q <= 53 && counts.iter().all(|&c| c <= 1u64 << (53 - q)));
    if exact {
        for (b, v) in &p.tally {
            let sum = &mut sums[lut[*b as usize] as usize];
            for c in 0..3 {
                sum[c] += v[c];
            }
        }
    } else {
        for v in image.pixels.iter().filter(|v| v[3] >= 0.5) {
            let rgb = [v[0], v[1], v[2]];
            let sum = &mut sums[lut[bin_of(rgb) + 1] as usize];
            for c in 0..3 {
                sum[c] += clamp01(rgb[c]) as f64;
            }
        }
    }
    let palette: Vec<[f32; 3]> = (0..k)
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
    if !p.used.is_empty() {
        for (b, l) in nearest_palette(p, &palette, workers) {
            lut[b as usize + 1] = l;
        }
    }
    let rows = image.height.div_ceil(ae_plugin_kit::pool::pieces(workers));
    // SAFETY: every element is written, none is read.
    let labels = unsafe {
        new_rows(n, w, rows, workers, |first_row, chunk| {
            for (l, &b) in chunk.iter_mut().zip(&p.bins[first_row * w..]) {
                *l = lut[b as usize];
            }
        })
    };
    Quantized { labels, palette }
}

/// The smallest `q` for which `v * 2^q` is a whole number (`v` finite, >= 0).
pub fn frac_bits(v: f32) -> u32 {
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
