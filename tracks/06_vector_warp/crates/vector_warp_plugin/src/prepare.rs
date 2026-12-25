//! Everything that is computed pixel by pixel from the picture before the
//! regions are looked for, in one walk over its rows: the smoothing (see
//! `denoise`), the colour bin that decides each pixel's label, the colour
//! sums of the bins, and the brightness for the thin-line test.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::par_rows;

use super::denoise::Weights;
use super::kernels::{self as k, PAD};
use super::quantize::{frac_bits, BINS};

pub struct Prepared {
    /// 1 + the colour bin that decides each opaque pixel's label (of the
    /// smoothed picture if there is a radius, else of the picture itself);
    /// 0 for transparent pixels.
    pub bins: Vec<u32>,
    /// With a radius: the bins that occur in `bins`.
    pub used: Vec<AtomicBool>,
    /// The bins (+ 1) of the picture itself, rising, with the exact sums of
    /// their pixels' clamped colours and their number of pixels. The sums are
    /// only valid if `grain` is set.
    pub tally: Vec<(u32, [f64; 4])>,
    /// Every clamped colour value is a multiple of 2^-grain (`None`: unknown).
    pub grain: Option<u32>,
    /// Every opaque pixel's colour is within 0..1.
    pub unit: bool,
    /// Brightness, NaN where transparent (if asked for).
    pub luma: Vec<f32>,
    /// The smoothed picture (if asked for).
    pub smoothed: Option<Image>,
}

/// What a worker keeps between blocks of rows. The sums are exact, so it does
/// not matter which worker adds which rows.
struct Tally {
    slot: Vec<u32>,
    keys: Vec<u32>,
    sums: Vec<[f64; 4]>,
    n: usize,
    grain: Option<u32>,
    unit: bool,
}

impl Tally {
    fn new() -> Self {
        Self {
            slot: vec![0; BINS + 1],
            keys: Vec::new(),
            sums: Vec::new(),
            n: 0,
            grain: Some(0),
            unit: true,
        }
    }

    fn row(&mut self, px: &[[f32; 4]], planes: &[f32], s: usize, flags: u32, bins: &[u32]) {
        let w = px.len();
        if self.keys.len() < self.n + w {
            let room = (self.n + w) * 2;
            self.keys.resize(room, 0);
            self.sums.resize(room, [0.0; 4]);
        }
        if flags & k::WIDE != 0 {
            // The sums need clamped colours: fall back to the raster order.
            self.unit = false;
            self.grain = None;
        }
        if let Some(q) = self.grain {
            if !k::row_is_multiple(planes, s, w, pow2(q)) {
                let most = px
                    .iter()
                    .filter(|p| p[3] >= 0.5)
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .map(|v| frac_bits(v.max(0.0)))
                    .fold(q, u32::max);
                self.grain = (most <= 53).then_some(most);
            }
        }
        if self.unit {
            let (keys, sums) = (&mut self.keys, &mut self.sums);
            self.n = k::tally_row(px, bins, &mut self.slot, keys, sums, self.n);
        } else {
            for &b in bins.iter().filter(|&&b| b != 0) {
                let mut i = self.slot[b as usize] as usize;
                if i == 0 {
                    self.keys[self.n] = b;
                    self.sums[self.n] = [0.0; 4];
                    self.n += 1;
                    i = self.n;
                    self.slot[b as usize] = i as u32;
                }
                self.sums[i - 1][3] += 1.0;
            }
        }
    }
}

fn pow2(q: u32) -> f32 {
    f32::from_bits((127 + q) << 23)
}

/// A buffer whose rows the blocks below write, each its own.
struct Rows<T>(*mut T);
unsafe impl<T: Send> Sync for Rows<T> {}

impl<T> Rows<T> {
    /// # Safety
    /// The range must be inside the buffer and nobody else's.
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self, at: usize, n: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(at), n)
    }
}

/// Walk over the picture. `radius` is that of the smoothing (0 = none, at
/// most `PAD`).
pub fn prepare(
    input: &Image,
    radius: usize,
    want_luma: bool,
    want_image: bool,
    workers: usize,
) -> Prepared {
    let (w, h) = (input.width, input.height);
    let n = w * h;
    let smooth = (radius > 0).then(|| Weights::new(radius));
    let mut luma: Vec<f32> = Vec::with_capacity(if want_luma { n } else { 0 });
    let mut image: Vec<[f32; 4]> = Vec::with_capacity(if want_image { n } else { 0 });
    let (luma_rows, image_rows) = (Rows(luma.as_mut_ptr()), Rows(image.as_mut_ptr()));
    let used: Vec<AtomicBool> = if smooth.is_some() {
        (0..=BINS).map(|_| AtomicBool::new(false)).collect()
    } else {
        Vec::new()
    };
    let spare: Mutex<Vec<Tally>> = Mutex::new(Vec::new());
    let mut bins: Vec<u32> = Vec::with_capacity(n);
    // Every block filters `radius` rows above and below it once more, so the
    // blocks must not be small.
    let block = if workers == 1 {
        h.max(1)
    } else {
        h.div_ceil(ae_plugin_kit::pool::pieces(workers))
            .max(4 * radius)
    };
    let s = k::stride(w);
    par_rows(
        &mut bins.spare_capacity_mut()[..n],
        w,
        block,
        workers,
        |first, rows| {
            // SAFETY: same layout; every element is written before it is read.
            let bins = unsafe {
                std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast::<u32>(), rows.len())
            };
            let end = first + bins.len() / w;
            let mut tally = spare
                .lock()
                .expect("no panic while held")
                .pop()
                .unwrap_or_else(Tally::new);
            let mut planes = vec![0.0f32; 4 * s];
            let mut own = vec![0u32; w];
            // A row of the block itself, in planes: its brightness and sums.
            let mut own_row = |y: usize, planes: &[f32], flags: u32, bins: &[u32]| {
                if want_luma {
                    // SAFETY: row `y` belongs to this block; there is room.
                    k::luma_row(planes, s, unsafe { luma_rows.get(y * w, w) });
                }
                tally.row(&input.pixels[y * w..][..w], planes, s, flags, bins);
            };
            if let Some(weights) = &smooth {
                let mut filter = weights.band(first, h, s, w);
                let mut done = vec![0.0f32; 4 * s];
                let mut next = first.saturating_sub(radius);
                for (y, line) in (first..end).zip(bins.chunks_mut(w)) {
                    while next <= (y + radius).min(h - 1) {
                        let px = &input.pixels[next * w..][..w];
                        let flags = k::split_row(px, &mut planes, s);
                        if (first..end).contains(&next) {
                            k::bins_row(&planes, s, &mut own);
                            own_row(next, &planes, flags, &own);
                        }
                        filter.push(next, &planes, flags);
                        next += 1;
                    }
                    filter.pull(y, &mut done);
                    k::bins_row(&done, s, line);
                    for &b in line.iter() {
                        if !used[b as usize].load(Ordering::Relaxed) {
                            used[b as usize].store(true, Ordering::Relaxed);
                        }
                    }
                    if want_image {
                        // SAFETY: as above.
                        let out = unsafe { image_rows.get(y * w, w) };
                        for (x, o) in out.iter_mut().enumerate() {
                            *o = std::array::from_fn(|c| done[c * s + PAD + x]);
                        }
                    }
                }
            } else {
                for (y, line) in (first..end).zip(bins.chunks_mut(w)) {
                    let px = &input.pixels[y * w..][..w];
                    let flags = k::split_row(px, &mut planes, s);
                    k::bins_row(&planes, s, line);
                    own_row(y, &planes, flags, line);
                    if want_image {
                        // SAFETY: as above.
                        unsafe { image_rows.get(y * w, w) }.copy_from_slice(px);
                    }
                }
            }
            spare.lock().expect("no panic while held").push(tally);
        },
    );
    // SAFETY: the blocks cover every row and wrote all of it.
    unsafe {
        bins.set_len(n);
        luma.set_len(if want_luma { n } else { 0 });
        image.set_len(if want_image { n } else { 0 });
    }
    let parts = spare.into_inner().expect("no panic while held");
    let unit = parts.iter().all(|p| p.unit);
    let grain = parts
        .iter()
        .try_fold(0u32, |q, p| p.grain.map(|g| q.max(g)));
    Prepared {
        bins,
        used,
        tally: merge(parts),
        grain,
        unit,
        luma,
        smoothed: want_image.then(|| Image::new(w, h, image)),
    }
}

fn merge(parts: Vec<Tally>) -> Vec<(u32, [f64; 4])> {
    let mut parts = parts.into_iter();
    let Some(mut all) = parts.next() else {
        return Vec::new();
    };
    all.keys.truncate(all.n);
    all.sums.truncate(all.n);
    for p in parts {
        for (&b, v) in p.keys[..p.n].iter().zip(&p.sums) {
            let i = all.slot[b as usize] as usize;
            if i == 0 {
                all.keys.push(b);
                all.sums.push(*v);
                all.slot[b as usize] = all.keys.len() as u32;
            } else {
                for (a, b) in all.sums[i - 1].iter_mut().zip(v) {
                    *a += b;
                }
            }
        }
    }
    let mut out: Vec<(u32, [f64; 4])> = all.keys.into_iter().zip(all.sums).collect();
    out.sort_unstable_by_key(|e| e.0);
    out
}
