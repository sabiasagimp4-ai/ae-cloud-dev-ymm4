//! Deterministic 2D tonal-art-map hatching, based on the round-9
//! `paper_effects_round9.py` prototype (Praun et al., 2001).
//!
//! The renderer uses the prototype's six tone thresholds, spacing, tensor
//! tangent field and bidirectional streamline walk. Its only intentional
//! raster difference is an integer Bresenham approximation of PIL's one-pixel
//! aliased line drawing. The RNG is the repository SplitMix64 stream seeded
//! with 9 + Seed rather than NumPy PCG64.

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::from_bgra8;
use ae_plugin_kit::image::finite_or_zero;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::imaging::{gaussian_kernel_ruled, KernelRadius};
use ae_plugin_kit::parallel::{
    new_rows, par_map, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering};

pub const SCALE_MIN: f32 = 0.25;
pub const SCALE_MAX: f32 = 8.0;
pub const MISREGISTRATION_MIN: f32 = 0.0;
pub const MISREGISTRATION_MAX: f32 = 8.0;
pub const SEED_MIN: i32 = -100_000;
pub const SEED_MAX: i32 = 100_000;

const THRESHOLDS: [f32; 6] = [0.82, 0.66, 0.50, 0.36, 0.22, 0.10];
const SPACINGS: [f32; 6] = [13.0, 12.0, 11.0, 10.0, 9.0, 8.0];
const LEVEL_ANGLES: [f32; 6] = [
    0.0,
    core::f32::consts::FRAC_PI_3,
    0.0,
    core::f32::consts::FRAC_PI_3,
    0.0,
    core::f32::consts::FRAC_PI_3,
];
const TANGENT_SIGMA: f32 = 1.5;
const TENSOR_SIGMA: f32 = 4.0;
const STEP: f32 = 1.6;
const MAX_STEPS: usize = 7;
const LIGHT_GRAD_MIN: f32 = 0.015;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Ink = 0,
    ColourPrint = 1,
}

impl Mode {
    pub const LABELS: [&'static str; 2] = ["Ink", "Colour Print"];
    pub const DEFAULT: Self = Self::Ink;

    /// AE popup values are 1-based.
    pub fn from_popup(value: i32) -> Self {
        if value == 2 {
            Self::ColourPrint
        } else {
            Self::Ink
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Multiplies the prototype's grid spacing and streamline step.
    pub scale: f32,
    /// Horizontal separation of the red and blue Colour Print plates, in px.
    pub misregistration: f32,
    /// Added to the prototype's base stream seed (9).
    pub seed: i32,
    pub mode: Mode,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            scale: 1.0,
            misregistration: 0.0,
            seed: 0,
            mode: Mode::Ink,
        }
    }
}

impl Params {
    fn sanitized(self) -> Self {
        let d = Self::default();
        let keep = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            scale: keep(self.scale, SCALE_MIN, SCALE_MAX, d.scale),
            misregistration: keep(
                self.misregistration,
                MISREGISTRATION_MIN,
                MISREGISTRATION_MAX,
                d.misregistration,
            ),
            seed: self.seed.clamp(SEED_MIN, SEED_MAX),
            mode: self.mode,
        }
    }
}

/// Workers for a `w x h` frame.
pub fn default_workers(w: usize, h: usize) -> usize {
    workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS)
}

/// SciPy reflect (half-sample symmetric), unlike reflect-101.
#[inline]
fn reflect_half_sample(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = (2 * n) as isize;
    let m = i.rem_euclid(period);
    if m < n as isize {
        m as usize
    } else {
        (period - 1 - m) as usize
    }
}

/// Rows a filter step makes at once; the rings below count in such bands.
const BAND: usize = 4;
/// Row length unit of the rings: the filters need no tails.
const PAD: usize = 16;

/// The last `cap` bands of an image that is computed from top to bottom.
struct Ring<'a> {
    data: &'a mut [f32],
    stride: usize,
    cap: usize,
}

impl<'a> Ring<'a> {
    /// Takes its memory off the front of `rest`.
    fn take(rest: &mut &'a mut [f32], stride: usize, cap: usize) -> Self {
        let (data, tail) = std::mem::take(rest).split_at_mut(cap * BAND * stride);
        *rest = tail;
        Self { data, stride, cap }
    }
    fn at(&self, y: usize) -> usize {
        y % (self.cap * BAND) * self.stride
    }
    fn row(&self, y: usize) -> &[f32] {
        &self.data[self.at(y)..][..self.stride]
    }
    fn row_mut(&mut self, y: usize) -> &mut [f32] {
        let at = self.at(y);
        &mut self.data[at..][..self.stride]
    }
    fn band_mut(&mut self, band: usize) -> &mut [f32] {
        let at = self.at(band * BAND);
        &mut self.data[at..][..BAND * self.stride]
    }
}

/// Bands kept of: tone, tone filtered along x, blurred tone, squared gradient
/// and the three tensor parts filtered along x.
const TONE: usize = 8;
const TONE_X: usize = 5;
const BLURRED: usize = 3;
const STEEP: usize = 5;
const TENSOR: usize = 9;

thread_local! {
    /// The rings' memory, kept by every thread between blocks and frames.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// `row[..w]` with the half-sample reflection on both sides, filtered.
fn filter_x(row: &[f32], w: usize, kernel: &[f32], line: &mut [f32], out: &mut [f32]) {
    let r = kernel.len() / 2;
    line[r..r + w].copy_from_slice(&row[..w]);
    for i in 0..r {
        line[i] = row[reflect_half_sample(i as isize - r as isize, w)];
        line[r + w + i] = row[reflect_half_sample((w + i) as isize, w)];
    }
    kernels::blur_h(&line[..out.len() + 2 * r], kernel, out);
}

/// The rows `band * BAND ..` of the filter along y over `ring`.
fn filter_y(ring: &Ring, band: usize, h: usize, kernel: &[f32], out: &mut [f32]) {
    let mut at = [0usize; 64];
    let at = &mut at[..kernel.len() + BAND - 1];
    let top = (band * BAND) as isize - (kernel.len() / 2) as isize;
    for (m, at) in at.iter_mut().enumerate() {
        // Rows below the image only go into output rows below it.
        *at = ring.at(reflect_half_sample(top + m as isize, h));
    }
    kernels::blur_v4(ring.data, at, kernel, out, ring.stride);
}

/// From this scale on the lines are so far apart that they touch only a few
/// pixels, whose directions are cheaper to compute when they are needed.
const SPARSE_SCALE: f32 = 1.25;

/// What the lines follow, side by side because it is sampled together.
struct Field {
    w: usize,
    h: usize,
    /// Tone, direction of the lines (x, y) and squared length of the blurred
    /// tone's gradient. If not `turned`, instead of the direction what it is
    /// computed from: the difference and twice the product of the tensor.
    pixels: Vec<[f32; 4]>,
    turned: bool,
}

/// The field of the image whose tones `tone_row(y, row)` gives. The filters
/// run as a stream of rows through small rings, so that nothing but the
/// result goes to memory: that of `pixels` if it has the size.
fn tangent_field(
    mut pixels: Vec<[f32; 4]>,
    w: usize,
    h: usize,
    turned: bool,
    workers: usize,
    tone_row: impl Fn(usize, &mut [f32]) + Sync,
) -> Field {
    let fine = gaussian_kernel_ruled(TANGENT_SIGMA as f64, KernelRadius::Sigma4Rounded);
    let wide = gaussian_kernel_ruled(TENSOR_SIGMA as f64, KernelRadius::Sigma4Rounded);
    // The rings' sizes belong to these radii.
    assert!(fine.len() / 2 <= 2 * BAND && wide.len() / 2 <= 4 * BAND);
    let stride = w.div_ceil(PAD) * PAD;
    let bands = h.div_ceil(BAND);
    let block = bands.div_ceil(workers).max(16) * BAND;
    let run = |y0: usize, out: &mut [[f32; 4]]| {
        let mut scratch = SCRATCH.take();
        let need = stride * BAND * (TONE + TONE_X + BLURRED + STEEP + 3 * TENSOR + 3)
            + 6 * (stride + 2 * PAD);
        if scratch.len() < need {
            scratch.resize(need, 0.0);
        }
        let mut rest = &mut scratch[..];
        let mut tone = Ring::take(&mut rest, stride, TONE);
        let mut tone_x = Ring::take(&mut rest, stride, TONE_X);
        let mut blurred = Ring::take(&mut rest, stride, BLURRED);
        let mut steep = Ring::take(&mut rest, stride, STEEP);
        let mut tensor: [Ring; 3] = std::array::from_fn(|_| Ring::take(&mut rest, stride, TENSOR));
        let (smooth, rest) = rest.split_at_mut(3 * BAND * stride);
        let (line, rest) = rest.split_at_mut(stride + 2 * PAD);
        let (products, _) = rest.split_at_mut(3 * (stride + 2 * PAD));

        let first = y0 / BAND;
        let last = (y0 + out.len() / w).div_ceil(BAND);
        let mut next_tensor = first.saturating_sub(4);
        let mut next_blurred = next_tensor.saturating_sub(1);
        let mut next_tone = next_blurred.saturating_sub(2);
        for band in first..last {
            while next_tensor < (band + 5).min(bands) {
                while next_blurred < (next_tensor + 2).min(bands) {
                    while next_tone < (next_blurred + 3).min(bands) {
                        for y in next_tone * BAND..((next_tone + 1) * BAND).min(h) {
                            tone_row(y, &mut tone.row_mut(y)[..w]);
                            filter_x(tone.row(y), w, &fine, line, tone_x.row_mut(y));
                        }
                        next_tone += 1;
                    }
                    let to = blurred.band_mut(next_blurred);
                    filter_y(&tone_x, next_blurred, h, &fine, to);
                    next_blurred += 1;
                }
                for y in next_tensor * BAND..((next_tensor + 1) * BAND).min(h) {
                    let up = blurred.row(y.saturating_sub(1));
                    let down = blurred.row((y + 1).min(h - 1));
                    let inside = y > 0 && y + 1 < h;
                    let dy = if inside { 0.5 } else { 1.0 };
                    let (xx, other) = products.split_at_mut(stride);
                    let (xy, yy) = other.split_at_mut(stride);
                    let mid = blurred.row(y);
                    kernels::gradient_products(up, mid, down, dy, w, xx, xy, yy, steep.row_mut(y));
                    for (part, ring) in [xx, xy, yy].into_iter().zip(&mut tensor) {
                        filter_x(part, w, &wide, line, ring.row_mut(y));
                    }
                }
                next_tensor += 1;
            }
            for (ring, to) in tensor.iter().zip(smooth.chunks_exact_mut(BAND * stride)) {
                filter_y(ring, band, h, &wide, to);
            }
            let (xx, other) = smooth.split_at(BAND * stride);
            let (xy, yy) = other.split_at(BAND * stride);
            for y in band * BAND..((band + 1) * BAND).min(h) {
                let at = (y - band * BAND) * stride..(y - band * BAND + 1) * stride;
                kernels::finish(
                    turned,
                    [&xx[at.clone()], &xy[at.clone()], &yy[at]],
                    tone.row(y),
                    steep.row(y),
                    &mut out[(y - y0) * w..][..w],
                );
            }
        }
        SCRATCH.set(scratch);
    };
    if pixels.len() == w * h {
        par_rows(&mut pixels, w, block, workers, run);
    } else {
        // SAFETY: every pixel of every row is written.
        pixels = unsafe { new_rows(w * h, w, block, workers, run) };
    }
    Field {
        w,
        h,
        pixels,
        turned,
    }
}

/// What a line of a tone level depends on besides the field.
struct Values {
    /// Lines start where the tone is below this.
    threshold: f32,
    /// Length of a step in pixels.
    step: f32,
    /// cos and sin of the angle to the tangent, unless it is 0.
    angle: Option<(f32, f32)>,
    /// Whether flat areas get no lines.
    gated: bool,
}

/// What the lines of one tone level have in common.
struct Level {
    /// Seeds per row, and in total.
    columns: usize,
    count: usize,
    /// Position of the level's first number in the random stream.
    first: u64,
    spacing: f32,
    xs: Vec<f32>,
    ys: Vec<f32>,
    values: Values,
}

fn grid(spacing: f32, end: usize) -> Vec<f32> {
    let mut v = Vec::new();
    let mut x = spacing * 0.5;
    while x < end as f32 {
        v.push(x);
        x += spacing;
    }
    v
}

/// The tone levels; `next` is the position in the random stream.
fn levels(w: usize, h: usize, scale: f32, next: &mut u64) -> Vec<Level> {
    (0..THRESHOLDS.len())
        .map(|k| {
            let spacing = SPACINGS[k] * scale;
            let (xs, ys) = (grid(spacing, w), grid(spacing, h));
            let angle = LEVEL_ANGLES[k];
            let (si, co) = ae_detmath::sin_cos(angle as f64);
            let count = xs.len() * ys.len();
            let first = *next;
            // One number for x and one for y per seed.
            *next += 2 * count as u64;
            Level {
                columns: xs.len(),
                count,
                first,
                spacing,
                xs,
                ys,
                values: Values {
                    threshold: THRESHOLDS[k],
                    step: STEP * scale,
                    angle: (angle != 0.0).then_some((co as f32, si as f32)),
                    gated: k == 0,
                },
            }
        })
        .collect()
}

impl Level {
    /// The seeds of the grid's `rows`, jittered. The stream has the x offsets
    /// of all rows first, then the y offsets.
    fn seeds(&self, rng: u64, rows: Range<usize>) -> [Vec<f32>; 2] {
        let reach = (self.spacing as f64) / 3.0;
        let state = |n: u64| rng.wrapping_add(n.wrapping_mul(GOLDEN));
        let mut seeds = [0; 2].map(|_| Vec::with_capacity(rows.len() * self.columns));
        for row in rows {
            let n = self.first + (row * self.columns) as u64;
            let mut at = self.xs.clone();
            kernels::jitter(&mut at, state(n), reach);
            seeds[0].extend_from_slice(&at);
            at.fill(self.ys[row]);
            kernels::jitter(&mut at, state(n + self.count as u64), reach);
            seeds[1].extend_from_slice(&at);
        }
        seeds
    }
}

/// What the state of a SplitMix64 stream grows by.
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// Rows of the frame that one job traces: the levels share the part of the
/// field that is in the cache.
const ROWS_PER_JOB: usize = 48;

/// Draws all levels of one plate into `paper`. Every line is a function of
/// its own seed and only sets bits, so the order of the lines does not matter.
fn trace_plate(field: &Field, levels: &[Level], rng: u64, paper: Paper, workers: usize) {
    par_map(field.h.div_ceil(ROWS_PER_JOB), workers, |job| {
        let rows = (job * ROWS_PER_JOB) as f32..((job + 1) * ROWS_PER_JOB) as f32;
        for level in levels {
            let from = level.ys.partition_point(|&y| y < rows.start);
            let to = level.ys.partition_point(|&y| y < rows.end);
            let [x, y] = level.seeds(rng, from..to);
            kernels::trace(field, &x, &y, &level.values, paper);
        }
    });
}

/// Where the lines are drawn: a byte per pixel with one bit per plate.
#[derive(Clone, Copy)]
struct Paper<'a> {
    mask: &'a [AtomicU8],
    w: usize,
    h: usize,
    /// How far to the right the plate is printed.
    shift: isize,
    bit: u8,
}

impl Paper<'_> {
    /// Whether the plate's pixel is on the plate and on the paper.
    #[inline(always)]
    fn has(&self, x: i32, y: i32) -> bool {
        let (w, h) = (self.w as i32, self.h as i32);
        (0..w).contains(&x) && (0..w).contains(&(x + self.shift as i32)) && (0..h).contains(&y)
    }

    /// The plate's pixel `(x, y)`, unless it is outside. While a plate is
    /// drawn all threads set the same bit and the others do not change, so
    /// two plain accesses do.
    #[inline(always)]
    fn dot(&self, x: i32, y: i32) {
        if self.has(x, y) {
            let m = &self.mask[y as usize * self.w + (x + self.shift as i32) as usize];
            m.store(m.load(Ordering::Relaxed) | self.bit, Ordering::Relaxed);
        }
    }

    /// Bresenham's line: an exact half-error advances both axes.
    fn line(&self, (mut x0, mut y0): (i32, i32), (x1, y1): (i32, i32)) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            self.dot(x0, y0);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let twice = 2 * err;
            if twice >= dy {
                err += dy;
                x0 += sx;
            }
            if twice <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }
}

/// The finished lines, waiting for the frame's alpha.
pub struct Drawing {
    w: usize,
    /// Per pixel, one bit per plate that has ink there.
    mask: Vec<AtomicU8>,
    /// The colour of every combination of plates.
    colors: [[f32; 3]; 8],
    /// The same as a mask over a BGRA8 pixel.
    kept: [u32; 8],
}

/// What a plate is made of.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Plane {
    Luminance,
    /// Red, green or blue.
    Channel(usize),
}

/// The tone of a row of straight RGBA pixels.
pub fn tone_row(row: &[[f32; 4]], plane: Plane, tone: &mut [f32]) {
    match plane {
        Plane::Luminance => {
            for (t, p) in tone.iter_mut().zip(row) {
                let [r, g, b] = [0, 1, 2].map(|c| finite_or_zero(p[c]));
                *t = r * 0.2126 + g * 0.7152 + b * 0.0722;
            }
        }
        Plane::Channel(c) => {
            for (t, p) in tone.iter_mut().zip(row) {
                *t = finite_or_zero(p[c]);
            }
        }
    }
}

/// [`tone_row`] of a row of premultiplied BGRA8 pixels.
pub fn tone_row_bgra8(row: &[u8], plane: Plane, tone: &mut [f32]) {
    let done = kernels::tone_row_bgra8(row, plane, tone);
    for (px, t) in row.chunks_exact(4).zip(tone).skip(done) {
        let p = from_bgra8([px[0], px[1], px[2], px[3]]);
        tone_row(&[p], plane, std::slice::from_mut(t));
    }
}

/// Hatches the `w x h` image whose tones `read(y, plane, row)` gives (called
/// from several threads, possibly several times for a row).
pub fn draw(
    params: Params,
    w: usize,
    h: usize,
    workers: usize,
    read: impl Fn(usize, Plane, &mut [f32]) + Sync,
) -> Drawing {
    let params = params.sanitized();
    let workers = workers.max(1);
    let mut drawing = Drawing {
        w,
        mask: vec![0u8; w * h].into_iter().map(AtomicU8::new).collect(),
        colors: [[1.0; 3]; 8],
        kept: [0; 8],
    };
    if w == 0 || h == 0 {
        return drawing;
    }
    let rng = 9i64.wrapping_add(params.seed as i64) as u64;
    let shift = params.misregistration.round() as isize;
    let plates: &[(Plane, isize)] = match params.mode {
        Mode::Ink => &[(Plane::Luminance, 0)],
        Mode::ColourPrint => &[
            (Plane::Channel(0), -shift),
            (Plane::Channel(1), 0),
            (Plane::Channel(2), shift),
        ],
    };
    let turn = params.scale < SPARSE_SCALE;
    let mut next = 0;
    let mut pixels = Vec::new();
    for (i, &(plane, shift)) in plates.iter().enumerate() {
        let field = tangent_field(pixels, w, h, turn, workers, |y, tone| read(y, plane, tone));
        let paper = Paper {
            mask: &drawing.mask,
            w,
            h,
            shift,
            bit: 1 << i,
        };
        let levels = levels(w, h, params.scale, &mut next);
        trace_plate(&field, &levels, rng, paper, workers);
        pixels = field.pixels;
    }
    for (bits, color) in drawing.colors.iter_mut().enumerate() {
        for (c, v) in color.iter_mut().enumerate() {
            // Ink takes every channel; the plates multiply, so that a red
            // line takes the green and the blue.
            let taken = match params.mode {
                Mode::Ink => bits & 1,
                Mode::ColourPrint => bits & !(1 << c),
            };
            *v = if taken == 0 { 1.0 } else { 0.0 };
        }
        let keep = |c: usize| if color[c] == 0.0 { 0 } else { 255 };
        drawing.kept[bits] = u32::from_le_bytes([keep(2), keep(1), keep(0), 255]);
    }
    drawing
}

impl Drawing {
    /// Turns row `y` of the input into row `y` of the result.
    pub fn paint_row(&self, y: usize, row: &mut [[f32; 4]]) {
        let mask = &self.mask[y * self.w..][..self.w];
        for (p, m) in row.iter_mut().zip(mask) {
            let [r, g, b] = self.colors[(m.load(Ordering::Relaxed) & 7) as usize];
            let a = if p[3].is_finite() {
                p[3].clamp(0.0, 1.0)
            } else {
                0.0
            };
            *p = [r, g, b, a];
        }
    }

    /// [`Drawing::paint_row`] of premultiplied BGRA8 pixels: every channel
    /// becomes the alpha or 0.
    pub fn paint_row_bgra8(&self, y: usize, row: &mut [u8]) {
        let mask = &self.mask[y * self.w..][..self.w];
        let done = kernels::paint_row_bgra8(mask, &self.kept, row);
        for (px, m) in row.chunks_exact_mut(4).zip(mask).skip(done) {
            let kept = self.kept[(m.load(Ordering::Relaxed) & 7) as usize];
            let v = (u32::from(px[3]) * 0x0101_0101) & kept;
            px.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// The hot loops, designed in `blood/effects/88_hatching/hatching.blood`. Each
/// has a plain version that defines the result and one for AVX2 with the same
/// operations in the same order for every value.
mod kernels {
    use super::*;

    macro_rules! on_avx2 {
        ($call:expr) => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                #[allow(unused_unsafe)]
                // SAFETY: AVX2 is present.
                return unsafe { $call };
            }
        };
    }

    /// `out[x] = 0 + src[x] k[0] + src[x + 1] k[1] + ..`; `out` is a multiple
    /// of `PAD` long.
    pub fn blur_h(src: &[f32], kernel: &[f32], out: &mut [f32]) {
        assert!(src.len() >= out.len() + kernel.len() - 1 && out.len().is_multiple_of(PAD));
        on_avx2!(avx2::blur_h(src, kernel, out));
        plain::blur_h(src, kernel, out)
    }

    /// Four output rows of the filter along y at once: they read nearly the
    /// same input rows. `at[m]` is where input row `y - r + m` starts.
    pub fn blur_v4(ring: &[f32], at: &[usize], kernel: &[f32], out: &mut [f32], stride: usize) {
        assert!(stride.is_multiple_of(PAD) && out.len() == BAND * stride);
        assert!(at.len() == kernel.len() + BAND - 1 && kernel.len() >= BAND);
        assert!(at.iter().all(|a| a + stride <= ring.len()));
        on_avx2!(avx2::blur_v4(ring, at, kernel, out, stride));
        plain::blur_v4(ring, at, kernel, out, stride)
    }

    /// Central differences of the row `mid`, one-sided at the border, their
    /// products and the gradient's squared length. `dy` is the factor of the
    /// vertical difference.
    #[allow(clippy::too_many_arguments)]
    pub fn gradient_products(
        up: &[f32],
        mid: &[f32],
        down: &[f32],
        dy: f32,
        w: usize,
        xx: &mut [f32],
        xy: &mut [f32],
        yy: &mut [f32],
        steep: &mut [f32],
    ) {
        on_avx2!(avx2::gradient_products(
            up, mid, down, dy, w, xx, xy, yy, steep
        ));
        plain::gradient_products(1, up, mid, down, dy, w, xx, xy, yy, steep)
    }

    /// The field's pixels from the blurred tensor of a row, see [`Field`].
    pub fn finish(
        turn: bool,
        [xx, xy, yy]: [&[f32]; 3],
        tone: &[f32],
        steep: &[f32],
        out: &mut [[f32; 4]],
    ) {
        assert!([xx, xy, yy, tone, steep]
            .iter()
            .all(|v| v.len() >= out.len()));
        on_avx2!(avx2::finish(turn, xx, xy, yy, tone, steep, out));
        plain::finish(0, turn, xx, xy, yy, tone, steep, out)
    }

    /// Traces the line of every seed that is dark enough, both ways, and
    /// draws it. Points of a line are at least a fifth of a pixel apart (the
    /// step is 0.4 or more, the direction at least 1/2 long), so none of its
    /// segments is empty.
    pub fn trace(field: &Field, x: &[f32], y: &[f32], level: &Values, paper: Paper) {
        assert!(field.w > 0 && field.h > 0 && field.pixels.len() == field.w * field.h);
        on_avx2!(avx2::trace(field, x, y, level, paper));
        plain::trace(field, x, y, level, paper)
    }

    /// Moves every value by a number of the SplitMix64 stream that starts at
    /// `state`, uniform in [-reach, reach).
    pub fn jitter(at: &mut [f32], state: u64, reach: f64) {
        on_avx2!(avx2::jitter(at, state, reach));
        plain::jitter(at, state, reach)
    }

    /// Returns how many pixels are done.
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    pub fn tone_row_bgra8(row: &[u8], plane: Plane, tone: &mut [f32]) -> usize {
        on_avx2!(avx2::tone_row_bgra8(row, plane, tone));
        0
    }

    /// Returns how many pixels are done.
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    pub fn paint_row_bgra8(mask: &[AtomicU8], kept: &[u32; 8], row: &mut [u8]) -> usize {
        on_avx2!(avx2::paint_row_bgra8(mask, kept, row));
        0
    }

    pub mod plain {
        use super::*;

        pub fn blur_h(src: &[f32], kernel: &[f32], out: &mut [f32]) {
            out.fill(0.0);
            for (k, &weight) in kernel.iter().enumerate() {
                for (o, s) in out.iter_mut().zip(&src[k..]) {
                    *o += s * weight;
                }
            }
        }

        pub fn blur_v4(ring: &[f32], at: &[usize], kernel: &[f32], out: &mut [f32], stride: usize) {
            for (o, row) in out.chunks_exact_mut(stride).enumerate() {
                row.fill(0.0);
                for (&at, &weight) in at[o..].iter().zip(kernel) {
                    for (v, s) in row.iter_mut().zip(&ring[at..]) {
                        *v += s * weight;
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn gradient_products(
            from: usize,
            up: &[f32],
            mid: &[f32],
            down: &[f32],
            dy: f32,
            w: usize,
            xx: &mut [f32],
            xy: &mut [f32],
            yy: &mut [f32],
            steep: &mut [f32],
        ) {
            let (up, mid, down) = (&up[..w], &mid[..w], &down[..w]);
            let (xx, xy, yy, steep) = (&mut xx[..w], &mut xy[..w], &mut yy[..w], &mut steep[..w]);
            let mut put = |x: usize, gx: f32| {
                let gy = (down[x] - up[x]) * dy;
                xx[x] = gx * gx;
                xy[x] = gx * gy;
                yy[x] = gy * gy;
                steep[x] = gx * gx + gy * gy;
            };
            if w <= 1 {
                put(0, 0.0);
                return;
            }
            put(0, mid[1] - mid[0]);
            for x in from..w - 1 {
                put(x, (mid[x + 1] - mid[x - 1]) * 0.5);
            }
            put(w - 1, mid[w - 1] - mid[w - 2]);
        }

        /// Direction of the lines across the gradients whose blurred tensor
        /// has this difference and twice this product of its parts.
        pub fn turned(x2: f32, y2: f32) -> [f32; 2] {
            let theta = (0.5f64 * ae_detmath::atan2(y2 as f64, x2 as f64)) as f32;
            let (s, c) = ae_detmath::sin_cos(theta as f64 + core::f64::consts::FRAC_PI_2);
            [c as f32, s as f32]
        }

        #[allow(clippy::too_many_arguments)]
        pub fn finish(
            from: usize,
            turn: bool,
            xx: &[f32],
            xy: &[f32],
            yy: &[f32],
            tone: &[f32],
            steep: &[f32],
            out: &mut [[f32; 4]],
        ) {
            for (x, o) in out.iter_mut().enumerate().skip(from) {
                let (x2, y2) = (xx[x] - yy[x], 2.0 * xy[x]);
                let [a, b] = if turn { turned(x2, y2) } else { [x2, y2] };
                *o = [tone[x], a, b, steep[x]];
            }
        }

        /// Bilinear sample of the tone, the lines' direction and the length
        /// of the gradient, clamped to the image.
        #[inline(always)]
        fn sample(field: &Field, x: f32, y: f32) -> [f32; 4] {
            let (w, h) = (field.w, field.h);
            let x = x.clamp(0.0, (w - 1) as f32);
            let y = y.clamp(0.0, (h - 1) as f32);
            let (x0, y0) = (x as usize, y as usize);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            let (fx, fy) = (x - x0 as f32, y - y0 as f32);
            let [a, b, c, d] = [(y0, x0), (y0, x1), (y1, x0), (y1, x1)].map(|(y, x)| {
                let [tone, x, y, steep] = field.pixels[y * w + x];
                let [x, y] = if field.turned { [x, y] } else { turned(x, y) };
                [tone, x, y, steep.sqrt()]
            });
            std::array::from_fn(|i| {
                let top = a[i] * (1.0 - fx) + b[i] * fx;
                let bottom = c[i] * (1.0 - fx) + d[i] * fx;
                top * (1.0 - fy) + bottom * fy
            })
        }

        pub fn jitter(at: &mut [f32], state: u64, reach: f64) {
            let mut stream = ae_detmath::SplitMix64::new(state);
            for v in at {
                *v = (*v as f64 + (-reach + (reach + reach) * stream.next_f64())) as f32;
            }
        }

        pub fn trace(field: &Field, x: &[f32], y: &[f32], level: &Values, paper: Paper) {
            let (w, h) = (field.w, field.h);
            let turn = |x: f32, y: f32| match level.angle {
                Some((co, si)) => (x * co - y * si, x * si + y * co),
                None => (x, y),
            };
            let pixel = |[x, y]: [f32; 2]| (x as i32, y as i32);
            for seed in x.iter().zip(y).map(|(&x, &y)| [x, y]) {
                let [tone, tx, ty, grad] = sample(field, seed[0], seed[1]);
                if tone >= level.threshold || (level.gated && grad <= LIGHT_GRAD_MIN) {
                    continue;
                }
                let (dx, dy) = turn(tx, ty);
                let norm = (dx * dx + dy * dy).sqrt() + 1.0e-12;
                for direction in [-1.0, 1.0] {
                    let mut at = seed;
                    let mut v = [dx / norm * direction, dy / norm * direction];
                    for _ in 0..MAX_STEPS {
                        let to = [at[0] + level.step * v[0], at[1] + level.step * v[1]];
                        let [tone, tx, ty, _] = sample(field, to[0], to[1]);
                        let (mut ax, mut ay) = turn(tx, ty);
                        // Preserve the prototype's raw tangent dot products here.
                        if ax * v[0] + ay * v[1] < 0.0 {
                            (ax, ay) = (-ax, -ay);
                        }
                        let ok = tone < level.threshold + 0.08
                            && ax * v[0] + ay * v[1] > 0.5
                            && to[0] > 0.0
                            && to[0] < (w - 1) as f32
                            && to[1] > 0.0
                            && to[1] < (h - 1) as f32;
                        if !ok {
                            break;
                        }
                        // The line runs from the backward end to the forward one.
                        if direction < 0.0 {
                            paper.line(pixel(to), pixel(at));
                        } else {
                            paper.line(pixel(at), pixel(to));
                        }
                        at = to;
                        v = [ax, ay];
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod avx2 {
        use super::*;
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2")]
        pub fn blur_h(src: &[f32], kernel: &[f32], out: &mut [f32]) {
            let (n, taps) = (out.len(), kernel.len());
            let mut x = 0;
            while x < n {
                // SAFETY: `src` is `taps - 1` longer than `out`, whose length
                // is a multiple of 16 (checked by the caller).
                unsafe {
                    let from = src.as_ptr().add(x);
                    let to = out.as_mut_ptr().add(x);
                    if x + 32 <= n {
                        let mut a = [_mm256_setzero_ps(); 4];
                        for k in 0..taps {
                            let kw = _mm256_broadcast_ss(kernel.get_unchecked(k));
                            for (j, a) in a.iter_mut().enumerate() {
                                let v = _mm256_loadu_ps(from.add(k + 8 * j));
                                *a = _mm256_add_ps(*a, _mm256_mul_ps(v, kw));
                            }
                        }
                        for (j, a) in a.iter().enumerate() {
                            _mm256_storeu_ps(to.add(8 * j), *a);
                        }
                        x += 32;
                    } else {
                        let mut a = [_mm256_setzero_ps(); 2];
                        for k in 0..taps {
                            let kw = _mm256_broadcast_ss(kernel.get_unchecked(k));
                            for (j, a) in a.iter_mut().enumerate() {
                                let v = _mm256_loadu_ps(from.add(k + 8 * j));
                                *a = _mm256_add_ps(*a, _mm256_mul_ps(v, kw));
                            }
                        }
                        for (j, a) in a.iter().enumerate() {
                            _mm256_storeu_ps(to.add(8 * j), *a);
                        }
                        x += PAD;
                    }
                }
            }
        }

        #[target_feature(enable = "avx2")]
        pub fn blur_v4(ring: &[f32], at: &[usize], kernel: &[f32], out: &mut [f32], stride: usize) {
            let taps = kernel.len();
            for x in (0..stride).step_by(PAD) {
                let mut acc = [[_mm256_setzero_ps(); 2]; BAND];
                // SAFETY: every row `at[m]..at[m] + stride` is inside `ring`,
                // `out` has `BAND` rows, and `m - o` is a tap of the kernel.
                unsafe {
                    let row = |m: usize| {
                        let p = ring.as_ptr().add(at.get_unchecked(m) + x);
                        [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))]
                    };
                    let tap = |k: usize| _mm256_broadcast_ss(kernel.get_unchecked(k));
                    let add = |a: &mut [__m256; 2], v: [__m256; 2], k: __m256| {
                        a[0] = _mm256_add_ps(a[0], _mm256_mul_ps(v[0], k));
                        a[1] = _mm256_add_ps(a[1], _mm256_mul_ps(v[1], k));
                    };
                    for m in 0..BAND - 1 {
                        let v = row(m);
                        for (o, a) in acc.iter_mut().enumerate().take(m + 1) {
                            add(a, v, tap(m - o));
                        }
                    }
                    for m in BAND - 1..taps {
                        let v = row(m);
                        for (o, a) in acc.iter_mut().enumerate() {
                            add(a, v, tap(m - o));
                        }
                    }
                    for m in taps..taps + BAND - 1 {
                        let v = row(m);
                        for (o, a) in acc.iter_mut().enumerate().skip(m + 1 - taps) {
                            add(a, v, tap(m - o));
                        }
                    }
                    for (o, a) in acc.iter().enumerate() {
                        let to = out.as_mut_ptr().add(o * stride + x);
                        _mm256_storeu_ps(to, a[0]);
                        _mm256_storeu_ps(to.add(8), a[1]);
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2")]
        pub fn gradient_products(
            up: &[f32],
            mid: &[f32],
            down: &[f32],
            dy: f32,
            w: usize,
            xx: &mut [f32],
            xy: &mut [f32],
            yy: &mut [f32],
            steep: &mut [f32],
        ) {
            let mut x = 1;
            let set = |v: f32| _mm256_set1_ps(v);
            // The rows hold `w` values.
            assert!([up, mid, down].iter().all(|r| r.len() >= w));
            assert!([&*xx, xy, yy, steep].iter().all(|r| r.len() >= w));
            while x + 8 < w {
                // SAFETY: x - 1 .. x + 9 is inside the rows.
                unsafe {
                    let at = |r: &[f32], x: usize| _mm256_loadu_ps(r.as_ptr().add(x));
                    let gx = _mm256_mul_ps(_mm256_sub_ps(at(mid, x + 1), at(mid, x - 1)), set(0.5));
                    let gy = _mm256_mul_ps(_mm256_sub_ps(at(down, x), at(up, x)), set(dy));
                    let (a, b) = (_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy));
                    _mm256_storeu_ps(xx.as_mut_ptr().add(x), a);
                    _mm256_storeu_ps(xy.as_mut_ptr().add(x), _mm256_mul_ps(gx, gy));
                    _mm256_storeu_ps(yy.as_mut_ptr().add(x), b);
                    _mm256_storeu_ps(steep.as_mut_ptr().add(x), _mm256_add_ps(a, b));
                }
                x += 8;
            }
            plain::gradient_products(x, up, mid, down, dy, w, xx, xy, yy, steep)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn horner<const N: usize>(c: &[f64; N], x: __m256d) -> __m256d {
            let mut p = _mm256_set1_pd(c[N - 1]);
            for &k in c[..N - 1].iter().rev() {
                p = _mm256_add_pd(_mm256_set1_pd(k), _mm256_mul_pd(x, p));
            }
            p
        }

        /// Half of `ae_detmath::atan2(y, x)` rounded to f32, for f32 values.
        /// The angle comes from one division and a short polynomial, within
        /// 1e-12 of the exact one (as is that of `atan2`, within 1e-14): so
        /// both round to the same f32 unless it is that close to the middle
        /// between two. The mask tells in which lanes it is not.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn half_angle(y: __m256d, x: __m256d) -> (__m128, __m256d) {
            let set = |v: f64| _mm256_set1_pd(v);
            let sign = set(-0.0);
            let (ax, ay) = (_mm256_andnot_pd(sign, x), _mm256_andnot_pd(sign, y));
            let n = _mm256_min_pd(ax, ay);
            // The angle of (0, 0) is 0.
            let d = _mm256_max_pd(_mm256_max_pd(ax, ay), set(f64::MIN_POSITIVE));
            // Beyond an eighth turn's half, the angle from the diagonal.
            let high = _mm256_cmp_pd::<_CMP_GT_OQ>(n, _mm256_mul_pd(d, set(0.414_213_562)));
            let q = _mm256_div_pd(
                _mm256_blendv_pd(n, _mm256_sub_pd(n, d), high),
                _mm256_blendv_pd(d, _mm256_add_pd(n, d), high),
            );
            // atan(q) / q by q^2 up to tan(pi/8)^2, a Chebyshev fit.
            const C: [f64; 8] = [
                0.999_999_999_999_271,
                -0.33333333278382177,
                0.1999999318869682,
                -0.14285391253030177,
                0.11103534809736477,
                -0.08993216352451312,
                0.06977001185857164,
                -0.03770166816592129,
            ];
            let a = _mm256_mul_pd(q, horner(&C, _mm256_mul_pd(q, q)));
            let a = _mm256_add_pd(a, _mm256_and_pd(high, set(std::f64::consts::FRAC_PI_4)));
            // Unfold the octants: a, pi/2 - a, then pi - a, then the sign.
            let steep = _mm256_cmp_pd::<_CMP_GT_OQ>(ay, ax);
            let a = _mm256_blendv_pd(a, _mm256_sub_pd(set(std::f64::consts::FRAC_PI_2), a), steep);
            let left = _mm256_cmp_pd::<_CMP_LT_OQ>(x, _mm256_setzero_pd());
            let a = _mm256_blendv_pd(a, _mm256_sub_pd(set(std::f64::consts::PI), a), left);
            let below = _mm256_cmp_pd::<_CMP_LT_OQ>(y, _mm256_setzero_pd());
            let a = _mm256_mul_pd(set(0.5), _mm256_xor_pd(a, _mm256_and_pd(below, sign)));
            // The 29 bits that f32 lacks, seen from the middle.
            const NEAR: i64 = 1 << 14;
            let low = _mm256_and_si256(
                _mm256_sub_epi64(_mm256_castpd_si256(a), _mm256_set1_epi64x((1 << 28) - NEAR)),
                _mm256_set1_epi64x((1 << 29) - 1),
            );
            let near = _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_set1_epi64x(2 * NEAR), low));
            let unsure = _mm256_or_pd(near, _mm256_cmp_pd::<_CMP_UNORD_Q>(a, a));
            (_mm256_cvtpd_ps(a), unsure)
        }

        /// cos and sin of `theta` plus a quarter turn as `ae_detmath::sin_cos`
        /// gives them, for `theta` within [-pi/2, pi/2]: the sum is in the
        /// quadrants 0, 1 or 2.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn quarter_turned(theta: __m128) -> (__m128, __m128) {
            let set = |v: f64| _mm256_set1_pd(v);
            const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
            let x = _mm256_add_pd(_mm256_cvtps_pd(theta), set(HALF_PI));
            let t = _mm256_mul_pd(x, set(std::f64::consts::FRAC_2_PI));
            let one = _mm256_cmp_pd::<_CMP_GE_OQ>(t, set(0.5));
            let two = _mm256_cmp_pd::<_CMP_GE_OQ>(t, set(1.5));
            let k = _mm256_add_pd(_mm256_and_pd(one, set(1.0)), _mm256_and_pd(two, set(1.0)));
            let r = _mm256_sub_pd(
                _mm256_sub_pd(x, _mm256_mul_pd(k, set(HALF_PI))),
                _mm256_mul_pd(k, set(6.123_233_995_736_766e-17)),
            );
            let r2 = _mm256_mul_pd(r, r);
            const S: [f64; 6] = [
                1.0,
                -1.0 / 6.0,
                1.0 / 120.0,
                -1.0 / 5040.0,
                1.0 / 362_880.0,
                -1.0 / 39_916_800.0,
            ];
            const C: [f64; 7] = [
                1.0,
                -0.5,
                1.0 / 24.0,
                -1.0 / 720.0,
                1.0 / 40_320.0,
                -1.0 / 3_628_800.0,
                1.0 / 479_001_600.0,
            ];
            let s = _mm256_mul_pd(r, horner(&S, r2));
            let c = horner(&C, r2);
            // Quadrant 0: (s, c), 1: (c, -s), 2: (-s, -c).
            let sign = set(-0.0);
            let middle = _mm256_andnot_pd(two, one);
            let sin = _mm256_xor_pd(_mm256_blendv_pd(s, c, middle), _mm256_and_pd(two, sign));
            let cos = _mm256_xor_pd(_mm256_blendv_pd(c, s, middle), _mm256_and_pd(one, sign));
            (_mm256_cvtpd_ps(cos), _mm256_cvtpd_ps(sin))
        }

        /// Directions of the lines, see [`plain::turned`].
        #[inline]
        #[target_feature(enable = "avx2")]
        fn turned(x2: __m256, y2: __m256) -> (__m256, __m256) {
            let half = |v: __m256| {
                [
                    _mm256_cvtps_pd(_mm256_castps256_ps128(v)),
                    _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)),
                ]
            };
            let ([x0, x1], [y0, y1]) = (half(x2), half(y2));
            let ((a, near0), (b, near1)) = (half_angle(y0, x0), half_angle(y1, x1));
            let near = _mm256_castpd_ps(_mm256_or_pd(near0, near1));
            let unsure = _mm256_or_ps(near, _mm256_cmp_ps::<_CMP_UNORD_Q>(y2, x2));
            if _mm256_movemask_ps(unsure) != 0 {
                return one_by_one(x2, y2);
            }
            let ((ca, sa), (cb, sb)) = (quarter_turned(a), quarter_turned(b));
            (_mm256_set_m128(cb, ca), _mm256_set_m128(sb, sa))
        }

        #[cold]
        #[inline(never)]
        #[target_feature(enable = "avx2")]
        fn one_by_one(x2: __m256, y2: __m256) -> (__m256, __m256) {
            let (mut a, mut b) = ([0.0f32; 8], [0.0f32; 8]);
            // SAFETY: arrays of eight.
            unsafe {
                _mm256_storeu_ps(a.as_mut_ptr(), x2);
                _mm256_storeu_ps(b.as_mut_ptr(), y2);
                for (a, b) in a.iter_mut().zip(&mut b) {
                    [*a, *b] = plain::turned(*a, *b);
                }
                (_mm256_loadu_ps(a.as_ptr()), _mm256_loadu_ps(b.as_ptr()))
            }
        }

        /// Columns to rows of four, in each half.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn transpose([a, b, c, d]: [__m256; 4]) -> [__m256; 4] {
            let (ab0, ab1) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            let (cd0, cd1) = (_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
            [
                _mm256_shuffle_ps::<0x44>(ab0, cd0),
                _mm256_shuffle_ps::<0xee>(ab0, cd0),
                _mm256_shuffle_ps::<0x44>(ab1, cd1),
                _mm256_shuffle_ps::<0xee>(ab1, cd1),
            ]
        }

        #[target_feature(enable = "avx2")]
        pub fn finish(
            turn: bool,
            xx: &[f32],
            xy: &[f32],
            yy: &[f32],
            tone: &[f32],
            steep: &[f32],
            out: &mut [[f32; 4]],
        ) {
            let n = out.len() / 8 * 8;
            for x in (0..n).step_by(8) {
                // SAFETY: eight values at `x` of every slice (checked by the
                // caller).
                unsafe {
                    let load = |v: &[f32]| _mm256_loadu_ps(v.as_ptr().add(x));
                    let y2 = _mm256_mul_ps(_mm256_set1_ps(2.0), load(xy));
                    let x2 = _mm256_sub_ps(load(xx), load(yy));
                    let (a, b) = if turn { turned(x2, y2) } else { (x2, y2) };
                    let [p04, p15, p26, p37] = transpose([load(tone), a, b, load(steep)]);
                    let to = out.as_mut_ptr().add(x).cast::<f32>();
                    _mm256_storeu_ps(to, _mm256_permute2f128_ps::<0x20>(p04, p15));
                    _mm256_storeu_ps(to.add(8), _mm256_permute2f128_ps::<0x20>(p26, p37));
                    _mm256_storeu_ps(to.add(16), _mm256_permute2f128_ps::<0x31>(p04, p15));
                    _mm256_storeu_ps(to.add(24), _mm256_permute2f128_ps::<0x31>(p26, p37));
                }
            }
            plain::finish(n, turn, xx, xy, yy, tone, steep, out);
        }

        /// What [`sample`] makes of the pixels.
        const AS_THEY_ARE: u8 = 0;
        /// The length of the gradient from its square.
        const ROOT: u8 = 1;
        /// The directions from the tensor.
        const TURN: u8 = 2;

        /// The field at eight points. A pixel's values lie side by side, so
        /// a point needs four loads whatever their number.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn sample<const HOW: u8>(f: &Field, px: __m256, py: __m256) -> [__m256; 4] {
            let zero = _mm256_setzero_ps();
            // `max` gives its second operand for NaN.
            let x = _mm256_min_ps(_mm256_max_ps(px, zero), _mm256_set1_ps((f.w - 1) as f32));
            let y = _mm256_min_ps(_mm256_max_ps(py, zero), _mm256_set1_ps((f.h - 1) as f32));
            let (x0, y0) = (_mm256_cvttps_epi32(x), _mm256_cvttps_epi32(y));
            let fx = _mm256_sub_ps(x, _mm256_cvtepi32_ps(x0));
            let fy = _mm256_sub_ps(y, _mm256_cvtepi32_ps(y0));
            let one = _mm256_set1_ps(1.0);
            let (gx, gy) = (_mm256_sub_ps(one, fx), _mm256_sub_ps(one, fy));
            let (w, h) = (f.w as i32, f.h as i32);
            let at = _mm256_add_epi32(_mm256_mullo_epi32(y0, _mm256_set1_epi32(w)), x0);
            // The neighbours, at the border the pixels themselves.
            let dx = _mm256_srli_epi32::<31>(_mm256_cmpgt_epi32(_mm256_set1_epi32(w - 1), x0));
            let dy = _mm256_and_si256(
                _mm256_cmpgt_epi32(_mm256_set1_epi32(h - 1), y0),
                _mm256_set1_epi32(w),
            );
            let below = _mm256_add_epi32(at, dy);
            // The four pixels (fields side by side) of points i and i + 4.
            let corner = |at: __m256i| -> [__m256; 4] {
                let mut i = [0i32; 8];
                // SAFETY: the clamping above keeps the pixels
                // `(x0 or x0 + 1, y0 or y0 + 1)` inside the image.
                let p = unsafe {
                    _mm256_storeu_si256(i.as_mut_ptr().cast(), at);
                    let pixel = |i: i32| _mm_loadu_ps(f.pixels.as_ptr().add(i as usize).cast());
                    [
                        _mm256_set_m128(pixel(i[4]), pixel(i[0])),
                        _mm256_set_m128(pixel(i[5]), pixel(i[1])),
                        _mm256_set_m128(pixel(i[6]), pixel(i[2])),
                        _mm256_set_m128(pixel(i[7]), pixel(i[3])),
                    ]
                };
                if HOW == ROOT {
                    return p.map(|p| _mm256_blend_ps::<0x88>(p, _mm256_sqrt_ps(p)));
                }
                p
            };
            let corners = [
                corner(at),
                corner(_mm256_add_epi32(at, dx)),
                corner(below),
                corner(_mm256_add_epi32(below, dx)),
            ];
            let mix = |[a, b, c, d]: [__m256; 4], fx, gx, fy, gy| {
                let top = _mm256_add_ps(_mm256_mul_ps(a, gx), _mm256_mul_ps(b, fx));
                let bottom = _mm256_add_ps(_mm256_mul_ps(c, gx), _mm256_mul_ps(d, fx));
                _mm256_add_ps(_mm256_mul_ps(top, gy), _mm256_mul_ps(bottom, fy))
            };
            if HOW == TURN {
                let c = corners.map(|p| {
                    let [tone, x2, y2, steep] = transpose(p);
                    let (x, y) = turned(x2, y2);
                    [tone, x, y, steep]
                });
                return [0, 1, 2, 3].map(|i| mix(c.map(|c| c[i]), fx, gx, fy, gy));
            }
            // The weights of points i and i + 4, spread over their fields.
            macro_rules! mix_points {
                ($i:literal) => {{
                    let each = |v: __m256| _mm256_permute_ps::<{ $i * 0x55 }>(v);
                    mix(
                        corners.map(|c| c[$i]),
                        each(fx),
                        each(gx),
                        each(fy),
                        each(gy),
                    )
                }};
            }
            transpose([
                mix_points!(0),
                mix_points!(1),
                mix_points!(2),
                mix_points!(3),
            ])
        }

        /// Rotates `(x, y)` by the level's angle.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn rotate(level: &Values, x: __m256, y: __m256) -> (__m256, __m256) {
            let Some((co, si)) = level.angle else {
                return (x, y);
            };
            let (co, si) = (_mm256_set1_ps(co), _mm256_set1_ps(si));
            (
                _mm256_sub_ps(_mm256_mul_ps(x, co), _mm256_mul_ps(y, si)),
                _mm256_add_ps(_mm256_mul_ps(x, si), _mm256_mul_ps(y, co)),
            )
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn dot(ax: __m256, ay: __m256, bx: __m256, by: __m256) -> __m256 {
            _mm256_add_ps(_mm256_mul_ps(ax, bx), _mm256_mul_ps(ay, by))
        }

        /// Seeds whose lines are traced together.
        const BATCH: usize = 256;

        /// Points on their way: x, y and the unit direction. They are read and
        /// written eight at a time.
        type Walks = [[f32; BATCH + 8]; 4];

        /// The lanes of `v` in `bits`, in order, moved to the front.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn packed(v: [__m256; 4], bits: u32) -> [__m256; 4] {
            const ORDER: [[u8; 8]; 256] = {
                let mut order = [[0; 8]; 256];
                let mut bits = 0;
                while bits < 256 {
                    let (mut lane, mut n) = (0, 0);
                    while lane < 8 {
                        if bits >> lane & 1 == 1 {
                            order[bits][n] = lane as u8;
                            n += 1;
                        }
                        lane += 1;
                    }
                    bits += 1;
                }
                order
            };
            // SAFETY: eight bytes.
            let order = unsafe {
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(ORDER[bits as usize].as_ptr().cast()))
            };
            v.map(|v| _mm256_permutevar8x32_ps(v, order))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn load(walks: &Walks, i: usize) -> [__m256; 4] {
            assert!(i <= BATCH);
            // SAFETY: eight values from `i` on.
            [0, 1, 2, 3].map(|f| unsafe { _mm256_loadu_ps(walks[f].as_ptr().add(i)) })
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn store(walks: &mut Walks, i: usize, v: [__m256; 4]) {
            assert!(i <= BATCH);
            for (to, v) in walks.iter_mut().zip(v) {
                // SAFETY: eight values from `i` on.
                unsafe { _mm256_storeu_ps(to.as_mut_ptr().add(i), v) };
            }
        }

        /// The first `n` lanes.
        fn front(n: usize) -> u32 {
            if n >= 8 {
                255
            } else {
                (1 << n) - 1
            }
        }

        /// Takes the first `n` walks to their ends, all by one step after the
        /// other; only those that go on are kept. With `BACK` they go against
        /// their directions, and their segments are drawn towards the seed.
        #[target_feature(enable = "avx2")]
        fn walk<const HOW: u8, const BACK: bool>(
            f: &Field,
            level: &Values,
            paper: Paper,
            walks: &mut Walks,
            mut n: usize,
        ) {
            let set = |v: f32| _mm256_set1_ps(v);
            let zero = _mm256_setzero_ps();
            let sign = set(-0.0);
            let step = set(level.step);
            let limit = set(level.threshold + 0.08);
            let (right, below) = (set((f.w - 1) as f32), set((f.h - 1) as f32));
            for count in 0..MAX_STEPS {
                let mut kept = 0;
                for i in (0..n).step_by(8) {
                    let [x, y, mut u, mut v] = load(walks, i);
                    if BACK && count == 0 {
                        (u, v) = (_mm256_xor_ps(u, sign), _mm256_xor_ps(v, sign));
                    }
                    let nx = _mm256_add_ps(x, _mm256_mul_ps(step, u));
                    let ny = _mm256_add_ps(y, _mm256_mul_ps(step, v));
                    let [tone, tx, ty, _] = sample::<HOW>(f, nx, ny);
                    let (ax, ay) = rotate(level, tx, ty);
                    let back = _mm256_cmp_ps::<_CMP_LT_OQ>(dot(ax, ay, u, v), zero);
                    let flip = _mm256_and_ps(back, sign);
                    let (ax, ay) = (_mm256_xor_ps(ax, flip), _mm256_xor_ps(ay, flip));
                    let ok = [
                        _mm256_cmp_ps::<_CMP_GT_OQ>(dot(ax, ay, u, v), set(0.5)),
                        _mm256_cmp_ps::<_CMP_GT_OQ>(nx, zero),
                        _mm256_cmp_ps::<_CMP_LT_OQ>(nx, right),
                        _mm256_cmp_ps::<_CMP_GT_OQ>(ny, zero),
                        _mm256_cmp_ps::<_CMP_LT_OQ>(ny, below),
                    ];
                    let dark = _mm256_cmp_ps::<_CMP_LT_OQ>(tone, limit);
                    let ok = ok.into_iter().fold(dark, |a, b| _mm256_and_ps(a, b));
                    let bits = _mm256_movemask_ps(ok) as u32 & front(n - i);
                    if bits == 0 {
                        continue;
                    }
                    let pixels = |x, y| [_mm256_cvttps_epi32(x), _mm256_cvttps_epi32(y)];
                    draw::<BACK>(paper, bits, count == 0, pixels(x, y), pixels(nx, ny));
                    store(walks, kept, packed([nx, ny, ax, ay], bits));
                    kept += bits.count_ones() as usize;
                }
                n = kept;
            }
        }

        /// The segments between the pixels `p` and `q` of the walks in `bits`,
        /// from `q` to `p` if `BACK`; `p` is on the paper already unless this
        /// is the `first` step. One pixel apart there is only `q` to draw, two
        /// apart also the one a step from the start towards the end.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn draw<const BACK: bool>(
            paper: Paper,
            bits: u32,
            first: bool,
            [px, py]: [__m256i; 2],
            [qx, qy]: [__m256i; 2],
        ) {
            let (dx, dy) = (_mm256_sub_epi32(qx, px), _mm256_sub_epi32(qy, py));
            let distance = _mm256_max_epi32(_mm256_abs_epi32(dx), _mm256_abs_epi32(dy));
            let beyond = |n: i32| {
                let v = _mm256_cmpgt_epi32(distance, _mm256_set1_epi32(n));
                _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u32 & bits
            };
            let (moved, apart, far) = (beyond(0), beyond(1), beyond(2));
            let one = _mm256_set1_epi32(1);
            let (sx, sy) = (_mm256_sign_epi32(one, dx), _mm256_sign_epi32(one, dy));
            let middle = if BACK {
                [_mm256_sub_epi32(qx, sx), _mm256_sub_epi32(qy, sy)]
            } else {
                [_mm256_add_epi32(px, sx), _mm256_add_epi32(py, sy)]
            };
            let (w, h) = (paper.w as i32, paper.h as i32);
            let within = |v: __m256i, n: i32| {
                _mm256_andnot_si256(
                    _mm256_cmpgt_epi32(_mm256_setzero_si256(), v),
                    _mm256_cmpgt_epi32(_mm256_set1_epi32(n), v),
                )
            };
            // The dots: where they are and which of them to set.
            let mut index = [0i32; 24];
            let mut left = 0;
            let mut dots = |i: usize, [x, y]: [__m256i; 2], wanted: u32| {
                let to = _mm256_add_epi32(x, _mm256_set1_epi32(paper.shift as i32));
                let ok =
                    _mm256_and_si256(within(y, h), _mm256_and_si256(within(x, w), within(to, w)));
                let at = _mm256_add_epi32(_mm256_mullo_epi32(y, _mm256_set1_epi32(w)), to);
                // SAFETY: `i` is 0, 1 or 2.
                unsafe { _mm256_storeu_si256(index.as_mut_ptr().add(8 * i).cast(), at) };
                left |= (_mm256_movemask_ps(_mm256_castsi256_ps(ok)) as u32 & wanted) << (8 * i);
            };
            dots(0, [qx, qy], moved & !far);
            if apart & !far != 0 {
                dots(1, middle, apart & !far);
            }
            if first {
                dots(2, [px, py], bits & !far);
            }
            while left != 0 {
                let i = left.trailing_zeros() as usize;
                left &= left - 1;
                // SAFETY: the pixel was found to be inside.
                let m = unsafe { paper.mask.get_unchecked(index[i] as usize) };
                m.store(m.load(Ordering::Relaxed) | paper.bit, Ordering::Relaxed);
            }
            if far != 0 {
                let mut at = [[0i32; 8]; 4];
                for (to, v) in at.iter_mut().zip([px, py, qx, qy]) {
                    // SAFETY: arrays of eight.
                    unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), v) };
                }
                for i in (0..8).filter(|i| far >> i & 1 == 1) {
                    let (p, q) = ((at[0][i], at[1][i]), (at[2][i], at[3][i]));
                    let (from, to) = if BACK { (q, p) } else { (p, q) };
                    paper.line(from, to);
                }
            }
        }

        #[target_feature(enable = "avx2")]
        pub fn trace(f: &Field, x: &[f32], y: &[f32], level: &Values, paper: Paper) {
            if f.turned {
                trace_in::<AS_THEY_ARE>(f, x, y, level, paper)
            } else {
                trace_in::<TURN>(f, x, y, level, paper)
            }
        }

        #[target_feature(enable = "avx2")]
        fn trace_in<const HOW: u8>(f: &Field, x: &[f32], y: &[f32], level: &Values, paper: Paper) {
            assert!(paper.w == f.w && paper.h == f.h && paper.mask.len() == f.w * f.h);
            let set = |v: f32| _mm256_set1_ps(v);
            let mut walks: Walks = [[0.0; BATCH + 8]; 4];
            for (x, y) in x.chunks(BATCH).zip(y.chunks(BATCH)) {
                // The seeds that are dark enough, with the field there.
                walks[0][..x.len()].copy_from_slice(x);
                walks[1][..y.len()].copy_from_slice(y);
                let mut n = 0;
                for i in (0..x.len()).step_by(8) {
                    let [px, py, ..] = load(&walks, i);
                    let [tone, tx, ty, grad] = if level.gated {
                        sample::<ROOT>(f, px, py)
                    } else {
                        sample::<AS_THEY_ARE>(f, px, py)
                    };
                    let mut out = _mm256_cmp_ps::<_CMP_GE_OQ>(tone, set(level.threshold));
                    if level.gated {
                        let flat = _mm256_cmp_ps::<_CMP_LE_OQ>(grad, set(LIGHT_GRAD_MIN));
                        out = _mm256_or_ps(out, flat);
                    }
                    let bits = !_mm256_movemask_ps(out) as u32 & front(x.len() - i);
                    store(&mut walks, n, packed([px, py, tx, ty], bits));
                    n += bits.count_ones() as usize;
                }
                for i in (0..n).step_by(8) {
                    let [px, py, mut tx, mut ty] = load(&walks, i);
                    if HOW == TURN {
                        [_, tx, ty, _] = sample::<TURN>(f, px, py);
                    }
                    let (dx, dy) = rotate(level, tx, ty);
                    let norm = _mm256_sqrt_ps(dot(dx, dy, dx, dy));
                    let norm = _mm256_add_ps(norm, set(1.0e-12));
                    let unit = [_mm256_div_ps(dx, norm), _mm256_div_ps(dy, norm)];
                    store(&mut walks, i, [px, py, unit[0], unit[1]]);
                }
                walk::<HOW, true>(f, level, paper, &mut walks.clone(), n);
                walk::<HOW, false>(f, level, paper, &mut walks, n);
            }
        }

        /// The low halves of the products with `c`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn times(a: __m256i, c: u64) -> __m256i {
            let (low, high) = (
                _mm256_set1_epi64x(c as i64),
                _mm256_set1_epi64x((c >> 32) as i64),
            );
            let cross = _mm256_add_epi64(
                _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), low),
                _mm256_mul_epu32(a, high),
            );
            _mm256_add_epi64(_mm256_mul_epu32(a, low), _mm256_slli_epi64::<32>(cross))
        }

        #[target_feature(enable = "avx2")]
        pub fn jitter(at: &mut [f32], state: u64, reach: f64) {
            let done = at.len() / 4 * 4;
            let ahead = |n: u64| state.wrapping_add(n.wrapping_mul(GOLDEN)) as i64;
            // The state after each lane's number.
            let mut z = _mm256_setr_epi64x(ahead(1), ahead(2), ahead(3), ahead(4));
            let next = _mm256_set1_epi64x(4u64.wrapping_mul(GOLDEN) as i64);
            let set = |v: f64| _mm256_set1_pd(v);
            // 2^52 and 2^84: numbers put below their leading bits are exact.
            let (small, large) = (
                set(4_503_599_627_370_496.0),
                set(19_342_813_113_834_066_795_298_816.0),
            );
            for v in at.chunks_exact_mut(4) {
                let a = _mm256_xor_si256(z, _mm256_srli_epi64::<30>(z));
                let a = times(a, 0xbf58_476d_1ce4_e5b9);
                let a = _mm256_xor_si256(a, _mm256_srli_epi64::<27>(a));
                let a = times(a, 0x94d0_49bb_1331_11eb);
                let a = _mm256_xor_si256(a, _mm256_srli_epi64::<31>(a));
                let a = _mm256_srli_epi64::<11>(a);
                let low = _mm256_blend_epi32::<0xaa>(a, _mm256_castpd_si256(small));
                let high = _mm256_or_si256(_mm256_srli_epi64::<32>(a), _mm256_castpd_si256(large));
                let high = _mm256_sub_pd(_mm256_castsi256_pd(high), _mm256_add_pd(large, small));
                let a = _mm256_add_pd(high, _mm256_castsi256_pd(low));
                let unit = _mm256_mul_pd(a, set(1.0 / (1u64 << 53) as f64));
                let by = _mm256_add_pd(set(-reach), _mm256_mul_pd(set(reach + reach), unit));
                // SAFETY: four values.
                unsafe {
                    let from = _mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr()));
                    _mm_storeu_ps(v.as_mut_ptr(), _mm256_cvtpd_ps(_mm256_add_pd(from, by)));
                }
                z = _mm256_add_epi64(z, next);
            }
            plain::jitter(&mut at[done..], ahead(done as u64) as u64, reach);
        }

        #[target_feature(enable = "avx2")]
        pub fn tone_row_bgra8(row: &[u8], plane: Plane, tone: &mut [f32]) -> usize {
            use ae_plugin_kit::host_pixels::lanes::decode;
            let n = tone.len().min(row.len() / 4) / 8 * 8;
            for (px, to) in row.chunks_exact(32).zip(tone.chunks_exact_mut(8)) {
                let p = decode(px);
                let v = match plane {
                    Plane::Luminance => {
                        let r = _mm256_mul_ps(p[0], _mm256_set1_ps(0.2126));
                        let g = _mm256_mul_ps(p[1], _mm256_set1_ps(0.7152));
                        let b = _mm256_mul_ps(p[2], _mm256_set1_ps(0.0722));
                        _mm256_add_ps(_mm256_add_ps(r, g), b)
                    }
                    Plane::Channel(c) => p[c],
                };
                // SAFETY: eight values.
                unsafe { _mm256_storeu_ps(to.as_mut_ptr(), v) };
            }
            n
        }

        #[target_feature(enable = "avx2")]
        pub fn paint_row_bgra8(mask: &[AtomicU8], kept: &[u32; 8], row: &mut [u8]) -> usize {
            let n = mask.len().min(row.len() / 4) / 8 * 8;
            let alpha = _mm256_setr_epi8(
                3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, //
                3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
            );
            // SAFETY: eight mask bytes and pixels per step; no thread draws
            // any more.
            unsafe {
                let kept = _mm256_loadu_si256(kept.as_ptr().cast());
                for x in (0..n).step_by(8) {
                    let m = _mm_loadl_epi64(mask.as_ptr().add(x).cast());
                    let keep = _mm256_permutevar8x32_epi32(kept, _mm256_cvtepu8_epi32(m));
                    let p = row.as_mut_ptr().add(4 * x).cast();
                    let a = _mm256_shuffle_epi8(_mm256_loadu_si256(p), alpha);
                    _mm256_storeu_si256(p, _mm256_and_si256(a, keep));
                }
            }
            n
        }
    }
}

/// Render the entire layer.
pub fn render(params: Params, input: &Image) -> Image {
    let workers = default_workers(input.width, input.height);
    render_with_workers(params, input, workers)
}

/// Render the whole layer, then crop `region`, so partial renders share the
/// same hatching grid and random stream as a full render.
pub fn render_region(params: Params, input: &Image, region: Region) -> Image {
    render(params, input).crop(region)
}

/// Worker-count-invariant render entry point, used by native parity tests.
pub fn render_with_workers(params: Params, input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return Image::new(w, h, Vec::new());
    }
    let row = |y: usize| &input.pixels[y * w..(y + 1) * w];
    let drawing = draw(params, w, h, workers, |y, plane, tone| {
        tone_row(row(y), plane, tone)
    });
    // SAFETY: every row is written before it is read.
    let pixels = unsafe {
        new_rows(w * h, w, 32, workers, |y0, rows| {
            for (y, out) in (y0..).zip(rows.chunks_exact_mut(w)) {
                out.copy_from_slice(row(y));
                drawing.paint_row(y, out);
            }
        })
    };
    Image::new(w, h, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push(f(x, y));
            }
        }
        Image::new(w, h, pixels)
    }

    #[test]
    fn bright_flat_is_clean_and_dark_flat_is_gated_at_lightest_level() {
        let bright = image(80, 80, |_, _| [1.0, 1.0, 1.0, 1.0]);
        assert!(render(Params::default(), &bright)
            .pixels
            .iter()
            .all(|p| p[0] == 1.0));
        let gray = image(80, 80, |_, _| [0.55, 0.55, 0.55, 1.0]);
        let out = render(Params::default(), &gray);
        assert!(out.pixels.iter().any(|p| p[0] < 1.0));
        // The lightest level needs an edge, whatever the tone.
        let flat = Field {
            w: 80,
            h: 80,
            pixels: vec![[0.55, 1.0, 0.0, 0.0]; 80 * 80],
            turned: true,
        };
        let level = &levels(80, 80, 1.0, &mut 0)[0];
        let mask: Vec<AtomicU8> = (0..80 * 80).map(|_| AtomicU8::new(0)).collect();
        let paper = Paper {
            mask: &mask,
            w: 80,
            h: 80,
            shift: 0,
            bit: 1,
        };
        let [x, y] = level.seeds(9, 0..level.ys.len());
        kernels::trace(&flat, &x, &y, &level.values, paper);
        assert!(mask.iter().all(|m| m.load(Ordering::Relaxed) == 0));
        let bright_small = image(8, 8, |_, _| [0.9, 0.9, 0.9, 1.0]);
        assert!(render(Params::default(), &bright_small)
            .pixels
            .iter()
            .all(|p| p[0] == 1.0));
    }

    #[test]
    fn gradient_produces_strokes_and_repeats_for_a_seed() {
        let grad = image(96, 80, |x, y| {
            let v = x as f32 / 95.0;
            [v, v, v, (x + y) as f32 / 200.0]
        });
        let p = Params::default();
        let a = render(p, &grad);
        let b = render(p, &grad);
        assert_eq!(a.pixels, b.pixels);
        assert!(a.pixels.iter().any(|p| p[0] < 1.0));
        assert!(a.pixels.iter().zip(&grad.pixels).all(|(a, b)| a[3] == b[3]));
    }

    #[test]
    fn colour_print_seed_shift_alpha_and_hdr_are_finite() {
        let input = image(100, 80, |x, y| {
            [
                x as f32 / 99.0 * 1.4,
                y as f32 / 79.0,
                0.45,
                if x == 0 { f32::NAN } else { 1.2 },
            ]
        });
        let p = Params {
            mode: Mode::ColourPrint,
            misregistration: 2.6,
            ..Params::default()
        };
        let a = render(p, &input);
        let b = render(p, &input);
        assert_eq!(a.pixels, b.pixels);
        assert!(a.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
        assert!(a.pixels.iter().all(|p| p[3] == 1.0 || p[3] == 0.0));
        let other = render(Params { seed: 4, ..p }, &input);
        assert_ne!(a.pixels, other.pixels);
    }

    #[test]
    fn region_and_worker_count_match_full_render() {
        let input = image(100, 72, |x, y| {
            [x as f32 / 100.0, y as f32 / 72.0, 0.4, 0.7]
        });
        let p = Params {
            mode: Mode::ColourPrint,
            seed: 7,
            ..Params::default()
        };
        let full = render_with_workers(p, &input, 1);
        assert_eq!(full.pixels, render_with_workers(p, &input, 4).pixels);
        let region = Region {
            x: 20,
            y: 15,
            width: 30,
            height: 22,
        };
        let cropped = render_region(p, &input, region);
        assert_eq!(cropped.pixels, full.crop(region).pixels);
    }

    /// Straight pixels of a BGRA8 image with noise, edges and all alphas.
    fn bytes(w: usize, h: usize) -> Vec<u8> {
        let mut state = 7u32;
        (0..w * h)
            .flat_map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let (x, y) = (i % w, i / w);
                let a = if y % 3 == 0 {
                    255
                } else {
                    (state >> 24) as usize
                };
                let v = |s: usize| (((x * s + y * 3) % 256) * a / 255) as u8;
                [v(1), v(2), v(3), a as u8]
            })
            .collect()
    }

    #[test]
    fn colour_plates_multiply_and_shift_with_white_fill() {
        let mask = [0u8, 1, 2, 4, 3, 7].map(AtomicU8::new);
        let input = image(1, 1, |_, _| [0.2, 0.4, 0.6, 1.0]);
        let colours = |mode| {
            let params = Params {
                mode,
                ..Params::default()
            };
            let mut d = draw(params, 1, 1, 1, |y, plane, tone| {
                tone_row(&input.pixels[y..y + 1], plane, tone)
            });
            d.w = 6;
            d.mask = mask
                .iter()
                .map(|m| AtomicU8::new(m.load(Ordering::Relaxed)))
                .collect();
            let mut row = [[0.5, 0.5, 0.5, 1.0]; 6];
            d.paint_row(0, &mut row);
            row.map(|p| [p[0], p[1], p[2]])
        };
        let white = [1.0; 3];
        let (red, green, blue) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        let black = [0.0; 3];
        assert_eq!(
            colours(Mode::ColourPrint),
            [white, red, green, blue, black, black]
        );
        assert_eq!(colours(Mode::Ink)[..2], [white, black]);

        // A plate printed to the left loses what leaves the paper.
        let mask: Vec<AtomicU8> = (0..3).map(|_| AtomicU8::new(0)).collect();
        let paper = Paper {
            mask: &mask,
            w: 3,
            h: 1,
            shift: -1,
            bit: 1,
        };
        paper.line((0, 0), (1, 0));
        let bits: Vec<u8> = mask.iter().map(|m| m.load(Ordering::Relaxed)).collect();
        assert_eq!(bits, [1, 0, 0]);
    }

    #[test]
    fn short_segments_are_bresenham_lines() {
        for (x, y) in (-2i32..=2).flat_map(|x| (-2i32..=2).map(move |y| (x, y))) {
            let sheet = || -> Vec<AtomicU8> { (0..49).map(|_| AtomicU8::new(0)).collect() };
            let (a, b) = (sheet(), sheet());
            let paper = |mask| Paper {
                mask,
                w: 7,
                h: 7,
                shift: 0,
                bit: 1,
            };
            paper(&a).line((3, 3), (3 + x, 3 + y));
            for (x, y) in [(0, 0), (x.signum(), y.signum()), (x, y)] {
                paper(&b).dot(3 + x, 3 + y);
            }
            let bits = |m: &[AtomicU8]| -> Vec<u8> {
                m.iter().map(|m| m.load(Ordering::Relaxed)).collect()
            };
            assert_eq!(bits(&a), bits(&b), "({x}, {y})");
        }
    }

    #[test]
    fn fast_kernels_match_the_plain_ones() {
        for (w, h) in [(1, 1), (7, 5), (61, 40), (200, 90)] {
            let data = bytes(w, h);
            let tones = |plane| -> Vec<f32> {
                let mut fast = vec![0.0; w * h];
                let mut plain = fast.clone();
                for y in 0..h {
                    let row = &data[y * w * 4..(y + 1) * w * 4];
                    tone_row_bgra8(row, plane, &mut fast[y * w..(y + 1) * w]);
                    let p: Vec<[f32; 4]> = row
                        .chunks_exact(4)
                        .map(|p| from_bgra8([p[0], p[1], p[2], p[3]]))
                        .collect();
                    tone_row(&p, plane, &mut plain[y * w..(y + 1) * w]);
                }
                assert_eq!(fast, plain);
                fast
            };
            tones(Plane::Channel(2));
            let tone = tones(Plane::Luminance);
            let read = |y: usize, row: &mut [f32]| row.copy_from_slice(&tone[y * w..(y + 1) * w]);
            let field = tangent_field(Vec::new(), w, h, true, 1, read);
            assert_eq!(
                field.pixels,
                tangent_field(vec![[7.0; 4]; w * h], w, h, true, 3, read).pixels
            );
            let raw = tangent_field(Vec::new(), w, h, false, 2, read);
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();

            let kernel = gaussian_kernel_ruled(4.0, KernelRadius::Sigma4Rounded);
            let src: Vec<f32> = (0..48 + 35 * 48)
                .map(|i| tone[i % tone.len()] - 0.3)
                .collect();
            let (mut a, mut b) = (vec![0.0; 48], vec![0.0; 48]);
            kernels::blur_h(&src[..80], &kernel, &mut a);
            kernels::plain::blur_h(&src[..80], &kernel, &mut b);
            assert_eq!(bits(&a), bits(&b));
            let at: Vec<usize> = (0..36).map(|m| m * 48 % (35 * 48)).collect();
            let (mut a, mut b) = (vec![0.0; 192], vec![0.0; 192]);
            kernels::blur_v4(&src, &at, &kernel, &mut a, 48);
            kernels::plain::blur_v4(&src, &at, &kernel, &mut b, 48);
            assert_eq!(bits(&a), bits(&b));

            let huge: Vec<f32> = (0..35)
                .map(|i| [0.0, -0.0, 1e-20, -3.0, 2.5, 1e30, f32::INFINITY, f32::NAN][i * i % 8])
                .collect();
            for (xx, xy, yy) in [
                (&src[..35], &src[40..75], &src[80..115]),
                (&huge[..], &src[..35], &src[1..36]),
                (&src[..35], &huge[..], &src[1..36]),
                (&huge[..], &huge[..], &huge[..]),
            ] {
                let (mut a, mut b) = ([[0.0; 4]; 35], [[0.0; 4]; 35]);
                kernels::finish(true, [xx, xy, yy], &src, &src, &mut a);
                kernels::plain::finish(0, true, xx, xy, yy, &src, &src, &mut b);
                assert_eq!(bits(a.as_flattened()), bits(b.as_flattened()));
            }

            for (scale, shift) in [(0.25, 0), (1.0, -3), (1.25, 5), (4.0, 2)] {
                for level in levels(w, h, scale, &mut 0) {
                    let [xs, ys] = level.seeds(9, 0..level.ys.len());
                    let mut plain = level.xs.clone();
                    let state = 9u64.wrapping_add(level.first.wrapping_mul(GOLDEN));
                    kernels::plain::jitter(&mut plain, state, level.spacing as f64 / 3.0);
                    assert!(xs.is_empty() || xs[..plain.len()] == plain);
                    let draw = |plain: bool, field: &Field| -> Vec<u8> {
                        let mask: Vec<AtomicU8> = (0..w * h).map(|_| AtomicU8::new(2)).collect();
                        let paper = Paper {
                            mask: &mask,
                            w,
                            h,
                            shift,
                            bit: 1,
                        };
                        if plain {
                            kernels::plain::trace(field, &xs, &ys, &level.values, paper);
                        } else {
                            kernels::trace(field, &xs, &ys, &level.values, paper);
                        }
                        mask.into_iter().map(AtomicU8::into_inner).collect()
                    };
                    let expected = draw(true, &field);
                    for (plain, field) in [(false, &field), (true, &raw), (false, &raw)] {
                        assert_eq!(expected, draw(plain, field), "{w}x{h}, scale {scale}");
                    }
                }
            }
        }
    }

    #[test]
    fn angles_match_the_plain_ones() {
        // Tensors of all sizes and directions; exact octant borders too.
        let mut rng = ae_detmath::SplitMix64::new(5);
        let mut number = || {
            let v = rng.next_f64() as f32 * 2.0 - 1.0;
            let e = (rng.next_f64() * 12.0) as i32;
            let v = v * 10f32.powi(-e);
            if rng.next_f64() < 0.1 {
                (v * 64.0).round()
            } else {
                v
            }
        };
        let tone = [0.5; 8];
        for _ in 0..200_000 {
            let [xx, xy, yy]: [[f32; 8]; 3] =
                std::array::from_fn(|_| std::array::from_fn(|_| number()));
            let (mut a, mut b) = ([[0.0; 4]; 8], [[0.0; 4]; 8]);
            kernels::finish(true, [&xx, &xy, &yy], &tone, &tone, &mut a);
            kernels::plain::finish(0, true, &xx, &xy, &yy, &tone, &tone, &mut b);
            let bits = |v: &[[f32; 4]]| v.iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>();
            assert_eq!(bits(&a), bits(&b), "{xx:?} {xy:?} {yy:?}");
        }
    }

    #[test]
    fn bytes_are_painted_like_floats() {
        // Every alpha under every combination of plates.
        let mut d = draw(Params::default(), 1, 1, 1, |_, _, t| t.fill(1.0));
        for mode in [Mode::Ink, Mode::ColourPrint] {
            let params = Params {
                mode,
                ..Params::default()
            };
            let table = draw(params, 1, 1, 1, |_, _, t| t.fill(1.0));
            (d.colors, d.kept) = (table.colors, table.kept);
            d.w = 256;
            for bits in 0..8 {
                d.mask = (0..256).map(|_| AtomicU8::new(bits)).collect();
                let mut fast: Vec<u8> = (0..=255u8).flat_map(|a| [a / 2, 0, a, a]).collect();
                let mut row: Vec<[f32; 4]> = fast
                    .chunks_exact(4)
                    .map(|p| from_bgra8([p[0], p[1], p[2], p[3]]))
                    .collect();
                d.paint_row_bgra8(0, &mut fast);
                d.paint_row(0, &mut row);
                let slow: Vec<u8> = row
                    .into_iter()
                    .flat_map(ae_plugin_kit::host_pixels::to_bgra8)
                    .collect();
                assert_eq!(fast, slow);
            }
        }
    }
}
