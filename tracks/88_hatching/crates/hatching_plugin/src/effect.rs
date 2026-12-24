//! Deterministic 2D tonal-art-map hatching, based on the round-9
//! `paper_effects_round9.py` prototype (Praun et al., 2001).
//!
//! The renderer uses the prototype's six tone thresholds, spacing, tensor
//! tangent field and bidirectional streamline walk. Its only intentional
//! raster difference is an integer Bresenham approximation of PIL's one-pixel
//! aliased line drawing. The RNG is the repository SplitMix64 stream seeded
//! with 9 + Seed rather than NumPy PCG64.

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::finite_or_zero;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::imaging::{gaussian_kernel_ruled, KernelRadius};
use ae_plugin_kit::parallel::{workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};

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
/// Lines traced per work item.
const LINES_PER_JOB: usize = 512;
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

struct Rng {
    sm: ae_detmath::SplitMix64,
}

impl Rng {
    fn new(seed: i32) -> Self {
        Self {
            sm: ae_detmath::SplitMix64::new((9i64.wrapping_add(seed as i64)) as u64),
        }
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.sm.next_f64()
    }
}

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

/// SciPy reflect (half-sample symmetric), unlike reflect-101.
fn gaussian_reflect(src: &[f32], w: usize, h: usize, sigma: f32, workers: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let kernel = gaussian_kernel_ruled(sigma as f64, KernelRadius::Sigma4Rounded);
    let radius = kernel.len() / 2;
    let taps = kernel.len();
    let mut x_indices = Vec::with_capacity(w * taps);
    for x in 0..w {
        for k in 0..taps {
            x_indices.push(reflect_half_sample(
                x as isize + k as isize - radius as isize,
                w,
            ));
        }
    }
    let mut y_offsets = Vec::with_capacity(h * taps);
    for y in 0..h {
        for k in 0..taps {
            y_offsets.push(reflect_half_sample(y as isize + k as isize - radius as isize, h) * w);
        }
    }
    let mut horizontal = vec![0.0; w * h];
    ae_plugin_kit::parallel::for_each_row_chunk(&mut horizontal, w, workers, |y0, rows| {
        for (dy, row) in rows.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, value) in row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (k, &weight) in kernel.iter().enumerate() {
                    let sx = x_indices[x * taps + k];
                    acc += src[y * w + sx] * weight;
                }
                *value = acc;
            }
        }
    });
    let mut out = vec![0.0; w * h];
    ae_plugin_kit::parallel::for_each_row_chunk(&mut out, w, workers, |y0, rows| {
        for (dy, row) in rows.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, value) in row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (k, &weight) in kernel.iter().enumerate() {
                    let source_row = y_offsets[y * taps + k];
                    acc += horizontal[source_row + x] * weight;
                }
                *value = acc;
            }
        }
    });
    out
}

#[inline]
fn sample(src: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = src[y0 * w + x0] * (1.0 - fx) + src[y0 * w + x1] * fx;
    let b = src[y1 * w + x0] * (1.0 - fx) + src[y1 * w + x1] * fx;
    a * (1.0 - fy) + b * fy
}

fn gradient(src: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0; w * h];
    let mut gy = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            gx[i] = if w <= 1 {
                0.0
            } else if x == 0 {
                src[i + 1] - src[i]
            } else if x + 1 == w {
                src[i] - src[i - 1]
            } else {
                (src[i + 1] - src[i - 1]) * 0.5
            };
            gy[i] = if h <= 1 {
                0.0
            } else if y == 0 {
                src[i + w] - src[i]
            } else if y + 1 == h {
                src[i] - src[i - w]
            } else {
                (src[i + w] - src[i - w]) * 0.5
            };
        }
    }
    (gx, gy)
}

fn tangent_field(
    tone: &[f32],
    w: usize,
    h: usize,
    workers: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let blurred = gaussian_reflect(tone, w, h, TANGENT_SIGMA, workers);
    let (gx, gy) = gradient(&blurred, w, h);
    let grad: Vec<f32> = gx
        .iter()
        .zip(&gy)
        .map(|(x, y)| (x * x + y * y).sqrt())
        .collect();
    let xx: Vec<f32> = gx.iter().map(|v| v * v).collect();
    let xy: Vec<f32> = gx.iter().zip(&gy).map(|(x, y)| x * y).collect();
    let yy: Vec<f32> = gy.iter().map(|v| v * v).collect();
    let jxx = gaussian_reflect(&xx, w, h, TENSOR_SIGMA, workers);
    let jxy = gaussian_reflect(&xy, w, h, TENSOR_SIGMA, workers);
    let jyy = gaussian_reflect(&yy, w, h, TENSOR_SIGMA, workers);
    let mut turned = vec![[0.0f32; 2]; w * h];
    ae_plugin_kit::parallel::for_each_row_chunk(&mut turned, w.max(1), workers, |y0, rows| {
        for (i, t) in (y0 * w..).zip(rows.iter_mut()) {
            let theta = (0.5f64
                * ae_detmath::atan2((2.0 * jxy[i]) as f64, (jxx[i] - jyy[i]) as f64))
                as f32;
            let (s, c) = ae_detmath::sin_cos(theta as f64 + core::f64::consts::FRAC_PI_2);
            *t = [c as f32, s as f32];
        }
    });
    let (tx, ty) = turned.into_iter().map(|[x, y]| (x, y)).unzip();
    (tx, ty, grad)
}

#[derive(Clone, Copy)]
struct Point {
    x: f32,
    y: f32,
}

fn raster_segment(canvas: &mut [[u8; 3]], w: usize, h: usize, a: Point, b: Point, color: [u8; 3]) {
    if w == 0 || h == 0 {
        return;
    }
    // Pillow's coordinate conversion truncates positive fractional values.
    let mut x0 = a.x as isize;
    let mut y0 = a.y as isize;
    let x1 = b.x as isize;
    let y1 = b.y as isize;
    // Standard symmetric integer Bresenham: an exact half-error advances
    // both axes, matching its `>=` / `<=` tie rule deterministically.
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && y0 >= 0 && x0 < w as isize && y0 < h as isize {
            canvas[y0 as usize * w + x0 as usize] = color;
        }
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

#[allow(clippy::too_many_arguments)]
fn trace_level(
    tone: &[f32],
    tx: &[f32],
    ty: &[f32],
    grad: &[f32],
    w: usize,
    h: usize,
    threshold: f32,
    spacing: f32,
    angle: f32,
    step: f32,
    rng: &mut Rng,
    workers: usize,
) -> Vec<Vec<Point>> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut xs = Vec::new();
    let mut x = spacing * 0.5;
    while x < w as f32 {
        xs.push(x);
        x += spacing;
    }
    let mut ys = Vec::new();
    let mut y = spacing * 0.5;
    while y < h as f32 {
        ys.push(y);
        y += spacing;
    }
    let mut seeds = Vec::with_capacity(xs.len() * ys.len());
    // Match NumPy's vector calls: consume the entire x jitter array first,
    // then the entire y jitter array, both in row-major mesh order.
    for &gy in &ys {
        for &gx in &xs {
            seeds.push(Point {
                x: (gx as f64 + rng.uniform(-(spacing as f64) / 3.0, (spacing as f64) / 3.0))
                    as f32,
                y: gy,
            });
        }
    }
    for p in &mut seeds {
        p.y = (p.y as f64 + rng.uniform(-(spacing as f64) / 3.0, (spacing as f64) / 3.0)) as f32;
    }
    let (si, co) = ae_detmath::sin_cos(angle as f64);
    let co = co as f32;
    let si = si as f32;
    let mut kept = Vec::new();
    for p in seeds {
        if sample(tone, w, h, p.x, p.y) >= threshold {
            continue;
        }
        if threshold == THRESHOLDS[0] && sample(grad, w, h, p.x, p.y) <= LIGHT_GRAD_MIN {
            continue;
        }
        let mut dx = sample(tx, w, h, p.x, p.y);
        let mut dy = sample(ty, w, h, p.x, p.y);
        if angle != 0.0 {
            (dx, dy) = (dx * co - dy * si, dx * si + dy * co);
        }
        let norm = (dx * dx + dy * dy).sqrt() + 1.0e-12;
        kept.push((p, dx / norm, dy / norm));
    }
    // The random numbers are used up above, so every line is a function
    // of its own seed; the order of the lines is kept.
    let kept = &kept;
    let traced =
        ae_plugin_kit::parallel::par_map(kept.len().div_ceil(LINES_PER_JOB), workers, |job| {
            let from = job * LINES_PER_JOB;
            let mut lines = Vec::with_capacity(LINES_PER_JOB);
            for &(seed, dx, dy) in &kept[from..(from + LINES_PER_JOB).min(kept.len())] {
                let walk = |direction: f32| -> Vec<Point> {
                    let mut cx = seed.x;
                    let mut cy = seed.y;
                    let mut vx = dx * direction;
                    let mut vy = dy * direction;
                    let mut points = vec![Point { x: cx, y: cy }];
                    for _ in 0..MAX_STEPS {
                        let nx = cx + step * vx;
                        let ny = cy + step * vy;
                        let t = sample(tone, w, h, nx, ny);
                        let mut ax = sample(tx, w, h, nx, ny);
                        let mut ay = sample(ty, w, h, nx, ny);
                        if angle != 0.0 {
                            (ax, ay) = (ax * co - ay * si, ax * si + ay * co);
                        }
                        // Preserve the prototype's raw tangent dot products here.
                        let dot = ax * vx + ay * vy;
                        if dot < 0.0 {
                            ax = -ax;
                            ay = -ay;
                        }
                        let cosang = (ax * vx + ay * vy).clamp(-1.0, 1.0);
                        let ok = t < threshold + 0.08
                            && cosang > 0.5
                            && nx > 0.0
                            && nx < (w - 1) as f32
                            && ny > 0.0
                            && ny < (h - 1) as f32;
                        if !ok {
                            break;
                        }
                        cx = nx;
                        cy = ny;
                        vx = ax;
                        vy = ay;
                        points.push(Point { x: cx, y: cy });
                    }
                    points
                };
                let mut backward = walk(-1.0);
                backward.reverse();
                let forward = walk(1.0);
                backward.extend(forward);
                let mut clean = Vec::with_capacity(backward.len());
                for p in backward {
                    if clean.last().is_none_or(|q: &Point| {
                        (p.x - q.x).abs() > 1e-9 || (p.y - q.y).abs() > 1e-9
                    }) {
                        clean.push(p);
                    }
                }
                if clean.len() >= 2 {
                    lines.push(clean);
                }
            }
            lines
        });
    traced.into_iter().flatten().collect()
}

#[allow(clippy::too_many_arguments)]
fn plate(
    tone: &[f32],
    w: usize,
    h: usize,
    params: Params,
    color: [u8; 3],
    rng: &mut Rng,
    workers: usize,
) -> Vec<[u8; 3]> {
    let (tx, ty, grad) = tangent_field(tone, w, h, workers);
    let mut canvas = vec![[255u8; 3]; w * h];
    for k in 0..THRESHOLDS.len() {
        let spacing = SPACINGS[k] * params.scale;
        let lines = trace_level(
            tone,
            &tx,
            &ty,
            &grad,
            w,
            h,
            THRESHOLDS[k],
            spacing,
            LEVEL_ANGLES[k],
            STEP * params.scale,
            rng,
            workers,
        );
        for line in lines {
            for pair in line.windows(2) {
                raster_segment(&mut canvas, w, h, pair[0], pair[1], color);
            }
        }
    }
    canvas
}

fn merge_plates(plates: [&[[u8; 3]]; 3], w: usize, h: usize, shift: isize) -> Vec<[u8; 3]> {
    let mut result = vec![[255u8; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut out = [255u8; 3];
            for (plate_index, dx) in [(-shift), 0, shift].into_iter().enumerate() {
                let sx = x as isize - dx;
                if sx >= 0 && sx < w as isize {
                    let px = plates[plate_index][y * w + sx as usize];
                    for c in 0..3 {
                        out[c] = ((out[c] as u16 * px[c] as u16) / 255) as u8;
                    }
                }
            }
            result[y * w + x] = out;
        }
    }
    result
}

fn render_full(params: Params, input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return Image::new(w, h, Vec::new());
    }
    let mut alpha = Vec::with_capacity(w * h);
    let mut rgb = Vec::with_capacity(w * h);
    for p in &input.pixels {
        rgb.push([
            finite_or_zero(p[0]),
            finite_or_zero(p[1]),
            finite_or_zero(p[2]),
        ]);
        alpha.push(if p[3].is_finite() {
            p[3].clamp(0.0, 1.0)
        } else {
            0.0
        });
    }
    let mut rng = Rng::new(params.seed);
    let result = match params.mode {
        Mode::Ink => {
            let tone: Vec<f32> = rgb
                .iter()
                .map(|p| p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722)
                .collect();
            plate(&tone, w, h, params, [0, 0, 0], &mut rng, workers)
        }
        Mode::ColourPrint => {
            let channels = [0usize, 1, 2];
            let inks = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];
            let mut plates = Vec::with_capacity(3);
            for ch in channels {
                let tone: Vec<f32> = rgb.iter().map(|p| p[ch]).collect();
                plates.push(plate(&tone, w, h, params, inks[ch], &mut rng, workers));
            }
            merge_plates(
                [&plates[0], &plates[1], &plates[2]],
                w,
                h,
                params.misregistration.round() as isize,
            )
        }
    };
    let pixels = result
        .into_iter()
        .zip(alpha)
        .map(|(c, a)| {
            [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
                a,
            ]
        })
        .collect();
    Image::new(w, h, pixels)
}

/// Render the entire layer.
pub fn render(params: Params, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(params, input, workers)
}

/// Render the whole layer, then crop `region`, so partial renders share the
/// same hatching grid and random stream as a full render.
pub fn render_region(params: Params, input: &Image, region: Region) -> Image {
    render(params, input).crop(region)
}

/// Worker-count-invariant render entry point, used by native parity tests.
pub fn render_with_workers(params: Params, input: &Image, workers: usize) -> Image {
    render_full(params.sanitized(), input, workers.max(1))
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
        let flat_tone = vec![0.55; 80 * 80];
        let flat_grad = vec![0.0; 80 * 80];
        let tx = vec![1.0; 80 * 80];
        let ty = vec![0.0; 80 * 80];
        let mut rng = Rng::new(0);
        assert!(trace_level(
            &flat_tone,
            &tx,
            &ty,
            &flat_grad,
            80,
            80,
            THRESHOLDS[0],
            SPACINGS[0],
            0.0,
            STEP,
            &mut rng,
            1,
        )
        .is_empty());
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

    #[test]
    fn colour_plates_multiply_and_shift_with_white_fill() {
        let red = vec![[255, 255, 255], [255, 0, 0], [255, 255, 255]];
        let green = vec![[255, 255, 255]; 3];
        let blue = vec![[255, 255, 255]; 3];
        let merged = merge_plates([&red, &green, &blue], 3, 1, 1);
        assert_eq!(merged[0], [255, 0, 0]); // red plate is shifted left
        assert_eq!(merged[1], [255, 255, 255]);
        assert_eq!(merged[2], [255, 255, 255]); // outside fill remains white

        let cyan = vec![[255, 255, 255], [0, 255, 255], [255, 255, 255]];
        let magenta = vec![[255, 255, 255]; 3];
        let yellow = vec![[255, 255, 255]; 3];
        let mult = merge_plates([&cyan, &magenta, &yellow], 3, 1, 0);
        assert_eq!(mult[1], [0, 255, 255]);

        let blue = vec![[255, 255, 255], [0, 0, 255], [255, 255, 255]];
        let white = vec![[255, 255, 255]; 3];
        let shifted_blue = merge_plates([&white, &white, &blue], 3, 1, 1);
        assert_eq!(shifted_blue[2], [0, 0, 255]);
    }
}
