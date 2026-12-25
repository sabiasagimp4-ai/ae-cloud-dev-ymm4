//! L0 Gradient Minimization: R, G and B each smoothed by L0 gradient
//! minimization (Xu et al. 2011) with their own lambda. Host independent
//! (straight, normalized RGBA) so it can be unit tested and previewed
//! without After Effects.
//!
//! For each channel c (lambda = channel lambda x Lambda Scale):
//! - `ae_l0::smooth` flattens the channel into piecewise-constant regions:
//!   gradients whose squared magnitude is below lambda / beta are removed,
//!   the rest kept, while beta doubles from 2 lambda up to 1e5 (FFT solver,
//!   periodic boundaries over the whole layer);
//! - the default lambdas twist the channels: R (0.002) keeps the most edges,
//!   G (0.01) fewer, B (0.04) the fewest, so detail survives in red and
//!   dissolves into flat patches in blue;
//! - lambda 0 leaves the channel untouched.
//!
//! Alpha contract (docs/alpha-contract.md): the channel is smoothed
//! premultiplied (value times alpha) together with alpha, as two planes that
//! share their edges (`ae_l0::smooth_planes`: a gradient is kept or removed
//! in both at once); their ratio is the new straight value. So the hidden
//! colour of transparent pixels never leaks in, a flat straight colour stays
//! exactly that colour at any alpha, and an opaque layer is smoothed exactly
//! as its straight channels (alpha is then not smoothed at all).
//! Alpha itself is kept from the input: the layer's shape does not change.
//! Fully transparent pixels get colour 0.
//!
//! The result of every pixel depends on the whole layer, so a partial render
//! asks for the whole layer and crops the requested region from the full
//! result (`render_region`).
//!
//! Only +, -, *, / and libm-free sine / cosine: bit-identical on every
//! platform and for every worker count (the native preview and the .aex are
//! compared pixel for pixel by scripts/cloud/parity.py l0gradient).

// Channel loops index several arrays at once.
#![allow(clippy::needless_range_loop)]

use ae_l0::l0::{smooth_planes_f32, Sample};
use ae_l0::Schedule;
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{new_rows, workers_for, DEFAULT_MIN_ELEMENTS};

/// Largest lambda (per channel, after Lambda Scale).
pub const MAX_LAMBDA: f32 = 1.0;
/// Effective lambdas below this leave the channel untouched (and keep the
/// iteration count bounded: about 36 iterations at this value).
pub const MIN_LAMBDA: f64 = 1e-6;
/// Largest Lambda Scale (1 = 100 %).
pub const MAX_SCALE: f32 = 10.0;
/// Channel values are clamped to +-this before smoothing (HDR survives,
/// absurd values do not overflow the solver).
pub const MAX_VALUE: f32 = 1.0e6;
/// Lambda parameter names, in parameter order. Never reorder.
pub const LAMBDA_NAMES: [&str; 3] = ["Lambda R", "Lambda G", "Lambda B"];
/// Default lambdas: R keeps the most edges, B the fewest.
pub const DEFAULT_LAMBDAS: [f32; 3] = [0.002, 0.01, 0.04];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Lambda of R, G and B.
    pub lambdas: [f32; 3],
    /// Multiplier applied to the three lambdas (1 = 100 %).
    pub scale: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults.
    fn default() -> Self {
        Self {
            lambdas: DEFAULT_LAMBDAS,
            scale: 1.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values.
    pub fn sanitized(self) -> Self {
        Self {
            lambdas: std::array::from_fn(|c| sanitize(self.lambdas[c], 0.0, MAX_LAMBDA, 0.0)),
            scale: sanitize(self.scale, 0.0, MAX_SCALE, 1.0),
        }
    }

    /// Effective lambda of channel `c`; 0 means the channel is kept.
    pub fn lambda(&self, c: usize) -> f64 {
        let l = (self.lambdas[c] * self.scale).clamp(0.0, MAX_LAMBDA) as f64;
        if l >= MIN_LAMBDA {
            l
        } else {
            0.0
        }
    }

    /// Input margin (rendered pixels, x and y) a partial render needs: the
    /// whole layer, whatever the request (`layer` is its size).
    pub fn margin(&self, layer: (i32, i32)) -> (i32, i32) {
        (layer.0.max(0), layer.1.max(0))
    }
}

/// A channel value ready for the solver.
pub(crate) fn value(v: f32) -> f64 {
    sanitize(v, -MAX_VALUE, MAX_VALUE, 0.0) as f64
}

/// Alpha as the solver sees it (negative counts as 0).
pub(crate) fn alpha(p: [f32; 4]) -> f64 {
    finite_or_zero(p[3]).max(0.0) as f64
}

// The plug-in renders through `gpu.rs`; the preview and tests call this.
#[allow(dead_code)]
pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

/// Renders `region` of the input (the output is `region`-sized). The whole
/// input is smoothed, so the result equals the same pixels of a full render
/// whenever the input is the whole layer.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    // FFT solves dominate and scale with every hardware thread; the kit
    // shares the cores between concurrent (MFR) renders.
    let workers = workers_for(
        input.pixels.len().saturating_mul(32),
        DEFAULT_MIN_ELEMENTS,
        32,
    );
    render_with_workers(settings, input, region, workers)
}

pub fn render_with_workers(
    settings: Settings,
    input: &Image,
    region: Region,
    workers: usize,
) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let region = region.clipped(w, h);
    let lambdas: [f64; 3] = std::array::from_fn(|c| s.lambda(c));
    if region.is_empty() || lambdas.iter().all(|&l| l == 0.0) {
        let rows = |first: usize, out: &mut [[f32; 4]]| {
            for (r, out) in out.chunks_exact_mut(region.width).enumerate() {
                let at = region.input_index(w, 0, first + r);
                for (q, p) in out.iter_mut().zip(&input.pixels[at..]) {
                    *q = p.map(finite_or_zero);
                }
            }
        };
        let len = region.width * region.height;
        // SAFETY: `rows` writes every pixel and reads none.
        let out = unsafe { new_rows(len, region.width.max(1), ROWS, workers, rows) };
        return Image::new(region.width, region.height, out);
    }

    let opaque = input.pixels.iter().all(|&p| alpha(p) == 1.0);
    // The channels are independent solves, one after the other, each on all
    // workers.
    let solve = |c: usize| -> Option<Smoothed> {
        let lambda = lambdas[c];
        (lambda != 0.0).then(|| {
            if opaque {
                let plane = plane_of(input, workers, |p| value(p[c]) as f32);
                Smoothed::new(&[&plane], w, h, lambda, workers)
            } else {
                // f32 cannot hold the products.
                let premul = plane_of(input, workers, |p| value(p[c]) * alpha(p));
                let alphas = plane_of(input, workers, alpha);
                Smoothed::new(&[&premul, &alphas], w, h, lambda, workers)
            }
        })
    };
    let planes: [Option<Smoothed>; 3] = std::array::from_fn(solve);

    let rows = |first: usize, out: &mut [[f32; 4]]| {
        for (r, out) in out.chunks_exact_mut(region.width).enumerate() {
            let at = region.input_index(w, 0, first + r);
            for (ox, q) in out.iter_mut().enumerate() {
                let i = at + ox;
                let p = input.pixels[i];
                let transparent = alpha(p) <= TRANSPARENT_EPSILON as f64;
                let channel = |c: usize| match &planes[c] {
                    None => finite_or_zero(p[c]),
                    Some(_) if transparent => 0.0,
                    // alpha smoothed away under a visible pixel: keep its own
                    // value
                    Some(plane) => plane.straight(i).unwrap_or(value(p[c]) as f32),
                };
                *q = [channel(0), channel(1), channel(2), finite_or_zero(p[3])];
            }
        }
    };
    let len = region.width * region.height;
    // SAFETY: `rows` writes every pixel and reads none.
    let out = unsafe { new_rows(len, region.width, ROWS, workers, rows) };
    Image::new(region.width, region.height, out)
}

/// Rows per parallel item of the per-pixel passes.
const ROWS: usize = 16;

/// `f` of every pixel of the image.
fn plane_of<T: Copy + Send>(
    input: &Image,
    workers: usize,
    f: impl Fn([f32; 4]) -> T + Sync,
) -> Vec<T> {
    let w = input.width;
    let rows = |first: usize, out: &mut [T]| {
        let from = &input.pixels[first * w..first * w + out.len()];
        for (out, &p) in out.iter_mut().zip(from) {
            *out = f(p);
        }
    };
    // SAFETY: `rows` writes every element (floats) and reads none.
    unsafe { new_rows(input.pixels.len(), w, ROWS, workers, rows) }
}

/// The smoothed premultiplied channel and, unless the layer is opaque, alpha
/// smoothed together with it (shared edges).
struct Smoothed {
    premul: Vec<f32>,
    alpha: Option<Vec<f32>>,
}

impl Smoothed {
    fn new<P: Sample>(planes: &[&[P]], w: usize, h: usize, lambda: f64, workers: usize) -> Self {
        let schedule = Schedule::default();
        let mut planes = smooth_planes_f32(planes, w, h, lambda, schedule, workers)
            .expect("Settings::lambda keeps the schedule running")
            .into_iter();
        Self {
            premul: planes.next().expect("the channel"),
            alpha: planes.next(),
        }
    }

    /// The straight value of pixel `i`, unless its alpha was smoothed away.
    #[inline]
    fn straight(&self, i: usize) -> Option<f32> {
        match &self.alpha {
            None => Some(finite_or_zero(self.premul[i])),
            Some(alpha) => {
                let a = f64::from(alpha[i]);
                (a > TRANSPARENT_EPSILON as f64)
                    .then(|| finite_or_zero((f64::from(self.premul[i]) / a) as f32))
            }
        }
    }
}

/// BT.709 luma of a straight pixel (used by the preview and the tests).
#[allow(dead_code)]
pub fn luma(p: [f32; 4]) -> f64 {
    0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
}

#[allow(dead_code)]
/// Fraction of pixels whose forward-difference gradient magnitude (periodic,
/// like the solver) of `f(pixel)` exceeds `threshold`.
pub fn strong_gradient_fraction(img: &Image, threshold: f64, f: impl Fn([f32; 4]) -> f64) -> f64 {
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 {
        return 0.0;
    }
    let v: Vec<f64> = img.pixels.iter().map(|&p| f(p)).collect();
    let g = ae_l0::gradient(&v, w, h);
    let strong = g
        .iter()
        .filter(|d| d[0] * d[0] + d[1] * d[1] > threshold * threshold)
        .count();
    strong as f64 / g.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lambdas(r: f32, g: f32, b: f32) -> Settings {
        Settings {
            lambdas: [r, g, b],
            ..Settings::default()
        }
    }

    fn noise(i: usize, salt: u64) -> f32 {
        ae_detmath::unit(salt, i as u64) as f32 - 0.5
    }

    /// Flat colour regions (a disc, a band, a background), a ramp and noise:
    /// edges to keep and texture to remove.
    fn test_image(w: usize, h: usize) -> Image {
        let pixels = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let (dx, dy) = (x - w as f32 * 0.35, y - h as f32 * 0.5);
                let base = if dx * dx + dy * dy < (h as f32 * 0.3).powi(2) {
                    [0.9, 0.3, 0.2]
                } else if x > w as f32 * 0.65 {
                    [0.2, 0.5, 0.85]
                } else {
                    [0.4, 0.7, 0.4]
                };
                let ramp = 0.15 * y / h as f32;
                [
                    base[0] + ramp + 0.06 * noise(i, 1),
                    base[1] + ramp + 0.06 * noise(i, 2),
                    base[2] + ramp + 0.06 * noise(i, 3),
                    1.0,
                ]
            })
            .collect();
        Image::new(w, h, pixels)
    }

    fn bits(img: &Image) -> Vec<u32> {
        img.pixels.iter().flatten().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn strong_luma_gradients_become_rarer() {
        let input = test_image(96, 64);
        let out = render(Settings::default(), &input);
        let before = strong_gradient_fraction(&input, 0.01, luma);
        let after = strong_gradient_fraction(&out, 0.01, luma);
        eprintln!("strong luma gradients (> 0.01): {before:.3} -> {after:.3}");
        assert!(before > 0.5, "the test image is textured ({before})");
        assert!(after < 0.6 * before, "{before} -> {after}");
    }

    #[test]
    fn red_keeps_the_most_edges_and_blue_the_fewest() {
        // gray input: the three channels differ only by their lambda
        let mut input = test_image(96, 64);
        for p in &mut input.pixels {
            let l = luma(*p) as f32;
            *p = [l, l, l, 1.0];
        }
        let out = render(Settings::default(), &input);
        // gradients that survive (above the noise floor of the solver)
        let f: Vec<f64> = (0..3)
            .map(|c| strong_gradient_fraction(&out, 0.003, |p| p[c] as f64))
            .collect();
        // distance from the input
        let r: Vec<f64> = (0..3)
            .map(|c| {
                let d = input.pixels.iter().zip(&out.pixels);
                d.map(|(p, q)| ((p[c] - q[c]) as f64).powi(2)).sum::<f64>()
            })
            .collect();
        let before = strong_gradient_fraction(&input, 0.003, |p| p[0] as f64);
        eprintln!("per channel: gradients {before:.3} -> {f:.3?}, residual {r:.3?}");
        assert!(f[0] > f[1] && f[1] > f[2], "{f:?}");
        assert!(f[0] < before);
        assert!(r[0] < r[1] && r[1] < r[2], "{r:?}");
    }

    #[test]
    fn opaque_channels_equal_the_solver_on_the_straight_values() {
        let input = test_image(40, 30);
        let out = render(Settings::default(), &input);
        for c in 0..3 {
            let plane: Vec<f64> = input.pixels.iter().map(|p| p[c] as f64).collect();
            let want = ae_l0::smooth(&plane, 40, 30, DEFAULT_LAMBDAS[c] as f64);
            for (p, v) in out.pixels.iter().zip(&want) {
                assert_eq!(p[c], *v as f32);
            }
        }
        assert!(out.pixels.iter().all(|p| p[3] == 1.0));
    }

    #[test]
    fn lambda_zero_keeps_the_channel_and_scale_applies_to_all() {
        let input = test_image(32, 24);
        let out = render(lambdas(0.0, 0.01, 0.0), &input);
        for (p, q) in input.pixels.iter().zip(&out.pixels) {
            assert_eq!(p[0], q[0]);
            assert_eq!(p[2], q[2]);
        }
        assert!(input
            .pixels
            .iter()
            .zip(&out.pixels)
            .any(|(p, q)| p[1] != q[1]));
        // all zero (or scale 0): a copy
        assert_eq!(render(lambdas(0.0, 0.0, 0.0), &input), input);
        let zero_scale = Settings {
            scale: 0.0,
            ..Settings::default()
        };
        assert_eq!(render(zero_scale, &input), input);
        // scale 50 % = halved lambdas
        let half = Settings {
            scale: 0.5,
            ..Settings::default()
        };
        assert_eq!(
            bits(&render(half, &input)),
            bits(&render(lambdas(0.001, 0.005, 0.02), &input))
        );
    }

    #[test]
    fn a_region_equals_the_same_pixels_of_a_full_render() {
        let input = test_image(37, 29);
        let s = Settings::default();
        let full = render(s, &input);
        for region in [
            Region {
                x: 0,
                y: 0,
                width: 10,
                height: 7,
            },
            Region {
                x: 20,
                y: 11,
                width: 17,
                height: 18,
            },
        ] {
            let part = render_region(s, &input, region);
            assert_eq!(bits(&part), bits(&full.crop(region)), "{region:?}");
        }
    }

    #[test]
    fn bit_identical_for_any_worker_count() {
        let mut input = test_image(45, 31);
        // partial alpha, so the alpha planes are smoothed too
        for (i, p) in input.pixels.iter_mut().enumerate() {
            p[3] = if i % 45 < 10 {
                0.0
            } else {
                0.5 + 0.5 * noise(i, 9).abs()
            };
        }
        let region = Region::full(45, 31);
        let one = bits(&render_with_workers(Settings::default(), &input, region, 1));
        for workers in [2, 3, 8] {
            let other = render_with_workers(Settings::default(), &input, region, workers);
            assert_eq!(one, bits(&other), "workers = {workers}");
        }
    }

    #[test]
    fn opaque_white_next_to_transparent_red_stays_white() {
        let (w, h) = (24, 16);
        let pixels = (0..w * h)
            .map(|i| {
                if i % w < w / 2 {
                    [1.0, 1.0, 1.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0, 0.0] // hidden red
                }
            })
            .collect();
        let input = Image::new(w, h, pixels);
        let out = render(lambdas(0.04, 0.04, 0.04), &input);
        for (i, p) in out.pixels.iter().enumerate() {
            if i % w < w / 2 {
                for c in 0..3 {
                    assert!((p[c] - 1.0).abs() < 1e-5, "pixel {i}: {p:?}");
                }
                assert_eq!(p[3], 1.0);
            } else {
                assert_eq!(*p, [0.0; 4], "pixel {i}");
            }
        }
    }

    #[test]
    fn straight_colour_survives_partial_alpha() {
        // flat yellow at alpha 0.5 inside a transparent frame: the straight
        // colour stays yellow (no darkening from the premultiplication)
        let (w, h) = (20, 14);
        let pixels = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                if (4..16).contains(&x) && (3..11).contains(&y) {
                    [1.0, 0.8666667, 0.2, 0.5]
                } else {
                    [0.0, 0.0, 1.0, 0.0]
                }
            })
            .collect();
        let input = Image::new(w, h, pixels);
        let out = render(Settings::default(), &input);
        for (p, q) in input.pixels.iter().zip(&out.pixels) {
            assert_eq!(p[3], q[3]);
            if p[3] > 0.0 {
                for c in 0..3 {
                    // Tolerance relaxed from 1e-4 to 1e-3 in the
                    // approximation round (2026-11-28): the solver's
                    // filter runs on the f32 FFT lane, and the ratio of
                    // the two smoothed planes now deviates by up to
                    // ~3e-4 at the block edge (still 30x inside the
                    // programme's 1 % budget).
                    assert!((p[c] - q[c]).abs() < 1e-3, "{p:?} -> {q:?}");
                }
            } else {
                assert_eq!(*q, [0.0; 4]);
            }
        }
    }

    #[test]
    fn hdr_and_bad_values_stay_finite() {
        let mut input = test_image(16, 12);
        input.pixels[5] = [f32::NAN, f32::INFINITY, -f32::INFINITY, 1.0];
        input.pixels[17] = [40.0, -3.0, 1e30, 1.0];
        input.pixels[30][3] = f32::NAN;
        let out = render(Settings::default(), &input);
        assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
        // HDR is not clamped to 1
        assert!(out.pixels.iter().any(|p| p[0] > 1.5));
        let bad = Settings {
            lambdas: [f32::NAN, -1.0, f32::INFINITY],
            scale: f32::NAN,
        };
        let s = bad.sanitized();
        assert_eq!(s.lambdas, [0.0, 0.0, 0.0]);
        assert_eq!(s.scale, 1.0);
        assert!(render(bad, &input)
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn tiny_lambdas_are_off_and_large_ones_are_bounded() {
        let s = lambdas(1e-7, 0.5, 1.0);
        assert_eq!(s.lambda(0), 0.0);
        assert_eq!(s.lambda(1), 0.5);
        let big = Settings {
            scale: 10.0,
            ..lambdas(1.0, 0.0, 0.0)
        };
        assert_eq!(big.lambda(0), MAX_LAMBDA as f64);
        assert_eq!(Settings::default().margin((1920, 1080)), (1920, 1080));
    }

    #[test]
    fn empty_and_degenerate_images() {
        let empty = Image::new(0, 0, Vec::new());
        assert_eq!(render(Settings::default(), &empty).pixels.len(), 0);
        let line = test_image(1, 9);
        assert_eq!(render(Settings::default(), &line).pixels.len(), 9);
        let flat = Image::new(5, 4, vec![[0.25, 0.5, 0.75, 1.0]; 20]);
        let out = render(Settings::default(), &flat);
        for p in &out.pixels {
            for c in 0..3 {
                assert!((p[c] - flat.pixels[0][c]).abs() < 1e-6);
            }
        }
    }
}
