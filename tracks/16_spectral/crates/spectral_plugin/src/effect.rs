//! Spectral lateral chromatic aberration, following `fx_spectral` in
//! `optical_daily_prototypes2.py`. Each of thirteen wavelength bands is
//! magnified about a user-selected centre, then camera RGB sensitivities
//! reconstruct the output colour.
//!
//! Coordinates use bilinear sampling with nearest-edge extension. Colours
//! are decoded to linear light before splitting into bands and encoded back
//! to sRGB after reconstruction. Alpha stays straight and unchanged for
//! valid values. All nonlinear math uses `ae_detmath` for native/plug-in
//! consistency.

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::srgb_to_linear_f64;
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

pub(crate) const BAND_COUNT: usize = 13;
const LAMBDA_MIN: f64 = 430.0;
const LAMBDA_STEP: f64 = 20.0;
const DISPERSION_OFFSET: f64 = 1.0 / (550.0 * 550.0);
const DISPERSION_NORMALIZER: f64 = 1.0 / (430.0 * 430.0) - DISPERSION_OFFSET;
const MAX_LINEAR: f32 = 1.0e30;

/// Largest dispersion, in percent.
pub const MAX_DISPERSION: f32 = 20.0;
pub const CENTER_MIN: f32 = 0.0;
pub const CENTER_MAX: f32 = 100.0;

/// Controls lateral chromatic aberration. Centre coordinates are percentages
/// of the image extent; 50% maps to `(dimension - 1) / 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Maximum fractional magnification difference, in percent.
    pub dispersion: f32,
    /// Optical centre as a percentage of image width.
    pub center_x: f32,
    /// Optical centre as a percentage of image height.
    pub center_y: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            dispersion: 1.6,
            center_x: 50.0,
            center_y: 50.0,
        }
    }
}

impl Settings {
    /// Clamp finite parameters to their supported ranges; non-finite values
    /// fall back to the defaults.
    pub fn sanitized(self) -> Self {
        let d = Self::default();
        Self {
            dispersion: sanitize(self.dispersion, 0.0, MAX_DISPERSION, d.dispersion),
            center_x: sanitize(self.center_x, CENTER_MIN, CENTER_MAX, d.center_x),
            center_y: sanitize(self.center_y, CENTER_MIN, CENTER_MAX, d.center_y),
        }
    }
}

/// Decode sRGB, keeping HDR values. The finite input clamp avoids overflow
/// in the f32 linear-light working buffer for extreme finite inputs.
/// The transfer itself is the shared f64 core; this track's guard is
/// the clamp to +-MAX_LINEAR around it.
fn srgb_to_linear(v: f32) -> f32 {
    let x = srgb_to_linear_f64(finite_or_zero(v));
    x.clamp(-(MAX_LINEAR as f64), MAX_LINEAR as f64) as f32
}

/// Encode linear light held in f64: clamp to the working range,
/// then the shared plain pair (its negative clip is a no-op here).
fn linear_to_srgb(v: f64) -> f32 {
    let v = v.clamp(0.0, MAX_LINEAR as f64) as f32;
    ae_plugin_kit::imaging::linear_to_srgb(v)
}

/// Camera RGB response at wavelength index `k`, using the prototype's
/// Gaussian sensitivity curves (red 605/55, green 535/48, blue 460/42 nm).
pub(crate) fn response(k: usize) -> [f64; 3] {
    let wavelength = LAMBDA_MIN + LAMBDA_STEP * k as f64;
    let gaussian = |center: f64, sigma: f64| {
        let offset = (wavelength - center) / sigma;
        ae_detmath::exp(-0.5 * (offset * offset))
    };
    [
        gaussian(605.0, 55.0),
        gaussian(535.0, 48.0),
        gaussian(460.0, 42.0),
    ]
}

/// Inverse of RᵀR for the fixed 13-band response matrix. This tiny matrix is
/// calculated once per render using a fixed operation order.
pub(crate) fn normal_inverse(resp: &[[f64; 3]; BAND_COUNT]) -> [[f64; 3]; 3] {
    let mut a = [[0.0f64; 3]; 3];
    for response in resp {
        for (row, &left) in a.iter_mut().zip(response) {
            for (entry, &right) in row.iter_mut().zip(response) {
                *entry += left * right;
            }
        }
    }
    let d = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    [
        [
            (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / d,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / d,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / d,
        ],
        [
            (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / d,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / d,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / d,
        ],
        [
            (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / d,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / d,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d,
        ],
    ]
}

/// Magnification of band `k` about the centre.
pub(crate) fn band_scale(s: &Settings, k: usize) -> f64 {
    let wavelength = LAMBDA_MIN + LAMBDA_STEP * k as f64;
    let signed_cauchy =
        (1.0 / (wavelength * wavelength) - DISPERSION_OFFSET) / DISPERSION_NORMALIZER;
    1.0 + (s.dispersion as f64 / 100.0) * signed_cauchy
}

/// Bilinear sample, extending the nearest edge beyond the image. Input
/// coordinates are already in source-pixel space.
struct Sampler<'a> {
    linear: &'a [[f32; 4]],
    width: usize,
    height: usize,
    opaque: bool,
}

impl Sampler<'_> {
    /// Interpolate alpha-weighted spectral values and divide by coverage.
    /// Transparent RGB is excluded from colour sampling; when no covered
    /// sample contributes, use the output pixel's own straight colour.
    fn sample_band(&self, x: f64, y: f64, r: [f64; 3], fallback: [f32; 4]) -> f64 {
        let (w, h) = (self.width, self.height);
        let x = x.clamp(0.0, (w - 1) as f64);
        let y = y.clamp(0.0, (h - 1) as f64);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = x - x0 as f64;
        let ty = y - y0 as f64;
        let source = [y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1].map(|i| self.linear[i]);
        let project = |pixel: [f32; 4]| {
            r[0] * pixel[0] as f64 + r[1] * pixel[1] as f64 + r[2] * pixel[2] as f64
        };
        let lerp = |a: f64, b: f64, t: f64| a * (1.0 - t) + b * t;
        let bilinear = |[a, b, c, d]: [f64; 4]| lerp(lerp(a, b, tx), lerp(c, d, tx), ty);
        if self.opaque {
            return bilinear(source.map(project));
        }
        let coverage = bilinear(source.map(|pixel| pixel[3] as f64));
        if coverage > 0.0 {
            bilinear(source.map(|pixel| project(pixel) * pixel[3] as f64)) / coverage
        } else {
            project(fallback)
        }
    }
}

pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

/// Render the requested output rectangle from the whole input layer. The
/// effect samples source pixels around each output coordinate, so a partial
/// render needs no extra halo when the complete layer is supplied.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let region = region.clipped(w, h);
    if region.is_empty() {
        return Image::transparent(region.width, region.height);
    }
    if s.dispersion == 0.0 {
        let mut output = input.crop(region);
        for pixel in &mut output.pixels {
            *pixel = pixel.map(finite_or_zero);
        }
        return output;
    }
    let linear: Vec<[f32; 4]> = input
        .pixels
        .iter()
        .map(|p| {
            [
                srgb_to_linear(p[0]),
                srgb_to_linear(p[1]),
                srgb_to_linear(p[2]),
                finite_or_zero(p[3]).clamp(0.0, 1.0),
            ]
        })
        .collect();
    let resp: [[f64; 3]; BAND_COUNT] = std::array::from_fn(response);
    let inv = normal_inverse(&resp);
    let sampler = Sampler {
        linear: &linear,
        width: w,
        height: h,
        opaque: linear.iter().all(|pixel| pixel[3] == 1.0),
    };
    let cx = (w - 1) as f64 * s.center_x as f64 / 100.0;
    let cy = (h - 1) as f64 * s.center_y as f64 / 100.0;
    let scales: [f64; BAND_COUNT] = std::array::from_fn(|k| band_scale(&s, k));
    let mut out = vec![[0.0f32; 4]; region.width * region.height];
    let workers = workers_for(out.len(), DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    for_each_row_chunk(&mut out, region.width, workers, |first, rows| {
        for (dy, row) in rows.chunks_exact_mut(region.width).enumerate() {
            let y = region.y + first + dy;
            let dy = y as f64 - cy;
            for (ox, pixel) in row.iter_mut().enumerate() {
                let x = region.x + ox;
                let src = y * w + x;
                let dx = x as f64 - cx;
                let mut response_sum = [0.0f64; 3];
                for (&scale, &response) in scales.iter().zip(&resp) {
                    let value = sampler.sample_band(
                        cx + dx / scale,
                        cy + dy / scale,
                        response,
                        linear[src],
                    );
                    for (sum, weight) in response_sum.iter_mut().zip(response) {
                        *sum += value * weight;
                    }
                }
                let [r, g, b] = inv.map(|row| {
                    let v = row[0] * response_sum[0]
                        + row[1] * response_sum[1]
                        + row[2] * response_sum[2];
                    linear_to_srgb(v)
                });
                *pixel = [r, g, b, finite_or_zero(input.pixels[src][3])];
            }
        }
    });
    Image::new(region.width, region.height, out)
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
    fn defaults_and_sanitization() {
        assert_eq!(
            Settings::default(),
            Settings {
                dispersion: 1.6,
                center_x: 50.0,
                center_y: 50.0
            }
        );
        assert_eq!(
            Settings {
                dispersion: f32::NAN,
                center_x: -5.0,
                center_y: 120.0
            }
            .sanitized(),
            Settings {
                dispersion: 1.6,
                center_x: 0.0,
                center_y: 100.0
            }
        );
    }

    #[test]
    fn off_is_exact_for_valid_straight_rgba() {
        let img = image(19, 13, |x, y| {
            [
                x as f32 / 18.0,
                y as f32 / 12.0,
                0.37,
                ((x + y) % 5) as f32 * 0.5 - 0.5,
            ]
        });
        let out = render(
            Settings {
                dispersion: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn radial_fringe_grows_away_from_center_at_fixed_dispersion() {
        let settings = Settings::default();
        let make_dot = |px, py| {
            image(81, 61, |x, y| {
                if x == px && y == py {
                    [1.0, 1.0, 1.0, 1.0]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                }
            })
        };
        let fringe_energy = |img: &Image| {
            render(settings, img)
                .pixels
                .iter()
                .map(|p| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]))
                .sum::<f32>()
        };
        let near = make_dot(45, 33);
        let far = make_dot(75, 55);
        let near_energy = fringe_energy(&near);
        let far_energy = fringe_energy(&far);
        assert!(
            far_energy > near_energy * 1.5,
            "near={near_energy} far={far_energy}"
        );
    }

    #[test]
    fn alpha_is_exact_for_valid_values() {
        let img = image(23, 17, |x, y| {
            [
                ((x * y) % 11) as f32 / 10.0,
                0.25,
                0.8,
                ((x + y) % 5) as f32 * 0.5 - 0.5,
            ]
        });
        let out = render(Settings::default(), &img);
        assert!(out
            .pixels
            .iter()
            .zip(&img.pixels)
            .all(|(p, q)| p[3] == q[3]));
    }

    #[test]
    fn partial_equals_full_crop() {
        let img = image(51, 39, |x, y| {
            [
                ((x * y) % 17) as f32 / 16.0,
                x as f32 / 50.0,
                y as f32 / 38.0,
                1.0,
            ]
        });
        let full = render(Settings::default(), &img);
        let region = Region {
            x: 9,
            y: 7,
            width: 23,
            height: 21,
        };
        assert_eq!(
            render_region(Settings::default(), &img, region),
            full.crop(region)
        );
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let img = image(12, 9, |x, y| match (x + y) % 4 {
            0 => [f32::NAN, 2.0, -1.0, 1.0],
            1 => [f32::INFINITY, 0.5, 1.0e9, f32::NAN],
            2 => [f32::MAX, 8.0, 8.0, 1.0],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 0.5],
        });
        let out = render(Settings::default(), &img);
        assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
        assert!(out.pixels.iter().all(|p| (0.0..=1.0).contains(&p[3])));
        assert!(out
            .pixels
            .iter()
            .any(|p| p[0] > 1.0 || p[1] > 1.0 || p[2] > 1.0));
    }

    #[test]
    fn transparent_hidden_color_does_not_bleed_into_visible_pixels() {
        let make = |hidden| {
            image(41, 21, |x, _| {
                if x == 20 {
                    [0.7, 0.3, 0.1, 1.0]
                } else if x < 20 {
                    [0.0, 0.0, 0.0, 0.0]
                } else {
                    [hidden, 1.0 - hidden, 0.5, 0.0]
                }
            })
        };
        let a = render(Settings::default(), &make(0.0));
        let b = render(Settings::default(), &make(1.0));
        for i in 0..a.pixels.len() {
            if a.pixels[i][3] > 0.0 {
                assert_eq!(a.pixels[i], b.pixels[i], "pixel {i}");
            }
        }
    }

    #[test]
    fn least_squares_recovers_uniform_rgb_at_full_dispersion() {
        let color = [0.18, 0.71, 0.42, 1.0];
        let img = image(29, 19, |_, _| color);
        let out = render(
            Settings {
                dispersion: MAX_DISPERSION,
                ..Settings::default()
            },
            &img,
        );
        for pixel in out.pixels {
            for (actual, expected) in pixel.into_iter().zip(color) {
                assert!((actual - expected).abs() < 1.0e-6);
            }
        }
    }
}
