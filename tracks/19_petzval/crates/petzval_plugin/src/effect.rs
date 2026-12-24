//! Petzval field curvature and tangential swirl.
//!
//! The base blur follows `fx_petzval` in `optical_daily_prototypes.py`:
//! sRGB is decoded to linear light; six isotropic Gaussian layers with
//! sigmas `[0, 1.5, 3.5, 6.5, 11, 17]` are interpolated by squared,
//! corner-normalized radius; then a polar angular blur is blended in with
//! `0.8 * smoothstep(0.10, 0.95, radius)`. The polar grid has 1440 angular
//! samples and integer-pixel radial samples, targeting an 8M-pixel memory
//! cap while retaining at least one angular sample per radius column.
//! If that cap thins the angle axis, angular sigma scales with its sample
//! count to preserve the same angular width. Gaussian kernels use scipy's
//! radius rule `floor(4 * sigma + 0.5)`, reflected edges for Cartesian
//! filtering, nearest-edge bilinear samples for polar unwrap, and wrapped
//! angles. All transcendental math uses `ae_detmath`.
//!
//! Input and output are straight RGBA. Internally the RGB is decoded to
//! linear light, multiplied by alpha, and filtered together with alpha;
//! before return the filtered RGB is divided by filtered alpha, while the
//! original (sanitized) per-pixel alpha is retained. This alpha-weighted
//! filtering is required to avoid color fringes at transparent edges. It is
//! a deliberate difference from the RGB-only Python prototype. Non-finite
//! RGB becomes zero and alpha is clamped to 0..1. Negative and ordinary HDR
//! RGB are preserved: negative linear values use the linear extension of
//! sRGB on encode, unlike the prototype's clip-to-zero, and there is no upper
//! clip. Extremely large finite linear values are capped at one quarter of
//! `f32::MAX` before filtering to leave accumulation headroom.
//!
//! `Swirl = 0` skips polar sampling and its stage. `Blur = 0` removes the
//! field-curvature stack. Both controls at zero return the sanitized input
//! exactly. Partial renders process the whole layer before cropping.

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::polar::{blur_theta, sample_polar, theta_samples, to_polar};
use ae_plugin_kit::imaging::{
    gaussian_kernel_ruled, linear_to_srgb_f64, reflect_index, smoothstep32, KernelRadius,
};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::simd::with_avx2;

pub const MAX_SWIRL: f32 = 200.0;
pub const MAX_BLUR: f32 = 200.0;
pub const CENTER_MIN: f32 = -1000.0;
pub const CENTER_MAX: f32 = 2000.0;
pub const N_THETA: usize = 1440;
pub const POLAR_PIXEL_CAP: usize = 8_000_000;
pub const ANGULAR_SIGMA: f32 = 5.0;
pub(crate) const SIGMAS: [f32; 6] = [0.0, 1.5, 3.5, 6.5, 11.0, 17.0];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Tangential swirl gain, as percent (100 is the prototype's gain).
    pub swirl: f32,
    /// Field-curvature blur scale, as percent (100 is the prototype).
    pub blur: f32,
    /// Polar and radial center in percent of the frame dimensions.
    pub center_x: f32,
    pub center_y: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            swirl: 100.0,
            blur: 100.0,
            center_x: 50.0,
            center_y: 50.0,
        }
    }
}

impl Settings {
    pub fn sanitized(self) -> Self {
        let d = Self::default();
        Self {
            swirl: sanitize(self.swirl, 0.0, MAX_SWIRL, d.swirl),
            blur: sanitize(self.blur, 0.0, MAX_BLUR, d.blur),
            center_x: sanitize(self.center_x, CENTER_MIN, CENTER_MAX, d.center_x),
            center_y: sanitize(self.center_y, CENTER_MIN, CENTER_MAX, d.center_y),
        }
    }
}

fn srgb_to_linear(v: f32) -> f32 {
    let linear = ae_plugin_kit::imaging::srgb_to_linear(v);
    // The sRGB power can exceed f32 for extreme HDR input. Reserve headroom
    // for convolution rounding so that this pixel cannot poison its neighbors.
    let headroom_limit = f32::MAX * 0.25;
    if linear.is_finite() {
        linear.min(headroom_limit)
    } else {
        headroom_limit
    }
}

/// Linear to sRGB, without the plain pair's negative clip (this
/// track's local drift, kept): the linear segment is the plain
/// product, the power segment is the shared f64 core cast back —
/// for the values that reach it (above the segment threshold) the
/// core's clip is a no-op.
fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        linear_to_srgb_f64(v) as f32
    }
}

/// Separable Gaussian blur evaluated only at `need[y].0 .. need[y].1`
/// of each row (an empty range skips the row); every other output pixel
/// is left at zero. Each computed pixel goes through exactly the same
/// arithmetic as a full-frame blur, so its value is identical.
fn blur_xy_rows(
    src: &[[f32; 4]],
    w: usize,
    h: usize,
    sigma: f32,
    need: &[(usize, usize)],
    workers: usize,
) -> Vec<[f32; 4]> {
    let kernel = gaussian_kernel_ruled(sigma as f64, KernelRadius::Sigma4Rounded);
    if kernel.len() == 1 {
        return src.to_vec();
    }
    let radius = (kernel.len() / 2) as isize;
    let pad = radius as usize;
    // Columns of the vertical pass that a row's horizontal pass reads:
    // the needed span widened by the radius. Reflection near an edge
    // only reaches columns already inside this widened span.
    let span = |y: usize| -> (usize, usize) {
        let (a, b) = need[y];
        if a >= b {
            (0, 0)
        } else {
            (a.saturating_sub(pad), (b + pad).min(w))
        }
    };
    let mut vertical = vec![[0.0f32; 4]; src.len()];
    par_rows(&mut vertical, w, 8, workers, |y0, chunk| {
        with_avx2(|| {
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + dy;
                let (a, b) = span(y);
                if a >= b {
                    continue;
                }
                let row = &mut row[a..b];
                for (k, &weight) in kernel.iter().enumerate() {
                    let sy = reflect_index(y as isize + k as isize - radius, h);
                    let source_row = &src[sy * w + a..sy * w + b];
                    for x in 0..row.len() {
                        for c in 0..4 {
                            row[x][c] += weight * source_row[x][c];
                        }
                    }
                }
            }
        })
    });
    let mut out = vec![[0.0f32; 4]; src.len()];
    par_rows(&mut out, w, 8, workers, |y0, chunk| {
        with_avx2(|| {
            let mut scratch = vec![[0.0f32; 4]; w + 2 * pad];
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + dy;
                let (na, nb) = need[y];
                if na >= nb {
                    continue;
                }
                let source_row = &vertical[y * w..(y + 1) * w];
                scratch[pad..pad + w].copy_from_slice(source_row);
                for p in 0..pad {
                    let sx = reflect_index(p as isize - radius, w);
                    scratch[p] = source_row[sx];
                }
                for p in pad + w..scratch.len() {
                    let sx = reflect_index(p as isize - radius, w);
                    scratch[p] = source_row[sx];
                }
                for x in na..nb {
                    let mut acc = [0.0f32; 4];
                    for (k, &weight) in kernel.iter().enumerate() {
                        for c in 0..4 {
                            acc[c] += weight * scratch[x + k][c];
                        }
                    }
                    row[x] = acc;
                }
            }
        })
    });
    out
}

pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width.saturating_mul(input.height),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, workers)
}

pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    if s.swirl == 0.0 && s.blur == 0.0 {
        return Image::new(
            w,
            h,
            input
                .pixels
                .iter()
                .map(|p| {
                    [
                        finite_or_zero(p[0]),
                        finite_or_zero(p[1]),
                        finite_or_zero(p[2]),
                        finite_or_zero(p[3]).clamp(0.0, 1.0),
                    ]
                })
                .collect(),
        );
    }

    let mut linear = vec![[0.0f32; 4]; input.pixels.len()];
    for_each_row_chunk(&mut linear, w, workers, |y0, chunk| {
        for (o, p) in chunk.iter_mut().zip(&input.pixels[y0 * w..]) {
            let a = finite_or_zero(p[3]).clamp(0.0, 1.0);
            *o = [
                srgb_to_linear(finite_or_zero(p[0])) * a,
                srgb_to_linear(finite_or_zero(p[1])) * a,
                srgb_to_linear(finite_or_zero(p[2])) * a,
                a,
            ];
        }
    });

    let cx = (w - 1) as f32 * s.center_x / 100.0;
    let cy = (h - 1) as f32 * s.center_y / 100.0;
    let dxm = cx.abs().max((cx - (w - 1) as f32).abs());
    let dym = cy.abs().max((cy - (h - 1) as f32).abs());
    let rmax = (dxm * dxm + dym * dym).sqrt();
    let nr = (rmax.ceil() as usize).saturating_add(1).max(1);

    // Build the variable-radius defocus stack with one blurred layer at
    // a time. Weight arithmetic follows the prototype's layer order.
    let mut base = if s.blur == 0.0 {
        // No spatial stage: avoid six redundant copies and their rounding.
        linear.clone()
    } else {
        let mut base = vec![[0.0f32; 4]; linear.len()];
        let mut rn2 = Vec::with_capacity(linear.len());
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let r = (dx * dx + dy * dy).sqrt();
                let rn = if rmax > 0.0 { r / rmax } else { 0.0 };
                rn2.push(rn * rn * (SIGMAS.len() - 1) as f32);
            }
        }
        for layer_idx in 0..SIGMAS.len() {
            // A layer carries weight only where floor(rn2) is
            // layer_idx - 1 or layer_idx (an annulus); elsewhere its
            // weight is zero, so it is neither blurred nor added there.
            let uses = |pos: f32| {
                let lo = pos.floor() as usize;
                lo == layer_idx || lo.saturating_add(1) == layer_idx
            };
            let need: Vec<(usize, usize)> = (0..h)
                .map(|y| {
                    let row = &rn2[y * w..(y + 1) * w];
                    match row.iter().position(|&p| uses(p)) {
                        None => (0, 0),
                        Some(a) => (a, w - row.iter().rev().position(|&p| uses(p)).unwrap()),
                    }
                })
                .collect();
            let blurred = if layer_idx == 0 {
                None
            } else {
                Some(blur_xy_rows(
                    &linear,
                    w,
                    h,
                    SIGMAS[layer_idx] * (s.blur / 100.0),
                    &need,
                    workers,
                ))
            };
            let layer = blurred.as_deref().unwrap_or(&linear);
            let rn2 = &rn2;
            let need = &need;
            for_each_row_chunk(&mut base, w, workers, |y0, chunk| {
                for (dy, row) in chunk.chunks_mut(w).enumerate() {
                    let y = y0 + dy;
                    let (a, b) = need[y];
                    for x in a..b {
                        let i = y * w + x;
                        let pos = rn2[i];
                        let lo = pos.floor() as usize;
                        let frac = pos - lo as f32;
                        let weight = if lo == layer_idx {
                            1.0 - frac
                        } else if lo.saturating_add(1) == layer_idx {
                            frac
                        } else {
                            continue;
                        };
                        for c in 0..4 {
                            row[x][c] += layer[i][c] * weight;
                        }
                    }
                }
            });
        }
        drop(rn2);
        base
    };
    drop(linear);

    // With swirl at zero, don't unwrap/re-wrap the frame. When the polar
    // grid is thinned, scale the sample sigma with its angular resolution
    // to preserve the same angular width in the image.
    if s.swirl > 0.0 {
        let nt = theta_samples(nr, N_THETA, POLAR_PIXEL_CAP);
        let mut polar = to_polar(&base, w, h, cx, cy, nr, nt, workers);
        drop(base);
        let angular = blur_theta(
            &polar,
            nr,
            nt,
            &gaussian_kernel_ruled(
                (ANGULAR_SIGMA * (nt as f32 / N_THETA as f32)) as f64,
                KernelRadius::Sigma4Rounded,
            ),
            workers,
        );
        let gain = s.swirl / 100.0;
        let radial_weights: Vec<f32> = (0..nr)
            .map(|r| {
                let rrow = if nr > 1 {
                    r as f32 / (nr - 1) as f32
                } else {
                    0.0
                };
                (0.8 * smoothstep32(0.10, 0.95, rrow) * gain).clamp(0.0, 1.0)
            })
            .collect();
        for_each_row_chunk(&mut polar, nr, workers, |t0, chunk| {
            let angular = &angular[t0 * nr..];
            for (i, px) in chunk.iter_mut().enumerate() {
                let weight = radial_weights[i % nr];
                for c in 0..4 {
                    px[c] = (1.0 - weight) * px[c] + weight * angular[i][c];
                }
            }
        });
        drop(angular);
        let mut result = vec![[0.0f32; 4]; w * h];
        for_each_row_chunk(&mut result, w, workers, |y0, chunk| {
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + dy;
                for (x, px) in row.iter_mut().enumerate() {
                    let dx = x as f32 - cx;
                    let ddy = y as f32 - cy;
                    let radius = (dx * dx + ddy * ddy).sqrt();
                    let angle = ae_detmath::atan2(ddy as f64, dx as f64);
                    let angle = if angle < 0.0 {
                        angle + std::f64::consts::TAU
                    } else {
                        angle
                    };
                    let ft = (angle / std::f64::consts::TAU * nt as f64) as f32;
                    *px = sample_polar(&polar, nr, nt, ft, radius);
                }
            }
        });
        base = result;
    }

    let mut pixels = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut pixels, w, workers, |y0, chunk| {
        let base = &base[y0 * w..];
        let originals = &input.pixels[y0 * w..];
        for ((o, p), original) in chunk.iter_mut().zip(base).zip(originals) {
            let alpha = p[3];
            let rgb = if alpha > 1e-20 {
                [
                    linear_to_srgb(p[0] / alpha),
                    linear_to_srgb(p[1] / alpha),
                    linear_to_srgb(p[2] / alpha),
                ]
            } else {
                [
                    finite_or_zero(original[0]),
                    finite_or_zero(original[1]),
                    finite_or_zero(original[2]),
                ]
            };
            *o = [
                finite_or_zero(rgb[0]),
                finite_or_zero(rgb[1]),
                finite_or_zero(rgb[2]),
                finite_or_zero(original[3]).clamp(0.0, 1.0),
            ];
        }
    });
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
    fn defaults_match_prototype_and_sanitize_settings() {
        assert_eq!(
            Settings::default(),
            Settings {
                swirl: 100.0,
                blur: 100.0,
                center_x: 50.0,
                center_y: 50.0
            }
        );
        let s = Settings {
            swirl: 300.0,
            blur: -10.0,
            center_x: f32::NAN,
            center_y: 9999.0,
        }
        .sanitized();
        assert_eq!(
            s,
            Settings {
                swirl: MAX_SWIRL,
                blur: 0.0,
                center_x: 50.0,
                center_y: CENTER_MAX
            }
        );
        assert_eq!(
            gaussian_kernel_ruled(1.0, KernelRadius::Sigma4Rounded).len(),
            9
        ); // (4 sigma + 0.5) radius
        assert_eq!(ANGULAR_SIGMA, 5.0);
    }

    #[test]
    fn both_controls_off_is_sanitized_identity() {
        let img = image(7, 5, |x, y| {
            [x as f32, f32::NAN, -2.0, if x == y { 1.2 } else { 0.25 }]
        });
        let out = render(
            Settings {
                swirl: 0.0,
                blur: 0.0,
                ..Settings::default()
            },
            &img,
        );
        for (p, src) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(p[0], finite_or_zero(src[0]));
            assert_eq!(p[1], 0.0);
            assert_eq!(p[2], -2.0);
            assert_eq!(p[3], src[3].clamp(0.0, 1.0));
        }
    }

    #[test]
    fn swirl_is_tangential_and_gain_is_bounded() {
        let (w, h) = (129, 129);
        let img = image(w, h, |x, y| {
            if (x, y) == (104, 64) {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let render_at = |swirl| {
            render(
                Settings {
                    swirl,
                    blur: 0.0,
                    ..Settings::default()
                },
                &img,
            )
        };
        let off = render_at(0.0);
        let on = render_at(200.0);
        let tangent = on.pixels[68 * w + 104][0];
        let radial = on.pixels[64 * w + 108][0];
        assert!(
            tangent > off.pixels[68 * w + 104][0] + 1e-4,
            "tangential spread: {tangent}"
        );
        assert!(tangent > radial, "tangent {tangent}, radial {radial}");
        assert!(on.pixels.iter().all(|p| p[0].is_finite() && p[0] <= 1.0));
        assert_ne!(render_at(125.0), on); // the 125..200 range still scales the blend
    }

    #[test]
    fn alpha_weighting_avoids_hidden_color_fringe_and_alpha_is_preserved() {
        let img = image(33, 25, |x, y| {
            if (11..20).contains(&x) && (8..17).contains(&y) {
                [0.2, 0.8, 0.4, 0.5]
            } else {
                [1.0, 0.0, 1.0, 0.0]
            }
        });
        let out = render(
            Settings {
                swirl: 0.0,
                blur: 100.0,
                ..Settings::default()
            },
            &img,
        );
        for (p, original) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(p[3], original[3]);
            if p[3] > 0.0 {
                assert!(p[0] < 0.21 && p[1] > 0.79 && p[2] < 0.41, "fringe at {p:?}");
            }
        }
    }

    #[test]
    fn partial_is_full_crop_and_worker_count_does_not_change_pixels() {
        let img = image(23, 17, |x, y| {
            [
                ((x * 7 + y * 3) % 19) as f32 / 18.0,
                x as f32 / 22.0,
                y as f32 / 16.0,
                (x % 4) as f32 / 3.0,
            ]
        });
        let s = Settings::default();
        let whole = render_with_workers(s, &img, 1);
        let crop = Region {
            x: 4,
            y: 3,
            width: 12,
            height: 9,
        };
        assert_eq!(render_region(s, &img, crop), whole.crop(crop));
        for workers in [2, 3, 8] {
            assert_eq!(render_with_workers(s, &img, workers), whole);
        }
    }

    #[test]
    fn hdr_nan_and_degenerate_dimensions_are_safe() {
        let img = image(5, 3, |x, y| match (x + y) % 3 {
            0 => [f32::NAN, 2.0, -1.0, 0.0],
            1 => [f32::INFINITY, 0.5, 1e8, 0.5],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 1.0],
        });
        let out = render(Settings::default(), &img);
        assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
        assert!(out.pixels.iter().all(|p| (0.0..=1.0).contains(&p[3])));
        let one = Image::new(1, 1, vec![[0.25, 2.0, -0.5, 0.5]]);
        let one_out = render(Settings::default(), &one);
        assert!(one_out.pixels[0].iter().all(|v| v.is_finite()));
        assert_eq!(one_out.pixels[0][3], 0.5);
        assert_eq!(
            render(Settings::default(), &Image::new(0, 0, vec![])),
            Image::new(0, 0, vec![])
        );
    }
}
