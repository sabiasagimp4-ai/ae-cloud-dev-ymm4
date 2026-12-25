//! Anamorphic: the streak-and-glow half of an anamorphic lens, after
//! Masaki Kawase, "Subtle Anamorphic Lens Effects" (SIGGRAPH 2015 course,
//! "Real-time Rendering of Physically Based Optical Effect in Theory and
//! Practice"). A cylindrical front element squeezes the image
//! horizontally, so out-of-focus highlights stretch into vertical
//! ellipses and bright points draw long horizontal flares, usually with
//! a blue coating tint. Host independent (straight, normalized RGBA) so
//! it can be unit tested and previewed without After Effects.
//!
//! The pipeline is the Python prototype's (`optical_daily_prototypes2.py`,
//! `fx_anamorphic`), in linear light:
//! - the input is decoded from sRGB to linear (the sRGB EOTF);
//! - a bright pass keeps the highlights: the linear colour scaled by a
//!   smoothstep of its Rec. 709 luminance from `Threshold` to
//!   `Threshold + KNEE` (the prototype's 0.74 to 1.18);
//! - the streak is the bright pass blurred horizontally with a long
//!   Gaussian (sigma `Streak Length`) plus half of a short one (sigma
//!   `Streak Length * 16 / 55`), tinted blue and added back scaled by
//!   `Streak Intensity`;
//! - the bokeh glow is the bright pass blurred with a vertically long
//!   Gaussian (sigma 7 vertically, `7 * Bokeh Aspect` horizontally), added
//!   back scaled by `Bokeh Intensity`;
//! - the sum is encoded back to sRGB.
//!
//! Parameter defaults are the prototype's constants, so the default
//! render is the prototype's look. Differences from the prototype: the
//! Gaussian kernels are truncated at 3 sigma + 1 (the repository's
//! convention, `tracks/10_ostromoukhov_dither`) instead of scipy's
//! 4 sigma, and the blur clamps to the edge instead of reflecting.
//! Both change only the far tails of the streaks.
//!
//! The sRGB powers and the Gaussian weights use `ae_detmath` (no libm),
//! and everything else is +, -, *, / on f32 with a fixed accumulation
//! order, so the native preview and the .aex render the same pixels
//! (scripts/cloud/parity.py anamorphic).
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight and
//! the alpha is passed through (values made finite first, NaN is 0;
//! alpha clipped to 0..1). Colour is not clipped: HDR highlights stay
//! finite and keep glowing (the EOTF is applied per channel, monotonic
//! above 1 as below).
//!
//! The streak reaches `3 * Streak Length` pixels to each side, so a
//! partial render computes the whole layer and crops it (the plug-in
//! asks AE for the whole layer). Sigmas are in rendered pixels and are
//! not scaled by the host's downsampling: at 1/2 resolution the same
//! length is relatively twice as long. Blur rows are independent, so
//! the result does not depend on the worker count.

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::{blur_channels_v, gaussian_kernel, luma709, smoothstep32, Edge};
use ae_plugin_kit::parallel::{for_each_row_chunk, workers_for, DEFAULT_MIN_ELEMENTS};

/// Largest Threshold (linear luminance where the bright pass opens).
pub const MAX_THRESHOLD: f32 = 2.0;

/// Largest Streak / Bokeh Intensity.
pub const MAX_INTENSITY: f32 = 10.0;

/// Largest Streak Length (sigma of the long streak kernel, in pixels).
pub const MAX_STREAK_LENGTH: f32 = 500.0;

/// Soft-knee width of the bright pass: the mask ramps from `Threshold`
/// to `Threshold + KNEE` (the prototype's lo 0.74 to hi 1.18).
pub const KNEE: f32 = 0.44;

/// The short streak kernel's sigma as a fraction of Streak Length (the
/// prototype's sigma 16 at length 55).
pub const STREAK_SHORT_RATIO: f64 = 16.0 / 55.0;

/// The short streak kernel's weight (the prototype's 0.5).
pub const STREAK_SHORT_WEIGHT: f32 = 0.5;

/// Streak tint, the anamorphic blue of the prototype: fixed, not a
/// parameter.
pub const TINT: [f32; 3] = [0.55, 0.75, 1.35];

/// Vertical sigma of the bokeh glow in pixels (the prototype's 7.0).
/// The horizontal sigma is `BOKEH_SIGMA_Y * Bokeh Aspect` (the
/// prototype's 1.8 at the default aspect).
pub const BOKEH_SIGMA_Y: f64 = 7.0;

/// Horizontal RGB blur with clamp edges. A padded row lets each Gaussian tap
/// update contiguous output and source slices while retaining the shared
/// blur's tap order and per-channel f32 multiply/add sequence.
fn blur_rgb_h_clamp(
    src: &[[f32; 3]],
    w: usize,
    h: usize,
    kernel: &[f32],
    workers: usize,
) -> Vec<[f32; 3]> {
    let radius = kernel.len() / 2;
    let padded_len = w + 2 * radius;
    let mut out = vec![[0.0f32; 3]; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        let mut padded = vec![[0.0f32; 3]; padded_len];
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (dy, dst) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            let src_row = &src[y * w..(y + 1) * w];
            for (p, sample) in padded.iter_mut().enumerate() {
                let sx = (p as isize - radius as isize).clamp(0, w as isize - 1) as usize;
                *sample = src_row[sx];
            }
            // Runs of non-zero samples in the padded row. A zero sample
            // adds a signed zero, which never changes an accumulator that
            // starts at +0.0, so skipping it keeps every output identical.
            runs.clear();
            let mut q = 0;
            while q < padded_len {
                if padded[q] == [0.0; 3] {
                    q += 1;
                    continue;
                }
                let start = q;
                while q < padded_len && padded[q] != [0.0; 3] {
                    q += 1;
                }
                runs.push((start, q));
            }
            if runs.is_empty() {
                continue;
            }
            for (tap, &weight) in kernel.iter().enumerate() {
                for &(a, b) in &runs {
                    // Output x reads padded[x + tap].
                    let x0 = a.saturating_sub(tap);
                    let x1 = (b.saturating_sub(tap)).min(w);
                    if x0 >= x1 {
                        continue;
                    }
                    for (acc, sample) in dst[x0..x1].iter_mut().zip(&padded[x0 + tap..x1 + tap]) {
                        for c in 0..3 {
                            acc[c] += weight * sample[c];
                        }
                    }
                }
            }
        }
    });
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Bright-pass threshold: linear luminance where the highlight mask
    /// starts to open (fully open at `threshold + KNEE`).
    pub threshold: f32,
    /// Gain of the horizontal streak (the prototype's 0.55).
    pub streak_intensity: f32,
    /// Sigma, in pixels, of the long streak kernel (the prototype's 55).
    pub streak_length: f32,
    /// Gain of the elliptical bokeh glow (the prototype's 0.45).
    pub bokeh_intensity: f32,
    /// Horizontal sigma of the bokeh glow as a fraction of its vertical
    /// sigma (the prototype's 1.8 / 7.0): 0 is a vertical line, 1 is a
    /// round glow.
    pub bokeh_aspect: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            threshold: 0.74,
            streak_intensity: 0.55,
            streak_length: 55.0,
            bokeh_intensity: 0.45,
            bokeh_aspect: 1.8 / 7.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to the
    /// defaults (a NaN threshold would otherwise blank the bright pass).
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f32, max: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(0.0, max)
            } else {
                fallback
            }
        };
        Self {
            threshold: keep(self.threshold, MAX_THRESHOLD, d.threshold),
            streak_intensity: keep(self.streak_intensity, MAX_INTENSITY, d.streak_intensity),
            streak_length: keep(self.streak_length, MAX_STREAK_LENGTH, d.streak_length),
            bokeh_intensity: keep(self.bokeh_intensity, MAX_INTENSITY, d.bokeh_intensity),
            bokeh_aspect: keep(self.bokeh_aspect, 1.0, d.bokeh_aspect),
        }
    }
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(input.width * input.height, DEFAULT_MIN_ELEMENTS, 32);
    render_with_workers(settings, input, workers)
}

/// `region` of the result. The streak reaches across the frame, so the
/// whole input is rendered and cropped: equal to the same pixels of
/// [`render`].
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
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let clean = Image::new(
        w,
        h,
        par_map(w * h, w, workers, |i| {
            let p = input.pixels[i];
            [
                finite_or_zero(p[0]),
                finite_or_zero(p[1]),
                finite_or_zero(p[2]),
                sanitize(p[3], 0.0, 1.0, 0.0),
            ]
        }),
    );
    // Both gains at zero are the identity, exactly (no sRGB round trip).
    if s.streak_intensity == 0.0 && s.bokeh_intensity == 0.0 {
        return clean;
    }
    let mut lin = vec![[0.0f32; 3]; w * h];
    for_each_row_chunk(&mut lin, w, workers, |first, rows| {
        for (dst, p) in rows.iter_mut().zip(&clean.pixels[first * w..]) {
            *dst = [p[0], p[1], p[2]];
        }
        ae_plugin_kit::imaging::srgb_to_linear_slice(rows.as_flattened_mut());
    });
    // Bright pass: the linear colour scaled by the luminance mask.
    let bp: Vec<[f32; 3]> = par_map(w * h, w, workers, |i| {
        let p = &lin[i];
        let m = smoothstep32(s.threshold, s.threshold + KNEE, luma709(*p));
        [p[0] * m, p[1] * m, p[2] * m]
    });
    let mut add = vec![[0.0f32; 3]; w * h];
    if s.streak_intensity > 0.0 {
        let long = blur_rgb_h_clamp(&bp, w, h, &gaussian_kernel(s.streak_length as f64), workers);
        let short = blur_rgb_h_clamp(
            &bp,
            w,
            h,
            &gaussian_kernel(s.streak_length as f64 * STREAK_SHORT_RATIO),
            workers,
        );
        let (long, short) = (&long, &short);
        for_each_row_chunk(&mut add, w, workers, |y0, chunk| {
            for (j, a) in chunk.iter_mut().enumerate() {
                let i = y0 * w + j;
                for c in 0..3 {
                    a[c] += s.streak_intensity
                        * TINT[c]
                        * (long[i][c] + STREAK_SHORT_WEIGHT * short[i][c]);
                }
            }
        });
    }
    if s.bokeh_intensity > 0.0 {
        let kx = gaussian_kernel(BOKEH_SIGMA_Y * s.bokeh_aspect as f64);
        let ky = gaussian_kernel(BOKEH_SIGMA_Y);
        let glow = blur_channels_v(
            &blur_rgb_h_clamp(&bp, w, h, &kx, workers),
            w,
            h,
            &ky,
            Edge::Clamp,
            workers,
        );
        let glow = &glow;
        for_each_row_chunk(&mut add, w, workers, |y0, chunk| {
            for (a, g) in chunk.iter_mut().zip(&glow[y0 * w..]) {
                for c in 0..3 {
                    a[c] += s.bokeh_intensity * g[c];
                }
            }
        });
    }
    for_each_row_chunk(&mut lin, w, workers, |first, rows| {
        for (p, delta) in rows.iter_mut().zip(&add[first * w..]) {
            for c in 0..3 {
                p[c] += delta[c];
            }
        }
        ae_plugin_kit::imaging::linear_to_srgb_slice(rows.as_flattened_mut());
    });
    let pixels = par_map(w * h, w, workers, |i| {
        let [r, g, b] = lin[i];
        [r, g, b, clean.pixels[i][3]]
    });
    Image::new(w, h, pixels)
}

/// Fill a row-major buffer (`w` wide) in parallel by mapping each index.
fn par_map<T: Copy + Default + Send>(
    n: usize,
    w: usize,
    workers: usize,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let mut out = vec![T::default(); n];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        let base = y0 * w;
        for (i, o) in chunk.iter_mut().enumerate() {
            *o = f(base + i);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                px.push(f(x, y));
            }
        }
        Image::new(w, h, px)
    }

    #[test]
    fn contiguous_horizontal_blur_matches_shared_clamp_order() {
        for (w, h) in [(1, 5), (7, 4), (19, 3)] {
            let src: Vec<[f32; 3]> = (0..w * h)
                .map(|i| {
                    [
                        i as f32 * 0.013,
                        (i % 7) as f32 * -0.17,
                        1.0 - i as f32 * 0.002,
                    ]
                })
                .collect();
            for kernel in [vec![1.0], gaussian_kernel(1.3), gaussian_kernel(8.0)] {
                for workers in [1, 3] {
                    let got = blur_rgb_h_clamp(&src, w, h, &kernel, workers);
                    let expected = ae_plugin_kit::imaging::blur_channels_h(
                        &src,
                        w,
                        h,
                        &kernel,
                        Edge::Clamp,
                        workers,
                    );
                    for (a, b) in got.iter().zip(&expected) {
                        for c in 0..3 {
                            assert_eq!(a[c].to_bits(), b[c].to_bits());
                        }
                    }
                }
            }
        }
    }

    /// A single white dot at the centre of a black frame.
    fn dot(w: usize, h: usize) -> Image {
        image(w, h, |x, y| {
            if x == w / 2 && y == h / 2 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        })
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.threshold, 0.74);
        assert_eq!(d.streak_intensity, 0.55);
        assert_eq!(d.streak_length, 55.0);
        assert_eq!(d.bokeh_intensity, 0.45);
        assert_eq!(d.bokeh_aspect, 1.8 / 7.0);
        // The prototype's knee: 0.74 opens, 1.18 is fully open.
        assert!((d.threshold + KNEE - 1.18).abs() < 1e-6);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            threshold: 99.0,
            streak_intensity: -1.0,
            streak_length: 10_000.0,
            bokeh_intensity: 99.0,
            bokeh_aspect: 2.0,
        }
        .sanitized();
        assert_eq!(s.threshold, MAX_THRESHOLD);
        assert_eq!(s.streak_intensity, 0.0);
        assert_eq!(s.streak_length, MAX_STREAK_LENGTH);
        assert_eq!(s.bokeh_intensity, MAX_INTENSITY);
        assert_eq!(s.bokeh_aspect, 1.0);
        let s = Settings {
            threshold: f32::NAN,
            streak_intensity: f32::INFINITY,
            streak_length: f32::NAN,
            bokeh_intensity: f32::NEG_INFINITY,
            bokeh_aspect: f32::NAN,
        }
        .sanitized();
        assert_eq!(s, Settings::default());
    }

    #[test]
    fn off_state_is_the_identity() {
        let img = image(23, 17, |x, y| {
            [
                x as f32 / 22.0,
                y as f32 / 16.0,
                0.37,
                0.25 + (x % 4) as f32 * 0.25,
            ]
        });
        let out = render(
            Settings {
                streak_intensity: 0.0,
                bokeh_intensity: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn below_threshold_nothing_is_added() {
        // Flat mid grey: linear luminance ~0.21, below the default
        // threshold, so the bright pass is empty and the render is the
        // sRGB round trip of the input (equal within float error).
        let img = Image::new(19, 13, vec![[0.5, 0.5, 0.5, 1.0]; 19 * 13]);
        let out = render(Settings::default(), &img);
        for p in &out.pixels {
            for c in 0..3 {
                assert!((p[c] - 0.5).abs() < 1e-5, "{p:?}");
            }
            assert_eq!(p[3], 1.0);
        }
    }

    #[test]
    fn streak_extends_horizontally_only() {
        // Bokeh off: the dot's light spreads along its own row only.
        let (w, h) = (201, 21);
        let img = dot(w, h);
        let out = render(
            Settings {
                bokeh_intensity: 0.0,
                ..Settings::default()
            },
            &img,
        );
        let (cx, cy) = (w / 2, h / 2);
        let at = |x: usize, y: usize| out.pixels[y * w + x];
        // 60 pixels along the row, both ways: the streak is there, and
        // blue leads (the tint's strongest channel).
        for x in [cx - 60, cx + 60] {
            let p = at(x, cy);
            assert!(p[2] > 0.01, "{x}: {p:?}");
            assert!(p[2] > p[0], "{x}: {p:?}");
        }
        // Off the row nothing was added at all (still exact black).
        for y in [cy - 5, cy + 5] {
            assert_eq!(at(cx, y), [0.0, 0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn bokeh_glow_is_vertically_elongated() {
        // Streak off: the dot's glow reaches much farther vertically
        // than horizontally (sigma 7 against 7 * aspect = 1.8).
        let (w, h) = (41, 41);
        let img = dot(w, h);
        let out = render(
            Settings {
                streak_intensity: 0.0,
                ..Settings::default()
            },
            &img,
        );
        let (cx, cy) = (w / 2, h / 2);
        let down = out.pixels[(cy + 5) * w + cx][0];
        let right = out.pixels[cy * w + cx + 5][0];
        assert!(down > 0.01, "down {down}");
        assert!(down > 10.0 * right, "down {down} right {right}");
        // Round bokeh (aspect 1) spreads evenly instead.
        let out = render(
            Settings {
                streak_intensity: 0.0,
                bokeh_aspect: 1.0,
                ..Settings::default()
            },
            &img,
        );
        let down = out.pixels[(cy + 5) * w + cx][0];
        let right = out.pixels[cy * w + cx + 5][0];
        assert!((down - right).abs() < 1e-6, "down {down} right {right}");
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = if (x * y) % 7 == 0 { 1.0 } else { 0.2 };
            [v, v, v, ((x + y) % 5) as f32 * 0.25]
        });
        let out = render(Settings::default(), &img);
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(p[3], q[3]);
        }
    }

    #[test]
    fn partial_render_equals_full_render() {
        let img = image(50, 40, |x, y| {
            [
                (x * y % 17) as f32 / 16.0,
                x as f32 / 49.0,
                y as f32 / 39.0,
                1.0,
            ]
        });
        let s = Settings::default();
        let full = render(s, &img);
        for r in [
            Region {
                x: 0,
                y: 0,
                width: 50,
                height: 40,
            },
            Region {
                x: 10,
                y: 5,
                width: 20,
                height: 30,
            },
            Region {
                x: 45,
                y: 35,
                width: 5,
                height: 5,
            },
        ] {
            assert_eq!(render_region(s, &img, r), full.crop(r));
        }
    }

    #[test]
    fn same_for_every_worker_count() {
        let img = image(97, 61, |x, y| {
            let v = ((x as f32 * 0.37).sin() * 0.5 + 0.5) * (y as f32 / 60.0);
            [v, 1.0 - v, 0.5, 1.0]
        });
        let s = Settings::default();
        let one = render_with_workers(s, &img, 1);
        for workers in [2, 3, 8] {
            assert_eq!(render_with_workers(s, &img, workers), one, "{workers}");
        }
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let img = image(16, 16, |x, y| match (x + y) % 4 {
            0 => [f32::NAN, 2.0, -1.0, 1.0],
            1 => [f32::INFINITY, 0.5, 1e9, f32::NAN],
            2 => [8.0, 8.0, 8.0, 1.0],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 0.5],
        });
        let out = render(Settings::default(), &img);
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
            assert!((0.0..=1.0).contains(&p[3]), "{p:?}");
        }
        // The HDR pixel (8, 8, 8) still glows: its own value grows.
        let hot = out.pixels[2 * 16];
        assert!(hot[0] > 8.0, "{hot:?}");
    }
}
