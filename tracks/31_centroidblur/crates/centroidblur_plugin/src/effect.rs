//! CentroidBlur: a warp that pulls every pixel's *sampling position*
//! toward the local brightness centroid — the centre of mass of the
//! image's light — while the frame edges are pinned in place. The
//! pull is applied in small capped steps, iterated, so the
//! deformation accumulates inward from bright/dark boundaries
//! instead of happening all at once. Host independent (straight,
//! normalized RGBA) so it can be unit tested and previewed without
//! After Effects.
//!
//! The pipeline is the Python prototype's (`/tmp/centroid_v2.py`,
//! the "pinned" version, judged by eye against its renders):
//! - centroid field: from the *original* image, weight
//!   `w = L + 0.05` with `L` the Rec. 709 luminance of the
//!   linearized colour; moments `m0 = blur(w)`, `mx = blur(x * w)`,
//!   `my = blur(y * w)`; the centroid is `(mx / m0, my / m0)`.
//! - advection: each output pixel's sampling position `S` starts at
//!   the pixel itself and takes `Iterations` steps
//!   `S += pin * (C(S) - S)`, the step length capped at
//!   `3 px * Strength`; `C` is the fixed centroid field, bilinearly
//!   sampled at the current `S`.
//! - pin: `pin = smoothstep(dist / (Radius * Edge Pin))` with `dist`
//!   the distance to the nearest frame edge — 0 on the border, 1 at
//!   `Radius * Edge Pin` pixels inside. `Edge Pin = 0` disables the
//!   pin (pin is 1 everywhere).
//! - the output is the source bilinearly sampled at the final `S`,
//!   blended with the input by `Mix`. One single resample: the
//!   iterations move only the 2-float position field, never the
//!   image, so nothing blurs or compounds between steps.
//!
//! Deliberate differences from the prototype, all in the tails of
//! the look:
//! - the prototype's moments use a uniform disc kernel (radius
//!   `Radius`) via FFT; here a separable Gaussian from
//!   `ae_plugin_kit::imaging` with `sigma = Radius / 2` — a uniform
//!   disc of radius r has per-axis variance r^2 / 4, so the Gaussian
//!   matches its second moment, and its falloff is smoother (no
//!   hard window edge in the centroid field). No FFT anywhere.
//! - the centroid field is computed at half resolution (box-averaged
//!   2x2 moments, Gaussian sigma halved with the grid) and sampled
//!   bilinearly during the advection. The field is smooth by
//!   construction — its sigma is at least 2 full-res pixels — so
//!   the half-res grid carries it without visible loss, and the
//!   moment blur, the render's dominant cost at full resolution,
//!   shrinks eightfold. This is what keeps the default render
//!   fast (see the track README's measured times).
//! - the prototype's FFT blur wraps around the frame (mass leaks
//!   in from the opposite edge); the moment blur here clamps to the
//!   edge, the repository's convention. Clamping biases the
//!   centroid of a flat field slightly inward within ~sigma of the
//!   border — exactly the zone the pin ramp covers, and invisible
//!   there because a flat field samples as itself wherever the
//!   position lands.
//! - the prototype resamples the *linearized* image and converts
//!   back; here the final sample reads the stored values directly
//!   (AE float pixels are scene-linear already; the stored values
//!   are what every other warp in this repository samples). Only
//!   the centroid *weights* linearize, as in the prototype. This
//!   also makes pinned border pixels bit-exact copies of the input.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN
//! is 0; alpha clipped to 0..1). Colour is not clipped.
//!
//! A partial render computes the whole layer and crops it (the
//! plug-in asks AE for the whole layer), so it is bit-identical to
//! the full render by construction. Radius and the step cap are in
//! rendered pixels and are not scaled by the host's downsampling.
//! The centroid field is fixed before the iterations start and
//! every output pixel's trajectory is independent of every other,
//! so the result does not depend on the worker count.

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::{
    blur_channels, gaussian_kernel, luma709, sample_bilinear, smoothstep32, Edge,
};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Radius (the centroid window, in pixels).
pub const MIN_RADIUS: f32 = 0.0;

/// Largest Radius.
pub const MAX_RADIUS: f32 = 240.0;

/// The slider's range end for Radius (larger values can be typed in).
pub const SLIDER_MAX_RADIUS: f32 = 120.0;

/// Largest Iterations (advection steps per pixel).
pub const MAX_ITERATIONS: u32 = 128;

/// The slider's range end for Iterations (larger values can be typed in).
pub const SLIDER_MAX_ITERATIONS: u32 = 32;

/// Smallest Strength (step-cap multiplier).
pub const MIN_STRENGTH: f32 = 0.0;

/// Largest Strength.
pub const MAX_STRENGTH: f32 = 10.0;

/// The slider's range end for Strength (larger values can be typed in).
pub const SLIDER_MAX_STRENGTH: f32 = 3.0;

/// Floor added to the linear luminance to form the centroid weight
/// (the prototype's `w = L + 0.05`): even black pixels carry a
/// little mass, so the centroid is defined everywhere.
pub const WEIGHT_FLOOR: f32 = 0.05;

/// Per-iteration step cap in pixels at Strength = 1 (the
/// prototype's 3 px). A pixel's sampling position never moves more
/// than `STEP_CAP * Strength` in one iteration, so the total reach
/// is bounded by `Iterations * STEP_CAP * Strength`.
pub const STEP_CAP: f32 = 3.0;

/// Gaussian sigma per unit of Radius, at full-res scale. A uniform
/// disc of radius r has per-axis variance r^2 / 4, i.e. standard
/// deviation r / 2; matching the second moment makes the Gaussian
/// window cover the same mass as the prototype's disc of radius
/// `Radius`. The centroid field is built at half resolution, so
/// the kernel actually used has sigma `Radius * SIGMA_PER_RADIUS
/// * 0.5`.
pub const SIGMA_PER_RADIUS: f64 = 0.5;

/// Below this blurred mass the centroid is meaningless (can only
/// happen for strongly negative HDR colours, whose weight clamps
/// to 0); the pixel's own position is used instead.
pub(crate) const MIN_MASS: f32 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Centroid window size in pixels (the prototype's disc radius
    /// 30; here the Gaussian sigma is `radius / 2`).
    pub radius: f32,
    /// Advection steps (the prototype's 8).
    pub iterations: u32,
    /// Step-cap multiplier (1 = the prototype's 3 px cap).
    pub strength: f32,
    /// Pin strength as a fraction: 1 pins over a `radius`-wide ramp
    /// (the prototype), 0 disables pinning.
    pub edge_pin: f32,
    /// Blend with the input, as a fraction (1 = the full effect).
    pub mix: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            radius: 30.0,
            iterations: 8,
            strength: 1.0,
            edge_pin: 1.0,
            mix: 1.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to the
    /// defaults.
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            radius: keep(self.radius, MIN_RADIUS, MAX_RADIUS, d.radius),
            iterations: self.iterations.clamp(0, MAX_ITERATIONS),
            strength: keep(self.strength, MIN_STRENGTH, MAX_STRENGTH, d.strength),
            edge_pin: keep(self.edge_pin, 0.0, 1.0, d.edge_pin),
            mix: keep(self.mix, 0.0, 1.0, d.mix),
        }
    }
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, workers)
}

/// `region` of the result. The whole input is rendered and cropped:
/// equal to the same pixels of [`render`].
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

/// The pin factor of a pixel: 0 on the frame border, ramping to 1
/// over `ramp` pixels of distance from the nearest edge. A
/// non-positive ramp disables pinning (1 everywhere).
fn pin_at(x: usize, y: usize, w: usize, h: usize, ramp: f32) -> f32 {
    if ramp <= 0.0 {
        return 1.0;
    }
    let dist = x.min(w - 1 - x).min(y.min(h - 1 - y)) as f32;
    smoothstep32(0.0, ramp, dist)
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let mut clean_pixels = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut clean_pixels, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let src = &input.pixels[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (cell, p) in row.iter_mut().zip(src) {
                *cell = [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    sanitize(p[3], 0.0, 1.0, 0.0),
                ];
            }
        }
    });
    let clean = Image::new(w, h, clean_pixels);
    // Mix at zero is the identity, exactly; so is a zero Radius,
    // Strength or Iterations (no window, no step, no walk).
    if s.mix == 0.0 || s.radius == 0.0 || s.strength == 0.0 || s.iterations == 0 {
        return clean;
    }

    // Centroid field of the original image, computed at half
    // resolution: the field is smooth by construction (its Gaussian
    // sigma is Radius / 2, at least 2 full-res pixels), so a
    // half-res grid sampled bilinearly carries the same field, and
    // the moment blur — the render's dominant cost at full
    // resolution — shrinks eightfold (a quarter of the pixels, half
    // the kernel). The three moment planes travel packed as one
    // 3-channel field so a single separable blur (the kit's,
    // clamp to edge) computes all of them. Moments are box averages
    // of the per-pixel [w, x * w, y * w] over each 2x2 block (less
    // at the right/bottom edges), with x and y in *full-res*
    // coordinates, so the ratio mx / m0 is the centroid in full-res
    // coordinates directly. Half-res cell (bx, by) holds the field
    // value at the full-res position (2 * bx + 0.5, 2 * by + 0.5).
    let (hw, hh) = ((w + 1) / 2, (h + 1) / 2);
    let mut moments = vec![[0.0f32; 3]; hw * hh];
    for_each_row_chunk(&mut moments, hw, workers, |by0, chunk| {
        let mut lin = vec![[0.; 3]; w * 2];
        for (dy, row) in chunk.chunks_mut(hw).enumerate() {
            let by = by0 + dy;
            let first = 2 * by * w;
            let pair = &mut lin[..(w * h - first).min(2 * w)];
            for (dst, p) in pair.iter_mut().zip(&clean.pixels[first..]) {
                *dst = [p[0], p[1], p[2]];
            }
            ae_plugin_kit::imaging::srgb_to_linear_slice(pair.as_flattened_mut());
            for (bx, cell) in row.iter_mut().enumerate() {
                let mut acc = [0.0f32; 3];
                let mut n = 0.0f32;
                for ddy in 0..2 {
                    for ddx in 0..2 {
                        let (x, y) = (2 * bx + ddx, 2 * by + ddy);
                        if x < w && y < h {
                            let lum = luma709(pair[ddy * w + x]);
                            let wt = (lum + WEIGHT_FLOOR).max(0.0);
                            acc[0] += wt;
                            acc[1] += x as f32 * wt;
                            acc[2] += y as f32 * wt;
                            n += 1.0;
                        }
                    }
                }
                *cell = [acc[0] / n, acc[1] / n, acc[2] / n];
            }
        }
    });
    let kernel = gaussian_kernel(s.radius as f64 * SIGMA_PER_RADIUS * 0.5);
    let blurred = blur_channels::<3>(&moments, hw, hh, &kernel, &kernel, Edge::Clamp, workers);
    let mut centroid: Vec<[f32; 2]> = Vec::with_capacity(hw * hh);
    for by in 0..hh {
        for bx in 0..hw {
            let m = blurred[by * hw + bx];
            centroid.push(if m[0] > MIN_MASS {
                [m[1] / m[0], m[2] / m[0]]
            } else {
                // No mass anywhere near: the cell's own centre.
                [(2 * bx) as f32 + 0.5, (2 * by) as f32 + 0.5]
            });
        }
    }

    // Advect the sampling positions. The centroid field is fixed,
    // so each pixel's trajectory is independent: capped steps
    // toward the centroid sampled at the current position, scaled
    // by the pin. Only the 2-float position field moves — the image
    // itself is resampled exactly once, at the end.
    let ramp = s.radius * s.edge_pin;
    let cap = STEP_CAP * s.strength;
    let cap2 = cap * cap;
    let pin: Vec<f32> = (0..w * h)
        .map(|i| pin_at(i % w, i / w, w, h, ramp))
        .collect();
    let mut pos: Vec<[f32; 2]> = (0..w * h)
        .map(|i| [(i % w) as f32, (i / w) as f32])
        .collect();
    for _ in 0..s.iterations {
        for_each_row_chunk(&mut pos, w, workers, |y0, chunk| {
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + dy;
                for (x, cell) in row.iter_mut().enumerate() {
                    let pin = pin[y * w + x];
                    if pin == 0.0 {
                        continue;
                    }
                    // The half-res field's value at cell (bx, by)
                    // lives at full-res (2 bx + 0.5, 2 by + 0.5).
                    let c = sample_bilinear::<2>(
                        &centroid,
                        hw,
                        hh,
                        (cell[0] - 0.5) * 0.5,
                        (cell[1] - 0.5) * 0.5,
                    );
                    let dx = c[0] - cell[0];
                    let dyv = c[1] - cell[1];
                    let len2 = dx * dx + dyv * dyv;
                    let scale = if len2 > cap2 { cap / len2.sqrt() } else { 1.0 };
                    cell[0] = (cell[0] + pin * dx * scale).clamp(0.0, (w - 1) as f32);
                    cell[1] = (cell[1] + pin * dyv * scale).clamp(0.0, (h - 1) as f32);
                }
            }
        });
    }

    // The single resample: the source (packed RGB) at the final
    // positions, blended with the input by Mix. A position that
    // never moved copies its own pixel — mathematically the same
    // bilinear sample, but bit-exact (this is what makes pinned
    // border pixels exact copies of the source).
    let src3: Vec<[f32; 3]> = clean.pixels.iter().map(|p| [p[0], p[1], p[2]]).collect();
    let m = s.mix;
    let mut out = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, cell) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let sp = pos[i];
                let src = clean.pixels[i];
                let warped = if sp[0] == x as f32 && sp[1] == y as f32 {
                    [src[0], src[1], src[2]]
                } else {
                    sample_bilinear::<3>(&src3, w, h, sp[0], sp[1])
                };
                *cell = [
                    src[0] * (1.0 - m) + warped[0] * m,
                    src[1] * (1.0 - m) + warped[1] * m,
                    src[2] * (1.0 - m) + warped[2] * m,
                    src[3],
                ];
            }
        }
    });
    Image::new(w, h, out)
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
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.radius, 30.0);
        assert_eq!(d.iterations, 8);
        assert_eq!(d.strength, 1.0);
        assert_eq!(d.edge_pin, 1.0);
        assert_eq!(d.mix, 1.0);
        assert_eq!(WEIGHT_FLOOR, 0.05);
        assert_eq!(STEP_CAP, 3.0);
        assert_eq!(SIGMA_PER_RADIUS, 0.5);
        // The half-res field's kernel: sigma = 30 / 2 / 2 = 7.5 ->
        // kernel radius 3 * 7.5 + 1 = 23 (taps -23..=23).
        assert_eq!(gaussian_kernel(30.0 * SIGMA_PER_RADIUS * 0.5).len(), 47);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            radius: 999.0,
            iterations: 0,
            strength: 99.0,
            edge_pin: -1.0,
            mix: 2.0,
        }
        .sanitized();
        assert_eq!(s.radius, MAX_RADIUS);
        assert_eq!(s.iterations, 0);
        assert_eq!(s.strength, MAX_STRENGTH);
        assert_eq!(s.edge_pin, 0.0);
        assert_eq!(s.mix, 1.0);
        let s = Settings {
            radius: f32::NAN,
            iterations: 1000,
            strength: f32::INFINITY,
            edge_pin: f32::NAN,
            mix: f32::NEG_INFINITY,
        }
        .sanitized();
        let d = Settings::default();
        assert_eq!(s.radius, d.radius);
        assert_eq!(s.iterations, MAX_ITERATIONS);
        assert_eq!(s.strength, d.strength);
        assert_eq!(s.edge_pin, d.edge_pin);
        assert_eq!(s.mix, d.mix);
    }

    #[test]
    fn mix_zero_is_the_identity() {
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
                mix: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn zero_radius_strength_or_iterations_is_the_identity() {
        let img = image(23, 17, |x, y| {
            [x as f32 / 22.0, ((x * y) % 7) as f32 / 6.0, 0.37, 1.0]
        });
        for s in [
            Settings {
                radius: 0.0,
                ..Settings::default()
            },
            Settings {
                strength: 0.0,
                ..Settings::default()
            },
            Settings {
                iterations: 0,
                ..Settings::default()
            },
        ] {
            assert_eq!(render(s, &img), img, "{s:?}");
        }
        // the maxima stay finite
        let s = Settings {
            radius: MAX_RADIUS,
            iterations: MAX_ITERATIONS,
            strength: MAX_STRENGTH,
            ..Settings::default()
        };
        assert!(render(s, &img)
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = image(1920, 1080, |x, y| {
            [
                ((x ^ y) % 256) as f32 / 255.0,
                x as f32 / 1919.0,
                y as f32 / 1079.0,
                1.0,
            ]
        });
        for s in [
            Settings::default(),
            Settings {
                radius: MAX_RADIUS,
                iterations: MAX_ITERATIONS,
                strength: MAX_STRENGTH,
                ..Settings::default()
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!("ZZ {s:?} {:.0}ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    #[test]
    fn constant_image_is_the_identity_at_any_setting() {
        // A flat field's centroid is the pixel itself (up to float
        // dust in the moment ratio), so positions barely move and
        // sampling a constant field returns the constant. Alpha is
        // passed through exactly.
        let img = image(37, 29, |_, _| [0.3, 0.55, 0.8, 0.6]);
        for s in [
            Settings::default(),
            Settings {
                radius: MAX_RADIUS,
                iterations: MAX_ITERATIONS,
                strength: MAX_STRENGTH,
                edge_pin: 0.0,
                mix: 1.0,
            },
            Settings {
                radius: MIN_RADIUS,
                iterations: 1,
                strength: MIN_STRENGTH,
                edge_pin: 0.5,
                mix: 0.7,
            },
        ] {
            let out = render(s, &img);
            for (p, q) in out.pixels.iter().zip(&img.pixels) {
                for c in 0..3 {
                    assert!((p[c] - q[c]).abs() < 1e-6, "{s:?} {p:?} vs {q:?}");
                }
                assert_eq!(p[3], q[3]);
            }
        }
        // Black is flat too (its weight is the floor alone).
        let black = image(21, 15, |_, _| [0.0, 0.0, 0.0, 1.0]);
        let out = render(Settings::default(), &black);
        assert_eq!(out, black);
    }

    #[test]
    fn pinned_border_is_exactly_the_source() {
        // Busy deterministic pattern; with the default pin the
        // border rows and columns must come back bit-exact (their
        // positions never move), while the interior does move.
        let img = image(64, 48, |x, y| {
            let v = ((x * 31 + y * 17) % 23) as f32 / 22.0;
            [v, 1.0 - v, ((x + y) % 7) as f32 / 6.0, 1.0]
        });
        let out = render(Settings::default(), &img);
        let (w, h) = (64, 48);
        for x in 0..w {
            assert_eq!(out.pixels[x], img.pixels[x], "top row x={x}");
            assert_eq!(
                out.pixels[(h - 1) * w + x],
                img.pixels[(h - 1) * w + x],
                "bottom row x={x}"
            );
        }
        for y in 0..h {
            assert_eq!(out.pixels[y * w], img.pixels[y * w], "left col y={y}");
            assert_eq!(
                out.pixels[y * w + w - 1],
                img.pixels[y * w + w - 1],
                "right col y={y}"
            );
        }
        assert_ne!(out, img, "the interior must actually move");
    }

    #[test]
    fn edge_pin_zero_lets_the_border_move() {
        // Black frame, one white block. The corner's centroid sits
        // inside the block, so with pinning off the corner samples
        // the block and turns bright; with the default pin the same
        // corner stays exactly black.
        let img = image(64, 48, |x, y| {
            if (8..40).contains(&x) && (8..40).contains(&y) {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let pinned = render(Settings::default(), &img);
        assert_eq!(pinned.pixels[0], [0.0, 0.0, 0.0, 1.0]);
        let free = render(
            Settings {
                edge_pin: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(
            free.pixels[0][0] > 0.5,
            "corner should sample the block: {:?}",
            free.pixels[0]
        );
    }

    #[test]
    fn bright_mass_grows_into_dark_surroundings() {
        // Dark field, white block on the right. A pixel just left
        // of the block has its centroid inside the block (the
        // block's weight dwarfs the floor-weighted dark field), so
        // its sampling position walks right and the pixel turns
        // bright: the mass grows. A pixel far from the block, in
        // flat darkness, keeps its tone.
        let (w, h) = (96, 64);
        let img = image(w, h, |x, _| {
            if x >= 64 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.1, 0.1, 0.1, 1.0]
            }
        });
        let out = render(Settings::default(), &img);
        let near = out.pixels[32 * w + 58];
        assert!(near[0] > 0.9, "near the block: {near:?}");
        let far = out.pixels[32 * w + 8];
        assert!((far[0] - 0.1).abs() < 0.02, "far from the block: {far:?}");
        // The block's own interior stays white.
        let inside = out.pixels[32 * w + 80];
        assert!((inside[0] - 1.0).abs() < 1e-6, "inside: {inside:?}");
    }

    #[test]
    fn more_iterations_move_further() {
        // The accumulated pull is monotone in the iteration count:
        // a mid-field pixel next to a bright block is brighter
        // after 8 steps than after 1.
        let (w, h) = (96, 64);
        let img = image(w, h, |x, _| {
            if x >= 64 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.1, 0.1, 0.1, 1.0]
            }
        });
        let one = render(
            Settings {
                iterations: 1,
                ..Settings::default()
            },
            &img,
        );
        let eight = render(Settings::default(), &img);
        let p1 = one.pixels[32 * w + 58][0];
        let p8 = eight.pixels[32 * w + 58][0];
        assert!(p8 > p1, "1 step {p1} vs 8 steps {p8}");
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
        let img = image(61, 43, |x, y| {
            let v = ((x as f32 * 0.37).sin() * 0.5 + 0.5) * (y as f32 / 42.0);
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
    }
}
