//! Astigmatism: the sagittal / meridional focus split of a lens with
//! astigmatism, after Masaki Kawase's optical-effects course (SIGGRAPH
//! 2015, "Real-time Rendering of Physically Based Optical Effect in
//! Theory and Practice"). The tangential and sagittal focal surfaces do
//! not coincide, so bokeh streaks run one way on one side of the focus
//! ring and flip 90 degrees on the other side. Host independent
//! (straight, normalized RGBA) so it can be unit tested and previewed
//! without After Effects.
//!
//! The pipeline is the Python prototype's (`optical_daily_prototypes.py`,
//! `fx_astigmatism`), in linear light. The prototype has no depth, so
//! the front/back of focus is read as inside/outside of a focus ring
//! around the centre:
//! - the input is decoded from sRGB to linear (the sRGB EOTF);
//! - the frame is unwrapped to polar coordinates around the centre
//!   (1440 angle samples, one column per pixel of radius, bilinear with
//!   edge extension — the prototype's `Polar`);
//! - the polar image is blurred two ways with a Gaussian of sigma
//!   `Blur`: along the radius (reflected at the ends, scipy's default)
//!   and along the angle (wrapping);
//! - both blurs are mapped back; inside the ring the tangential blur
//!   wins, outside it the radial blur wins, crossfaded by a smoothstep
//!   of the normalized radius from `Focus - 0.15` to `Focus + 0.15`
//!   (the prototype's 0.30 to 0.60 at the default Focus of 0.45);
//! - the directional result is mixed over the original with strength
//!   `min(0.25 + rn, 1) * 0.9 * Amount / 100`, clipped to 1, where `rn`
//!   is the radius normalized by the farthest corner distance;
//! - the sum is encoded back to sRGB.
//!
//! Parameter defaults are the prototype's constants, so the default
//! render is the prototype's look. Differences from the prototype: the
//! Gaussian kernels are truncated at 3 sigma + 1 (the repository's
//! convention, `tracks/10_ostromoukhov_dither`) instead of scipy's
//! 4 sigma, which changes only the far tails of the blurs.
//!
//! The sRGB powers, the Gaussian weights and the polar trig use
//! `ae_detmath` (no libm), and everything else is +, -, *, / on f32
//! with a fixed accumulation order, so the native preview and the .aex
//! render the same pixels (scripts/cloud/parity.py astigmatism).
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight and
//! the alpha is passed through (values made finite first, NaN is 0;
//! alpha clipped to 0..1). Colour is not clipped: HDR values stay
//! finite through the blurs and the mix.
//!
//! The polar blurs depend on the whole frame, so a partial render
//! computes the whole layer and crops it (the plug-in asks AE for the
//! whole layer). Sigmas are in polar samples (radius samples are one
//! pixel apart; angle samples are 2 * PI * r / 1440 pixels of arc) and
//! are not scaled by the host's downsampling. Every output pixel is
//! computed independently, so the result does not depend on the worker
//! count.

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::polar::{
    blur_radius, blur_theta, sample_polar, theta_samples, to_polar,
};
use ae_plugin_kit::imaging::{gaussian_kernel, smoothstep32};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Largest Amount (percent of the prototype's blend strength).
pub const MAX_AMOUNT: f32 = 200.0;

/// Largest Blur (sigma of the polar Gaussian, in polar samples).
pub const MAX_BLUR: f32 = 100.0;

/// Smallest / largest Center (percent of the frame, track 14's
/// convention: the valid range reaches well off-frame).
pub const CENTER_MIN: f32 = -1000.0;
pub const CENTER_MAX: f32 = 2000.0;

/// Angle samples of the polar image (the prototype's `n_theta`).
pub const N_THETA: usize = 1440;

/// Half width of the focus ring crossfade, in normalized radius (the
/// prototype's smoothstep runs 0.30 to 0.60 around the default 0.45).
pub const FOCUS_HALF_WIDTH: f32 = 0.15;

/// The blend strength's radius term: `min(STRENGTH_OFFSET + rn, 1)`
/// scaled by `STRENGTH_GAIN` (the prototype's
/// `clip(0.25 + rn, 0, 1) * 0.9`).
pub const STRENGTH_OFFSET: f32 = 0.25;
pub const STRENGTH_GAIN: f32 = 0.9;

/// Cap on the polar image's pixel count (track 14's safeguard): a
/// centre pushed far off-frame grows the radius, so the angle samples
/// are thinned to stay under the cap instead.
pub const POLAR_PIXEL_CAP: usize = 64_000_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Blend strength, in percent of the prototype's
    /// `min(0.25 + rn, 1) * 0.9` (0 is the identity).
    pub amount: f32,
    /// Centre of the focus ring crossfade, in percent of the
    /// normalized radius (the ring runs `focus - 15` to `focus + 15`).
    pub focus: f32,
    /// Sigma of the polar Gaussian blurs, in polar samples (the
    /// prototype's 4.5).
    pub blur: f32,
    /// Centre of the polar unwrap, in percent of the frame width
    /// (50 is the frame centre; the prototype's fixed centre).
    pub center_x: f32,
    /// Centre of the polar unwrap, in percent of the frame height.
    pub center_y: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            amount: 100.0,
            focus: 45.0,
            blur: 4.5,
            center_x: 50.0,
            center_y: 50.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to the
    /// defaults (a NaN amount would otherwise poison the mix).
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f32, min: f32, max: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(min, max)
            } else {
                fallback
            }
        };
        Self {
            amount: keep(self.amount, 0.0, MAX_AMOUNT, d.amount),
            focus: keep(self.focus, 0.0, 100.0, d.focus),
            blur: keep(self.blur, 0.0, MAX_BLUR, d.blur),
            center_x: keep(self.center_x, CENTER_MIN, CENTER_MAX, d.center_x),
            center_y: keep(self.center_y, CENTER_MIN, CENTER_MAX, d.center_y),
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

/// `region` of the result. The polar blurs depend on the whole frame,
/// so the whole input is rendered and cropped: equal to the same
/// pixels of [`render`].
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
        input
            .pixels
            .iter()
            .map(|p| {
                [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    sanitize(p[3], 0.0, 1.0, 0.0),
                ]
            })
            .collect(),
    );
    // Amount 0 is the identity, exactly (no sRGB round trip, no polar
    // resampling).
    if s.amount == 0.0 {
        return clean;
    }
    let mut lin = vec![[0.0f32; 3]; w * h];
    for_each_row_chunk(&mut lin, w, workers, |first, rows| {
        for (dst, p) in rows.iter_mut().zip(&clean.pixels[first * w..]) {
            *dst = [p[0], p[1], p[2]];
        }
        ae_plugin_kit::imaging::srgb_to_linear_slice(rows.as_flattened_mut());
    });
    // Geometry: the centre in pixels, the farthest corner distance
    // (the prototype's r.max() at the default centre), and one polar
    // column per pixel of radius out to just past that corner.
    let cx = (w - 1) as f32 * s.center_x / 100.0;
    let cy = (h - 1) as f32 * s.center_y / 100.0;
    let dxm = cx.abs().max((cx - (w - 1) as f32).abs());
    let dym = cy.abs().max((cy - (h - 1) as f32).abs());
    let rmax = (dxm * dxm + dym * dym).sqrt();
    let nr = (rmax.ceil() as usize + 1).max(1);
    let nt = theta_samples(nr, N_THETA, POLAR_PIXEL_CAP);
    // Unwrap, blur both ways in polar space.
    let polar = to_polar(&lin, w, h, cx, cy, nr, nt, workers);
    let kernel = gaussian_kernel(s.blur as f64);
    let p_rad = blur_radius(&polar, nr, nt, &kernel, workers);
    let p_tan = blur_theta(&polar, nr, nt, &kernel, workers);
    drop(polar);
    // Map back and mix, per pixel: inside the focus ring the
    // tangential blur wins, outside it the radial blur wins.
    let focus = s.focus / 100.0;
    let ring_lo = focus - FOCUS_HALF_WIDTH;
    let ring_hi = focus + FOCUS_HALF_WIDTH;
    let gain = STRENGTH_GAIN * (s.amount / 100.0);
    let mut pixels = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut pixels, w, workers, |y0, chunk| {
        let mut rgb_row = vec![[0.; 3]; w];
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, px) in rgb_row.iter_mut().enumerate() {
                let dx = x as f32 - cx;
                let dyy = y as f32 - cy;
                let r = (dx * dx + dyy * dyy).sqrt();
                let rn = if rmax > 0.0 { r / rmax } else { 0.0 };
                // Deterministic atan2 (ae_detmath, no libm), as in
                // track 14's from_polar.
                let t = ae_detmath::atan2(dyy as f64, dx as f64);
                let t = if t < 0.0 {
                    t + std::f64::consts::TAU
                } else {
                    t
                };
                let ft = (t / std::f64::consts::TAU * nt as f64) as f32;
                let a_rad = sample_polar(&p_rad, nr, nt, ft, r);
                let a_tan = sample_polar(&p_tan, nr, nt, ft, r);
                let wgt = smoothstep32(ring_lo, ring_hi, rn);
                let strength = ((STRENGTH_OFFSET + rn).min(1.0) * gain).clamp(0.0, 1.0);
                let src = lin[y * w + x];
                let mut rgb = [0.0f32; 3];
                for c in 0..3 {
                    let direc = (1.0 - wgt) * a_tan[c] + wgt * a_rad[c];
                    rgb[c] = (1.0 - strength) * src[c] + strength * direc;
                }
                *px = rgb;
            }
            ae_plugin_kit::imaging::linear_to_srgb_slice(rgb_row.as_flattened_mut());
            for (x, px) in row.iter_mut().enumerate() {
                let [r, g, b] = rgb_row[x];
                *px = [r, g, b, clean.pixels[y * w + x][3]];
            }
        }
    });
    Image::new(w, h, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    use ae_plugin_kit::imaging::reflect_index;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                px.push(f(x, y));
            }
        }
        Image::new(w, h, px)
    }

    /// A single white dot at (`dx`, `dy`) on a black frame.
    fn dot_at(w: usize, h: usize, dx: usize, dy: usize) -> Image {
        image(w, h, |x, y| {
            if x == dx && y == dy {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        })
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.amount, 100.0);
        assert_eq!(d.focus, 45.0);
        assert_eq!(d.blur, 4.5);
        assert_eq!(d.center_x, 50.0);
        assert_eq!(d.center_y, 50.0);
        // The prototype's ring: smoothstep from 0.30 to 0.60.
        let focus = d.focus / 100.0;
        assert!((focus - FOCUS_HALF_WIDTH - 0.30).abs() < 1e-6);
        assert!((focus + FOCUS_HALF_WIDTH - 0.60).abs() < 1e-6);
        // The prototype's strength at the corners: clip(1.25) * 0.9.
        assert_eq!(STRENGTH_GAIN, 0.9);
        assert_eq!(STRENGTH_OFFSET, 0.25);
        assert_eq!(N_THETA, 1440);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            amount: 999.0,
            focus: -5.0,
            blur: 10_000.0,
            center_x: 99_999.0,
            center_y: -99_999.0,
        }
        .sanitized();
        assert_eq!(s.amount, MAX_AMOUNT);
        assert_eq!(s.focus, 0.0);
        assert_eq!(s.blur, MAX_BLUR);
        assert_eq!(s.center_x, CENTER_MAX);
        assert_eq!(s.center_y, CENTER_MIN);
        let s = Settings {
            amount: f32::NAN,
            focus: f32::INFINITY,
            blur: f32::NAN,
            center_x: f32::NEG_INFINITY,
            center_y: f32::NAN,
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
                amount: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn flat_colour_survives_the_polar_round_trip() {
        // A constant frame unwraps to a constant polar image, both
        // blurs keep it constant, and the mix of a value with itself
        // is itself: only the sRGB round trip can move it.
        let img = Image::new(31, 19, vec![[0.3, 0.5, 0.7, 0.8]; 31 * 19]);
        let out = render(Settings::default(), &img);
        for p in &out.pixels {
            for c in 0..3 {
                assert!((p[c] - img.pixels[0][c]).abs() < 1e-5, "{p:?}");
            }
            assert_eq!(p[3], 0.8);
        }
    }

    #[test]
    fn blur_direction_flips_across_the_focus_ring() {
        // 401x401, centre (200, 200), rmax ~282.8. A dot at radius 70
        // (rn ~0.25) sits inside the ring, where the tangential blur
        // wins; a dot at radius 190 (rn ~0.67) sits outside, where
        // the radial blur wins. Blur is raised to 9 so the tangential
        // smear (an arc of 2 * PI * r / 1440 per angle sample) is
        // several pixels wide even at radius 70.
        let (w, h) = (401, 401);
        let s = Settings {
            blur: 9.0,
            ..Settings::default()
        };
        let at = |img: &Image, x: usize, y: usize| img.pixels[y * w + x][0];

        let inside = render(s, &dot_at(w, h, 270, 200));
        let tan_in = at(&inside, 270, 204); // 4 px along the tangent
        let rad_in = at(&inside, 274, 200); // 4 px along the radius
        assert!(tan_in > 0.03, "tangential inside {tan_in}");
        assert!(
            rad_in < tan_in * 0.3,
            "inside: tangential {tan_in} radial {rad_in}"
        );

        let outside = render(s, &dot_at(w, h, 390, 200));
        let rad_out = at(&outside, 394, 200); // 4 px along the radius
        let tan_out = at(&outside, 390, 204); // 4 px along the tangent
        assert!(rad_out > 0.03, "radial outside {rad_out}");
        assert!(
            tan_out < rad_out * 0.3,
            "outside: radial {rad_out} tangential {tan_out}"
        );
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
    }

    #[test]
    fn reflect_index_matches_scipy() {
        // scipy gaussian_filter1d's default mode="reflect":
        // (d c b a | a b c d | d c b a).
        assert_eq!(reflect_index(-1, 5), 0);
        assert_eq!(reflect_index(-2, 5), 1);
        assert_eq!(reflect_index(-4, 5), 3);
        assert_eq!(reflect_index(-5, 5), 4);
        assert_eq!(reflect_index(-6, 5), 4);
        assert_eq!(reflect_index(5, 5), 4);
        assert_eq!(reflect_index(6, 5), 3);
        assert_eq!(reflect_index(9, 5), 0);
        assert_eq!(reflect_index(3, 5), 3);
        assert_eq!(reflect_index(-7, 1), 0);
    }

    #[test]
    fn theta_samples_cap_the_polar_image() {
        assert_eq!(theta_samples(671, N_THETA, POLAR_PIXEL_CAP), N_THETA);
        assert_eq!(
            theta_samples(1_000_000, N_THETA, POLAR_PIXEL_CAP),
            POLAR_PIXEL_CAP / 1_000_000
        );
        assert_eq!(theta_samples(0, N_THETA, POLAR_PIXEL_CAP), 1);
    }
}
