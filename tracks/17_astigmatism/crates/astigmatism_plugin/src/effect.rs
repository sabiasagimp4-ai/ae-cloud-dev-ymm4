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
use ae_plugin_kit::imaging::light::{copy_bgra8, Frame, Rows};
use ae_plugin_kit::imaging::polar::{
    blur_theta_row, theta_samples, widen, Columns, Grid, Spots, SPAN,
};
use ae_plugin_kit::imaging::weigh::weigh_along;
use ae_plugin_kit::imaging::{gaussian_kernel, reflect_index, smoothstep32};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use std::sync::atomic::{AtomicBool, Ordering};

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
    let mut out = vec![[0.0f32; 4]; w * h];
    // Amount 0 is the identity, exactly (no sRGB round trip, no polar
    // resampling).
    if s.amount == 0.0 {
        // Finite values (NaN is 0); alpha clipped to 0..1, colour kept.
        for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
            for (o, p) in chunk.iter_mut().zip(&input.pixels[y0 * w..]) {
                *o = p.map(finite_or_zero);
                o[3] = sanitize(p[3], 0.0, 1.0, 0.0);
            }
        });
    } else {
        let rows = Rows::straight(&mut out, w);
        render_rows(&s, Frame::Straight(&input.pixels), w, h, workers, rows);
    }
    Image::new(w, h, out)
}

/// [`render`] of premultiplied BGRA8 rows (`w * 4` bytes, `stride` bytes
/// apart) into the like.
pub fn render_bgra8(
    settings: Settings,
    (data, stride): (&[u8], usize),
    w: usize,
    h: usize,
    (out, out_stride): (&mut [u8], usize),
) {
    let s = settings.sanitized();
    if w == 0 || h == 0 {
        return;
    }
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    if s.amount == 0.0 {
        par_rows(out, out_stride, 64, workers, |y0, rows| {
            for (y, row) in (y0..).zip(rows.chunks_mut(out_stride)) {
                copy_bgra8(&data[y * stride..][..w * 4], &mut row[..w * 4]);
            }
        });
        return;
    }
    let rows = Rows::bgra8(out, out_stride);
    render_rows(&s, Frame::Bgra8 { data, stride }, w, h, workers, rows);
}

/// Rows handed to a thread at a time.
const ROWS: usize = 32;

/// Below this no blur or mix of linear values can overflow.
const BOUNDED: f32 = 1.0e30;

fn render_rows<T: Send>(
    s: &Settings,
    frame: Frame,
    w: usize,
    h: usize,
    workers: usize,
    rows: Rows<T>,
) {
    // To linear light.
    let bounded = AtomicBool::new(true);
    // SAFETY: floats; every pixel is written.
    let lin: Vec<[f32; 4]> = unsafe {
        new_rows(w * h, w, ROWS, workers, |y0, rows| {
            for (y, row) in (y0..).zip(rows.chunks_exact_mut(w)) {
                frame.linear_row(y, row);
                // Linear 8-bit colours always are.
                if matches!(frame, Frame::Straight(_))
                    && !row.as_flattened().iter().all(|v| v.abs() <= BOUNDED)
                {
                    bounded.store(false, Ordering::Relaxed);
                }
            }
        })
    };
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
    let grid = Grid::new(w, h, cx, cy, nr, nt);
    let focus = s.focus / 100.0;
    let mut mix = Mix {
        rmax,
        ring_lo: focus - FOCUS_HALF_WIDTH,
        ring_hi: focus + FOCUS_HALF_WIDTH,
        gain: STRENGTH_GAIN * (s.amount / 100.0),
        both: !(bounded.into_inner() && rmax > 0.0),
    };
    // Inside the focus ring only the tangential blur counts, outside it only
    // the radial one (a zero weight removes any finite value): the columns
    // in which each is needed, with room for a group of pixels.
    const ROOM: f32 = 12.0;
    let (rad_from, tan_to) = if mix.both {
        (0, nr)
    } else {
        (
            ((mix.ring_lo * rmax - ROOM).max(0.0) as usize).min(nr - 1),
            ((mix.ring_hi * rmax + ROOM).max(1.0) as usize).min(nr),
        )
    };
    // Unwrap, blur both ways in polar space.
    let used = grid.used();
    let kernel = gaussian_kernel(s.blur as f64);
    let tan = blur_tangential(&grid, &lin, &kernel, &used, tan_to, workers);
    let rad = blur_radial(&grid, &lin, &kernel, &used, rad_from, workers);
    let tan = Columns {
        pixels: &tan,
        from: 0,
        width: tan_to,
    };
    let rad = Columns {
        pixels: &rad,
        from: rad_from,
        width: nr - rad_from,
    };
    // 0 / 0 has no meaning for a single pixel.
    if rmax <= 0.0 {
        mix.rmax = 1.0;
    }
    // Map back and mix, a tile at a time: its samples lie close together.
    let put = rows.put;
    let (row_len, per) = (rows.row_len, rows.per);
    par_rows(rows.out, row_len, ROWS, workers, |y0, chunk| {
        let count = chunk.len().div_ceil(row_len);
        let mut spots = Spots::default();
        let mut out = [[0.0f32; 4]; SPAN];
        for x0 in (0..w).step_by(SPAN) {
            let n = SPAN.min(w - x0);
            for dy in 0..count {
                let y = y0 + dy;
                grid.locate(y, x0, n, &mut spots);
                let src = &lin[y * w + x0..][..n];
                mix.span(src, &spots, &tan, &rad, &mut out[..n]);
                put(&out[..n], &mut chunk[dy * row_len + x0 * per..][..n * per]);
            }
        }
    });
}

/// The columns `0..width` of the polar image blurred along the angle, where
/// `used` asks for them (0 elsewhere).
fn blur_tangential(
    grid: &Grid,
    lin: &[[f32; 4]],
    kernel: &[f32],
    used: &[(usize, usize)],
    width: usize,
    workers: usize,
) -> Vec<[f32; 4]> {
    let nt = grid.nt;
    let used: Vec<(usize, usize)> = used.iter().map(|&(a, b)| (a, b.min(width))).collect();
    let read = widen(&used, kernel.len() / 2);
    let polar = polar_rows(nt, width, &read, workers, |t, a, out, _| {
        grid.unwrap_row(lin, t, a, out);
    });
    polar_rows(nt, width, &used, workers, |t, a, out, lines| {
        blur_theta_row(&polar, width, nt, kernel, t, a, lines, out);
    })
}

/// The columns from `from` on of the polar image blurred along the radius
/// (reflected at both ends), where `used` asks for them (0 elsewhere).
fn blur_radial(
    grid: &Grid,
    lin: &[[f32; 4]],
    kernel: &[f32],
    used: &[(usize, usize)],
    from: usize,
    workers: usize,
) -> Vec<[f32; 4]> {
    let (nr, r) = (grid.nr, kernel.len() / 2);
    let used: Vec<(usize, usize)> = used
        .iter()
        .map(|&(a, b)| (a.max(from) - from, b.max(from) - from))
        .collect();
    let buffer = || vec![[0.0f32; 4]; nr - from + 2 * r];
    polar_rows_with(
        grid.nt,
        nr - from,
        &used,
        workers,
        buffer,
        |t, a, out, row| {
            // `row` holds the columns from a - r to b + r.
            let (a, b) = (a + from, a + from + out.len());
            let (c0, c1) = (a.saturating_sub(r), (b + r).min(nr));
            let at = |c: usize| c + r - a;
            grid.unwrap_row(lin, t, c0, &mut row[at(c0)..at(c1)]);
            for p in (0..at(c0)).chain(at(c1)..b - a + 2 * r) {
                row[p] = row[at(reflect_index((p + a) as isize - r as isize, nr))];
            }
            let row = row[..b - a + 2 * r].as_flattened();
            weigh_along(row, 4, kernel, out.as_flattened_mut());
        },
    )
}

/// [`polar_rows_with`] a buffer for the lines of a blur across rows.
fn polar_rows<'a>(
    nt: usize,
    width: usize,
    ranges: &[(usize, usize)],
    workers: usize,
    f: impl Fn(usize, usize, &mut [[f32; 4]], &mut Vec<&'a [f32]>) + Sync,
) -> Vec<[f32; 4]> {
    polar_rows_with(nt, width, ranges, workers, Vec::new, f)
}

/// A polar image of `nt` rows with `width` columns: `f(row, a, pixels, buffer)`
/// writes the columns `a..b` of the row's range, the others are 0.
fn polar_rows_with<B>(
    nt: usize,
    width: usize,
    ranges: &[(usize, usize)],
    workers: usize,
    buffer: impl Fn() -> B + Sync,
    f: impl Fn(usize, usize, &mut [[f32; 4]], &mut B) + Sync,
) -> Vec<[f32; 4]> {
    // SAFETY: floats; every pixel is written, and `f` only writes.
    unsafe {
        new_rows(nt * width, width, ROWS, workers, |t0, rows| {
            let mut buffer = buffer();
            for (t, row) in (t0..).zip(rows.chunks_exact_mut(width)) {
                let (a, b) = ranges[t];
                let b = b.max(a);
                row[..a].fill([0.0; 4]);
                row[b..].fill([0.0; 4]);
                if a < b {
                    f(t, a, &mut row[a..b], &mut buffer);
                }
            }
        })
    }
}

/// How the two blurs and the original are mixed over the radius: inside the
/// focus ring the tangential blur wins, outside it the radial blur wins.
struct Mix {
    rmax: f32,
    ring_lo: f32,
    ring_hi: f32,
    gain: f32,
    /// Read both blurs also where one has no weight.
    both: bool,
}

impl Mix {
    /// Weight of the radial blur, and strength of the blurs over the
    /// original, at distance `r` from the centre.
    #[inline(always)]
    fn weights(&self, r: f32) -> (f32, f32) {
        let rn = r / self.rmax;
        let weight = smoothstep32(self.ring_lo, self.ring_hi, rn);
        let strength = ((STRENGTH_OFFSET + rn).min(1.0) * self.gain).clamp(0.0, 1.0);
        (weight, strength)
    }

    /// The result for the pixels at `spots`, whose originals are `src`. The
    /// polar samples of a blur without any weight in a group of eight pixels
    /// are not read. Designed in blood/effects/17_astigmatism.
    fn span(
        &self,
        src: &[[f32; 4]],
        spots: &Spots,
        tan: &Columns,
        rad: &Columns,
        out: &mut [[f32; 4]],
    ) {
        #[cfg(target_arch = "x86_64")]
        let done = if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            unsafe { self.span_avx2(src, spots, tan, rad, out) }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        for (i, (o, src)) in out.iter_mut().zip(src).enumerate().skip(done) {
            let (weight, strength) = self.weights(spots.radius[i]);
            let sample = |blur: &Columns, any: bool| match any || self.both {
                true => blur.at(spots, i),
                false => [0.0; 4],
            };
            let (tan, rad) = (sample(tan, weight < 1.0), sample(rad, weight > 0.0));
            for c in 0..3 {
                let direc = (1.0 - weight) * tan[c] + weight * rad[c];
                o[c] = (1.0 - strength) * src[c] + strength * direc;
            }
            o[3] = src[3];
        }
    }

    /// Returns the number of pixels done.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn span_avx2(
        &self,
        src: &[[f32; 4]],
        spots: &Spots,
        tan: &Columns,
        rad: &Columns,
        out: &mut [[f32; 4]],
    ) -> usize {
        use ae_plugin_kit::imaging::polar::avx2::spread2;
        use std::arch::x86_64::*;
        let n = src.len().min(out.len()).min(SPAN) / 8 * 8;
        let set = |v: f32| _mm256_set1_ps(v);
        let (zero, one) = (set(0.0), set(1.0));
        let limit = |v: __m256| _mm256_min_ps(_mm256_max_ps(v, zero), one);
        for i in (0..n).step_by(8) {
            // SAFETY: eight pixels at i in all the arrays.
            unsafe {
                let r = _mm256_loadu_ps(spots.radius.as_ptr().add(i));
                let rn = _mm256_div_ps(r, set(self.rmax));
                let t = _mm256_div_ps(
                    _mm256_sub_ps(rn, set(self.ring_lo)),
                    set(self.ring_hi - self.ring_lo),
                );
                let t = limit(t);
                let u = _mm256_sub_ps(set(3.0), _mm256_mul_ps(set(2.0), t));
                let weight = _mm256_mul_ps(_mm256_mul_ps(t, t), u);
                let strength = _mm256_min_ps(_mm256_add_ps(set(STRENGTH_OFFSET), rn), one);
                let strength = limit(_mm256_mul_ps(strength, set(self.gain)));
                let any = |v: __m256| self.both || _mm256_movemask_ps(v) != 0;
                let tans = any(_mm256_cmp_ps::<_CMP_LT_OQ>(weight, one))
                    .then(|| (tan, tan.eight(spots, i)));
                let rads = any(_mm256_cmp_ps::<_CMP_GT_OQ>(weight, zero))
                    .then(|| (rad, rad.eight(spots, i)));
                let (mut weights, mut strengths) = ([0.0f32; 8], [0.0f32; 8]);
                _mm256_storeu_ps(weights.as_mut_ptr(), weight);
                _mm256_storeu_ps(strengths.as_mut_ptr(), strength);
                for j in [0, 2, 4, 6] {
                    let direc = match (&tans, &rads) {
                        (Some((tan, a)), Some((rad, b))) => {
                            let weight = spread2(&weights[j]);
                            let (tan, rad) = (tan.two(spots, i, a, j), rad.two(spots, i, b, j));
                            _mm256_add_ps(
                                _mm256_mul_ps(_mm256_sub_ps(one, weight), tan),
                                _mm256_mul_ps(weight, rad),
                            )
                        }
                        // A weight of 1 and one of 0.
                        (Some((blur, at)), None) | (None, Some((blur, at))) => {
                            blur.two(spots, i, at, j)
                        }
                        (None, None) => zero,
                    };
                    let strength = spread2(&strengths[j]);
                    let own = _mm256_loadu_ps(src.as_ptr().add(i + j).cast());
                    let v = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_sub_ps(one, strength), own),
                        _mm256_mul_ps(strength, direc),
                    );
                    let v = _mm256_blend_ps::<0x88>(v, own);
                    _mm256_storeu_ps(out.as_mut_ptr().add(i + j).cast(), v);
                }
            }
        }
        n
    }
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
