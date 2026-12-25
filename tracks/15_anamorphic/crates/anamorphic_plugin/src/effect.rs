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
use ae_plugin_kit::imaging::light::{copy_bgra8, Frame, Rows};
use ae_plugin_kit::imaging::weigh::{add_along, weigh_lines};
use ae_plugin_kit::imaging::{gaussian_kernel, luma709, smoothstep32};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, par_map, par_rows, workers_for, DEFAULT_MIN_ELEMENTS,
};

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

// ---------------------------------------------------------------------------
// Rows. Designed in blood/effects/15_anamorphic/anamorphic.blood.

/// Pixels filtered at a time; blocks that no highlight reaches are skipped.
const BLOCK: usize = 32;

/// The bright pass of a row between room for `pad` pixels on each side.
struct Bright {
    /// r g b of every pixel; zero outside `runs`.
    padded: Vec<f32>,
    pad: usize,
    w: usize,
    /// Padded pixels `from..to` that may be other than zero, ascending.
    runs: Vec<(usize, usize)>,
}

impl Bright {
    fn new(w: usize, pad: usize) -> Self {
        Self {
            padded: vec![0.0; (w + 2 * pad) * 3],
            pad,
            w,
            runs: Vec::new(),
        }
    }

    /// The linear colours scaled by a smoothstep of their luminance from
    /// `lo` to `hi`, with the edge pixels repeated on both sides.
    fn fill(&mut self, lin: &[[f32; 4]], lo: f32, hi: f32) {
        let (w, pad) = (self.w, self.pad);
        for (a, b) in self.runs.drain(..) {
            self.padded[a * 3..b * 3].fill(0.0);
        }
        let row = &mut self.padded[pad * 3..(pad + w) * 3];
        bright_row(lin, lo, hi, row, pad, &mut self.runs);
        let first = [row[0], row[1], row[2]];
        let last = [row[w * 3 - 3], row[w * 3 - 2], row[w * 3 - 1]];
        if pad > 0 && first != [0.0; 3] {
            self.padded[..pad * 3].as_chunks_mut().0.fill(first);
            self.runs.insert(0, (0, pad));
        }
        if pad > 0 && last != [0.0; 3] {
            self.padded[(pad + w) * 3..].as_chunks_mut().0.fill(last);
            self.runs.push((pad + w, w + 2 * pad));
        }
    }

    /// The row convolved with `kernel` (edges repeated), into `out`. Blocks
    /// of `BLOCK` pixels that only see zeros are `false` in `some` and not
    /// written. The other zeros a block sees may be left out as well: a zero
    /// sample adds a signed zero, which never changes a sum that starts at
    /// +0, so every sum is that of all taps in kernel order.
    fn blur(&self, kernel: &[f32], out: &mut [f32], some: &mut [bool]) {
        let from = self.pad - kernel.len() / 2;
        for (b, (out, some)) in out.chunks_mut(BLOCK * 3).zip(some).enumerate() {
            // Output x sees the padded pixels from x + from on.
            let (first, n) = (b * BLOCK + from, out.len() / 3);
            let mut next = 0;
            *some = false;
            for &(a, z) in &self.runs {
                // The taps for which any pixel of the block sees the run.
                let i0 = (a + 1).saturating_sub(first + n).max(next);
                let i1 = z.saturating_sub(first).min(kernel.len());
                if i0 >= i1 {
                    continue;
                }
                if !*some {
                    *some = true;
                    out.fill(0.0);
                }
                add_along(&self.padded[(first + i0) * 3..], 3, &kernel[i0..i1], out);
                next = i1;
            }
        }
    }
}

/// `lin` scaled by the luminance mask into `out` (r g b per pixel), where it
/// is not zero; those pixels, `pad` further right, are added to `runs`.
fn bright_row(
    lin: &[[f32; 4]],
    lo: f32,
    hi: f32,
    out: &mut [f32],
    pad: usize,
    runs: &mut Vec<(usize, usize)>,
) {
    let mut found = |a: usize, b: usize| match runs.last_mut() {
        Some(run) if run.1 == a + pad => run.1 = b + pad,
        _ => runs.push((a + pad, b + pad)),
    };
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::bright_row(lin, lo, hi, out, &mut found) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (i, p) in lin.iter().enumerate().skip(done) {
        let m = smoothstep32(lo, hi, luma709([p[0], p[1], p[2]]));
        if m != 0.0 {
            out[i * 3..][..3].copy_from_slice(&[p[0] * m, p[1] * m, p[2] * m]);
            found(i, i + 1);
        }
    }
}

/// What is added to a block of pixels: r g b per pixel, `None` for nothing.
struct Light<'a> {
    long: Option<&'a [f32]>,
    short: Option<&'a [f32]>,
    glow: Option<&'a [f32]>,
}

/// Adds `streak * (long + STREAK_SHORT_WEIGHT * short)` (0 if there is no
/// long blur) `+ bokeh * glow` to the colours of `lin`.
fn add_light(lin: &mut [[f32; 4]], light: &Light, streak: [f32; 3], bokeh: f32) {
    const NONE: [f32; BLOCK * 3] = [0.0; BLOCK * 3];
    if light.long.is_none() && light.glow.is_none() {
        return;
    }
    let long = light.long.unwrap_or(&NONE);
    let short = light.short.unwrap_or(&NONE);
    let glow = light.glow.unwrap_or(&NONE);
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::add_light(lin, long, short, glow, streak, bokeh) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (i, p) in lin.iter_mut().enumerate().skip(done) {
        for c in 0..3 {
            let at = i * 3 + c;
            let a = 0.0 + streak[c] * (long[at] + STREAK_SHORT_WEIGHT * short[at]);
            p[c] += a + bokeh * glow[at];
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::STREAK_SHORT_WEIGHT;
    use std::arch::x86_64::*;

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub fn bright_row(
        lin: &[[f32; 4]],
        lo: f32,
        hi: f32,
        out: &mut [f32],
        found: &mut impl FnMut(usize, usize),
    ) -> usize {
        // Eight pixels, stored as twelve triples of which four are cut off.
        let n = lin.len().min((out.len() / 3).saturating_sub(1)) / 8 * 8;
        let set = |v: f32| _mm256_set1_ps(v);
        for i in (0..n).step_by(8) {
            // SAFETY: eight pixels at i, and one float after their triples.
            unsafe {
                let p: [__m256; 4] =
                    std::array::from_fn(|j| _mm256_loadu_ps(lin.as_ptr().add(i + 2 * j).cast()));
                // Every channel of pixels 0 2 4 6 | 1 3 5 7.
                let (rg0, rg1) = (
                    _mm256_unpacklo_ps(p[0], p[1]),
                    _mm256_unpacklo_ps(p[2], p[3]),
                );
                let (b0, b1) = (
                    _mm256_unpackhi_ps(p[0], p[1]),
                    _mm256_unpackhi_ps(p[2], p[3]),
                );
                let r = _mm256_shuffle_ps::<0x44>(rg0, rg1);
                let g = _mm256_shuffle_ps::<0xee>(rg0, rg1);
                let b = _mm256_shuffle_ps::<0x44>(b0, b1);
                let rg =
                    _mm256_add_ps(_mm256_mul_ps(set(0.2126), r), _mm256_mul_ps(set(0.7152), g));
                let luma = _mm256_add_ps(rg, _mm256_mul_ps(set(0.0722), b));
                // Most of a frame is not bright: no division there.
                let above = _mm256_cmp_ps::<_CMP_NLE_UQ>(luma, set(lo));
                if _mm256_movemask_ps(above) == 0 {
                    continue;
                }
                let t = _mm256_div_ps(_mm256_sub_ps(luma, set(lo)), set(hi - lo));
                // The second operand for NaN, as `clamp` keeps it.
                let t = _mm256_min_ps(set(1.0), _mm256_max_ps(set(0.0), t));
                let u = _mm256_sub_ps(set(3.0), _mm256_mul_ps(set(2.0), t));
                let m = _mm256_mul_ps(_mm256_mul_ps(t, t), u);
                let m = [
                    _mm256_permute_ps::<0x00>(m),
                    _mm256_permute_ps::<0x55>(m),
                    _mm256_permute_ps::<0xaa>(m),
                    _mm256_permute_ps::<0xff>(m),
                ];
                for j in 0..4 {
                    let v = _mm256_mul_ps(p[j], m[j]);
                    let to = out.as_mut_ptr().add((i + 2 * j) * 3);
                    _mm_storeu_ps(to, _mm256_castps256_ps128(v));
                    _mm_storeu_ps(to.add(3), _mm256_extractf128_ps::<1>(v));
                }
                // The float after the triples belongs to the next pixel.
                *out.get_unchecked_mut((i + 8) * 3) = 0.0;
                found(i, i + 8);
            }
        }
        n
    }

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub fn add_light(
        lin: &mut [[f32; 4]],
        long: &[f32],
        short: &[f32],
        glow: &[f32],
        streak: [f32; 3],
        bokeh: f32,
    ) -> usize {
        let len = lin.len();
        assert!(long.len().min(short.len()).min(glow.len()) >= len * 3);
        // The load of a triple reads one float more.
        let n = len.saturating_sub(1) / 2 * 2;
        let [r, g, b] = streak;
        let streak = _mm256_setr_ps(r, g, b, 0.0, r, g, b, 0.0);
        let half = _mm256_set1_ps(STREAK_SHORT_WEIGHT);
        let bokeh = _mm256_set1_ps(bokeh);
        for i in (0..n).step_by(2) {
            // SAFETY: pixels i and i + 1, and the float after their triples.
            unsafe {
                let load = |v: &[f32]| {
                    let at = v.as_ptr().add(i * 3);
                    let a = _mm256_castps128_ps256(_mm_loadu_ps(at));
                    _mm256_insertf128_ps::<1>(a, _mm_loadu_ps(at.add(3)))
                };
                let blurs = _mm256_add_ps(load(long), _mm256_mul_ps(half, load(short)));
                let a = _mm256_add_ps(_mm256_setzero_ps(), _mm256_mul_ps(streak, blurs));
                let a = _mm256_add_ps(a, _mm256_mul_ps(bokeh, load(glow)));
                let to = lin.as_mut_ptr().add(i).cast();
                let p = _mm256_loadu_ps(to);
                _mm256_storeu_ps(to, _mm256_blend_ps::<0x88>(_mm256_add_ps(p, a), p));
            }
        }
        n
    }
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

    /// Both gains at zero are the identity, exactly (no sRGB round trip).
    fn is_off(&self) -> bool {
        self.streak_intensity == 0.0 && self.bokeh_intensity == 0.0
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
    let mut out = vec![[0.0f32; 4]; w * h];
    if s.is_off() {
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
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, 32);
    if s.is_off() {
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

/// The bright pass of a row blurred horizontally for the bokeh glow.
struct Glow {
    /// r g b of the blocks that are `true` in `some`.
    row: Vec<f32>,
    some: Vec<bool>,
}

fn render_rows<T: Send>(
    s: &Settings,
    frame: Frame,
    w: usize,
    h: usize,
    workers: usize,
    rows: Rows<T>,
) {
    let (lo, hi) = (s.threshold, s.threshold + KNEE);
    let blocks = w.div_ceil(BLOCK);
    // First the rows that the vertical blur of the glow reads; `None` for
    // rows without highlights.
    let ky = gaussian_kernel(BOKEH_SIGMA_Y);
    let glow: Option<Vec<Vec<Option<Glow>>>> = (s.bokeh_intensity > 0.0).then(|| {
        let kx = gaussian_kernel(BOKEH_SIGMA_Y * s.bokeh_aspect as f64);
        par_map(h.div_ceil(ROWS), workers, |i| {
            let mut lin = vec![[0.0f32; 4]; w];
            let mut bright = Bright::new(w, kx.len() / 2);
            (i * ROWS..((i + 1) * ROWS).min(h))
                .map(|y| {
                    frame.linear_row(y, &mut lin);
                    bright.fill(&lin, lo, hi);
                    if bright.runs.is_empty() {
                        return None;
                    }
                    let mut g = Glow {
                        row: vec![0.0; w * 3],
                        some: vec![false; blocks],
                    };
                    bright.blur(&kx, &mut g.row, &mut g.some);
                    Some(g)
                })
                .collect()
        })
    });
    let long = gaussian_kernel(s.streak_length as f64);
    let short = gaussian_kernel(s.streak_length as f64 * STREAK_SHORT_RATIO);
    let streak = TINT.map(|t| s.streak_intensity * t);
    let put = rows.put;
    let (row_len, per) = (rows.row_len, rows.per);
    par_rows(rows.out, row_len, ROWS, workers, |y0, chunk| {
        let mut lin = vec![[0.0f32; 4]; w];
        let mut bright = Bright::new(w, long.len().max(short.len()) / 2);
        let mut blurred = [(); 2].map(|_| (vec![0.0f32; w * 3], vec![false; blocks]));
        let (mut near, mut lines, mut weights) = (Vec::new(), Vec::new(), Vec::new());
        for (y, row) in (y0..).zip(chunk.chunks_mut(row_len)) {
            frame.linear_row(y, &mut lin);
            // The bright pass was empty if the glow's row is.
            let dark = |g: &Vec<Vec<Option<Glow>>>| g[y / ROWS][y % ROWS].is_none();
            let streaks = s.streak_intensity > 0.0 && !glow.as_ref().is_some_and(dark);
            if streaks {
                bright.fill(&lin, lo, hi);
                for (kernel, (out, some)) in [&long, &short].into_iter().zip(&mut blurred) {
                    bright.blur(kernel, out, some);
                }
            }
            // The rows with highlights that the glow comes from.
            near.clear();
            if let Some(glow) = &glow {
                for (i, &k) in ky.iter().enumerate() {
                    let y = (y + i).saturating_sub(ky.len() / 2).min(h - 1);
                    near.extend(glow[y / ROWS][y % ROWS].as_ref().map(|g| (g, k)));
                }
            }
            for (b, lin) in lin.chunks_mut(BLOCK).enumerate() {
                let at = b * BLOCK * 3..b * BLOCK * 3 + lin.len() * 3;
                let blur = |i: usize| {
                    let (out, some) = &blurred[i];
                    (streaks && some[b]).then(|| &out[at.clone()])
                };
                // The rows of this block that are other than zero.
                lines.clear();
                weights.clear();
                for &(g, k) in &near {
                    if g.some[b] {
                        lines.push(&g.row[at.clone()]);
                        weights.push(k);
                    }
                }
                let mut sum = [0.0f32; BLOCK * 3];
                let sum = &mut sum[..at.len()];
                let light = Light {
                    long: blur(0),
                    short: blur(1),
                    glow: (!lines.is_empty()).then(|| {
                        weigh_lines(&lines, &weights, sum);
                        &*sum
                    }),
                };
                add_light(lin, &light, streak, s.bokeh_intensity);
            }
            put(&lin, &mut row[..w * per]);
        }
    });
}

/// Rows handed to a thread at a time.
const ROWS: usize = 16;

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

    /// The blur that skips zeros against the plain one, on rows with a few
    /// highlights.
    #[test]
    fn sparse_blur_equals_the_shared_clamped_blur() {
        for w in [1, 7, 33, 200] {
            for (every, lo) in [(1, -1.0), (1, 0.5), (29, 0.0), (90, 0.0), (500, 0.0)] {
                let lin: Vec<[f32; 4]> = (0..w)
                    .map(|i| match i % every {
                        0 => [i as f32 * 0.013, (i % 7) as f32 * 0.17, 1.0, 0.5],
                        _ => [0.0; 4],
                    })
                    .collect();
                let bp: Vec<[f32; 3]> = lin
                    .iter()
                    .map(|p| {
                        let m = smoothstep32(lo, lo + KNEE, luma709([p[0], p[1], p[2]]));
                        [p[0] * m, p[1] * m, p[2] * m]
                    })
                    .collect();
                let mut bright = Bright::new(w, 25);
                for kernel in [vec![1.0], gaussian_kernel(1.3), gaussian_kernel(8.0)] {
                    bright.fill(&lin, lo, lo + KNEE);
                    let mut got = vec![f32::NAN; w * 3];
                    let mut some = vec![true; w.div_ceil(BLOCK)];
                    bright.blur(&kernel, &mut got, &mut some);
                    for (got, some) in got.chunks_mut(BLOCK * 3).zip(some) {
                        if !some {
                            got.fill(0.0);
                        }
                    }
                    let edge = ae_plugin_kit::imaging::Edge::Clamp;
                    let want = ae_plugin_kit::imaging::blur_channels_h(&bp, w, 1, &kernel, edge, 1);
                    assert_eq!(got, want.as_flattened(), "{w} {every} {lo}");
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
