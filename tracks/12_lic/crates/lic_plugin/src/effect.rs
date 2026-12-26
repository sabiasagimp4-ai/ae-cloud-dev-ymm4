//! Line Integral Convolution (after Cabral & Leedom, "Imaging Vector Fields
//! Using Line Integral Convolution", 1993), driven by the layer's own edges.
//! Host independent (straight, normalized RGBA) so it can be unit tested and
//! previewed without After Effects.
//!
//! - Vector field: the tangent field of the layer (`ae_flow::TangentField`),
//!   the minor eigenvector of its structure tensor (Sobel gradients of the
//!   premultiplied RGB, box-smoothed twice with Flow Smoothing). It runs along
//!   edges and brush strokes; flat areas get the horizontal direction.
//! - Each output pixel follows the streamline through its centre both ways
//!   (`ae_flow::trace`, steps of half a rendered pixel, bilinear tangents)
//!   and averages the texture under it (the image bilinearly, noise cells as
//!   they are) with the weight `(1 - (s / L)^2)^2`, `s` the arc length
//!   and `L` the kernel length (reach on each side, full-resolution pixels).
//!   The weight is 0 at `L`, so the result changes continuously with it.
//! - Every channel has its own `L` (Length R / G / B, times Length Scale): the
//!   streamline is traced once and each channel stops weighing at its own
//!   length. Short channels keep the grain, long ones smear it, so the smear
//!   gets coloured fringes (red grain over blue streaks with the defaults).
//!
//! Textures:
//! - Noise: white noise (one value per Grain Size cell, anchored to the
//!   layer, Seed). Averaging flattens noise, so the result is rescaled around
//!   0.5 by the square root of the number of independent samples, times
//!   Contrast: the streaks keep the noise's contrast at every length.
//! - Image: the layer itself (premultiplied, so transparent pixels do not
//!   bleed): a smear along the flow.
//! - Noise on Image: the Noise result laid over the layer with the Overlay
//!   blend (0.5 = unchanged; stays within [0, 1] for colours in it): streaks
//!   carved into the picture without blowing out its highlights.
//!
//! Mix blends with the input. Alpha is kept from the input; fully transparent
//! output pixels get colour 0.
//!
//! Only +, -, *, /, sqrt and floor (exact in IEEE 754): bit-identical on every
//! platform and for every worker count (the native preview and the .aex are
//! compared pixel for pixel by scripts/cloud/parity.py lic).

// `!(x > y)` is deliberate (NaN goes to the safe branch); channel loops
// index several arrays at once.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

use ae_flow::{bilinear, bordered, TangentField, Tracer, STEP};
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
pub use ae_plugin_kit::geometry::{Downsample, Region};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{new_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};

#[cfg(target_arch = "x86_64")]
#[path = "walk.rs"]
mod walk;

/// Longest kernel (full-resolution pixels on each side), also after Length
/// Scale.
pub const MAX_LENGTH: f32 = 200.0;
/// Largest Length Scale (1 = 100 %).
pub const MAX_SCALE: f32 = 4.0;
pub const MIN_GRAIN: f32 = 0.5;
pub const MAX_GRAIN: f32 = 20.0;
/// Largest Contrast (1 = 100 %).
pub const MAX_CONTRAST: f32 = 4.0;
pub const MAX_SMOOTHING: f32 = 20.0;
pub const MAX_SEED: i32 = 100_000;
/// Length parameter names, in parameter order. Never reorder.
pub const LENGTH_NAMES: [&str; 3] = ["Length R", "Length G", "Length B"];

/// Popup values are 1-based. Append only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Texture {
    Noise = 1,
    Image = 2,
    NoiseOnImage = 3,
}

impl Texture {
    pub const LABELS: [&'static str; 3] = ["Noise", "Image", "Noise on Image"];
    pub const DEFAULT: Texture = Texture::NoiseOnImage;

    pub fn from_popup(value: i32) -> Self {
        match value {
            1 => Self::Noise,
            2 => Self::Image,
            _ => Self::NoiseOnImage,
        }
    }

    pub(crate) fn uses_noise(self) -> bool {
        self != Texture::Image
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub texture: Texture,
    /// Kernel lengths (reach on each side, full-resolution pixels) for R, G, B.
    pub lengths: [f32; 3],
    /// Multiplier applied to the three lengths (1 = 100 %).
    pub scale: f32,
    /// Noise cell size in full-resolution pixels.
    pub grain: f32,
    /// Noise contrast after convolution (1 = 100 %: the noise's own contrast).
    pub contrast: f32,
    /// Box radius (full-resolution pixels) the structure tensor is smoothed
    /// with, twice.
    pub smoothing: f32,
    pub seed: i32,
    /// Blend with the input (1 = 100 %: the effect only).
    pub mix: f32,
    /// The host's downsampling (not a parameter).
    pub downsample: Downsample,
}

impl Default for Settings {
    /// The plug-in's parameter defaults.
    fn default() -> Self {
        Self {
            texture: Texture::DEFAULT,
            lengths: [6.0, 12.0, 20.0],
            scale: 1.0,
            grain: 1.0,
            contrast: 1.0,
            smoothing: 2.0,
            seed: 0,
            mix: 1.0,
            downsample: Downsample::default(),
        }
    }
}

impl Settings {
    /// Finite, in-range values.
    pub fn sanitized(self) -> Self {
        Self {
            lengths: std::array::from_fn(|c| sanitize(self.lengths[c], 0.0, MAX_LENGTH, 0.0)),
            scale: sanitize(self.scale, 0.0, MAX_SCALE, 1.0),
            grain: sanitize(self.grain, MIN_GRAIN, MAX_GRAIN, 1.0),
            contrast: sanitize(self.contrast, 0.0, MAX_CONTRAST, 1.0),
            smoothing: sanitize(self.smoothing, 0.0, MAX_SMOOTHING, 2.0),
            seed: self.seed.clamp(-MAX_SEED, MAX_SEED),
            mix: sanitize(self.mix, 0.0, 1.0, 1.0),
            downsample: self.downsample.sanitized(),
            ..self
        }
    }

    /// Effective kernel length of channel `c` in full-resolution pixels.
    pub fn length(&self, c: usize) -> f64 {
        (self.lengths[c] * self.scale).clamp(0.0, MAX_LENGTH) as f64
    }

    /// The longest of the three kernels.
    pub fn max_length(&self) -> f64 {
        (0..3).map(|c| self.length(c)).fold(0.0, f64::max)
    }

    /// Box radius of the structure tensor in rendered pixels.
    pub fn tensor_radius(&self) -> usize {
        (self.smoothing as f64 * self.downsample.max()).round() as usize
    }

    /// Whether the output differs from the input at all.
    pub(crate) fn active(&self) -> bool {
        self.mix > 0.0 && (self.texture.uses_noise() || self.max_length() > 0.0)
    }

    /// Input margin (rendered pixels, x and y) a partial render needs so its
    /// streamlines and their tangents are not cut off: the kernel's reach,
    /// the pixel a sample falls in, and the structure tensor's reach.
    pub fn margin(&self) -> (i32, i32) {
        let s = self.sanitized();
        let l = s.max_length();
        if !s.active() || !(l > 0.0) {
            return (0, 0);
        }
        let tensor = 1 + 2 * s.tensor_radius() as i32;
        let m = |d: f64| ((l * d).floor() as i32).saturating_add(2 + tensor);
        (m(s.downsample.x), m(s.downsample.y))
    }
}

/// Noise value in [0, 1) of the layer pixel `(x, y)` (rendered pixels), for
/// cells of `cell` rendered pixels.
pub(crate) fn noise(seed: i32, x: i64, y: i64, cell: (f64, f64)) -> f32 {
    cell_noise(seed, cell_of(x, cell.0), cell_of(y, cell.1))
}

/// The noise cell of size `cell` that layer row or column `v` is in.
fn cell_of(v: i64, cell: f64) -> i64 {
    (v as f64 / cell).floor() as i64
}

/// Noise value of a cell.
#[inline]
fn cell_noise(seed: i32, cx: i64, cy: i64) -> f32 {
    (0.5 + 0.5 * ae_detmath::hash3(seed as u64, cx, cy, 0, 0)) as f32
}

/// Noise LIC rescaled around 0.5: `lic` averaged with weights summing to
/// `wsum` (squares to `w2sum`), samples `STEP` rendered pixels apart over
/// cells of `cell` rendered pixels. The number of independent samples is about
/// `wsum^2 / w2sum` divided by the samples per cell (at least 1), and the
/// deviation of a mean shrinks with its square root.
pub fn rescale(lic: f64, wsum: f64, w2sum: f64, cell: f64, contrast: f64) -> f64 {
    let per_cell = (cell / STEP).max(1.0);
    let n = (wsum * wsum / w2sum / per_cell).max(1.0);
    (0.5 + contrast * (lic - 0.5) * n.sqrt()).clamp(0.0, 1.0)
}

/// The Overlay blend of `top` over `base`: `top` = 0.5 leaves `base`
/// unchanged; continuous, and within [0, 1] when both are.
pub fn overlay(base: f32, top: f32) -> f32 {
    if base < 0.5 {
        2.0 * base * top
    } else {
        1.0 - 2.0 * (1.0 - base) * (1.0 - top)
    }
}

/// Everything the per-pixel convolution reads besides the pixel itself.
struct ConvCtx<'a> {
    /// The texture under each input pixel, `bordered`: premultiplied colour
    /// and alpha (Image) or the noise value; the other one is empty.
    image: &'a [[f32; 4]],
    noise: &'a [f32],
    w: usize,
    h: usize,
    /// Effective kernel length of each channel (full-resolution pixels).
    lengths: [f64; 3],
    /// `1 / lengths[c]` where `lengths[c] > 0` (0 there): the sample weight
    /// divides the arc length by the length once per channel per sample,
    /// and a multiply by the reciprocal rounds differently but by at most
    /// an ulp — far inside the approximation budget (see the track README).
    inv_lengths: [f64; 3],
    texture: Texture,
    /// `max(cell.0, cell.1)`, the noise rescale's cell size.
    cell_max: f64,
    contrast: f64,
    mix: f32,
}

impl ConvCtx<'_> {
    /// The texture of input pixel `i` (row-major); noise has alpha 1.
    fn texel(&self, i: usize) -> [f32; 4] {
        let i = (i / self.w + 1) * (self.w + 2) + i % self.w + 1;
        if self.texture == Texture::Image {
            self.image[i]
        } else {
            let n = self.noise[i];
            [n, n, n, 1.0]
        }
    }
}

/// One output pixel's convolution in progress: the weighted sums over the
/// streamline through the pixel, accumulated strictly in trace order
/// (centre, forward streamline, backward streamline).
struct Conv<'a> {
    /// Input pixel (straight RGBA) and its sanitised alpha.
    p: [f32; 4],
    alpha: f32,
    /// Per channel: weighted texture, weighted texture alpha, weight sum,
    /// sum of squared weights. The centre weighs 1. These accumulate in
    /// f32 (in the same trace order as always): the sums are bounded by
    /// the sample count (~800 at the longest kernel) and feed a result
    /// that is itself f32, so the rounding stays ~1e-6 relative — inside
    /// the approximation budget (see the track README). The walk's own
    /// arithmetic (positions, directions, arc lengths) stays f64.
    acc: [f32; 3],
    acc_a: [f32; 3],
    wsum: [f32; 3],
    w2sum: [f32; 3],
    fwd: Option<Tracer<'a>>,
    bwd: Option<Tracer<'a>>,
    /// Whether the forward trace has finished and the backward one is next.
    on_bwd: bool,
    done: bool,
}

impl<'a> Conv<'a> {
    // Called in one place, once per pixel; every argument is a different
    // value of that loop, so a struct would only repeat the names.
    #[allow(clippy::too_many_arguments)]
    fn new(
        p: [f32; 4],
        alpha: f32,
        centre: [f32; 4],
        field: Option<&'a TangentField>,
        x: usize,
        y: usize,
        reach: f64,
        ds: (f64, f64),
    ) -> Self {
        let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
        Self {
            p,
            alpha,
            acc: std::array::from_fn(|c| centre[c]),
            acc_a: [centre[3]; 3],
            wsum: [1.0; 3],
            w2sum: [1.0; 3],
            fwd: field.map(|f| Tracer::new(f, cx, cy, 1.0, reach, ds)),
            bwd: field.map(|f| Tracer::new(f, cx, cy, -1.0, reach, ds)),
            on_bwd: false,
            done: false,
        }
    }

    /// Adds one streamline sample (arc length `d`, position `(sx, sy)`,
    /// pixel `j`) to the weighted sums.
    fn add(&mut self, ctx: &ConvCtx, d: f64, sx: f64, sy: f64, j: usize) {
        // Noise cells are sampled as they are; the image bilinearly (a
        // smooth smear).
        let t = if ctx.texture == Texture::Image {
            let (idx, wt) = bilinear(ctx.w, ctx.h, sx, sy);
            let mut t = [0.0f32; 4];
            for k in 0..4 {
                let q = ctx.texel(idx[k]);
                for ch in 0..4 {
                    t[ch] += wt[k] as f32 * q[ch];
                }
            }
            t
        } else {
            ctx.texel(j)
        };
        for c in 0..3 {
            let l = ctx.lengths[c];
            if d < l {
                let u = d * ctx.inv_lengths[c];
                let q = 1.0 - u * u;
                let k = (q * q) as f32;
                self.acc[c] += k * t[c];
                // The weighted alpha is only read back for the Image
                // texture; for the noise textures it is never used, so skip
                // the accumulation there.
                if ctx.texture == Texture::Image {
                    self.acc_a[c] += k * t[3];
                }
                self.wsum[c] += k;
                self.w2sum[c] += k * k;
            }
        }
    }

    /// Advances the convolution by one streamline sample. Returns `true`
    /// once both traces are exhausted (immediately when there is no field).
    fn step(&mut self, ctx: &ConvCtx) -> bool {
        if self.done {
            return true;
        }
        if !self.on_bwd {
            match self.fwd.as_mut() {
                Some(tr) => match tr.next_sample() {
                    Some((d, sx, sy, j)) => {
                        self.add(ctx, d, sx, sy, j);
                        return false;
                    }
                    None => self.on_bwd = true,
                },
                None => {
                    self.done = true;
                    return true;
                }
            }
        }
        match self.bwd.as_mut() {
            Some(tr) => match tr.next_sample() {
                Some((d, sx, sy, j)) => {
                    self.add(ctx, d, sx, sy, j);
                    false
                }
                None => {
                    self.done = true;
                    true
                }
            },
            None => {
                self.done = true;
                true
            }
        }
    }

    /// The finished output pixel.
    fn finish(&self, ctx: &ConvCtx) -> [f32; 4] {
        let input_rgb = |c: usize| finite_or_zero(self.p[c]);
        let effect: [f32; 3] = std::array::from_fn(|c| match ctx.texture {
            // A channel with length 0 keeps the input exactly.
            Texture::Image if ctx.lengths[c] == 0.0 => input_rgb(c),
            Texture::Image => {
                let (v, a) = (self.acc[c], self.acc_a[c]);
                if a > TRANSPARENT_EPSILON {
                    v / a
                } else {
                    0.0
                }
            }
            Texture::Noise | Texture::NoiseOnImage => {
                let v = rescale(
                    self.acc[c] as f64 / self.wsum[c] as f64,
                    self.wsum[c] as f64,
                    self.w2sum[c] as f64,
                    ctx.cell_max,
                    ctx.contrast,
                ) as f32;
                if ctx.texture == Texture::Noise {
                    v
                } else {
                    overlay(input_rgb(c), v)
                }
            }
        });
        let blend = |c: usize| {
            let e = finite_or_zero(effect[c]);
            if ctx.mix >= 1.0 {
                e
            } else {
                let a = input_rgb(c);
                finite_or_zero(a + ctx.mix * (e - a))
            }
        };
        [blend(0), blend(1), blend(2), self.alpha]
    }
}

pub fn render(settings: Settings, input: &Image) -> Image {
    render_region_at(
        settings,
        input,
        Region::full(input.width, input.height),
        (0, 0),
    )
}

/// Renders only `region` of the input (the output is `region`-sized). The
/// input's top-left pixel is at `origin` in layer coordinates (rendered
/// pixels), which anchors the noise to the layer: with enough margin
/// (`Settings::margin`) the result equals the same pixels of a full render.
pub fn render_region_at(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
) -> Image {
    let workers = workers_for(
        input.pixels.len().saturating_mul(16),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, region, origin, workers)
}

pub fn render_with_workers(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
    workers: usize,
) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let region = region.clipped(w, h);
    let (rw, rh) = (region.width, region.height);
    if region.is_empty() || !s.active() {
        let mut out = input.crop(region);
        for p in &mut out.pixels {
            *p = p.map(finite_or_zero);
        }
        return out;
    }
    let ds = (s.downsample.x, s.downsample.y);
    let lengths: [f64; 3] = std::array::from_fn(|c| s.length(c));
    let reach = s.max_length();
    let cell = (s.grain as f64 * ds.0, s.grain as f64 * ds.1);
    let contrast = s.contrast as f64;
    let mix = s.mix;

    // The texture under each input pixel (see `ConvCtx`).
    let (mut image, mut noise_plane) = (Vec::new(), Vec::new());
    if s.texture.uses_noise() {
        let cells = |n: usize, origin: i32, cell: f64| -> Vec<i64> {
            (0..n as i64)
                .map(|v| cell_of(v + origin as i64, cell))
                .collect()
        };
        let (cx, cy) = (cells(w, origin.0, cell.0), cells(h, origin.1, cell.1));
        noise_plane = bordered(w, h, workers, |x, y| cell_noise(s.seed, cx[x], cy[y]));
    } else {
        image = bordered(w, h, workers, |x, y| {
            let p = input.pixels[y * w + x];
            let a = finite_or_zero(p[3]).max(0.0);
            [
                finite_or_zero(p[0]) * a,
                finite_or_zero(p[1]) * a,
                finite_or_zero(p[2]) * a,
                a,
            ]
        });
    }
    let field = (reach > 0.0).then(|| {
        TangentField::from_image(w, h, s.tensor_radius(), workers, |i| -> [f64; 3] {
            let p = input.pixels[i];
            let a = finite_or_zero(p[3]).max(0.0) as f64;
            std::array::from_fn(|c| finite_or_zero(p[c]) as f64 * a)
        })
    });
    let field = field.as_ref();

    let ctx = ConvCtx {
        image: &image,
        noise: &noise_plane,
        w,
        h,
        lengths,
        inv_lengths: std::array::from_fn(|c| {
            if lengths[c] > 0.0 {
                1.0 / lengths[c]
            } else {
                0.0
            }
        }),
        texture: s.texture,
        cell_max: cell.0.max(cell.1),
        contrast,
        mix,
    };
    Image::new(
        rw,
        rh,
        convolve(&ctx, field, input, region, reach, ds, workers, true),
    )
}

/// The output pixels of `region`. Without `simd`, or without AVX2, one pixel
/// after the other: the same bits.
#[allow(clippy::too_many_arguments)]
fn convolve(
    ctx: &ConvCtx,
    field: Option<&TangentField>,
    input: &Image,
    region: Region,
    reach: f64,
    ds: (f64, f64),
    workers: usize,
    simd: bool,
) -> Vec<[f32; 4]> {
    let (w, rw, rh) = (ctx.w, region.width, region.height);
    #[cfg(target_arch = "x86_64")]
    if simd && std::is_x86_feature_detected!("avx2") {
        // Interior pixels need steps of 0.5 within a few ulp.
        let weights = (ds == (1.0, 1.0) && field.is_none_or(|f| f.is_unit()))
            .then(|| walk::Weights::new(ctx, reach))
            .flatten();
        // SAFETY: `render` writes every pixel of its row.
        return unsafe {
            new_rows(rw * rh, rw, 4, workers, |first_row, rows| {
                for (r, out) in rows.chunks_exact_mut(rw).enumerate() {
                    let y = region.y + first_row + r;
                    let row = walk::Row {
                        ctx,
                        field,
                        weights: weights.as_ref(),
                        reach,
                        ds,
                        step_lo: STEP * (1.0 / ds.0.abs()).min(1.0 / ds.1.abs()) * (1.0 - 1e-9),
                        y,
                    };
                    row.render(region.x, &input.pixels[y * w + region.x..][..rw], out);
                }
            })
        };
    }
    let _ = simd;

    // SAFETY: every pixel is written.
    unsafe {
        new_rows(rw * rh, rw, 4, workers, |first_row, rows| {
            for (r, out) in rows.chunks_exact_mut(rw).enumerate() {
                let y = region.y + first_row + r;
                for (ox, o) in out.iter_mut().enumerate() {
                    let x = region.x + ox;
                    let i = y * w + x;
                    let p = input.pixels[i];
                    let alpha = finite_or_zero(p[3]);
                    *o = if alpha > TRANSPARENT_EPSILON {
                        let mut conv = Conv::new(p, alpha, ctx.texel(i), field, x, y, reach, ds);
                        while !conv.step(ctx) {}
                        conv.finish(ctx)
                    } else {
                        [0.0, 0.0, 0.0, alpha]
                    };
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(texture: Texture, lengths: [f32; 3]) -> Settings {
        Settings {
            texture,
            lengths,
            ..Settings::default()
        }
    }

    fn hash(i: usize, salt: u32) -> f32 {
        let mut v = (i as u32).wrapping_mul(0x9E37_79B9) ^ salt.wrapping_mul(0x85EB_CA6B);
        v ^= v >> 16;
        v = v.wrapping_mul(0x7FEB_352D);
        v ^= v >> 15;
        (v >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Smooth swirls with some noise and partly transparent pixels.
    fn picture(w: usize, h: usize) -> Image {
        let pixels = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let r = ((x - w as f32 * 0.4).powi(2) + (y - h as f32 * 0.6).powi(2)).sqrt();
                let ring = if (r as usize / 5).is_multiple_of(2) {
                    0.9
                } else {
                    0.2
                };
                [
                    ring,
                    0.5 * ring + 0.3 * hash(i, 1),
                    (x / w as f32) * 0.8 + 0.1 * hash(i, 2),
                    if hash(i, 3) < 0.1 { 0.0 } else { 1.0 },
                ]
            })
            .collect();
        Image::new(w, h, pixels)
    }

    #[test]
    fn vectors_give_the_bits_of_single_pixels() {
        let bits = |v: Vec<[f32; 4]>| -> Vec<[u32; 4]> {
            v.into_iter().map(|p| p.map(f32::to_bits)).collect()
        };
        for (w, h) in [(1, 1), (7, 5), (3, 60), (90, 71)] {
            let input = picture(w, h);
            let region = Region::full(w, h);
            let value = |i: usize| -> [f64; 3] {
                let p = input.pixels[i];
                std::array::from_fn(|c| p[c] as f64 * p[3] as f64)
            };
            let field = TangentField::from_image(w, h, 1, 1, value);
            let image: Vec<[f32; 4]> = bordered(w, h, 1, |x, y| {
                let p = input.pixels[y * w + x];
                [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]]
            });
            let grain = bordered(w, h, 1, |x, y| hash(y * w + x, 9));
            for texture in [Texture::Noise, Texture::Image, Texture::NoiseOnImage] {
                // A channel without samples, one that ends exactly on a
                // sample, and a fraction.
                for lengths in [[0.4, 7.0, 12.5], [20.0, 3.0, 0.0], [0.5, 1.0, 1e-3]] {
                    for ds in [(1.0, 1.0), (0.5, 0.25)] {
                        for mix in [1.0, 0.3] {
                            let noise = texture.uses_noise();
                            let ctx = ConvCtx {
                                image: if noise { &[] } else { &image },
                                noise: if noise { &grain } else { &[] },
                                w,
                                h,
                                lengths,
                                inv_lengths: lengths.map(|l| if l > 0.0 { 1.0 / l } else { 0.0 }),
                                texture,
                                cell_max: 1.5,
                                contrast: 1.2,
                                mix,
                            };
                            let reach = lengths.iter().fold(0.0, |a: f64, l| a.max(*l));
                            let run = |simd| {
                                let f = Some(&field);
                                bits(convolve(&ctx, f, &input, region, reach, ds, 2, simd))
                            };
                            assert!(run(true) == run(false), "{w}x{h} {texture:?} {lengths:?}");
                        }
                    }
                }
            }
        }
    }

    /// The image varies only with y: horizontal tangents everywhere.
    fn horizontal_stripes(w: usize, h: usize) -> Image {
        let pixels = (0..w * h)
            .map(|i| {
                let v = if (i / w / 4).is_multiple_of(2) {
                    0.8
                } else {
                    0.3
                };
                [v, v, v, 1.0]
            })
            .collect();
        Image::new(w, h, pixels)
    }

    fn vertical_stripes(w: usize, h: usize) -> Image {
        let pixels = (0..w * h)
            .map(|i| {
                let v = if (i % w / 4).is_multiple_of(2) {
                    0.8
                } else {
                    0.3
                };
                [v, v, v, 1.0]
            })
            .collect();
        Image::new(w, h, pixels)
    }

    fn bits(img: &Image) -> Vec<u32> {
        img.pixels.iter().flatten().map(|v| v.to_bits()).collect()
    }

    /// Mean absolute difference of channel `c` between neighbours `(dx, dy)`
    /// away, inside a border of `b` pixels.
    fn roughness(img: &Image, c: usize, dx: usize, dy: usize, b: usize) -> f64 {
        let (w, h) = (img.width, img.height);
        let (mut sum, mut n) = (0.0, 0.0);
        for y in b..h - b - dy {
            for x in b..w - b - dx {
                let a = img.pixels[y * w + x][c] as f64;
                let z = img.pixels[(y + dy) * w + x + dx][c] as f64;
                sum += (a - z).abs();
                n += 1.0;
            }
        }
        sum / n
    }

    #[test]
    fn defaults() {
        let s = Settings::default();
        assert_eq!(s.lengths, [6.0, 12.0, 20.0]);
        assert_eq!(s.texture, Texture::NoiseOnImage);
        assert_eq!(s.contrast, 1.0);
        assert_eq!(s.max_length(), 20.0);
        // 20 px reach + 2 + tensor (1 + 2 * 2)
        assert_eq!(s.margin(), (27, 27));
        let half = Settings {
            downsample: Downsample::uniform(0.5),
            ..s
        };
        assert_eq!(half.margin(), (15, 15));
        assert_eq!(Texture::from_popup(1), Texture::Noise);
        assert_eq!(Texture::from_popup(2), Texture::Image);
        assert_eq!(Texture::from_popup(99), Texture::NoiseOnImage);
    }

    #[test]
    fn identity_cases() {
        let input = picture(40, 30);
        let clean = |img: &Image| {
            let mut v = img.clone();
            for p in &mut v.pixels {
                *p = p.map(finite_or_zero);
            }
            v
        };
        for s in [
            with(Texture::Image, [0.0; 3]),
            Settings {
                mix: 0.0,
                ..Settings::default()
            },
            Settings {
                scale: 0.0,
                texture: Texture::Image,
                ..Settings::default()
            },
        ] {
            assert_eq!(s.margin(), (0, 0));
            assert_eq!(bits(&render(s, &input)), bits(&clean(&input)), "{s:?}");
        }
    }

    #[test]
    fn noise_with_length_zero_is_the_raw_noise() {
        let input = picture(32, 24);
        let s = Settings {
            texture: Texture::Noise,
            lengths: [0.0; 3],
            grain: 2.0,
            contrast: 1.0,
            ..Settings::default()
        };
        let out = render(s, &input);
        for (i, (o, p)) in out.pixels.iter().zip(&input.pixels).enumerate() {
            if p[3] == 0.0 {
                assert_eq!(*o, [0.0; 4]);
                continue;
            }
            let n = noise(0, (i % 32) as i64, (i / 32) as i64, (2.0, 2.0));
            assert_eq!(*o, [n, n, n, 1.0]);
            assert!((0.0..1.0).contains(&n));
        }
        // 2 px cells: pixels (0, 0) and (1, 1) share a value.
        assert_eq!(noise(0, 0, 0, (2.0, 2.0)), noise(0, 1, 1, (2.0, 2.0)));
    }

    /// Brute force for horizontal tangents: samples at `x + 0.5 +- k / 2`.
    fn reference_row(s: Settings, img: &Image, x: usize, y: usize, c: usize) -> f32 {
        let w = img.width;
        let l = s.length(c);
        let n = |x: usize| noise(s.seed, x as i64, y as i64, (s.grain as f64, s.grain as f64));
        let (mut acc, mut wsum, mut w2) = (n(x) as f64, 1.0f64, 1.0f64);
        for sign in [1.0f64, -1.0] {
            let mut k = 1;
            loop {
                let d = k as f64 * 0.5;
                if !(d < s.max_length()) {
                    break;
                }
                let px = x as f64 + 0.5 + sign * d;
                if px < 0.0 || px >= w as f64 {
                    break;
                }
                if d < l {
                    let q = 1.0 - (d / l) * (d / l);
                    acc += q * q * n(px as usize) as f64;
                    wsum += q * q;
                    w2 += q * q * q * q;
                }
                k += 1;
            }
        }
        rescale(acc / wsum, wsum, w2, s.grain as f64, s.contrast as f64) as f32
    }

    #[test]
    fn matches_a_brute_force_reference_on_a_straight_field() {
        let img = horizontal_stripes(48, 16);
        let s = Settings {
            texture: Texture::Noise,
            lengths: [3.0, 7.5, 13.0],
            contrast: 0.5,
            seed: 7,
            ..Settings::default()
        };
        let out = render(s, &img);
        for y in 0..16 {
            for x in 0..48 {
                for c in 0..3 {
                    let r = reference_row(s, &img, x, y, c);
                    let o = out.pixels[y * 48 + x][c];
                    assert!((o - r).abs() < 1e-6, "({x}, {y}) channel {c}: {o} vs {r}");
                }
            }
        }
    }

    #[test]
    fn streaks_follow_the_edges() {
        let s = with(Texture::Noise, [10.0; 3]);
        let v = render(s, &vertical_stripes(64, 64));
        let (along, across) = (roughness(&v, 0, 0, 1, 12), roughness(&v, 0, 1, 0, 12));
        assert!(
            along * 3.0 < across,
            "vertical: along {along}, across {across}"
        );
        let hz = render(s, &horizontal_stripes(64, 64));
        let (along, across) = (roughness(&hz, 0, 1, 0, 12), roughness(&hz, 0, 0, 1, 12));
        assert!(
            along * 3.0 < across,
            "horizontal: along {along}, across {across}"
        );
    }

    #[test]
    fn longer_channels_smear_more_and_colour_the_streaks() {
        let s = with(Texture::Noise, [2.0, 8.0, 24.0]);
        let out = render(s, &vertical_stripes(64, 64));
        let r: Vec<f64> = (0..3).map(|c| roughness(&out, c, 0, 1, 26)).collect();
        assert!(r[0] > r[1] && r[1] > r[2], "roughness along the flow {r:?}");
        let coloured = out
            .pixels
            .iter()
            .filter(|p| (p[0] - p[2]).abs() > 0.05)
            .count();
        assert!(
            coloured > out.pixels.len() / 4,
            "{coloured} coloured pixels"
        );
    }

    #[test]
    fn channels_are_independent() {
        let input = picture(48, 40);
        for texture in [Texture::Noise, Texture::Image, Texture::NoiseOnImage] {
            let mixed = render(with(texture, [3.0, 9.0, 17.5]), &input);
            for (c, l) in [3.0, 9.0, 17.5].into_iter().enumerate() {
                let alone = render(with(texture, [l; 3]), &input);
                for (a, b) in mixed.pixels.iter().zip(&alone.pixels) {
                    assert_eq!(a[c].to_bits(), b[c].to_bits(), "{texture:?} channel {c}");
                }
            }
        }
    }

    #[test]
    fn image_smear_keeps_flat_colour_and_does_not_bleed_transparency() {
        // Opaque white left half, transparent red right half.
        let (w, h) = (40, 20);
        let pixels = (0..w * h)
            .map(|i| {
                if i % w < w / 2 {
                    [1.0, 1.0, 1.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0, 0.0]
                }
            })
            .collect();
        let out = render(with(Texture::Image, [15.0; 3]), &Image::new(w, h, pixels));
        for (i, p) in out.pixels.iter().enumerate() {
            if i % w < w / 2 {
                for c in 0..3 {
                    assert!((p[c] - 1.0).abs() < 1e-6, "pixel {i}: {p:?}");
                }
                assert_eq!(p[3], 1.0);
            } else {
                assert_eq!(*p, [0.0; 4]);
            }
        }
    }

    #[test]
    fn overlay_blend() {
        for base in [0.0f32, 0.2, 0.5, 0.8, 1.0] {
            assert_eq!(overlay(base, 0.5), base);
            for top in [0.0f32, 0.3, 1.0] {
                assert!((0.0..=1.0).contains(&overlay(base, top)));
            }
        }
        assert!((overlay(0.4999, 0.9) - overlay(0.5, 0.9)).abs() < 1e-3);
        assert_eq!(overlay(1.0, 0.0), 1.0);
        assert_eq!(overlay(0.0, 1.0), 0.0);
    }

    #[test]
    fn noise_on_image_modulates_the_picture() {
        let input = picture(48, 40);
        let s = Settings::default();
        let noise_only = render(
            Settings {
                texture: Texture::Noise,
                ..s
            },
            &input,
        );
        let out = render(s, &input);
        for ((o, n), p) in out.pixels.iter().zip(&noise_only.pixels).zip(&input.pixels) {
            for c in 0..3 {
                let expect = if p[3] > 0.0 { overlay(p[c], n[c]) } else { 0.0 };
                assert_eq!(o[c].to_bits(), expect.to_bits());
            }
            assert_eq!(o[3], p[3]);
        }
        // Half mix lies half way.
        let half = render(Settings { mix: 0.5, ..s }, &input);
        for ((hm, o), p) in half.pixels.iter().zip(&out.pixels).zip(&input.pixels) {
            if p[3] > 0.0 {
                for c in 0..3 {
                    assert!((hm[c] - 0.5 * (o[c] + p[c])).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn partial_render_with_origin_equals_the_full_render() {
        let input = picture(96, 72);
        for texture in [Texture::Noise, Texture::Image, Texture::NoiseOnImage] {
            let s = Settings {
                texture,
                lengths: [4.0, 9.0, 14.5],
                grain: 1.5,
                seed: 42,
                ..Settings::default()
            };
            let full = render(s, &input);
            let (mx, my) = s.margin();
            for (rx, ry, rw, rh) in [(30, 25, 20, 15), (0, 0, 17, 13), (70, 50, 26, 22)] {
                // The host hands over the region grown by the margin, clipped
                // to the layer, with its layer position.
                let x0 = (rx as i32 - mx).max(0) as usize;
                let y0 = (ry as i32 - my).max(0) as usize;
                let x1 = (rx + rw + mx as usize).min(96);
                let y1 = (ry + rh + my as usize).min(72);
                let crop = input.crop(Region {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: y1 - y0,
                });
                let region = Region {
                    x: rx - x0,
                    y: ry - y0,
                    width: rw,
                    height: rh,
                };
                let part = render_region_at(s, &crop, region, (x0 as i32, y0 as i32));
                let expect = full.crop(Region {
                    x: rx,
                    y: ry,
                    width: rw,
                    height: rh,
                });
                assert_eq!(bits(&part), bits(&expect), "{texture:?} at ({rx}, {ry})");
            }
        }
    }

    #[test]
    fn half_resolution_matches_full_resolution_with_doubled_sizes() {
        let input = picture(64, 48);
        for texture in [Texture::Noise, Texture::Image] {
            let full = Settings {
                texture,
                lengths: [3.0, 6.5, 11.0],
                grain: 1.0,
                smoothing: 2.0,
                ..Settings::default()
            };
            let half = Settings {
                lengths: [6.0, 13.0, 22.0],
                grain: 2.0,
                smoothing: 4.0,
                downsample: Downsample::uniform(0.5),
                ..full
            };
            assert_eq!(
                bits(&render(full, &input)),
                bits(&render(half, &input)),
                "{texture:?}"
            );
        }
    }

    #[test]
    fn worker_count_does_not_change_the_result() {
        let input = picture(80, 61);
        let region = Region::full(80, 61);
        for texture in [Texture::Noise, Texture::Image, Texture::NoiseOnImage] {
            let s = with(texture, [5.0, 10.0, 20.0]);
            let one = render_with_workers(s, &input, region, (3, -7), 1);
            for workers in [2, 3, 8] {
                let many = render_with_workers(s, &input, region, (3, -7), workers);
                assert_eq!(bits(&one), bits(&many), "{texture:?}, {workers} workers");
            }
        }
    }

    #[test]
    fn seed_changes_the_noise_only() {
        let input = picture(32, 32);
        let a = render(Settings::default(), &input);
        let b = render(
            Settings {
                seed: 1,
                ..Settings::default()
            },
            &input,
        );
        assert_ne!(bits(&a), bits(&b));
        assert_eq!(bits(&a), bits(&render(Settings::default(), &input)));
        let image = with(Texture::Image, [6.0; 3]);
        assert_eq!(
            bits(&render(image, &input)),
            bits(&render(Settings { seed: 5, ..image }, &input))
        );
    }

    #[test]
    fn hdr_nan_and_wild_settings_stay_finite() {
        let mut input = picture(24, 24);
        input.pixels[5] = [f32::NAN, 3.0, -2.0, 1.0];
        input.pixels[30] = [f32::INFINITY, 0.5, 0.5, f32::NAN];
        input.pixels[60] = [40.0, 0.5, 0.5, 1.0];
        for texture in [Texture::Noise, Texture::Image, Texture::NoiseOnImage] {
            let s = Settings {
                texture,
                lengths: [f32::NAN, 1e9, -3.0],
                scale: f32::INFINITY,
                grain: 0.0,
                contrast: f32::NAN,
                smoothing: -1.0,
                seed: i32::MIN,
                mix: 2.0,
                downsample: Downsample {
                    x: 0.0,
                    y: f64::NAN,
                },
            };
            let out = render(s, &input);
            assert!(
                out.pixels.iter().flatten().all(|v| v.is_finite()),
                "{texture:?}"
            );
        }
    }
}
