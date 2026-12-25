//! Color Kuwahara: a Kuwahara filter whose window size depends on the colour
//! of each pixel. Host independent: everything here works on straight,
//! normalized RGBA so it can be unit tested and previewed without After Effects.
//!
//! How a pixel is filtered:
//! 1. Size: the pixel's hue picks a size between the six hue sizes (red,
//!    yellow, green, cyan, blue, magenta; linear between neighbouring hues).
//!    Low-saturation pixels move towards the neutral (gray) size: full hue
//!    size at chroma >= Color Threshold. The size map is then box-smoothed
//!    (Size Smoothing) so colour noise does not make the size jump.
//! 2. Kuwahara: the four (n+1) x (n+1) quadrants that share the pixel are
//!    compared. Each quadrant's mean colour is weighted by
//!    ((v_min + eps) / (v + eps))^k, v being the quadrant's variance of luma
//!    plus alpha, k = Sharpness. k = 0 averages the quadrants, a large k picks
//!    the flattest one (classic Kuwahara). Fractional sizes interpolate between
//!    the two neighbouring integer sizes, so sizes animate smoothly.
//! 3. Quadrants are clipped to the layer (no padding colour is invented).
//!
//! Window: Square is the above. Circle and Anisotropic use eight overlapping
//! sectors of a disc, or of an ellipse along the local edge
//! (`ae_kuwahara::sector`), with the same weighting; their windows change
//! continuously with the size (no interpolation needed). Circle kernels are
//! cached per radius rounded to 1/16 px (1/4 px beyond 16 px); ellipses are
//! built per pixel from the pixel's size and edge direction.
//!
//! Sizes and the smoothing radius are in full-resolution pixels: they are
//! multiplied by the host's downsampling, so the look does not change with the
//! preview resolution. A render can be limited to a region of a larger input
//! (`render_region`); with the margin from `Settings::margin` it equals the
//! same pixels of a full render.
//!
//! Alpha contract (docs/alpha-contract.md): straight in and out; the means are
//! taken in premultiplied space and un-premultiplied once, so transparent
//! pixels' hidden colour never leaks in.
//!
//! Every box sum comes from summed-area tables (f64), so a pixel costs the
//! same for any size. Only +, -, *, / and sqrt-free integer powers are used:
//! the result is bit-identical on every platform (no libm calls), which keeps
//! the native preview and the .aex identical, and for every worker count.

// `!(x > y)` is deliberate (NaN goes to the safe branch); channel loops index
// several arrays at once.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

use ae_kuwahara::fitted::Fitted;
#[cfg(test)]
use ae_kuwahara::kuwahara::EPS;
use ae_kuwahara::kuwahara::{interpolate_size2, quadrants, Sat};
use ae_kuwahara::pixels::{Bytes, Sink, Source};
use ae_kuwahara::rounds::{self, Rounds};
pub use ae_kuwahara::sector::Window;
use ae_kuwahara::sector::{
    orientations, sector_kuwahara, tensor_radius, window_margin, CircleKernels, Shape,
};
use ae_kuwahara::squares::{self, Pieces, Smooth, Squares};
use ae_kuwahara::tensor::{whole, Field};
use ae_kuwahara::varied::Varied;
use ae_plugin_kit::alpha::unpremultiply;
pub use ae_plugin_kit::geometry::{Downsample, Region};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, for_each_row_range, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::pixels::Rgba;
use ae_plugin_kit::simd::with_avx2;

/// Largest window size (pixels from the centre to the quadrant edge).
pub const MAX_SIZE: f32 = 200.0;
pub const MAX_SMOOTHING: f32 = 32.0;
pub const MAX_SHARPNESS: u32 = 16;
/// Hue sizes, in this order. Never reorder: parameters are stored by index.
pub const HUES: [&str; 6] = ["Red", "Yellow", "Green", "Cyan", "Blue", "Magenta"];

/// Popup values are 1-based. Append only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum View {
    Result = 1,
    SizeMap = 2,
}

impl View {
    pub const LABELS: [&'static str; 2] = ["Result", "Size Map"];
    pub const DEFAULT: View = View::Result;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::SizeMap,
            _ => Self::Result,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Multiplier applied to every size (1 = 100 %).
    pub scale: f32,
    /// Sizes in pixels for red, yellow, green, cyan, blue, magenta.
    pub hue_sizes: [f32; 6],
    /// Size for pixels without colour (gray, black, white, transparent).
    pub gray_size: f32,
    /// Chroma (max - min of RGB, 0..1) from which the hue size applies fully.
    pub threshold: f32,
    /// Box radius (pixels) used to smooth the size map.
    pub smoothing: f32,
    /// Exponent k of the quadrant weights.
    pub sharpness: u32,
    pub view: View,
    pub window: Window,
    /// The host's downsampling (not a parameter).
    pub downsample: Downsample,
    /// Shape of the window, -1 to 1: 0 as wide as high, above 0 wide,
    /// below 0 tall. The size is that of the longer side.
    pub aspect: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults.
    fn default() -> Self {
        Self {
            scale: 1.0,
            hue_sizes: [6.0; 6],
            gray_size: 6.0,
            threshold: 0.15,
            smoothing: 2.0,
            sharpness: 4,
            view: View::DEFAULT,
            window: Window::DEFAULT,
            downsample: Downsample::default(),
            aspect: 0.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values (the host already clamps; this keeps
    /// `render` total for any input).
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        Self {
            scale: sanitize(self.scale, 0.0, 10.0, d.scale),
            hue_sizes: std::array::from_fn(|i| sanitize(self.hue_sizes[i], 0.0, MAX_SIZE, 0.0)),
            gray_size: sanitize(self.gray_size, 0.0, MAX_SIZE, 0.0),
            threshold: sanitize(self.threshold, 0.0, 1.0, d.threshold),
            smoothing: sanitize(self.smoothing, 0.0, MAX_SMOOTHING, 0.0),
            sharpness: self.sharpness.min(MAX_SHARPNESS),
            view: self.view,
            window: self.window,
            downsample: self.downsample.sanitized(),
            aspect: sanitize(self.aspect, -1.0, 1.0, 0.0),
        }
    }

    /// The largest size (full-resolution pixels) these settings can give.
    pub fn max_size(&self) -> f32 {
        let s = self.sanitized();
        let m = s.hue_sizes.iter().fold(s.gray_size, |m, &v| m.max(v));
        (m * s.scale).min(MAX_SIZE)
    }

    /// Size-map smoothing radius in rendered pixels (x, y).
    pub fn smoothing_radius(&self) -> (isize, isize) {
        let s = self.sanitized();
        let r = |ds: f64| (s.smoothing as f64 * ds).round() as isize;
        (r(s.downsample.x), r(s.downsample.y))
    }

    /// Size of the window along x and y relative to its nominal size:
    /// the layer's downsampling and [`Settings::aspect`].
    pub fn stretch(&self) -> (f64, f64) {
        // never quite flat, so that the window always has a direction
        let side = |a: f32| (1.0 - a.max(0.0) as f64).max(1e-3);
        (
            self.downsample.x * side(-self.aspect),
            self.downsample.y * side(self.aspect),
        )
    }

    /// Input margin (rendered pixels, x and y) a partial render needs so its
    /// windows and the size smoothing are not cut off.
    pub fn margin(&self) -> (i32, i32) {
        let s = self.sanitized();
        let max = s.max_size() as f64;
        let (rx, ry) = s.smoothing_radius();
        let (wx, wy) = window_margin(s.window, max, s.stretch());
        (wx.max(rx as i32), wy.max(ry as i32))
    }
}

/// Window size (pixels) for one straight pixel, before smoothing
/// (`lanes::Sizes` computes rows of them).
#[allow(dead_code)]
pub fn size_for(settings: &Settings, p: Rgba) -> f32 {
    let s = settings;
    let size = if !(p[3] > 1.0 / 65536.0) {
        s.gray_size
    } else {
        let c = |v: f32| finite_or_zero(v).clamp(0.0, 1.0);
        let (r, g, b) = (c(p[0]), c(p[1]), c(p[2]));
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let chroma = max - min;
        if chroma <= 0.0 {
            s.gray_size
        } else {
            // Hue in sectors, 0 = red, 1 = yellow, ... 5 = magenta, in [0, 6).
            let h = if max == r {
                let h = (g - b) / chroma;
                if h < 0.0 {
                    h + 6.0
                } else {
                    h
                }
            } else if max == g {
                (b - r) / chroma + 2.0
            } else {
                (r - g) / chroma + 4.0
            };
            let h = if h >= 6.0 { 0.0 } else { h };
            let k = h as usize; // floor, h >= 0
            let f = h - k as f32;
            let hue_size = s.hue_sizes[k] * (1.0 - f) + s.hue_sizes[(k + 1) % 6] * f;
            let w = if s.threshold <= 0.0 {
                1.0
            } else {
                (chroma / s.threshold).min(1.0)
            };
            s.gray_size + (hue_size - s.gray_size) * w
        }
    };
    (size * s.scale).clamp(0.0, MAX_SIZE)
}

/// Premultiplied R, G, B, A, luma Y and Y^2 + A^2 of one straight pixel.
pub(crate) fn channels(p: Rgba) -> [f64; 6] {
    let a = finite_or_zero(p[3]).max(0.0) as f64;
    let r = finite_or_zero(p[0]) as f64 * a;
    let g = finite_or_zero(p[1]) as f64 * a;
    let b = finite_or_zero(p[2]) as f64 * a;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    [r, g, b, a, y, y * y + a * a]
}

/// Premultiplied Kuwahara result with quadrants `nx` x `ny` beyond the pixel
/// (not both 0). Variance of a quadrant: luma variance plus alpha variance.
fn kuwahara_at(sat: &Sat<6>, x: usize, y: usize, nx: usize, ny: usize, sharpness: u32) -> [f64; 4] {
    let m = quadrants(
        x,
        y,
        nx,
        ny,
        sharpness,
        |a, b, c, d| sat.sum(a, b, c, d),
        |m| m[5] - m[4] * m[4] - m[3] * m[3],
    );
    [m[0], m[1], m[2], m[3]]
}

pub(crate) fn workers(input: &Image) -> usize {
    workers_for(
        input.pixels.len().saturating_mul(16),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    )
}

#[allow(dead_code)]
pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

/// Renders only `region` of the input (the output is `region`-sized).
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render_with_workers(settings, input, region, workers(input))
}

/// The size map of the whole image (full-resolution pixels per pixel).
#[cfg(test)]
pub fn size_map(settings: &Settings, input: &Image) -> Vec<f32> {
    let s = settings.sanitized();
    let region = Region::full(input.width, input.height);
    size_map_region(&s, input, region, workers(input))
}

/// The size map of `region`: per-pixel sizes, box-smoothed (clipped to the
/// input), row-major over the region.
pub(crate) fn size_map_region(
    s: &Settings,
    input: &Image,
    region: Region,
    workers: usize,
) -> Vec<f32> {
    sizes(s, Source::Image(input), region, workers)
}

/// [`size_map_region`] of any input.
fn sizes(s: &Settings, source: Source, region: Region, workers: usize) -> Vec<f32> {
    let (w, h) = source.size();
    let rows = lanes::Sizes(source, s);
    let area = [region.x, region.y, region.width, region.height];
    let (rx, ry) = s.smoothing_radius();
    // SAFETY: both ways write every element.
    unsafe {
        whole(region.width * region.height, |out| {
            let out = Pieces::new(out, area);
            if rx == 0 && ry == 0 {
                for_each_row_range(region.height, workers, |ys| {
                    for y in ys {
                        // SAFETY: every row is another part of the region.
                        let out = out.piece(region.y + y, region.x, region.width);
                        rows.of_row(region.y + y, region.x, out);
                    }
                });
                return;
            }
            Smooth {
                width: w,
                height: h,
                region: area,
                rows: &rows,
                radius: (rx as usize, ry as usize),
                workers,
            }
            .run(|y, x, n, means, _| {
                // SAFETY: every piece is another part of the region.
                for (o, m) in out.piece(y, x, n).iter_mut().zip(means) {
                    *o = *m as f32;
                }
            });
        })
    }
}

#[path = "effect_lanes.rs"]
mod lanes;

pub fn render_with_workers(
    settings: Settings,
    input: &Image,
    region: Region,
    workers: usize,
) -> Image {
    let region = region.clipped(input.width, input.height);
    let source = Source::Image(input);
    let Some(opaque) = source.survey(workers) else {
        return render_pixelwise(settings, input, region, workers);
    };
    let (w, h) = (region.width, region.height);
    // SAFETY: `render_rows` writes every pixel.
    let pixels = unsafe {
        whole(w * h, |out| {
            let out = Pieces::new(out, [region.x, region.y, w, h]);
            render_rows(settings, source, opaque, region, workers, &out);
        })
    };
    Image::new(w, h, pixels)
}

/// Renders BGRA8 rows, `stride` bytes apart, on all threads.
/// # Safety
/// `out` must be writable for `h` rows, and not overlap the input.
#[allow(dead_code)]
pub unsafe fn render_bgra8(
    settings: Settings,
    source: (&[u8], usize),
    (w, h): (usize, usize),
    opaque: bool,
    out: (*mut u8, usize),
) {
    let workers = workers_for(
        (w * h).saturating_mul(16),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    let source = Source::Bgra8(source.0, source.1, w, h);
    // SAFETY: the caller's.
    let out = unsafe { Bytes::new(out.0, out.1, w, h) };
    render_rows(settings, source, opaque, Region::full(w, h), workers, &out);
}

/// Writes the pixels of `region` (nothing if it is empty) to `out`. All input
/// values must be finite and far below the f32 limit ([`Source::survey`]);
/// `opaque`: alpha is 1 everywhere.
fn render_rows(
    settings: Settings,
    source: Source,
    opaque: bool,
    region: Region,
    workers: usize,
    out: &impl Sink,
) {
    let s = settings.sanitized();
    if region.is_empty() {
        return;
    }
    let (w, h) = source.size();
    let area = [region.x, region.y, region.width, region.height];
    let ds = s.stretch();
    let sizes = sizes(&s, source, region, workers);
    let compose = lanes::Composer {
        source,
        opaque,
        out,
    };
    if s.view == View::SizeMap {
        // White = the largest size the settings can give.
        let white = s.max_size();
        for_each_row_range(region.height, workers, |ys| {
            for y in ys {
                let row = &sizes[y * region.width..][..region.width];
                compose.gray(region.y + y, region.x, row, white);
            }
        });
        return;
    }
    let size = sizes
        .iter()
        .all(|v| *v == sizes[0])
        .then_some(sizes[0] as f64);
    if size.is_some_and(|v| !(v > 0.0)) {
        for_each_row_range(region.height, workers, |ys| {
            for y in ys {
                compose.keep(region.y + y, region.x, region.width);
            }
        });
        return;
    }
    let square = s.window == Window::Square;
    // Round windows average values rounded to f32.
    let planes = lanes::Planes {
        source,
        opaque,
        round: !square,
    };
    let alpha = (!opaque).then_some(5);
    let emit = |y: usize, x: usize, n: usize, means: &[f64], stride: usize| {
        compose.row(y, x, n, means, stride);
    };
    if let (true, Some(size)) = (square, size) {
        Squares {
            width: w,
            height: h,
            region: area,
            rows: &planes,
            alpha,
            jobs: &[squares::Job {
                means: vec![0, 1, 2],
                value: 3,
                square: 4,
                size: (size * ds.0, size * ds.1),
            }],
            sharpness: s.sharpness,
            workers,
        }
        .run(emit);
        return;
    }
    if square {
        Varied {
            width: w,
            height: h,
            region: area,
            rows: &planes,
            sizes: &sizes,
            stretch: ds,
            sharpness: s.sharpness,
            workers,
        }
        .run(emit);
        return;
    }
    let largest = sizes.iter().fold(0.0f32, |m, v| m.max(*v));
    let reach = window_margin(s.window, largest as f64, ds);
    let reach = (reach.0 as usize, reach.1 as usize);
    if s.window == Window::Anisotropic {
        let orientations = Field {
            width: w,
            height: h,
            region: area,
            rows: &lanes::Colours(source, opaque),
            radius: tensor_radius(s.downsample.max()),
            workers,
        }
        .orientations();
        Fitted {
            width: w,
            height: h,
            region: area,
            rows: &planes,
            sizes: &sizes,
            orientations: &orientations,
            stretch: ds,
            reach,
            sharpness: s.sharpness,
            workers,
        }
        .run(emit);
        return;
    }
    let kernels = CircleKernels::new(s.max_size() as f64, ds);
    let first = size.map(|v| kernels.number(v));
    let bins = first.is_none().then(|| {
        let mut bins = vec![0u16; sizes.len()];
        for_each_row_chunk(&mut bins, region.width, workers, |row, bins| {
            for (b, v) in bins.iter_mut().zip(&sizes[row * region.width..]) {
                *b = kernels.number(*v as f64) as u16;
            }
        });
        bins
    });
    Rounds {
        width: w,
        height: h,
        region: area,
        rows: &planes,
        alpha,
        jobs: &[rounds::Job {
            means: vec![0, 1, 2],
            value: 3,
            square: 4,
            shape: &|bin| kernels.shape(first.unwrap_or(bin)),
        }],
        bins: bins.as_deref(),
        bin_count: if first.is_some() { 1 } else { kernels.count() },
        reach,
        sharpness: s.sharpness,
        workers,
    }
    .run(emit);
}

/// Pixel by pixel, for values so large that sums of their squares overflow
/// (`render_rows` would treat them differently) and as the tests' reference.
fn render_pixelwise(settings: Settings, input: &Image, region: Region, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let (rw, rh) = (region.width, region.height);
    if region.is_empty() {
        return Image::new(rw, rh, Vec::new());
    }
    let sizes = size_map_region(&s, input, region, workers);
    if s.view == View::SizeMap {
        // White = the largest size the settings can give.
        let white = s.max_size();
        let pixels = sizes
            .iter()
            .map(|&r| {
                let v = if white > 0.0 { r / white } else { 0.0 };
                [v, v, v, 1.0]
            })
            .collect();
        return Image::new(rw, rh, pixels);
    }
    if s.window != Window::Square {
        return render_sectors(&s, input, region, sizes, workers);
    }
    let sat = Sat::<6>::build_with_workers(w, h, workers, |i| channels(input.pixels[i]));
    let (dx, dy) = s.stretch();
    let mut out = vec![[0.0f32; 4]; rw * rh];
    let (sat, sizes) = (&sat, &sizes);
    for_each_row_chunk(&mut out, rw, workers, |first_row, chunk| {
        with_avx2(|| {
            for (r, row) in chunk.chunks_exact_mut(rw).enumerate() {
                let oy = first_row + r;
                let y = region.y + oy;
                for (ox, out) in row.iter_mut().enumerate() {
                    let x = region.x + ox;
                    let i = y * w + x;
                    let size = sizes[oy * rw + ox] as f64;
                    if !(size > 0.0) {
                        // Size 0: the pixel itself (non-finite channels become 0).
                        *out = input.pixels[i].map(finite_or_zero);
                        continue;
                    }
                    let premul = interpolate_size2(size * dx, size * dy, |nx, ny| {
                        if nx == 0 && ny == 0 {
                            let c = channels(input.pixels[i]);
                            [c[0], c[1], c[2], c[3]]
                        } else {
                            kuwahara_at(sat, x, y, nx, ny, s.sharpness)
                        }
                    });
                    *out = unpremultiply(premul.map(|v| v as f32));
                }
            }
        })
    });
    Image::new(rw, rh, out)
}

/// Circle / Anisotropic windows: eight sectors, one window per pixel.
fn render_sectors(
    s: &Settings,
    input: &Image,
    region: Region,
    sizes: Vec<f32>,
    workers: usize,
) -> Image {
    let (w, h) = (input.width, input.height);
    let (rw, rh) = (region.width, region.height);
    let ds = s.stretch();
    // Premultiplied R, G, B, A, luma in f32 (halves the memory traffic).
    let mut values = vec![[0.0f32; 5]; w * h];
    for_each_row_chunk(&mut values, w, workers, |first_row, chunk| {
        let start = first_row * w;
        for (j, v) in chunk.iter_mut().enumerate() {
            let c = channels(input.pixels[start + j]);
            *v = [
                c[0] as f32,
                c[1] as f32,
                c[2] as f32,
                c[3] as f32,
                c[4] as f32,
            ];
        }
    });
    let orient = (s.window == Window::Anisotropic).then(|| {
        orientations(
            w,
            h,
            (region.x, region.y, rw, rh),
            tensor_radius(s.downsample.max()),
            workers,
            |i| -> [f64; 3] {
                let c = channels(input.pixels[i]);
                [c[0], c[1], c[2]]
            },
        )
    });
    let circles = (s.window == Window::Circle).then(|| CircleKernels::new(s.max_size() as f64, ds));
    let (values, orient, sizes, circles) = (&values, orient.as_ref(), &sizes, circles.as_ref());
    let value = |j: usize| {
        let v = values[j];
        let (a, y) = (v[3] as f64, v[4] as f64);
        [v[0] as f64, v[1] as f64, v[2] as f64, a, y, y * y + a * a]
    };
    let variance = |m: &[f64; 6]| m[5] - m[4] * m[4] - m[3] * m[3];
    let mut out = vec![[0.0f32; 4]; rw * rh];
    for_each_row_chunk(&mut out, rw, workers, |first_row, chunk| {
        with_avx2(|| {
            for (r, row) in chunk.chunks_exact_mut(rw).enumerate() {
                let oy = first_row + r;
                let y = region.y + oy;
                for (ox, out) in row.iter_mut().enumerate() {
                    let x = region.x + ox;
                    let i = y * w + x;
                    let j = oy * rw + ox;
                    let size = sizes[j] as f64;
                    let m = if !(size > 0.0) {
                        None
                    } else if let Some(orient) = orient {
                        Shape::oriented(size, orient[j], ds).map(|shape| {
                            sector_kuwahara(w, h, x, y, s.sharpness, &shape, value, variance)
                        })
                    } else {
                        circles.and_then(|c| c.get(size)).map(|kernel| {
                            sector_kuwahara(w, h, x, y, s.sharpness, kernel, value, variance)
                        })
                    };
                    let Some(m) = m else {
                        // Size 0 or smaller than a pixel: the pixel itself.
                        *out = input.pixels[i].map(finite_or_zero);
                        continue;
                    };
                    *out = unpremultiply([m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32]);
                }
            }
        })
    });
    Image::new(rw, rh, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(size: f32) -> Settings {
        Settings {
            hue_sizes: [size; 6],
            gray_size: size,
            smoothing: 0.0,
            ..Settings::default()
        }
    }

    /// Deterministic pseudo-random values in [0, 1).
    fn noise(i: usize, salt: u32) -> f32 {
        let mut v = (i as u32).wrapping_mul(0x9E37_79B9) ^ salt.wrapping_mul(0x85EB_CA6B);
        v ^= v >> 16;
        v = v.wrapping_mul(0x7FEB_352D);
        v ^= v >> 15;
        (v >> 8) as f32 / (1u32 << 24) as f32
    }

    fn noisy(w: usize, h: usize) -> Image {
        let pixels = (0..w * h)
            .map(|i| {
                [
                    noise(i, 1),
                    noise(i, 2),
                    noise(i, 3),
                    0.25 + 0.75 * noise(i, 4),
                ]
            })
            .collect();
        Image::new(w, h, pixels)
    }

    fn bits(img: &Image) -> Vec<u32> {
        img.pixels.iter().flatten().map(|v| v.to_bits()).collect()
    }

    /// Rows of lanes give the bits of the pixel-by-pixel filters: all
    /// windows, sizes that vary or not, regions, small images.
    #[test]
    fn same_bits_as_pixel_by_pixel() {
        for (w, h, region) in [
            (1, 1, Region::full(1, 1)),
            (7, 5, Region::full(7, 5)),
            (3, 40, Region::full(3, 40)),
            (
                150,
                70,
                Region {
                    x: 20,
                    y: 9,
                    width: 111,
                    height: 50,
                },
            ),
            (150, 70, Region::full(150, 70)),
        ] {
            for opaque in [false, true] {
                let mut input = noisy(w, h);
                for (i, p) in input.pixels.iter_mut().enumerate() {
                    if i % w < w / 3 {
                        // A smooth part, with a hidden one.
                        let v = (i / w) as f32 / h as f32;
                        *p = [v, 1.0 - v, 0.3, if i % 7 == 0 { 0.0 } else { 0.5 }];
                    }
                    if opaque {
                        p[3] = 1.0;
                    }
                }
                let s = Settings {
                    hue_sizes: [0.0, 3.0, 7.5, 1.2, 30.0, 0.4],
                    gray_size: 2.6,
                    ..Settings::default()
                };
                for (i, p) in input.pixels.iter().enumerate() {
                    let mut out = [0.0];
                    lanes::Sizes(Source::Image(&input), &s).of_row(i / w, i % w, &mut out);
                    assert_eq!(out[0].to_bits(), size_for(&s, *p).to_bits(), "{p:?}");
                }
                for s in [s, uniform(5.3), uniform(0.7), uniform(0.0)] {
                    for window in [Window::Square, Window::Circle, Window::Anisotropic] {
                        for aspect in [0.0, 0.4] {
                            for smoothing in [0.0, 2.0] {
                                let s = Settings {
                                    window,
                                    aspect,
                                    smoothing,
                                    ..s
                                };
                                let got = render_with_workers(s, &input, region, 3);
                                let want = render_pixelwise(s, &input, region, 2);
                                assert_eq!(bits(&got), bits(&want), "{w}x{h} {opaque} {s:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Straightforward reference: loops over every quadrant pixel.
    fn reference(input: &Image, n: usize, k: u32) -> Vec<Rgba> {
        let (w, h) = (input.width as isize, input.height as isize);
        let n = n as isize;
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let quads = [
                    (x - n, y - n, x, y),
                    (x, y - n, x + n, y),
                    (x - n, y, x, y + n),
                    (x, y, x + n, y + n),
                ];
                let mut means = Vec::new();
                let mut vars = Vec::new();
                for (x0, y0, x1, y1) in quads {
                    let mut s = [0.0f64; 6];
                    let mut count = 0.0;
                    for yy in y0.max(0)..=y1.min(h - 1) {
                        for xx in x0.max(0)..=x1.min(w - 1) {
                            let c = channels(input.pixels[(yy * w + xx) as usize]);
                            for j in 0..6 {
                                s[j] += c[j];
                            }
                            count += 1.0;
                        }
                    }
                    let m: Vec<f64> = s.iter().map(|v| v / count).collect();
                    means.push([m[0], m[1], m[2], m[3]]);
                    vars.push((m[5] - m[4] * m[4] - m[3] * m[3]).max(0.0));
                }
                let vmin = vars.iter().copied().fold(f64::INFINITY, f64::min);
                let weights: Vec<f64> = vars
                    .iter()
                    .map(|v| ((vmin + EPS) / (v + EPS)).powi(k as i32))
                    .collect();
                let total: f64 = weights.iter().sum();
                let p: [f64; 4] = std::array::from_fn(|c| {
                    (0..4).map(|q| means[q][c] * weights[q]).sum::<f64>() / total
                });
                unpremultiply(p.map(|v| v as f32))
            })
            .collect()
    }

    #[test]
    fn matches_the_brute_force_reference() {
        let input = noisy(23, 17);
        for (n, k) in [(1, 0), (1, 4), (3, 4), (5, 16), (12, 2)] {
            let expected = reference(&input, n, k);
            let s = Settings {
                sharpness: k,
                ..uniform(n as f32)
            };
            let out = render(s, &input);
            for (i, (a, b)) in out.pixels.iter().zip(&expected).enumerate() {
                for c in 0..4 {
                    assert!(
                        (a[c] - b[c]).abs() <= 2e-5,
                        "n={n} k={k} pixel {i} channel {c}: {} vs {}",
                        a[c],
                        b[c]
                    );
                }
            }
        }
    }

    #[test]
    fn size_zero_and_flat_images_are_unchanged() {
        let input = noisy(9, 7);
        assert_eq!(bits(&render(uniform(0.0), &input)), bits(&input));
        let flat = Image::new(6, 5, vec![[0.25, 0.5, 0.75, 1.0]; 30]);
        for size in [1.0, 2.5, 40.0] {
            for p in render(uniform(size), &flat).pixels {
                for c in 0..4 {
                    assert!((p[c] - flat.pixels[0][c]).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn a_hard_edge_stays_hard() {
        // Classic Kuwahara property: a step edge is not blurred.
        let (w, h) = (20, 6);
        let pixels = (0..w * h)
            .map(|i| {
                if i % w < 10 {
                    [0.1, 0.1, 0.1, 1.0]
                } else {
                    [0.9, 0.8, 0.7, 1.0]
                }
            })
            .collect();
        let input = Image::new(w, h, pixels);
        let s = Settings {
            sharpness: 16,
            ..uniform(4.0)
        };
        let out = render(s, &input);
        for (a, b) in out.pixels.iter().zip(&input.pixels) {
            for c in 0..4 {
                assert!((a[c] - b[c]).abs() < 1e-3, "{a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn hue_picks_its_own_size() {
        let s = Settings {
            hue_sizes: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            gray_size: 10.0,
            threshold: 0.5,
            scale: 2.0,
            ..Settings::default()
        };
        let size = |p: Rgba| size_for(&s, p);
        assert_eq!(size([1.0, 0.0, 0.0, 1.0]), 2.0); // red
        assert_eq!(size([1.0, 1.0, 0.0, 1.0]), 4.0); // yellow
        assert_eq!(size([0.0, 1.0, 0.0, 1.0]), 6.0); // green
        assert_eq!(size([0.0, 1.0, 1.0, 1.0]), 8.0); // cyan
        assert_eq!(size([0.0, 0.0, 1.0, 1.0]), 10.0); // blue
        assert_eq!(size([1.0, 0.0, 1.0, 1.0]), 12.0); // magenta
        assert_eq!(size([1.0, 0.5, 0.0, 1.0]), 3.0); // orange: half way red..yellow
        assert_eq!(size([1.0, 0.0, 0.5, 1.0]), 7.0); // half way magenta..red
        assert_eq!(size([0.5, 0.5, 0.5, 1.0]), 20.0); // gray
        assert_eq!(size([1.0, 0.0, 0.0, 0.0]), 20.0); // transparent: gray size
                                                      // chroma 0.25 = half the threshold: half way between gray (10) and red (1)
        assert!((size([0.6, 0.35, 0.35, 1.0]) - 11.0).abs() < 1e-5);
    }

    #[test]
    fn each_colour_gets_its_own_amount_of_smoothing() {
        // Left half noisy red, right half noisy blue. Red size 0, blue size 6:
        // red pixels must be untouched, blue ones smoothed.
        let (w, h) = (40, 20);
        let pixels: Vec<Rgba> = (0..w * h)
            .map(|i| {
                let n = 0.1 * noise(i, 9);
                if i % w < 20 {
                    [0.9 - n, 0.05 + n, 0.05, 1.0]
                } else {
                    [0.05, 0.05 + n, 0.9 - n, 1.0]
                }
            })
            .collect();
        let input = Image::new(w, h, pixels);
        let mut s = uniform(0.0);
        s.hue_sizes[4] = 6.0;
        let out = render(s, &input);
        let spread = |img: &Image, left: bool| {
            let vals: Vec<f32> = (0..w * h)
                .filter(|i| (i % w < 14) == left && (i % w >= 26 || left))
                .map(|i| img.pixels[i][1])
                .collect();
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32
        };
        for i in 0..w * h {
            if i % w < 14 {
                assert_eq!(out.pixels[i], input.pixels[i], "red pixel {i} changed");
            }
        }
        assert!(spread(&out, false) < spread(&input, false) * 0.5);
    }

    #[test]
    fn opaque_white_next_to_transparent_red_stays_white() {
        let (w, h) = (12, 5);
        let pixels = (0..w * h)
            .map(|i| {
                if i % w < 6 {
                    [1.0, 1.0, 1.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0, 0.0]
                }
            })
            .collect();
        let out = render(
            Settings {
                sharpness: 0,
                ..uniform(3.0)
            },
            &Image::new(w, h, pixels),
        );
        let mut partial = false;
        for p in &out.pixels {
            if p[3] > 0.0 {
                for c in 0..3 {
                    assert!((p[c] - 1.0).abs() < 1e-5, "fringe {p:?}");
                }
                partial |= p[3] < 1.0;
            }
        }
        assert!(partial, "fixture must produce partial alpha");
    }

    #[test]
    fn fractional_sizes_interpolate() {
        let input = noisy(15, 11);
        let a = render(uniform(2.0), &input);
        let b = render(uniform(3.0), &input);
        let m = render(uniform(2.5), &input);
        // Opaque pixels: the straight result is the premultiplied mix.
        for i in 0..input.pixels.len() {
            let (pa, pb, pm) = (a.pixels[i], b.pixels[i], m.pixels[i]);
            let alpha = (pa[3] + pb[3]) / 2.0;
            assert!((pm[3] - alpha).abs() < 1e-5);
            for c in 0..3 {
                let expected = (pa[c] * pa[3] + pb[c] * pb[3]) / 2.0 / alpha;
                assert!((pm[c] - expected).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn bit_identical_for_any_worker_count() {
        let input = noisy(37, 29);
        let s = Settings {
            hue_sizes: [2.0, 7.5, 3.0, 12.0, 5.0, 0.0],
            ..Settings::default()
        };
        let full = Region::full(input.width, input.height);
        let serial = bits(&render_with_workers(s, &input, full, 1));
        for workers in [2, 3, 8] {
            assert_eq!(serial, bits(&render_with_workers(s, &input, full, workers)));
        }
    }

    #[test]
    fn hdr_and_bad_values_stay_finite() {
        let mut input = noisy(10, 10);
        input.pixels[3] = [8.0, -2.0, f32::NAN, 1.0];
        input.pixels[17] = [f32::INFINITY, 0.5, 0.5, 0.5];
        let mut s = uniform(3.0);
        s.scale = f32::NAN;
        s.hue_sizes[0] = f32::INFINITY;
        for p in render(s, &input).pixels {
            assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
        }
    }

    #[test]
    fn size_map_view_and_smoothing() {
        let (w, h) = (9, 1);
        let pixels = (0..w)
            .map(|x| {
                if x == 4 {
                    [1.0, 0.0, 0.0, 1.0]
                } else {
                    [0.5, 0.5, 0.5, 1.0]
                }
            })
            .collect();
        let input = Image::new(w, h, pixels);
        let mut s = uniform(0.0);
        s.hue_sizes[0] = 32.0;
        s.view = View::SizeMap;
        let raw = render(s, &input);
        assert_eq!(raw.pixels[4], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(raw.pixels[3], [0.0, 0.0, 0.0, 1.0]);
        s.smoothing = 1.0;
        let smooth = size_map(&s, &input);
        assert!((smooth[4] - 32.0 / 3.0).abs() < 1e-5);
        assert!((smooth[3] - 32.0 / 3.0).abs() < 1e-5);
        assert_eq!(smooth[1], 0.0);
    }

    #[test]
    fn popup_values() {
        assert_eq!(View::from_popup(1), View::Result);
        assert_eq!(View::from_popup(2), View::SizeMap);
        assert_eq!(View::from_popup(77), View::Result);
    }

    #[test]
    fn a_region_equals_the_same_pixels_of_a_full_render() {
        let input = noisy(57, 43);
        let s = Settings {
            hue_sizes: [2.0, 5.5, 3.0, 8.0, 4.0, 1.0],
            gray_size: 3.5,
            smoothing: 3.0,
            ..Settings::default()
        };
        assert_eq!(s.margin(), (9, 9));
        for (view, window) in [
            (View::Result, Window::Square),
            (View::SizeMap, Window::Square),
            (View::Result, Window::Circle),
            (View::Result, Window::Anisotropic),
        ] {
            let s = Settings { view, window, ..s };
            let (mx, my) = s.margin();
            let full = render(s, &input);
            for region in [
                Region {
                    x: 20,
                    y: 15,
                    width: 13,
                    height: 9,
                },
                Region {
                    x: 0,
                    y: 0,
                    width: 10,
                    height: 7,
                },
                Region {
                    x: 47,
                    y: 37,
                    width: 10,
                    height: 6,
                },
            ] {
                let x0 = region.x.saturating_sub(mx as usize);
                let y0 = region.y.saturating_sub(my as usize);
                let x1 = (region.x + region.width + mx as usize).min(input.width);
                let y1 = (region.y + region.height + my as usize).min(input.height);
                let sub = input.crop(Region {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: y1 - y0,
                });
                let inner = Region {
                    x: region.x - x0,
                    y: region.y - y0,
                    ..region
                };
                assert_eq!(
                    bits(&render_region(s, &sub, inner)),
                    bits(&full.crop(region)),
                    "{view:?} {window:?} {region:?}"
                );
            }
        }
    }

    #[test]
    fn downsampling_scales_sizes_and_smoothing() {
        let input = noisy(31, 23);
        let half = Settings {
            hue_sizes: [4.0, 6.0, 8.0, 2.0, 10.0, 12.0],
            gray_size: 6.0,
            smoothing: 4.0,
            downsample: Downsample::uniform(0.5),
            ..Settings::default()
        };
        let full = Settings {
            hue_sizes: [2.0, 3.0, 4.0, 1.0, 5.0, 6.0],
            gray_size: 3.0,
            smoothing: 2.0,
            ..Settings::default()
        };
        // The size map is in full-resolution pixels, so it is twice as large;
        // the rendered windows are the same.
        let (a, b) = (size_map(&half, &input), size_map(&full, &input));
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(*x, 2.0 * y);
        }
        assert_eq!(bits(&render(half, &input)), bits(&render(full, &input)));
        assert_eq!(half.margin(), full.margin());
        let odd = Settings {
            downsample: Downsample { x: 0.5, y: 0.25 },
            ..half
        };
        assert!(render(odd, &input)
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn round_windows() {
        let input = noisy(36, 28);
        let flat = Image::new(9, 9, vec![[0.25, 0.5, 0.75, 1.0]; 81]);
        let (w, h) = (20, 8);
        let edge = Image::new(
            w,
            h,
            (0..w * h)
                .map(|i| {
                    if i % w < 10 {
                        [0.1, 0.2, 0.3, 1.0]
                    } else {
                        [0.9, 0.8, 0.7, 1.0]
                    }
                })
                .collect(),
        );
        let spread = |img: &Image| {
            let m: f32 = img.pixels.iter().map(|p| p[1]).sum::<f32>() / img.pixels.len() as f32;
            img.pixels.iter().map(|p| (p[1] - m).powi(2)).sum::<f32>()
        };
        for window in [Window::Circle, Window::Anisotropic] {
            let s = Settings {
                window,
                ..uniform(4.0)
            };
            assert!(
                spread(&render(s, &input)) < spread(&input) * 0.5,
                "{window:?}"
            );
            for p in render(s, &flat).pixels {
                for c in 0..4 {
                    assert!((p[c] - flat.pixels[0][c]).abs() < 1e-6, "{window:?} {p:?}");
                }
            }
            let sharp = Settings { sharpness: 16, ..s };
            for (a, b) in render(sharp, &edge).pixels.iter().zip(&edge.pixels) {
                for c in 0..4 {
                    assert!((a[c] - b[c]).abs() < 2e-3, "{window:?} {a:?} {b:?}");
                }
            }
            // size 0 and windows smaller than a pixel keep the pixel
            assert_eq!(
                bits(&render(
                    Settings {
                        window,
                        ..uniform(0.5)
                    },
                    &input
                )),
                bits(&input)
            );
            // any worker count gives the same bits
            let full = Region::full(input.width, input.height);
            let serial = bits(&render_with_workers(s, &input, full, 1));
            for workers in [2, 5] {
                assert_eq!(serial, bits(&render_with_workers(s, &input, full, workers)));
            }
        }
        // half resolution with doubled integer sizes renders the same circles
        let half = Settings {
            window: Window::Circle,
            downsample: Downsample::uniform(0.5),
            ..uniform(6.0)
        };
        let full = Settings {
            window: Window::Circle,
            ..uniform(3.0)
        };
        assert_eq!(bits(&render(half, &input)), bits(&render(full, &input)));
        assert_eq!(Window::from_popup(3), Window::Anisotropic);
    }
}
