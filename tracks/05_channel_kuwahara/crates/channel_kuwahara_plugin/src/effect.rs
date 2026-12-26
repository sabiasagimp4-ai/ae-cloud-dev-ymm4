//! Channel Kuwahara: the three channels of a colour space (R G B, Y Cb Cr or
//! L a b) each go through their own Kuwahara filter with their own size, and
//! the results are put back together. Host independent (straight, normalized
//! RGBA) so it can be unit tested and previewed without After Effects.
//!
//! For each channel c (size = channel size x Size Scale, times the host's
//! downsampling):
//! - the window's regions (four square quadrants, or eight sectors of a disc
//!   or of an ellipse along the local edge) are compared on the variance of
//!   that channel alone (premultiplied value, plus alpha variance); each
//!   region's mean is weighted by ((v_min + eps) / (v + eps))^Sharpness. So
//!   each channel picks its own regions: the channels' edges and brush strokes
//!   separate like a colour misprint;
//! - square windows: fractional sizes mix the two neighbouring integer sizes;
//!   round windows change continuously with the size;
//! - size 0 leaves the channel untouched.
//!
//! Colour spaces: YCbCr is BT.709 (full range). Lab treats the values as
//! linear sRGB (D65): exact Lab in a linearized project, a Lab-like space
//! otherwise. L, a and b are divided by 100. Both are inverted exactly (up to
//! rounding).
//!
//! Alpha contract (docs/alpha-contract.md): means are taken in premultiplied
//! space (channel value times alpha, and alpha) and divided once, so the
//! hidden colour of transparent pixels never leaks in. Alpha itself is kept
//! from the input: the layer's shape does not change.
//!
//! All three channels are computed in one pass over the pixels; square
//! windows read one 7-channel summed-area table (built on several threads).
//!
//! Only +, -, *, /, sqrt and integer powers (the cube root of Lab is Newton's
//! method): bit-identical on every platform and for every worker count (the
//! native preview and the .aex are compared pixel for pixel by
//! scripts/cloud/parity.py channelkuwahara).

// `!(x > y)` is deliberate (NaN goes to the safe branch); channel loops
// index several arrays at once.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

use ae_kuwahara::kuwahara::{interpolate_size2, quadrants, Sat};
use ae_kuwahara::pixels::{Bytes, Sink, Source};
use ae_kuwahara::rounds::{self, Rounds};
pub use ae_kuwahara::sector::Window;
use ae_kuwahara::sector::{
    orientations, sector_kuwahara, tensor_radius, window_margin, Kernel, OrientedKernels, Shape,
    ANISOTROPY_LEVELS, DIRECTIONS,
};
use ae_kuwahara::squares::{self, Pieces, Squares};
use ae_kuwahara::tensor::{whole, Field};
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
pub use ae_plugin_kit::geometry::{Downsample, Region};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::simd::with_avx2;

/// Largest window size (full-resolution pixels from the centre).
pub const MAX_SIZE: f32 = 200.0;
pub const MAX_SHARPNESS: u32 = 16;
/// Size parameter names, in parameter order. Never reorder.
pub const SIZE_NAMES: [&str; 3] = ["Size 1 (R/Y/L)", "Size 2 (G/Cb/a)", "Size 3 (B/Cr/b)"];

/// Popup values are 1-based. Append only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColorSpace {
    Rgb = 1,
    YCbCr = 2,
    Lab = 3,
}

impl ColorSpace {
    pub const LABELS: [&'static str; 3] = ["RGB", "YCbCr", "Lab"];
    pub const DEFAULT: ColorSpace = ColorSpace::Rgb;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::YCbCr,
            3 => Self::Lab,
            _ => Self::Rgb,
        }
    }
}

/// Popup values are 1-based. Append only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum View {
    Result = 1,
    Channel1 = 2,
    Channel2 = 3,
    Channel3 = 4,
}

impl View {
    pub const LABELS: [&'static str; 4] = ["Result", "Channel 1", "Channel 2", "Channel 3"];
    pub const DEFAULT: View = View::Result;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::Channel1,
            3 => Self::Channel2,
            4 => Self::Channel3,
            _ => Self::Result,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub space: ColorSpace,
    /// Sizes in full-resolution pixels for channels 1, 2, 3.
    pub sizes: [f32; 3],
    /// Multiplier applied to the three sizes (1 = 100 %).
    pub scale: f32,
    pub window: Window,
    /// Exponent of the region weights.
    pub sharpness: u32,
    pub view: View,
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
            space: ColorSpace::DEFAULT,
            sizes: [3.0, 6.0, 9.0],
            scale: 1.0,
            window: Window::DEFAULT,
            sharpness: 4,
            view: View::DEFAULT,
            downsample: Downsample::default(),
            aspect: 0.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values.
    pub fn sanitized(self) -> Self {
        Self {
            sizes: std::array::from_fn(|c| sanitize(self.sizes[c], 0.0, MAX_SIZE, 0.0)),
            scale: sanitize(self.scale, 0.0, 10.0, 1.0),
            sharpness: self.sharpness.min(MAX_SHARPNESS),
            downsample: self.downsample.sanitized(),
            aspect: sanitize(self.aspect, -1.0, 1.0, 0.0),
            ..self
        }
    }

    /// Effective size of channel `c` in full-resolution pixels.
    pub fn size(&self, c: usize) -> f64 {
        ((self.sizes[c] * self.scale).clamp(0.0, MAX_SIZE)) as f64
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
    /// windows are not cut off.
    pub fn margin(&self) -> (i32, i32) {
        let s = self.sanitized();
        let ds = s.stretch();
        (0..3)
            .filter(|&c| s.size(c) > 0.0)
            .map(|c| window_margin(s.window, s.size(c), ds))
            .fold((0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1)))
    }
}

#[path = "effect_lanes.rs"]
mod lanes;
use lanes::Planes;

// ---------------------------------------------------------------------------
// Colour spaces (ae_color: f64, no libm)

/// Straight RGB to the colour space's three channels.
pub fn to_space(space: ColorSpace, rgb: [f64; 3]) -> [f64; 3] {
    match space {
        ColorSpace::Rgb => rgb,
        ColorSpace::YCbCr => ae_color::rgb_to_ycbcr(rgb),
        ColorSpace::Lab => ae_color::rgb_to_lab(rgb),
    }
}

/// The colour space's three channels back to straight RGB.
pub fn from_space(space: ColorSpace, t: [f64; 3]) -> [f64; 3] {
    match space {
        ColorSpace::Rgb => t,
        ColorSpace::YCbCr => ae_color::ycbcr_to_rgb(t),
        ColorSpace::Lab => ae_color::lab_to_rgb(t),
    }
}

/// Gray level that shows channel `c` in a View (chroma channels centred on
/// 0.5).
pub fn display(space: ColorSpace, c: usize, v: f64) -> f64 {
    match (space, c) {
        (ColorSpace::Rgb, _) | (_, 0) => v,
        (ColorSpace::YCbCr, _) => v + 0.5,
        (ColorSpace::Lab, _) => v * 0.5 + 0.5,
    }
}

// ---------------------------------------------------------------------------
// Render

/// Premultiplied channels and alpha of one straight pixel.
pub(crate) fn premultiplied(space: ColorSpace, p: [f32; 4]) -> [f64; 4] {
    let a = finite_or_zero(p[3]).max(0.0) as f64;
    let t = to_space(space, std::array::from_fn(|c| finite_or_zero(p[c]) as f64));
    [t[0] * a, t[1] * a, t[2] * a, a]
}

#[allow(dead_code)]
pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

/// Renders only `region` of the input (the output is `region`-sized); the
/// pixels around it are read, so with enough margin (`Settings::margin`) the
/// result equals the same pixels of a full render.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let workers = workers_for(
        input.pixels.len().saturating_mul(16),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, region, workers)
}

/// How one channel is filtered.
enum Plan {
    /// Size 0: the channel is kept.
    Keep,
    /// Square quadrants of (x, y) size in rendered pixels.
    Square(f64, f64),
    /// One round window for every pixel.
    Round(Kernel),
    /// An ellipse along each pixel's edge direction (kernels per direction
    /// and anisotropy bin).
    Oriented(OrientedKernels),
}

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

/// Writes the pixels of `region` (not empty in vain: nothing is written then)
/// to `out`. All input values must be finite and far below the f32 limit
/// ([`Source::survey`]); `opaque`: alpha is 1 everywhere.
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
    let shown = |c: usize| s.view == View::Result || s.view as usize - 2 == c;
    let channels: Vec<usize> = (0..3)
        .filter(|&c| {
            shown(c)
                && s.size(c) > 0.0
                && (s.window != Window::Circle || Shape::circle(s.size(c), ds).is_some())
        })
        .collect();
    // Nothing filtered: the pixels themselves, without a detour through the
    // colour space, which is not exact.
    let copy = channels.is_empty() && s.view == View::Result;
    let compose = lanes::Composer {
        source,
        space: if copy { ColorSpace::Rgb } else { s.space },
        view: s.view,
        channels: &channels,
        opaque,
        out,
    };
    if channels.is_empty() {
        ae_plugin_kit::parallel::for_each_row_range(region.height, workers, |rows| {
            for y in rows {
                compose.row(region.y + y, region.x, region.width, &[], 0);
            }
        });
        return;
    }
    let square = s.window == Window::Square;
    // Round windows average values rounded to f32.
    let planes = Planes::new(source, s.space, &channels, opaque, !square, workers);
    let n = channels.len();
    let alpha = (!opaque).then_some(2 * n);
    let emit = |y: usize, x: usize, n: usize, means: &[f64], stride: usize| {
        compose.row(y, x, n, means, stride);
    };
    if square {
        let jobs: Vec<squares::Job> = channels
            .iter()
            .enumerate()
            .map(|(i, &c)| squares::Job {
                means: vec![i],
                value: i,
                square: n + i,
                size: (s.size(c) * ds.0, s.size(c) * ds.1),
            })
            .collect();
        Squares {
            width: w,
            height: h,
            region: area,
            rows: &planes,
            alpha,
            jobs: &jobs,
            sharpness: s.sharpness,
            workers,
        }
        .run(emit);
        return;
    }
    let oriented = s.window == Window::Anisotropic;
    let bins = oriented.then(|| {
        Field {
            width: w,
            height: h,
            region: area,
            rows: &lanes::Colours(source, opaque),
            radius: tensor_radius(s.downsample.max()),
            workers,
        }
        .bins()
    });
    type Shapes = Box<dyn Fn(usize) -> Option<Shape> + Sync>;
    let shapes: Vec<Shapes> = channels
        .iter()
        .map(|&c| -> Shapes {
            let size = s.size(c);
            if oriented {
                let kernels = OrientedKernels::new(size, ds);
                Box::new(move |bin| kernels.shape(bin))
            } else {
                Box::new(move |_| Shape::circle(size, ds))
            }
        })
        .collect();
    let jobs: Vec<rounds::Job> = shapes
        .iter()
        .enumerate()
        .map(|(i, shape)| rounds::Job {
            means: vec![i],
            value: i,
            square: n + i,
            shape,
        })
        .collect();
    let reach = s.margin();
    Rounds {
        width: w,
        height: h,
        region: area,
        rows: &planes,
        alpha,
        jobs: &jobs,
        bins: bins.as_deref(),
        bin_count: if oriented {
            DIRECTIONS * ANISOTROPY_LEVELS
        } else {
            1
        },
        reach: (reach.0 as usize, reach.1 as usize),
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
    let ds = s.stretch();
    let plans: [Plan; 3] = std::array::from_fn(|c| {
        let size = s.size(c);
        if !(size > 0.0) {
            return Plan::Keep;
        }
        match s.window {
            Window::Square => Plan::Square(size * ds.0, size * ds.1),
            // smaller than a pixel: the channel is kept
            Window::Circle => {
                Shape::circle(size, ds).map_or(Plan::Keep, |sh| Plan::Round(Kernel::new(&sh)))
            }
            Window::Anisotropic => Plan::Oriented(OrientedKernels::new(size, ds)),
        }
    });
    let active = plans.iter().any(|p| !matches!(p, Plan::Keep));
    if region.is_empty() || (!active && s.view == View::Result) {
        let mut out = input.crop(region);
        for p in &mut out.pixels {
            *p = p.map(finite_or_zero);
        }
        return out;
    }

    let sat = plans
        .iter()
        .any(|p| matches!(p, Plan::Square(..)))
        .then(|| {
            Sat::<7>::build_with_workers(w, h, workers, |i| {
                let [v0, v1, v2, a] = premultiplied(s.space, input.pixels[i]);
                let a2 = a * a;
                [v0, v1, v2, a, v0 * v0 + a2, v1 * v1 + a2, v2 * v2 + a2]
            })
        });
    // Round windows read every tap: f32 halves the memory traffic.
    let premul: Vec<[f32; 4]> = if plans
        .iter()
        .any(|p| matches!(p, Plan::Round(_) | Plan::Oriented(_)))
    {
        let mut v = vec![[0.0f32; 4]; w * h];
        for_each_row_chunk(&mut v, w, workers, |first_row, chunk| {
            let start = first_row * w;
            for (j, q) in chunk.iter_mut().enumerate() {
                *q = premultiplied(s.space, input.pixels[start + j]).map(|x| x as f32);
            }
        });
        v
    } else {
        Vec::new()
    };
    let premul = &premul;
    let orient = plans
        .iter()
        .any(|p| matches!(p, Plan::Oriented(_)))
        .then(|| {
            orientations(
                w,
                h,
                (region.x, region.y, rw, rh),
                tensor_radius(s.downsample.max()),
                workers,
                |i| -> [f64; 3] {
                    let p = input.pixels[i];
                    let a = finite_or_zero(p[3]).max(0.0) as f64;
                    std::array::from_fn(|c| finite_or_zero(p[c]) as f64 * a)
                },
            )
        });
    let (sat, orient, plans) = (sat.as_ref(), orient.as_ref(), &plans);
    let variance = |m: &[f64; 3]| m[2] - m[0] * m[0] - m[1] * m[1];
    // Channel c of pixel j for round windows: premultiplied value, alpha,
    // v^2 + a^2.
    let channel = |c: usize, j: usize| {
        let q = premul[j];
        let (v, a) = (q[c] as f64, q[3] as f64);
        [v, a, v * v + a * a]
    };

    let mut out = vec![[0.0f32; 4]; rw * rh];
    for_each_row_chunk(&mut out, rw, workers, |first_row, chunk| {
        with_avx2(|| {
            for (r, row) in chunk.chunks_exact_mut(rw).enumerate() {
                let oy = first_row + r;
                let y = region.y + oy;
                for (ox, out) in row.iter_mut().enumerate() {
                    let x = region.x + ox;
                    let i = y * w + x;
                    let p = input.pixels[i];
                    let alpha = finite_or_zero(p[3]);
                    let visible = alpha > TRANSPARENT_EPSILON;
                    let own = |c: usize| {
                        let q = premultiplied(s.space, p);
                        [q[c], q[3]]
                    };
                    // Filtered straight values (f32 like `unpremultiply`);
                    // `None` = channel kept.
                    let filtered: [Option<f32>; 3] = std::array::from_fn(|c| {
                        let m = match &plans[c] {
                            Plan::Keep => return None,
                            Plan::Square(sx, sy) => {
                                let sat = sat.expect("built for square windows");
                                interpolate_size2(*sx, *sy, |nx, ny| {
                                    if nx == 0 && ny == 0 {
                                        own(c)
                                    } else {
                                        let m = quadrants(
                                            x,
                                            y,
                                            nx,
                                            ny,
                                            s.sharpness,
                                            |x0, y0, x1, y1| {
                                                sat.sum_of(x0, y0, x1, y1, [c, 3, 4 + c])
                                            },
                                            variance,
                                        );
                                        [m[0], m[1]]
                                    }
                                })
                            }
                            Plan::Round(kernel) => {
                                let m = sector_kuwahara(
                                    w,
                                    h,
                                    x,
                                    y,
                                    s.sharpness,
                                    kernel,
                                    |j| channel(c, j),
                                    variance,
                                );
                                [m[0], m[1]]
                            }
                            Plan::Oriented(kernels) => {
                                let o =
                                    orient.expect("computed for anisotropic windows")[oy * rw + ox];
                                // smaller than a pixel: the channel is kept
                                let kernel = kernels.get(o)?;
                                let m = sector_kuwahara(
                                    w,
                                    h,
                                    x,
                                    y,
                                    s.sharpness,
                                    kernel,
                                    |j| channel(c, j),
                                    variance,
                                );
                                [m[0], m[1]]
                            }
                        };
                        Some(straight(m[0] as f32, m[1] as f32, visible))
                    });
                    *out = compose(&s, p, filtered);
                }
            }
        })
    });
    Image::new(rw, rh, out)
}

/// Transparent output pixels (alpha is kept) get 0, like `unpremultiply`,
/// so their undefined colour is deterministic.
pub(crate) fn straight(v: f32, a: f32, visible: bool) -> f32 {
    if a > TRANSPARENT_EPSILON && visible {
        v / a
    } else {
        0.0
    }
}

/// Output pixel from input pixel `p` and the filtered straight channel
/// values (`None` = channel kept).
pub(crate) fn compose(s: &Settings, p: [f32; 4], filtered: [Option<f32>; 3]) -> [f32; 4] {
    let alpha = finite_or_zero(p[3]);
    let visible = alpha > TRANSPARENT_EPSILON;
    {
        // Straight values in the colour space; kept channels are the
        // input's.
        let input_space = to_space(
            s.space,
            std::array::from_fn(|c| finite_or_zero(p[c]) as f64),
        );
        let t: [f64; 3] = std::array::from_fn(|c| filtered[c].map_or(input_space[c], |v| v as f64));
        match s.view {
            View::Result => match s.space {
                // RGB keeps the input's f32 values exactly.
                ColorSpace::Rgb => {
                    let f = |c: usize| filtered[c].unwrap_or(finite_or_zero(p[c]));
                    [f(0), f(1), f(2), alpha]
                }
                _ if !visible => [0.0, 0.0, 0.0, alpha],
                space => {
                    let rgb = from_space(space, t);
                    [
                        finite_or_zero(rgb[0] as f32),
                        finite_or_zero(rgb[1] as f32),
                        finite_or_zero(rgb[2] as f32),
                        alpha,
                    ]
                }
            },
            view => {
                let c = view as usize - 2;
                let g = finite_or_zero(display(s.space, c, t[c]) as f32);
                [g, g, g, alpha]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_kuwahara::kuwahara::EPS;

    fn sizes(r: f32, g: f32, b: f32) -> Settings {
        Settings {
            sizes: [r, g, b],
            ..Settings::default()
        }
    }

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

    /// Brute-force reference for one channel at integer size n.
    fn reference(input: &Image, c: usize, n: usize, k: u32) -> Vec<f32> {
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
                    let (mut sv, mut sa, mut ss, mut count) = (0.0, 0.0, 0.0, 0.0);
                    for yy in y0.max(0)..=y1.min(h - 1) {
                        for xx in x0.max(0)..=x1.min(w - 1) {
                            let p = input.pixels[(yy * w + xx) as usize];
                            let a = p[3] as f64;
                            let v = p[c] as f64 * a;
                            sv += v;
                            sa += a;
                            ss += v * v + a * a;
                            count += 1.0;
                        }
                    }
                    let (mv, ma) = (sv / count, sa / count);
                    means.push((mv, ma));
                    vars.push((ss / count - mv * mv - ma * ma).max(0.0));
                }
                let vmin = vars.iter().copied().fold(f64::INFINITY, f64::min);
                let ws: Vec<f64> = vars
                    .iter()
                    .map(|v| ((vmin + EPS) / (v + EPS)).powi(k as i32))
                    .collect();
                let t: f64 = ws.iter().sum();
                let mv: f64 = (0..4).map(|q| means[q].0 * ws[q]).sum::<f64>() / t;
                let ma: f64 = (0..4).map(|q| means[q].1 * ws[q]).sum::<f64>() / t;
                (mv as f32) / (ma as f32)
            })
            .collect()
    }

    #[test]
    fn each_channel_matches_the_brute_force_reference() {
        let input = noisy(21, 16);
        for k in [0, 4, 16] {
            let s = Settings {
                sharpness: k,
                ..sizes(1.0, 3.0, 7.0)
            };
            let out = render(s, &input);
            for (c, n) in [(0, 1), (1, 3), (2, 7)] {
                let expected = reference(&input, c, n, k);
                for (i, e) in expected.iter().enumerate() {
                    let a = out.pixels[i][c];
                    assert!((a - e).abs() <= 2e-5, "k={k} c={c} i={i}: {a} vs {e}");
                }
            }
            // alpha is kept
            for (o, p) in out.pixels.iter().zip(&input.pixels) {
                assert_eq!(o[3], p[3]);
            }
        }
    }

    #[test]
    fn channels_are_independent() {
        // Changing green and blue must not change the red result.
        let a = noisy(17, 13);
        let mut b = a.clone();
        for (i, p) in b.pixels.iter_mut().enumerate() {
            p[1] = noise(i, 77);
            p[2] = 1.0 - p[2];
        }
        let s = Settings::default();
        let (ra, rb) = (render(s, &a), render(s, &b));
        for (x, y) in ra.pixels.iter().zip(&rb.pixels) {
            assert_eq!(x[0].to_bits(), y[0].to_bits());
        }
    }

    #[test]
    fn size_zero_keeps_the_channel_and_others_are_smoothed() {
        let input = noisy(30, 20);
        let out = render(sizes(0.0, 0.0, 6.0), &input);
        let mut changed = 0;
        for (o, p) in out.pixels.iter().zip(&input.pixels) {
            assert_eq!(o[0], p[0]);
            assert_eq!(o[1], p[1]);
            changed += (o[2] != p[2]) as usize;
        }
        assert!(changed > input.pixels.len() / 2);
        assert_eq!(bits(&render(sizes(0.0, 0.0, 0.0), &input)), bits(&input));
    }

    #[test]
    fn a_hard_edge_stays_hard_in_every_channel() {
        let (w, h) = (20, 6);
        let pixels = (0..w * h)
            .map(|i| {
                if i % w < 10 {
                    [0.1, 0.2, 0.3, 1.0]
                } else {
                    [0.9, 0.8, 0.7, 1.0]
                }
            })
            .collect();
        let input = Image::new(w, h, pixels);
        for window in [Window::Square, Window::Circle, Window::Anisotropic] {
            for space in [ColorSpace::Rgb, ColorSpace::YCbCr, ColorSpace::Lab] {
                let s = Settings {
                    sharpness: 16,
                    window,
                    space,
                    ..sizes(2.0, 4.0, 6.0)
                };
                for (a, b) in render(s, &input).pixels.iter().zip(&input.pixels) {
                    for c in 0..4 {
                        assert!(
                            (a[c] - b[c]).abs() < 2e-3,
                            "{window:?} {space:?}: {a:?} vs {b:?}"
                        );
                    }
                }
            }
        }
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
                ..sizes(3.0, 3.0, 3.0)
            },
            &Image::new(w, h, pixels),
        );
        for p in &out.pixels {
            if p[3] > 0.0 {
                assert_eq!(p[..3], [1.0, 1.0, 1.0], "fringe {p:?}");
            } else {
                assert_eq!(p[..3], [0.0, 0.0, 0.0]);
            }
        }
    }

    #[test]
    fn fractional_sizes_interpolate_in_premultiplied_space() {
        let input = noisy(15, 11);
        let (a, b, m) = (
            render(sizes(2.0, 0.0, 0.0), &input),
            render(sizes(3.0, 0.0, 0.0), &input),
            render(sizes(2.5, 0.0, 0.0), &input),
        );
        // Opaque pixels only (alpha 1): then the straight mix is the plain mix.
        let opaque = Image::new(
            15,
            11,
            input
                .pixels
                .iter()
                .map(|p| [p[0], p[1], p[2], 1.0])
                .collect(),
        );
        let (a1, b1, m1) = (
            render(sizes(2.0, 0.0, 0.0), &opaque),
            render(sizes(3.0, 0.0, 0.0), &opaque),
            render(sizes(2.5, 0.0, 0.0), &opaque),
        );
        for i in 0..input.pixels.len() {
            let e = (a1.pixels[i][0] + b1.pixels[i][0]) / 2.0;
            assert!((m1.pixels[i][0] - e).abs() < 1e-5);
            let lo = a.pixels[i][0].min(b.pixels[i][0]) - 1e-5;
            let hi = a.pixels[i][0].max(b.pixels[i][0]) + 1e-5;
            assert!((lo..=hi).contains(&m.pixels[i][0]));
        }
    }

    #[test]
    fn views_show_one_channel_as_gray() {
        let input = noisy(8, 6);
        let s = Settings::default();
        let result = render(s, &input);
        for (view, c) in [
            (View::Channel1, 0),
            (View::Channel2, 1),
            (View::Channel3, 2),
        ] {
            let shown = render(Settings { view, ..s }, &input);
            for (o, r) in shown.pixels.iter().zip(&result.pixels) {
                assert_eq!(*o, [r[c], r[c], r[c], r[3]]);
            }
        }
        assert_eq!(View::from_popup(3), View::Channel2);
        assert_eq!(View::from_popup(0), View::Result);
    }

    #[test]
    fn bit_identical_for_any_worker_count() {
        let input = noisy(37, 29);
        let s = sizes(2.5, 7.0, 11.25);
        let full = Region::full(input.width, input.height);
        for window in [Window::Square, Window::Circle, Window::Anisotropic] {
            for space in [ColorSpace::Rgb, ColorSpace::Lab] {
                let s = Settings { window, space, ..s };
                let serial = bits(&render_with_workers(s, &input, full, 1));
                for workers in [2, 3, 8] {
                    assert_eq!(
                        serial,
                        bits(&render_with_workers(s, &input, full, workers)),
                        "{window:?} {space:?}"
                    );
                }
            }
        }
    }

    /// Also with signed zeros, colours without alpha and channels of size 0.
    #[test]
    fn same_bits_as_pixel_by_pixel() {
        for (w, h) in [(37, 21), (17, 3), (1, 1)] {
            let mut input = noisy(w, h);
            for (i, p) in input.pixels.iter_mut().enumerate() {
                if i % 5 == 0 {
                    p[i % 3] = -0.0;
                }
            }
            let full = Region::full(w, h);
            for three in [[0.0; 3], [0.0, 2.5, 0.0], [3.0, 0.0, 4.5]] {
                for window in all_windows() {
                    for space in [ColorSpace::Rgb, ColorSpace::YCbCr, ColorSpace::Lab] {
                        for view in [View::Result, View::Channel1, View::Channel3] {
                            let s = Settings {
                                window,
                                space,
                                view,
                                aspect: 0.5,
                                ..sizes(three[0], three[1], three[2])
                            };
                            assert_eq!(
                                bits(&render_with_workers(s, &input, full, 2)),
                                bits(&render_pixelwise(s, &input, full, 2)),
                                "{w}x{h} {s:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hdr_and_bad_values_stay_finite() {
        let mut input = noisy(10, 10);
        input.pixels[3] = [8.0, -2.0, f32::NAN, 1.0];
        input.pixels[17] = [f32::INFINITY, 0.5, 0.5, f32::NAN];
        let mut s = sizes(3.0, f32::INFINITY, 2.0);
        s.scale = f32::NAN;
        s.downsample = Downsample {
            x: f64::NAN,
            y: 0.0,
        };
        for window in [Window::Square, Window::Circle, Window::Anisotropic] {
            for space in [ColorSpace::Rgb, ColorSpace::YCbCr, ColorSpace::Lab] {
                for p in render(Settings { window, space, ..s }, &input).pixels {
                    assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
                }
            }
        }
    }

    fn all_windows() -> [Window; 3] {
        [Window::Square, Window::Circle, Window::Anisotropic]
    }

    #[test]
    fn a_region_equals_the_same_pixels_of_a_full_render() {
        let input = noisy(61, 47);
        for window in all_windows() {
            for space in [ColorSpace::Rgb, ColorSpace::Lab] {
                let s = Settings {
                    window,
                    space,
                    ..sizes(2.5, 4.0, 7.0)
                };
                let full = render(s, &input);
                let (mx, my) = s.margin();
                assert!(mx >= 8 && my >= 8, "{window:?} margin {mx} {my}");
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
                        x: 50,
                        y: 40,
                        width: 11,
                        height: 7,
                    },
                ] {
                    // the host hands over the region grown by the margin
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
                    let part = render_region(s, &sub, inner);
                    assert_eq!(
                        bits(&part),
                        bits(&full.crop(region)),
                        "{window:?} {space:?} {region:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn downsampling_scales_the_sizes() {
        // Half resolution with sizes 4 / 6 / 10 is exactly full resolution
        // with sizes 2 / 3 / 5 on the same pixels.
        let input = noisy(33, 25);
        for window in [Window::Square, Window::Circle] {
            let half = Settings {
                window,
                downsample: Downsample::uniform(0.5),
                ..sizes(4.0, 6.0, 10.0)
            };
            let full = Settings {
                window,
                ..sizes(2.0, 3.0, 5.0)
            };
            assert_eq!(
                bits(&render(half, &input)),
                bits(&render(full, &input)),
                "{window:?}"
            );
            assert_eq!(half.margin(), full.margin());
        }
        // Different factors per axis still render (rectangular windows).
        let s = Settings {
            downsample: Downsample { x: 0.5, y: 0.25 },
            ..sizes(5.0, 7.0, 9.0)
        };
        assert!(render(s, &input)
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn colour_spaces_round_trip() {
        for i in 0..2000 {
            let rgb = [
                noise(i, 11) as f64 * 1.2 - 0.1,
                noise(i, 12) as f64,
                noise(i, 13) as f64 * 3.0,
            ];
            for space in [ColorSpace::Rgb, ColorSpace::YCbCr, ColorSpace::Lab] {
                let back = from_space(space, to_space(space, rgb));
                for c in 0..3 {
                    assert!(
                        (back[c] - rgb[c]).abs() < 1e-9,
                        "{space:?} {rgb:?} {back:?}"
                    );
                }
            }
        }
        let white = to_space(ColorSpace::Lab, [1.0, 1.0, 1.0]);
        assert!((white[0] - 1.0).abs() < 1e-6 && white[1].abs() < 1e-6 && white[2].abs() < 1e-6);
        let gray = to_space(ColorSpace::YCbCr, [0.3, 0.3, 0.3]);
        assert!((gray[0] - 0.3).abs() < 1e-12 && gray[1].abs() < 1e-12 && gray[2].abs() < 1e-12);
    }

    #[test]
    fn ycbcr_with_luma_size_zero_keeps_the_luma() {
        let input = noisy(25, 19);
        let opaque = Image::new(
            25,
            19,
            input
                .pixels
                .iter()
                .map(|p| [p[0], p[1], p[2], 1.0])
                .collect(),
        );
        let s = Settings {
            space: ColorSpace::YCbCr,
            ..sizes(0.0, 8.0, 8.0)
        };
        let out = render(s, &opaque);
        let luma = |p: &[f32; 4]| ae_color::luma([p[0] as f64, p[1] as f64, p[2] as f64]);
        let mut changed = 0;
        for (o, p) in out.pixels.iter().zip(&opaque.pixels) {
            assert!((luma(o) - luma(p)).abs() < 1e-5);
            changed += (o != p) as usize;
        }
        assert!(changed > opaque.pixels.len() / 2);
        // views show the chroma centred on gray
        let view = render(
            Settings {
                view: View::Channel2,
                ..s
            },
            &opaque,
        );
        let flat = Image::new(4, 4, vec![[0.5, 0.5, 0.5, 1.0]; 16]);
        let v = render(
            Settings {
                view: View::Channel2,
                ..s
            },
            &flat,
        );
        assert!(v.pixels.iter().all(|p| (p[0] - 0.5).abs() < 1e-6));
        assert!(view.pixels.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
    }

    #[test]
    fn round_windows_smooth_noise_and_keep_flat_areas() {
        let input = noisy(40, 30);
        let flat = Image::new(9, 9, vec![[0.25, 0.5, 0.75, 1.0]; 81]);
        let spread = |img: &Image| {
            let m: f32 = img.pixels.iter().map(|p| p[0]).sum::<f32>() / img.pixels.len() as f32;
            img.pixels.iter().map(|p| (p[0] - m).powi(2)).sum::<f32>()
        };
        for window in [Window::Circle, Window::Anisotropic] {
            let s = Settings {
                window,
                ..sizes(4.0, 4.0, 4.0)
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
        }
        // a window smaller than a pixel keeps the channel
        let tiny = Settings {
            window: Window::Circle,
            ..sizes(0.5, 0.0, 0.0)
        };
        assert_eq!(bits(&render(tiny, &input)), bits(&input));
    }
}
