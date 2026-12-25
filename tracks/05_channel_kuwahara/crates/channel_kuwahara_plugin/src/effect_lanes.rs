//! Rows of pixels to planes of f64 and back, four pixels at a time: the same
//! bits as `premultiplied` and `compose` pixel by pixel.
//!
//! Designed in `blood/effects/05_channel_kuwahara/rows.blood`.

use super::{ColorSpace, View};
use ae_color::{CB_SCALE, CR_SCALE, DELTA, LUMA_709, RGB_TO_XYZ, WHITE, XYZ_TO_RGB};
use ae_kuwahara::lane::{run, transpose, Kernel, Lane};
use ae_kuwahara::squares::{Pieces, Rows};
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
use ae_plugin_kit::host_pixels::{decode_row_bgra8, encode_row_bgra8};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::{new_rows, par_map};

/// The input picture.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    Image(&'a Image),
    /// Rows of BGRA8 pixels: bytes, bytes per row, width, height.
    #[allow(dead_code)]
    Bgra8(&'a [u8], usize, usize, usize),
}

/// Pixels converted at a time.
const PIECE: usize = 64;

impl Source<'_> {
    pub fn size(&self) -> (usize, usize) {
        match *self {
            Self::Image(i) => (i.width, i.height),
            Self::Bgra8(_, _, w, h) => (w, h),
        }
    }

    /// Calls `f(i, pixels)` for pieces of up to [`PIECE`] of the pixels
    /// `x..x + n` of row `y`, `i` counted from `x`.
    #[inline]
    fn pieces(&self, y: usize, x: usize, n: usize, mut f: impl FnMut(usize, &[[f32; 4]])) {
        match *self {
            Self::Image(image) => {
                let row = &image.pixels[y * image.width + x..][..n];
                for (i, piece) in row.chunks(PIECE).enumerate() {
                    f(i * PIECE, piece);
                }
            }
            Self::Bgra8(data, stride, ..) => {
                let row = &data[y * stride + 4 * x..][..4 * n];
                let mut pixels = [[0.0; 4]; PIECE];
                for (i, piece) in row.chunks(4 * PIECE).enumerate() {
                    let pixels = &mut pixels[..piece.len() / 4];
                    decode_row_bgra8(piece, pixels);
                    f(i * PIECE, pixels);
                }
            }
        }
    }

    /// Whether alpha is 1 everywhere; `None` if a value is not finite or so
    /// large that products of a few of them might not be.
    pub fn survey(&self, workers: usize) -> Option<bool> {
        let (w, h) = self.size();
        const ROWS: usize = 32;
        let parts = par_map(h.div_ceil(ROWS), workers, |i| {
            let (mut tame, mut opaque) = (true, true);
            for y in i * ROWS..((i + 1) * ROWS).min(h) {
                self.pieces(y, 0, w, |_, pixels| {
                    let (t, o) = run(Survey(pixels));
                    tame &= t;
                    opaque &= o;
                });
            }
            (tame, opaque)
        });
        let tame = parts.iter().all(|p| p.0);
        tame.then(|| parts.iter().all(|p| p.1))
    }
}

struct Survey<'a>(&'a [[f32; 4]]);
impl Kernel for Survey<'_> {
    type Out = (bool, bool);
    #[inline(always)]
    fn run<L: Lane>(self) -> (bool, bool) {
        let (mut wild, mut clear) = (0u32, 0u32);
        for p in self.0 {
            for v in p {
                // Not a number counts too.
                wild |= u32::from(!(v.abs() < 1e15));
            }
            clear |= u32::from(p[3] != 1.0);
        }
        (wild == 0, clear == 0)
    }
}

/// Four pixels, one after the other, `pixels` repeated at the end of a row.
#[inline(always)]
fn four(pixels: &[[f32; 4]], i: usize) -> [[f32; 4]; 4] {
    match pixels.get(i..i + 4) {
        Some(p) => [p[0], p[1], p[2], p[3]],
        None => {
            let mut p = [[0.0; 4]; 4];
            p[..pixels.len() - i].copy_from_slice(&pixels[i..]);
            p
        }
    }
}

/// Stores the first `n` values from `out[at]` on.
#[inline(always)]
fn put<L: Lane>(v: L, out: &mut [f64], at: usize, n: usize) {
    if n >= 4 {
        let out = &mut out[at..at + 4];
        // SAFETY: four values.
        unsafe { v.store(out.as_mut_ptr()) };
    } else {
        let mut all = [0.0; 4];
        // SAFETY: four values.
        unsafe { v.store(all.as_mut_ptr()) };
        out[at..at + n].copy_from_slice(&all[..n]);
    }
}

#[inline(always)]
fn mul<L: Lane>(m: &[[f64; 3]; 3], [a, b, c]: [L; 3]) -> [L; 3] {
    let row = |m: &[f64; 3]| L::splat(m[0]) * a + L::splat(m[1]) * b + L::splat(m[2]) * c;
    [row(&m[0]), row(&m[1]), row(&m[2])]
}

/// `super::to_space`.
#[inline(always)]
fn to_space<L: Lane>(space: ColorSpace, rgb: [L; 3]) -> [L; 3] {
    let k = L::splat;
    match space {
        ColorSpace::Rgb => rgb,
        ColorSpace::YCbCr => {
            let [r, g, b] = rgb;
            let y = k(LUMA_709[0]) * r + k(LUMA_709[1]) * g + k(LUMA_709[2]) * b;
            [y, (b - y) / k(CB_SCALE), (r - y) / k(CR_SCALE)]
        }
        ColorSpace::Lab => {
            let xyz = mul(&RGB_TO_XYZ, rgb);
            let mut f = xyz;
            for (f, white) in f.iter_mut().zip(WHITE) {
                let t = *f / k(white);
                let curved = t.gt(k(DELTA * DELTA * DELTA));
                let line = t / k(3.0 * DELTA * DELTA) + k(4.0 / 29.0);
                // `ae_color::cbrt`; 1 where the line is used.
                let x = t.or(curved, k(1.0));
                let mut y = x.third_of_bits(0x2A9F_7893_782D_A1CE);
                for _ in 0..6 {
                    y = y - (y * y * y - x) / (k(3.0) * y * y);
                }
                *f = y.or(curved, line);
            }
            [
                (k(116.0) * f[1] - k(16.0)) / k(100.0),
                k(5.0) * (f[0] - f[1]),
                k(2.0) * (f[1] - f[2]),
            ]
        }
    }
}

/// `super::from_space`.
#[inline(always)]
fn from_space<L: Lane>(space: ColorSpace, t: [L; 3]) -> [L; 3] {
    let k = L::splat;
    match space {
        ColorSpace::Rgb => t,
        ColorSpace::YCbCr => {
            let [y, cb, cr] = t;
            let r = y + k(CR_SCALE) * cr;
            let b = y + k(CB_SCALE) * cb;
            let g = (y - k(LUMA_709[0]) * r - k(LUMA_709[2]) * b) / k(LUMA_709[1]);
            [r, g, b]
        }
        ColorSpace::Lab => {
            let fy = (t[0] * k(100.0) + k(16.0)) / k(116.0);
            let mut f = [fy + t[1] / k(5.0), fy, fy - t[2] / k(2.0)];
            for (f, white) in f.iter_mut().zip(WHITE) {
                let v = *f;
                let line = k(3.0 * DELTA * DELTA) * (v - k(4.0 / 29.0));
                *f = (v * v * v).or(v.gt(k(DELTA)), line) * k(white);
            }
            mul(&XYZ_TO_RGB, f)
        }
    }
}

/// What the filters average: the channels (premultiplied), then their
/// squares plus that of alpha, then alpha unless it is 1 everywhere.
pub struct Planes<'a> {
    source: Source<'a>,
    space: ColorSpace,
    channels: &'a [usize],
    opaque: bool,
    /// The values are rounded to f32.
    round: bool,
    /// Lab values, too slow to compute for every tile: `channels.len()` rows
    /// for every row.
    stored: Vec<f64>,
}

impl<'a> Planes<'a> {
    pub fn new(
        source: Source<'a>,
        space: ColorSpace,
        channels: &'a [usize],
        opaque: bool,
        round: bool,
        workers: usize,
    ) -> Self {
        let mut planes = Self {
            source,
            space,
            channels,
            opaque,
            round,
            stored: Vec::new(),
        };
        if space == ColorSpace::Lab {
            let (w, h) = source.size();
            let row = channels.len() * w;
            let fill = |y0: usize, out: &mut [f64]| {
                for (y, out) in (y0..).zip(out.chunks_exact_mut(row)) {
                    planes.convert(y, 0, w, out, w, false);
                }
            };
            // SAFETY: `convert` writes the channels of all pixels.
            planes.stored = unsafe { new_rows(row * h, row, 8, workers, fill) };
        }
        planes
    }

    fn convert(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize, all: bool) {
        self.source.pieces(y, x, n, |i, pixels| {
            run(Convert {
                pixels,
                space: self.space,
                channels: self.channels,
                opaque: self.opaque,
                round: self.round,
                all,
                out: &mut out[i..],
                stride,
            });
        });
    }
}

impl Rows for Planes<'_> {
    fn planes(&self) -> usize {
        2 * self.channels.len() + usize::from(!self.opaque)
    }

    fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize) {
        if self.stored.is_empty() {
            return self.convert(y, x, n, out, stride, true);
        }
        let (w, _) = self.source.size();
        let k = self.channels.len();
        let (values, rest) = out.split_at_mut(k * stride);
        let (squares, alpha) = rest.split_at_mut(k * stride);
        let alpha = if self.opaque {
            None
        } else {
            self.source.pieces(y, x, n, |i, pixels| {
                for (o, p) in alpha[i..].iter_mut().zip(pixels) {
                    *o = p[3].max(0.0) as f64;
                }
            });
            Some(&alpha[..n])
        };
        for c in 0..k {
            let v = &mut values[c * stride..][..n];
            v.copy_from_slice(&self.stored[(y * k + c) * w + x..][..n]);
            run(Square {
                values: v,
                alpha,
                out: &mut squares[c * stride..][..n],
            });
        }
    }
}

/// `v^2 + alpha^2`.
struct Square<'a> {
    values: &'a [f64],
    alpha: Option<&'a [f64]>,
    out: &'a mut [f64],
}
impl Kernel for Square<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        match self.alpha {
            Some(alpha) => {
                for ((o, v), a) in self.out.iter_mut().zip(self.values).zip(alpha) {
                    *o = v * v + a * a;
                }
            }
            None => {
                for (o, v) in self.out.iter_mut().zip(self.values) {
                    *o = v * v + 1.0;
                }
            }
        }
    }
}

struct Convert<'a> {
    pixels: &'a [[f32; 4]],
    space: ColorSpace,
    channels: &'a [usize],
    opaque: bool,
    round: bool,
    /// Squares and alpha too.
    all: bool,
    out: &'a mut [f64],
    stride: usize,
}
impl Kernel for Convert<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let k = self.channels.len();
        for i in (0..self.pixels.len()).step_by(4) {
            let n = self.pixels.len() - i;
            let p = four(self.pixels, i);
            let [r, g, b, a] = transpose([
                L::from_f32(p[0]),
                L::from_f32(p[1]),
                L::from_f32(p[2]),
                L::from_f32(p[3]),
            ]);
            let a = a.max(L::splat(0.0));
            let t = to_space(self.space, [r, g, b]);
            let square = if self.opaque { L::splat(1.0) } else { a * a };
            for (j, c) in self.channels.iter().enumerate() {
                let mut v = t[*c];
                if !self.opaque {
                    v = v * a;
                }
                if self.round {
                    v = L::from_f32(v.to_f32());
                }
                put(v, self.out, j * self.stride + i, n);
                if self.all {
                    put(v * v + square, self.out, (k + j) * self.stride + i, n);
                }
            }
            if self.all && !self.opaque {
                put(a, self.out, 2 * k * self.stride + i, n);
            }
        }
    }
}

/// Premultiplied R, G and B, for the structure tensor.
pub struct Colours<'a>(pub Source<'a>, pub bool);

impl Rows for Colours<'_> {
    fn planes(&self) -> usize {
        3
    }
    fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize) {
        self.0.pieces(y, x, n, |i, pixels| {
            run(Convert {
                pixels,
                space: ColorSpace::Rgb,
                channels: &[0, 1, 2],
                opaque: self.1,
                round: false,
                all: false,
                out: &mut out[i..],
                stride,
            });
        });
    }
}

/// Where rows of output pixels go.
pub trait Sink: Sync {
    /// # Safety
    /// Every pixel is written once.
    unsafe fn write(&self, y: usize, x: usize, pixels: &[[f32; 4]]);
}

impl Sink for Pieces<'_, [f32; 4]> {
    unsafe fn write(&self, y: usize, x: usize, pixels: &[[f32; 4]]) {
        // SAFETY: the caller's.
        unsafe { self.piece(y, x, pixels.len()) }.copy_from_slice(pixels);
    }
}

/// A BGRA8 picture.
pub struct Bytes {
    first: *mut u8,
    stride: usize,
    w: usize,
    h: usize,
}

// SAFETY: threads write different pixels (`Sink::write`).
unsafe impl Sync for Bytes {}

impl Bytes {
    /// # Safety
    /// `h` rows of `w` pixels, `stride` bytes apart, must be writable while
    /// this is used, and nothing else may refer to them.
    pub unsafe fn new(first: *mut u8, stride: usize, w: usize, h: usize) -> Self {
        Self {
            first,
            stride,
            w,
            h,
        }
    }
}

impl Sink for Bytes {
    unsafe fn write(&self, y: usize, x: usize, pixels: &[[f32; 4]]) {
        assert!(y < self.h && x + pixels.len() <= self.w);
        // SAFETY: inside the picture, and written by this call only.
        let row = unsafe {
            let first = self.first.add(y * self.stride + 4 * x);
            std::slice::from_raw_parts_mut(first, 4 * pixels.len())
        };
        encode_row_bgra8(pixels, row);
    }
}

/// Filtered channels back to pixels.
pub struct Composer<'a, S> {
    pub source: Source<'a>,
    pub space: ColorSpace,
    pub view: View,
    /// The channels that were filtered.
    pub channels: &'a [usize],
    pub opaque: bool,
    pub out: &'a S,
}

impl<S: Sink> Composer<'_, S> {
    /// Pixels `x..x + n` of row `y`: `means` holds for every filtered channel
    /// a row of premultiplied means (NaN: the pixel is kept) and, unless the
    /// picture is opaque, one of alpha.
    pub fn row(&self, y: usize, x: usize, n: usize, means: &[f64], stride: usize) {
        self.source.pieces(y, x, n, |i, pixels| {
            let mut out = [[0.0f32; 4]; PIECE];
            let out = &mut out[..pixels.len().next_multiple_of(4)];
            run(Compose {
                pixels,
                space: self.space,
                view: self.view,
                channels: self.channels,
                opaque: self.opaque,
                means: means.get(i..).unwrap_or(&[]),
                stride,
                out,
            });
            // SAFETY: the filters hand out every pixel once.
            unsafe { self.out.write(y, x + i, &out[..pixels.len()]) };
        });
    }
}

struct Compose<'a> {
    pixels: &'a [[f32; 4]],
    space: ColorSpace,
    view: View,
    channels: &'a [usize],
    opaque: bool,
    means: &'a [f64],
    stride: usize,
    /// A multiple of four pixels.
    out: &'a mut [[f32; 4]],
}
impl Kernel for Compose<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let zero = L::splat(0.0);
        let edge = L::splat(TRANSPARENT_EPSILON as f64);
        let lowest = L::splat(f64::MIN);
        // As f32, the way the image stores them.
        let single = |v: L| L::from_f32(v.to_f32());
        for (i, out) in self.out.chunks_exact_mut(4).enumerate() {
            let p = four(self.pixels, 4 * i);
            let [r, g, b, alpha] = transpose([
                L::from_f32(p[0]),
                L::from_f32(p[1]),
                L::from_f32(p[2]),
                L::from_f32(p[3]),
            ]);
            let visible = alpha.gt(edge);
            let mut t = to_space(self.space, [r, g, b]);
            for (j, c) in self.channels.iter().enumerate() {
                let kinds = if self.opaque { 1 } else { 2 };
                let mean = |kind: usize| {
                    let row = &self.means[(kinds * j + kind) * self.stride + 4 * i..][..4];
                    // SAFETY: four values.
                    unsafe { L::load(row.as_ptr()) }
                };
                let m = mean(0);
                let filtered = if self.opaque {
                    single(m)
                } else {
                    // Rounding the quotient of two f32 twice is exact.
                    let a = single(mean(1));
                    let v = single(single(m) / a);
                    v.only(a.gt(edge)).only(visible)
                };
                t[*c] = filtered.or(m.gt(lowest), t[*c]);
            }
            let k = L::splat;
            let rgb = match (self.view, self.space) {
                (View::Result, ColorSpace::Rgb) => t,
                (View::Result, space) => {
                    let mut rgb = from_space(space, t);
                    for v in &mut rgb {
                        *v = v.or(visible, zero);
                    }
                    rgb
                }
                (view, space) => {
                    let c = view as usize - 2;
                    let v = match (space, c) {
                        (ColorSpace::Rgb, _) | (_, 0) => t[c],
                        (ColorSpace::YCbCr, _) => t[c] + k(0.5),
                        (ColorSpace::Lab, _) => t[c] * k(0.5) + k(0.5),
                    };
                    [v; 3]
                }
            };
            for (o, v) in out
                .iter_mut()
                .zip(transpose([rgb[0], rgb[1], rgb[2], alpha]))
            {
                *o = v.to_f32();
            }
        }
    }
}
