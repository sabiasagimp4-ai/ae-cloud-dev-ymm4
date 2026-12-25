//! Rows of pixels to sizes and planes of f64, and means back to pixels: the
//! same bits as `size_for`, `channels` and `unpremultiply` pixel by pixel.
//!
//! Designed in `blood/effects/04_color_kuwahara/rows.blood`.

use super::{Settings, MAX_SIZE};
use ae_kuwahara::lane::{run, transpose, Kernel, Lane};
use ae_kuwahara::pixels::{four, put, Sink, Source, PIECE};
use ae_kuwahara::squares::Rows;
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
use ae_plugin_kit::image::finite_or_zero;

/// Every pixel's size.
pub struct Sizes<'a>(pub Source<'a>, pub &'a Settings);

impl Sizes<'_> {
    /// The sizes of the pixels from `x` on in row `y`.
    pub fn of_row(&self, y: usize, x: usize, out: &mut [f32]) {
        self.0.pieces(y, x, out.len(), |i, pixels| {
            run(SizeOf {
                pixels,
                settings: self.1,
                out: &mut out[i..],
            });
        });
    }
}

impl Rows for Sizes<'_> {
    fn planes(&self) -> usize {
        1
    }
    fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], _: usize) {
        self.0.pieces(y, x, n, |i, pixels| {
            let mut sizes = [0.0f32; PIECE];
            run(SizeOf {
                pixels,
                settings: self.1,
                out: &mut sizes,
            });
            for (o, s) in out[i..].iter_mut().zip(&sizes[..pixels.len()]) {
                *o = *s as f64;
            }
        });
    }
}

struct SizeOf<'a> {
    /// At most [`PIECE`].
    pixels: &'a [[f32; 4]],
    settings: &'a Settings,
    out: &'a mut [f32],
}
impl Kernel for SizeOf<'_> {
    type Out = ();
    /// f32 throughout, in loops without branches for the compiler to
    /// vectorise.
    #[inline(always)]
    fn run<L: Lane>(self) {
        let s = self.settings;
        let n = self.pixels.len();
        let mut p = [[0.0f32; PIECE]; 4];
        for (i, v) in self.pixels.iter().enumerate() {
            for c in 0..4 {
                p[c][i] = v[c];
            }
        }
        let mut sizes = [0.0f32; PIECE];
        let hue = |i: usize| s.hue_sizes[i % 6];
        let pick = |a: bool, x: f32, y: f32| if a { x } else { y };
        for i in 0..PIECE {
            let c = |v: f32| {
                let v = finite_or_zero(v);
                let v = pick(v < 0.0, 0.0, v);
                pick(v > 1.0, 1.0, v)
            };
            let (r, g, b) = (c(p[0][i]), c(p[1][i]), c(p[2][i]));
            let rg = (pick(r > g, r, g), pick(r < g, r, g));
            let (max, min) = (pick(rg.0 > b, rg.0, b), pick(rg.1 < b, rg.1, b));
            let chroma = max - min;
            // Hue in sectors, 0 = red, 1 = yellow, ... 5 = magenta.
            let red = (g - b) / chroma;
            let red = pick(red < 0.0, red + 6.0, red);
            let green = (b - r) / chroma + 2.0;
            let blue = (r - g) / chroma + 4.0;
            let h = pick(max == r, red, pick(max == g, green, blue));
            let h = pick(h >= 6.0, 0.0, h);
            let (mut k, mut from, mut to) = (0.0, hue(0), hue(1));
            for j in 1..6 {
                let on = h >= j as f32;
                k = pick(on, j as f32, k);
                from = pick(on, hue(j), from);
                to = pick(on, hue(j + 1), to);
            }
            let f = h - k;
            let hue_size = from * (1.0 - f) + to * f;
            let w = chroma / s.threshold;
            let w = pick(s.threshold <= 0.0, 1.0, pick(w < 1.0, w, 1.0));
            let size = s.gray_size + (hue_size - s.gray_size) * w;
            let gray = !(p[3][i] > TRANSPARENT_EPSILON) | (chroma <= 0.0);
            let size = pick(gray, s.gray_size, size) * s.scale;
            let size = pick(size < 0.0, 0.0, size);
            sizes[i] = pick(size > MAX_SIZE, MAX_SIZE, size);
        }
        self.out[..n].copy_from_slice(&sizes[..n]);
    }
}

/// What the filters average: premultiplied R, G and B, the luma, its square
/// plus that of alpha, then alpha unless it is 1 everywhere.
pub struct Planes<'a> {
    pub source: Source<'a>,
    pub opaque: bool,
    /// The values are rounded to f32.
    pub round: bool,
}

impl Rows for Planes<'_> {
    fn planes(&self) -> usize {
        5 + usize::from(!self.opaque)
    }
    fn row(&self, y: usize, x: usize, n: usize, out: &mut [f64], stride: usize) {
        self.source.pieces(y, x, n, |i, pixels| {
            run(Convert {
                pixels,
                opaque: self.opaque,
                round: self.round,
                all: true,
                out: &mut out[i..],
                stride,
            });
        });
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
                opaque: self.1,
                round: false,
                all: false,
                out: &mut out[i..],
                stride,
            });
        });
    }
}

struct Convert<'a> {
    pixels: &'a [[f32; 4]],
    opaque: bool,
    round: bool,
    /// More than R, G and B.
    all: bool,
    out: &'a mut [f64],
    stride: usize,
}
impl Kernel for Convert<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let k = L::splat;
        for i in (0..self.pixels.len()).step_by(4) {
            let n = self.pixels.len() - i;
            let p = four(self.pixels, i);
            let [r, g, b, a] = transpose([
                L::from_f32(p[0]),
                L::from_f32(p[1]),
                L::from_f32(p[2]),
                L::from_f32(p[3]),
            ]);
            let (mut v, a) = if self.opaque {
                ([r, g, b, r], k(1.0))
            } else {
                let a = a.max(k(0.0));
                ([r * a, g * a, b * a, r], a)
            };
            v[3] = k(0.2126) * v[0] + k(0.7152) * v[1] + k(0.0722) * v[2];
            let planes = if self.all { 4 } else { 3 };
            for (c, v) in v.iter_mut().enumerate().take(planes) {
                if self.round {
                    *v = L::from_f32(v.to_f32());
                }
                put(*v, self.out, c * self.stride + i, n);
            }
            if self.all {
                let square = v[3] * v[3] + a * a;
                put(square, self.out, 4 * self.stride + i, n);
                if !self.opaque {
                    put(a, self.out, 5 * self.stride + i, n);
                }
            }
        }
    }
}

/// Results to pixels.
pub struct Composer<'a, S> {
    pub source: Source<'a>,
    pub opaque: bool,
    pub out: &'a S,
}

impl<S: Sink> Composer<'_, S> {
    /// Pixels `x..x + n` of row `y` from rows of premultiplied means: R (NaN:
    /// the pixel is kept), G, B and, unless the picture is opaque, alpha.
    pub fn row(&self, y: usize, x: usize, n: usize, means: &[f64], stride: usize) {
        self.source.pieces(y, x, n, |i, pixels| {
            let mut out = [[0.0f32; 4]; PIECE];
            let out = &mut out[..pixels.len().next_multiple_of(4)];
            run(Compose {
                pixels,
                opaque: self.opaque,
                means: &means[i..],
                stride,
                out,
            });
            // SAFETY: the filters hand out every pixel once.
            unsafe { self.out.write(y, x + i, &out[..pixels.len()]) };
        });
    }

    /// Unchanged pixels.
    pub fn keep(&self, y: usize, x: usize, n: usize) {
        self.source.pieces(y, x, n, |i, pixels| {
            // SAFETY: called once for every pixel.
            unsafe { self.out.write(y, x + i, pixels) };
        });
    }

    /// Sizes as shades of gray.
    pub fn gray(&self, y: usize, x: usize, sizes: &[f32], white: f32) {
        for (i, sizes) in sizes.chunks(PIECE).enumerate() {
            let mut out = [[0.0f32; 4]; PIECE];
            for (o, r) in out.iter_mut().zip(sizes) {
                let v = if white > 0.0 { r / white } else { 0.0 };
                *o = [v, v, v, 1.0];
            }
            // SAFETY: called once for every pixel.
            unsafe { self.out.write(y, x + i * PIECE, &out[..sizes.len()]) };
        }
    }
}

struct Compose<'a> {
    pixels: &'a [[f32; 4]],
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
        // As f32, the way the image stores them.
        let single = |v: L| L::from_f32(v.to_f32());
        let planes = if self.opaque { 3 } else { 4 };
        for (i, out) in self.out.chunks_exact_mut(4).enumerate() {
            let mut v = [L::splat(1.0); 4];
            for (c, v) in v.iter_mut().enumerate().take(planes) {
                let row = &self.means[c * self.stride + 4 * i..][..4];
                // SAFETY: four values.
                *v = unsafe { L::load(row.as_ptr()) };
            }
            let filtered = v[0].gt(L::splat(f64::MIN));
            if !self.opaque {
                let a = single(v[3]);
                let visible = a.gt(edge);
                for v in &mut v[..3] {
                    // Rounding the quotient of two f32 twice is exact.
                    *v = (single(*v) / a).only(visible);
                }
                v[3] = a.max(zero);
            }
            let mut done = [0.0f64; 4];
            // SAFETY: four values.
            unsafe { L::splat(1.0).only(filtered).store(done.as_mut_ptr()) };
            let own = four(self.pixels, 4 * i);
            for (k, (o, v)) in out.iter_mut().zip(transpose(v)).enumerate() {
                *o = if done[k] > 0.0 { v.to_f32() } else { own[k] };
            }
        }
    }
}
