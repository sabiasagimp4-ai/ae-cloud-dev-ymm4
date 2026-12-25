//! Rows of pixels to sizes and planes of f64, and means back to pixels: the
//! same bits as `size_for`, `channels` and `unpremultiply` pixel by pixel.
//!
//! Designed in `blood/effects/04_color_kuwahara/rows.blood`.

use super::{Settings, MAX_SIZE};
use ae_kuwahara::lane::{run, transpose, Kernel, Lane};
use ae_kuwahara::pixels::{four, put, Sink, Source, PIECE};
use ae_kuwahara::squares::Rows;
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;

/// Every pixel's size.
pub struct Sizes<'a>(pub Source<'a>, pub &'a Settings);

impl Sizes<'_> {
    /// The sizes of the pixels from `x` on in row `y`.
    pub fn of_row(&self, y: usize, x: usize, out: &mut [f32]) {
        self.0.pieces(y, x, out.len(), |i, pixels| {
            run(SizeOf {
                pixels,
                settings: self.1,
                out: &mut out[i..][..pixels.len()],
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
                out: &mut sizes[..pixels.len()],
            });
            for (o, s) in out[i..].iter_mut().zip(&sizes[..pixels.len()]) {
                *o = *s as f64;
            }
        });
    }
}

struct SizeOf<'a> {
    pixels: &'a [[f32; 4]],
    settings: &'a Settings,
    out: &'a mut [f32],
}
impl Kernel for SizeOf<'_> {
    type Out = ();
    #[inline(always)]
    fn run<L: Lane>(self) {
        let s = self.settings;
        let k = |v: f32| F8([v; 8]);
        let (zero, one) = (k(0.0), k(1.0));
        let hue = |i: usize| k(s.hue_sizes[i % 6]);
        for (p, out) in self.pixels.chunks(8).zip(self.out.chunks_mut(8)) {
            let mut c = [zero; 4];
            for (i, p) in p.iter().enumerate() {
                for (c, v) in c.iter_mut().zip(p) {
                    c.0[i] = *v;
                }
            }
            let [r, g, b, a] = c;
            // Values that are not finite count as 0.
            let clean = |v: F8| {
                let v = zero.or(v.gt(zero).not(), v);
                zero.or(v.gt(k(f32::MAX)), one.or(v.gt(one), v))
            };
            let (r, g, b) = (clean(r), clean(g), clean(b));
            let max = r.or(r.gt(g), g);
            let max = max.or(max.gt(b), b);
            let min = g.or(r.gt(g), r);
            let min = b.or(min.gt(b), min);
            let chroma = max.sub(min);
            // Hue in sectors, 0 = red, 1 = yellow, ... 5 = magenta. Where
            // chroma is 0 it is not used.
            let red = g.sub(b).div(chroma);
            let red = red.add(k(6.0)).or(zero.gt(red), red);
            let green = b.sub(r).div(chroma).add(k(2.0));
            let blue = r.sub(g).div(chroma).add(k(4.0));
            let h = green.or(max.gt(g).not(), blue);
            let h = red.or(max.gt(r).not(), h);
            let h = zero.or(k(6.0).gt(h).not(), h);
            let (mut floor, mut from, mut to) = (zero, hue(0), hue(1));
            for j in 1..6 {
                let on = k(j as f32).gt(h).not();
                floor = k(j as f32).or(on, floor);
                from = hue(j).or(on, from);
                to = hue(j + 1).or(on, to);
            }
            let f = h.sub(floor);
            let hue_size = from.mul(one.sub(f)).add(to.mul(f));
            let w = if s.threshold <= 0.0 {
                one
            } else {
                let w = chroma.div(k(s.threshold));
                one.or(w.gt(one), w)
            };
            let gray = k(s.gray_size);
            let size = gray.add(hue_size.sub(gray).mul(w));
            let size = size.or(chroma.gt(zero), gray);
            let size = size.or(a.gt(k(TRANSPARENT_EPSILON)), gray);
            let size = size.mul(k(s.scale));
            let size = zero.or(zero.gt(size), size);
            let size = k(MAX_SIZE).or(size.gt(k(MAX_SIZE)), size);
            out.copy_from_slice(&size.0[..out.len()]);
        }
    }
}

/// Eight f32, in a form the compiler turns into vectors.
#[derive(Clone, Copy)]
struct F8([f32; 8]);
/// All bits of a value or none.
#[derive(Clone, Copy)]
struct M8([u32; 8]);

macro_rules! each {
    ($i:ident => $v:expr) => {{
        let mut o = [Default::default(); 8];
        for $i in 0..8 {
            o[$i] = $v;
        }
        o
    }};
}

impl F8 {
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self(each!(i => self.0[i] + o.0[i]))
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self(each!(i => self.0[i] - o.0[i]))
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self(each!(i => self.0[i] * o.0[i]))
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        Self(each!(i => self.0[i] / o.0[i]))
    }
    #[inline(always)]
    fn gt(self, o: Self) -> M8 {
        M8(each!(i => u32::from(self.0[i] > o.0[i]).wrapping_neg()))
    }
    /// `self` where `mask` is set, else `o`.
    #[inline(always)]
    fn or(self, mask: M8, o: Self) -> Self {
        Self(each!(i => {
            let (a, b) = (self.0[i].to_bits(), o.0[i].to_bits());
            f32::from_bits(a & mask.0[i] | b & !mask.0[i])
        }))
    }
}

impl M8 {
    #[inline(always)]
    fn not(self) -> Self {
        Self(each!(i => !self.0[i]))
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
