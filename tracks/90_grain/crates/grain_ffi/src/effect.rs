//! Film grain with the controls of the "Add Grain" kind: a preset sets
//! the look, everything else scales it.
//!
//! White noise is a hash of (seed, step, channel, x, y), blurred to the
//! size of a grain and scaled back to its own strength. Nothing is stored
//! between frames, and a pixel does not depend on the size of the frame,
//! on the part drawn, or on the number of threads.

use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::{for_each_row_chunk, workers_for, DEFAULT_MIN_ELEMENTS};

/// One kind of grain.
#[derive(Clone, Copy)]
struct Look {
    /// Standard deviation at mid grey.
    strength: f32,
    /// Radius of a grain in pixels; 0 = single pixels.
    sigma: f32,
    /// R, G and B against each other.
    balance: [f32; 3],
    saturation: f32,
    /// One grain for all channels.
    mono: bool,
    /// Share of a second, coarser layer.
    clump: f32,
    softness: f32,
    aspect: f32,
    /// Shadows, midtones, highlights.
    tone: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Standard = 1,
    Fine35 = 2,
    Fast35 = 3,
    Film16 = 4,
    Film8 = 5,
    Digital = 6,
    Film65 = 7,
    Super16 = 8,
    Pushed = 9,
    Negative = 10,
    Reversal = 11,
    MonoFine = 12,
    MonoFast = 13,
    MonoPushed = 14,
    Aged = 15,
    Camera = 16,
    Phone = 17,
    Tape = 18,
    Paper = 19,
    Static = 20,
}

impl Preset {
    pub const ALL: [Self; 20] = [
        Self::Standard,
        Self::Fine35,
        Self::Fast35,
        Self::Film16,
        Self::Film8,
        Self::Digital,
        Self::Film65,
        Self::Super16,
        Self::Pushed,
        Self::Negative,
        Self::Reversal,
        Self::MonoFine,
        Self::MonoFast,
        Self::MonoPushed,
        Self::Aged,
        Self::Camera,
        Self::Phone,
        Self::Tape,
        Self::Paper,
        Self::Static,
    ];

    /// By number, from 1; anything else is the standard one.
    pub fn from_popup(v: i32) -> Self {
        Self::ALL
            .into_iter()
            .find(|p| *p as i32 == v)
            .unwrap_or(Self::Standard)
    }

    fn look(self) -> Look {
        let look = |strength, sigma, balance, saturation| Look {
            strength,
            sigma,
            balance,
            saturation,
            mono: false,
            clump: 0.0,
            softness: 0.0,
            aspect: 0.0,
            tone: [1.0; 3],
        };
        match self {
            Self::Standard => look(0.050, 0.75, [1.0, 0.9, 1.2], 0.6),
            Self::Fine35 => look(0.028, 0.55, [1.0, 0.9, 1.2], 0.5),
            Self::Fast35 => look(0.075, 0.95, [1.0, 0.9, 1.35], 0.7),
            Self::Film16 => look(0.085, 1.35, [1.0, 0.9, 1.3], 0.6),
            Self::Film8 => look(0.110, 2.20, [1.0, 0.9, 1.35], 0.6),
            Self::Digital => look(0.060, 0.0, [1.15, 0.75, 1.4], 1.0),
            Self::Film65 => look(0.018, 0.50, [1.0, 0.9, 1.15], 0.4),
            Self::Super16 => look(0.068, 1.15, [1.0, 0.9, 1.25], 0.55),
            Self::Pushed => Look {
                clump: 0.45,
                tone: [1.3, 1.0, 0.8],
                ..look(0.115, 1.20, [1.05, 0.9, 1.4], 0.8)
            },
            Self::Negative => Look {
                tone: [2.0, 1.0, 0.35],
                ..look(0.065, 0.95, [1.0, 0.9, 1.25], 0.6)
            },
            Self::Reversal => Look {
                tone: [0.35, 1.0, 2.0],
                ..look(0.065, 0.85, [1.0, 0.9, 1.2], 0.5)
            },
            Self::MonoFine => Look {
                mono: true,
                ..look(0.035, 0.60, [1.0; 3], 0.0)
            },
            Self::MonoFast => Look {
                mono: true,
                clump: 0.2,
                ..look(0.080, 1.05, [1.0; 3], 0.0)
            },
            Self::MonoPushed => Look {
                mono: true,
                clump: 0.55,
                ..look(0.135, 1.35, [1.0; 3], 0.0)
            },
            Self::Aged => Look {
                clump: 0.9,
                softness: 0.4,
                ..look(0.110, 1.80, [1.1, 0.95, 0.9], 0.3)
            },
            Self::Camera => Look {
                clump: 0.4,
                tone: [1.8, 1.0, 0.5],
                ..look(0.070, 0.45, [1.15, 0.8, 1.4], 1.1)
            },
            Self::Phone => Look {
                softness: 1.0,
                tone: [1.8, 1.0, 0.4],
                ..look(0.040, 2.60, [1.2, 0.7, 1.4], 2.2)
            },
            Self::Tape => Look {
                aspect: 1.0,
                tone: [1.4, 1.0, 0.8],
                ..look(0.060, 1.90, [1.15, 0.8, 1.25], 1.0)
            },
            Self::Paper => Look {
                mono: true,
                clump: 1.0,
                ..look(0.045, 0.90, [1.0; 3], 0.0)
            },
            Self::Static => Look {
                mono: true,
                ..look(0.300, 0.0, [1.0; 3], 0.0)
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    Film = 1,
    Multiply = 2,
    Add = 3,
    Screen = 4,
    Overlay = 5,
    SoftLight = 6,
    Darken = 7,
    Lighten = 8,
}

impl Blend {
    /// By number, from 1; anything else is film.
    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::Multiply,
            3 => Self::Add,
            4 => Self::Screen,
            5 => Self::Overlay,
            6 => Self::SoftLight,
            7 => Self::Darken,
            8 => Self::Lighten,
            _ => Self::Film,
        }
    }

    /// Colour `c` with grain `g`, whose mean is 0. They differ in where
    /// the grain is strong; all but the last two keep the mean brightness.
    #[inline(always)]
    fn apply(self, c: f32, g: f32) -> f32 {
        match self {
            // Strongest in the middle, none in clear white and full black.
            Self::Film => c + 4.0 * c.clamp(0.0, 1.0) * (1.0 - c.clamp(0.0, 1.0)) * g,
            Self::Multiply => c * (1.0 + 2.0 * g),
            Self::Add => c + g,
            Self::Screen => 1.0 - (1.0 - c) * (1.0 - 2.0 * g),
            Self::Overlay => c + 2.0 * g * c.min(1.0 - c).max(0.0),
            // The gentle end of film: leaves shadows cleaner still.
            Self::SoftLight => {
                let t = c.clamp(0.0, 1.0);
                c + 5.2 * t * t.sqrt() * (1.0 - t) * g * 0.5f32.sqrt()
            }
            Self::Darken => c + 1.7 * g.min(0.0),
            Self::Lighten => c + 1.7 * g.max(0.0),
        }
    }
}

/// 1 is the preset's own value for everything that scales it.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub preset: Preset,
    pub intensity: f32,
    pub size: f32,
    /// 0 = crisp grains, 1 = blurred ones.
    pub softness: f32,
    /// 0 = even, 1 = grains gather in patches.
    pub clump: f32,
    /// -1..1: 0 = round, + = wide, - = tall.
    pub aspect: f32,
    pub channel_intensity: [f32; 3],
    pub channel_size: [f32; 3],
    pub mono: bool,
    pub saturation: f32,
    pub tint: f32,
    pub tint_color: [f32; 3],
    pub blend: Blend,
    pub shadows: f32,
    pub midtones: f32,
    pub highlights: f32,
    /// Brightness where "midtones" counts fully.
    pub midpoint: f32,
    /// Which grain: the whole part picks it, the fraction is used by `smooth`.
    pub time: f64,
    pub smooth: bool,
    pub seed: u32,
    pub mix: f32,
    /// Position of the top left pixel, so that grain stays in place when
    /// the drawn part of a layer changes.
    pub origin: [i32; 2],
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            preset: Preset::Standard,
            intensity: 1.0,
            size: 1.0,
            softness: 0.0,
            clump: 0.0,
            aspect: 0.0,
            channel_intensity: [1.0; 3],
            channel_size: [1.0; 3],
            mono: false,
            saturation: 1.0,
            tint: 0.0,
            tint_color: [1.0, 0.8, 0.55],
            blend: Blend::Film,
            shadows: 1.0,
            midtones: 1.0,
            highlights: 1.0,
            midpoint: 0.5,
            time: 0.0,
            smooth: false,
            seed: 0,
            mix: 1.0,
            origin: [0, 0],
        }
    }
}

impl Settings {
    pub fn sanitized(self) -> Self {
        let d = Self::default();
        let f =
            |v: f32, lo: f32, hi: f32, or: f32| if v.is_finite() { v.clamp(lo, hi) } else { or };
        Self {
            intensity: f(self.intensity, 0.0, 10.0, d.intensity),
            size: f(self.size, 0.1, 10.0, d.size),
            softness: f(self.softness, 0.0, 1.0, d.softness),
            clump: f(self.clump, 0.0, 1.0, d.clump),
            aspect: f(self.aspect, -1.0, 1.0, d.aspect),
            channel_intensity: self.channel_intensity.map(|v| f(v, 0.0, 10.0, 1.0)),
            channel_size: self.channel_size.map(|v| f(v, 0.1, 10.0, 1.0)),
            saturation: f(self.saturation, 0.0, 4.0, d.saturation),
            tint: f(self.tint, 0.0, 1.0, d.tint),
            tint_color: self.tint_color.map(|v| f(v, 0.0, 1.0, 1.0)),
            shadows: f(self.shadows, 0.0, 4.0, d.shadows),
            midtones: f(self.midtones, 0.0, 4.0, d.midtones),
            highlights: f(self.highlights, 0.0, 4.0, d.highlights),
            midpoint: f(self.midpoint, 0.01, 0.99, d.midpoint),
            time: if self.time.is_finite() {
                self.time.clamp(-1e9, 1e9)
            } else {
                0.0
            },
            mix: f(self.mix, 0.0, 1.0, d.mix),
            ..self
        }
    }
}

/// Largest radius of a grain, in standard deviations of the blur.
const MAX_SIGMA: f32 = 40.0;

/// Gaussian that keeps the strength of white noise; `[1]` for no blur.
fn kernel(sigma: f32) -> Vec<f32> {
    if sigma < 0.2 {
        return vec![1.0];
    }
    let r = (3.0 * sigma).ceil() as i32;
    let k: Vec<f32> = (-r..=r)
        .map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp())
        .collect();
    let power = k.iter().map(|v| v * v).sum::<f32>().sqrt();
    k.iter().map(|v| v / power).collect()
}

#[inline(always)]
fn scramble(mut v: u32) -> u32 {
    v ^= v >> 15;
    v = v.wrapping_mul(0x2c1b_3c6d);
    v ^= v >> 12;
    v = v.wrapping_mul(0x297a_2d39);
    v ^ (v >> 15)
}

/// White noise of one row: near-Gaussian, mean 0, variance 1.
#[inline(always)]
fn white(key: u32, x0: i32, gain: f32, out: &mut [f32]) {
    const DEVIATION: f32 = 147.8;
    for (i, o) in out.iter_mut().enumerate() {
        let x = (x0 as u32).wrapping_add(i as u32);
        let v = scramble(x.wrapping_mul(0x9e37_79b1) ^ key).wrapping_add(key);
        let v = scramble(v);
        let sum = (v & 255) + (v >> 8 & 255) + (v >> 16 & 255) + (v >> 24);
        *o += (sum as i32 - 510) as f32 * (gain / DEVIATION);
    }
}

/// `out += k * src`
#[inline(always)]
fn add_scaled(out: &mut [f32], src: &[f32], k: f32) {
    for (o, s) in out.iter_mut().zip(src) {
        *o += k * s;
    }
}

/// How one channel's grain is made.
struct Field {
    channel: u32,
    kx: Vec<f32>,
    ky: Vec<f32>,
    /// Flattens the peaks, which gives grains an edge; 0 = none.
    crisp: f32,
    gain: f32,
}

/// The two noise steps to add up, with their weights: their squares sum
/// to 1, so the grain is equally strong at all times.
fn steps(s: &Settings) -> [(i64, f32); 2] {
    let step = s.time.floor();
    if !s.smooth {
        return [(step as i64, 1.0), (0, 0.0)];
    }
    let angle = (s.time - step) as f32 * std::f32::consts::FRAC_PI_2;
    [(step as i64, angle.cos()), (step as i64 + 1, angle.sin())]
}

impl Field {
    fn new(channel: u32, sigma: f32, s: &Settings) -> Self {
        // Softer grain is also a little wider.
        let sigma = (sigma * (1.0 + 0.6 * s.softness)).min(MAX_SIGMA);
        // The size is that of the longer side, the shorter one goes
        // down to a quarter.
        let short = 1.0 - 0.75 * s.aspect.abs();
        let (sx, sy) = if s.aspect >= 0.0 {
            (sigma, sigma * short)
        } else {
            (sigma * short, sigma)
        };
        let crisp = if sigma < 0.2 {
            0.0
        } else {
            0.35 * (1.0 - s.softness)
        };
        // Strength lost by the flattening, for a normal distribution.
        let (mut power, mut weight) = (0.0f32, 0.0f32);
        for i in -400..=400 {
            let x = i as f32 * 0.01;
            let p = (-0.5 * x * x).exp();
            let y = x / (1.0 + crisp * x * x).sqrt();
            power += p * y * y;
            weight += p;
        }
        Self {
            channel,
            kx: kernel(sx),
            ky: kernel(sy),
            crisp,
            gain: (weight / power).sqrt(),
        }
    }

    /// Grain of `rows` rows from `y0` (in noise coordinates), mean 0 and
    /// variance 1.
    #[inline(always)]
    fn rows(&self, s: &Settings, y0: i32, rows: usize, w: usize, out: &mut [f32]) {
        let (rx, ry) = (self.kx.len() / 2, self.ky.len() / 2);
        let mut line = vec![0.0f32; w + 2 * rx];
        let mut across = vec![0.0f32; (rows + 2 * ry) * w];
        for (j, dst) in across.chunks_exact_mut(w).enumerate() {
            let y = y0.wrapping_add(j as i32).wrapping_sub(ry as i32);
            line.fill(0.0);
            for (step, gain) in steps(s) {
                if gain != 0.0 {
                    let mut key = scramble(s.seed ^ 0x5a17_9e3d);
                    for v in [step as u32, self.channel, y as u32] {
                        key = scramble(
                            key.wrapping_mul(31)
                                .wrapping_add(v)
                                .wrapping_mul(0x85eb_ca6b),
                        );
                    }
                    white(key, s.origin[0].wrapping_sub(rx as i32), gain, &mut line);
                }
            }
            for (k, &kw) in self.kx.iter().enumerate() {
                add_scaled(dst, &line[k..k + w], kw);
            }
        }
        out.fill(0.0);
        for (y, dst) in out.chunks_exact_mut(w).enumerate() {
            for (k, &kw) in self.ky.iter().enumerate() {
                add_scaled(dst, &across[(y + k) * w..][..w], kw);
            }
            if self.crisp > 0.0 {
                for v in dst.iter_mut() {
                    *v = self.gain * *v / (1.0 + self.crisp * *v * *v).sqrt();
                }
            }
        }
    }
}

/// What does not depend on the pixel.
struct Mixer {
    strength: [f32; 3],
    saturation: f32,
    tint: [f32; 3],
}

impl Mixer {
    #[inline(always)]
    fn pixel(&self, s: &Settings, blend: Blend, p: [f32; 4], grain: [f32; 3]) -> [f32; 4] {
        let luma = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).clamp(0.0, 1.0);
        // Shadows -> midtones -> highlights, without a corner.
        let below = (luma / s.midpoint).min(1.0);
        let above = ((luma - s.midpoint) / (1.0 - s.midpoint)).max(0.0);
        let ease = |t: f32| t * t * (3.0 - 2.0 * t);
        let tone = s.shadows
            + (s.midtones - s.shadows) * ease(below)
            + (s.highlights - s.midtones) * ease(above);
        let grey = (grain[0] + grain[1] + grain[2]) * (1.0 / 3.0);
        let mut out = p;
        for c in 0..3 {
            let g = grey + (grain[c] - grey) * self.saturation;
            let g = g * self.strength[c] * self.tint[c] * tone;
            let v = blend.apply(p[c], g);
            // Grain never leaves the range of the picture, HDR stays HDR.
            let v = v.clamp(p[c].min(0.0), p[c].max(1.0));
            out[c] = p[c] + (v - p[c]) * s.mix;
        }
        out
    }
}

pub fn render(settings: Settings, input: Image) -> Image {
    let workers = workers_for(input.width * input.height, DEFAULT_MIN_ELEMENTS, 64);
    render_with_workers(settings, input, workers)
}

pub fn render_with_workers(settings: Settings, mut img: Image, workers: usize) -> Image {
    let mut s = settings.sanitized();
    let look = s.preset.look();
    // From here on `s` holds the result of preset and settings together.
    s.mono |= look.mono;
    s.clump = (s.clump + look.clump).min(1.0);
    s.softness = (s.softness + look.softness).min(1.0);
    s.aspect = (s.aspect + look.aspect).clamp(-1.0, 1.0);
    s.shadows *= look.tone[0];
    s.midtones *= look.tone[1];
    s.highlights *= look.tone[2];
    let s = s;
    // One grain for all channels is grey: no balance between them either.
    let own = |c: usize| {
        if s.mono {
            1.0
        } else {
            look.balance[c] * s.channel_intensity[c]
        }
    };
    let strength: [f32; 3] = std::array::from_fn(|c| look.strength * s.intensity * own(c));
    let (w, h) = (img.width, img.height);
    if w * h == 0 || s.mix == 0.0 || strength == [0.0; 3] {
        return img;
    }
    let mixer = Mixer {
        strength,
        // A tinted grain has that one colour.
        saturation: look.saturation * s.saturation * (1.0 - s.tint),
        tint: {
            let top = s.tint_color.iter().fold(1e-3f32, |a, &b| a.max(b));
            s.tint_color.map(|v| 1.0 + (v / top - 1.0) * s.tint)
        },
    };
    // Presets of single pixels stay so until they are enlarged.
    let sigma = |size: f32| match look.sigma {
        0.0 if size <= 1.0 => 0.0,
        0.0 => 0.6 * size,
        v => v * size,
    };
    let channels = if s.mono { 1 } else { 3 };
    // The coarse layer's share; the squares of both shares sum to 1, so
    // the strength stays.
    let coarse = 0.75 * s.clump;
    let fine = (1.0 - coarse * coarse).sqrt();
    let fields: Vec<Field> = (0..if coarse > 0.0 { 2 } else { 1 })
        .flat_map(|layer| (0..channels).map(move |c| (layer, c)))
        .map(|(layer, c)| {
            let own = if s.mono { 1.0 } else { s.channel_size[c] };
            let sigma = sigma(s.size * own);
            let sigma = if layer == 0 {
                sigma
            } else {
                3.5 * sigma.max(0.5)
            };
            Field::new((layer * 8 + c) as u32, sigma, &s)
        })
        .collect();
    let strip = fields.iter().map(|f| f.ky.len()).max().unwrap_or(1).max(32);
    for_each_row_chunk(&mut img.pixels, w, workers, |y0, chunk| {
        ae_plugin_kit::simd::with_avx2(|| {
            let mut planes = vec![0.0f32; fields.len() * strip * w];
            for (k, part) in chunk.chunks_mut(strip * w).enumerate() {
                let y = s.origin[1].wrapping_add((y0 + k * strip) as i32);
                for (f, plane) in fields.iter().zip(planes.chunks_exact_mut(strip * w)) {
                    f.rows(&s, y, part.len() / w, w, &mut plane[..part.len()]);
                }
                let (first, second) = planes.split_at_mut(channels * strip * w);
                for (a, b) in first
                    .chunks_exact_mut(strip * w)
                    .zip(second.chunks_exact(strip * w))
                {
                    for (a, b) in a[..part.len()].iter_mut().zip(b) {
                        *a = fine * *a + coarse * b;
                    }
                }
                let plane =
                    |c: usize| &planes[if s.mono { 0 } else { c } * strip * w..][..part.len()];
                let (r, g, b) = (plane(0), plane(1), plane(2));
                // One loop per mode, each without a choice inside.
                macro_rules! go {
                    ($($mode:ident)*) => { match s.blend { $(Blend::$mode => {
                        for (((p, &r), &g), &b) in part.iter_mut().zip(r).zip(g).zip(b) {
                            *p = mixer.pixel(&s, Blend::$mode, *p, [r, g, b]);
                        }
                    })* } };
                }
                go!(Film Multiply Add Screen Overlay SoftLight Darken Lighten);
            }
        })
    });
    img
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 240;
    const H: usize = 160;

    fn flat(v: f32, a: f32) -> Image {
        Image::new(W, H, vec![[v, v, v, a]; W * H])
    }

    /// Mean and standard deviation of a channel's change.
    fn stats(a: &Image, b: &Image, c: usize) -> (f32, f32) {
        let d: Vec<f32> = a
            .pixels
            .iter()
            .zip(&b.pixels)
            .map(|(p, q)| q[c] - p[c])
            .collect();
        let mean = d.iter().sum::<f32>() / d.len() as f32;
        (
            mean,
            (d.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / d.len() as f32).sqrt(),
        )
    }

    fn green(s: Settings, v: f32) -> (f32, f32) {
        stats(&flat(v, 1.0), &render(s, flat(v, 1.0)), 1)
    }

    fn mono() -> Settings {
        Settings {
            mono: true,
            ..Settings::default()
        }
    }

    #[test]
    fn strength_does_not_depend_on_size_shape_softness_or_time() {
        for (size, softness, aspect, time, smooth) in [
            (1.0, 0.0, 0.0, 0.0, false),
            (0.1, 0.0, 0.0, 3.0, false),
            (2.5, 0.0, 0.0, 0.0, false),
            (2.5, 1.0, 0.0, 0.0, false),
            (2.5, 0.5, 1.0, 0.0, false),
            (2.5, 0.5, -1.0, 0.0, false),
            (1.0, 0.0, 0.0, 7.5, true),
            (1.0, 0.0, 0.0, 7.1, true),
        ] {
            // Patches make the mean of a small picture wander more.
            for clump in [0.0, 1.0] {
                let s = Settings {
                    size: if clump > 0.0 { 1.0 } else { size },
                    softness,
                    aspect,
                    time,
                    smooth,
                    clump,
                    ..mono()
                };
                let (_, dev) = green(s, 0.5);
                assert!(
                    (dev - 0.05).abs() < 0.007,
                    "{size} {softness} {aspect} {time} {clump}: {dev}"
                );
            }
            let s = Settings {
                size,
                softness,
                aspect,
                time,
                smooth,
                ..mono()
            };
            let (mean, dev) = green(s, 0.5);
            assert!(
                (dev - 0.05).abs() < 0.007,
                "{size} {softness} {aspect} {time}: {dev}"
            );
            assert!(
                mean.abs() < 0.008,
                "{size} {softness} {aspect} {time}: mean {mean}"
            );
        }
    }

    #[test]
    fn size_and_aspect_shape_the_grain() {
        // How alike neighbours at a distance are.
        let alike = |s: Settings, dx: usize, dy: usize| {
            let img = render(s, flat(0.5, 1.0));
            let at = |x: usize, y: usize| img.pixels[y * W + x][1] - 0.5;
            let (mut ab, mut aa) = (0.0, 0.0);
            for y in 0..H - dy {
                for x in 0..W - dx {
                    ab += at(x, y) * at(x + dx, y + dy);
                    aa += at(x, y) * at(x, y);
                }
            }
            ab / aa
        };
        let of = |size, aspect| Settings {
            size,
            aspect,
            ..mono()
        };
        assert!(alike(of(0.1, 0.0), 1, 0).abs() < 0.03);
        assert!(alike(of(4.0, 0.0), 2, 0) > alike(of(1.0, 0.0), 2, 0) + 0.3);
        assert!(alike(of(3.0, 1.0), 3, 0) > alike(of(3.0, 1.0), 0, 3) + 0.2);
        assert!(alike(of(3.0, -1.0), 0, 3) > alike(of(3.0, -1.0), 3, 0) + 0.2);
    }

    #[test]
    fn the_same_for_any_threads_and_any_part_of_the_layer() {
        for size in [1.0, 6.0] {
            let s = Settings {
                size,
                ..Settings::default()
            };
            let one = render_with_workers(s, flat(0.5, 1.0), 1);
            assert_eq!(one.pixels, render_with_workers(s, flat(0.5, 1.0), 7).pixels);
            let moved = render(
                Settings {
                    origin: [-30, 17],
                    ..s
                },
                flat(0.5, 1.0),
            );
            for y in 0..H - 17 {
                for x in 30..W {
                    assert_eq!(
                        moved.pixels[y * W + x],
                        one.pixels[(y + 17) * W + x - 30],
                        "{x} {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn steps_seeds_and_smooth_change() {
        let at = |time: f64, smooth: bool, seed: u32| {
            render(
                Settings {
                    time,
                    smooth,
                    seed,
                    ..Settings::default()
                },
                flat(0.5, 1.0),
            )
        };
        assert_eq!(at(3.0, false, 0).pixels, at(3.9, false, 0).pixels);
        assert_ne!(at(3.0, false, 0).pixels, at(4.0, false, 0).pixels);
        assert_ne!(at(3.0, false, 0).pixels, at(3.0, false, 1).pixels);
        // Smooth: passes through the same grain, in small steps.
        assert_eq!(at(3.0, true, 0).pixels, at(3.0, false, 0).pixels);
        let small = stats(&at(3.0, true, 0), &at(3.05, true, 0), 1).1;
        let large = stats(&at(3.0, true, 0), &at(4.0, true, 0), 1).1;
        assert!(small < 0.2 * large, "{small} {large}");
    }

    #[test]
    fn tone_channels_and_colour() {
        // Film leaves black and white alone, "add" does not.
        assert_eq!(green(mono(), 0.0).1, 0.0);
        assert_eq!(green(mono(), 1.0).1, 0.0);
        assert!(
            green(
                Settings {
                    blend: Blend::Add,
                    ..mono()
                },
                1.0
            )
            .1 > 0.01
        );
        let add = Settings {
            blend: Blend::Add,
            ..mono()
        };
        assert_eq!(
            green(
                Settings {
                    shadows: 0.0,
                    ..add
                },
                0.0
            )
            .1,
            0.0
        );
        assert_eq!(
            green(
                Settings {
                    midtones: 0.0,
                    ..add
                },
                0.5
            )
            .1,
            0.0
        );
        assert!(
            green(
                Settings {
                    highlights: 0.0,
                    ..add
                },
                1.0
            )
            .1 < 1e-6
        );
        // One grain for all channels is grey.
        let grey = render(mono(), flat(0.5, 1.0));
        assert!(grey.pixels.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
        // A channel can be switched off.
        let s = Settings {
            channel_intensity: [1.0, 0.0, 1.0],
            ..Settings::default()
        };
        assert_eq!(green(s, 0.5).1, 0.0);
        // Full tint with red: no grain in green.
        let s = Settings {
            tint: 1.0,
            tint_color: [1.0, 0.0, 0.0],
            ..Settings::default()
        };
        assert!(green(s, 0.5).1 < 1e-6);
    }

    #[test]
    fn every_preset_and_mode_is_its_own() {
        let show = |s: Settings| {
            let img = Image::new(
                W,
                H,
                (0..W * H)
                    .map(|i| {
                        let v = (i % W) as f32 / W as f32;
                        [v, v, v, 1.0]
                    })
                    .collect(),
            );
            (img.clone(), render(s, img))
        };
        let mut seen: Vec<Vec<[f32; 4]>> = Vec::new();
        for (k, preset) in Preset::ALL.into_iter().enumerate() {
            assert_eq!(Preset::from_popup(k as i32 + 1), preset);
            let (a, b) = show(Settings {
                preset,
                ..Settings::default()
            });
            let (_, dev) = stats(&a, &b, 1);
            assert!((0.004..0.3).contains(&dev), "{preset:?}: {dev}");
            assert!(!seen.contains(&b.pixels), "{preset:?}");
            seen.push(b.pixels);
        }
        for k in 1..=8 {
            let blend = Blend::from_popup(k);
            assert_eq!(blend as i32, k);
            let (a, b) = show(Settings {
                blend,
                preset: Preset::Film16,
                ..Settings::default()
            });
            let (mean, dev) = stats(&a, &b, 1);
            assert!(dev > 0.01, "{blend:?}");
            match blend {
                Blend::Darken => assert!(mean < -0.02),
                Blend::Lighten => assert!(mean > 0.02),
                _ => assert!(mean.abs() < 0.01, "{blend:?} {mean}"),
            }
        }
        assert_eq!(Preset::from_popup(0), Preset::Standard);
        assert_eq!(Preset::from_popup(21), Preset::Standard);
    }

    #[test]
    fn no_grain_is_the_input_and_alpha_stays() {
        let img = flat(0.4, 0.3);
        for s in [
            Settings {
                intensity: 0.0,
                ..mono()
            },
            Settings { mix: 0.0, ..mono() },
        ] {
            assert_eq!(render(s, img.clone()).pixels, img.pixels);
        }
        let out = render(
            Settings {
                intensity: 10.0,
                blend: Blend::Add,
                ..mono()
            },
            img,
        );
        assert!(out
            .pixels
            .iter()
            .all(|p| p[3] == 0.3 && (0.0..=1.0).contains(&p[1])));
    }

    #[test]
    fn broken_numbers_do_not_get_through() {
        let nan = f32::NAN;
        let s = Settings {
            intensity: nan,
            size: nan,
            softness: nan,
            aspect: nan,
            channel_size: [nan; 3],
            midpoint: nan,
            time: f64::INFINITY,
            mix: nan,
            saturation: nan,
            ..Settings::default()
        };
        assert!(render(s, flat(0.5, 1.0))
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }
}
