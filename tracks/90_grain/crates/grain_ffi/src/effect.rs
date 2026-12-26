//! Film grain with the controls of the "Add Grain" kind: a preset sets
//! the look, everything else scales it.
//!
//! White noise is a hash of (seed, step, channel, x, y), blurred to the
//! size of a grain and scaled back to its own strength. Nothing is stored
//! between frames, and a pixel does not depend on the size of the frame,
//! on the part drawn, or on the number of threads.

use ae_plugin_kit::host_pixels;
use ae_plugin_kit::image::Image;
#[cfg(target_arch = "x86_64")]
use ae_plugin_kit::parallel::par_rows;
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

/// Of the sum of four random bytes.
const DEVIATION: f32 = 147.8;

/// White noise of one row: near-Gaussian, mean 0, variance 1.
#[inline(always)]
fn white(key: u32, x0: i32, gain: f32, out: &mut [f32]) {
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

    /// Which noise a row has.
    #[inline(always)]
    fn key(&self, s: &Settings, step: i64, y: i32) -> u32 {
        let mut key = scramble(s.seed ^ 0x5a17_9e3d);
        for v in [step as u32, self.channel, y as u32] {
            key = scramble(
                key.wrapping_mul(31)
                    .wrapping_add(v)
                    .wrapping_mul(0x85eb_ca6b),
            );
        }
        key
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
                    let key = self.key(s, step, y);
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

/// Everything about the grain that the whole frame shares.
struct Grain {
    /// Preset and settings together.
    s: Settings,
    mixer: Mixer,
    /// One per channel, then the coarse layer's.
    fields: Vec<Field>,
    channels: usize,
    /// Of the fine and the coarse layer.
    shares: [f32; 2],
}

impl Grain {
    /// `None` if there is no grain to see.
    fn new(settings: Settings) -> Option<Self> {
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
        if s.mix == 0.0 || strength == [0.0; 3] {
            return None;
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
        Some(Self {
            s,
            mixer,
            fields,
            channels,
            shares: [fine, coarse],
        })
    }
}

pub fn render(settings: Settings, input: Image) -> Image {
    let workers = workers_for(input.width * input.height, DEFAULT_MIN_ELEMENTS, 64);
    render_with_workers(settings, input, workers)
}

pub fn render_with_workers(settings: Settings, mut img: Image, workers: usize) -> Image {
    let (w, h) = (img.width, img.height);
    let grain = match Grain::new(settings) {
        Some(grain) if w * h > 0 => grain,
        _ => return img,
    };
    let Grain {
        s,
        mixer,
        fields,
        channels,
        shares: [fine, coarse],
    } = &grain;
    let (channels, fine, coarse) = (*channels, *fine, *coarse);
    let strip = fields.iter().map(|f| f.ky.len()).max().unwrap_or(1).max(32);
    for_each_row_chunk(&mut img.pixels, w, workers, |y0, chunk| {
        ae_plugin_kit::simd::with_avx2(|| {
            let mut planes = vec![0.0f32; fields.len() * strip * w];
            for (k, part) in chunk.chunks_mut(strip * w).enumerate() {
                let y = s.origin[1].wrapping_add((y0 + k * strip) as i32);
                for (f, plane) in fields.iter().zip(planes.chunks_exact_mut(strip * w)) {
                    f.rows(s, y, part.len() / w, w, &mut plane[..part.len()]);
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
                            *p = mixer.pixel(s, Blend::$mode, *p, [r, g, b]);
                        }
                    })* } };
                }
                go!(Film Multiply Add Screen Overlay SoftLight Darken Lighten);
            }
        })
    });
    img
}

/// [`render`] from a premultiplied BGRA8 frame straight into another one, the
/// bytes that decoding, rendering and encoding give.
pub fn render_bgra8(
    settings: Settings,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    (w, h): (usize, usize),
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, 64);
        let Some(grain) = Grain::new(settings) else {
            par_rows(dst, dst_stride, 64, workers, |y0, rows| {
                for (y, row) in (y0..h).zip(rows.chunks_mut(dst_stride)) {
                    let from = src[y * src_stride..][..w * 4].chunks_exact(4);
                    for (to, p) in row[..w * 4].chunks_exact_mut(4).zip(from) {
                        // A transparent pixel has no colour.
                        let p: [u8; 4] = p.try_into().expect("four bytes");
                        to.copy_from_slice(&if p[3] == 0 { [0; 4] } else { p });
                    }
                }
            });
            return;
        };
        // A block starts with the blurred rows above it, which its neighbour
        // makes too: not worth much for more than a few radii.
        let reach = grain.fields.iter().map(|f| f.ky.len()).max().unwrap_or(1);
        let block = (8 * reach).max(32).min(h.div_ceil(workers));
        par_rows(dst, dst_stride, block, workers, |y0, rows| {
            // SAFETY: AVX2 is present.
            unsafe { avx2::block(&grain, src, src_stride, (y0, w, h), rows, dst_stride) }
        });
        return;
    }
    let img = host_pixels::decode_bgra8(src, src_stride, w, h);
    host_pixels::encode_bgra8(&render(settings, img), dst, dst_stride);
}

/// `c / 255 == c * UNIT[0] + c * UNIT[1]` in f32 for every byte `c`: the first
/// product is exact, so there is one rounding, as in the division.
#[cfg(any(test, target_arch = "x86_64"))]
const UNIT: [f32; 2] = [0.003_921_509, 5.983839e-8];

/// The arithmetic of [`Field::rows`] and [`Mixer::pixel`], value by value, with
/// the blurred rows kept while the frame goes down. Designed in
/// `blood/effects/90_grain/grain.blood`.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Blend, Field, Grain, Settings, UNIT};
    use std::arch::x86_64::*;

    impl Field {
        fn then(&self, shares: [f32; 2]) -> Then {
            Then {
                crisp: self.crisp,
                gain: self.gain,
                shares,
            }
        }
    }

    /// The rows of one field that are blurred along x, as many as the blur
    /// along y needs for `strip` rows.
    struct Ring {
        /// Row length, a multiple of 8.
        w: usize,
        count: usize,
        rows: Vec<f32>,
        line: Vec<f32>,
        /// The rows from this one on are still to be made.
        next: usize,
        window: Vec<*const f32>,
    }

    impl Ring {
        fn new(f: &Field, w: usize, strip: usize) -> Self {
            let count = f.ky.len() - 1 + strip;
            Self {
                w,
                count,
                rows: vec![0.0; count * w],
                line: vec![0.0; w + f.kx.len() + 7],
                next: 0,
                window: Vec::with_capacity(count),
            }
        }

        /// Makes the rows up to `end`, counted from the first the block needs,
        /// which is row `y0` of the noise.
        #[target_feature(enable = "avx2")]
        unsafe fn fill(&mut self, f: &Field, s: &Settings, y0: i32, end: usize) {
            let x0 = s.origin[0].wrapping_sub((f.kx.len() / 2) as i32);
            while self.next < end {
                let y = y0.wrapping_add(self.next as i32);
                let dst = &mut self.rows[self.next % self.count * self.w..][..self.w];
                let sharp = f.kx.len() == 1;
                let line = if sharp {
                    &mut dst[..]
                } else {
                    &mut self.line[..]
                };
                let mut first = true;
                for (step, gain) in super::steps(s) {
                    if gain != 0.0 {
                        white(f.key(s, step, y), x0, gain, first, line);
                        first = false;
                    }
                }
                if first {
                    line.fill(0.0);
                }
                if !sharp {
                    let taps = |k: usize| self.line.as_ptr().add(k);
                    blur::<PLAIN>(taps, &f.kx, f.then([0.0; 2]), dst);
                }
                self.next += 1;
            }
        }
    }

    /// See [`super::white`]; `first`: the noise replaces what is in `out`. A
    /// rest of less than 8 values is left out.
    #[target_feature(enable = "avx2")]
    unsafe fn white(key: u32, x0: i32, gain: f32, first: bool, out: &mut [f32]) {
        const STEP: u32 = 0x9e37_79b1;
        #[inline(always)]
        unsafe fn scramble(v: __m256i) -> __m256i {
            let v = _mm256_xor_si256(v, _mm256_srli_epi32::<15>(v));
            let v = _mm256_mullo_epi32(v, _mm256_set1_epi32(0x2c1b_3c6d));
            let v = _mm256_xor_si256(v, _mm256_srli_epi32::<12>(v));
            let v = _mm256_mullo_epi32(v, _mm256_set1_epi32(0x297a_2d39));
            _mm256_xor_si256(v, _mm256_srli_epi32::<15>(v))
        }
        let x: [u32; 8] = std::array::from_fn(|i| (x0 as u32).wrapping_add(i as u32));
        let mut x = _mm256_loadu_si256(x.map(|x| x.wrapping_mul(STEP)).as_ptr().cast());
        let step = _mm256_set1_epi32(STEP.wrapping_mul(8) as i32);
        let key = _mm256_set1_epi32(key as i32);
        let gain = _mm256_set1_ps(gain / super::DEVIATION);
        for out in out.chunks_exact_mut(8) {
            let v = scramble(_mm256_xor_si256(x, key));
            let v = scramble(_mm256_add_epi32(v, key));
            x = _mm256_add_epi32(x, step);
            // The sum of the four bytes.
            let v = _mm256_maddubs_epi16(v, _mm256_set1_epi8(1));
            let v = _mm256_madd_epi16(v, _mm256_set1_epi16(1));
            let v = _mm256_sub_epi32(v, _mm256_set1_epi32(510));
            let v = _mm256_mul_ps(_mm256_cvtepi32_ps(v), gain);
            let v = if first {
                v
            } else {
                _mm256_add_ps(_mm256_loadu_ps(out.as_ptr()), v)
            };
            _mm256_storeu_ps(out.as_mut_ptr(), v);
        }
    }

    /// What happens to a blurred value.
    #[derive(Clone, Copy)]
    struct Then {
        crisp: f32,
        gain: f32,
        /// Of what is there already and of this.
        shares: [f32; 2],
    }

    /// Nothing at all.
    const PLAIN: u8 = 0;
    /// Sharpened by `crisp` and `gain`.
    const CRISP: u8 = 1;
    /// Plain or sharpened, then mixed with what `out` holds.
    const OVER: u8 = 2;

    impl Then {
        #[inline(always)]
        unsafe fn finish<const THEN: u8>(&self, mut v: __m256, to: *mut f32) {
            let k = _mm256_set1_ps;
            if THEN == CRISP || (THEN == OVER && self.crisp > 0.0) {
                let crisp = _mm256_mul_ps(_mm256_mul_ps(k(self.crisp), v), v);
                let root = _mm256_sqrt_ps(_mm256_add_ps(k(1.0), crisp));
                v = _mm256_div_ps(_mm256_mul_ps(k(self.gain), v), root);
            }
            if THEN == OVER {
                let below = _mm256_mul_ps(k(self.shares[0]), _mm256_loadu_ps(to));
                v = _mm256_add_ps(below, _mm256_mul_ps(k(self.shares[1]), v));
            }
            _mm256_storeu_ps(to, v);
        }
    }

    /// `out[x] = sum of taps(k)[x] * kernel[k]`, in the order of k.
    #[inline(always)]
    unsafe fn blur<const THEN: u8>(
        taps: impl Fn(usize) -> *const f32,
        kernel: &[f32],
        then: Then,
        out: &mut [f32],
    ) {
        let n = out.len();
        let out = out.as_mut_ptr();
        let mut x = 0;
        while x + 64 <= n {
            let mut sum = [_mm256_setzero_ps(); 8];
            for (k, kw) in kernel.iter().enumerate() {
                let from = taps(k).add(x);
                let kw = _mm256_set1_ps(*kw);
                for (i, sum) in sum.iter_mut().enumerate() {
                    let v = _mm256_loadu_ps(from.add(8 * i));
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(kw, v));
                }
            }
            for (i, sum) in sum.into_iter().enumerate() {
                then.finish::<THEN>(sum, out.add(x + 8 * i));
            }
            x += 64;
        }
        while x + 8 <= n {
            let mut sum = _mm256_setzero_ps();
            for (k, kw) in kernel.iter().enumerate() {
                let v = _mm256_loadu_ps(taps(k).add(x));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_set1_ps(*kw), v));
            }
            then.finish::<THEN>(sum, out.add(x));
            x += 8;
        }
    }

    /// Grain of `rows` rows of a field into `out`, over the finer one if there
    /// are shares.
    #[target_feature(enable = "avx2")]
    unsafe fn down(
        f: &Field,
        ring: &mut Ring,
        from: usize,
        rows: usize,
        shares: Option<[f32; 2]>,
        out: &mut [f32],
    ) {
        let (count, w) = (ring.count, ring.w);
        ring.window.clear();
        for y in from..from + rows + f.ky.len() - 1 {
            let row = &ring.rows[y % count * w..][..w];
            ring.window.push(row.as_ptr());
        }
        // Column by column, so that high kernels find their rows in the cache.
        const COLUMN: usize = 64;
        let then = f.then(shares.unwrap_or_default());
        for x in (0..w).step_by(COLUMN) {
            let n = COLUMN.min(w - x);
            for y in 0..rows {
                let window = &ring.window[y..][..f.ky.len()];
                let taps = |k: usize| window.get_unchecked(k).add(x);
                let out = &mut out[y * w + x..][..n];
                if shares.is_some() {
                    blur::<OVER>(taps, &f.ky, then, out);
                } else if f.crisp > 0.0 {
                    blur::<CRISP>(taps, &f.ky, then, out);
                } else {
                    blur::<PLAIN>(taps, &f.ky, then, out);
                }
            }
        }
    }

    /// The rows from `y0` on, `dst` holding only them.
    ///
    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn block(
        grain: &Grain,
        src: &[u8],
        src_stride: usize,
        (y0, w, h): (usize, usize, usize),
        dst: &mut [u8],
        dst_stride: usize,
    ) {
        let (s, fields) = (&grain.s, &grain.fields);
        let wide = w.next_multiple_of(8);
        let reach = fields.iter().map(|f| f.ky.len()).max().unwrap_or(1);
        // More rows at once only pay when their windows leave the cache.
        let strip = (reach / 4).clamp(1, 8);
        let mut rings: Vec<Ring> = fields.iter().map(|f| Ring::new(f, wide, strip)).collect();
        let mut planes = vec![0.0f32; grain.channels * strip * wide];
        let rows = (h - y0).min(dst.len().div_ceil(dst_stride));
        for from in (0..rows).step_by(strip) {
            let n = strip.min(rows - from);
            for (i, (f, ring)) in fields.iter().zip(&mut rings).enumerate() {
                let ry = f.ky.len() / 2;
                let first = s.origin[1].wrapping_add(y0 as i32).wrapping_sub(ry as i32);
                ring.fill(f, s, first, from + n + 2 * ry);
                let shares = (i >= grain.channels).then_some(grain.shares);
                let plane = &mut planes[i % grain.channels * strip * wide..][..strip * wide];
                down(f, ring, from, n, shares, plane);
            }
            for y in from..from + n {
                let plane = |c: usize| {
                    let c = if s.mono { 0 } else { c };
                    &planes[(c * strip + y - from) * wide..][..wide]
                };
                let planes = [plane(0), plane(1), plane(2)];
                let from = &src[(y0 + y) * src_stride..][..w * 4];
                let to = &mut dst[y * dst_stride..][..w * 4];
                // One loop per mode, each without a choice inside.
                macro_rules! go {
                    ($($mode:ident)*) => { match s.blend { $(
                        Blend::$mode => mix::<{ Blend::$mode as u8 }>(grain, planes, from, to),
                    )* } };
                }
                go!(Film Multiply Add Screen Overlay SoftLight Darken Lighten);
            }
        }
    }

    #[inline(always)]
    unsafe fn clamp01(v: __m256) -> __m256 {
        _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(1.0))
    }

    /// See [`Blend::apply`]; `t` is `c` within 0..=1.
    #[inline(always)]
    unsafe fn apply<const MODE: u8>(c: __m256, t: __m256, g: __m256) -> __m256 {
        let k = |v: f32| _mm256_set1_ps(v);
        let one = k(1.0);
        let twice = _mm256_mul_ps(k(2.0), g);
        const MULTIPLY: u8 = Blend::Multiply as u8;
        const ADD: u8 = Blend::Add as u8;
        const SCREEN: u8 = Blend::Screen as u8;
        const OVERLAY: u8 = Blend::Overlay as u8;
        const SOFT_LIGHT: u8 = Blend::SoftLight as u8;
        const DARKEN: u8 = Blend::Darken as u8;
        const LIGHTEN: u8 = Blend::Lighten as u8;
        match MODE {
            MULTIPLY => _mm256_mul_ps(c, _mm256_add_ps(one, twice)),
            ADD => _mm256_add_ps(c, g),
            SCREEN => {
                let rest = _mm256_mul_ps(_mm256_sub_ps(one, c), _mm256_sub_ps(one, twice));
                _mm256_sub_ps(one, rest)
            }
            OVERLAY => {
                let room = _mm256_min_ps(c, _mm256_sub_ps(one, c));
                let room = _mm256_max_ps(room, _mm256_setzero_ps());
                _mm256_add_ps(c, _mm256_mul_ps(twice, room))
            }
            SOFT_LIGHT => {
                let v = _mm256_mul_ps(_mm256_mul_ps(k(5.2), t), _mm256_sqrt_ps(t));
                let v = _mm256_mul_ps(_mm256_mul_ps(v, _mm256_sub_ps(one, t)), g);
                _mm256_add_ps(c, _mm256_mul_ps(v, k(0.5f32.sqrt())))
            }
            DARKEN => _mm256_add_ps(c, _mm256_mul_ps(k(1.7), _mm256_min_ps(g, k(0.0)))),
            LIGHTEN => _mm256_add_ps(c, _mm256_mul_ps(k(1.7), _mm256_max_ps(g, k(0.0)))),
            _ => {
                let v = _mm256_mul_ps(_mm256_mul_ps(k(4.0), t), _mm256_sub_ps(one, t));
                _mm256_add_ps(c, _mm256_mul_ps(v, g))
            }
        }
    }

    /// [`super::Mixer::pixel`] for one row.
    #[target_feature(enable = "avx2")]
    unsafe fn mix<const MODE: u8>(grain: &Grain, planes: [&[f32]; 3], src: &[u8], dst: &mut [u8]) {
        let (s, m) = (&grain.s, &grain.mixer);
        let simple = s.shadows == 1.0
            && s.midtones == 1.0
            && s.highlights == 1.0
            && m.tint == [1.0; 3]
            && s.mix == 1.0;
        let whole = src.len() / 32 * 32;
        for x in (0..whole).step_by(32) {
            let grains = planes.map(|p| _mm256_loadu_ps(p.as_ptr().add(x / 4)));
            let px = _mm256_loadu_si256(src.as_ptr().add(x).cast());
            let px = eight::<MODE>(grain, simple, px, grains);
            _mm256_storeu_si256(dst.as_mut_ptr().add(x).cast(), px);
        }
        if whole < src.len() {
            let mut part = [0u8; 32];
            let n = src.len() - whole;
            part[..n].copy_from_slice(&src[whole..]);
            let grains = planes.map(|p| _mm256_loadu_ps(p[whole / 4..][..8].as_ptr()));
            let px = _mm256_loadu_si256(part.as_ptr().cast());
            let px = eight::<MODE>(grain, simple, px, grains);
            _mm256_storeu_si256(part.as_mut_ptr().cast(), px);
            dst[whole..].copy_from_slice(&part[..n]);
        }
    }

    /// `simple`: all factors but the strength are 1.
    #[inline(always)]
    unsafe fn eight<const MODE: u8>(
        grain: &Grain,
        simple: bool,
        px: __m256i,
        grains: [__m256; 3],
    ) -> __m256i {
        let alphas = _mm256_set1_epi32(0xff00_0000u32 as i32);
        let opaque = _mm256_cmpeq_epi32(_mm256_and_si256(px, alphas), alphas);
        match (_mm256_movemask_epi8(opaque) == -1, simple) {
            (true, true) => eight_of::<MODE, true, true>(grain, px, grains),
            (true, false) => eight_of::<MODE, true, false>(grain, px, grains),
            _ => eight_of::<MODE, false, false>(grain, px, grains),
        }
    }

    #[inline(always)]
    unsafe fn eight_of<const MODE: u8, const OPAQUE: bool, const SIMPLE: bool>(
        grain: &Grain,
        px: __m256i,
        grains: [__m256; 3],
    ) -> __m256i {
        let (s, mixer) = (&grain.s, &grain.mixer);
        let k = |v: f32| _mm256_set1_ps(v);
        let zero = _mm256_setzero_ps();
        let bytes = [
            _mm256_srli_epi32::<16>(px),
            _mm256_srli_epi32::<8>(px),
            px,
            _mm256_srli_epi32::<24>(px),
        ];
        let mut p = [zero; 4];
        for (p, v) in p.iter_mut().zip(bytes) {
            let v = _mm256_cvtepi32_ps(_mm256_and_si256(v, _mm256_set1_epi32(255)));
            *p = _mm256_add_ps(_mm256_mul_ps(v, k(UNIT[0])), _mm256_mul_ps(v, k(UNIT[1])));
        }
        let a = p[3];
        if !OPAQUE {
            let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, zero);
            for p in &mut p {
                *p = _mm256_and_ps(_mm256_div_ps(*p, a), some);
            }
        }
        let tone = if SIMPLE || s.shadows == s.midtones && s.midtones == s.highlights {
            // Both slopes are 0.
            k(s.shadows)
        } else {
            tone(s, p)
        };
        let grey = _mm256_add_ps(_mm256_add_ps(grains[0], grains[1]), grains[2]);
        let grey = _mm256_mul_ps(grey, k(1.0 / 3.0));
        let mut out = _mm256_and_si256(px, _mm256_set1_epi32(0xff00_0000u32 as i32));
        for c in 0..3 {
            let mut g = grey;
            if mixer.saturation != 0.0 {
                let own = _mm256_mul_ps(_mm256_sub_ps(grains[c], grey), k(mixer.saturation));
                g = _mm256_add_ps(g, own);
            }
            g = _mm256_mul_ps(g, k(mixer.strength[c]));
            if !SIMPLE {
                g = _mm256_mul_ps(_mm256_mul_ps(g, k(mixer.tint[c])), tone);
            }
            // A colour is never below 0 here, and over 1 only if its alpha is
            // too low for it.
            let (within, top) = if OPAQUE {
                (p[c], k(1.0))
            } else {
                (clamp01(p[c]), _mm256_max_ps(p[c], k(1.0)))
            };
            let v = apply::<MODE>(p[c], within, g);
            let v = _mm256_min_ps(_mm256_max_ps(v, zero), top);
            let mut v = _mm256_sub_ps(v, p[c]);
            if !SIMPLE {
                v = _mm256_mul_ps(v, k(s.mix));
            }
            v = _mm256_add_ps(p[c], v);
            if !OPAQUE {
                // Else it is within 0..=1 up to a rounding, which the
                // conversion does not see.
                v = clamp01(_mm256_mul_ps(v, a));
            }
            let v = _mm256_add_ps(_mm256_mul_ps(v, k(255.0)), k(0.5));
            let v = _mm256_cvttps_epi32(v);
            let v = match c {
                0 => _mm256_slli_epi32::<16>(v),
                1 => _mm256_slli_epi32::<8>(v),
                _ => v,
            };
            out = _mm256_or_si256(out, v);
        }
        out
    }

    /// Shadows -> midtones -> highlights.
    #[inline(always)]
    unsafe fn tone(s: &Settings, p: [__m256; 4]) -> __m256 {
        let k = |v: f32| _mm256_set1_ps(v);
        let red = _mm256_mul_ps(k(0.2126), p[0]);
        let luma = _mm256_add_ps(red, _mm256_mul_ps(k(0.7152), p[1]));
        let luma = clamp01(_mm256_add_ps(luma, _mm256_mul_ps(k(0.0722), p[2])));
        let below = _mm256_min_ps(_mm256_div_ps(luma, k(s.midpoint)), k(1.0));
        let above = _mm256_div_ps(_mm256_sub_ps(luma, k(s.midpoint)), k(1.0 - s.midpoint));
        let above = _mm256_max_ps(above, k(0.0));
        let ease = |t: __m256| {
            let rest = _mm256_sub_ps(k(3.0), _mm256_mul_ps(k(2.0), t));
            _mm256_mul_ps(_mm256_mul_ps(t, t), rest)
        };
        let below = _mm256_mul_ps(k(s.midtones - s.shadows), ease(below));
        let above = _mm256_mul_ps(k(s.highlights - s.midtones), ease(above));
        _mm256_add_ps(_mm256_add_ps(k(s.shadows), below), above)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 240;
    const H: usize = 160;

    #[test]
    fn unit_is_the_division_for_every_byte() {
        for c in 0..=255u8 {
            let c = c as f32;
            assert_eq!(c * UNIT[0] + c * UNIT[1], c / 255.0);
        }
    }

    /// The 8-bit path writes what decoding, rendering and encoding write.
    #[test]
    fn bgra8_frames_equal_the_float_path() {
        for (w, h) in [(1, 1), (7, 5), (3, 90), (141, 67)] {
            for opaque in [true, false] {
                let stride = w * 4 + 12;
                let src: Vec<u8> = (0..stride * h)
                    .map(|i| match (i % stride % 4, opaque) {
                        (3, true) => 255,
                        (3, false) if i % 7 < 2 => 0,
                        _ => (i as u32).wrapping_mul(0x9E37_79B1).to_be_bytes()[0],
                    })
                    .collect();
                for (i, preset) in Preset::ALL.into_iter().enumerate() {
                    let s = Settings {
                        preset,
                        blend: Blend::from_popup(i as i32 % 8 + 1),
                        size: [1.0, 1.0, 5.0][i % 3],
                        aspect: [0.0, 0.0, -1.0][i / 2 % 3],
                        intensity: [1.0, 4.0][i % 2],
                        smooth: i % 5 == 0,
                        time: i as f64 * 0.3,
                        tint: [0.0, 0.0, 0.5][i / 3 % 3],
                        mix: [1.0, 1.0, 1.0, 0.4, 0.0][i % 5],
                        origin: [-3, i32::MAX - 20],
                        ..Settings::default()
                    };
                    let img = host_pixels::decode_bgra8(&src, stride, w, h);
                    let mut want = vec![7u8; src.len()];
                    host_pixels::encode_bgra8(&render(s, img), &mut want, stride);
                    let mut got = vec![7u8; src.len()];
                    render_bgra8(s, &src, stride, &mut got, stride, (w, h));
                    assert!(got == want, "{w}x{h} opaque {opaque} {s:?}");
                }
            }
        }
    }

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
