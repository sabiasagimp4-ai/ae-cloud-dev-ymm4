//! CrossChroma: a liquid chromatic aberration — instead of
//! shifting R/G/B rigidly, each channel is displaced along the
//! contours of *another* channel. Colour slides along edges (at
//! Angle 90°) or fringes across them (at 0°), following the
//! driver's gradient field step by step so the path curves. A
//! modulation filter (blur / dilate / erode at the displaced
//! position, weighted by yet another channel's brightness) can be
//! layered on top. A faithful Rust port of the author's own
//! `Sa_crosschroma` (YMM4, C# + HLSL), whose CPU reference
//! (`tools/reference/crosschroma.py`) and the HLSL agree test-wise
//! upstream; this port follows both, step for step:
//!
//! - the walk: one shared 3x3 Sobel pass (1/4-normalized) gives
//!   the R/G/B/luma gradients at the pixel; each channel then
//!   walks `Steps` times, advancing `Intensity / Steps` per step
//!   along `rotate(normalize(g), Angle) * pow(saturate(|g| *
//!   EdgeGain), EdgeGamma)`, re-reading its driver's gradient at
//!   the new position from step 2 on (the path curves; the total
//!   travel is unchanged). A pixel whose gradient vanishes never
//!   moves again — the HLSL breaks out of the loop there, which
//!   changes nothing (the Python reference stays in the loop and
//!   computes a zero move with the same re-read gradient).
//! - the gradient has two paths, both kept: at `Edge Radius <= 1`
//!   a 4-tap bilinear form ((±0.5, ±0.5) taps) that is algebraically
//!   Sobel/4, above 1 the 8-tap Sobel. Tap spacing scales with
//!   `Edge Radius`.
//! - sampling is premultiplied (as the D2D original receives it):
//!   taps are unpremultiplied before use, and a fully transparent
//!   tap is replaced by the centre pixel's value (treating it as
//!   black would draw false contours outside the silhouette).
//!   Only the channel's own value is fetched at the displaced
//!   position; the alpha never moves, so the silhouette is kept.
//! - the modulation filter averages / maxes / mins the 3x3 taps
//!   (spacing `Filter Radius`) around the displaced position and
//!   lerps by `Blur` / `Morphology` weighted by the modulation
//!   channel's brightness at the centre pixel. It is skipped
//!   entirely when `Filter Radius == 0` or both strengths are 0
//!   (the C# side's `FilterEnabled` rule).
//! - the blend clips to 0..1 per pass, as both originals do
//!   (`saturate` / `np.clip`); a fully transparent pixel outputs
//!   rgb 0. `Iterations` feeds the whole output back in as the
//!   next pass's input (the C# side chains the effect), so `Mix`
//!   is applied once per pass.
//!
//! Host independent (straight, normalized RGBA) so it can be unit
//! tested and previewed without After Effects. Input values are
//! made finite first (NaN is 0, per the repo's alpha contract);
//! the colour itself is otherwise fed to the algorithm raw and
//! the per-pass clip is the original's, so HDR inputs land in
//! 0..1 exactly as in the original.
//!
//! A partial render computes the whole layer and crops it (the
//! plug-in asks AE for the whole layer), so it is bit-identical
//! to the full render by construction. All distances are in
//! rendered pixels, not scaled by the host's downsampling.
//!
//! Determinism: the angle's sin/cos and the gamma `pow` go
//! through `ae_detmath` (no libm), so the preview and the .aex
//! agree bit for bit. Everything else is f32 arithmetic in a
//! fixed order (the tap accumulation follows the Python
//! reference's order), and every output pixel is computed
//! independently of the row chunking.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Intensity in pixels (the AE slider's valid range).
pub const MIN_INTENSITY: f32 = 0.0;
/// Largest Intensity.
pub const MAX_INTENSITY: f32 = 2000.0;
/// Smallest Angle in degrees.
pub const MIN_ANGLE: f32 = -36000.0;
/// Largest Angle.
pub const MAX_ANGLE: f32 = 36000.0;
/// Smallest Steps.
pub const MIN_STEPS: u32 = 1;
/// Largest Steps.
pub const MAX_STEPS: u32 = 128;
/// Smallest Edge Radius in pixels.
pub const MIN_EDGE_RADIUS: f32 = 0.0;
/// Largest Edge Radius.
pub const MAX_EDGE_RADIUS: f32 = 256.0;
/// Smallest Edge Gain as a fraction (AE slider percent / 100).
pub const MIN_EDGE_GAIN: f32 = 0.0;
/// Largest Edge Gain.
pub const MAX_EDGE_GAIN: f32 = 100.0;
/// Smallest Edge Gamma.
pub const MIN_EDGE_GAMMA: f32 = 0.05;
/// Largest Edge Gamma.
pub const MAX_EDGE_GAMMA: f32 = 10.0;
/// Smallest Blur as a fraction.
pub const MIN_BLUR: f32 = 0.0;
/// Largest Blur.
pub const MAX_BLUR: f32 = 4.0;
/// Smallest Morphology as a fraction.
pub const MIN_MORPHOLOGY: f32 = -1.0;
/// Largest Morphology.
pub const MAX_MORPHOLOGY: f32 = 1.0;
/// Smallest Filter Radius in pixels.
pub const MIN_FILTER_RADIUS: f32 = 0.0;
/// Largest Filter Radius.
pub const MAX_FILTER_RADIUS: f32 = 256.0;
/// Smallest Iterations.
pub const MIN_ITERATIONS: u32 = 0;
/// Largest Iterations.
pub const MAX_ITERATIONS: u32 = 16;

/// The slider's range end for Iterations (larger values can be typed in).
pub const SLIDER_MAX_ITERATIONS: u32 = 8;
/// Smallest Mix as a fraction.
pub const MIN_MIX: f32 = 0.0;
/// Largest Mix.
pub const MAX_MIX: f32 = 1.0;

/// A tap whose (premultiplied) alpha is at most this has no
/// colour information and is replaced by the centre pixel's
/// value. The originals' `1e-6`.
pub const ALPHA_EPSILON: f32 = 1e-6;

/// Below this gradient length the direction is undefined and the
/// walk stops. The originals' `1e-5`.
pub const GRADIENT_EPSILON: f32 = 1e-5;

/// The 4-tap gradient is used at or below this Edge Radius.
pub const FAST_GRADIENT_MAX_RADIUS: f32 = 1.0;

/// Rec. 709 luma weights (the originals' `LumaWeights`).
pub const LUMA_WEIGHTS: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// 3x3 tap offsets in row-major order.
const OFFSETS: [(i32, i32); 9] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (0, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// Sobel kernels, 1/4-normalized by the caller (a 0→1 step edge
/// has gradient length 1.0).
const SOBEL_X: [f32; 9] = [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
const SOBEL_Y: [f32; 9] = [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];

/// The 4 diagonal taps of the fast gradient path.
const DIAGONALS: [(f32, f32); 4] = [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)];

/// A channel selector. Discriminants are the shader's channel
/// indices (0:R 1:G 2:B 3:luma 4:constant 1.0 / no gradient).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    R = 0,
    G = 1,
    B = 2,
    Luma = 3,
    None = 4,
}

impl Channel {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 5] = ["R", "G", "B", "Luminance", "None"];

    /// From a 1-based AE popup value; anything else is R.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Channel::G,
            3 => Channel::B,
            4 => Channel::Luma,
            5 => Channel::None,
            _ => Channel::R,
        }
    }

    /// The shader channel index.
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Which channel's contours displace each of R/G/B. Discriminants
/// are the 1-based AE popup values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Routing {
    /// R←G, G←B, B←R.
    Forward = 1,
    /// R←B, G←R, B←G.
    Backward = 2,
    /// R and G displace each other; B follows R.
    SwapRG = 3,
    /// G and B displace each other; R follows B.
    SwapGB = 4,
    /// B and R displace each other; G follows R.
    SwapBR = 5,
    /// All channels follow the luma contours.
    Luma = 6,
    /// The per-channel Driver popups.
    Custom = 7,
}

impl Routing {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 7] = [
        "Forward",
        "Backward",
        "Swap R/G",
        "Swap G/B",
        "Swap B/R",
        "Luminance",
        "Custom",
    ];

    /// The default popup value.
    pub const DEFAULT: Self = Routing::Forward;

    /// From a 1-based AE popup value; anything else is the default.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Routing::Backward,
            3 => Routing::SwapRG,
            4 => Routing::SwapGB,
            5 => Routing::SwapBR,
            6 => Routing::Luma,
            7 => Routing::Custom,
            _ => Routing::Forward,
        }
    }

    /// The driver channel of each of R/G/B.
    pub fn drivers(self, custom: [Channel; 3]) -> [Channel; 3] {
        use Channel::*;
        match self {
            Routing::Forward => [G, B, R],
            Routing::Backward => [B, R, G],
            Routing::SwapRG => [G, R, B],
            Routing::SwapGB => [R, B, G],
            Routing::SwapBR => [B, G, R],
            Routing::Luma => [Luma, Luma, Luma],
            Routing::Custom => custom,
        }
    }
}

/// How the modulation channel (the brightness weighting Blur /
/// Morphology) is chosen. Discriminants are the 1-based AE popup
/// values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modulation {
    /// The third channel: neither the channel itself nor its
    /// driver (luma when that is not unique).
    Remaining = 1,
    /// The same channel that displaces.
    Driver = 2,
    /// The channel itself.
    Own = 3,
    /// The image luma.
    Luma = 4,
    /// No control: always full strength.
    None = 5,
    /// The per-channel Mod popups.
    Custom = 6,
}

impl Modulation {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 6] =
        ["Remaining", "Driver", "Self", "Luminance", "None", "Custom"];

    /// The default popup value.
    pub const DEFAULT: Self = Modulation::Remaining;

    /// From a 1-based AE popup value; anything else is the default.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Modulation::Driver,
            3 => Modulation::Own,
            4 => Modulation::Luma,
            5 => Modulation::None,
            6 => Modulation::Custom,
            _ => Modulation::Remaining,
        }
    }

    /// The modulation channel of each of R/G/B.
    pub fn channels(self, drivers: [Channel; 3], custom: [Channel; 3]) -> [Channel; 3] {
        use Channel::*;
        match self {
            Modulation::Remaining => [
                remaining(0, drivers[0]),
                remaining(1, drivers[1]),
                remaining(2, drivers[2]),
            ],
            Modulation::Driver => drivers,
            Modulation::Own => [R, G, B],
            Modulation::Luma => [Luma, Luma, Luma],
            Modulation::None => [None, None, None],
            Modulation::Custom => custom,
        }
    }
}

/// The channel that is neither `own` nor `driver`; luma when that
/// is not a single RGB channel (driver is the channel itself, or
/// luma / none). The C# side's `Remaining`, verbatim logic.
fn remaining(own: usize, driver: Channel) -> Channel {
    let mut found = Channel::Luma;
    let mut count = 0;
    for i in 0..3 {
        if i != own && i != driver.index() {
            found = Channel::from_popup(i as i32 + 1);
            count += 1;
        }
    }
    if count == 1 {
        found
    } else {
        Channel::Luma
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Total displacement in pixels.
    pub intensity: f32,
    /// Rotation of the gradient direction, in degrees (90 flows
    /// along contours, 0 crosses them).
    pub angle_deg: f32,
    /// How many steps the displacement is split into.
    pub steps: u32,
    /// Which channel's contours displace each channel.
    pub routing: Routing,
    /// Per-channel drivers, used when `routing` is Custom.
    pub custom_driver: [Channel; 3],
    /// Gradient detection radius in pixels (tap spacing).
    pub edge_radius: f32,
    /// Edge sensitivity as a fraction (AE slider percent / 100).
    pub edge_gain: f32,
    /// Edge response gamma.
    pub edge_gamma: f32,
    /// How the modulation channel is chosen.
    pub modulation: Modulation,
    /// Per-channel modulation channels, used when `modulation`
    /// is Custom.
    pub custom_mod: [Channel; 3],
    /// Invert the modulation channel's brightness.
    pub invert_modulation: bool,
    /// Blur strength as a fraction (AE slider percent / 100).
    pub blur: f32,
    /// Morphology as a fraction: positive dilates, negative
    /// erodes.
    pub morphology: f32,
    /// Modulation filter tap spacing in pixels.
    pub filter_radius: f32,
    /// Whole-effect repetitions.
    pub iterations: u32,
    /// Blend with the input as a fraction.
    pub mix: f32,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        use Channel::*;
        Self {
            intensity: 20.0,
            angle_deg: 90.0,
            steps: 8,
            routing: Routing::Forward,
            custom_driver: [G, B, R],
            edge_radius: 1.0,
            edge_gain: 1.0,
            edge_gamma: 1.0,
            modulation: Modulation::Remaining,
            custom_mod: [B, R, G],
            invert_modulation: false,
            blur: 0.0,
            morphology: 0.0,
            filter_radius: 2.0,
            iterations: 1,
            mix: 1.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to
    /// the defaults.
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            intensity: keep(self.intensity, MIN_INTENSITY, MAX_INTENSITY, d.intensity),
            angle_deg: keep(self.angle_deg, MIN_ANGLE, MAX_ANGLE, d.angle_deg),
            steps: self.steps.clamp(MIN_STEPS, MAX_STEPS),
            routing: self.routing,
            custom_driver: self.custom_driver,
            edge_radius: keep(
                self.edge_radius,
                MIN_EDGE_RADIUS,
                MAX_EDGE_RADIUS,
                d.edge_radius,
            ),
            edge_gain: keep(self.edge_gain, MIN_EDGE_GAIN, MAX_EDGE_GAIN, d.edge_gain),
            edge_gamma: keep(
                self.edge_gamma,
                MIN_EDGE_GAMMA,
                MAX_EDGE_GAMMA,
                d.edge_gamma,
            ),
            modulation: self.modulation,
            custom_mod: self.custom_mod,
            invert_modulation: self.invert_modulation,
            blur: keep(self.blur, MIN_BLUR, MAX_BLUR, d.blur),
            morphology: keep(
                self.morphology,
                MIN_MORPHOLOGY,
                MAX_MORPHOLOGY,
                d.morphology,
            ),
            filter_radius: keep(
                self.filter_radius,
                MIN_FILTER_RADIUS,
                MAX_FILTER_RADIUS,
                d.filter_radius,
            ),
            iterations: self.iterations.clamp(MIN_ITERATIONS, MAX_ITERATIONS),
            mix: keep(self.mix, MIN_MIX, MAX_MIX, d.mix),
        }
    }

    /// The resolved driver channel of each of R/G/B.
    pub fn drivers(&self) -> [Channel; 3] {
        self.routing.drivers(self.custom_driver)
    }

    /// The resolved modulation channel of each of R/G/B.
    pub fn modulation_channels(&self) -> [Channel; 3] {
        self.modulation.channels(self.drivers(), self.custom_mod)
    }

    /// The C# side's `FilterEnabled`: the 24 extra taps are only
    /// spent when the filter can change something.
    pub fn filter_enabled(&self) -> bool {
        self.filter_radius > 0.0 && (self.blur > 0.0 || self.morphology != 0.0)
    }
}

// ---------------------------------------------------------------------------
// Sampling (the reference's premultiplied bilinear sampler)

/// One texel of the premultiplied frame; coordinates clamp to
/// the frame edge (the reference's CLAMP border).
fn fetch(premul: &[[f32; 4]], w: usize, h: usize, xi: i32, yi: i32) -> [f32; 4] {
    let x = xi.clamp(0, w as i32 - 1) as usize;
    let y = yi.clamp(0, h as i32 - 1) as usize;
    premul[y * w + x]
}

/// Bilinear sample of the premultiplied frame; integer
/// coordinates are texel centres.
fn sample_premul(premul: &[[f32; 4]], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let (x0i, y0i) = (x0 as i32, y0 as i32);
    let c00 = fetch(premul, w, h, x0i, y0i);
    let c10 = fetch(premul, w, h, x0i + 1, y0i);
    let c01 = fetch(premul, w, h, x0i, y0i + 1);
    let c11 = fetch(premul, w, h, x0i + 1, y0i + 1);
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let top = c00[i] * (1.0 - fx) + c10[i] * fx;
        let bottom = c01[i] * (1.0 - fx) + c11[i] * fx;
        out[i] = top * (1.0 - fy) + bottom * fy;
    }
    out
}

/// Premultiplied -> straight. A (near-)transparent sample has
/// no colour: rgb is 0.
fn unpremul(c: [f32; 4]) -> [f32; 4] {
    if c[3] > ALPHA_EPSILON {
        [c[0] / c[3], c[1] / c[3], c[2] / c[3], c[3]]
    } else {
        [0.0, 0.0, 0.0, c[3]]
    }
}

/// The luma of a straight colour.
fn luma(rgb: [f32; 3]) -> f32 {
    rgb[0] * LUMA_WEIGHTS[0] + rgb[1] * LUMA_WEIGHTS[1] + rgb[2] * LUMA_WEIGHTS[2]
}

/// R/G/B plus luma, the 4 signals the gradient is taken over.
fn signals(straight: [f32; 4]) -> [f32; 4] {
    [
        straight[0],
        straight[1],
        straight[2],
        luma([straight[0], straight[1], straight[2]]),
    ]
}

/// Bilinear sample of one colour component and of alpha. The
/// weights and the per-component operation order are exactly
/// [`sample_premul`]'s, so the two results are bit-identical to the
/// corresponding components of the full sample - this is purely a
/// cheaper way to fetch a single channel.
fn sample_premul_scalar(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    comp: usize,
) -> (f32, f32) {
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let (x0i, y0i) = (x0 as i32, y0 as i32);
    let t00 = fetch(premul, w, h, x0i, y0i);
    let t10 = fetch(premul, w, h, x0i + 1, y0i);
    let t01 = fetch(premul, w, h, x0i, y0i + 1);
    let t11 = fetch(premul, w, h, x0i + 1, y0i + 1);
    let top = t00[comp] * (1.0 - fx) + t10[comp] * fx;
    let bottom = t01[comp] * (1.0 - fx) + t11[comp] * fx;
    let atop = t00[3] * (1.0 - fx) + t10[3] * fx;
    let abottom = t01[3] * (1.0 - fx) + t11[3] * fx;
    (
        top * (1.0 - fy) + bottom * fy,
        atop * (1.0 - fy) + abottom * fy,
    )
}

/// [`sample_channel`] for a plain R/G/B channel via the scalar
/// sample: one division instead of three, bit-identical result.
/// Luma (needs all three components divided before the dot) and
/// None go through the full path.
fn sample_channel_fast(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    channel: Channel,
    fallback: f32,
) -> f32 {
    let comp = match channel {
        Channel::R => 0,
        Channel::G => 1,
        Channel::B => 2,
        Channel::Luma | Channel::None => {
            return sample_channel(premul, w, h, x, y, channel, fallback)
        }
    };
    let (pc, pa) = sample_premul_scalar(premul, w, h, x, y, comp);
    if pa > ALPHA_EPSILON {
        pc / pa
    } else {
        fallback
    }
}

/// One channel of a straight pixel (`None` is the constant 1.0).
fn select_channel(straight: [f32; 4], index: Channel) -> f32 {
    match index {
        Channel::R => straight[0],
        Channel::G => straight[1],
        Channel::B => straight[2],
        Channel::Luma => luma([straight[0], straight[1], straight[2]]),
        Channel::None => 1.0,
    }
}

/// One component of a 4-signal gradient (`None` has no gradient).
fn select_gradient(gradient: [f32; 4], index: Channel) -> f32 {
    match index {
        Channel::None => 0.0,
        _ => gradient[index.index()],
    }
}

/// The 4 signals at a position; a fully transparent tap is
/// replaced by `fallback` (the centre pixel's signals).
fn sample_signals(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    fallback: [f32; 4],
) -> [f32; 4] {
    let c = sample_premul(premul, w, h, x, y);
    if c[3] > ALPHA_EPSILON {
        signals(unpremul(c))
    } else {
        fallback
    }
}

/// One channel at a position; a fully transparent tap is
/// replaced by `fallback`.
fn sample_channel(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    channel: Channel,
    fallback: f32,
) -> f32 {
    let c = sample_premul(premul, w, h, x, y);
    if c[3] > ALPHA_EPSILON {
        select_channel(unpremul(c), channel)
    } else {
        fallback
    }
}

// ---------------------------------------------------------------------------
// Gradients

/// The R/G/B/luma gradients at a position, from one set of taps.
fn signal_gradient(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    edge_radius: f32,
    fallback: [f32; 4],
) -> ([f32; 4], [f32; 4]) {
    if edge_radius <= FAST_GRADIENT_MAX_RADIUS {
        // The (±0.5, ±0.5) taps are 2x2 averages under bilinear
        // interpolation, so these differences are exactly the
        // Sobel/4 kernels.
        let a = sample_signals(
            premul,
            w,
            h,
            x + DIAGONALS[0].0 * edge_radius,
            y + DIAGONALS[0].1 * edge_radius,
            fallback,
        );
        let b = sample_signals(
            premul,
            w,
            h,
            x + DIAGONALS[1].0 * edge_radius,
            y + DIAGONALS[1].1 * edge_radius,
            fallback,
        );
        let c = sample_signals(
            premul,
            w,
            h,
            x + DIAGONALS[2].0 * edge_radius,
            y + DIAGONALS[2].1 * edge_radius,
            fallback,
        );
        let d = sample_signals(
            premul,
            w,
            h,
            x + DIAGONALS[3].0 * edge_radius,
            y + DIAGONALS[3].1 * edge_radius,
            fallback,
        );
        let mut gx = [0.0f32; 4];
        let mut gy = [0.0f32; 4];
        for i in 0..4 {
            gx[i] = (b[i] + d[i]) - (a[i] + c[i]);
            gy[i] = (c[i] + d[i]) - (a[i] + b[i]);
        }
        return (gx, gy);
    }
    let mut gx = [0.0f32; 4];
    let mut gy = [0.0f32; 4];
    for i in 0..9 {
        if SOBEL_X[i] == 0.0 && SOBEL_Y[i] == 0.0 {
            continue;
        }
        let tap = sample_signals(
            premul,
            w,
            h,
            x + OFFSETS[i].0 as f32 * edge_radius,
            y + OFFSETS[i].1 as f32 * edge_radius,
            fallback,
        );
        if SOBEL_X[i] != 0.0 {
            for j in 0..4 {
                gx[j] += SOBEL_X[i] * tap[j];
            }
        }
        if SOBEL_Y[i] != 0.0 {
            for j in 0..4 {
                gy[j] += SOBEL_Y[i] * tap[j];
            }
        }
    }
    for j in 0..4 {
        gx[j] *= 0.25;
        gy[j] *= 0.25;
    }
    (gx, gy)
}

/// The 4-tap fast gradient for a plain R/G/B driver, with
/// the four diagonal taps' texels loaded once from their
/// shared 3x3 block. Bit-exact: every tap's bilinear uses
/// the same expressions as [`sample_premul_scalar`] on the
/// same texel values (`fetch` clamps identically); only the
/// loads are shared. The taps sit at ±0.5·radius, so with
/// radius ≤ 1 their floors usually differ by at most 1 and a
/// 3x3 block at the minimum floor covers all four taps; the
/// rare f32-rounding case where they spread by 2 falls back
/// to the per-tap path below. Used
/// by [`channel_gradient`]'s fast path — the walk re-reads
/// this gradient every step, so it is ~80% of the default
/// render (audit/perf-wave2: 0.65 CPU-s per step at 1080p).
fn channel_gradient_fast_block(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    channel: Channel,
    fallback: f32,
    edge_radius: f32,
) -> (f32, f32) {
    let comp = channel.index();
    let r = 0.5 * edge_radius;
    let taps = [
        (x - r, y - r),
        (x + r, y - r),
        (x - r, y + r),
        (x + r, y + r),
    ];
    // Per-tap floor + fractions, exactly as
    // sample_premul_scalar computes them.
    let mut t0 = [(0i32, 0i32, 0.0f32, 0.0f32); 4];
    for (i, &(tx, ty)) in taps.iter().enumerate() {
        let x0 = tx.floor();
        let y0 = ty.floor();
        t0[i] = (x0 as i32, y0 as i32, tx - x0, ty - y0);
    }
    let bx = t0.iter().map(|t| t.0).min().unwrap();
    let by = t0.iter().map(|t| t.1).min().unwrap();
    // f32 rounding can push y + r across an integer boundary
    // while y - r stays below it (e.g. y = 0.49999997, r =
    // 0.5: floors -1 and +1), so the tap floors can spread
    // by 2, not 1. The 3x3 block only covers a spread of 1;
    // the rare wider case falls back to the per-tap path
    // (identical results, just the old cost).
    let mx = t0.iter().map(|t| t.0).max().unwrap() - bx;
    let my = t0.iter().map(|t| t.1).max().unwrap() - by;
    if mx > 1 || my > 1 {
        let a = sample_channel_fast(premul, w, h, x - r, y - r, channel, fallback);
        let b = sample_channel_fast(premul, w, h, x + r, y - r, channel, fallback);
        let c = sample_channel_fast(premul, w, h, x - r, y + r, channel, fallback);
        let d = sample_channel_fast(premul, w, h, x + r, y + r, channel, fallback);
        return ((b + d) - (a + c), (c + d) - (a + b));
    }
    // block[dy][dx] = (channel, alpha) of the clamped texel
    // (bx+dx, by+dy): the same values fetch() would return.
    // Interior blocks (the overwhelming case) skip the
    // per-texel clamp; edge blocks clamp each row/column once.
    let mut comp_b = [[0.0f32; 3]; 3];
    let mut alpha_b = [[0.0f32; 3]; 3];
    if bx >= 0 && by >= 0 && bx + 2 < w as i32 && by + 2 < h as i32 {
        for dy in 0..3usize {
            let row = &premul[(by as usize + dy) * w + bx as usize..];
            for dx in 0..3usize {
                let t = row[dx];
                comp_b[dy][dx] = t[comp];
                alpha_b[dy][dx] = t[3];
            }
        }
    } else {
        for dy in 0..3usize {
            let cy = (by + dy as i32).clamp(0, h as i32 - 1) as usize;
            for dx in 0..3usize {
                let cx = (bx + dx as i32).clamp(0, w as i32 - 1) as usize;
                let t = premul[cy * w + cx];
                comp_b[dy][dx] = t[comp];
                alpha_b[dy][dx] = t[3];
            }
        }
    }
    // Per-tap (pc, pa) with sample_premul_scalar's
    // expressions, then the same channel value rule as
    // sample_channel_fast.
    let mut v = [0.0f32; 4];
    for (i, &(x0i, y0i, fx, fy)) in t0.iter().enumerate() {
        let ox = (x0i - bx) as usize;
        let oy = (y0i - by) as usize;
        let top = comp_b[oy][ox] * (1.0 - fx) + comp_b[oy][ox + 1] * fx;
        let bottom = comp_b[oy + 1][ox] * (1.0 - fx) + comp_b[oy + 1][ox + 1] * fx;
        let pc = top * (1.0 - fy) + bottom * fy;
        let atop = alpha_b[oy][ox] * (1.0 - fx) + alpha_b[oy][ox + 1] * fx;
        let abottom = alpha_b[oy + 1][ox] * (1.0 - fx) + alpha_b[oy + 1][ox + 1] * fx;
        let pa = atop * (1.0 - fy) + abottom * fy;
        v[i] = if pa > ALPHA_EPSILON {
            pc / pa
        } else {
            fallback
        };
    }
    ((v[1] + v[3]) - (v[0] + v[2]), (v[2] + v[3]) - (v[0] + v[1]))
}

/// One channel's gradient at an arbitrary position (used to
/// re-read the gradient as the walk advances).
fn channel_gradient(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    channel: Channel,
    fallback: f32,
    edge_radius: f32,
) -> (f32, f32) {
    if edge_radius <= FAST_GRADIENT_MAX_RADIUS {
        // Plain R/G/B drivers share one 3x3 texel block
        // across the four taps; luma / none keep the
        // per-tap path (their samples need all components).
        let comp = match channel {
            Channel::R => 0,
            Channel::G => 1,
            Channel::B => 2,
            _ => usize::MAX,
        };
        if comp != usize::MAX {
            return channel_gradient_fast_block(premul, w, h, x, y, channel, fallback, edge_radius);
        }
        let a = sample_channel_fast(
            premul,
            w,
            h,
            x + DIAGONALS[0].0 * edge_radius,
            y + DIAGONALS[0].1 * edge_radius,
            channel,
            fallback,
        );
        let b = sample_channel_fast(
            premul,
            w,
            h,
            x + DIAGONALS[1].0 * edge_radius,
            y + DIAGONALS[1].1 * edge_radius,
            channel,
            fallback,
        );
        let c = sample_channel_fast(
            premul,
            w,
            h,
            x + DIAGONALS[2].0 * edge_radius,
            y + DIAGONALS[2].1 * edge_radius,
            channel,
            fallback,
        );
        let d = sample_channel_fast(
            premul,
            w,
            h,
            x + DIAGONALS[3].0 * edge_radius,
            y + DIAGONALS[3].1 * edge_radius,
            channel,
            fallback,
        );
        return ((b + d) - (a + c), (c + d) - (a + b));
    }
    let (mut gx, mut gy) = (0.0f32, 0.0f32);
    for i in 0..9 {
        if SOBEL_X[i] == 0.0 && SOBEL_Y[i] == 0.0 {
            continue;
        }
        let tap = sample_channel_fast(
            premul,
            w,
            h,
            x + OFFSETS[i].0 as f32 * edge_radius,
            y + OFFSETS[i].1 as f32 * edge_radius,
            channel,
            fallback,
        );
        gx += SOBEL_X[i] * tap;
        gy += SOBEL_Y[i] * tap;
    }
    (gx * 0.25, gy * 0.25)
}

// ---------------------------------------------------------------------------
// One pass (the reference's apply_once / the shader's main)

/// Everything a pass needs beyond the settings, resolved once.
struct Resolved {
    drivers: [Channel; 3],
    mods: [Channel; 3],
    filter_enabled: bool,
    sin: f32,
    cos: f32,
}

/// Walk one channel's gradient path and return its final sample
/// coordinates. Once a later step leaves both coordinates unchanged,
/// the remaining walk is a fixed point: the gradient and displacement
/// will repeat exactly.
#[allow(clippy::too_many_arguments)]
fn channel_walk_position(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    grad_x: [f32; 4],
    grad_y: [f32; 4],
    driver: Channel,
    driver_value: f32,
    s: &Settings,
    r: &Resolved,
) -> (f32, f32) {
    let step_scale = s.intensity / s.steps as f32;
    let (mut dx, mut dy) = (x, y);
    let (mut gx, mut gy) = (
        select_gradient(grad_x, driver),
        select_gradient(grad_y, driver),
    );
    for step in 0..s.steps {
        let previous = if step > 0 {
            (gx, gy) = channel_gradient(premul, w, h, dx, dy, driver, driver_value, s.edge_radius);
            Some((dx.to_bits(), dy.to_bits()))
        } else {
            None
        };
        let len = (gx * gx + gy * gy).sqrt();
        if len <= GRADIENT_EPSILON {
            break;
        }
        let inv_len = 1.0 / len;
        let dir_x = gx * inv_len;
        let dir_y = gy * inv_len;
        let base = (len * s.edge_gain).clamp(0.0, 1.0);
        let amount = if s.edge_gamma == 1.0 {
            base
        } else {
            ae_detmath::pow(base as f64, s.edge_gamma as f64) as f32
        };
        let rot_x = dir_x * r.cos - dir_y * r.sin;
        let rot_y = dir_x * r.sin + dir_y * r.cos;
        dx += rot_x * (amount * step_scale);
        dy += rot_y * (amount * step_scale);
        if let Some((old_x, old_y)) = previous {
            if dx.to_bits() == old_x && dy.to_bits() == old_y {
                break;
            }
        }
    }
    (dx, dy)
}

/// One output channel of one pixel: walk along the driver's
/// gradient, sample the channel itself, then modulate.
#[allow(clippy::too_many_arguments)]
fn process_channel(
    premul: &[[f32; 4]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    center: [f32; 4],
    grad_x: [f32; 4],
    grad_y: [f32; 4],
    s: &Settings,
    r: &Resolved,
    channel: usize,
) -> f32 {
    let own = Channel::from_popup(channel as i32 + 1);
    let driver = r.drivers[channel];
    let center_value = select_channel(center, own);
    let driver_value = select_channel(center, driver);

    let (dx, dy) = channel_walk_position(
        premul,
        w,
        h,
        x,
        y,
        grad_x,
        grad_y,
        driver,
        driver_value,
        s,
        r,
    );

    let mut value = sample_channel_fast(premul, w, h, dx, dy, own, center_value);

    if r.filter_enabled {
        // The centre tap is the displaced value itself.
        let mut sum = 0.0f32;
        let mut dilated = value;
        let mut eroded = value;
        for (ox, oy) in OFFSETS {
            let tap = if ox == 0 && oy == 0 {
                value
            } else {
                sample_channel_fast(
                    premul,
                    w,
                    h,
                    dx + ox as f32 * s.filter_radius,
                    dy + oy as f32 * s.filter_radius,
                    own,
                    center_value,
                )
            };
            sum += tap;
            dilated = dilated.max(tap);
            eroded = eroded.min(tap);
        }
        let blurred = sum / 9.0;
        let mut m = select_channel(center, r.mods[channel]);
        if s.invert_modulation {
            m = 1.0 - m;
        }
        value += (blurred - value) * (s.blur * m).clamp(0.0, 1.0);
        value += (dilated - value) * (s.morphology * m).clamp(0.0, 1.0);
        value += (eroded - value) * (-s.morphology * m).clamp(0.0, 1.0);
    }

    value
}

/// One pass over the whole frame.
fn apply_once(
    s: &Settings,
    r: &Resolved,
    src: &[[f32; 4]],
    w: usize,
    h: usize,
    workers: usize,
) -> Vec<[f32; 4]> {
    // The original samples a premultiplied image (D2D hands it
    // premultiplied data); the port premultiplies its straight
    // input per pass, as the Python reference does.
    let mut premul = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut premul, w, workers, |y0, chunk| {
        for (o, p) in chunk.iter_mut().zip(&src[y0 * w..]) {
            *o = [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]];
        }
    });
    let mut out = vec![[0.0f32; 4]; w * h];
    // Rows claimed dynamically: the walk's cost varies per row
    // and the target CPU mixes fast and slow cores.
    par_rows(&mut out, w, 4, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, cell) in row.iter_mut().enumerate() {
                let (xf, yf) = (x as f32, y as f32);
                let center = unpremul(sample_premul(&premul, w, h, xf, yf));
                let center_signals = signals(center);
                let (grad_x, grad_y) =
                    signal_gradient(&premul, w, h, xf, yf, s.edge_radius, center_signals);
                let mut processed = [0.0f32; 3];
                for c in 0..3 {
                    processed[c] =
                        process_channel(&premul, w, h, xf, yf, center, grad_x, grad_y, s, r, c);
                }
                let alpha = center[3];
                let mut rgb = [0.0f32; 3];
                for c in 0..3 {
                    rgb[c] = (center[c] + (processed[c] - center[c]) * s.mix).clamp(0.0, 1.0);
                }
                // A fully transparent pixel has no colour.
                if alpha <= 0.0 {
                    rgb = [0.0, 0.0, 0.0];
                }
                *cell = [rgb[0], rgb[1], rgb[2], alpha];
            }
        }
    });
    out
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    // Per-pixel compute (the gradient walk) dominates, so every
    // hardware thread helps; the output is worker-count independent.
    let pixels = input.width * input.height;
    let workers = if pixels < DEFAULT_MIN_ELEMENTS {
        1
    } else {
        workers_for(pixels, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS).max(
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(32),
        )
    };
    render_with_workers(settings, input, workers)
}

/// `region` of the result. The whole input is rendered and cropped:
/// equal to the same pixels of [`render`].
#[allow(dead_code)] // the plug-in renders through gpu::render_region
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
    // Finite values first (NaN is 0); alpha clipped to 0..1,
    // colour kept (the algorithm's own per-pass clip handles
    // the range, as in the original).
    let mut clean = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut clean, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let src = &input.pixels[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (cell, p) in row.iter_mut().zip(src) {
                *cell = [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    sanitize(p[3], 0.0, 1.0, 0.0),
                ];
            }
        }
    });
    let theta = ae_detmath::to_radians(s.angle_deg as f64);
    let (sin, cos) = ae_detmath::sin_cos(theta);
    let resolved = Resolved {
        drivers: s.drivers(),
        mods: s.modulation_channels(),
        filter_enabled: s.filter_enabled(),
        sin: sin as f32,
        cos: cos as f32,
    };
    let mut cur = clean;
    // Iterations 0 is the identity (the sanitized input).
    for _ in 0..s.iterations {
        cur = apply_once(&s, &resolved, &cur, w, h, workers);
    }
    Image::new(w, h, cur)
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

    /// A vertical step edge, constant along y: dark left, bright
    /// right, gray (R=G=B).
    fn step_image(w: usize, h: usize) -> Image {
        image(w, h, |x, _| {
            let v = if x < w / 2 { 0.15 } else { 0.85 };
            [v, v, v, 1.0]
        })
    }

    // Original fixed-step path, retained as a bit-exact oracle for
    // the fixed-point early exit in `channel_walk_position`.
    fn fixed_step_walk(
        premul: &[[f32; 4]],
        w: usize,
        h: usize,
        x: f32,
        y: f32,
        grad_x: [f32; 4],
        grad_y: [f32; 4],
        driver: Channel,
        driver_value: f32,
        s: &Settings,
        r: &Resolved,
    ) -> (f32, f32) {
        let step_scale = s.intensity / s.steps as f32;
        let (mut dx, mut dy) = (x, y);
        let (mut gx, mut gy) = (
            select_gradient(grad_x, driver),
            select_gradient(grad_y, driver),
        );
        for step in 0..s.steps {
            if step > 0 {
                (gx, gy) =
                    channel_gradient(premul, w, h, dx, dy, driver, driver_value, s.edge_radius);
            }
            let len = (gx * gx + gy * gy).sqrt();
            if len <= GRADIENT_EPSILON {
                break;
            }
            let inv_len = 1.0 / len;
            let dir_x = gx * inv_len;
            let dir_y = gy * inv_len;
            let base = (len * s.edge_gain).clamp(0.0, 1.0);
            let amount = if s.edge_gamma == 1.0 {
                base
            } else {
                ae_detmath::pow(base as f64, s.edge_gamma as f64) as f32
            };
            let rot_x = dir_x * r.cos - dir_y * r.sin;
            let rot_y = dir_x * r.sin + dir_y * r.cos;
            dx += rot_x * (amount * step_scale);
            dy += rot_y * (amount * step_scale);
        }
        (dx, dy)
    }

    #[test]
    fn stationary_later_walk_matches_fixed_steps_bit_for_bit_and_roi() {
        let (w, h) = (27, 19);
        let img = image(w, h, |x, y| {
            let n = ((x * 37 + y * 61 + x * y * 13) % 101) as f32 / 100.0;
            let alpha = if (x + 2 * y) % 9 == 0 {
                0.0
            } else {
                0.15 + n * 0.85
            };
            [n * 1.7 - 0.25, ((n * 7.3).fract()) * 1.4, 1.0 - n, alpha]
        });
        let settings = Settings {
            intensity: MAX_INTENSITY,
            angle_deg: 137.0,
            steps: MAX_STEPS,
            routing: Routing::Custom,
            custom_driver: [Channel::Luma, Channel::R, Channel::Luma],
            edge_radius: MAX_EDGE_RADIUS,
            edge_gain: MAX_EDGE_GAIN,
            edge_gamma: MAX_EDGE_GAMMA,
            blur: MAX_BLUR,
            morphology: MAX_MORPHOLOGY,
            filter_radius: MAX_FILTER_RADIUS,
            iterations: 2,
            ..Settings::default()
        }
        .sanitized();
        let mut premul = vec![[0.0; 4]; w * h];
        for (dst, src) in premul.iter_mut().zip(&img.pixels) {
            let p = [
                finite_or_zero(src[0]),
                finite_or_zero(src[1]),
                finite_or_zero(src[2]),
                sanitize(src[3], 0.0, 1.0, 0.0),
            ];
            *dst = [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]];
        }
        let theta = ae_detmath::to_radians(settings.angle_deg as f64);
        let (sin, cos) = ae_detmath::sin_cos(theta);
        let resolved = Resolved {
            drivers: settings.drivers(),
            mods: settings.modulation_channels(),
            filter_enabled: settings.filter_enabled(),
            sin: sin as f32,
            cos: cos as f32,
        };
        for y in 0..h {
            for x in 0..w {
                let (xf, yf) = (x as f32, y as f32);
                let center = unpremul(sample_premul(&premul, w, h, xf, yf));
                let (gx, gy) =
                    signal_gradient(&premul, w, h, xf, yf, settings.edge_radius, signals(center));
                for channel in 0..3 {
                    let driver = resolved.drivers[channel];
                    let driver_value = select_channel(center, driver);
                    let got = channel_walk_position(
                        &premul,
                        w,
                        h,
                        xf,
                        yf,
                        gx,
                        gy,
                        driver,
                        driver_value,
                        &settings,
                        &resolved,
                    );
                    let want = fixed_step_walk(
                        &premul,
                        w,
                        h,
                        xf,
                        yf,
                        gx,
                        gy,
                        driver,
                        driver_value,
                        &settings,
                        &resolved,
                    );
                    assert_eq!(
                        (got.0.to_bits(), got.1.to_bits()),
                        (want.0.to_bits(), want.1.to_bits()),
                        "at {x},{y}, channel {channel}"
                    );
                }
            }
        }
        let full = render(settings, &img);
        let region = Region {
            x: 4,
            y: 3,
            width: 17,
            height: 11,
        };
        assert_eq!(render_region(settings, &img, region), full.crop(region));
    }

    #[test]
    fn defaults_are_the_originals() {
        let d = Settings::default();
        assert_eq!(d.intensity, 20.0);
        assert_eq!(d.angle_deg, 90.0);
        assert_eq!(d.steps, 8);
        assert_eq!(d.routing, Routing::Forward);
        assert_eq!(d.custom_driver, [Channel::G, Channel::B, Channel::R]);
        assert_eq!(d.edge_radius, 1.0);
        assert_eq!(d.edge_gain, 1.0);
        assert_eq!(d.edge_gamma, 1.0);
        assert_eq!(d.modulation, Modulation::Remaining);
        assert_eq!(d.custom_mod, [Channel::B, Channel::R, Channel::G]);
        assert!(!d.invert_modulation);
        assert_eq!(d.blur, 0.0);
        assert_eq!(d.morphology, 0.0);
        assert_eq!(d.filter_radius, 2.0);
        assert_eq!(d.iterations, 1);
        assert_eq!(d.mix, 1.0);
        // Popup tables and conversions.
        assert_eq!(
            Routing::LABELS,
            [
                "Forward",
                "Backward",
                "Swap R/G",
                "Swap G/B",
                "Swap B/R",
                "Luminance",
                "Custom"
            ]
        );
        assert_eq!(
            Modulation::LABELS,
            ["Remaining", "Driver", "Self", "Luminance", "None", "Custom"]
        );
        assert_eq!(Channel::LABELS, ["R", "G", "B", "Luminance", "None"]);
        assert_eq!(Routing::from_popup(1), Routing::Forward);
        assert_eq!(Routing::from_popup(7), Routing::Custom);
        assert_eq!(Routing::from_popup(0), Routing::DEFAULT);
        assert_eq!(Routing::from_popup(99), Routing::DEFAULT);
        assert_eq!(Modulation::from_popup(3), Modulation::Own);
        assert_eq!(Modulation::from_popup(0), Modulation::DEFAULT);
        assert_eq!(Channel::from_popup(4), Channel::Luma);
        assert_eq!(Channel::from_popup(5), Channel::None);
        assert_eq!(Channel::from_popup(1), Channel::R);
        // The constants of the algorithm.
        assert_eq!(LUMA_WEIGHTS, [0.2126, 0.7152, 0.0722]);
        assert_eq!(ALPHA_EPSILON, 1e-6);
        assert_eq!(GRADIENT_EPSILON, 1e-5);
        assert_eq!(FAST_GRADIENT_MAX_RADIUS, 1.0);
    }

    #[test]
    fn routing_tables_match_the_original() {
        use Channel::*;
        let custom = [None, Luma, R];
        assert_eq!(Routing::Forward.drivers(custom), [G, B, R]);
        assert_eq!(Routing::Backward.drivers(custom), [B, R, G]);
        assert_eq!(Routing::SwapRG.drivers(custom), [G, R, B]);
        assert_eq!(Routing::SwapGB.drivers(custom), [R, B, G]);
        assert_eq!(Routing::SwapBR.drivers(custom), [B, G, R]);
        assert_eq!(Routing::Luma.drivers(custom), [Luma, Luma, Luma]);
        assert_eq!(Routing::Custom.drivers(custom), custom);
        // Modulation resolution.
        let fwd = Routing::Forward.drivers(custom);
        // Remaining of the forward routing is the Python
        // reference's default modulation tuple (B, R, G).
        assert_eq!(Modulation::Remaining.channels(fwd, custom), [B, R, G]);
        assert_eq!(Modulation::Driver.channels(fwd, custom), fwd);
        assert_eq!(Modulation::Own.channels(fwd, custom), [R, G, B]);
        assert_eq!(Modulation::Luma.channels(fwd, custom), [Luma; 3]);
        assert_eq!(Modulation::None.channels(fwd, custom), [None; 3]);
        assert_eq!(Modulation::Custom.channels(fwd, custom), custom);
        // Remaining falls back to luma when the third channel is
        // not unique: driver == own, or driver is luma / none.
        assert_eq!(remaining(0, R), Luma);
        assert_eq!(remaining(1, Luma), Luma);
        assert_eq!(remaining(2, None), Luma);
        assert_eq!(remaining(0, G), B);
        assert_eq!(remaining(0, B), G);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            intensity: 99999.0,
            angle_deg: -99999.0,
            steps: 0,
            edge_radius: 0.0,
            edge_gain: -1.0,
            edge_gamma: 0.0,
            blur: 99.0,
            morphology: -99.0,
            filter_radius: 999.0,
            iterations: 0,
            mix: 2.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.intensity, MAX_INTENSITY);
        assert_eq!(s.angle_deg, MIN_ANGLE);
        assert_eq!(s.steps, MIN_STEPS);
        assert_eq!(s.edge_radius, MIN_EDGE_RADIUS);
        assert_eq!(s.edge_gain, MIN_EDGE_GAIN);
        assert_eq!(s.edge_gamma, MIN_EDGE_GAMMA);
        assert_eq!(s.blur, MAX_BLUR);
        assert_eq!(s.morphology, MIN_MORPHOLOGY);
        assert_eq!(s.filter_radius, MAX_FILTER_RADIUS);
        assert_eq!(s.iterations, MIN_ITERATIONS);
        assert_eq!(s.mix, MAX_MIX);
        let s = Settings {
            intensity: f32::NAN,
            angle_deg: f32::INFINITY,
            edge_radius: f32::NAN,
            edge_gain: f32::NAN,
            edge_gamma: f32::INFINITY,
            blur: f32::NAN,
            morphology: f32::NAN,
            filter_radius: f32::NAN,
            mix: f32::NEG_INFINITY,
            steps: 999,
            iterations: 999,
            ..Settings::default()
        }
        .sanitized();
        let d = Settings::default();
        assert_eq!(s.intensity, d.intensity);
        assert_eq!(s.angle_deg, d.angle_deg);
        assert_eq!(s.edge_radius, d.edge_radius);
        assert_eq!(s.edge_gain, d.edge_gain);
        assert_eq!(s.edge_gamma, d.edge_gamma);
        assert_eq!(s.blur, d.blur);
        assert_eq!(s.morphology, d.morphology);
        assert_eq!(s.filter_radius, d.filter_radius);
        assert_eq!(s.mix, d.mix);
        assert_eq!(s.steps, MAX_STEPS);
        assert_eq!(s.iterations, MAX_ITERATIONS);
    }

    #[test]
    fn filter_enabled_rule() {
        let d = Settings::default();
        assert!(!d.filter_enabled());
        assert!(Settings { blur: 0.5, ..d }.filter_enabled());
        assert!(Settings {
            morphology: -0.5,
            ..d
        }
        .filter_enabled());
        // Radius 0 disables even with strengths set (the C# rule).
        assert!(!Settings {
            blur: 0.5,
            filter_radius: 0.0,
            ..d
        }
        .filter_enabled());
    }

    #[test]
    fn mix_zero_and_intensity_zero_are_the_identity() {
        // Opaque, in-range pixels: no blend or no travel both
        // pass the centre value straight through.
        let img = image(31, 21, |x, y| {
            [
                ((x * 7 + y * 3) % 13) as f32 / 12.0,
                x as f32 / 30.0,
                y as f32 / 20.0,
                1.0,
            ]
        });
        for s in [
            Settings {
                mix: 0.0,
                ..Settings::default()
            },
            Settings {
                intensity: 0.0,
                ..Settings::default()
            },
            Settings {
                intensity: 0.0,
                steps: 64,
                iterations: 3,
                angle_deg: -123.0,
                routing: Routing::Luma,
                ..Settings::default()
            },
        ] {
            assert_eq!(render(s, &img), img, "{s:?}");
        }
    }

    #[test]
    fn iterations_zero_is_the_identity_and_range_ends_are_finite() {
        let img = image(31, 21, |x, y| {
            [
                ((x * 7 + y * 3) % 13) as f32 / 12.0,
                x as f32 / 30.0,
                y as f32 / 20.0,
                1.0,
            ]
        });
        assert_eq!(
            render(
                Settings {
                    iterations: 0,
                    ..Settings::default()
                },
                &img
            ),
            img
        );
        for s in [
            Settings {
                edge_radius: 0.0,
                ..Settings::default()
            },
            Settings {
                steps: MAX_STEPS,
                edge_radius: MAX_EDGE_RADIUS,
                edge_gain: MAX_EDGE_GAIN,
                filter_radius: MAX_FILTER_RADIUS,
                blur: 1.0,
                iterations: 4,
                ..Settings::default()
            },
        ] {
            assert!(
                render(s, &img)
                    .pixels
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite()),
                "{s:?}"
            );
        }
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = image(1920, 1080, |x, y| {
            [
                ((x ^ y) % 256) as f32 / 255.0,
                x as f32 / 1919.0,
                y as f32 / 1079.0,
                1.0,
            ]
        });
        let d = Settings::default();
        for s in [
            d,
            Settings {
                steps: 64,
                iterations: 8,
                ..d
            },
            Settings {
                steps: MAX_STEPS,
                ..d
            },
            Settings {
                iterations: MAX_ITERATIONS,
                ..d
            },
            Settings {
                steps: MAX_STEPS,
                iterations: MAX_ITERATIONS,
                blur: 1.0,
                filter_radius: MAX_FILTER_RADIUS,
                ..d
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!(
                "ZZ steps {} iter {} filt {} {:.0}ms",
                s.steps,
                s.iterations,
                s.filter_radius,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    }

    #[test]
    fn flat_image_is_the_identity() {
        // No gradients anywhere: nothing walks, and the filter
        // taps all equal the value, at any settings.
        let img = image(37, 29, |_, _| [0.3, 0.55, 0.8, 0.6]);
        for s in [
            Settings::default(),
            Settings {
                intensity: MAX_INTENSITY,
                steps: 64,
                iterations: 8,
                edge_radius: 33.0,
                blur: 2.0,
                morphology: 1.0,
                filter_radius: 9.0,
                ..Settings::default()
            },
            Settings {
                angle_deg: 0.0,
                routing: Routing::Backward,
                modulation: Modulation::None,
                morphology: -1.0,
                blur: 4.0,
                ..Settings::default()
            },
        ] {
            assert_eq!(render(s, &img), img, "{s:?}");
        }
    }

    #[test]
    fn fully_transparent_pixels_output_zero() {
        // The original zeroes the colour of alpha-0 pixels, even
        // at Mix = 0, and their taps never leak colour (the
        // fallback replaces them).
        let img = image(16, 16, |x, y| {
            if (x + y) % 2 == 0 {
                [0.9, 0.2, 0.4, 0.0]
            } else {
                [0.1, 0.8, 0.3, 0.0]
            }
        });
        for s in [
            Settings::default(),
            Settings {
                mix: 0.0,
                ..Settings::default()
            },
        ] {
            let out = render(s, &img);
            assert!(out.pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
        }
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = ((x * 11 + y * 5) % 9) as f32 / 8.0;
            [v, 0.4, 0.9, ((x + y) % 5) as f32 * 0.25]
        });
        for s in [
            Settings::default(),
            Settings {
                iterations: 3,
                blur: 1.0,
                morphology: 0.5,
                ..Settings::default()
            },
        ] {
            let out = render(s, &img);
            for (p, q) in out.pixels.iter().zip(&img.pixels) {
                assert_eq!(p[3], q[3], "{s:?}");
            }
        }
    }

    #[test]
    fn angle_90_flows_along_a_vertical_edge_without_changing_it() {
        // The image is constant along y and the gradient points
        // along +x; rotating by 90° walks purely vertically,
        // where every sample equals the centre value. The output
        // is bit-identical even at the edge.
        let img = step_image(48, 32);
        let out = render(
            Settings {
                routing: Routing::Luma,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
        // At 0° the walk crosses the edge: pixels near the edge
        // change, pixels beyond the travel's reach do not.
        let out = render(
            Settings {
                routing: Routing::Luma,
                angle_deg: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_ne!(out.pixels[16 * 48 + 23], img.pixels[16 * 48 + 23]);
        assert_eq!(out.pixels[16 * 48 + 2], img.pixels[16 * 48 + 2]);
        assert_eq!(out.pixels[16 * 48 + 45], img.pixels[16 * 48 + 45]);
    }

    #[test]
    fn steps_split_the_same_travel_on_a_straight_gradient() {
        // A linear ramp has a constant gradient, so the path is
        // straight and the step count cannot change the result
        // (beyond float dust in the accumulated position).
        let (w, h) = (64, 16);
        let img = image(w, h, |x, _| {
            let v = x as f32 / (w - 1) as f32;
            [v, 0.5 * v, 1.0 - v, 1.0]
        });
        let at = |steps: u32| {
            render(
                Settings {
                    routing: Routing::Luma,
                    angle_deg: 0.0,
                    steps,
                    ..Settings::default()
                },
                &img,
            )
        };
        let one = at(1);
        let eight = at(8);
        assert_ne!(one, img); // the ramp really does move
                              // Interior only: at the frame edge the clamped taps halve
                              // the gradient, so the premise (constant gradient) does
                              // not hold there and the paths legitimately differ.
        for y in 0..h {
            for x in 8..w - 8 {
                let p = one.pixels[y * w + x];
                let q = eight.pixels[y * w + x];
                for c in 0..4 {
                    assert!((p[c] - q[c]).abs() < 1e-5, "{p:?} vs {q:?} at {x},{y}");
                }
            }
        }
    }

    #[test]
    fn fast_gradient_matches_the_sobel_form() {
        // At pixel centres the 4-tap form is Sobel/4 exactly (in
        // exact arithmetic); compare against a direct 8-tap
        // evaluation over the same signal taps.
        let img = image(24, 18, |x, y| {
            [
                ((x * 5 + y * 7) % 11) as f32 / 10.0,
                ((x * 3 + y) % 7) as f32 / 6.0,
                0.42,
                1.0,
            ]
        });
        let (w, h) = (24, 18);
        let mut premul = vec![[0.0f32; 4]; w * h];
        for (o, p) in premul.iter_mut().zip(&img.pixels) {
            *o = [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]];
        }
        for y in 0..h {
            for x in 0..w {
                let (xf, yf) = (x as f32, y as f32);
                let center = unpremul(sample_premul(&premul, w, h, xf, yf));
                let fallback = signals(center);
                let (gx, gy) = signal_gradient(&premul, w, h, xf, yf, 1.0, fallback);
                // Direct Sobel at radius 1 over signal taps.
                let (mut sx, mut sy) = ([0.0f32; 4], [0.0f32; 4]);
                for i in 0..9 {
                    if SOBEL_X[i] == 0.0 && SOBEL_Y[i] == 0.0 {
                        continue;
                    }
                    let tap = sample_signals(
                        &premul,
                        w,
                        h,
                        xf + OFFSETS[i].0 as f32,
                        yf + OFFSETS[i].1 as f32,
                        fallback,
                    );
                    for j in 0..4 {
                        sx[j] += SOBEL_X[i] * tap[j];
                        sy[j] += SOBEL_Y[i] * tap[j];
                    }
                }
                for j in 0..4 {
                    assert!(
                        (gx[j] - sx[j] * 0.25).abs() < 1e-6,
                        "gx[{j}] at {x},{y}: {} vs {}",
                        gx[j],
                        sx[j] * 0.25
                    );
                    assert!((gy[j] - sy[j] * 0.25).abs() < 1e-6, "gy[{j}] at {x},{y}");
                }
            }
        }
    }

    #[test]
    fn driver_none_never_displaces_its_channel() {
        // A None driver has no gradient: its channel is sampled
        // at the centre, bit-exact, while the other channels
        // (driven by luma across the edge) do move.
        let img = step_image(48, 32);
        let out = render(
            Settings {
                routing: Routing::Custom,
                custom_driver: [Channel::None, Channel::Luma, Channel::Luma],
                angle_deg: 0.0,
                ..Settings::default()
            },
            &img,
        );
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(p[0], q[0]);
        }
        assert_ne!(out.pixels[16 * 48 + 23][1], img.pixels[16 * 48 + 23][1]);
    }

    #[test]
    fn transparent_taps_fall_back_to_the_centre_value() {
        // Left half opaque red, right half fully transparent
        // (with garbage green in the stored colour). Nothing may
        // pull the garbage — or black — into the opaque side:
        // every channel of every opaque pixel stays exactly the
        // red it started with, because valid taps are red and
        // transparent taps fall back to the centre value.
        let (w, h) = (32, 24);
        let img = image(w, h, |x, _| {
            if x < w / 2 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 1.0, 0.0, 0.0]
            }
        });
        let out = render(
            Settings {
                intensity: 60.0,
                steps: 16,
                angle_deg: 0.0,
                routing: Routing::Luma,
                ..Settings::default()
            },
            &img,
        );
        for y in 0..h {
            for x in 0..w / 2 {
                assert_eq!(out.pixels[y * w + x], [1.0, 0.0, 0.0, 1.0], "{x},{y}");
            }
            for x in w / 2..w {
                assert_eq!(out.pixels[y * w + x], [0.0, 0.0, 0.0, 0.0], "{x},{y}");
            }
        }
    }

    #[test]
    fn modulation_filter_at_zero_intensity() {
        // With no travel, the filter works around the pixel
        // itself: Blur at full strength with Modulation = None
        // (m = 1) replaces the value by the exact 3x3 mean,
        // Morphology ±100% by the max / min.
        let (w, h) = (5, 5);
        let img = image(w, h, |x, y| {
            let v = (y * w + x) as f32 / 24.0;
            [v, 1.0 - v, 0.5, 1.0]
        });
        let base = Settings {
            intensity: 0.0,
            modulation: Modulation::None,
            filter_radius: 1.0,
            ..Settings::default()
        };
        let center = 2 * w + 2;
        // Direct 3x3 mean of R around (2,2).
        let mut sum = 0.0f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                sum += img.pixels[(2 + dy) as usize * w + (2 + dx) as usize][0];
            }
        }
        let blurred = render(Settings { blur: 1.0, ..base }, &img);
        assert!(
            (blurred.pixels[center][0] - sum / 9.0).abs() < 1e-6,
            "{} vs {}",
            blurred.pixels[center][0],
            sum / 9.0
        );
        let dilated = render(
            Settings {
                morphology: 1.0,
                ..base
            },
            &img,
        );
        assert_eq!(dilated.pixels[center][0], img.pixels[3 * w + 3][0]);
        let eroded = render(
            Settings {
                morphology: -1.0,
                ..base
            },
            &img,
        );
        assert_eq!(eroded.pixels[center][0], img.pixels[w + 1][0]);
        // Modulation scales the blend: with the default
        // Remaining source on the forward routing, R's weight is
        // its B value (0.5 here), so Blur 100% lands halfway.
        let half = render(
            Settings {
                blur: 1.0,
                modulation: Modulation::Remaining,
                ..base
            },
            &img,
        );
        let c = img.pixels[center][0];
        assert!(
            (half.pixels[center][0] - (c + (sum / 9.0 - c) * 0.5)).abs() < 1e-6,
            "{}",
            half.pixels[center][0]
        );
    }

    #[test]
    fn iterations_feed_the_output_back() {
        // Iterations = 2 must equal two separate default passes.
        let img = step_image(48, 32);
        let s = Settings {
            routing: Routing::Luma,
            angle_deg: 0.0,
            ..Settings::default()
        };
        let twice = render(Settings { iterations: 2, ..s }, &img);
        let manual = render(s, &render(s, &img));
        assert_eq!(twice, manual);
        // And it visibly accumulates beyond a single pass.
        let once = render(s, &img);
        assert_ne!(twice, once);
    }

    #[test]
    fn gain_scales_the_response_to_a_soft_edge() {
        // A gentle ramp edge: at 50% gain the near-edge pixel
        // barely moves; at 400% it moves much further.
        let (w, h) = (64, 16);
        let img = image(w, h, |x, _| {
            let t = ((x as f32 - 24.0) / 16.0).clamp(0.0, 1.0);
            let v = 0.3 + 0.2 * t;
            [v, v, v, 1.0]
        });
        let change = |gain: f32| {
            let out = render(
                Settings {
                    routing: Routing::Luma,
                    angle_deg: 0.0,
                    edge_gain: gain,
                    ..Settings::default()
                },
                &img,
            );
            (out.pixels[8 * w + 32][0] - img.pixels[8 * w + 32][0]).abs()
        };
        let (lo, hi) = (change(0.5), change(4.0));
        assert!(hi > lo + 0.01, "gain 0.5: {lo}, gain 4: {hi}");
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
        let img = image(61, 43, |x, y| {
            let v = ((x as f32 * 0.37).sin() * 0.5 + 0.5) * (y as f32 / 42.0);
            [v, 1.0 - v, 0.5, 1.0]
        });
        let s = Settings {
            edge_radius: 2.5,
            blur: 0.8,
            morphology: 0.4,
            iterations: 2,
            ..Settings::default()
        };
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
        let out = render(
            Settings {
                blur: 1.0,
                morphology: 0.5,
                iterations: 2,
                ..Settings::default()
            },
            &img,
        );
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
            assert!((0.0..=1.0).contains(&p[3]), "{p:?}");
            // The per-pass clip is the original's: colour lands
            // in 0..1.
            for c in 0..3 {
                assert!((0.0..=1.0).contains(&p[c]), "{p:?}");
            }
        }
    }
}
