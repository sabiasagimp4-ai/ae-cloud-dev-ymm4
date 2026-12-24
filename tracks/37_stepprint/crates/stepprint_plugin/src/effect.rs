//! StepPrint: step printing (frame hold + shutter compositing),
//! the host-independent core. A Rust port of the author's own
//! YMM4 effect Sa_stepprint (C# / Direct2D), re-implemented
//! statelessly for the AE model.
//!
//! The original kept a ring buffer of past frames inside the
//! effect instance, so its output depended on playback history:
//! seeking, rendering frames out of order or rendering on a
//! render farm could all change the picture. This port is a pure
//! function of the frames in a window around the held frame: the
//! plug-in checks the input layer out at the window's times in
//! PreRender (the kit's multi-time checkout) and composites
//! exactly those frames, so the same timeline time always
//! produces the same output, whatever happened before.
//!
//! The algorithm, transcribed from the original's
//! StepPrintProcessor / StepCompositor / CompositeGraph:
//!
//! 1. The **step grid** quantises the current frame `f` to a
//!    held **base frame** `b`: the latest grid start `<= f`,
//!    where grid starts are `k * Hold - Phase` plus an optional
//!    per-cell jitter from a deterministic integer hash.
//! 2. The **window** is the `Shutter` frames `b, b-1, ...`
//!    (age 0 = the base frame). A layer of age `a` weighs
//!    `(1 - Decay)^a`; layers under weight 1/1024 are dropped.
//! 3. Layers composite in premultiplied float space by one of
//!    three methods: **Average** (exposure-weighted mean — the
//!    classic shutter blur), **Stack** (W3C blend-mode merges in
//!    age order, either direction), or **Motion** (absolute
//!    difference against the base frame, weighted-summed).
//!    An optional luminance **threshold mask** restricts the
//!    older layers' contribution (Average merges the masked
//!    layers over the plain average; Stack masks every layer
//!    except the base; Motion masks each difference).
//! 4. **Shake** (per-held-frame random offset / rotation / zoom
//!    from the same hash) resamples the composited frame.
//!
//! Scope cuts against the original, forced by the AE model (see
//! the track README): child effects (an AE effect cannot host
//! other effects), the optical-flow Motion Blur stage, and the
//! 8-bit Lightweight cache mode are not ported; the blend-mode
//! list is pruned to the modes with known closed forms.
//!
//! All accumulation runs per pixel in a fixed layer order, so
//! the result is worker-count invariant; transcendentals go
//! through `ae_detmath` like everywhere else in this repo.

use ae_plugin_kit::alpha::{premultiply, unpremultiply, unpremultiply_in_place};
use ae_plugin_kit::image::{finite_or_zero, Image};
use ae_plugin_kit::parallel::for_each_row_chunk;
use ae_plugin_kit::pixels::Rgba;

// ---------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------

/// Composite method popup (1-based, the original's order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Average = 1,
    Stack,
    Motion,
}

impl Method {
    pub const LABELS: [&str; 3] = ["Average", "Blend Modes", "Absolute Difference"];
    pub const DEFAULT: Self = Self::Average;

    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::Stack,
            3 => Self::Motion,
            _ => Self::Average,
        }
    }
}

/// Blend mode popup (1-based): the original's 33 modes pruned to
/// the ones with known closed forms in the W3C compositing model
/// (the same set the original's CompositeGraph implements with
/// blend effects). "Linear Dodge (Add)" and "Add" collapse into
/// Add, as they do in the original's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    Normal = 1,
    Add,
    Subtract,
    Screen,
    Multiply,
    Lighten,
    Darken,
    Difference,
    ColorDodge,
    ColorBurn,
    Overlay,
    SoftLight,
    HardLight,
    Divide,
    Exclusion,
}

impl BlendMode {
    pub const LABELS: [&str; 15] = [
        "Normal",
        "Add",
        "Subtract",
        "Screen",
        "Multiply",
        "Lighten",
        "Darken",
        "Difference",
        "Color Dodge",
        "Color Burn",
        "Overlay",
        "Soft Light",
        "Hard Light",
        "Divide",
        "Exclusion",
    ];
    pub const DEFAULT: Self = Self::Add;

    pub fn from_popup(v: i32) -> Self {
        match v {
            1 => Self::Normal,
            3 => Self::Subtract,
            4 => Self::Screen,
            5 => Self::Multiply,
            6 => Self::Lighten,
            7 => Self::Darken,
            8 => Self::Difference,
            9 => Self::ColorDodge,
            10 => Self::ColorBurn,
            11 => Self::Overlay,
            12 => Self::SoftLight,
            13 => Self::HardLight,
            14 => Self::Divide,
            15 => Self::Exclusion,
            _ => Self::Add,
        }
    }
}

/// Stack order popup (1-based, the original's order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackOrder {
    PastOnTop = 1,
    BaseOnTop,
}

impl StackOrder {
    pub const LABELS: [&str; 2] = ["Past on Top", "Base on Top"];
    pub const DEFAULT: Self = Self::PastOnTop;

    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::BaseOnTop,
            _ => Self::PastOnTop,
        }
    }
}

/// Threshold target popup (1-based, the original's order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThresholdTarget {
    Bright = 1,
    Dark,
}

impl ThresholdTarget {
    pub const LABELS: [&str; 2] = ["Bright", "Dark"];
    pub const DEFAULT: Self = Self::Bright;

    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::Dark,
            _ => Self::Bright,
        }
    }
}

pub const MIN_HOLD_FRAMES: i32 = 1;
pub const MAX_HOLD_FRAMES: i32 = 240;

/// The slider's range end for Hold Frames (larger values can be typed in).
pub const SLIDER_MAX_HOLD_FRAMES: i32 = 24;
pub const MIN_SHUTTER_FRAMES: i32 = 1;
pub const MAX_SHUTTER_FRAMES: i32 = 48;

/// The slider's range end for Shutter Frames (larger values can be typed in).
pub const SLIDER_MAX_SHUTTER_FRAMES: i32 = 24;
/// Decay slider: 0..100 (%), stored as a fraction.
pub const MIN_DECAY: f32 = 0.0;
pub const MAX_DECAY: f32 = 100.0;
pub const MIN_PHASE_OFFSET: i32 = 0;
pub const MAX_PHASE_OFFSET: i32 = 239;

/// The slider's range end for Phase Offset (larger values can be typed in).
pub const SLIDER_MAX_PHASE_OFFSET: i32 = 23;
/// Jitter slider: 0..100 (%), stored as a fraction.
pub const MIN_JITTER: f32 = 0.0;
pub const MAX_JITTER: f32 = 100.0;
/// Seed: valid 0..9999, the slider shows 0..999.
pub const MIN_SEED: i32 = 0;
pub const MAX_SEED: i32 = 9999;
pub const SLIDER_MAX_SEED: i32 = 999;
/// Threshold slider: 0..100 (%), stored as a fraction; 0 disables
/// the mask entirely.
pub const MIN_THRESHOLD: f32 = 0.0;
pub const MAX_THRESHOLD: f32 = 100.0;
/// Threshold softness slider: 0..100 (%), stored as a fraction.
pub const MIN_SOFTNESS: f32 = 0.0;
pub const MAX_SOFTNESS: f32 = 100.0;
/// Shake position: valid 0..10000 px, the slider shows 0..100.
pub const MIN_SHAKE_POSITION: f32 = 0.0;
pub const MAX_SHAKE_POSITION: f32 = 10000.0;
pub const SLIDER_MAX_SHAKE_POSITION: f32 = 100.0;
/// Shake rotation: 0..360 degrees.
pub const MIN_SHAKE_ROTATION: f32 = 0.0;
pub const MAX_SHAKE_ROTATION: f32 = 360.0;
/// Shake zoom: valid 0..90 (%), the slider shows 0..20; stored
/// as a fraction.
pub const MIN_SHAKE_ZOOM: f32 = 0.0;
pub const MAX_SHAKE_ZOOM: f32 = 90.0;
pub const SLIDER_MAX_SHAKE_ZOOM: f32 = 20.0;

/// Effect settings, post-conversion (the plug-in's `settings()`
/// and the preview's `parse_settings` produce exactly this):
/// percentages already divided, shake zoom already a fraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Frames each held (displayed) frame lasts: the step grid's
    /// cell size.
    pub hold_frames: i32,
    /// Frames composited per output frame, counting back from
    /// the base frame.
    pub shutter_frames: i32,
    pub method: Method,
    pub blend_mode: BlendMode,
    pub stack_order: StackOrder,
    /// Per-age weight decay, 0..1.
    pub decay: f32,
    /// Grid phase shift, in frames.
    pub phase_offset: i32,
    /// Per-cell grid jitter amount, 0..1.
    pub jitter: f32,
    pub seed: i32,
    /// Luminance threshold, 0..1; 0 disables the mask.
    pub threshold: f32,
    pub threshold_target: ThresholdTarget,
    /// Threshold feather width, 0..1.
    pub threshold_softness: f32,
    /// Shake amplitude, pixels.
    pub shake_position: f32,
    /// Shake amplitude, degrees.
    pub shake_rotation: f32,
    /// Shake amplitude, as a scale fraction (0.2 = ±20%).
    pub shake_zoom: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            hold_frames: 3,
            shutter_frames: 3,
            method: Method::DEFAULT,
            blend_mode: BlendMode::DEFAULT,
            stack_order: StackOrder::DEFAULT,
            decay: 0.0,
            phase_offset: 0,
            jitter: 0.0,
            seed: 0,
            threshold: 0.0,
            threshold_target: ThresholdTarget::DEFAULT,
            threshold_softness: 0.10,
            shake_position: 0.0,
            shake_rotation: 0.0,
            shake_zoom: 0.0,
        }
    }
}

impl Settings {
    fn hold(&self) -> i64 {
        self.hold_frames.clamp(MIN_HOLD_FRAMES, MAX_HOLD_FRAMES) as i64
    }

    fn shutter(&self) -> usize {
        self.shutter_frames
            .clamp(MIN_SHUTTER_FRAMES, MAX_SHUTTER_FRAMES) as usize
    }

    fn threshold_enabled(&self) -> bool {
        self.threshold > 0.0
    }

    fn shake_enabled(&self) -> bool {
        self.shake_position > 0.0 || self.shake_rotation > 0.0 || self.shake_zoom > 0.0
    }
}

// ---------------------------------------------------------------------
// Deterministic hash and the step grid
// ---------------------------------------------------------------------

/// The original's integer hash (SplitMix64-style finaliser over
/// a linear combination), returning a value in [-1, 1). Pure
/// integer arithmetic, so grid jitter and shake are identical on
/// every machine and every run — the property the stateless
/// design stands on.
pub fn hash01(seed: i32, k: i64, salt: i32) -> f64 {
    let mut z = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((k as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB)
        .wrapping_add((salt as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (2.0 / 9007199254740992.0) - 1.0
}

/// Start frame of grid cell `k`: `k * Hold - Phase`, plus — only
/// when jitter is on — a hash offset of up to half a cell,
/// rounded ties-to-even exactly like the original's
/// `Math.Round` default.
pub fn grid_start(s: &Settings, k: i64) -> i64 {
    let hold = s.hold();
    let mut start = k * hold - s.phase_offset as i64;
    if s.jitter > 0.0 {
        let range = (hold - 1) / 2;
        if range > 0 {
            start +=
                (s.jitter as f64 * range as f64 * hash01(s.seed, k, 0)).round_ties_even() as i64;
        }
    }
    start
}

/// The held (base) frame for timeline frame `frame`: the latest
/// grid start `<= frame`, clamped at 0. Transcribed from the
/// original's `StepGrid.Base`, which probes the cells around the
/// phase-shifted quotient — jitter can push a start across the
/// plain quotient boundary in either direction.
pub fn base_frame(s: &Settings, frame: i64) -> i64 {
    let hold = s.hold();
    let k = (frame + s.phase_offset as i64).div_euclid(hold);
    for i in [k + 1, k, k - 1] {
        let start = grid_start(s, i);
        if start <= frame {
            return start.max(0);
        }
    }
    0
}

/// The window's frame numbers for timeline frame `frame`,
/// youngest first: `[b, b-1, ..., b-Shutter+1]` with negative
/// frames dropped (frames before the layer starts do not
/// exist). This is the list the plug-in checks out in PreRender.
pub fn window_frames(s: &Settings, frame: i64) -> Vec<i64> {
    let b = base_frame(s, frame);
    (0..s.shutter() as i64)
        .map(|age| b - age)
        .filter(|g| *g >= 0)
        .collect()
}

/// Weight of the layer of the given age: `(1 - Decay)^age`,
/// computed in f64 through `ae_detmath` (the repo's determinism
/// rule) like the original's `MathF.Pow` in f32 intent.
fn layer_weight(s: &Settings, age: usize) -> f32 {
    ae_detmath::pow(1.0 - s.decay as f64, age as f64) as f32
}

/// Layers lighter than this are dropped (the original's cutoff).
const MIN_LAYER_WEIGHT: f32 = 1.0 / 1024.0;

// ---------------------------------------------------------------------
// Layers: premultiplied pixels + threshold mask
// ---------------------------------------------------------------------

/// One window frame. The premultiplied pixel and the threshold mask
/// are computed per pixel on demand (the same arithmetic the eager
/// buffers used to hold), so a frame is read once per use instead of
/// being copied into two whole-frame buffers first.
struct Layer<'a> {
    /// Straight RGBA as the host delivered it.
    img: &'a Image,
    /// Threshold mask ramp `(t, soft)`, when the mask is enabled.
    mask: Option<(f64, f64)>,
    target: ThresholdTarget,
    weight: f32,
}

impl<'a> Layer<'a> {
    fn build(s: &Settings, img: &'a Image, weight: f32) -> Layer<'a> {
        // The mask's softness floor keeps the ramp finite, as in
        // the original's mask builder.
        let mask = s.threshold_enabled().then(|| {
            (
                s.threshold as f64,
                (s.threshold_softness as f64).max(1.0 / 512.0),
            )
        });
        Layer {
            img,
            mask,
            target: s.threshold_target,
            weight,
        }
    }

    /// Premultiplied RGBA, sanitised finite.
    #[inline]
    fn premult(&self, i: usize) -> Rgba {
        let p = self.img.pixels[i];
        premultiply([
            finite_or_zero(p[0]),
            finite_or_zero(p[1]),
            finite_or_zero(p[2]),
            finite_or_zero(p[3]),
        ])
    }

    /// Threshold mask of pixel `i`; 1 when the mask is disabled.
    #[inline]
    fn mask_at(&self, i: usize) -> f32 {
        let Some((t, soft)) = self.mask else {
            return 1.0;
        };
        let p = self.img.pixels[i];
        // Rec.709 luma of the straight colour (the original reads it
        // from its float bitmap).
        let l = 0.2126 * finite_or_zero(p[0]) as f64
            + 0.7152 * finite_or_zero(p[1]) as f64
            + 0.0722 * finite_or_zero(p[2]) as f64;
        let v = match self.target {
            ThresholdTarget::Bright => (l - (t - soft)) / soft,
            ThresholdTarget::Dark => (1.0 - t + soft - l) / soft,
        };
        v.clamp(0.0, 1.0) as f32
    }

    /// The layer's contribution as a merge source: premultiplied
    /// pixels scaled by weight and, when the mask is enabled, by
    /// the mask (the original's DestinationIn step).
    #[inline]
    fn masked_weighted(&self, i: usize) -> Rgba {
        let p = self.premult(i);
        let m = self.mask_at(i);
        let f = self.weight * m;
        [p[0] * f, p[1] * f, p[2] * f, p[3] * f]
    }
}

// ---------------------------------------------------------------------
// Blend modes and the merge (W3C blend + source-over composite)
// ---------------------------------------------------------------------

/// Per-channel blend function B(Cb, Cs) on straight colours.
fn blend_channel(mode: BlendMode, cb: f32, cs: f32) -> f32 {
    match mode {
        BlendMode::Normal => cs,
        // Add is handled componentwise in `merge_px` (the
        // original's Composite Plus); this arm is never reached
        // through it.
        BlendMode::Add => cb + cs,
        BlendMode::Multiply => cb * cs,
        BlendMode::Screen => cb + cs - cb * cs,
        BlendMode::Darken => cb.min(cs),
        BlendMode::Lighten => cb.max(cs),
        BlendMode::Difference => (cb - cs).abs(),
        BlendMode::Exclusion => cb + cs - 2.0 * cb * cs,
        BlendMode::Overlay => {
            if cb <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        BlendMode::HardLight => {
            if cs <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        BlendMode::SoftLight => {
            if cs <= 0.5 {
                cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
            } else {
                let d = if cb <= 0.25 {
                    ((16.0 * cb - 12.0) * cb + 4.0) * cb
                } else {
                    cb.sqrt()
                };
                cb + (2.0 * cs - 1.0) * (d - cb)
            }
        }
        BlendMode::ColorBurn => {
            if cs <= 0.0 {
                0.0
            } else {
                (1.0 - (1.0 - cb) / cs).max(0.0)
            }
        }
        BlendMode::ColorDodge => {
            if cs >= 1.0 {
                1.0
            } else {
                (cb / (1.0 - cs)).min(1.0)
            }
        }
        BlendMode::Subtract => cb - cs,
        // The original maps Divide to a shader (PsDivide) whose
        // source is not public in the survey tree; this port
        // defines it as Cb / Cs with white for a black source,
        // the usual convention.
        BlendMode::Divide => {
            if cs <= 0.0 {
                1.0
            } else {
                cb / cs
            }
        }
    }
}

/// Merge `src` over `dst` (both premultiplied) with a blend
/// mode: the W3C formula the original's CompositeGraph encodes
/// as Blend + Composite effect pairs. Add is componentwise
/// (Composite Plus).
fn merge_px(dst: Rgba, src: Rgba, mode: BlendMode) -> Rgba {
    if mode == BlendMode::Add {
        return [
            dst[0] + src[0],
            dst[1] + src[1],
            dst[2] + src[2],
            dst[3] + src[3],
        ];
    }
    let ab = dst[3];
    let as_ = src[3];
    let cb = if ab > 0.0 {
        [dst[0] / ab, dst[1] / ab, dst[2] / ab]
    } else {
        [0.0; 3]
    };
    let cs = if as_ > 0.0 {
        [src[0] / as_, src[1] / as_, src[2] / as_]
    } else {
        [0.0; 3]
    };
    let ao = as_ + ab * (1.0 - as_);
    if ao <= 0.0 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mut out = [0.0f32; 4];
    for c in 0..3 {
        let b = blend_channel(mode, cb[c], cs[c]);
        let straight = (as_ * (1.0 - ab) * cs[c] + as_ * ab * b + (1.0 - as_) * ab * cb[c]) / ao;
        out[c] = straight * ao;
    }
    out[3] = ao;
    out
}

/// Clamp to the displayable range the way the original's final
/// D2D Clamp (straight alpha mode) does: un-premultiply, clamp
/// every channel to 0..=1, re-premultiply.
fn clamp_px(p: Rgba) -> Rgba {
    let a = p[3].clamp(0.0, 1.0);
    if a <= 0.0 || p[3] <= 0.0 {
        return [0.0, 0.0, 0.0, a];
    }
    let inv = 1.0 / p[3];
    [
        (p[0] * inv).clamp(0.0, 1.0) * a,
        (p[1] * inv).clamp(0.0, 1.0) * a,
        (p[2] * inv).clamp(0.0, 1.0) * a,
        a,
    ]
}

/// Apply `f(index, pixel) -> pixel` to every pixel of `acc`,
/// in parallel row chunks. `f` runs per pixel in a fixed order
/// of layers, so results do not depend on the worker count.
fn map_pixels(
    acc: &mut [Rgba],
    width: usize,
    workers: usize,
    f: impl Fn(usize, Rgba) -> Rgba + Sync,
) {
    for_each_row_chunk(acc, width, workers, |first_row, chunk| {
        let base = first_row * width;
        for (j, px) in chunk.iter_mut().enumerate() {
            *px = f(base + j, *px);
        }
    });
}

/// The final per-pixel step of a composite: un-premultiply right away
/// when nothing resamples the composite afterwards (the same function
/// the separate `unpremultiply_in_place` pass applies).
#[inline]
fn finish(px: Rgba, straight: bool) -> Rgba {
    if straight {
        unpremultiply(px)
    } else {
        px
    }
}

// ---------------------------------------------------------------------
// The three composite methods (premultiplied in, premultiplied out)
// ---------------------------------------------------------------------

// Each composite evaluates every layer for one pixel before moving
// on (one pass over the frame instead of one per layer); the
// per-pixel arithmetic and layer order are unchanged.

fn composite_average(
    s: &Settings,
    layers: &[Layer],
    width: usize,
    height: usize,
    workers: usize,
    straight: bool,
) -> Vec<Rgba> {
    let n = width * height;
    let total: f32 = layers.iter().map(|l| l.weight).sum();
    let factors: Vec<f32> = layers.iter().map(|l| l.weight / total).collect();
    let threshold = s.threshold_enabled();
    let mut acc = vec![[0.0f32; 4]; n];
    map_pixels(&mut acc, width, workers, |i, mut px| {
        if total > 0.0 {
            for (layer, &f) in layers.iter().zip(&factors) {
                let p = layer.premult(i);
                px = [
                    px[0] + p[0] * f,
                    px[1] + p[1] * f,
                    px[2] + p[2] * f,
                    px[3] + p[3] * f,
                ];
            }
        }
        if threshold {
            // The average is the backdrop; each layer's masked,
            // weighted contribution merges over it in age order.
            // Unlike the plain average this path clamps (the
            // original marks it as a CompositeGraph output).
            for layer in layers {
                px = merge_px(px, layer.masked_weighted(i), s.blend_mode);
            }
            px = clamp_px(px);
        }
        finish(px, straight)
    });
    acc
}

fn composite_stack(
    s: &Settings,
    layers: &[Layer],
    width: usize,
    height: usize,
    workers: usize,
    straight: bool,
) -> Vec<Rgba> {
    let last = layers.len() - 1;
    let base_on_top = s.stack_order == StackOrder::BaseOnTop && layers.len() > 1;
    let mut acc = vec![[0.0f32; 4]; width * height];
    map_pixels(&mut acc, width, workers, |i, _| {
        let px = if base_on_top {
            // Start from the oldest layer (masked, weighted) and
            // merge younger layers over it; the base frame merges
            // last, unmasked at full opacity.
            let mut px = layers[last].masked_weighted(i);
            for layer in layers[1..last].iter().rev() {
                px = merge_px(px, layer.masked_weighted(i), s.blend_mode);
            }
            merge_px(px, layers[0].premult(i), s.blend_mode)
        } else {
            // Past on Top (and the single-layer case): the base
            // frame is the backdrop; older layers merge over it in
            // age order, masked and weighted.
            let mut px = layers[0].premult(i);
            for layer in &layers[1..] {
                px = merge_px(px, layer.masked_weighted(i), s.blend_mode);
            }
            px
        };
        finish(clamp_px(px), straight)
    });
    acc
}

fn composite_motion(
    _s: &Settings,
    layers: &[Layer],
    width: usize,
    height: usize,
    workers: usize,
    straight: bool,
) -> Vec<Rgba> {
    let n = width * height;
    let base = &layers[0];
    let mut acc = vec![[0.0f32; 4]; n];
    if layers.len() == 1 {
        // The original differences the base frame against
        // itself: black RGB, alpha composited with itself. No
        // clamp on this path.
        map_pixels(&mut acc, width, workers, |i, _| {
            let b = base.premult(i);
            finish(merge_px(b, b, BlendMode::Difference), straight)
        });
        return acc;
    }
    let sum: f32 = layers[1..].iter().map(|l| l.weight).sum();
    let factors: Vec<f32> = layers[1..].iter().map(|l| l.weight / sum).collect();
    map_pixels(&mut acc, width, workers, |i, mut px| {
        if sum > 0.0 {
            for (layer, &f) in layers[1..].iter().zip(&factors) {
                let diff = merge_px(base.premult(i), layer.premult(i), BlendMode::Difference);
                let m = layer.mask_at(i) * f;
                px = [
                    px[0] + diff[0] * m,
                    px[1] + diff[1] * m,
                    px[2] + diff[2] * m,
                    px[3] + diff[3] * m,
                ];
            }
        }
        finish(clamp_px(px), straight)
    });
    acc
}

// ---------------------------------------------------------------------
// Shake
// ---------------------------------------------------------------------

/// Resample `img` (premultiplied) by the held frame's shake:
/// the original drives the layer's draw transform from
/// per-frame hash values; an AE effect cannot move the layer,
/// so the same transform is applied to the composited image
/// itself — translate / rotate / zoom about the centre,
/// bilinear, transparent outside.
fn apply_shake(img: &Image, s: &Settings, base: i64, workers: usize) -> Image {
    let dx = s.shake_position as f64 * hash01(s.seed, base, 1);
    let dy = s.shake_position as f64 * hash01(s.seed, base, 2);
    let dr_deg = s.shake_rotation as f64 * hash01(s.seed, base, 3);
    let dz = 1.0 + s.shake_zoom as f64 * hash01(s.seed, base, 4);
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 || dz == 0.0 {
        return img.clone();
    }
    let (sin, cos) = ae_detmath::sin_cos(dr_deg * std::f64::consts::PI / 180.0);
    let inv_dz = 1.0 / dz;
    let cx = w as f64 / 2.0;
    let cy = h as f64 / 2.0;
    let sample = |x: f64, y: f64| -> Rgba {
        // Pixel centres sit at half-integers; sample bilinearly.
        let fx = x - 0.5;
        let fy = y - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = (fx - x0) as f32;
        let ty = (fy - y0) as f32;
        let at = |ix: f64, iy: f64| -> Rgba {
            if ix >= 0.0 && iy >= 0.0 && ix < w as f64 && iy < h as f64 {
                img.pixels[iy as usize * w + ix as usize]
            } else {
                [0.0; 4]
            }
        };
        let c00 = at(x0, y0);
        let c10 = at(x0 + 1.0, y0);
        let c01 = at(x0, y0 + 1.0);
        let c11 = at(x0 + 1.0, y0 + 1.0);
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            out[c] = (c00[c] * (1.0 - tx) + c10[c] * tx) * (1.0 - ty)
                + (c01[c] * (1.0 - tx) + c11[c] * tx) * ty;
        }
        out
    };
    let mut out = Image::transparent(w, h);
    for_each_row_chunk(&mut out.pixels, w, workers, |first_row, chunk| {
        for (j, px) in chunk.iter_mut().enumerate() {
            let idx = first_row * w + j;
            let (ox, oy) = ((idx % w) as f64 + 0.5, (idx / w) as f64 + 0.5);
            let rx = ox - cx - dx;
            let ry = oy - cy - dy;
            let qx = cx + (cos * rx + sin * ry) * inv_dz;
            let qy = cy + (-sin * rx + cos * ry) * inv_dz;
            *px = sample(qx, qy);
        }
    });
    out
}

// ---------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------

/// Composite one output frame from its window.
///
/// `frames[age]` is the frame of age `age` (age 0 = the base
/// frame for `frame`, matching [`window_frames`] order); `None`
/// marks a frame the host could not provide, which the window
/// simply skips — the same seek-miss behaviour as the original.
/// Frames whose size differs from the first available frame are
/// skipped the same way. Returns `None` when no frame is
/// available at all; the caller then falls back to the current
/// frame itself.
///
/// The result is a straight-alpha image of the window's size.
pub fn render_window(
    s: &Settings,
    frames: &[Option<&Image>],
    frame: i64,
    workers: usize,
) -> Option<Image> {
    let mut layers: Vec<Layer> = Vec::new();
    let mut dims: Option<(usize, usize)> = None;
    for (age, frame_img) in frames.iter().enumerate() {
        let Some(img) = frame_img else { continue };
        if img.width == 0 || img.height == 0 {
            continue;
        }
        let d = (img.width, img.height);
        if dims.is_some_and(|dd| dd != d) {
            continue;
        }
        dims = Some(d);
        let w = layer_weight(s, age);
        if !layers.is_empty() && w < MIN_LAYER_WEIGHT {
            break;
        }
        layers.push(Layer::build(s, img, w));
    }
    let (width, height) = dims?;
    if layers.is_empty() {
        return None;
    }
    // Without shake the composites un-premultiply in the same pass.
    let shake = s.shake_enabled();
    let straight = !shake;
    let px = match s.method {
        Method::Average => composite_average(s, &layers, width, height, workers, straight),
        Method::Stack => composite_stack(s, &layers, width, height, workers, straight),
        Method::Motion => composite_motion(s, &layers, width, height, workers, straight),
    };
    let mut out = Image::new(width, height, px);
    if shake {
        out = apply_shake(&out, s, base_frame(s, frame), workers);
        for_each_row_chunk(&mut out.pixels, width, workers, |_, chunk| {
            unpremultiply_in_place(chunk);
        });
    }
    Some(out)
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: usize, h: usize, px: Rgba) -> Image {
        Image::new(w, h, vec![px; w * h])
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5
    }

    fn assert_px(img: &Image, i: usize, want: Rgba) {
        let got = img.pixels[i];
        assert!(
            (0..4).all(|c| approx(got[c], want[c])),
            "pixel {i}: got {got:?}, want {want:?}"
        );
    }

    // -- grid & hash ------------------------------------------------

    #[test]
    fn grid_without_jitter() {
        let mut s = Settings::default(); // hold 3, phase 0
        assert_eq!(base_frame(&s, 0), 0);
        assert_eq!(base_frame(&s, 2), 0);
        assert_eq!(base_frame(&s, 3), 3);
        assert_eq!(base_frame(&s, 7), 6);
        s.phase_offset = 2; // starts at ..., -2, 1, 4, 7
        assert_eq!(base_frame(&s, 0), 0);
        assert_eq!(base_frame(&s, 1), 1);
        assert_eq!(base_frame(&s, 3), 1);
        assert_eq!(base_frame(&s, 4), 4);
        s.hold_frames = 1;
        s.phase_offset = 0;
        assert_eq!(base_frame(&s, 9), 9);
    }

    #[test]
    fn grid_with_jitter_stays_sane() {
        let mut s = Settings::default();
        s.hold_frames = 5;
        s.jitter = 1.0;
        s.seed = 42;
        let mut prev = 0;
        for f in 0..300 {
            let b = base_frame(&s, f);
            assert!(b <= f, "base {b} after frame {f}");
            assert!(b >= prev, "base went backwards at {f}: {b} < {prev}");
            assert!(f - b < 12, "base {b} too far behind frame {f}");
            prev = b;
        }
        // Jitter actually moves some starts off the plain lattice.
        assert!((0..40).any(|k| grid_start(&s, k) != k * 5));
    }

    #[test]
    fn hash_is_deterministic_and_bounded() {
        for seed in [0, 1, 9999] {
            for k in -5..50 {
                for salt in 0..5 {
                    let v = hash01(seed, k, salt);
                    assert!((-1.0..1.0).contains(&v), "hash {v} out of range");
                    assert_eq!(v, hash01(seed, k, salt));
                }
            }
        }
        assert_ne!(hash01(0, 3, 0), hash01(0, 3, 1));
        assert_ne!(hash01(0, 3, 0), hash01(7, 3, 0));
    }

    #[test]
    fn window_frames_counts_back_from_base() {
        let s = Settings::default(); // hold 3, shutter 3
        assert_eq!(window_frames(&s, 7), vec![6, 5, 4]);
        assert_eq!(window_frames(&s, 2), vec![0]);
        assert_eq!(window_frames(&s, 0), vec![0]);
        let mut s2 = s;
        s2.shutter_frames = 1;
        assert_eq!(window_frames(&s2, 7), vec![6]);
    }

    // -- still behaviour ---------------------------------------------

    #[test]
    fn single_frame_at_defaults_is_identity() {
        let s = Settings::default();
        let img = Image::new(
            3,
            2,
            vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.25, 0.5, 0.75, 0.5],
                [0.0, 0.0, 0.0, 0.0],
                [0.1, 0.2, 0.3, 1.0],
                [0.9, 0.8, 0.7, 0.25],
                [0.0, 1.0, 0.0, 1.0],
            ],
        );
        let out = render_window(&s, &[Some(&img)], 0, 1).unwrap();
        for i in 0..6 {
            assert_px(&out, i, img.pixels[i]);
        }
    }

    #[test]
    fn time_zero_and_before_first_held_frame() {
        let s = Settings::default(); // hold 3: frames 0..2 all hold frame 0
        let f0 = solid(2, 2, [0.2, 0.4, 0.6, 1.0]);
        for f in 0..3 {
            let window: Vec<Option<&Image>> =
                window_frames(&s, f).iter().map(|_| Some(&f0)).collect();
            let out = render_window(&s, &window, f, 1).unwrap();
            assert_px(&out, 0, [0.2, 0.4, 0.6, 1.0]);
        }
        // No frames at all -> None (the caller falls back).
        assert!(render_window(&s, &[None, None], 0, 1).is_none());
        assert!(render_window(&s, &[], 0, 1).is_none());
        // A missing base frame is skipped; the next available
        // frame becomes the youngest layer.
        let out = render_window(&s, &[None, Some(&f0)], 5, 1).unwrap();
        assert_px(&out, 0, [0.2, 0.4, 0.6, 1.0]);
    }

    // -- methods ------------------------------------------------------

    #[test]
    fn average_of_two_frames() {
        let s = Settings::default();
        let red = solid(2, 1, [1.0, 0.0, 0.0, 1.0]);
        let blue = solid(2, 1, [0.0, 0.0, 1.0, 1.0]);
        let out = render_window(&s, &[Some(&red), Some(&blue)], 5, 1).unwrap();
        assert_px(&out, 0, [0.5, 0.0, 0.5, 1.0]);
    }

    #[test]
    fn average_respects_decay_weights() {
        let mut s = Settings::default();
        s.decay = 0.5;
        let white = solid(1, 1, [1.0, 1.0, 1.0, 1.0]);
        let black = solid(1, 1, [0.0, 0.0, 0.0, 1.0]);
        let out = render_window(&s, &[Some(&white), Some(&black)], 5, 1).unwrap();
        // weights 1 and 0.5 -> (1*1 + 0*0.5) / 1.5
        assert_px(&out, 0, [2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0]);
    }

    #[test]
    fn layers_under_the_weight_cutoff_are_dropped() {
        let mut s = Settings::default();
        s.decay = 0.99; // weights 1, 0.01, 0.0001 (< 1/1024)
        let white = solid(1, 1, [1.0, 1.0, 1.0, 1.0]);
        let black = solid(1, 1, [0.0, 0.0, 0.0, 1.0]);
        let out = render_window(&s, &[Some(&white), Some(&black), Some(&white)], 5, 1).unwrap();
        let want = 1.0 / 1.01;
        assert_px(&out, 0, [want, want, want, 1.0]);
    }

    #[test]
    fn stack_add_merges_and_clamps() {
        let mut s = Settings::default();
        s.method = Method::Stack; // blend mode defaults to Add
        let a = solid(1, 1, [0.2, 0.2, 0.2, 1.0]);
        let b = solid(1, 1, [0.3, 0.3, 0.3, 1.0]);
        let out = render_window(&s, &[Some(&a), Some(&b)], 5, 1).unwrap();
        // Premultiplied sum (0.5, a=2), clamped in straight space:
        // 0.5 / 2 = 0.25 at alpha 1.
        assert_px(&out, 0, [0.25, 0.25, 0.25, 1.0]);
    }

    #[test]
    fn stack_screen_and_base_on_top() {
        let mut s = Settings::default();
        s.method = Method::Stack;
        s.blend_mode = BlendMode::Screen;
        let base = solid(1, 1, [0.5, 0.5, 0.5, 1.0]);
        let past = solid(1, 1, [0.5, 0.5, 0.5, 1.0]);
        let out = render_window(&s, &[Some(&base), Some(&past)], 5, 1).unwrap();
        assert_px(&out, 0, [0.75, 0.75, 0.75, 1.0]);
        // Screen is symmetric, so Base on Top agrees here.
        s.stack_order = StackOrder::BaseOnTop;
        let out2 = render_window(&s, &[Some(&base), Some(&past)], 5, 1).unwrap();
        assert_px(&out2, 0, [0.75, 0.75, 0.75, 1.0]);
    }

    #[test]
    fn motion_single_layer_differences_itself() {
        let mut s = Settings::default();
        s.method = Method::Motion;
        let red = solid(1, 1, [1.0, 0.0, 0.0, 1.0]);
        let out = render_window(&s, &[Some(&red)], 0, 1).unwrap();
        assert_px(&out, 0, [0.0, 0.0, 0.0, 1.0]);
        // Partial alpha: alpha composes with itself
        // (a + a(1-a) = 0.75); the blend step differences the
        // colour to black, but the W3C composite terms keep the
        // backdrop colour where the source is transparent:
        // straight R = (0.5*0.5*1 + 0.5*0.5*1) / 0.75 = 2/3.
        let half = solid(1, 1, [1.0, 0.0, 0.0, 0.5]);
        let out = render_window(&s, &[Some(&half)], 0, 1).unwrap();
        assert_px(&out, 0, [2.0 / 3.0, 0.0, 0.0, 0.75]);
    }

    #[test]
    fn motion_two_layers_is_the_difference() {
        let mut s = Settings::default();
        s.method = Method::Motion;
        let red = solid(1, 1, [1.0, 0.0, 0.0, 1.0]);
        let blue = solid(1, 1, [0.0, 0.0, 1.0, 1.0]);
        let out = render_window(&s, &[Some(&red), Some(&blue)], 5, 1).unwrap();
        assert_px(&out, 0, [1.0, 0.0, 1.0, 1.0]);
    }

    // -- threshold mask ------------------------------------------------

    #[test]
    fn threshold_mask_bright_and_dark() {
        let img = Image::new(2, 1, vec![[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]]);
        let layer = Layer::build(
            &{
                let mut s = Settings::default();
                s.threshold = 0.5;
                s.threshold_softness = 0.1;
                s
            },
            &img,
            1.0,
        );
        let mask = [layer.mask_at(0), layer.mask_at(1)];
        assert!(approx(mask[0], 1.0), "white passes Bright: {}", mask[0]);
        assert!(approx(mask[1], 0.0), "black blocked by Bright: {}", mask[1]);

        let mut s = Settings::default();
        s.threshold = 0.5;
        s.threshold_softness = 0.1;
        s.threshold_target = ThresholdTarget::Dark;
        let img = Image::new(2, 1, vec![[1.0; 4], [0.0, 0.0, 0.0, 1.0]]);
        let layer = Layer::build(&s, &img, 1.0);
        let mask = [layer.mask_at(0), layer.mask_at(1)];
        assert!(approx(mask[0], 0.0));
        assert!(approx(mask[1], 1.0));
    }

    #[test]
    fn average_with_threshold_merges_masked_layers() {
        let mut s = Settings::default();
        s.threshold = 0.5;
        s.threshold_softness = 0.1; // blend mode Add (default)
        let dark = solid(1, 1, [0.1, 0.1, 0.1, 1.0]);
        let white = solid(1, 1, [1.0, 1.0, 1.0, 1.0]);
        let out = render_window(&s, &[Some(&dark), Some(&white)], 5, 1).unwrap();
        // average = 0.55; the dark layer's mask is 0, the white
        // layer's is 1 -> Add merge (premult 1.55, a=2) -> clamp
        // in straight space -> 0.775 at alpha 1.
        assert_px(&out, 0, [0.775, 0.775, 0.775, 1.0]);
    }

    // -- blend functions ------------------------------------------------

    #[test]
    fn blend_channel_spot_values() {
        assert!(approx(blend_channel(BlendMode::Screen, 0.5, 0.5), 0.75));
        assert!(approx(blend_channel(BlendMode::Multiply, 0.5, 0.5), 0.25));
        assert!(approx(blend_channel(BlendMode::Overlay, 0.25, 0.5), 0.25));
        assert!(approx(blend_channel(BlendMode::Overlay, 0.75, 0.5), 0.75));
        assert!(approx(
            blend_channel(BlendMode::HardLight, 0.25, 0.75),
            0.625
        ));
        assert!(approx(blend_channel(BlendMode::SoftLight, 0.5, 0.0), 0.25));
        assert!(approx(
            blend_channel(BlendMode::Difference, 0.25, 0.75),
            0.5
        ));
        assert!(approx(blend_channel(BlendMode::Exclusion, 0.5, 0.5), 0.5));
        assert!(approx(blend_channel(BlendMode::ColorDodge, 0.5, 0.5), 1.0));
        assert!(approx(blend_channel(BlendMode::ColorBurn, 0.5, 0.5), 0.0));
        assert!(approx(blend_channel(BlendMode::Divide, 0.5, 0.25), 2.0));
        assert!(approx(blend_channel(BlendMode::Divide, 0.5, 0.0), 1.0));
        assert!(approx(blend_channel(BlendMode::Subtract, 0.75, 0.5), 0.25));
    }

    #[test]
    fn merge_normal_is_source_over() {
        // Half-transparent red over opaque blue.
        let out = merge_px(
            [0.0, 0.0, 1.0, 1.0],
            [0.5, 0.0, 0.0, 0.5],
            BlendMode::Normal,
        );
        assert!(approx(out[0], 0.5) && approx(out[1], 0.0) && approx(out[2], 0.5));
        assert!(approx(out[3], 1.0));
        // Anything over nothing is itself; nothing over nothing
        // is nothing.
        let src = [0.2, 0.1, 0.0, 0.4];
        assert_eq!(merge_px([0.0; 4], src, BlendMode::Screen), src);
        assert_eq!(merge_px([0.0; 4], [0.0; 4], BlendMode::Screen), [0.0; 4]);
    }

    // -- shake -----------------------------------------------------------

    #[test]
    fn shake_is_deterministic_and_moves_pixels() {
        let mut s = Settings::default();
        s.shake_position = 6.0;
        s.shake_rotation = 20.0;
        s.shake_zoom = 0.2;
        // A single bright pixel on black, opaque.
        let mut px = vec![[0.0, 0.0, 0.0, 1.0]; 81];
        px[40] = [1.0, 1.0, 1.0, 1.0];
        let img = Image::new(9, 9, px);
        let a = render_window(&s, &[Some(&img)], 4, 1).unwrap();
        let b = render_window(&s, &[Some(&img)], 4, 1).unwrap();
        assert_eq!(a, b, "same held frame, same shake");
        assert_ne!(a, img, "shake should move the bright pixel");
        // A different held frame shakes differently (almost surely).
        let c = render_window(&s, &[Some(&img)], 7, 1).unwrap();
        assert_ne!(a, c);
    }

    // -- the stateless property -------------------------------------------

    /// A synthetic sequence: frame g is a gradient plus a white
    /// block that moves with g.
    fn sequence_frame(g: i64) -> Image {
        let (w, h) = (24, 16);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let mut p = [x as f32 / w as f32, y as f32 / h as f32, 0.3, 1.0];
                let bx = (g * 2) as usize % w;
                if (bx..bx + 4).contains(&x) && (4..8).contains(&y) {
                    p = [1.0, 1.0, 1.0, 1.0];
                }
                px.push(p);
            }
        }
        Image::new(w, h, px)
    }

    fn render_at(s: &Settings, seq: &[Image], f: i64, workers: usize) -> Image {
        let window: Vec<Option<&Image>> = window_frames(s, f)
            .iter()
            .map(|g| seq.get(*g as usize))
            .collect();
        render_window(s, &window, f, workers).unwrap()
    }

    #[test]
    fn stateless_same_time_same_output_regardless_of_history() {
        let mut s = Settings::default();
        s.method = Method::Stack;
        s.blend_mode = BlendMode::Screen;
        s.decay = 0.3;
        let seq: Vec<Image> = (0..12).map(sequence_frame).collect();
        // Render frame 7 first, cold.
        let cold = render_at(&s, &seq, 7, 1);
        // Render other frames in between (a "history"), then 7
        // again, with a different worker count.
        let _ = render_at(&s, &seq, 3, 4);
        let _ = render_at(&s, &seq, 11, 4);
        let _ = render_at(&s, &seq, 0, 4);
        let warm = render_at(&s, &seq, 7, 4);
        assert_eq!(
            cold, warm,
            "output must not depend on render order or workers"
        );
        // And frame 7 actually differs from its base frame alone:
        // the shutter window did something.
        let base_only = render_window(&s, &[Some(&seq[6])], 7, 1).unwrap();
        assert_ne!(cold, base_only);
    }

    #[test]
    fn worker_invariance_on_a_larger_frame() {
        let mut s = Settings::default();
        s.threshold = 0.4;
        let seq: Vec<Image> = (0..6)
            .map(|g| {
                let (w, h) = (160, 90);
                Image::new(
                    w,
                    h,
                    (0..w * h)
                        .map(|i| {
                            [
                                (i % w) as f32 / w as f32,
                                ((i / w) as f32 / h as f32) * (0.5 + 0.1 * g as f32),
                                0.4,
                                1.0,
                            ]
                        })
                        .collect(),
                )
            })
            .collect();
        let one = render_at(&s, &seq, 5, 1);
        let many = render_at(&s, &seq, 5, 8);
        assert_eq!(one, many);
    }

    // -- robustness ---------------------------------------------------------

    #[test]
    fn hdr_nan_and_inf_inputs_stay_finite() {
        let s = Settings::default();
        let img = Image::new(
            2,
            2,
            vec![
                [f32::NAN, 0.5, 0.5, 1.0],
                [f32::INFINITY, 0.0, 0.0, 1.0],
                [2.0, 1.5, -0.5, 1.0],
                [0.5, 0.5, 0.5, f32::NAN],
            ],
        );
        let out = render_window(&s, &[Some(&img), Some(&img)], 3, 1).unwrap();
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "non-finite output {p:?}");
        }
        // NaN red sanitised to 0 before averaging.
        assert!(approx(out.pixels[0][0], 0.0));
        // HDR survives the plain average (no clamp on that path).
        assert!(approx(out.pixels[2][0], 2.0));
    }

    #[test]
    fn mismatched_frame_sizes_are_skipped() {
        let s = Settings::default();
        let a = solid(2, 2, [1.0, 0.0, 0.0, 1.0]);
        let b = solid(3, 3, [0.0, 0.0, 1.0, 1.0]);
        let out = render_window(&s, &[Some(&a), Some(&b)], 5, 1).unwrap();
        assert_eq!((out.width, out.height), (2, 2));
        assert_px(&out, 0, [1.0, 0.0, 0.0, 1.0]);
    }
}
