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
use ae_plugin_kit::host_pixels::{decode_bgra8, encode_bgra8};
use ae_plugin_kit::image::{finite_or_zero, Image};
use ae_plugin_kit::parallel::{for_each_row_chunk, par_rows, workers_for, DEFAULT_MAX_WORKERS};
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

/// The transform of a held frame's shake: an output pixel centre (x, y)
/// reads the composite at `cx + (cos * rx + sin * ry) * inv_dz`,
/// `cy + (-sin * rx + cos * ry) * inv_dz` with `rx = x - cx - dx`,
/// `ry = y - cy - dy`.
#[derive(Clone, Copy)]
struct Shake {
    dx: f64,
    dy: f64,
    sin: f64,
    cos: f64,
    inv_dz: f64,
    cx: f64,
    cy: f64,
}

impl Shake {
    /// `None` for a zoom of zero, which leaves the composite as it is.
    fn new(s: &Settings, base: i64, w: usize, h: usize) -> Option<Self> {
        let dr_deg = s.shake_rotation as f64 * hash01(s.seed, base, 3);
        let dz = 1.0 + s.shake_zoom as f64 * hash01(s.seed, base, 4);
        let (sin, cos) = ae_detmath::sin_cos(dr_deg * std::f64::consts::PI / 180.0);
        (dz != 0.0).then(|| Self {
            dx: s.shake_position as f64 * hash01(s.seed, base, 1),
            dy: s.shake_position as f64 * hash01(s.seed, base, 2),
            sin,
            cos,
            inv_dz: 1.0 / dz,
            cx: w as f64 / 2.0,
            cy: h as f64 / 2.0,
        })
    }
}

/// Resample `img` (premultiplied) by the held frame's shake:
/// the original drives the layer's draw transform from
/// per-frame hash values; an AE effect cannot move the layer,
/// so the same transform is applied to the composited image
/// itself — translate / rotate / zoom about the centre,
/// bilinear, transparent outside.
fn apply_shake(img: &Image, s: &Settings, base: i64, workers: usize) -> Image {
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 {
        return img.clone();
    }
    let Some(shake) = Shake::new(s, base, w, h) else {
        return img.clone();
    };
    let Shake {
        dx,
        dy,
        sin,
        cos,
        inv_dz,
        cx,
        cy,
    } = shake;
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
pub fn render_window<'a>(
    s: &Settings,
    frames: &[Option<&'a Image>],
    frame: i64,
    workers: usize,
) -> Option<Image> {
    let mut dims: Option<(usize, usize)> = None;
    let mut layers: Vec<(&'a Image, f32)> = Vec::new();
    for (age, img) in frames.iter().enumerate() {
        let Some(img) = img.filter(|i| i.width > 0 && i.height > 0) else {
            continue;
        };
        let d = (img.width, img.height);
        if *dims.get_or_insert(d) != d {
            continue;
        }
        let w = layer_weight(s, age);
        if !layers.is_empty() && w < MIN_LAYER_WEIGHT {
            break;
        }
        layers.push((img, w));
    }
    // Nothing to render without a frame.
    dims?;
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let (width, height) = dims?;
        let weights: Vec<f32> = layers.iter().map(|l| l.1).collect();
        let plan = Plan::new(s, &weights, base_frame(s, frame), (width, height));
        let rows = |y: usize, rows: &mut Vec<&'a [Rgba]>| {
            rows.clear();
            rows.extend(
                layers
                    .iter()
                    .map(|(img, _)| &img.pixels[y * width..][..width]),
            );
        };
        // SAFETY: AVX2 is present; `strip` writes every pixel of its rows.
        let px = unsafe {
            ae_plugin_kit::parallel::new_rows(width * height, width, STRIP, workers, |y0, out| {
                avx2::strip(&plan, &rows, y0, out, width)
            })
        };
        return Some(Image::new(width, height, px));
    }
    Some(render_window_scalar(s, &layers, frame, workers))
}

/// [`render_window`] of premultiplied BGRA8 frames (data and bytes per row)
/// of one size, straight into another one: the bytes of decoding, rendering
/// and encoding with `ae_plugin_kit::host_pixels`, without the images in
/// between. At least one frame must be present.
pub fn render_window_bgra8(
    s: &Settings,
    frames: &[Option<(&[u8], usize)>],
    frame: i64,
    (out, out_stride): (&mut [u8], usize),
    width: usize,
    height: usize,
) {
    let workers = workers_for(width * height, 65_536, DEFAULT_MAX_WORKERS);
    window_bgra8(s, frames, frame, (out, out_stride), width, height, workers);
}

/// [`render_window_bgra8`] on up to `workers` threads.
fn window_bgra8<'a>(
    s: &Settings,
    frames: &[Option<(&'a [u8], usize)>],
    frame: i64,
    (out, out_stride): (&mut [u8], usize),
    width: usize,
    height: usize,
    workers: usize,
) {
    let mut layers: Vec<((&'a [u8], usize), f32)> = Vec::new();
    for (age, data) in frames.iter().enumerate() {
        let Some(data) = data else { continue };
        let w = layer_weight(s, age);
        if !layers.is_empty() && w < MIN_LAYER_WEIGHT {
            break;
        }
        layers.push((*data, w));
    }
    assert!(!layers.is_empty(), "a window has a frame");
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let weights: Vec<f32> = layers.iter().map(|l| l.1).collect();
        let plan = Plan::new(s, &weights, base_frame(s, frame), (width, height));
        let rows = |y: usize, rows: &mut Vec<&'a [u8]>| {
            rows.clear();
            rows.extend(
                layers
                    .iter()
                    .map(|((data, stride), _)| &data[y * stride..][..width * 4]),
            );
        };
        par_rows(out, out_stride, STRIP, workers, |y0, out| {
            // SAFETY: AVX2 is present.
            unsafe { avx2::strip(&plan, &rows, y0, out, out_stride) }
        });
        return;
    }
    let images: Vec<(Image, f32)> = layers
        .iter()
        .map(|((data, stride), w)| (decode_bgra8(data, *stride, width, height), *w))
        .collect();
    let layers: Vec<(&Image, f32)> = images.iter().map(|(img, w)| (img, *w)).collect();
    encode_bgra8(
        &render_window_scalar(s, &layers, frame, workers),
        out,
        out_stride,
    );
}

/// [`render_window_bgra8`] of a single frame into the frame itself.
pub fn render_in_place_bgra8(
    s: &Settings,
    frame: i64,
    (data, stride): (&mut [u8], usize),
    width: usize,
    height: usize,
) {
    if s.shake_enabled() {
        // Reads other rows than it writes.
        let input = data.to_vec();
        let frames = [Some((&input[..], stride))];
        return render_window_bgra8(s, &frames, frame, (data, stride), width, height);
    }
    // Blocks small enough that their copies stay in the cache.
    const BLOCK: usize = 8;
    let workers = workers_for(width * height, 65_536, DEFAULT_MAX_WORKERS);
    par_rows(data, stride, BLOCK, workers, |_, rows| {
        let input = rows.to_vec();
        let height = rows.len().div_ceil(stride);
        let frames = [Some((&input[..], stride))];
        window_bgra8(s, &frames, frame, (rows, stride), width, height, 1);
    });
}

/// The composite pixel by pixel; `layers` holds the available frames, all
/// of one size, and their weights.
fn render_window_scalar(
    s: &Settings,
    layers: &[(&Image, f32)],
    frame: i64,
    workers: usize,
) -> Image {
    let (width, height) = (layers[0].0.width, layers[0].0.height);
    let layers: Vec<Layer> = layers
        .iter()
        .map(|(img, w)| Layer::build(s, img, *w))
        .collect();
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
    out
}

// ---------------------------------------------------------------------
// The same with AVX2
// ---------------------------------------------------------------------

/// Rows per block of work.
#[cfg(target_arch = "x86_64")]
const STRIP: usize = 64;

/// One merge of a composite.
#[cfg(target_arch = "x86_64")]
struct Step {
    layer: usize,
    weight: f32,
    masked: bool,
    /// `(p * weight) / weight` is `p` for every byte's `p`.
    exact: bool,
    /// For opaque layers without a mask: the alphas of the backdrop and the
    /// result, and the factors of source, blend and backdrop.
    ab: f32,
    ao: f32,
    k: [f32; 3],
}

/// Composites whose bytes follow from whole numbers: the exact value is far
/// enough from every rounding boundary for the error of the f32 arithmetic
/// not to matter (or, for a mean at a boundary, f32 decides).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq)]
enum Whole {
    /// One frame, unchanged where it has alpha; 0 elsewhere.
    Same,
    /// One frame with its colours at most its alpha.
    Capped,
    /// The layer of the last merge, where it is opaque.
    Last,
    /// The mean of all frames; of opaque ones only if set.
    Mean(bool),
    /// The mean difference to the base frame; frames opaque.
    MeanDifference,
    /// Merges on bytes, frames opaque.
    Darken,
    Lighten,
    Difference,
    Subtract,
}

/// A window prepared for rows of pixels.
#[cfg(target_arch = "x86_64")]
struct Plan {
    method: Method,
    mode: BlendMode,
    layers: usize,
    /// Average and Motion: each layer's share (Motion: from layer 1 on).
    shares: Vec<f32>,
    /// The merges in order; the first one is the backdrop of a stack.
    steps: Vec<Step>,
    masked: bool,
    dark: bool,
    /// Start of the mask's ramp and its length.
    ramp: (f64, f64),
    /// Opaque layers keep the backdrop of every merge opaque, or have no
    /// mask, or only add.
    solid: bool,
    /// Alpha of the composite of opaque layers without a mask.
    alpha: f32,
    whole: Option<Whole>,
    shake: Option<Shake>,
    width: usize,
    height: usize,
}

#[cfg(target_arch = "x86_64")]
impl Plan {
    fn new(s: &Settings, weights: &[f32], base: i64, (width, height): (usize, usize)) -> Self {
        let n = weights.len();
        let (method, mode) = (s.method, s.blend_mode);
        let masked = s.threshold_enabled();
        let past = &weights[usize::from(method == Method::Motion)..];
        let total: f32 = past.iter().sum();
        let mut shares = Vec::new();
        if total > 0.0 && method != Method::Stack {
            shares.extend(past.iter().map(|w| w / total));
        }
        let base_step = [(0, 1.0, false)];
        let order: Vec<(usize, f32, bool)> = match method {
            Method::Average if masked => (0..n).map(|i| (i, weights[i], true)).collect(),
            Method::Stack if s.stack_order == StackOrder::BaseOnTop && n > 1 => (1..n)
                .rev()
                .map(|i| (i, weights[i], masked))
                .chain(base_step)
                .collect(),
            Method::Stack => base_step
                .into_iter()
                .chain((1..n).map(|i| (i, weights[i], masked)))
                .collect(),
            _ => Vec::new(),
        };
        let mut alpha = shares.iter().fold(0.0f32, |a, f| a + f);
        let solid = match method {
            _ if !masked => true,
            Method::Average => mode == BlendMode::Add || alpha == 1.0,
            Method::Stack => mode == BlendMode::Add || !order[0].2,
            Method::Motion => true,
        } && !(method == Method::Motion && n == 1)
            && n <= MAX_SHUTTER_FRAMES as usize;
        let mut ab = 0.0f32;
        let steps: Vec<Step> = order
            .iter()
            .enumerate()
            .map(|(i, &(layer, w, masked))| {
                let ao = match mode {
                    _ if i == 0 => w,
                    BlendMode::Add => ab + w,
                    _ => w + ab * (1.0 - w),
                };
                let step = Step {
                    layer,
                    weight: w,
                    masked,
                    exact: (0..256).all(|c| {
                        let p = c as f32 / 255.0;
                        p * w / w == p
                    }),
                    ab,
                    ao,
                    k: [w * (1.0 - ab), w * ab, (1.0 - w) * ab],
                };
                ab = ao;
                step
            })
            .collect();
        if method == Method::Stack {
            alpha = ab;
        }
        let even = past.iter().all(|w| *w == past[0]);
        let full = weights.iter().all(|w| *w == 1.0);
        let whole = match (method, mode) {
            (Method::Stack, BlendMode::Normal)
                if n > 1 && steps[n - 1].weight == 1.0 && !steps[n - 1].masked =>
            {
                Some(Whole::Last)
            }
            (Method::Stack, _) if n == 1 => Some(Whole::Capped),
            _ if masked || n > MAX_SHUTTER_FRAMES as usize => None,
            (Method::Average, _) if n == 1 && total > 0.0 => Some(Whole::Same),
            (Method::Average, _) if even && total > 0.0 => Some(Whole::Mean(false)),
            (Method::Motion, _) if n > 1 && even && total > 0.0 => Some(Whole::MeanDifference),
            (Method::Stack, _) if !full => None,
            (Method::Stack, BlendMode::Add) => Some(Whole::Mean(true)),
            (Method::Stack, BlendMode::Darken) => Some(Whole::Darken),
            (Method::Stack, BlendMode::Lighten) => Some(Whole::Lighten),
            (Method::Stack, BlendMode::Difference) => Some(Whole::Difference),
            (Method::Stack, BlendMode::Subtract) => Some(Whole::Subtract),
            _ => None,
        };
        let (t, soft) = (
            s.threshold as f64,
            (s.threshold_softness as f64).max(1.0 / 512.0),
        );
        let dark = s.threshold_target == ThresholdTarget::Dark;
        Self {
            method,
            mode,
            layers: n,
            shares,
            steps,
            masked,
            dark,
            ramp: (if dark { 1.0 - t + soft } else { t - soft }, soft),
            solid,
            alpha,
            whole,
            shake: s
                .shake_enabled()
                .then(|| Shake::new(s, base, width, height))
                .flatten(),
            width,
            height,
        }
    }
}

/// Eight pixels at a time, all layers of a pixel together; designed in
/// `blood/effects/37_stepprint/stepprint.blood`. The arithmetic per value is
/// that of the functions above, `from_bgra8` and `to_bgra8`.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{BlendMode, Method, Plan, Rgba, Shake, Whole};
    use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
    use std::arch::x86_64::*;

    /// R, G, B and A of eight pixels.
    type Px = [__m256; 4];

    /// Kinds of composites.
    const AVERAGE: i32 = 0;
    const AVERAGE_MASKED: i32 = 1;
    const STACK: i32 = 2;
    const MOTION: i32 = 3;

    /// Blend modes as constants.
    const NORMAL: i32 = BlendMode::Normal as i32;
    const ADD: i32 = BlendMode::Add as i32;
    const SUBTRACT: i32 = BlendMode::Subtract as i32;
    const SCREEN: i32 = BlendMode::Screen as i32;
    const MULTIPLY: i32 = BlendMode::Multiply as i32;
    const LIGHTEN: i32 = BlendMode::Lighten as i32;
    const DARKEN: i32 = BlendMode::Darken as i32;
    const DIFFERENCE: i32 = BlendMode::Difference as i32;
    const COLOR_DODGE: i32 = BlendMode::ColorDodge as i32;
    const COLOR_BURN: i32 = BlendMode::ColorBurn as i32;
    const OVERLAY: i32 = BlendMode::Overlay as i32;
    const SOFT_LIGHT: i32 = BlendMode::SoftLight as i32;
    const HARD_LIGHT: i32 = BlendMode::HardLight as i32;
    const DIVIDE: i32 = BlendMode::Divide as i32;
    const EXCLUSION: i32 = BlendMode::Exclusion as i32;

    const MAX_LAYERS: usize = super::MAX_SHUTTER_FRAMES as usize;

    /// Runs `$f::<KIND, MODE, P>` for the plan.
    macro_rules! per_composite {
        ($plan:expr, $f:ident::<$p:ty> $args:tt) => {{
            macro_rules! per_mode {
                ($kind:ident) => {
                    match $plan.mode {
                        BlendMode::Normal => $f::<$kind, NORMAL, $p> $args,
                        BlendMode::Add => $f::<$kind, ADD, $p> $args,
                        BlendMode::Subtract => $f::<$kind, SUBTRACT, $p> $args,
                        BlendMode::Screen => $f::<$kind, SCREEN, $p> $args,
                        BlendMode::Multiply => $f::<$kind, MULTIPLY, $p> $args,
                        BlendMode::Lighten => $f::<$kind, LIGHTEN, $p> $args,
                        BlendMode::Darken => $f::<$kind, DARKEN, $p> $args,
                        BlendMode::Difference => $f::<$kind, DIFFERENCE, $p> $args,
                        BlendMode::ColorDodge => $f::<$kind, COLOR_DODGE, $p> $args,
                        BlendMode::ColorBurn => $f::<$kind, COLOR_BURN, $p> $args,
                        BlendMode::Overlay => $f::<$kind, OVERLAY, $p> $args,
                        BlendMode::SoftLight => $f::<$kind, SOFT_LIGHT, $p> $args,
                        BlendMode::HardLight => $f::<$kind, HARD_LIGHT, $p> $args,
                        BlendMode::Divide => $f::<$kind, DIVIDE, $p> $args,
                        BlendMode::Exclusion => $f::<$kind, EXCLUSION, $p> $args,
                    }
                };
            }
            match $plan.method {
                Method::Average if $plan.masked => per_mode!(AVERAGE_MASKED),
                Method::Average => $f::<AVERAGE, NORMAL, $p> $args,
                Method::Stack => per_mode!(STACK),
                Method::Motion => $f::<MOTION, DIFFERENCE, $p> $args,
            }
        }};
    }

    /// `c / 255` of bytes: rounding `c / 256 + c * (1 / 255 - 1 / 256)`,
    /// whose first term is exact, gives the quotient for every byte (tested).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn unit(c: __m256i) -> __m256 {
        let c = _mm256_cvtepi32_ps(c);
        _mm256_add_ps(
            _mm256_mul_ps(c, _mm256_set1_ps(1.0 / 256.0)),
            _mm256_mul_ps(c, _mm256_set1_ps((1.0f64 / 255.0 - 1.0 / 256.0) as f32)),
        )
    }

    /// Eight pixels, R G B A R G B A .. to planes, and back.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn planes(p: [__m256; 4]) -> Px {
        // Pixels 0 4 | 1 5 | 2 6 | 3 7 in registers of two.
        let (lo01, hi01) = (
            _mm256_unpacklo_ps(p[0], p[1]),
            _mm256_unpackhi_ps(p[0], p[1]),
        );
        let (lo23, hi23) = (
            _mm256_unpacklo_ps(p[2], p[3]),
            _mm256_unpackhi_ps(p[2], p[3]),
        );
        [
            _mm256_shuffle_ps::<0x44>(lo01, lo23),
            _mm256_shuffle_ps::<0xee>(lo01, lo23),
            _mm256_shuffle_ps::<0x44>(hi01, hi23),
            _mm256_shuffle_ps::<0xee>(hi01, hi23),
        ]
    }

    /// The inverse of [`planes`].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn interleaved([r, g, b, a]: Px) -> [__m256; 4] {
        let (lrg, hrg) = (_mm256_unpacklo_ps(r, g), _mm256_unpackhi_ps(r, g));
        let (lba, hba) = (_mm256_unpacklo_ps(b, a), _mm256_unpackhi_ps(b, a));
        [
            _mm256_shuffle_ps::<0x44>(lrg, lba),
            _mm256_shuffle_ps::<0xee>(lrg, lba),
            _mm256_shuffle_ps::<0x44>(hrg, hba),
            _mm256_shuffle_ps::<0xee>(hrg, hba),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn num(v: f32) -> __m256 {
        _mm256_set1_ps(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn add(a: __m256, b: __m256) -> __m256 {
        _mm256_add_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sub(a: __m256, b: __m256) -> __m256 {
        _mm256_sub_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn mul(a: __m256, b: __m256) -> __m256 {
        _mm256_mul_ps(a, b)
    }

    /// `if test { a } else { b }`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pick(test: __m256, a: __m256, b: __m256) -> __m256 {
        _mm256_blendv_ps(b, a, test)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn le(a: __m256, b: __m256) -> __m256 {
        _mm256_cmp_ps::<_CMP_LE_OQ>(a, b)
    }

    /// `a / b` where `b > 0`, else 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn ratio(a: __m256, b: __m256) -> __m256 {
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(b, _mm256_setzero_ps());
        _mm256_and_ps(_mm256_div_ps(a, b), some)
    }

    /// `f32::clamp(0.0, 1.0)`: NaN, the second operand, stays.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp01(v: __m256) -> __m256 {
        _mm256_min_ps(num(1.0), _mm256_max_ps(_mm256_setzero_ps(), v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn all(test: __m256) -> bool {
        _mm256_movemask_ps(test) == 0xff
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn all_ones(a: __m256) -> bool {
        all(_mm256_cmp_ps::<_CMP_EQ_OQ>(a, num(1.0)))
    }

    /// `blend_channel`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn blend<const MODE: i32>(cb: __m256, cs: __m256) -> __m256 {
        let (zero, half, one, two) = (num(0.0), num(0.5), num(1.0), num(2.0));
        // `f32::min` and `max`: the other value if one is NaN.
        let other = |v: __m256| pick(_mm256_cmp_ps::<_CMP_UNORD_Q>(cs, cs), cb, v);
        let multiply = || mul(mul(two, cb), cs);
        let screen = || {
            let left = mul(mul(two, sub(one, cb)), sub(one, cs));
            sub(one, left)
        };
        match MODE {
            SUBTRACT => sub(cb, cs),
            SCREEN => sub(add(cb, cs), mul(cb, cs)),
            MULTIPLY => mul(cb, cs),
            LIGHTEN => other(_mm256_max_ps(cb, cs)),
            DARKEN => other(_mm256_min_ps(cb, cs)),
            DIFFERENCE => _mm256_andnot_ps(num(-0.0), sub(cb, cs)),
            COLOR_DODGE => {
                let v = _mm256_min_ps(_mm256_div_ps(cb, sub(one, cs)), one);
                pick(le(one, cs), one, v)
            }
            COLOR_BURN => {
                let v = sub(one, _mm256_div_ps(sub(one, cb), cs));
                _mm256_andnot_ps(le(cs, zero), _mm256_max_ps(v, zero))
            }
            OVERLAY => pick(le(cb, half), multiply(), screen()),
            HARD_LIGHT => pick(le(cs, half), multiply(), screen()),
            SOFT_LIGHT => {
                let low = mul(mul(sub(one, mul(two, cs)), cb), sub(one, cb));
                let curve = add(mul(sub(mul(num(16.0), cb), num(12.0)), cb), num(4.0));
                let d = pick(le(cb, num(0.25)), mul(curve, cb), _mm256_sqrt_ps(cb));
                let high = mul(sub(mul(two, cs), one), sub(d, cb));
                pick(le(cs, half), sub(cb, low), add(cb, high))
            }
            DIVIDE => pick(le(cs, zero), one, _mm256_div_ps(cb, cs)),
            EXCLUSION => sub(add(cb, cs), mul(mul(two, cb), cs)),
            _ => cs,
        }
    }

    /// `merge_px`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn merge<const MODE: i32>(dst: &Px, src: &Px) -> Px {
        if MODE == ADD {
            return std::array::from_fn(|k| add(dst[k], src[k]));
        }
        let one = num(1.0);
        let (ab, sa) = (dst[3], src[3]);
        let ao = add(sa, mul(ab, sub(one, sa)));
        let none = le(ao, num(0.0));
        let (k1, k2) = (mul(sa, sub(one, ab)), mul(sa, ab));
        let k3 = mul(sub(one, sa), ab);
        std::array::from_fn(|k| {
            if k == 3 {
                return _mm256_andnot_ps(none, ao);
            }
            let (cb, cs) = (ratio(dst[k], ab), ratio(src[k], sa));
            let v = add(mul(k1, cs), mul(k2, blend::<MODE>(cb, cs)));
            let v = _mm256_div_ps(add(v, mul(k3, cb)), ao);
            _mm256_andnot_ps(none, mul(v, ao))
        })
    }

    /// `clamp_px`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_px(p: &Px) -> Px {
        let a = clamp01(p[3]);
        let none = _mm256_or_ps(le(a, num(0.0)), le(p[3], num(0.0)));
        let inv = _mm256_div_ps(num(1.0), p[3]);
        let colour = |c: __m256| _mm256_andnot_ps(none, mul(clamp01(mul(c, inv)), a));
        [colour(p[0]), colour(p[1]), colour(p[2]), a]
    }

    /// Threshold mask of straight colours. Where an estimate of colours from
    /// bytes (`BYTES`) is clearly outside the ramp, so is the exact value.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mask<const BYTES: bool>(plan: &Plan, c: &[__m256; 3]) -> __m256 {
        let (start, soft) = plan.ramp;
        if BYTES {
            let near = add(
                add(mul(c[0], num(0.2126)), mul(c[1], num(0.7152))),
                mul(c[2], num(0.0722)),
            );
            let start = num(start as f32);
            let up = if plan.dark {
                sub(start, near)
            } else {
                sub(near, start)
            };
            let below = le(up, num(-0.001));
            let above = le(num(soft as f32 + 0.001), up);
            if all(_mm256_or_ps(below, above)) {
                return _mm256_and_ps(above, num(1.0));
            }
        }
        let [lo, hi] = [
            c.map(|v| _mm256_cvtps_pd(_mm256_castps256_ps128(v))),
            c.map(|v| _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v))),
        ]
        .map(|[r, g, b]| {
            let r = _mm256_mul_pd(_mm256_set1_pd(0.2126), r);
            let g = _mm256_mul_pd(_mm256_set1_pd(0.7152), g);
            let b = _mm256_mul_pd(_mm256_set1_pd(0.0722), b);
            let l = _mm256_add_pd(_mm256_add_pd(r, g), b);
            let start = _mm256_set1_pd(start);
            let up = if plan.dark {
                _mm256_sub_pd(start, l)
            } else {
                _mm256_sub_pd(l, start)
            };
            let v = _mm256_div_pd(up, _mm256_set1_pd(soft));
            let v = _mm256_max_pd(_mm256_setzero_pd(), v);
            _mm256_cvtpd_ps(_mm256_min_pd(_mm256_set1_pd(1.0), v))
        });
        _mm256_set_m128(hi, lo)
    }

    /// The pixels of one row of a frame.
    pub trait Pixel: Copy + Sync {
        /// Eight pixels as loaded.
        type Group: Copy;
        const BYTES: bool;
        /// Items per pixel in a row.
        const ITEMS: usize;

        /// Pixels `x..x + 8`; those beyond the row are 0.
        ///
        /// # Safety
        /// AVX2 is present.
        unsafe fn load(row: &[Self], x: usize) -> Self::Group;

        /// Straight colours, and premultiplied pixels.
        ///
        /// # Safety
        /// AVX2 is present.
        unsafe fn decode(group: Self::Group) -> ([__m256; 3], Px);

        /// Un-premultiplies and writes pixels `x..x + 8` of a row, as far as
        /// they exist.
        ///
        /// # Safety
        /// AVX2 is present.
        unsafe fn store(row: &mut [Self], x: usize, p: Px);
    }

    /// R, G and B of BGRA8 pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn rgb(px: __m256i) -> [__m256; 3] {
        let byte = _mm256_set1_epi32(255);
        [
            unit(_mm256_and_si256(_mm256_srli_epi32::<16>(px), byte)),
            unit(_mm256_and_si256(_mm256_srli_epi32::<8>(px), byte)),
            unit(_mm256_and_si256(px, byte)),
        ]
    }

    /// Whether the alphas of eight BGRA8 pixels are all 255.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn is_opaque(px: __m256i) -> bool {
        _mm256_testc_si256(px, _mm256_set1_epi32(0xff00_0000u32 as i32)) == 1
    }

    /// `to_u8`; NaN, the first operand of `max`, is 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn to_byte(v: __m256) -> __m256i {
        let v = _mm256_min_ps(_mm256_max_ps(v, num(0.0)), num(1.0));
        _mm256_cvttps_epi32(add(mul(v, num(255.0)), num(0.5)))
    }

    /// Writes eight BGRA8 pixels, as far as they exist.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_bytes(row: &mut [u8], x: usize, px: __m256i) {
        let row = &mut row[x * 4..];
        if row.len() >= 32 {
            // SAFETY: 32 bytes.
            unsafe { _mm256_storeu_si256(row.as_mut_ptr().cast(), px) };
        } else {
            let mut all = [0u8; 32];
            // SAFETY: 32 bytes.
            unsafe { _mm256_storeu_si256(all.as_mut_ptr().cast(), px) };
            row.copy_from_slice(&all[..row.len()]);
        }
    }

    impl Pixel for u8 {
        type Group = __m256i;
        const BYTES: bool = true;
        const ITEMS: usize = 4;

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn load(row: &[u8], x: usize) -> __m256i {
            let row = &row[x * 4..];
            if row.len() >= 32 {
                // SAFETY: 32 bytes.
                return unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
            }
            let mut all = [0u8; 32];
            all[..row.len()].copy_from_slice(row);
            // SAFETY: 32 bytes.
            unsafe { _mm256_loadu_si256(all.as_ptr().cast()) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn decode(px: __m256i) -> ([__m256; 3], Px) {
            let c = rgb(px);
            if is_opaque(px) {
                return (c, [c[0], c[1], c[2], num(1.0)]);
            }
            let a = unit(_mm256_srli_epi32::<24>(px));
            let c = c.map(|c| ratio(c, a));
            (c, [mul(c[0], a), mul(c[1], a), mul(c[2], a), a])
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn store(row: &mut [u8], x: usize, p: Px) {
            let a = p[3];
            let mut c = [p[0], p[1], p[2]];
            if !all_ones(a) {
                let none = le(a, num(TRANSPARENT_EPSILON));
                c = c.map(|c| mul(_mm256_andnot_ps(none, _mm256_div_ps(c, a)), a));
            }
            let [r, g, b] = c.map(|c| to_byte(c));
            let bg = _mm256_or_si256(b, _mm256_slli_epi32::<8>(g));
            let ra = _mm256_or_si256(r, _mm256_slli_epi32::<8>(to_byte(a)));
            store_bytes(row, x, _mm256_or_si256(bg, _mm256_slli_epi32::<16>(ra)));
        }
    }

    impl Pixel for Rgba {
        type Group = Px;
        const BYTES: bool = false;
        const ITEMS: usize = 1;

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn load(row: &[Rgba], x: usize) -> Px {
            let mut all = [[0.0; 4]; 8];
            let row = &row[x..];
            let mut from = row.as_ptr();
            if row.len() < 8 {
                all[..row.len()].copy_from_slice(row);
                from = all.as_ptr();
            }
            // SAFETY: eight pixels.
            let two = |i| unsafe { _mm256_loadu2_m128(from.add(i + 4).cast(), from.add(i).cast()) };
            planes([two(0), two(1), two(2), two(3)]).map(|v| {
                // `finite_or_zero`.
                let abs = _mm256_andnot_ps(num(-0.0), v);
                _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_LT_OQ>(abs, num(f32::INFINITY)))
            })
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn decode([r, g, b, a]: Px) -> ([__m256; 3], Px) {
            ([r, g, b], [mul(r, a), mul(g, a), mul(b, a), a])
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn store(row: &mut [Rgba], x: usize, p: Px) {
            let none = le(p[3], num(TRANSPARENT_EPSILON));
            let colour = |c: __m256| _mm256_andnot_ps(none, _mm256_div_ps(c, p[3]));
            let a = pick(none, _mm256_max_ps(p[3], num(0.0)), p[3]);
            let p = [colour(p[0]), colour(p[1]), colour(p[2]), a];
            store_floats(&mut row[x..], p);
        }
    }

    /// Writes eight pixels, as far as `row` has room.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_floats(row: &mut [Rgba], p: Px) {
        let mut all = [[0.0; 4]; 8];
        let short = row.len() < 8;
        let to = if short {
            all.as_mut_ptr()
        } else {
            row.as_mut_ptr()
        };
        for (i, v) in interleaved(p).into_iter().enumerate() {
            // SAFETY: eight pixels.
            unsafe { _mm256_storeu2_m128(to.add(i + 4).cast(), to.add(i).cast(), v) };
        }
        if short {
            let n = row.len();
            row.copy_from_slice(&all[..n]);
        }
    }

    /// The composite of pixels `x..x + 8`, premultiplied.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn general<const KIND: i32, const MODE: i32, P: Pixel>(
        plan: &Plan,
        rows: &[&[P]],
        x: usize,
    ) -> Px {
        // SAFETY: AVX2 is present.
        let get = |layer: usize| unsafe { P::decode(P::load(rows[layer], x)) };
        let mut p = [num(0.0); 4];
        if KIND == MOTION {
            let base = get(0).1;
            if rows.len() == 1 {
                return merge::<DIFFERENCE>(&base, &base);
            }
            for (i, share) in plan.shares.iter().enumerate() {
                let (c, q) = get(i + 1);
                let d = merge::<DIFFERENCE>(&base, &q);
                let mut m = num(*share);
                if plan.masked {
                    m = mul(self::mask::<false>(plan, &c), m);
                }
                p = std::array::from_fn(|k| add(p[k], mul(d[k], m)));
            }
            return clamp_px(&p);
        }
        if KIND != STACK {
            for (i, share) in plan.shares.iter().enumerate() {
                let q = get(i).1;
                p = std::array::from_fn(|k| add(p[k], mul(q[k], num(*share))));
            }
            if KIND == AVERAGE {
                return p;
            }
        }
        for (i, step) in plan.steps.iter().enumerate() {
            let (c, q) = get(step.layer);
            let mut f = num(step.weight);
            if step.masked {
                f = mul(f, mask::<false>(plan, &c));
            }
            let q = q.map(|v| mul(v, f));
            p = if KIND == STACK && i == 0 {
                q
            } else {
                merge::<MODE>(&p, &q)
            };
        }
        clamp_px(&p)
    }

    /// [`general`] for bytes that are opaque in every frame: alphas are
    /// constant, or 1 behind a mask, and most divisions are by 1.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn opaque<const KIND: i32, const MODE: i32>(plan: &Plan, rows: &[&[u8]], x: usize) -> Px {
        // SAFETY: AVX2 is present.
        let get = |layer: usize| rgb(unsafe { u8::load(rows[layer], x) });
        // `clamp_px`, with nothing to divide by at full alpha.
        let clamped = |p: [__m256; 3], a: __m256| {
            if !plan.masked && plan.alpha == 1.0 {
                return [clamp01(p[0]), clamp01(p[1]), clamp01(p[2]), a];
            }
            clamp_px(&[p[0], p[1], p[2], a])
        };
        let zero = num(0.0);
        let mut p = [zero; 3];
        let mut a = num(plan.alpha);
        if KIND == MOTION {
            let base = get(0);
            if plan.masked {
                a = zero;
            }
            for (i, share) in plan.shares.iter().enumerate() {
                let c = get(i + 1);
                let mut m = num(*share);
                if plan.masked {
                    m = mul(mask::<true>(plan, &c), m);
                    a = add(a, m);
                }
                p = std::array::from_fn(|k| add(p[k], mul(blend::<DIFFERENCE>(base[k], c[k]), m)));
            }
            return clamped(p, a);
        }
        // The masked merges read the frames of the average again.
        let mut frames = [std::mem::MaybeUninit::<[__m256; 3]>::uninit(); MAX_LAYERS];
        if KIND != STACK {
            for (i, share) in plan.shares.iter().enumerate() {
                let c = get(i);
                if KIND == AVERAGE_MASKED {
                    frames[i].write(c);
                }
                p = std::array::from_fn(|k| add(p[k], mul(c[k], num(*share))));
            }
            if KIND == AVERAGE {
                return [p[0], p[1], p[2], a];
            }
        }
        for (i, step) in plan.steps.iter().enumerate() {
            let c = if KIND == AVERAGE_MASKED && step.layer < plan.shares.len() {
                // SAFETY: written above.
                unsafe { frames[step.layer].assume_init() }
            } else {
                get(step.layer)
            };
            let mut f = num(step.weight);
            if step.masked {
                f = mul(f, mask::<true>(plan, &c));
            }
            let first = KIND == STACK && i == 0;
            if first || MODE == ADD {
                let from = if first { [zero; 3] } else { p };
                p = std::array::from_fn(|k| add(from[k], mul(c[k], f)));
                if plan.masked {
                    a = if first { f } else { add(a, f) };
                }
            } else if plan.masked {
                // The backdrop is and stays opaque. Without any source it
                // stays as it is, unless Divide made it infinite.
                let clear = _mm256_cmp_ps::<_CMP_EQ_OQ>(f, zero);
                if MODE != DIVIDE && all(clear) {
                    continue;
                }
                let same = step.exact && all(_mm256_cmp_ps::<_CMP_EQ_OQ>(f, num(step.weight)));
                let left = sub(num(1.0), f);
                p = std::array::from_fn(|k| {
                    let cs = if same { c[k] } else { ratio(mul(c[k], f), f) };
                    let v = add(mul(zero, cs), mul(f, blend::<MODE>(p[k], cs)));
                    add(v, mul(left, p[k]))
                });
            } else {
                // A full source over a full backdrop is the blend alone (but
                // for infinities, which only Divide makes).
                if MODE != DIVIDE && step.weight == 1.0 && step.ab == 1.0 {
                    p = std::array::from_fn(|k| blend::<MODE>(p[k], c[k]));
                    continue;
                }
                p = std::array::from_fn(|k| {
                    let cs = if step.exact {
                        c[k]
                    } else {
                        _mm256_div_ps(mul(c[k], f), f)
                    };
                    let cb = if step.ab == 1.0 {
                        p[k]
                    } else {
                        _mm256_div_ps(p[k], num(step.ab))
                    };
                    let v = add(
                        mul(num(step.k[0]), cs),
                        mul(num(step.k[1]), blend::<MODE>(cb, cs)),
                    );
                    let v = add(v, mul(num(step.k[2]), cb));
                    if step.ao == 1.0 {
                        v
                    } else {
                        mul(_mm256_div_ps(v, num(step.ao)), num(step.ao))
                    }
                });
            }
        }
        clamped(p, a)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eight<const KIND: i32, const MODE: i32, P: Pixel>(
        plan: &Plan,
        rows: &[&[P]],
        x: usize,
    ) -> Px {
        if P::BYTES && plan.solid {
            // SAFETY: `P` is `u8`.
            let rows: &[&[u8]] = unsafe { &*(rows as *const [&[P]] as *const [&[u8]]) };
            if rows.iter().all(|r| is_opaque(unsafe { u8::load(r, x) })) {
                return opaque::<KIND, MODE>(plan, rows, x);
            }
        }
        general::<KIND, MODE, P>(plan, rows, x)
    }

    /// Composites pixels from `x` to `end` (whole groups, or to the end of
    /// the row).
    #[target_feature(enable = "avx2")]
    fn composite<const KIND: i32, const MODE: i32, P: Pixel>(
        plan: &Plan,
        rows: &[&[P]],
        x: usize,
        end: usize,
        out: &mut [P],
    ) {
        for x in (x..end).step_by(8) {
            // SAFETY: AVX2 is present.
            unsafe { P::store(out, x, eight::<KIND, MODE, P>(plan, rows, x)) };
        }
    }

    /// Composites pixels from `x` to `end` to premultiplied floats, in whole
    /// groups; pixels beyond the row are 0.
    #[target_feature(enable = "avx2")]
    fn premultiplied<const KIND: i32, const MODE: i32, P: Pixel>(
        plan: &Plan,
        rows: &[&[P]],
        x: usize,
        end: usize,
        out: &mut [Rgba],
    ) {
        for (x, out) in (x..end).step_by(8).zip(out.chunks_exact_mut(8)) {
            store_floats(out, eight::<KIND, MODE, P>(plan, rows, x));
        }
    }

    /// Lanes of 16 bits: the sums of the bytes of `n` groups.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sums(n: usize, get: impl Fn(usize) -> __m256i) -> [__m256i; 2] {
        let mut s = [_mm256_setzero_si256(); 2];
        let ones = _mm256_set1_epi8(1);
        for i in (0..n).step_by(2) {
            let (a, b) = (
                get(i),
                if i + 1 < n {
                    get(i + 1)
                } else {
                    _mm256_setzero_si256()
                },
            );
            let pairs = [_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b)];
            for (s, ab) in s.iter_mut().zip(pairs) {
                *s = _mm256_add_epi16(*s, _mm256_maddubs_epi16(ab, ones));
            }
        }
        s
    }

    /// `floor((2 * s + n) / (2 * n))` of the sums of `n` bytes, and whether
    /// none of the divisions is without remainder (a mean of k + 0.5).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mean(s: [__m256i; 2], n: usize) -> (__m256i, bool) {
        let shift = (2 * n).ilog2();
        // Rounded up: exact for 15-bit dividends, which 2 * s + n are for
        // up to 48 frames.
        let magic = (1u32 << (16 + shift)).div_ceil(2 * n as u32);
        let mut tie = _mm256_setzero_si256();
        let [lo, hi] = s.map(|s| {
            let v = _mm256_add_epi16(_mm256_add_epi16(s, s), _mm256_set1_epi16(n as i16));
            let q = if magic >> 16 == 0 {
                let q = _mm256_mulhi_epu16(v, _mm256_set1_epi16(magic as i16));
                _mm256_srl_epi16(q, _mm_cvtsi32_si128(shift as i32))
            } else {
                // `n` is a power of two.
                _mm256_srl_epi16(v, _mm_cvtsi32_si128(shift as i32))
            };
            if n % 2 == 0 {
                let back = _mm256_mullo_epi16(q, _mm256_set1_epi16(2 * n as i16));
                tie = _mm256_or_si256(tie, _mm256_cmpeq_epi16(back, v));
            }
            q
        });
        let none = _mm256_testz_si256(tie, tie) == 1;
        (_mm256_packus_epi16(lo, hi), none)
    }

    /// A row of a [`Whole`] composite. Groups that need more go to `rest`,
    /// as ranges of pixels.
    #[target_feature(enable = "avx2")]
    fn whole(
        plan: &Plan,
        kind: Whole,
        rows: &[&[u8]],
        out: &mut [u8],
        rest: impl Fn(usize, usize, &mut [u8]),
    ) {
        let alpha = _mm256_set1_epi32(0xff00_0000u32 as i32);
        let n = rows.len();
        let last = plan.steps.last().map_or(0, |s| s.layer);
        let mut skipped = None;
        // Ties are frequent for an even number of frames unless they are
        // alike: after one, groups go to `rest` without a try.
        let mut pause = 0;
        for x in (0..plan.width).step_by(8) {
            if pause > 0 {
                pause -= 1;
                continue;
            }
            // SAFETY: AVX2 is present.
            let get = |i: usize| unsafe { u8::load(rows[i], x) };
            let step = |i: usize| get(plan.steps[i].layer);
            let is_solid = || (0..n).all(|i| is_opaque(get(i)));
            let merged = |f: &dyn Fn(__m256i, __m256i) -> __m256i| {
                (1..n).fold(step(0), |v, i| f(v, step(i)))
            };
            // A colour without alpha counts as 0.
            let seen = |px: __m256i| {
                let zero = _mm256_setzero_si256();
                let none = _mm256_cmpeq_epi32(_mm256_and_si256(px, alpha), zero);
                _mm256_andnot_si256(none, px)
            };
            let px = match kind {
                Whole::Same => Some(seen(get(0))),
                Whole::Capped => {
                    let to = _mm256_setr_epi8(
                        3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7,
                        7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
                    );
                    let px = get(0);
                    Some(_mm256_min_epu8(px, _mm256_shuffle_epi8(px, to)))
                }
                Whole::Last => Some(get(last)).filter(|px| is_opaque(*px)),
                Whole::Mean(only_solid) => {
                    let solid = is_solid();
                    let v = if solid {
                        Some(sums(n, |i| get(i)))
                    } else if only_solid {
                        None
                    } else {
                        Some(sums(n, |i| seen(get(i))))
                    };
                    v.map(|s| mean(s, n)).filter(|m| m.1).map(|m| m.0)
                }
                Whole::MeanDifference => is_solid()
                    .then(|| {
                        let base = get(0);
                        let s = sums(n - 1, |i| {
                            let px = get(i + 1);
                            _mm256_or_si256(_mm256_subs_epu8(base, px), _mm256_subs_epu8(px, base))
                        });
                        mean(s, n - 1)
                    })
                    .filter(|m| m.1)
                    .map(|m| _mm256_or_si256(m.0, alpha)),
                Whole::Darken => is_solid().then(|| merged(&|a, b| _mm256_min_epu8(a, b))),
                Whole::Lighten => is_solid().then(|| merged(&|a, b| _mm256_max_epu8(a, b))),
                Whole::Difference => is_solid().then(|| {
                    let v = merged(&|a, b| {
                        _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a))
                    });
                    _mm256_or_si256(v, alpha)
                }),
                Whole::Subtract => is_solid().then(|| {
                    let v = merged(&|a, b| _mm256_subs_epu8(a, b));
                    _mm256_or_si256(v, alpha)
                }),
            };
            match (px, skipped) {
                (Some(px), from) => {
                    if let Some(from) = from {
                        rest(from, x, out);
                        skipped = None;
                    }
                    store_bytes(out, x, px);
                }
                (None, from) => {
                    skipped = from.or(Some(x));
                    pause = 15;
                }
            }
        }
        if let Some(from) = skipped {
            rest(from, plan.width, out);
        }
    }

    /// Rows `y0..` of the output, `stride` items each. `rows(y, rows)`
    /// lists the frames' rows `y`.
    #[target_feature(enable = "avx2")]
    pub fn strip<'a, P: Pixel>(
        plan: &Plan,
        rows: &impl Fn(usize, &mut Vec<&'a [P]>),
        y0: usize,
        out: &mut [P],
        stride: usize,
    ) where
        P: 'a,
    {
        let mut list = Vec::with_capacity(plan.layers);
        if let Some(shake) = &plan.shake {
            return shaken(plan, shake, rows, y0, out, stride);
        }
        for (y, out) in (y0..plan.height).zip(out.chunks_mut(stride)) {
            rows(y, &mut list);
            let (rows, out) = (&list[..], &mut out[..plan.width * P::ITEMS]);
            if let (true, Some(kind)) = (P::BYTES, plan.whole) {
                // SAFETY: `P` is `u8`.
                let (rows, out) = unsafe {
                    (
                        &*(rows as *const [&[P]] as *const [&[u8]]),
                        &mut *(out as *mut [P] as *mut [u8]),
                    )
                };
                whole(plan, kind, rows, out, |x, end, out| {
                    per_composite!(plan, composite::<u8>(plan, rows, x, end, out))
                });
                continue;
            }
            per_composite!(plan, composite::<P>(plan, rows, 0, plan.width, out));
        }
    }

    /// Rows between a composited row of a tile and the one it prefetches.
    const AHEAD: usize = 3;

    /// A part of the composite: premultiplied pixels from (x, y) on, with
    /// transparent ones around the frame.
    #[derive(Default)]
    struct Tile {
        x: isize,
        y: isize,
        width: usize,
        height: usize,
        /// `stride` pixels per row.
        px: Vec<Rgba>,
        stride: usize,
    }

    impl Shake {
        /// Where the pixel centre (x, y) reads, in pixels (not centres).
        fn source(&self, x: f64, y: f64) -> (f64, f64) {
            let (rx, ry) = (x - self.cx - self.dx, y - self.cy - self.dy);
            (
                self.cx + (self.cos * rx + self.sin * ry) * self.inv_dz - 0.5,
                self.cy + (-self.sin * rx + self.cos * ry) * self.inv_dz - 0.5,
            )
        }
    }

    impl Tile {
        /// Composites everything that the output pixels `x0..x1`, `y0..y1`
        /// read (the bilinear corners, and a pixel more for rounding).
        #[target_feature(enable = "avx2")]
        fn fill<'a, P: Pixel + 'a>(
            &mut self,
            plan: &Plan,
            shake: &Shake,
            rows: &impl Fn(usize, &mut Vec<&'a [P]>),
            list: &mut Vec<&'a [P]>,
            (x0, x1): (usize, usize),
            (y0, y1): (usize, usize),
        ) {
            let (left, right) = (x0 as f64 + 0.5, x1 as f64 - 0.5);
            let (top, bottom) = (y0 as f64 + 0.5, y1 as f64 - 0.5);
            let corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
                .map(|(x, y)| shake.source(x, y));
            // The range of columns or rows that positions in lo..=hi read,
            // inside the frame and its border of two.
            let range = |lo: f64, hi: f64, size: usize| {
                let size = size as isize;
                let start = (lo.floor() as isize).saturating_sub(1).clamp(-2, size);
                let end = (hi.floor() as isize).saturating_add(3);
                (start, end.clamp(start + 2, size + 2))
            };
            let bound = |f: fn(f64, f64) -> f64, k: fn(&(f64, f64)) -> f64| {
                corners.iter().map(k).reduce(f).expect("four corners")
            };
            let (w, h) = (plan.width, plan.height);
            let xs = range(bound(f64::min, |c| c.0), bound(f64::max, |c| c.0), w);
            let ys = range(bound(f64::min, |c| c.1), bound(f64::max, |c| c.1), h);
            (self.x, self.y) = (xs.0, ys.0);
            (self.width, self.height) = ((xs.1 - xs.0) as usize, (ys.1 - ys.0) as usize);
            // Whole groups may write seven pixels more.
            self.stride = self.width + 8;
            if self.px.len() < self.stride * self.height {
                self.px.resize(self.stride * self.height, [0.0; 4]);
            }
            for (y, row) in (ys.0..ys.1).zip(self.px.chunks_exact_mut(self.stride)) {
                if y < 0 || y >= h as isize {
                    row.fill([0.0; 4]);
                    continue;
                }
                // The part of the row that the rotated rectangle covers.
                let (lo, hi) = (y as f64 - 1.1, y as f64 + 1.1);
                let (mut from, mut to) = (f64::INFINITY, f64::NEG_INFINITY);
                for (i, a) in corners.iter().enumerate() {
                    let b = &corners[(i + 1) % 4];
                    let (a, b) = if a.1 <= b.1 { (a, b) } else { (b, a) };
                    if b.1 < lo || a.1 > hi {
                        continue;
                    }
                    let at = |y: f64| {
                        if y <= a.1 {
                            a.0
                        } else if y >= b.1 {
                            b.0
                        } else {
                            a.0 + (b.0 - a.0) * ((y - a.1) / (b.1 - a.1))
                        }
                    };
                    for x in [at(lo), at(hi)] {
                        (from, to) = (from.min(x), to.max(x));
                    }
                }
                let (from, to) = if from <= to {
                    range(from, to, w)
                } else {
                    continue;
                };
                let (from, to) = (from.max(xs.0), to.min(xs.1));
                let (first, end) = (from.max(0), to.min(w as isize));
                if first < end {
                    // The hardware does not see the next row coming.
                    rows((y as usize + AHEAD).min(h - 1), list);
                    for row in list.iter() {
                        let bytes = std::mem::size_of_val(&row[..P::ITEMS]);
                        let row = row.as_ptr().cast::<i8>();
                        for at in (first as usize * bytes..end as usize * bytes).step_by(64) {
                            // SAFETY: inside the row.
                            unsafe { _mm_prefetch::<_MM_HINT_T0>(row.add(at)) };
                        }
                    }
                    rows(y as usize, list);
                    let out = &mut row[(first - xs.0) as usize..];
                    let (first, end) = (first as usize, end as usize);
                    per_composite!(plan, premultiplied::<P>(plan, list, first, end, out));
                }
                let border = |x: isize| (x.clamp(xs.0, xs.1) - xs.0) as usize;
                row[border(-2)..border(0)].fill([0.0; 4]);
                row[border(w as isize)..border(w as isize + 2)].fill([0.0; 4]);
            }
        }

        /// The composite at eight output pixels from `x` (a centre) on.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn sample(&self, s: &Shake, x: f64, y: f64) -> Px {
            let num64 = |v: f64| _mm256_set1_pd(v);
            let ry = y - s.cy - s.dy;
            // Column and row of the top left corner, relative to the tile,
            // and the position between the corners.
            let half = |x: __m256d| {
                let rx = _mm256_sub_pd(_mm256_sub_pd(x, num64(s.cx)), num64(s.dx));
                let axis = |k: f64, c: f64, centre: f64, start: isize, size: usize| {
                    let q = _mm256_add_pd(_mm256_mul_pd(num64(k), rx), num64(c));
                    let q = _mm256_add_pd(num64(centre), _mm256_mul_pd(q, num64(s.inv_dz)));
                    let f = _mm256_sub_pd(q, num64(0.5));
                    let whole = _mm256_floor_pd(f);
                    // Positions outside the frame read its empty border.
                    let at = _mm256_sub_pd(whole, num64(start as f64));
                    let at = _mm256_max_pd(at, _mm256_setzero_pd());
                    let at = _mm256_min_pd(at, num64((size - 2) as f64));
                    (
                        _mm256_cvttpd_epi32(at),
                        _mm256_cvtpd_ps(_mm256_sub_pd(f, whole)),
                    )
                };
                let (col, tx) = axis(s.cos, s.sin * ry, s.cx, self.x, self.width);
                let (row, ty) = axis(-s.sin, s.cos * ry, s.cy, self.y, self.height);
                let row = _mm_mullo_epi32(row, _mm_set1_epi32(self.stride as i32));
                (_mm_add_epi32(row, col), tx, ty)
            };
            let x = num64(x);
            let lo = half(_mm256_add_pd(x, _mm256_setr_pd(0.0, 1.0, 2.0, 3.0)));
            let hi = half(_mm256_add_pd(x, _mm256_setr_pd(4.0, 5.0, 6.0, 7.0)));
            let mut at = [0u32; 8];
            // SAFETY: eight values.
            unsafe { _mm256_storeu_si256(at.as_mut_ptr().cast(), _mm256_set_m128i(hi.0, lo.0)) };
            let (tx, ty) = (_mm256_set_m128(hi.1, lo.1), _mm256_set_m128(hi.2, lo.2));
            assert!(self.px.len() >= self.stride * self.height);
            // Pixels `i` and `i + 4`, their weights spread over the lanes.
            let two = |i: usize, tx: __m256, ty: __m256| {
                let one = num(1.0);
                // SAFETY: `at` is at most (width - 2, height - 2), so that
                // the pixels right of and below it are in the tile too.
                let corner = |step: usize| unsafe {
                    let px = self.px.as_ptr();
                    let (a, b) = (at[i] as usize + step, at[i + 4] as usize + step);
                    _mm256_loadu2_m128(px.add(b).cast(), px.add(a).cast())
                };
                let mix = |a: __m256, b: __m256, t: __m256| add(mul(a, sub(one, t)), mul(b, t));
                let top = mix(corner(0), corner(1), tx);
                let low = mix(corner(self.stride), corner(self.stride + 1), tx);
                mix(top, low, ty)
            };
            planes([
                two(
                    0,
                    _mm256_permute_ps::<0x00>(tx),
                    _mm256_permute_ps::<0x00>(ty),
                ),
                two(
                    1,
                    _mm256_permute_ps::<0x55>(tx),
                    _mm256_permute_ps::<0x55>(ty),
                ),
                two(
                    2,
                    _mm256_permute_ps::<0xaa>(tx),
                    _mm256_permute_ps::<0xaa>(ty),
                ),
                two(
                    3,
                    _mm256_permute_ps::<0xff>(tx),
                    _mm256_permute_ps::<0xff>(ty),
                ),
            ])
        }
    }

    /// Rows of the shaken composite. Tile by tile, only the parts of the
    /// composite that the tile reads are computed, in the cache.
    #[target_feature(enable = "avx2")]
    fn shaken<'a, P: Pixel + 'a>(
        plan: &Plan,
        shake: &Shake,
        rows: &impl Fn(usize, &mut Vec<&'a [P]>),
        y0: usize,
        out: &mut [P],
        stride: usize,
    ) {
        let mut tile = Tile::default();
        let mut list = Vec::with_capacity(plan.layers);
        let y1 = (y0 + out.len().div_ceil(stride)).min(plan.height);
        // Zoomed out, an output pixel covers several of the composite.
        let step = (128.0 / shake.inv_dz.abs().max(1.0)) as usize / 8 * 8 + 8;
        for x0 in (0..plan.width).step_by(step) {
            let x1 = (x0 + step).min(plan.width);
            tile.fill(plan, shake, rows, &mut list, (x0, x1), (y0, y1));
            for (y, out) in (y0..y1).zip(out.chunks_mut(stride)) {
                let out = &mut out[..x1 * P::ITEMS];
                for x in (x0..x1).step_by(8) {
                    let p = tile.sample(shake, x as f64 + 0.5, y as f64 + 0.5);
                    // SAFETY: AVX2 is present.
                    unsafe { P::store(out, x, p) };
                }
            }
        }
    }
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

    /// Every composite in every form: the pixel formulas and their AVX2
    /// version, on odd values and on bytes.
    #[test]
    fn fast_windows_equal_the_pixel_formulas_for_any_value() {
        let odd = [
            f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
            -0.0,
            0.0,
            1e-7,
            3e18,
            -2.0,
            1.0,
        ];
        let sizes = [(1, 1), (7, 5), (45, 19)];
        let floats = |w: usize, h: usize, n: usize| {
            let px = (0..w * h).map(|i| {
                std::array::from_fn(|c| match (i * 7 + c * 3 + n * 5) % 13 {
                    k @ 0..=8 if (i + n) % 5 == 0 => odd[k],
                    _ => ((i + n * 17) * 13 + c * 101) as f32 % 1021.0 / 900.0,
                })
            });
            Image::new(w, h, px.collect())
        };
        // Groups that are opaque, mixed (also colours above their alpha) and
        // empty; the frames alike in some rows.
        let bytes = |w: usize, h: usize, n: usize| -> Vec<u8> {
            (0..w * h * 4)
                .map(|i| {
                    let n = if i / (w * 4) % 3 == 0 { 0 } else { n };
                    match (i / 32 % 5, i % 4) {
                        (0..=2, 3) => 255,
                        (3, 3) if (i + n) % 8 == 3 => 0,
                        _ => ((i + n * 57) * 31 + i / 251) as u8,
                    }
                })
                .collect()
        };
        let base = Settings::default();
        let mut all = Vec::new();
        for (decay, threshold, shutter) in [
            (0.0, 0.0, 3),
            (0.0, 0.0, 4),
            (0.3, 0.0, 6),
            (0.0, 0.5, 3),
            (0.2, 0.4, 5),
            (1.0, 0.0, 2),
        ] {
            for (method, shake) in [
                (Method::Average, 0.0),
                (Method::Motion, 0.0),
                (Method::Stack, 0.0),
                (Method::Stack, 0.3),
            ] {
                for mode in 1..=15 {
                    if method != Method::Stack && threshold == 0.0 && mode > 1 {
                        continue;
                    }
                    for stack_order in [StackOrder::PastOnTop, StackOrder::BaseOnTop] {
                        all.push(Settings {
                            shutter_frames: shutter,
                            method,
                            blend_mode: BlendMode::from_popup(mode),
                            stack_order,
                            decay,
                            threshold,
                            threshold_target: ThresholdTarget::from_popup(1 + mode % 2),
                            shake_position: shake * 20.0,
                            shake_rotation: shake * 90.0,
                            shake_zoom: shake * 2.0,
                            ..base
                        });
                    }
                }
            }
        }
        for (w, h) in sizes {
            let images: Vec<Image> = (0..6).map(|n| floats(w, h, n)).collect();
            let data: Vec<Vec<u8>> = (0..6).map(|n| bytes(w, h, n)).collect();
            for (i, s) in all.iter().enumerate() {
                // Frames that are missing, the base among them.
                let there = |age: &usize| (i % 4 != 1 || *age != 1) && (i % 8 != 2 || *age != 0);
                let ages: Vec<usize> = (0..s.shutter()).filter(there).collect();
                let mut weights: Vec<f32> = ages.iter().map(|a| layer_weight(s, *a)).collect();
                let dropped = weights.iter().skip(1).position(|w| *w < MIN_LAYER_WEIGHT);
                weights.truncate(dropped.map_or(ages.len(), |n| n + 1));
                let scalar = |images: &[Image]| {
                    let layers: Vec<(&Image, f32)> = ages
                        .iter()
                        .zip(&weights)
                        .map(|(a, w)| (&images[*a], *w))
                        .collect();
                    render_window_scalar(s, &layers, 9, 1)
                };
                let age = 0..s.shutter();
                let frames: Vec<Option<&Image>> =
                    age.clone().map(|a| there(&a).then(|| &images[a])).collect();
                let got = render_window(s, &frames, 9, 3).unwrap();
                for (i, (a, b)) in got.pixels.iter().zip(&scalar(&images).pixels).enumerate() {
                    let same = |c: usize| {
                        a[c].to_bits() == b[c].to_bits() || (a[c].is_nan() && b[c].is_nan())
                    };
                    assert!((0..4).all(same), "{s:?} {w}x{h} {i}: {a:?} {b:?}");
                }
                let frames: Vec<Option<(&[u8], usize)>> = age
                    .map(|a| there(&a).then(|| (&data[a][..], w * 4)))
                    .collect();
                let mut got = vec![9; w * h * 4];
                render_window_bgra8(s, &frames, 9, (&mut got, w * 4), w, h);
                let decoded: Vec<Image> =
                    data.iter().map(|d| decode_bgra8(d, w * 4, w, h)).collect();
                let mut want = vec![0; w * h * 4];
                encode_bgra8(&scalar(&decoded), &mut want, w * 4);
                assert!(got == want, "{s:?} {w}x{h}");

                // One padded frame, into another and into itself.
                let stride = w * 4 + 4;
                let mut single = vec![3; stride * h];
                for (to, from) in single.chunks_mut(stride).zip(data[0].chunks(w * 4)) {
                    to[..w * 4].copy_from_slice(from);
                }
                let mut want = vec![3; stride * h];
                let frames = [Some((&single[..], stride))];
                render_window_bgra8(s, &frames, 9, (&mut want, stride), w, h);
                render_in_place_bgra8(s, 9, (&mut single, stride), w, h);
                assert!(single == want, "in place: {s:?} {w}x{h}");
            }
        }
    }
}
