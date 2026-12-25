//! Sa_attractor: strange attractors as a bounded flow
//! field. A faithful Rust port of the author's own
//! `Sa_attractor` (After Effects C++, `Sabia_effects`
//! pack; core in `Sa_attractorMath.h`, render passes in
//! `Sa_attractor.cpp`).
//!
//! A flow field, NOT an iterated map — and that is the
//! whole design. The obvious construction iterates De
//! Jong or Clifford on the pixel's own coordinate. It
//! renders beautifully and it cannot ship, because a
//! chaotic map is *defined* by sensitive dependence:
//! after a handful of iterations the destination is a
//! property of the attractor, not of the coordinate you
//! started from, so there is no radius within which the
//! picture is a function of the picture, and the halo
//! would have to be the entire layer. So the map is
//! evaluated as a VELOCITY at the layer coordinate and
//! the coordinate is integrated along it, one clamped
//! step at a time: |v| <= 1 by construction, so the
//! reach is exactly Steps x Step Size per axis, and
//! that is the margin the effect reports to the host.
//! What that costs, stated plainly: this is not the
//! true attractor geometry. You get the attractor's
//! *shape* as a field — its folds, its basins, its
//! characteristic curl — dragging the picture through
//! it, rather than the dust of points the map itself
//! converges to. The dust is the thing that has no
//! locality.
//!
//! No state crosses frames or pixels: every output
//! pixel integrates its own trajectory from its own
//! layer coordinate and reads the source at the end of
//! it (Warped), along it (Streaks), or not at all (Flow
//! Field and Displacement Map, which generate a map
//! instead of moving the picture and therefore declare
//! no margin). Modulate scales the step length by
//! something measured from the source pixel the
//! trajectory STARTS on — one sample, taken once,
//! before the walk, from STRAIGHT colour. A gain read
//! along the path would be a gain read from pixels the
//! effect has already displaced, which reintroduces
//! the unbounded dependence through the back door.
//!
//! Precision: the original computes in f32 with the
//! platform's sinf/cosf. This port runs in f64 with
//! `ae_detmath` trigonometry (the map evaluation is
//! nothing but trig, so libm's sin/cos — which differ
//! between the native preview's platform and Windows —
//! would make the two disagree). The native preview and
//! the Windows .aex therefore agree bit for bit.
//! Against the f32 original the difference is the
//! accumulated rounding of up to 200 integration steps
//! through a field whose Lipschitz constant is of order
//! max|A..D| / Scale x Step Size per step: measured by
//! the reference cross-check in the track README and
//! confined to a couple of LSB on textured content.

pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_range, new_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use std::sync::atomic::{AtomicBool, Ordering};

/// A..D valid range, both signs (SA_AT_ABCD_MAX).
pub const ABCD_MAX: f64 = 10.0;

/// The slider's range end for  Max (larger values can be typed in).
pub const SLIDER_ABCD_MAX: f64 = 4.0;
/// Scale valid minimum, layer px per attractor unit
/// (SA_AT_SCALE_MIN). The host conversions may take the
/// buffer value below this, to [`SCALE_FLOOR`].
pub const SCALE_MIN: f64 = 4.0;
/// Scale valid maximum (SA_AT_SCALE_MAX).
pub const SCALE_MAX: f64 = 20000.0;
/// The floor the downsample-scaled Scale may reach: a
/// quarter of the minimum, as in the original's
/// `sa_read_params` (SA_AT_SCALE_MIN * 0.25).
pub const SCALE_FLOOR: f64 = SCALE_MIN * 0.25;
/// Scale default (SA_AT_SCALE_DFLT).
pub const SCALE_DEFAULT: f64 = 300.0;
/// Steps valid range (SA_AT_STEPS_MIN / MAX). Steps is
/// a count, not a length: it is NOT downsample-scaled,
/// or a half-res preview would run a shorter walk than
/// the full render.
pub const STEPS_MIN: i32 = 0;
/// See [`STEPS_MIN`].
pub const STEPS_MAX: i32 = 200;
/// Steps default (SA_AT_STEPS_DFLT).
pub const STEPS_DEFAULT: i32 = 24;
/// Step Size valid maximum, layer px per iteration
/// (SA_AT_STEP_MAX); the slider travels to 8.
pub const STEP_MAX: f64 = 16.0;
/// Step Size default (SA_AT_STEP_DFLT).
pub const STEP_DEFAULT: f64 = 2.0;
/// The magnitude the raw map output is measured against
/// before it is clamped to a unit velocity (SA_AT_NORM).
/// De Jong is a difference of a sine and a cosine, so it
/// lives in [-2, 2] and 2 is exactly the value at which
/// the field runs at full speed — smaller would clip
/// most of the frame to one speed and throw away the
/// structure, larger would leave the whole field
/// crawling.
pub const NORM: f64 = 2.0;
/// Streaks samples the picture along the trajectory
/// rather than at every step (SA_AT_STREAK_TAPS):
/// integrating is four trig calls, sampling is a
/// bilinear fetch, which is what actually costs. 32 is
/// past the point where another tap changes the look of
/// a smear.
pub const STREAK_TAPS: i32 = 32;
/// Hard cap on the checkout margin (SA_AT_MAX_MARGIN),
/// sized so it cannot bite at any setting the UI offers
/// — Steps 200 x Step Size 16 is 3200. It exists only to
/// stop a corrupted or hand-edited project file from
/// turning into a request no host has any business
/// honouring.
pub const MAX_MARGIN: i32 = 3300;

/// Which strange attractor supplies the field (the
/// Attractor popup). The order is the popup's order and
/// is persisted in saved projects: append only, never
/// reorder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    DeJong,
    Clifford,
    Svensson,
    FractalDream,
}

impl Kind {
    pub const LABELS: [&str; 4] = ["De Jong", "Clifford", "Svensson", "Fractal Dream"];
    pub const DEFAULT: Kind = Kind::DeJong;

    /// Popup values are 1-based, as in the original's enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Kind::Clifford,
            3 => Kind::Svensson,
            4 => Kind::FractalDream,
            _ => Kind::DeJong,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            Kind::DeJong => 1,
            Kind::Clifford => 2,
            Kind::Svensson => 3,
            Kind::FractalDream => 4,
        }
    }
}

/// What scales the step length (the Modulate By popup).
/// Persisted order, as above.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modulate {
    None,
    Brightness,
    Darkness,
    Saturation,
    Alpha,
}

impl Modulate {
    pub const LABELS: [&str; 5] = ["None", "Brightness", "Darkness", "Saturation", "Alpha"];
    pub const DEFAULT: Modulate = Modulate::None;

    /// Popup values are 1-based, as in the original's enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Modulate::Brightness,
            3 => Modulate::Darkness,
            4 => Modulate::Saturation,
            5 => Modulate::Alpha,
            _ => Modulate::None,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            Modulate::None => 1,
            Modulate::Brightness => 2,
            Modulate::Darkness => 3,
            Modulate::Saturation => 4,
            Modulate::Alpha => 5,
        }
    }
}

/// What is drawn (the Output popup). Persisted order,
/// as above.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// The picture, fetched from the end of the walk.
    Warped,
    /// The picture averaged along the walk.
    Streaks,
    /// The velocity itself, as colour.
    FlowField,
    /// The total displacement, as a displacement map.
    DisplacementMap,
}

impl Output {
    pub const LABELS: [&str; 4] = ["Warped", "Streaks", "Flow Field", "Displacement Map"];
    pub const DEFAULT: Output = Output::Warped;

    /// Popup values are 1-based, as in the original's enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Output::Streaks,
            3 => Output::FlowField,
            4 => Output::DisplacementMap,
            _ => Output::Warped,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            Output::Warped => 1,
            Output::Streaks => 2,
            Output::FlowField => 3,
            Output::DisplacementMap => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Which attractor supplies the field.
    pub kind: Kind,
    /// The map constants, UI units (-4..4 by the host's
    /// valid range; the core accepts any finite value,
    /// as the original's `sa_read_params` does not clamp
    /// them either).
    pub a: f64,
    /// See [`Settings::a`].
    pub b: f64,
    /// See [`Settings::a`].
    pub c: f64,
    /// See [`Settings::a`].
    pub d: f64,
    /// Field centre in LAYER pixels; `None` selects the
    /// centre of the input image. The plug-in always
    /// supplies a value (the point parameter, rebased to
    /// layer coordinates); the preview leaves it unset
    /// for the AE default of 50%, 50%.
    pub center: Option<(f64, f64)>,
    /// Layer px per attractor unit, in BUFFER pixels
    /// (downsample-scaled by the host conversions; may
    /// sink below [`SCALE_MIN`] to [`SCALE_FLOOR`]).
    pub scale: f64,
    /// Rotation of the velocity, radians.
    pub rotate: f64,
    /// Integration steps, 1..200. A count: never
    /// downsample-scaled.
    pub steps: i32,
    /// Layer px per iteration, in BUFFER pixels
    /// (downsample-scaled by the host conversions).
    pub step_size: f64,
    /// What scales the step length.
    pub modulate: Modulate,
    /// How much of the modulation applies, 0..1.
    pub modulation: f64,
    /// What is drawn.
    pub output: Output,
    /// Blend with the original, 0..1.
    pub amount: f64,
}

impl Default for Settings {
    /// The original's parameter defaults: the classic De
    /// Jong constants, so the effect does something worth
    /// looking at the moment it is applied rather than
    /// sitting on a flat field the user has to go hunting
    /// for.
    fn default() -> Self {
        Self {
            kind: Kind::DEFAULT,
            a: -2.0,
            b: -2.0,
            c: -1.2,
            d: 2.0,
            center: None,
            scale: SCALE_DEFAULT,
            rotate: 0.0,
            steps: STEPS_DEFAULT,
            step_size: STEP_DEFAULT,
            modulate: Modulate::DEFAULT,
            modulation: 1.0,
            output: Output::DEFAULT,
            amount: 1.0,
        }
    }
}

impl Settings {
    /// The original's `sa_read_params` clamps, applied to
    /// host-converted values; non-finite values fall back
    /// to the defaults (the kit's convention — the
    /// original's clamps would pass a NaN through). A..D
    /// are NOT clamped: the original does not clamp them
    /// on read (the host's valid range does), and the
    /// field is finite for any finite constants.
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f64, lo: f64, hi: f64, fallback: f64| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            kind: self.kind,
            a: if self.a.is_finite() { self.a } else { d.a },
            b: if self.b.is_finite() { self.b } else { d.b },
            c: if self.c.is_finite() { self.c } else { d.c },
            d: if self.d.is_finite() { self.d } else { d.d },
            center: match self.center {
                Some((x, y)) if x.is_finite() && y.is_finite() => Some((x, y)),
                Some(_) => None,
                None => None,
            },
            scale: keep(self.scale, SCALE_FLOOR, SCALE_MAX, d.scale),
            rotate: if self.rotate.is_finite() {
                self.rotate
            } else {
                d.rotate
            },
            steps: self.steps.clamp(STEPS_MIN, STEPS_MAX),
            step_size: keep(self.step_size, 0.0, STEP_MAX, d.step_size),
            modulate: self.modulate,
            modulation: keep(self.modulation, 0.0, 1.0, d.modulation),
            output: self.output,
            amount: keep(self.amount, 0.0, 1.0, d.amount),
        }
    }

    /// Everything the effect touches, in BUFFER px: the
    /// original PreRender's margin,
    /// `ceil(clamp(reach, 0, MAX_MARGIN)) + 1`, used as
    /// BOTH the input expansion and the output expansion
    /// for the two outputs that move the picture (content
    /// at source point s is painted at every output pixel
    /// whose walk ends on s, and every such pixel is
    /// within the reach of s — so content genuinely
    /// appears up to `reach` outside the rect the input
    /// occupied). Flow Field and Displacement Map
    /// generate a map rather than moving the picture:
    /// they read nothing outside the pixel and spread
    /// nothing, so the margin is zero — asking for a halo
    /// there would enlarge the layer's bounds by a border
    /// of opaque field colour. Computed from the same
    /// sanitized parameters the render pass uses, so the
    /// halo asked of the host and the reach of the render
    /// cannot disagree.
    pub fn checkout_margin(&self) -> i32 {
        let s = self.sanitized();
        match s.output {
            Output::Warped | Output::Streaks => {
                (reach(s.step_size, s.steps)
                    .clamp(0.0, MAX_MARGIN as f64)
                    .ceil() as i32)
                    + 1
            }
            Output::FlowField | Output::DisplacementMap => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar helpers (the original's SaMath.h, in f64)

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Rec.709 luma, the same weights AE's own effects use.
fn luminance(r: f64, g: f64, b: f64) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

// ---------------------------------------------------------------------------
// The field (Sa_attractorMath.h)

/// The core's working parameters: the settings with the
/// centre resolved to layer pixels, the scale inverted,
/// and the rotation pre-evaluated (the original's
/// `SaAtParams`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowParams {
    pub kind: Kind,
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    /// Field centre, LAYER pixels.
    pub cx: f64,
    /// See [`FlowParams::cx`].
    pub cy: f64,
    /// Layer pixels -> attractor units.
    pub inv_scale: f64,
    /// cos of the flow rotation.
    pub rot_cs: f64,
    /// sin of the flow rotation.
    pub rot_sn: f64,
    /// LAYER pixels per iteration.
    pub step: f64,
}

impl FlowParams {
    /// Build from sanitized settings and a resolved
    /// centre. The rotation is evaluated with
    /// `ae_detmath`, like every other transcendental in
    /// the field.
    pub fn from_settings(s: &Settings, cx: f64, cy: f64) -> Self {
        let (rot_sn, rot_cs) = ae_detmath::sin_cos(s.rotate);
        Self {
            kind: s.kind,
            a: s.a,
            b: s.b,
            c: s.c,
            d: s.d,
            cx,
            cy,
            inv_scale: 1.0 / s.scale,
            rot_cs,
            rot_sn,
            step: s.step_size,
        }
    }
}

/// Velocity at a LAYER coordinate, with |v| <= 1
/// guaranteed.
///
/// Guaranteed, not merely expected: everything
/// downstream — the reach, the halo, the margin the
/// effect reports to AE — is this one inequality. The
/// clamp is written as a scale of the raw vector rather
/// than a per-axis clip so that clamping cannot rotate
/// the direction, which would make the field square off
/// wherever it runs fast.
pub fn field(p: &FlowParams, lx: f64, ly: f64) -> (f64, f64) {
    let u = (lx - p.cx) * p.inv_scale;
    let v = (ly - p.cy) * p.inv_scale;

    let (dx, dy) = match p.kind {
        Kind::Clifford => (
            ae_detmath::sin_cos(p.a * v).0 + p.c * ae_detmath::sin_cos(p.a * u).1,
            ae_detmath::sin_cos(p.b * u).0 + p.d * ae_detmath::sin_cos(p.b * v).1,
        ),
        Kind::Svensson => (
            p.d * ae_detmath::sin_cos(p.a * u).0 - ae_detmath::sin_cos(p.b * v).0,
            p.c * ae_detmath::sin_cos(p.a * u).1 + ae_detmath::sin_cos(p.b * v).1,
        ),
        Kind::FractalDream => (
            ae_detmath::sin_cos(p.b * v).0 + p.c * ae_detmath::sin_cos(p.b * u).0,
            ae_detmath::sin_cos(p.a * u).0 + p.d * ae_detmath::sin_cos(p.a * v).0,
        ),
        Kind::DeJong => (
            ae_detmath::sin_cos(p.a * v).0 - ae_detmath::sin_cos(p.b * u).1,
            ae_detmath::sin_cos(p.c * u).0 - ae_detmath::sin_cos(p.d * v).1,
        ),
    };

    /*  A coordinate far enough out that the multiply
    overflows, or a scale small enough that it does,
    must produce no motion rather than a NaN that then
    poisons every remaining step of the walk. (The
    original tests for NaN; detmath's sin_cos is finite
    for every finite input of sane size but can return
    NaN for astronomically large ones, so the port tests
    for finite — the same zero-velocity answer on every
    input the original produces one for.) */
    if !dx.is_finite() || !dy.is_finite() {
        return (0.0, 0.0);
    }

    let g = (dx * dx + dy * dy).sqrt();
    if !(g > 1e-6) {
        return (0.0, 0.0);
    }

    let k = g.min(NORM) / (g * NORM);
    let rx = dx * k;
    let ry = dy * k;

    (rx * p.rot_cs - ry * p.rot_sn, rx * p.rot_sn + ry * p.rot_cs)
}

/// One integration step, in place. `gain` is the
/// picture's say, in [0, 1].
pub fn advance(p: &FlowParams, gain: f64, x: &mut f64, y: &mut f64) {
    let (vx, vy) = field(p, *x, *y);
    *x += vx * p.step * gain;
    *y += vy * p.step * gain;
}

/// Where the pixel at (x0, y0) ends up after `steps`
/// iterations. Steps past the cap clamp, the same way
/// the reach clamps, because the two have to agree.
pub fn trace(p: &FlowParams, x0: f64, y0: f64, gain: f64, steps: i32) -> (f64, f64) {
    let n = steps.min(STEPS_MAX);
    let (mut x, mut y) = (x0, y0);
    for _ in 0..n {
        advance(p, gain, &mut x, &mut y);
    }
    (x, y)
}

/// How far a pixel can travel, in LAYER pixels, per
/// axis. |v| <= 1 bounds each component by 1 as well,
/// gain is at most 1, and every step is at most `step`
/// long — so this is exact rather than generous.
pub fn reach(step: f64, steps: i32) -> f64 {
    if steps <= 0 {
        return 0.0;
    }
    steps.min(STEPS_MAX) as f64 * step
}

/// Step-length multiplier for a source pixel, STRAIGHT
/// (un-premultiplied) RGBA in, [0, 1] out. Always in
/// [0, 1] whichever source is picked, because the reach
/// depends on it: a modulation that could exceed one
/// would silently invalidate every margin this effect
/// reports.
#[inline(always)]
pub fn gain(rgba: [f64; 4], mode: Modulate, amount: f64) -> f64 {
    let v = match mode {
        Modulate::Brightness => clamp01(luminance(rgba[0], rgba[1], rgba[2])),
        Modulate::Darkness => 1.0 - clamp01(luminance(rgba[0], rgba[1], rgba[2])),
        Modulate::Saturation => {
            let r = clamp01(rgba[0]);
            let g = clamp01(rgba[1]);
            let b = clamp01(rgba[2]);
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            if mx > 1e-6 {
                (mx - mn) / mx
            } else {
                0.0
            }
        }
        Modulate::Alpha => clamp01(rgba[3]),
        /* A true zero cost, not a gain of about one: None
        ignores Amount entirely. */
        Modulate::None => return 1.0,
    };
    clamp01(lerp(1.0, v, clamp01(amount)))
}

/// The velocity as colour: the two components around
/// mid grey, speed in blue. Signed data in an unsigned
/// channel has exactly one sane convention and this is
/// it — the same one AE's own Displacement Map expects,
/// so this view can be used as a map as well as looked
/// at.
pub fn field_color(vx: f64, vy: f64) -> [f64; 3] {
    [
        clamp01(0.5 + 0.5 * vx),
        clamp01(0.5 + 0.5 * vy),
        clamp01((vx * vx + vy * vy).sqrt()),
    ]
}

/// The whole displacement as colour, scaled by the
/// reach so that the map uses its full range whatever
/// Steps and Step Size are set to — a map normalised by
/// a fixed number instead would go flat grey as soon as
/// the walk was short, and the user would reasonably
/// conclude the effect was broken.
pub fn disp_color(dx: f64, dy: f64, reach: f64) -> [f64; 3] {
    let k = if reach > 1e-6 { 0.5 / reach } else { 0.0 };
    [clamp01(0.5 + dx * k), clamp01(0.5 + dy * k), 0.5]
}

/// How many iterations between picture samples along a
/// streak. Kept with the core rather than in the render
/// loop so the tests can check that the taps really do
/// cover the path.
pub fn streak_stride(steps: i32) -> i32 {
    if steps <= STREAK_TAPS {
        1
    } else {
        (steps + STREAK_TAPS - 1) / STREAK_TAPS
    }
}

// ---------------------------------------------------------------------------
// Decode / encode (the original works on AE's
// premultiplied worlds; the kit's images are straight)

/// Finite values first (NaN is 0); alpha clipped to
/// 0..1, colour kept raw (HDR survives, as in the
/// original).
#[inline(always)]
fn clean(p: [f32; 4]) -> [f32; 4] {
    [
        finite_or_zero(p[0]),
        finite_or_zero(p[1]),
        finite_or_zero(p[2]),
        sanitize(p[3], 0.0, 1.0, 0.0),
    ]
}

/// One input pixel as the render sees it: PREMULTIPLIED,
/// in f64. Multiplying by the (sanitized) alpha is exact
/// in f64 for f32 inputs, so the Amount blend at 0
/// returns the pixel bit for bit through [`encode`].
#[inline(always)]
fn decode_premul(p: [f32; 4]) -> [f64; 4] {
    let c = clean(p);
    let a = c[3] as f64;
    [c[0] as f64 * a, c[1] as f64 * a, c[2] as f64 * a, a]
}

/// Undo premultiplication, the original's `sa_unpremul`:
/// at alpha 1 the pixel passes through untouched; at
/// (near-)zero alpha the colour is unrecoverable and
/// reads as zero — nothing downstream can see it,
/// because it is multiplied by the alpha again on the
/// way out.
#[inline(always)]
fn unpremul(rgba: &mut [f64; 4]) {
    let a = rgba[3];
    if a == 1.0 {
        return;
    }
    if a <= 1e-6 {
        rgba[0] = 0.0;
        rgba[1] = 0.0;
        rgba[2] = 0.0;
        return;
    }
    let k = 1.0 / a;
    rgba[0] *= k;
    rgba[1] *= k;
    rgba[2] *= k;
}

/// Encode one composited (premultiplied) pixel back to
/// the kit's straight form. At alpha 0 the colour is
/// zero by construction (every contribution was
/// premultiplied), so the pixel is transparent black.
fn encode(p: [f64; 4]) -> [f32; 4] {
    if p[3] > 0.0 {
        [
            (p[0] / p[3]) as f32,
            (p[1] / p[3]) as f32,
            (p[2] / p[3]) as f32,
            p[3] as f32,
        ]
    } else {
        [0.0, 0.0, 0.0, p[3] as f32]
    }
}

// ---------------------------------------------------------------------------
// Sampling (the original's sa_sample_bilinear_zero, in
// f64 over the decoded premultiplied plane)

/// Rows per task of the parallel passes.
const ROWS: usize = 8;

/// The premultiplied pixels of the input. An image that
/// is opaque and finite throughout is its own
/// premultiplied form, so nothing is stored for it.
struct Source<'a> {
    straight: &'a [[f32; 4]],
    premul: Option<Vec<[f64; 4]>>,
    iw: i32,
    ih: i32,
}

impl<'a> Source<'a> {
    fn new(input: &'a Image, workers: usize) -> Self {
        let (w, h) = (input.width, input.height);
        let opaque = AtomicBool::new(true);
        for_each_row_range(h, workers, |rows| {
            let pixels = &input.pixels[rows.start * w..rows.end * w];
            // One flag per row: the loop inside vectorises.
            for row in pixels.chunks(w.max(1)) {
                let good = |p: &[f32; 4]| {
                    let mut ok = p[3] == 1.0;
                    for v in &p[..3] {
                        ok &= v.is_finite();
                    }
                    ok
                };
                if !row.iter().fold(true, |ok, p| ok & good(p)) {
                    opaque.store(false, Ordering::Relaxed);
                    return;
                }
            }
        });
        let premul = (!opaque.into_inner()).then(|| {
            let fill = |y0: usize, rows: &mut [[f64; 4]]| {
                let from = &input.pixels[y0 * w..][..rows.len()];
                for (d, p) in rows.iter_mut().zip(from) {
                    *d = decode_premul(*p);
                }
            };
            // SAFETY: `fill` writes every pixel of its rows.
            unsafe { new_rows(w * h, w, ROWS, workers, fill) }
        });
        Self {
            straight: &input.pixels,
            premul,
            iw: w as i32,
            ih: h as i32,
        }
    }

    #[inline(always)]
    fn at(&self, i: usize) -> [f64; 4] {
        match &self.premul {
            Some(p) => p[i],
            None => self.straight[i].map(f64::from),
        }
    }

    /// One tap of the transparent-outside fetch: pixels
    /// outside the delivered buffer are empty, not
    /// edge-clamped — a walk that reaches past the layer
    /// should show nothing there rather than a smeared
    /// streak of the border pixel.
    #[inline(always)]
    fn at_or_zero(&self, x: i32, y: i32) -> [f64; 4] {
        if x < 0 || y < 0 || x >= self.iw || y >= self.ih {
            return [0.0; 4];
        }
        self.at(y as usize * self.iw as usize + x as usize)
    }
}

/// Bilinear fetch at a continuous BUFFER coordinate
/// (pixel centres at n + 0.5 sit at integer + 0.5, so
/// callers subtract 0.5 from layer coordinates), with a
/// transparent surround. Split into an interior fast
/// path and an edge path exactly as the original is;
/// only the fetch differs between them, so the result
/// is identical by construction.
fn sample_bilinear_zero(src: &Source, x: f64, y: f64) -> [f64; 4] {
    let (iw, ih) = (src.iw, src.ih);
    let fx = x.floor();
    let fy = y.floor();
    let tx = x - fx;
    let ty = y - fy;
    let x0 = fx as i32;
    let y0 = fy as i32;

    let (p00, p10, p01, p11);
    if x0 >= 0 && y0 >= 0 && x0 + 1 < iw && y0 + 1 < ih {
        let r0 = y0 as usize * iw as usize + x0 as usize;
        let r1 = r0 + iw as usize;
        p00 = src.at(r0);
        p10 = src.at(r0 + 1);
        p01 = src.at(r1);
        p11 = src.at(r1 + 1);
    } else {
        /* Wholly outside (including the one-pixel bleed a
        bilinear tap reaches). */
        if x0 < -1 || y0 < -1 || x0 >= iw || y0 >= ih {
            return [0.0; 4];
        }
        p00 = src.at_or_zero(x0, y0);
        p10 = src.at_or_zero(x0 + 1, y0);
        p01 = src.at_or_zero(x0, y0 + 1);
        p11 = src.at_or_zero(x0 + 1, y0 + 1);
    }

    let mut out = [0.0f64; 4];
    for i in 0..4 {
        out[i] = lerp(lerp(p00[i], p10[i], tx), lerp(p01[i], p11[i], tx), ty);
    }
    out
}

// ---------------------------------------------------------------------------
// Render entry points

/// The settings applied to `input` (whole frame, layer
/// origin (0, 0)).
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_rect_inner(
        settings,
        input,
        (0, 0),
        (0, 0),
        input.width,
        input.height,
        workers,
    )
}

#[cfg(test)]
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    render_rect_inner(
        settings,
        input,
        (0, 0),
        (0, 0),
        input.width,
        input.height,
        workers,
    )
}

/// Render an `out_w` x `out_h` output whose top-left
/// pixel sits at `output_origin` in layer coordinates,
/// reading `input` whose top-left pixel sits at
/// `input_origin`. The field is a function of layer
/// coordinates only, so a partial render with the
/// correspondingly grown input equals the crop of the
/// full render bit for bit.
pub fn render_rect(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    out_w: usize,
    out_h: usize,
) -> Image {
    let workers = workers_for(out_w * out_h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    render_rect_inner(
        settings,
        input,
        input_origin,
        output_origin,
        out_w,
        out_h,
        workers,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_rect_inner(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    out_w: usize,
    out_h: usize,
    workers: usize,
) -> Image {
    let s = settings.sanitized();
    if out_w == 0 || out_h == 0 {
        return Image::new(out_w, out_h, vec![[0.0; 4]; out_w * out_h]);
    }
    /* The whole checkout (the halo included — a walk
    can end anywhere within the reach of the output rect,
    which the checkout covers). */
    let src = Source::new(input, workers);

    /* The centre: the plug-in's point parameter, already
    rebased to layer coordinates, or the centre of the
    input the caller handed over (the preview's stand-in
    for the AE default of 50%, 50%). */
    let (cx, cy) = match s.center {
        Some(c) => c,
        None => (
            input_origin.0 as f64 + src.iw as f64 * 0.5,
            input_origin.1 as f64 + src.ih as f64 * 0.5,
        ),
    };
    let ctx = Frame {
        p: FlowParams::from_settings(&s, cx, cy),
        s,
        src,
        input_origin,
        output_origin,
        width: out_w,
    };
    #[cfg(target_arch = "x86_64")]
    let simd = std::is_x86_feature_detected!("avx2") && ctx.tame(out_h);
    let fill = |y0: usize, rows: &mut [[f32; 4]]| {
        for (y, row) in (y0..).zip(rows.chunks_exact_mut(out_w)) {
            if ctx.s.amount == 0.0 && ctx.copy_row(y, row) {
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if simd {
                // SAFETY: AVX2 is present, and `tame` was checked.
                unsafe { avx2::render_row(&ctx, y, row) };
                continue;
            }
            ctx.render_row(y, row);
        }
    };
    // SAFETY: `fill` writes every pixel of its rows.
    let out = unsafe { new_rows(out_w * out_h, out_w, ROWS, workers, fill) };
    Image::new(out_w, out_h, out)
}

/// Everything a row of the output needs.
struct Frame<'a> {
    s: Settings,
    p: FlowParams,
    src: Source<'a>,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    width: usize,
}

impl Frame<'_> {
    /// Whether every argument of the map's sines stays
    /// within +-1e6 on every walk of a `height` rows high
    /// output (and with it every value of the field is
    /// finite): the SIMD walk checks neither.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    fn tame(&self, height: usize) -> bool {
        let p = &self.p;
        let (ox, oy) = self.output_origin;
        let far = (ox as f64).abs() + (oy as f64).abs() + (self.width + height) as f64;
        let far = far + p.cx.abs() + p.cy.abs() + reach(p.step, self.s.steps) + 1.0;
        let most = p.a.abs().max(p.b.abs()).max(p.c.abs()).max(p.d.abs());
        most < 1e6 && far * p.inv_scale < 1e6 && far * p.inv_scale * most < 1e6
    }

    /// The input pixel under column `x` of row `y`,
    /// premultiplied; empty outside the checked-out input.
    #[inline(always)]
    fn original(&self, x: usize, y: usize) -> [f64; 4] {
        self.src.at_or_zero(
            self.output_origin.0 + x as i32 - self.input_origin.0,
            self.output_origin.1 + y as i32 - self.input_origin.1,
        )
    }

    /// The step multiplier of a pixel. The gain is
    /// measured from straight colour, not from the
    /// premultiplied pixel: otherwise a soft matte's edge
    /// would read as darker than it is and the flow would
    /// slow down along every alpha boundary in the frame.
    #[inline(always)]
    fn gain_of(&self, orig: [f64; 4]) -> f64 {
        let mut straight = orig;
        unpremul(&mut straight);
        gain(straight, self.s.modulate, self.s.modulation)
    }

    /// Only the two outputs that move the picture
    /// modulate; the generated maps walk at full speed.
    fn modulated(&self) -> bool {
        matches!(self.s.output, Output::Warped | Output::Streaks)
            && self.s.modulate != Modulate::None
    }

    /// The row at Amount 0: the walks add zeros to it. A
    /// negative zero would take the sign of that sum, so
    /// for a row with one the answer is false.
    fn copy_row(&self, y: usize, row: &mut [[f32; 4]]) -> bool {
        for (x, cell) in row.iter_mut().enumerate() {
            let p = self.original(x, y);
            if p.iter().any(|v| *v == 0.0 && v.is_sign_negative()) {
                return false;
            }
            *cell = encode(p);
        }
        true
    }

    fn render_row(&self, y: usize, row: &mut [[f32; 4]]) {
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = self.render_pixel(x, y);
        }
    }

    fn render_pixel(&self, x: usize, y: usize) -> [f32; 4] {
        let (s, p, src) = (&self.s, &self.p, &self.src);
        let steps = s.steps;
        let stride = streak_stride(steps);
        let rch = reach(s.step_size, steps);
        let amount = s.amount;
        let (iox, ioy) = (self.input_origin.0 as f64, self.input_origin.1 as f64);
        let ly = self.output_origin.1 as f64 + y as f64 + 0.5;
        let lx = self.output_origin.0 as f64 + x as f64 + 0.5;
        let orig = self.original(x, y);
        let g = if self.modulated() {
            self.gain_of(orig)
        } else {
            1.0
        };

        let res = match s.output {
            Output::FlowField => {
                let (vx, vy) = field(p, lx, ly);
                let rgb = field_color(vx, vy);
                [rgb[0], rgb[1], rgb[2], 1.0]
            }
            Output::DisplacementMap => {
                let (ex, ey) = trace(p, lx, ly, g, steps);
                let rgb = disp_color(ex - lx, ey - ly, rch);
                [rgb[0], rgb[1], rgb[2], 1.0]
            }
            Output::Streaks => {
                /* The picture averaged along the
                trajectory: a line integral convolution,
                which is what turns a flow field into
                smoke rather than into a displaced
                still. Taps are spaced along the walk
                (see streak_stride) because integrating
                is trig and sampling is memory. */
                let mut acc = [0.0f64; 4];
                let mut taps = 0i32;
                let (mut px, mut py) = (lx, ly);
                for i in 0..=steps {
                    if i % stride == 0 {
                        let smp = sample_bilinear_zero(src, px - iox - 0.5, py - ioy - 0.5);
                        for ch in 0..4 {
                            acc[ch] += smp[ch];
                        }
                        taps += 1;
                    }
                    if i < steps {
                        advance(p, g, &mut px, &mut py);
                    }
                }
                let k = if taps > 0 { 1.0 / taps as f64 } else { 0.0 };
                [acc[0] * k, acc[1] * k, acc[2] * k, acc[3] * k]
            }
            Output::Warped => {
                let (ex, ey) = trace(p, lx, ly, g, steps);
                /* Transparent outside the delivered
                buffer, not edge-clamped: a walk that
                reaches past the layer should show
                nothing there rather than a smeared
                streak of the border pixel. */
                sample_bilinear_zero(src, ex - iox - 0.5, ey - ioy - 0.5)
            }
        };

        /* Both sides of this blend are premultiplied,
        which is the only form a straight lerp of two
        RGBA pixels is correct in. */
        encode([
            lerp(orig[0], res[0], amount),
            lerp(orig[1], res[1], amount),
            lerp(orig[2], res[2], amount),
            lerp(orig[3], res[3], amount),
        ])
    }
}

/// [`Frame::render_row`] with eight walks side by side,
/// designed in `blood/effects/67_attractor/attractor.blood`.
/// The operations of a walk are those of [`advance`] and
/// `ae_detmath::sin_cos`, in the same order, so the
/// output has the same bits.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// Vectors walking together: a step is one long
    /// dependency chain, a second vector fills its waits.
    const GROUPS: usize = 2;
    const LANES: usize = 4 * GROUPS;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn set(v: f64) -> __m256d {
        _mm256_set1_pd(v)
    }

    /// Above this |r| the reduction might have met a tie of
    /// `f64::round` (half away from zero), which rounds to
    /// even here: pi/4, less far more than the rounding
    /// errors of `reduce` for |x| < 1e6.
    const TIE: f64 = 0.785_398_1;

    /// `r = x - k pi/2` for `k` the integer nearest to
    /// `x 2/pi`, `r^2`, and `k` (modulo four) in the low
    /// bits of each lane.
    #[derive(Clone, Copy)]
    struct Reduced {
        r: __m256d,
        r2: __m256d,
        q: __m256i,
    }

    /// For |x| < 1e6. `worst` collects the largest `r^2`:
    /// beyond [`TIE`] squared the result may be wrong.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn reduce(x: __m256d, worst: &mut __m256d) -> Reduced {
        // Beside 1.5 * 2^52 the low mantissa bits are the integer.
        let magic = set(6_755_399_441_055_744.0);
        let sum = _mm256_add_pd(_mm256_mul_pd(x, set(std::f64::consts::FRAC_2_PI)), magic);
        let k = _mm256_sub_pd(sum, magic);
        let hi = _mm256_mul_pd(k, set(std::f64::consts::FRAC_PI_2));
        let lo = _mm256_mul_pd(k, set(6.123_233_995_736_766e-17));
        let r = _mm256_sub_pd(_mm256_sub_pd(x, hi), lo);
        let r2 = _mm256_mul_pd(r, r);
        *worst = _mm256_max_pd(*worst, r2);
        Reduced {
            r,
            r2,
            q: _mm256_castpd_si256(sum),
        }
    }

    /// `v` with bit 1 of each lane of `q` as its sign.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn signed(v: __m256d, q: __m256i) -> __m256d {
        let minus = _mm256_castsi256_pd(_mm256_slli_epi64::<62>(q));
        _mm256_xor_pd(v, _mm256_and_pd(minus, set(-0.0)))
    }

    const S: [f64; 5] = [
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362_880.0,
        -1.0 / 39_916_800.0,
    ];
    const C: [f64; 6] = [
        -0.5,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40_320.0,
        -1.0 / 3_628_800.0,
        1.0 / 479_001_600.0,
    ];

    /// The sine of quadrant `q`: the sine polynomial of
    /// `r` in even lanes, the cosine one in odd lanes, run
    /// as one polynomial with a coefficient per lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn quarter_wave(a: Reduced, q: __m256i) -> __m256d {
        // Bit 1 of each lane selects within a [sine, cosine] pair.
        let odd = _mm256_slli_epi64::<1>(q);
        let c = |s: f64, c: f64| _mm256_permutevar_pd(_mm256_setr_pd(s, c, s, c), odd);
        let mut p = c(0.0, C[5]);
        for i in (0..5).rev() {
            p = _mm256_add_pd(c(S[i], C[i]), _mm256_mul_pd(a.r2, p));
        }
        p = _mm256_add_pd(set(1.0), _mm256_mul_pd(a.r2, p));
        let odd = _mm256_castsi256_pd(_mm256_slli_epi64::<63>(q));
        signed(_mm256_mul_pd(_mm256_blendv_pd(a.r, set(1.0), odd), p), q)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sin(a: Reduced) -> __m256d {
        quarter_wave(a, a.q)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn next(q: __m256i) -> __m256i {
        _mm256_add_epi64(q, _mm256_set1_epi64x(1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn cos(a: Reduced) -> __m256d {
        quarter_wave(a, next(a.q))
    }

    /// Both of one argument: two plain polynomials.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sin_cos(a: Reduced) -> (__m256d, __m256d) {
        let mut s = set(S[4]);
        for i in (0..4).rev() {
            s = _mm256_add_pd(set(S[i]), _mm256_mul_pd(a.r2, s));
        }
        s = _mm256_mul_pd(a.r, _mm256_add_pd(set(1.0), _mm256_mul_pd(a.r2, s)));
        let mut c = set(C[5]);
        for i in (0..5).rev() {
            c = _mm256_add_pd(set(C[i]), _mm256_mul_pd(a.r2, c));
        }
        c = _mm256_add_pd(set(1.0), _mm256_mul_pd(a.r2, c));
        let odd = _mm256_castsi256_pd(_mm256_slli_epi64::<63>(a.q));
        (
            signed(_mm256_blendv_pd(s, c, odd), a.q),
            signed(_mm256_blendv_pd(c, s, odd), next(a.q)),
        )
    }

    /// [`field`] for four positions, for one kind. Equal
    /// constants (the defaults have them) share sines.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn velocity<const KIND: i32>(
        p: &FlowParams,
        x: __m256d,
        y: __m256d,
        worst: &mut __m256d,
    ) -> (__m256d, __m256d) {
        let (add, sub, mul) = (
            |a, b| _mm256_add_pd(a, b),
            |a, b| _mm256_sub_pd(a, b),
            |a, b| _mm256_mul_pd(a, b),
        );
        let u = mul(sub(x, set(p.cx)), set(p.inv_scale));
        let v = mul(sub(y, set(p.cy)), set(p.inv_scale));
        let mut wave = |k: f64, t: __m256d| reduce(_mm256_mul_pd(set(k), t), worst);
        let same = p.a == p.b;
        let (dx, dy) = match KIND {
            2 => {
                let (au, av) = (wave(p.a, u), wave(p.a, v));
                let (sin_av, cos_au, sin_bu, cos_bv);
                if same {
                    (sin_av, cos_bv) = sin_cos(av);
                    (sin_bu, cos_au) = sin_cos(au);
                } else {
                    (sin_av, cos_au) = (sin(av), cos(au));
                    (sin_bu, cos_bv) = (sin(wave(p.b, u)), cos(wave(p.b, v)));
                }
                (
                    add(sin_av, mul(set(p.c), cos_au)),
                    add(sin_bu, mul(set(p.d), cos_bv)),
                )
            }
            3 => {
                let (sin_au, cos_au) = sin_cos(wave(p.a, u));
                let (sin_bv, cos_bv) = sin_cos(wave(p.b, v));
                (
                    sub(mul(set(p.d), sin_au), sin_bv),
                    add(mul(set(p.c), cos_au), cos_bv),
                )
            }
            4 => {
                let (bu, bv) = (sin(wave(p.b, u)), sin(wave(p.b, v)));
                let (au, av) = if same {
                    (bu, bv)
                } else {
                    (sin(wave(p.a, u)), sin(wave(p.a, v)))
                };
                (add(bv, mul(set(p.c), bu)), add(au, mul(set(p.d), av)))
            }
            _ => {
                let av = wave(p.a, v);
                // The cosine is even, to the bit.
                let (sin_av, cos_dv) = if p.d.abs() == p.a.abs() {
                    sin_cos(av)
                } else {
                    (sin(av), cos(wave(p.d, v)))
                };
                (
                    sub(sin_av, cos(wave(p.b, u))),
                    sub(sin(wave(p.c, u)), cos_dv),
                )
            }
        };
        let g = _mm256_sqrt_pd(add(mul(dx, dx), mul(dy, dy)));
        let k = _mm256_div_pd(_mm256_min_pd(g, set(NORM)), mul(g, set(NORM)));
        let (rx, ry) = (mul(dx, k), mul(dy, k));
        // Below 1e-6 (0 / 0 included) there is no motion.
        let moving = _mm256_cmp_pd::<_CMP_GT_OQ>(g, set(1e-6));
        let (vx, vy) = if p.rot_sn == 0.0 && p.rot_cs == 1.0 {
            // Only the sign of a zero could differ: no result sees it.
            (rx, ry)
        } else {
            let (cs, sn) = (set(p.rot_cs), set(p.rot_sn));
            (sub(mul(rx, cs), mul(ry, sn)), add(mul(rx, sn), mul(ry, cs)))
        };
        (_mm256_and_pd(vx, moving), _mm256_and_pd(vy, moving))
    }

    /// The positions of [`LANES`] walks.
    struct Walk {
        x: [__m256d; GROUPS],
        y: [__m256d; GROUPS],
        /// The step multipliers, `None` for ones.
        g: Option<[__m256d; GROUPS]>,
        /// See [`reduce`].
        worst: __m256d,
    }

    impl Walk {
        /// One [`advance`].
        #[inline]
        #[target_feature(enable = "avx2")]
        fn advance<const KIND: i32>(&mut self, p: &FlowParams) {
            for i in 0..GROUPS {
                let (x, y) = (self.x[i], self.y[i]);
                let (vx, vy) = velocity::<KIND>(p, x, y, &mut self.worst);
                let mut dx = _mm256_mul_pd(vx, set(p.step));
                let mut dy = _mm256_mul_pd(vy, set(p.step));
                if let Some(g) = &self.g {
                    dx = _mm256_mul_pd(dx, g[i]);
                    dy = _mm256_mul_pd(dy, g[i]);
                }
                self.x[i] = _mm256_add_pd(x, dx);
                self.y[i] = _mm256_add_pd(y, dy);
            }
        }

        /// Whether a rounding tie may have made a position wrong.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn doubtful(&self) -> bool {
            let bad = _mm256_cmp_pd::<_CMP_GE_OQ>(self.worst, set(TIE * TIE));
            _mm256_movemask_pd(bad) != 0
        }

        /// Adds [`sample_bilinear_zero`] at the walks'
        /// positions to `acc`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn sample(&self, ctx: &Frame, acc: &mut [__m256d; LANES]) {
            let src = &ctx.src;
            let origin = ctx.input_origin;
            for i in 0..GROUPS {
                let at = |v, o: i32| _mm256_sub_pd(_mm256_sub_pd(v, set(o as f64)), set(0.5));
                let (x, y) = (at(self.x[i], origin.0), at(self.y[i], origin.1));
                let (fx, fy) = (_mm256_floor_pd(x), _mm256_floor_pd(y));
                let (tx, ty) = (_mm256_sub_pd(x, fx), _mm256_sub_pd(y, fy));
                let (x0, y0) = (_mm256_cvttpd_epi32(fx), _mm256_cvttpd_epi32(fy));
                let w = _mm_set1_epi32(src.iw);
                let first = _mm_add_epi32(_mm_mullo_epi32(y0, w), x0);
                // Walks wholly outside may have wrapped here.
                let below = |v, n: i32| _mm_cmpgt_epi32(_mm_set1_epi32(n - 1), v);
                let inside = _mm_and_si128(below(x0, src.iw), below(y0, src.ih));
                let outside = _mm_or_si128(x0, y0);
                let inside = _mm_andnot_si128(outside, inside);
                let inside = _mm_movemask_ps(_mm_castsi128_ps(inside));
                let ints = |v| {
                    let mut a = [0i32; 4];
                    // SAFETY: four values.
                    unsafe { _mm_storeu_si128(a.as_mut_ptr().cast(), v) };
                    a
                };
                let (txs, tys, first) = (store(tx), store(ty), ints(first));
                for j in 0..4 {
                    let p = if inside >> j & 1 == 1 {
                        let r0 = first[j] as usize;
                        // SAFETY: 0 <= x0 < iw - 1 and 0 <= y0 < ih - 1.
                        unsafe { neighbours(src, r0, r0 + src.iw as usize) }
                    } else {
                        let (x0, y0) = (ints(x0)[j], ints(y0)[j]);
                        if x0 < -1 || y0 < -1 || x0 >= src.iw || y0 >= src.ih {
                            continue;
                        }
                        [(0, 0), (1, 0), (0, 1), (1, 1)]
                            .map(|(dx, dy)| load(src.at_or_zero(x0 + dx, y0 + dy)))
                    };
                    let (tx, ty) = (set(txs[j]), set(tys[j]));
                    let v = mix(mix(p[0], p[1], tx), mix(p[2], p[3], tx), ty);
                    acc[4 * i + j] = _mm256_add_pd(acc[4 * i + j], v);
                }
            }
        }
    }

    /// The pixels `r0`, `r0 + 1`, `r1`, `r1 + 1`.
    ///
    /// # Safety
    /// They must be inside the image.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn neighbours(src: &Source, r0: usize, r1: usize) -> [__m256d; 4] {
        match &src.premul {
            Some(p) => {
                let at = |i: usize| _mm256_loadu_pd(p.as_ptr().add(i).cast());
                [at(r0), at(r0 + 1), at(r1), at(r1 + 1)]
            }
            None => {
                let p = src.straight.as_ptr();
                let at = |i: usize| _mm256_cvtps_pd(_mm_loadu_ps(p.add(i).cast()));
                [at(r0), at(r0 + 1), at(r1), at(r1 + 1)]
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store(v: __m256d) -> [f64; 4] {
        let mut a = [0.0; 4];
        // SAFETY: four values.
        unsafe { _mm256_storeu_pd(a.as_mut_ptr(), v) };
        a
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(p: [f64; 4]) -> __m256d {
        // SAFETY: four values.
        unsafe { _mm256_loadu_pd(p.as_ptr()) }
    }

    /// [`lerp`].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mix(a: __m256d, b: __m256d, t: __m256d) -> __m256d {
        _mm256_add_pd(a, _mm256_mul_pd(_mm256_sub_pd(b, a), t))
    }

    /// [`clamp01`] of numbers that are neither NaN nor -0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn unit(v: __m256d) -> __m256d {
        _mm256_min_pd(_mm256_max_pd(v, _mm256_setzero_pd()), set(1.0))
    }

    /// Four pixels from their channels.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pixels(r: __m256d, g: __m256d, b: __m256d, a: __m256d) -> [__m256d; 4] {
        let (rg0, rg1) = (_mm256_unpacklo_pd(r, g), _mm256_unpackhi_pd(r, g));
        let (ba0, ba1) = (_mm256_unpacklo_pd(b, a), _mm256_unpackhi_pd(b, a));
        [
            _mm256_permute2f128_pd::<0x20>(rg0, ba0),
            _mm256_permute2f128_pd::<0x20>(rg1, ba1),
            _mm256_permute2f128_pd::<0x31>(rg0, ba0),
            _mm256_permute2f128_pd::<0x31>(rg1, ba1),
        ]
    }

    /// [`Frame::render_row`]; the frame must be
    /// [`Frame::tame`].
    #[target_feature(enable = "avx2")]
    pub fn render_row(ctx: &Frame, y: usize, row: &mut [[f32; 4]]) {
        match ctx.s.kind {
            Kind::DeJong => row_of::<1>(ctx, y, row),
            Kind::Clifford => row_of::<2>(ctx, y, row),
            Kind::Svensson => row_of::<3>(ctx, y, row),
            Kind::FractalDream => row_of::<4>(ctx, y, row),
        }
    }

    #[target_feature(enable = "avx2")]
    fn row_of<const KIND: i32>(ctx: &Frame, y: usize, row: &mut [[f32; 4]]) {
        let (s, p) = (&ctx.s, &ctx.p);
        let modulated = ctx.modulated();
        let (ox, oy) = ctx.output_origin;
        let ly = oy as f64 + y as f64 + 0.5;
        let last = ctx.width - 1;
        let half = set(0.5);
        for (block, cells) in row.chunks_mut(LANES).enumerate() {
            // Lanes past the end repeat the last pixel.
            let columns: [usize; LANES] = std::array::from_fn(|i| (block * LANES + i).min(last));
            let orig = columns.map(|x| ctx.original(x, y));
            let from = columns.map(|x| ox as f64 + x as f64 + 0.5);
            let group = |v: &[f64; LANES], i: usize| {
                // SAFETY: four values from 4 i on, i < GROUPS.
                unsafe { _mm256_loadu_pd(v.as_ptr().add(4 * i)) }
            };
            let start: [__m256d; GROUPS] = std::array::from_fn(|i| group(&from, i));
            let mut walk = Walk {
                x: start,
                y: [set(ly); GROUPS],
                g: modulated.then(|| {
                    let gains = orig.map(|o| ctx.gain_of(o));
                    std::array::from_fn(|i| group(&gains, i))
                }),
                worst: _mm256_setzero_pd(),
            };
            let mut res = [_mm256_setzero_pd(); LANES];
            match s.output {
                Output::FlowField => {
                    for i in 0..GROUPS {
                        let (vx, vy) = velocity::<KIND>(p, walk.x[i], walk.y[i], &mut walk.worst);
                        let sum = _mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy));
                        let grey = |v| unit(_mm256_add_pd(half, _mm256_mul_pd(half, v)));
                        let rgb = (grey(vx), grey(vy), unit(_mm256_sqrt_pd(sum)));
                        let four = pixels(rgb.0, rgb.1, rgb.2, set(1.0));
                        res[4 * i..4 * i + 4].copy_from_slice(&four);
                    }
                }
                Output::Streaks => {
                    let stride = streak_stride(s.steps);
                    let mut taps = 0;
                    for i in 0..=s.steps {
                        if i % stride == 0 {
                            walk.sample(ctx, &mut res);
                            taps += 1;
                        }
                        if i < s.steps {
                            walk.advance::<KIND>(p);
                        }
                    }
                    let k = set(1.0 / taps as f64);
                    res = res.map(|v| _mm256_mul_pd(v, k));
                }
                Output::Warped | Output::DisplacementMap => {
                    for _ in 0..s.steps {
                        walk.advance::<KIND>(p);
                    }
                    if s.output == Output::Warped {
                        walk.sample(ctx, &mut res);
                    } else {
                        let rch = reach(s.step_size, s.steps);
                        let k = set(if rch > 1e-6 { 0.5 / rch } else { 0.0 });
                        for i in 0..GROUPS {
                            let far = |v, o| {
                                let d = _mm256_mul_pd(_mm256_sub_pd(v, o), k);
                                unit(_mm256_add_pd(half, d))
                            };
                            let (r, g) = (far(walk.x[i], start[i]), far(walk.y[i], set(ly)));
                            let four = pixels(r, g, half, set(1.0));
                            res[4 * i..4 * i + 4].copy_from_slice(&four);
                        }
                    }
                }
            }
            if walk.doubtful() {
                for (x, cell) in (block * LANES..).zip(cells) {
                    *cell = ctx.render_pixel(x, y);
                }
                continue;
            }
            for ((cell, orig), res) in cells.iter_mut().zip(orig).zip(res) {
                let v = mix(load(orig), res, set(s.amount));
                // `encode`: colour over alpha, zero without alpha.
                let a = _mm256_permute4x64_pd::<0xff>(v);
                let some = _mm256_cmp_pd::<_CMP_GT_OQ>(a, _mm256_setzero_pd());
                let c = _mm256_and_pd(_mm256_div_pd(v, a), some);
                let c = _mm256_cvtpd_ps(_mm256_blend_pd::<8>(c, a));
                // SAFETY: four values.
                unsafe { _mm_storeu_ps(cell.as_mut_ptr(), c) };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests: the original's test/test_math.cpp, ported, plus
// render-level checks. Section numbers match the
// original file's.

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /* The original's deterministic hash (SaMath.h's
    sa_rand2, Wang hash), so the sampled points are the
    same family the C++ tests used. */
    fn hash_u32(mut x: u32) -> u32 {
        x = (x ^ 61) ^ (x >> 16);
        x = x.wrapping_add(x << 3);
        x = x ^ (x >> 4);
        x = x.wrapping_mul(0x27d4eb2d);
        x = x ^ (x >> 15);
        x
    }

    fn rand2(x: i32, y: i32) -> f64 {
        (hash_u32((x as u32).wrapping_mul(0x9e3779b9) ^ hash_u32(y as u32)) >> 8) as f64
            * (1.0 / 16777216.0)
    }

    /* A spread of parameter sets, covering every
    attractor and the extremes of A..D, so nothing below
    is a statement about one lucky set of constants (the
    original test's make_params). */
    fn make_params(k: i32) -> FlowParams {
        let kind = Kind::from_popup(1 + (k % 4));
        let rotate = rand2(k, 9) * std::f64::consts::TAU;
        let (rot_sn, rot_cs) = ae_detmath::sin_cos(rotate);
        FlowParams {
            kind,
            a: (rand2(k, 1) * 2.0 - 1.0) * ABCD_MAX,
            b: (rand2(k, 2) * 2.0 - 1.0) * ABCD_MAX,
            c: (rand2(k, 3) * 2.0 - 1.0) * ABCD_MAX,
            d: (rand2(k, 4) * 2.0 - 1.0) * ABCD_MAX,
            cx: (rand2(k, 5) - 0.5) * 2000.0,
            cy: (rand2(k, 6) - 0.5) * 2000.0,
            inv_scale: 1.0 / (SCALE_MIN + rand2(k, 7) * (SCALE_MAX - SCALE_MIN)),
            rot_cs,
            rot_sn,
            step: rand2(k, 8) * STEP_MAX,
        }
    }

    /* -- 1. the velocity is a unit velocity ---------- */

    /* The SIMD rows against the per-pixel code, for every
    attractor, output and source kind. */
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_rows_have_the_bits_of_the_scalar_rows() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut compared = 0;
        for k in 0..320 {
            let p = make_params(k);
            // Widths around the vector length, all alphas or none.
            let (w, h) = (1 + (k % 23) as usize, 1 + (k % 5) as usize);
            let pixel = |i: usize| {
                let v = |c: i32| (rand2(i as i32, 100 + 7 * k + c) * 3.0 - 1.0) as f32;
                [v(0), v(1), v(2), if k % 3 == 0 { 1.0 } else { v(3) }]
            };
            let img = Image::new(w, h, (0..w * h).map(pixel).collect());
            let s = Settings {
                kind: p.kind,
                a: p.a,
                b: if k % 8 < 4 { p.a } else { p.b },
                c: p.c,
                d: if k % 16 < 8 { -p.a } else { p.d },
                center: (k % 7 != 0).then_some((p.cx * 0.01, p.cy * 0.01)),
                scale: 4.0 + rand2(k, 50) * 300.0,
                rotate: if k % 5 == 0 { 0.0 } else { rand2(k, 51) * 6.0 },
                steps: (rand2(k, 52) * 60.0) as i32,
                step_size: rand2(k, 53) * 4.0,
                modulate: Modulate::from_popup(1 + k / 16 % 5),
                modulation: rand2(k, 54),
                output: Output::from_popup(1 + k / 4 % 4),
                amount: 1.0 - rand2(k, 55),
            }
            .sanitized();
            let (cx, cy) = s.center.unwrap_or((w as f64 * 0.5, h as f64 * 0.5));
            let ctx = Frame {
                p: FlowParams::from_settings(&s, cx, cy),
                s,
                src: Source::new(&img, 1),
                input_origin: (k % 3 - 1, 0),
                output_origin: (-2, k % 4 - 1),
                width: w + 5,
            };
            assert!(ctx.tame(h + 3));
            for y in 0..h + 3 {
                let mut a = vec![[0.0f32; 4]; ctx.width];
                let mut b = a.clone();
                ctx.render_row(y, &mut a);
                // SAFETY: AVX2 is present, the frame is tame.
                unsafe { avx2::render_row(&ctx, y, &mut b) };
                for (a, b) in a.iter().zip(&b) {
                    assert_eq!(
                        a.map(f32::to_bits),
                        b.map(f32::to_bits),
                        "case {k}, row {y}"
                    );
                    compared += 1;
                }
            }
        }
        assert!(compared > 10_000);
    }

    #[test]
    fn the_field_is_bounded() {
        /* |v| <= 1 is not a nicety, it IS the margin.
        Checked over the whole parameter space and well
        outside any frame, because AE hands out buffers
        whose layer origin can be a long way from zero. */
        let mut worst = 0.0f64;
        for k in 0..400 {
            let p = make_params(k);
            for i in 0..200 {
                let lx = (rand2(k * 200 + i, 11) - 0.5) * 40000.0;
                let ly = (rand2(k * 200 + i, 12) - 0.5) * 40000.0;
                let (vx, vy) = field(&p, lx, ly);
                let g = (vx * vx + vy * vy).sqrt();
                assert!(g <= 1.0 + 1e-5, "|v| <= 1");
                assert!(vx.abs() <= 1.0 + 1e-5, "|vx| <= 1");
                assert!(vy.abs() <= 1.0 + 1e-5, "|vy| <= 1");
                assert!(vx.is_finite() && vy.is_finite(), "velocity is finite");
                if g > worst {
                    worst = g;
                }
            }
        }
        assert!(
            worst > 0.99,
            "and the field does reach full speed somewhere"
        );

        /* Rotation must not change the speed. If it did,
        Rotate would be a hidden second Step Size and the
        reach would be wrong by whatever angle the user
        happened to pick. */
        for k in 0..200 {
            let mut p = make_params(k);
            let mut q = p;
            let lx = (rand2(k, 21) - 0.5) * 4000.0;
            let ly = (rand2(k, 22) - 0.5) * 4000.0;
            let (sn0, cs0) = ae_detmath::sin_cos(0.0);
            p.rot_sn = sn0;
            p.rot_cs = cs0;
            let rot = rand2(k, 23) * std::f64::consts::TAU;
            let (sn1, cs1) = ae_detmath::sin_cos(rot);
            q.rot_sn = sn1;
            q.rot_cs = cs1;
            let (ax, ay) = field(&p, lx, ly);
            let (bx, by) = field(&q, lx, ly);
            assert!(
                near((bx * bx + by * by).sqrt(), (ax * ax + ay * ay).sqrt(), 1e-5),
                "rotation preserves speed"
            );
        }
    }

    /* -- 2. the four attractors are four attractors -- */
    #[test]
    fn the_attractors_differ() {
        /* A popup whose entries all look the same is
        decoration. Each pair has to disagree somewhere in
        the frame. */
        for i in 1..=4 {
            for j in (i + 1)..=4 {
                let mut diff = 0.0f64;
                for s in 0..500 {
                    let mut p = FlowParams::from_settings(&Settings::default(), 0.0, 0.0);
                    p.kind = Kind::from_popup(i);
                    let mut q = p;
                    q.kind = Kind::from_popup(j);
                    let lx = (rand2(s, 31) - 0.5) * 2000.0;
                    let ly = (rand2(s, 32) - 0.5) * 2000.0;
                    let (ax, ay) = field(&p, lx, ly);
                    let (bx, by) = field(&q, lx, ly);
                    diff += (ax - bx).abs() + (ay - by).abs();
                }
                assert!(diff > 50.0, "two attractors give two different fields");
            }
        }
    }

    /* -- 3. the walk stays inside the reach ---------- */
    #[test]
    fn the_walk_stays_inside_the_reach() {
        /* THE test. Chebyshev, not Euclidean: the halo AE
        hands back is a rectangle grown so many pixels a
        side, so the bound is per axis. */
        let mut worst_ratio = 0.0f64;
        for k in 0..300 {
            let p = make_params(k);
            for s in 0..60 {
                let steps = 1 + (rand2(k * 60 + s, 41) * (STEPS_MAX - 1) as f64) as i32;
                let g = rand2(k * 60 + s, 42);
                let x0 = (rand2(k * 60 + s, 43) - 0.5) * 8000.0;
                let y0 = (rand2(k * 60 + s, 44) - 0.5) * 8000.0;
                let (ex, ey) = trace(&p, x0, y0, g, steps);
                let rch = reach(p.step, steps);
                let cheb = (ex - x0).abs().max((ey - y0).abs());
                assert!(ex.is_finite() && ey.is_finite(), "the walk stays finite");
                assert!(cheb <= rch + 1e-3, "displacement within the reach");
                if rch > 1.0 && cheb / rch > worst_ratio {
                    worst_ratio = cheb / rch;
                }
            }
        }
        assert!(
            worst_ratio <= 1.0 + 1e-4,
            "nothing exceeded the bound ({worst_ratio})"
        );
        /* And the bound is not slack to the point of
        uselessness: a field running flat out along one
        axis has to be able to spend most of it, or the
        effect would be asking AE for a halo it never
        uses. */
        assert!(
            worst_ratio > 0.5,
            "and the bound is not wildly generous ({worst_ratio})"
        );

        /* Zero steps is a true identity, and zero step
        size likewise. */
        for k in 0..100 {
            let mut p = make_params(k);
            let (ex, ey) = trace(&p, 12.5, -7.25, 1.0, 0);
            assert!(ex == 12.5 && ey == -7.25, "zero steps moves nothing");
            assert_eq!(reach(p.step, 0), 0.0, "and asks for no halo");
            p.step = 0.0;
            let (ex, ey) = trace(&p, 12.5, -7.25, 1.0, 50);
            assert!(ex == 12.5 && ey == -7.25, "zero step size moves nothing");
        }
    }

    /* -- 4. the field is a function of LAYER position  */
    #[test]
    fn anchored_to_layer_coordinates() {
        /* Which is what makes a tile and the whole frame
        agree. There is no buffer index anywhere in the
        field, so this is really a check that none creeps
        in later. */
        for k in 0..200 {
            let p = make_params(k);
            let lx = (rand2(k, 51) - 0.5) * 3000.0;
            let ly = (rand2(k, 52) - 0.5) * 3000.0;
            let (ax, ay) = trace(&p, lx, ly, 0.7, 40);
            let (bx, by) = trace(&p, lx, ly, 0.7, 40);
            assert!(
                ax == bx && ay == by,
                "the same point walks the same way twice"
            );
            /* Stepping 40 in one go == 25 then 15 from
            where that left off. */
            let (mx, my) = trace(&p, lx, ly, 0.7, 25);
            let (cx2, cy2) = trace(&p, mx, my, 0.7, 15);
            assert!(
                near(cx2, ax, 1e-3),
                "the walk resumes exactly where it stopped (x)"
            );
            assert!(
                near(cy2, ay, 1e-3),
                "the walk resumes exactly where it stopped (y)"
            );
        }
    }

    /* -- 5. the field is continuous ------------------ */
    #[test]
    fn neighbours_stay_neighbours() {
        /* The property an iterated chaotic map does not
        have, and the reason this warps the picture
        instead of shredding it: two neighbouring pixels
        must end up near each other. */
        let mut worst = 0.0f64;
        for k in 0..200 {
            let mut p = make_params(k);
            p.step = STEP_DEFAULT;
            let lx = (rand2(k, 61) - 0.5) * 3000.0;
            let ly = (rand2(k, 62) - 0.5) * 3000.0;
            let (ax, ay) = trace(&p, lx, ly, 1.0, STEPS_DEFAULT);
            let (bx, by) = trace(&p, lx + 1.0, ly, 1.0, STEPS_DEFAULT);
            let sep = ((bx - ax) * (bx - ax) + (by - ay) * (by - ay)).sqrt();
            assert!(sep < 60.0, "a pixel and its neighbour land near each other");
            if sep > worst {
                worst = sep;
            }
        }
        let _ = worst;
    }

    /* -- 6. the picture's say ------------------------ */
    #[test]
    fn modulation_gain_is_bounded_and_honest() {
        let modes = [
            Modulate::None,
            Modulate::Brightness,
            Modulate::Darkness,
            Modulate::Saturation,
            Modulate::Alpha,
        ];
        for m in modes {
            for i in 0..500 {
                let px = [rand2(i, 71), rand2(i, 72), rand2(i, 73), rand2(i, 74)];
                let amt = rand2(i, 75);
                let g = gain(px, m, amt);
                /* The reach is steps*step*gain. A gain
                above one would make every margin this
                effect reports a lie. */
                assert!((0.0..=1.0).contains(&g), "gain in 0..1");
                assert!(g.is_finite(), "gain is finite");
                /* Amount zero must be exactly no
                modulation, not nearly. */
                assert_eq!(gain(px, m, 0.0), 1.0, "amount zero is a true off");
            }
        }
        /* None is a true zero cost: it ignores Amount
        entirely. */
        for i in 0..100 {
            let px = [rand2(i, 81), rand2(i, 82), rand2(i, 83), rand2(i, 84)];
            assert_eq!(gain(px, Modulate::None, 1.0), 1.0, "None is flat one");
        }
        /* Each source picks out its own thing. */
        let white = [1.0, 1.0, 1.0, 1.0];
        let black = [0.0, 0.0, 0.0, 1.0];
        let red = [1.0, 0.0, 0.0, 1.0];
        let clear = [0.5, 0.5, 0.5, 0.0];
        assert!(
            gain(white, Modulate::Brightness, 1.0) > 0.99,
            "luma finds white"
        );
        assert!(
            gain(black, Modulate::Brightness, 1.0) < 0.01,
            "luma ignores black"
        );
        assert!(
            gain(black, Modulate::Darkness, 1.0) > 0.99,
            "inverted finds black"
        );
        assert!(
            gain(red, Modulate::Saturation, 1.0) > 0.99,
            "saturation finds red"
        );
        assert!(
            gain(white, Modulate::Saturation, 1.0) < 0.01,
            "and not white"
        );
        assert!(
            gain(clear, Modulate::Alpha, 1.0) < 0.01,
            "alpha finds the hole"
        );
        /* Un-premultiplied colour can sit above 1 at
        32 bpc. It must clamp rather than run the gain
        past one and break the margin. */
        let hdr = [8.0, 8.0, 8.0, 4.0];
        for m in modes {
            assert!(
                gain(hdr, m, 1.0) <= 1.0,
                "HDR pixel cannot exceed the bound"
            );
        }
    }

    /* -- 7. the generated outputs -------------------- */
    #[test]
    fn field_and_displacement_views_are_sane() {
        for i in 0..2000 {
            let a = rand2(i, 91) * std::f64::consts::TAU;
            let r = rand2(i, 92);
            let (sn, cs) = ae_detmath::sin_cos(a);
            let vx = cs * r;
            let vy = sn * r;
            let rgb = field_color(vx, vy);
            for c in rgb {
                assert!((0.0..=1.0).contains(&c), "field colour in 0..1");
            }
        }
        /* A dead field is mid grey with no speed, not
        black. */
        let rgb = field_color(0.0, 0.0);
        assert!(near(rgb[0], 0.5, 1e-6), "still field is neutral in x");
        assert!(near(rgb[1], 0.5, 1e-6), "still field is neutral in y");
        assert!(near(rgb[2], 0.0, 1e-6), "and reads zero speed");

        for i in 0..2000 {
            let rch = 1.0 + rand2(i, 101) * 400.0;
            let dx = (rand2(i, 102) * 2.0 - 1.0) * rch;
            let dy = (rand2(i, 103) * 2.0 - 1.0) * rch;
            let rgb = disp_color(dx, dy, rch);
            for c in rgb {
                assert!((0.0..=1.0).contains(&c), "displacement colour in 0..1");
            }
        }
        /* Nothing displaced is exactly neutral, so a
        zero-Steps displacement map moves nothing
        downstream either. */
        let rgb = disp_color(0.0, 0.0, 100.0);
        assert!(near(rgb[0], 0.5, 1e-6), "no displacement is neutral in x");
        assert!(near(rgb[1], 0.5, 1e-6), "no displacement is neutral in y");
        let rgb = disp_color(5.0, -5.0, 0.0);
        assert!(
            near(rgb[0], 0.5, 1e-6),
            "a zero reach cannot divide by zero"
        );
        assert!(near(rgb[1], 0.5, 1e-6), "nor in y");
    }

    /* -- 8. streak tapping --------------------------- */
    #[test]
    fn streak_taps_cover_the_path() {
        /* Long walks tap the path instead of sampling
        every step. The taps still have to cover the path
        end to end, or a smear would fade out partway
        along and look like a bug in the integrator. */
        for steps in 1..=STEPS_MAX {
            let stride = streak_stride(steps);
            assert!(stride >= 1, "stride is at least one");
            let mut taps = 0;
            let mut last = 0;
            let mut i = 0;
            while i <= steps {
                taps += 1;
                last = i;
                i += stride;
            }
            assert!(taps >= 2, "at least the two ends");
            assert!(taps <= STREAK_TAPS + 2, "and not more than the cap");
            assert!(
                steps - last < stride,
                "the last tap is within a stride of the end"
            );
            if steps <= STREAK_TAPS {
                assert_eq!(stride, 1, "short walks tap every step");
            }
        }
    }

    /* -- 9. degenerate input ------------------------- */
    #[test]
    fn degenerate_parameters_stay_finite() {
        /* Everything a user can actually set from the UI,
        at its extremes, has to produce a finite result —
        a NaN here becomes a black pixel in the render and
        a support email. */
        for kind in 1..=4 {
            let abcd = [-ABCD_MAX, 0.0, ABCD_MAX];
            for v in abcd {
                let scales = [SCALE_MIN, SCALE_MAX];
                for sc in scales {
                    let rotate = std::f64::consts::PI;
                    let (rot_sn, rot_cs) = ae_detmath::sin_cos(rotate);
                    let p = FlowParams {
                        kind: Kind::from_popup(kind),
                        a: v,
                        b: v,
                        c: v,
                        d: v,
                        cx: 0.0,
                        cy: 0.0,
                        inv_scale: 1.0 / sc,
                        rot_cs,
                        rot_sn,
                        step: STEP_MAX,
                    };
                    let (ex, ey) = trace(&p, 1e6, -1e6, 1.0, STEPS_MAX);
                    assert!(
                        ex.is_finite() && ey.is_finite(),
                        "extreme walk stays finite"
                    );
                    let rch = reach(p.step, STEPS_MAX);
                    assert!((ex - 1e6).abs() <= rch + 0.1, "and inside the reach in x");
                    assert!((ey + 1e6).abs() <= rch + 0.1, "and inside the reach in y");
                }
            }
        }
        /* Steps past the cap must clamp rather than run
        away, since the reach clamps too and the two have
        to agree. */
        let p = FlowParams::from_settings(&Settings::default(), 0.0, 0.0);
        let (a1, b1) = trace(&p, 0.0, 0.0, 1.0, STEPS_MAX);
        let (a2, b2) = trace(&p, 0.0, 0.0, 1.0, STEPS_MAX * 10);
        assert!(
            a1 == a2 && b1 == b2,
            "steps clamp the same way the reach does"
        );
        assert_eq!(
            reach(p.step, STEPS_MAX * 10),
            reach(p.step, STEPS_MAX),
            "reach clamps too"
        );
    }

    /* -- the margin ---------------------------------- */
    #[test]
    fn margin_is_the_reach_for_warps_and_zero_for_maps() {
        let d = Settings::default();
        /* 24 steps x 2 px = 48, ceil + 1. */
        assert_eq!(d.checkout_margin(), 49);
        let maps = Settings {
            output: Output::FlowField,
            ..d
        };
        assert_eq!(maps.checkout_margin(), 0);
        let maps = Settings {
            output: Output::DisplacementMap,
            ..d
        };
        assert_eq!(maps.checkout_margin(), 0);
        let streaks = Settings {
            output: Output::Streaks,
            ..d
        };
        assert_eq!(streaks.checkout_margin(), 49);
        /* The cap bites only past anything the UI offers. */
        let huge = Settings {
            steps: STEPS_MAX,
            step_size: STEP_MAX,
            ..d
        };
        assert_eq!(huge.checkout_margin(), 3201);
    }

    // -----------------------------------------------------------------
    // Render level

    /// A small image with an alpha variety (premultiplied-
    /// legal: alpha 0 only where rgb is 0).
    fn test_image() -> Image {
        let px = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0],
            [0.25, 0.5, 0.75, 0.25],
            [2.0, 1.0, 0.5, 0.5],
            [0.1, 0.2, 0.3, 1.0],
        ];
        Image::new(3, 2, px)
    }

    /// A busier picture: a smooth gradient with a hard
    /// disc, opaque.
    fn gradient_image(w: usize, h: usize) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w as f32;
                let v = y as f32 / h as f32;
                let disc =
                    if (x as i32 - w as i32 / 3).pow(2) + (y as i32 - h as i32 / 2).pow(2) < 100 {
                        1.0
                    } else {
                        0.0
                    };
                px.push([u, v, disc, 1.0]);
            }
        }
        Image::new(w, h, px)
    }

    #[test]
    fn amount_zero_is_a_verbatim_copy() {
        let img = test_image();
        for output in [
            Output::Warped,
            Output::Streaks,
            Output::FlowField,
            Output::DisplacementMap,
        ] {
            let s = Settings {
                amount: 0.0,
                output,
                ..Settings::default()
            };
            assert_eq!(render(s, &img).pixels, img.pixels, "output {output:?}");
        }
    }

    #[test]
    fn zero_step_size_is_the_identity_for_warps() {
        let img = gradient_image(24, 16);
        let s = Settings {
            step_size: 0.0,
            ..Settings::default()
        };
        assert_eq!(render(s, &img).pixels, img.pixels, "warped");
        /* Streaks averages taps of the same pixel; the
        mean of identical values can differ by an ulp, so
        compare loosely. */
        let s = Settings {
            step_size: 0.0,
            output: Output::Streaks,
            ..Settings::default()
        };
        let out = render(s, &img);
        for (o, i) in out.pixels.iter().zip(&img.pixels) {
            for ch in 0..4 {
                assert!(near(o[ch] as f64, i[ch] as f64, 1e-6), "streaks identity");
            }
        }
    }

    #[test]
    fn field_output_is_opaque_and_displacement_neutral_at_rest() {
        let img = gradient_image(24, 16);
        let s = Settings {
            output: Output::FlowField,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert!(
            out.pixels.iter().all(|p| p[3] == 1.0),
            "a map has no holes in it"
        );
        /* No walk, no displacement: the map is exactly
        neutral everywhere. */
        let s = Settings {
            output: Output::DisplacementMap,
            step_size: 0.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert!(
            out.pixels.iter().all(|p| *p == [0.5, 0.5, 0.5, 1.0]),
            "zero displacement is mid grey"
        );
    }

    #[test]
    fn warped_actually_moves_the_picture() {
        let img = gradient_image(48, 32);
        let out = render(Settings::default(), &img);
        assert_ne!(out.pixels, img.pixels, "the default settings warp");
        let streaks = render(
            Settings {
                output: Output::Streaks,
                ..Settings::default()
            },
            &img,
        );
        assert_ne!(streaks.pixels, out.pixels, "streaks is not the warp");
    }

    #[test]
    fn region_matches_the_full_frame() {
        /* The tile contract: a partial render with the
        correspondingly grown input equals the crop of the
        full render, bit for bit. */
        let img = gradient_image(64, 48);
        let s = Settings::default();
        let full = render(s, &img);
        /* A 20x16 tile at layer (10, 8), reading the whole
        frame as its (generously grown) checkout. */
        let tile = render_rect(s, &img, (0, 0), (10, 8), 20, 16);
        for y in 0..16 {
            for x in 0..20 {
                assert_eq!(
                    tile.pixels[y * 20 + x],
                    full.pixels[(8 + y) * 64 + (10 + x)],
                    "tile pixel ({x}, {y})"
                );
            }
        }
        /* The same picture handed over as a checkout
        cropped away from the layer origin: layer
        anchoring must not move. Small steps keep every
        walk inside the cropped checkout (reach 8 x 0.5 =
        4 px). */
        let s2 = Settings {
            steps: 8,
            step_size: 0.5,
            /* Explicit: with no centre the field anchors to
            the centre of whatever input it is handed, which
            is the frame's centre only for a full-frame
            input — the plug-in always supplies the point. */
            center: Some((48.0, 36.0)),
            ..Settings::default()
        };
        let big = gradient_image(96, 72);
        let full2 = render(s2, &big);
        /* The checkout: layer rect (8, 8)..(88, 72) of
        the big frame, an 80x64 buffer whose top-left sits
        at layer (8, 8). The output rect (16, 16)..(80, 64)
        is inside it with 8 px to spare on every side —
        more than the 4 px reach. */
        let mut crop_px = Vec::with_capacity(80 * 64);
        for y in 0..64 {
            for x in 0..80 {
                crop_px.push(big.pixels[(y + 8) * 96 + (x + 8)]);
            }
        }
        let crop = Image::new(80, 64, crop_px);
        let tile2 = render_rect(s2, &crop, (8, 8), (16, 16), 64, 48);
        for y in 0..48 {
            for x in 0..64 {
                assert_eq!(
                    tile2.pixels[y * 64 + x],
                    full2.pixels[(16 + y) * 96 + (16 + x)],
                    "shifted tile pixel ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn worker_count_does_not_change_the_picture() {
        let img = gradient_image(48, 32);
        let s = Settings::default();
        assert_eq!(
            render_with_workers(s, &img, 1).pixels,
            render_with_workers(s, &img, 4).pixels
        );
    }

    #[test]
    fn hdr_and_nan_inputs_stay_finite() {
        let mut px = vec![[0.5f32, 0.25, 0.75, 1.0]; 64];
        px[0] = [f32::NAN, 0.0, 0.0, 1.0];
        px[1] = [1e30, 1e30, 1e30, 1.0];
        px[2] = [0.0, 0.0, 0.0, 0.0];
        let img = Image::new(8, 8, px);
        for output in [
            Output::Warped,
            Output::Streaks,
            Output::FlowField,
            Output::DisplacementMap,
        ] {
            let out = render(
                Settings {
                    output,
                    modulate: Modulate::Saturation,
                    ..Settings::default()
                },
                &img,
            );
            assert!(
                out.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())),
                "output {output:?} stays finite"
            );
        }
    }
    #[test]
    fn zero_steps_leave_the_picture_and_wide_coefficients_stay_finite() {
        let img = gradient_image(48, 32);
        for output in [Output::Warped, Output::Streaks] {
            let s = Settings {
                steps: 0,
                output,
                ..Settings::default()
            };
            assert_eq!(s.checkout_margin(), 1);
            let out = render(s, &img);
            for (a, b) in out.pixels.iter().zip(img.pixels.iter()) {
                for ch in 0..4 {
                    assert!(
                        (a[ch] - b[ch]).abs() < 1e-5,
                        "steps 0 must not move the picture"
                    );
                }
            }
        }
        let wide = Settings {
            a: ABCD_MAX,
            b: -ABCD_MAX,
            c: ABCD_MAX,
            d: -ABCD_MAX,
            scale: SCALE_MAX,
            ..Settings::default()
        };
        assert!(render(wide, &img)
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }
}
