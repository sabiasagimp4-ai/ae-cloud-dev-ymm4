//! Sa_repeat: the layer drawn `Copies` times, each copy
//! compounding an Offset / Rotation / Scale about an Anchor,
//! with opacity ramping from Start to End across the stack.
//! A faithful Rust port of the author's own `Sa_repeat`
//! (After Effects C++, `Sabia_effects` pack; core in
//! `Sa_repeatMath.h`, render loop and rect logic in
//! `Sa_repeat.cpp`).
//!
//! The model is one base affine
//!
//! ```text
//! M(p) = L * (p - anchor) + anchor + offset,   L = Rotation * Scale
//! ```
//!
//! Copy 0 is the untouched original; copy k is M^k. There
//! is no nice closed form for L^k once the scale is
//! non-uniform, so the powers (and their inverses) are
//! accumulated once per frame — at most 256 2x3 multiplies
//! against a per-pixel gather. The renderer is a gather,
//! not a forward stamp: every OUTPUT pixel walks the copy
//! stack front-to-back, inverse-transforms itself into
//! source space and composites with the premultiplied
//! "under" operator, so an opaque pixel stops after one
//! or two samples instead of all 256. Copies whose
//! transform has collapsed (|det| < 1e-6 — Scale 0, or a
//! deep shrink stack) are dropped by the build: inverting
//! them would amplify rounding error hundreds of pixels
//! (the original's test [2] measures ~9e-5/s px of
//! round-trip error at uniform scale s, so the threshold
//! keeps drawn copies under a quarter pixel of error).
//!
//! Bounds: the effect paints only inside the rect AE asks
//! for; what PreRender expands is the INPUT request — the
//! output request pulled back through every inverse
//! transform, grown per side by the union's reach, capped
//! at 4000 px per side plus one pixel of bilinear slack
//! (see [`Settings::checkout_margins`]). That asymmetry is
//! why this track carries the kit's per-side checkout
//! (`pre_render_with_edge_margins`): a +60 px offset stack
//! reads 240 px further LEFT and nothing further right.
//!
//! Coordinates are AE layer space, y DOWN; with y down the
//! standard rotation matrix turns clockwise on screen,
//! which is the sense of AE's own Rotation property, so
//! the angle passes through without a sign flip.
//!
//! Precision: the original computes in f32. This port
//! runs in f64; the rotation's sin/cos route through
//! `ae_detmath`, so the native preview and the Windows
//! .aex agree bit for bit. Against the f32 original the
//! difference is confined to sample positions a few
//! 1e-5 px apart, measured by the reference cross-check
//! in the track README.

pub use ae_plugin_kit::geometry::{EdgeMargins, Rect, Region};
use ae_plugin_kit::host_pixels;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::simd::with_avx2;

/// Copies valid range (SA_REPEAT_COPIES_MIN / MAX). The
/// AE slider travels only to 64; the field accepts the
/// full range.
pub const COPIES_MIN: i32 = 1;
/// See [`COPIES_MIN`].
pub const COPIES_MAX: i32 = 256;
/// Offset valid range in px (SA_OFFSET_MIN / MAX); the
/// slider travels ±500.
pub const OFFSET_MIN: f64 = -30000.0;
/// See [`OFFSET_MIN`].
pub const OFFSET_MAX: f64 = 30000.0;
/// Scale valid range in percent (SA_SCALE_MIN / MAX);
/// the slider travels 0..200.
pub const SCALE_MIN: f64 = 0.0;
/// See [`SCALE_MIN`].
pub const SCALE_MAX: f64 = 1000.0;
/// Hard cap on how far the input request may widen, per
/// side, in buffer pixels (SA_MAX_MARGIN). A small Scale
/// with many copies makes the inverse-transformed bound
/// grow without limit; asking AE for a rect that large
/// wastes memory and can overflow the host rect.
pub const MAX_MARGIN: i32 = 4000;
/// Smallest |determinant| whose inverse is still worth
/// using (SA_AFF2_MIN_DET): s^2 at s = 1e-3, comfortably
/// inside the quarter-pixel round-trip bound, and a copy
/// scaled below one part in a thousand is under two
/// pixels across on a 1920 px layer — nothing visible is
/// lost by dropping it.
pub const MIN_DET: f64 = 1.0e-6;
/// Finiteness bound of the original's `sa_aff2_finite`:
/// every affine component must lie strictly inside it.
pub const FINITE_LIM: f64 = 1.0e30;
/// Accumulated coverage past which further-back copies
/// cannot change the result by more than ~1/1000 — below
/// an 8 bpc quantisation step (SA_OPAQUE_EPS).
pub const OPAQUE_EPS: f64 = 0.999;

/// Which end of the stack is in front (the Stacking
/// popup). The order is the popup's order and is
/// persisted in saved projects: append only, never
/// reorder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stacking {
    /// Copy 0 (the original) is front-most; the copies
    /// trail behind it.
    Behind,
    /// The last copy is front-most; copy 0 is at the back.
    InFront,
}

impl Stacking {
    pub const LABELS: [&str; 2] = ["Copies Behind", "Copies In Front"];
    pub const DEFAULT: Stacking = Stacking::Behind;

    /// Popup values are 1-based, as in the original's enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Stacking::InFront,
            _ => Stacking::Behind,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            Stacking::Behind => 1,
            Stacking::InFront => 2,
        }
    }
}

/// How a copy's source pixel is fetched (the Sampling
/// popup). Persisted order, as above.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    Nearest,
    Bilinear,
}

impl Sampling {
    pub const LABELS: [&str; 2] = ["Nearest", "Bilinear"];
    pub const DEFAULT: Sampling = Sampling::Bilinear;

    /// Popup values are 1-based, as in the original's enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            1 => Sampling::Nearest,
            _ => Sampling::Bilinear,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            Sampling::Nearest => 1,
            Sampling::Bilinear => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Copies including the original (clamped to
    /// 1..=256 by the stack build).
    pub copies: i32,
    /// Per-copy translation in BUFFER px (downsample-
    /// scaled by the host conversions, as the original's
    /// `sa_read_params` does).
    pub off_x: f64,
    /// See [`Settings::off_x`].
    pub off_y: f64,
    /// Per-copy rotation in radians, y-down positive.
    pub rot: f64,
    /// Per-copy scale as a fraction (1.0 == 100%).
    pub scale: f64,
    /// Pivot for rotation/scale in layer coordinates —
    /// already in the current buffer's coordinates (point
    /// parameters arrive that way; they are NOT
    /// downsample-scaled). `Settings::default` carries
    /// (0, 0) as a placeholder: the AE default is the
    /// layer centre, which only the host knows; the
    /// preview substitutes the image centre.
    pub anchor_x: f64,
    /// See [`Settings::anchor_x`].
    pub anchor_y: f64,
    /// Opacity of copy 0, 0..1.
    pub op_start: f64,
    /// Opacity of the last copy, 0..1.
    pub op_end: f64,
    /// Stacking order.
    pub order: Stacking,
    /// Sampling mode.
    pub sampling: Sampling,
}

impl Default for Settings {
    /// The original's parameter defaults (Anchor is the
    /// placeholder discussed on the field: AE's real
    /// default is 50% / 50% of the layer).
    fn default() -> Self {
        Self {
            copies: 5,
            off_x: 60.0,
            off_y: 0.0,
            rot: 0.0,
            scale: 1.0,
            anchor_x: 0.0,
            anchor_y: 0.0,
            op_start: 1.0,
            op_end: 1.0,
            order: Stacking::DEFAULT,
            sampling: Sampling::DEFAULT,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall
    /// back to the defaults. Copies clamp to the valid
    /// range (the build clamps again, as the original's
    /// `sa_repeat_clamp_copies` does). The opacities are
    /// deliberately NOT clamped here: the original reads
    /// them raw and clamps the lerped per-copy result in
    /// the build (`sa_clamp01` around the lerp), which is
    /// where this port clamps too.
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
            copies: self.copies.clamp(COPIES_MIN, COPIES_MAX),
            off_x: keep(self.off_x, OFFSET_MIN, OFFSET_MAX, d.off_x),
            off_y: keep(self.off_y, OFFSET_MIN, OFFSET_MAX, d.off_y),
            rot: if self.rot.is_finite() {
                self.rot
            } else {
                d.rot
            },
            scale: keep(self.scale, SCALE_MIN / 100.0, SCALE_MAX / 100.0, d.scale),
            anchor_x: if self.anchor_x.is_finite() {
                self.anchor_x
            } else {
                d.anchor_x
            },
            anchor_y: if self.anchor_y.is_finite() {
                self.anchor_y
            } else {
                d.anchor_y
            },
            op_start: if self.op_start.is_finite() {
                self.op_start
            } else {
                d.op_start
            },
            op_end: if self.op_end.is_finite() {
                self.op_end
            } else {
                d.op_end
            },
            order: self.order,
            sampling: self.sampling,
        }
    }

    /// Input checkout expansion in BUFFER px, per side:
    /// the original PreRender's `sa_expand_rect` applied
    /// to the inverse-transform bounds of the output
    /// request. Each side grows by how far the pulled-back
    /// request reaches past it, capped at [`MAX_MARGIN`],
    /// plus 1 px on every side for the extra tap a
    /// bilinear fetch reaches for. A non-finite bound
    /// (possible once the transform stack degenerates)
    /// grows by the cap, as in the original, rather than
    /// being cast anywhere.
    ///
    /// Computed from the same sanitized parameters and
    /// the same built stack the render pass uses, so the
    /// halo asked of the host and the reach of the gather
    /// cannot disagree.
    pub fn checkout_margins(&self, output: Rect) -> EdgeMargins {
        let s = self.sanitized();
        let stack = build_stack(&s);
        let b = bounds(
            &stack.inv,
            output.left as f64,
            output.top as f64,
            output.right as f64,
            output.bottom as f64,
        );
        let cap = MAX_MARGIN as f64;
        let side = |grow: f64| -> i32 {
            let g = if grow.is_nan() {
                cap
            } else {
                grow.clamp(0.0, cap)
            };
            g.ceil() as i32 + 1
        };
        EdgeMargins {
            left: side(output.left as f64 - b[0]),
            top: side(output.top as f64 - b[1]),
            right: side(b[2] - output.right as f64),
            bottom: side(b[3] - output.bottom as f64),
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

// ---------------------------------------------------------------------------
// The affine stack (Sa_repeatMath.h)

/// Affine 2x3: `x' = a*x + b*y + e`, `y' = c*x + d*y + f`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aff2 {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Aff2 {
    pub fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        }
    }

    /// Composition: `self ∘ n` — apply `n` first, then
    /// `self`.
    pub fn mul(self, n: Aff2) -> Aff2 {
        Aff2 {
            a: self.a * n.a + self.b * n.c,
            b: self.a * n.b + self.b * n.d,
            c: self.c * n.a + self.d * n.c,
            d: self.c * n.b + self.d * n.d,
            e: self.a * n.e + self.b * n.f + self.e,
            f: self.c * n.e + self.d * n.f + self.f,
        }
    }

    pub fn apply(self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x + self.b * y + self.e,
            self.c * x + self.d * y + self.f,
        )
    }

    /// Every component strictly inside ±1e30 — the
    /// original rejects inf and NaN with explicit range
    /// comparisons (not the `x - x == 0` trick, which is
    /// a fast-math casualty waiting to happen).
    pub fn is_finite(self) -> bool {
        let lim = FINITE_LIM;
        self.a > -lim
            && self.a < lim
            && self.b > -lim
            && self.b < lim
            && self.c > -lim
            && self.c < lim
            && self.d > -lim
            && self.d < lim
            && self.e > -lim
            && self.e < lim
            && self.f > -lim
            && self.f < lim
    }

    /// The inverse, or `None` when the transform has
    /// collapsed — Scale 0, a stack deep enough that the
    /// accumulated scale is numerically useless, or an
    /// overflow at Scale 1000%. The caller drops that
    /// copy instead of propagating garbage coordinates
    /// (or NaN, which the sampler would cast to an index)
    /// through the whole frame. The translation part is
    /// checked again on the way out: it can overflow even
    /// when the linear part is fine, because dividing a
    /// large accumulated offset by a small scale is
    /// exactly how that happens.
    pub fn invert(self) -> Option<Aff2> {
        if !self.is_finite() {
            return None;
        }
        let det = self.a * self.d - self.b * self.c;
        if det > -MIN_DET && det < MIN_DET {
            return None;
        }
        let k = 1.0 / det;
        let ia = self.d * k;
        let ib = -self.b * k;
        let ic = -self.c * k;
        let id = self.a * k;
        let r = Aff2 {
            a: ia,
            b: ib,
            c: ic,
            d: id,
            e: -(ia * self.e + ib * self.f),
            f: -(ic * self.e + id * self.f),
        };
        if r.is_finite() {
            Some(r)
        } else {
            None
        }
    }
}

/// The built copy stack: `fwd[k] = M^k`,
/// `inv[k] = (M^k)^-1`, `op[k]` the copy's opacity. A
/// copy whose transform is singular gets `op[k] = 0` and
/// `inv[k] = identity`, so the render loop skips it with
/// a single opacity test — and the bounds pass can walk
/// every entry without special cases.
pub struct Stack {
    pub fwd: Vec<Aff2>,
    pub inv: Vec<Aff2>,
    pub op: Vec<f64>,
}

/// The original's `sa_repeat_build`: fill the stack from
/// the (sanitized) settings. The count is the clamped
/// Copies value, at least 1.
pub fn build_stack(s: &Settings) -> Stack {
    let count = s.copies.clamp(COPIES_MIN, COPIES_MAX) as usize;

    /* Base transform. Sin/cos route through ae_detmath,
    as the brief requires, so the preview and the .aex
    build the identical stack. */
    let (sn, cs) = ae_detmath::sin_cos(s.rot);
    let mut m = Aff2 {
        a: cs * s.scale,
        b: -sn * s.scale,
        c: sn * s.scale,
        d: cs * s.scale,
        e: 0.0,
        f: 0.0,
    };
    m.e = s.anchor_x - (m.a * s.anchor_x + m.b * s.anchor_y) + s.off_x;
    m.f = s.anchor_y - (m.c * s.anchor_x + m.d * s.anchor_y) + s.off_y;

    let span = if count > 1 {
        1.0 / (count - 1) as f64
    } else {
        0.0
    };

    let mut stack = Stack {
        fwd: Vec::with_capacity(count),
        inv: Vec::with_capacity(count),
        op: Vec::with_capacity(count),
    };
    let mut acc = Aff2::identity();
    for k in 0..count {
        if k > 0 {
            acc = m.mul(acc);
        }
        stack.fwd.push(acc);
        let (iv, ok) = match acc.invert() {
            Some(iv) => (iv, true),
            None => (Aff2::identity(), false),
        };
        stack.inv.push(iv);
        let t = if count > 1 { k as f64 * span } else { 0.0 };
        stack.op.push(if ok {
            clamp01(lerp(s.op_start, s.op_end, t))
        } else {
            0.0
        });
    }
    stack
}

/// Axis-aligned bound of the rectangle `[x0,x1) x [y0,y1)`
/// mapped through every transform in `xf`, as
/// `{left, top, right, bottom}` (the original's
/// `sa_repeat_bounds`). Used with the inverse transforms
/// to work out which slice of the input the renderer
/// will read, and available with the forward transforms
/// for how far the result reaches.
pub fn bounds(xf: &[Aff2], x0: f64, y0: f64, x1: f64, y1: f64) -> [f64; 4] {
    let mut out = [1.0e30, 1.0e30, -1.0e30, -1.0e30];
    let cx = [x0, x1, x0, x1];
    let cy = [y0, y0, y1, y1];
    for m in xf {
        for i in 0..4 {
            let (u, v) = m.apply(cx[i], cy[i]);
            if u < out[0] {
                out[0] = u;
            }
            if v < out[1] {
                out[1] = v;
            }
            if u > out[2] {
                out[2] = u;
            }
            if v > out[3] {
                out[3] = v;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Premultiplied compositing (Sa_repeatMath.h)

/// "Source over" on premultiplied pixels: `top +
/// bottom * (1 - top.a)`, no divide. Alpha is treated as
/// coverage and kept in [0,1] on both sides — the
/// incoming alpha is clamped before it is used as a
/// weight (a 32 bpc pixel may carry alpha outside [0,1];
/// used raw as `1-a` it would invert or amplify whatever
/// is behind it), and the accumulated alpha is clamped
/// on the way out. RGB is deliberately NOT clamped:
/// overbright premultiplied colour (rgb > a) is
/// meaningful in AE's float pipeline and must survive.
///
/// The renderer walks with [`under`]; `over` is kept as
/// the reference operator the under-walk is proven
/// equivalent to (tests 9 / 9b / 9c), as in the original
/// header, which exposes both.
#[allow(dead_code)]
pub fn over(top: [f64; 4], acc: &mut [f64; 4]) {
    let ia = 1.0 - clamp01(top[3]);
    acc[0] = top[0] + acc[0] * ia;
    acc[1] = top[1] + acc[1] * ia;
    acc[2] = top[2] + acc[2] * ia;
    acc[3] = clamp01(top[3] + acc[3] * ia);
}

/// "Under": put `bot` BEHIND everything accumulated so
/// far. Walking the copy stack front-to-back with this
/// operator gives the same image as walking it
/// back-to-front with [`over`], but lets the renderer
/// stop as soon as the accumulated alpha is saturated —
/// with 256 copies over opaque footage that ends most
/// pixels after one or two samples.
pub fn under(bot: [f64; 4], acc: &mut [f64; 4]) {
    let ia = 1.0 - clamp01(acc[3]);
    acc[0] += bot[0] * ia;
    acc[1] += bot[1] * ia;
    acc[2] += bot[2] * ia;
    /* Saturating, for the same reason as `over`: an
    out-of-range alpha must not escape as accumulated
    coverage, and the renderer's early-out reads this
    value. */
    acc[3] = clamp01(acc[3] + bot[3] * ia);
}

// ---------------------------------------------------------------------------
// Sampling (SaFX.h's transparent-outside fetches, on the
// decoded premultiplied plane)

/// One premultiplied tap; zero outside the buffer.
/// Effects that move pixels around must treat everything
/// past the delivered buffer as empty, not as a smeared
/// edge pixel — clamping there would paint a streak along
/// every copy's border.
#[inline(always)]
fn sample_zero(
    fetch: &impl Fn(usize, usize) -> [f64; 4],
    (w, h): (usize, usize),
    x: i64,
    y: i64,
) -> [f64; 4] {
    if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
        return [0.0; 4];
    }
    fetch(x as usize, y as usize)
}

/// Bilinear fetch at a continuous buffer coordinate,
/// transparent outside — the original's
/// `sa_sample_bilinear_zero`.
#[inline(always)]
fn sample_bilinear_zero(
    fetch: &impl Fn(usize, usize) -> [f64; 4],
    size: (usize, usize),
    x: f64,
    y: f64,
) -> [f64; 4] {
    let fx = x.floor();
    let fy = y.floor();
    let tx = x - fx;
    let ty = y - fy;
    /* The C++ casts the (already integral) floor to
    A_long; Rust's float-to-int cast saturates, which is
    the defined-behaviour version of the same thing —
    any such coordinate is far outside the buffer and
    reads as zero below. */
    let x0 = fx as i64;
    let y0 = fy as i64;
    let p00 = sample_zero(fetch, size, x0, y0);
    let p10 = sample_zero(fetch, size, x0 + 1, y0);
    let p01 = sample_zero(fetch, size, x0, y0 + 1);
    let p11 = sample_zero(fetch, size, x0 + 1, y0 + 1);
    let mut out = [0.0f64; 4];
    for i in 0..4 {
        out[i] = lerp(lerp(p00[i], p10[i], tx), lerp(p01[i], p11[i], tx), ty);
    }
    out
}

/// `c / 255 == c * UNIT[0] + c * UNIT[1]` in f32 for every byte `c`: the first
/// product is exact, so there is one rounding, as in the division.
#[cfg(any(test, target_arch = "x86_64"))]
const UNIT: [f32; 2] = [0.003_921_509, 5.983839e-8];

// ---------------------------------------------------------------------------
// Decode / encode (the original works on AE's
// premultiplied worlds; the kit's images are straight)

/// Finite values first (NaN is 0); alpha clipped to
/// 0..1, colour kept raw (HDR survives, as in the
/// original).
fn clean(p: [f32; 4]) -> [f32; 4] {
    [
        finite_or_zero(p[0]),
        finite_or_zero(p[1]),
        finite_or_zero(p[2]),
        sanitize(p[3], 0.0, 1.0, 0.0),
    ]
}

/// One input pixel as the renderer sees it:
/// PREMULTIPLIED, in f64. The kit hands straight pixels;
/// multiplying by the (sanitized) alpha is exact in f64
/// for f32 inputs, so a copy that samples a pixel
/// verbatim returns it bit for bit through [`encode`].
fn decode_premul(p: [f32; 4]) -> [f64; 4] {
    let c = clean(p);
    let a = c[3] as f64;
    [c[0] as f64 * a, c[1] as f64 * a, c[2] as f64 * a, a]
}

/// Encode one composited (premultiplied) pixel back to
/// the kit's straight form. At alpha 0 the colour is
/// zero by construction (every contribution was
/// premultiplied), so the pixel is transparent black.
fn encode(acc: [f64; 4]) -> [f32; 4] {
    let a = acc[3];
    if a > 0.0 {
        [
            (acc[0] / a) as f32,
            (acc[1] / a) as f32,
            (acc[2] / a) as f32,
            a as f32,
        ]
    } else {
        [0.0, 0.0, 0.0, a as f32]
    }
}

// ---------------------------------------------------------------------------
// Render entry points

/// The copies that can show, front-most first, and the source they read:
/// what one frame needs to draw any of its rows.
///
/// A copy only matters inside the stretch of a row where its source pixel can
/// lie on the source at all (elsewhere it is empty, and an empty sample changes
/// nothing), and only for the pixels that are still open: not yet covered by
/// the copies before it. Those are bits, so finished pixels cost nothing.
struct Walk {
    copies: Vec<Copy>,
    bilinear: bool,
    source: (usize, usize),
    /// Layer position of the source's top left pixel.
    origin: (f64, f64),
}

#[derive(Clone, Copy)]
struct Copy {
    /// Output to source.
    inv: Aff2,
    opacity: f64,
    /// The copy is only moved, by whole pixels: source = output + this.
    shift: Option<(i64, i64)>,
}

/// One copy seen from one row: `u = a * lx + bu + e`, `v = c * lx + bv + f`.
#[derive(Clone, Copy)]
struct Line {
    copy: Copy,
    bu: f64,
    bv: f64,
    y: usize,
}

impl Walk {
    fn new(s: &Settings, source: (usize, usize), origin: (i32, i32)) -> Self {
        let stack = build_stack(s);
        let mut copies: Vec<Copy> = stack
            .inv
            .iter()
            .zip(&stack.op)
            .filter(|(_, &o)| o > 0.0)
            .map(|(&inv, &opacity)| {
                let whole = |v: f64| v.fract() == 0.0 && v.abs() < 1e9;
                let moved = inv.a == 1.0 && inv.b == 0.0 && inv.c == 0.0 && inv.d == 1.0;
                Copy {
                    inv,
                    opacity,
                    shift: (moved && whole(inv.e) && whole(inv.f) && origin == (0, 0))
                        .then_some((inv.e as i64, inv.f as i64)),
                }
            })
            .collect();
        /* Walk the stack front-to-back so the "under"
        composite can stop early. Which end is the front
        depends on the stacking order. */
        if s.order == Stacking::InFront {
            copies.reverse();
        }
        Self {
            copies,
            bilinear: s.sampling == Sampling::Bilinear,
            source,
            origin: (origin.0 as f64, origin.1 as f64),
        }
    }

    /// Source position of a layer column, rebased into the source buffer's own
    /// indices. For bilinear, -0.5 puts the interpolation weights on tap
    /// centres.
    #[inline(always)]
    fn at(&self, l: &Line, lx: f64) -> (f64, f64) {
        let m = &l.copy.inv;
        let u = m.a * lx + l.bu + m.e - self.origin.0;
        let v = m.c * lx + l.bv + m.f - self.origin.1;
        if self.bilinear {
            (u - 0.5, v - 0.5)
        } else {
            (u, v)
        }
    }

    /// Goes through the rows `ys` in tiles of up to 64 columns, so that a copy
    /// reads one small part of the source at a time whatever its angle.
    ///
    /// Calls `run(line, first, n, fresh)` for every stretch of open columns that
    /// a copy can reach, front-most copy first; `fresh` stretches were not
    /// reached by any before. `run` returns which of its columns are covered now
    /// and which of them it left for the caller to encode, as bits.
    /// `out(y, first, n, touched)` gets the columns no copy finished by itself.
    ///
    /// Column 0 lies at layer x `x0 + 0.5`, a row at `ly(y)`.
    #[inline(always)]
    fn tiles(
        &self,
        x0: f64,
        w: usize,
        ys: std::ops::Range<usize>,
        ly: impl Fn(usize) -> f64,
        mut run: impl FnMut(&Line, usize, usize, bool) -> (u64, u64),
        mut out: impl FnMut(usize, usize, usize, bool),
    ) {
        // Of the copies looked at so far; those behind are often covered.
        let mut lines = Vec::new();
        let mut masks = vec![[0u64; 2]; ys.len()];
        for x in (0..w).step_by(TILE) {
            let end = w.min(x + TILE);
            masks.fill([bits(0, end - x), 0]);
            for (k, copy) in self.copies.iter().enumerate() {
                if lines.len() == k * ys.len() {
                    lines.extend(ys.clone().map(|y| {
                        let line = Line {
                            copy: *copy,
                            bu: copy.inv.b * ly(y),
                            bv: copy.inv.d * ly(y),
                            y,
                        };
                        (self.reach(&line, x0, w), line)
                    }));
                }
                let lines = &lines[k * ys.len()..][..ys.len()];
                let mut left = 0;
                for ((reach, line), [open, touched]) in lines.iter().zip(&mut masks) {
                    let from = reach.start.max(x);
                    let to = reach.end.min(end);
                    if *open != 0 && from < to {
                        let here = *open & bits(from - x, to - from);
                        for (fresh, part) in [(true, here & !*touched), (false, here & *touched)] {
                            each_run(part, |at, n| {
                                let (covered, kept) = run(line, x + at, n, fresh);
                                *open &= !(covered << at);
                                *touched |= kept << at;
                            });
                        }
                    }
                    left |= *open;
                }
                if left == 0 {
                    break;
                }
            }
            for (y, [open, touched]) in ys.clone().zip(&masks) {
                each_run(*touched, |at, n| out(y, x + at, n, true));
                each_run(*open & !*touched, |at, n| out(y, x + at, n, false));
            }
        }
    }

    /// The columns whose source pixel is not certain to be empty. Both source
    /// coordinates only rise or only fall along a row, also after rounding.
    #[inline(always)]
    fn reach(&self, l: &Line, x0: f64, w: usize) -> std::ops::Range<usize> {
        let lx = |x: usize| x0 + x as f64 + 0.5;
        let low = if self.bilinear { -1.0 } else { 0.0 };
        let within = |slope: f64, size: usize, at: &dyn Fn(usize) -> f64| {
            let high = size as f64;
            let first = |bound: f64, rising: bool| {
                let near = (bound - at(0)) / slope;
                first(w, near, |x| {
                    if rising {
                        at(x) >= bound
                    } else {
                        at(x) < bound
                    }
                })
            };
            if slope > 0.0 {
                first(low, true)..first(high, true)
            } else if slope < 0.0 {
                first(high, false)..first(low, false)
            } else if (low..high).contains(&at(0)) {
                0..w
            } else {
                0..0
            }
        };
        let a = within(l.copy.inv.a, self.source.0, &|x| self.at(l, lx(x)).0);
        let b = within(l.copy.inv.c, self.source.1, &|x| self.at(l, lx(x)).1);
        a.start.max(b.start)..a.end.min(b.end)
    }
}

/// The first of `0..n` for which `is` holds (it holds from there on), else `n`.
/// `near` is a guess.
#[inline(always)]
fn first(n: usize, near: f64, is: impl Fn(usize) -> bool) -> usize {
    let g = (near.ceil().max(0.0) as usize).min(n);
    if (g == n || is(g)) && (g == 0 || !is(g - 1)) {
        return g;
    }
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if is(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Columns of a tile: as many as a mask has bits.
const TILE: usize = 64;
/// Rows that are drawn together.
const ROWS: usize = 16;

/// `n` ones (0..=64) from bit `at`.
#[inline(always)]
fn bits(at: usize, n: usize) -> u64 {
    if n == 0 {
        0
    } else {
        (u64::MAX >> (64 - n)) << at
    }
}

/// `f(first bit, length)` for every run of ones.
#[inline(always)]
fn each_run(mut v: u64, mut f: impl FnMut(usize, usize)) {
    while v != 0 {
        let at = v.trailing_zeros() as usize;
        let n = (!(v >> at)).trailing_zeros() as usize;
        let n = n.min(64 - at);
        f(at, n);
        v &= !bits(at, n);
    }
}

/// A run of [`Walk::tiles`] for any source; `acc` collects its columns.
#[inline(always)]
fn composite(
    walk: &Walk,
    l: &Line,
    x0: f64,
    x: usize,
    acc: &mut [[f64; 4]],
    fresh: bool,
    fetch: &impl Fn(usize, usize) -> [f64; 4],
) -> (u64, u64) {
    let mut covered = 0;
    for (i, acc) in acc.iter_mut().enumerate() {
        let (u, v) = walk.at(l, x0 + (x + i) as f64 + 0.5);
        let mut smp = if walk.bilinear {
            sample_bilinear_zero(fetch, walk.source, u, v)
        } else {
            sample_zero(fetch, walk.source, u.floor() as i64, v.floor() as i64)
        };
        if l.copy.opacity < 1.0 {
            for c in smp.iter_mut() {
                *c *= l.copy.opacity;
            }
        }
        if fresh {
            *acc = [0.0; 4];
        }
        under(smp, acc);
        covered |= ((acc[3] >= OPAQUE_EPS) as u64) << i;
    }
    (covered, bits(0, acc.len()))
}

/// [`render`] from a premultiplied BGRA8 frame straight into another one, the
/// bytes that decoding, rendering and encoding give. (Only for hosts with such
/// frames; the After Effects build has none.)
#[allow(dead_code)]
pub fn render_bgra8(
    settings: Settings,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    (w, h): (usize, usize),
) {
    let walk = Walk::new(&settings.sanitized(), (w, h), (0, 0));
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    par_rows(dst, dst_stride, ROWS, workers, |y0, rows| {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present, the frame has the walk's size.
            unsafe { avx2::rows(&walk, src, src_stride, y0, rows, dst_stride) };
            return;
        }
        let fetch = |x: usize, y: usize| {
            let at = y * src_stride + x * 4;
            decode_premul(host_pixels::from_bgra8([
                src[at],
                src[at + 1],
                src[at + 2],
                src[at + 3],
            ]))
        };
        let acc = std::cell::RefCell::new([[0.0f64; 4]; TILE * ROWS]);
        let at = |y: usize, x: usize| (y - y0) * TILE + x % TILE;
        walk.tiles(
            0.0,
            w,
            y0..h.min(y0 + rows.len().div_ceil(dst_stride)),
            |y| y as f64 + 0.5,
            |l, x, n, fresh| {
                let acc = &mut acc.borrow_mut()[at(l.y, x)..][..n];
                composite(&walk, l, 0.0, x, acc, fresh, &fetch)
            },
            |y, x, n, touched| {
                let row = &mut rows[(y - y0) * dst_stride + x * 4..][..n * 4];
                if !touched {
                    row.fill(0);
                    return;
                }
                for (d, a) in row.chunks_exact_mut(4).zip(&acc.borrow()[at(y, x)..]) {
                    d.copy_from_slice(&host_pixels::to_bgra8(encode(*a)));
                }
            },
        );
    });
}

/// [`composite`] over BGRA8, designed in `blood/effects/65_repeat/repeat.blood`.
/// A pixel whose taps are all opaque needs no compositing when it is the first
/// thing seen at full opacity: it goes to the frame directly.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Line, Walk, OPAQUE_EPS, ROWS, TILE};
    use std::arch::x86_64::*;

    const AHEAD: f64 = 8.0;

    struct Frame<'a> {
        src: &'a [u8],
        stride: usize,
        w: i32,
        h: i32,
    }

    impl Frame<'_> {
        /// Two neighbouring pixels, empty outside the frame.
        #[inline(always)]
        unsafe fn pair(&self, x: i32, y: i32) -> u64 {
            if y < 0 || y >= self.h {
                return 0;
            }
            // SAFETY: only pixels inside the frame are read.
            let at = |x: i32| {
                self.src
                    .as_ptr()
                    .add(y as usize * self.stride + x as usize * 4)
            };
            if x >= 0 && x + 1 < self.w {
                return at(x).cast::<u64>().read_unaligned();
            }
            let one = |x: i32| {
                if x >= 0 && x < self.w {
                    at(x).cast::<u32>().read_unaligned() as u64
                } else {
                    0
                }
            };
            one(x) | one(x + 1) << 32
        }
    }

    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn rows(
        walk: &Walk,
        src: &[u8],
        stride: usize,
        y0: usize,
        dst: &mut [u8],
        dst_stride: usize,
    ) {
        let (w, h) = walk.source;
        assert!(src.len() >= stride * (h - 1) + w * 4);
        let frame = Frame {
            src,
            stride,
            w: w as i32,
            h: h as i32,
        };
        let mut acc = [0.0f64; 4 * TILE * ROWS];
        let acc = Acc(acc.as_mut_ptr());
        let ys = y0..h.min(y0 + dst.len().div_ceil(dst_stride));
        assert!(ys.len() <= ROWS && dst.len() >= dst_stride * (ys.len() - 1) + w * 4);
        let to = dst.as_mut_ptr();
        let to = |y: usize, x: usize| to.add((y - y0) * dst_stride + x * 4);
        walk.tiles(
            0.0,
            w,
            ys,
            |y| y as f64 + 0.5,
            |l, x, n, fresh| {
                let (acc, to) = (acc.at(l.y - y0, x), to(l.y, x));
                if let (true, Some(shift)) = (fresh && l.copy.opacity >= 1.0, l.copy.shift) {
                    if moved(&frame, l.y, shift, x, n, to) {
                        return (super::bits(0, n), 0);
                    }
                }
                if walk.bilinear {
                    run::<true>(walk, &frame, l, x, n, acc, to, fresh)
                } else {
                    run::<false>(walk, &frame, l, x, n, acc, to, fresh)
                }
            },
            |y, x, n, touched| {
                if touched {
                    encode(acc.at(y - y0, x), n, to(y, x));
                } else {
                    std::ptr::write_bytes(to(y, x), 0, n * 4);
                }
            },
        );
    }

    /// Copies a run that is only moved by whole pixels, if it is opaque. The
    /// round trip through floats returns such pixels unchanged.
    #[target_feature(enable = "avx2")]
    unsafe fn moved(
        frame: &Frame,
        y: usize,
        shift: (i64, i64),
        x: usize,
        n: usize,
        to: *mut u8,
    ) -> bool {
        let (sx, sy) = (x as i64 + shift.0, y as i64 + shift.1);
        if sy < 0 || sy >= frame.h as i64 || sx < 0 || sx + n as i64 > frame.w as i64 {
            return false;
        }
        let from = &frame.src[sy as usize * frame.stride + sx as usize * 4..][..n * 4];
        if from.chunks_exact(4).fold(255, |m, p| m & p[3]) != 255 {
            return false;
        }
        std::ptr::copy_nonoverlapping(from.as_ptr(), to, n * 4);
        true
    }

    /// `c / 255`, rounded like the division for every byte: the first factor has
    /// few bits, so only the sum rounds (see the tests).
    #[inline(always)]
    unsafe fn unit(c: __m256) -> __m256 {
        _mm256_add_ps(
            _mm256_mul_ps(c, _mm256_set1_ps(super::UNIT[0])),
            _mm256_mul_ps(c, _mm256_set1_ps(super::UNIT[1])),
        )
    }

    #[inline(always)]
    unsafe fn halves(v: __m256) -> [__m256d; 2] {
        [
            _mm256_cvtps_pd(_mm256_castps256_ps128(v)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)),
        ]
    }

    /// Two pixels as premultiplied f64, channels in memory order.
    #[inline(always)]
    unsafe fn two<const OPAQUE: bool>(px: u64) -> [__m256d; 2] {
        let c = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(px as i64));
        let c = unit(_mm256_cvtepi32_ps(c));
        if OPAQUE {
            return halves(c);
        }
        let a = _mm256_permute_ps::<0xff>(c);
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
        let s = halves(_mm256_and_ps(_mm256_div_ps(c, a), some));
        let (c, a) = (halves(c), halves(a));
        let one = |i: usize| _mm256_blend_pd::<8>(_mm256_mul_pd(s[i], a[i]), c[i]);
        [one(0), one(1)]
    }

    #[inline(always)]
    unsafe fn mix(a: __m256d, b: __m256d, t: __m256d) -> __m256d {
        _mm256_add_pd(a, _mm256_mul_pd(_mm256_sub_pd(b, a), t))
    }

    /// Bilinear value from the pairs of the upper and the lower row.
    #[inline(always)]
    unsafe fn sample<const OPAQUE: bool>(p: u64, q: u64, tx: f64, ty: f64) -> __m256d {
        let (p, q) = (two::<OPAQUE>(p), two::<OPAQUE>(q));
        let tx = _mm256_set1_pd(tx);
        mix(mix(p[0], p[1], tx), mix(q[0], q[1], tx), _mm256_set1_pd(ty))
    }

    /// Straight f32 of premultiplied pixels, premultiplied again and as 8-bit
    /// integers.
    #[inline(always)]
    unsafe fn bytes<const OPAQUE: bool>(p: __m256d) -> __m128i {
        let one = _mm_set1_ps(1.0);
        let v = if OPAQUE {
            _mm256_cvtpd_ps(p)
        } else {
            let a = _mm256_permute4x64_pd::<0xff>(p);
            let some = _mm256_cmp_pd::<_CMP_GT_OQ>(a, _mm256_setzero_pd());
            let v = _mm256_and_pd(_mm256_div_pd(p, a), some);
            let v = _mm256_cvtpd_ps(_mm256_blend_pd::<8>(v, p));
            _mm_mul_ps(v, _mm_blend_ps::<8>(_mm_permute_ps::<0xff>(v), one))
        };
        let v = _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), one);
        let v = _mm_add_ps(_mm_mul_ps(v, _mm_set1_ps(255.0)), _mm_set1_ps(0.5));
        _mm_cvttps_epi32(v)
    }

    #[inline(always)]
    unsafe fn put(v: __m128i, to: *mut u8) {
        let v = _mm_packs_epi32(v, v);
        let v = _mm_cvtsi128_si32(_mm_packus_epi16(v, v));
        to.cast::<i32>().write_unaligned(v);
    }

    #[target_feature(enable = "avx2")]
    unsafe fn encode(acc: Acc, n: usize, to: *mut u8) {
        let zero = _mm256_setzero_pd();
        let whole = n / 4 * 4;
        for i in (0..whole).step_by(4) {
            // The same as `bytes` for four pixels.
            let a = _mm256_loadu_pd(acc.plane(3, i));
            let some = _mm256_cmp_pd::<_CMP_GT_OQ>(a, zero);
            let alpha = _mm256_cvtpd_ps(a);
            let one = _mm_set1_ps(1.0);
            let whole = |v: __m128| {
                let v = _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), one);
                let v = _mm_add_ps(_mm_mul_ps(v, _mm_set1_ps(255.0)), _mm_set1_ps(0.5));
                _mm_cvttps_epi32(v)
            };
            let mut px = _mm_slli_epi32::<24>(whole(alpha));
            for (c, shift) in [0, 8, 16].into_iter().enumerate() {
                let v = _mm256_div_pd(_mm256_loadu_pd(acc.plane(c, i)), a);
                let v = _mm256_cvtpd_ps(_mm256_and_pd(v, some));
                let v = whole(_mm_mul_ps(v, alpha));
                px = _mm_or_si128(px, _mm_sll_epi32(v, _mm_cvtsi32_si128(shift)));
            }
            _mm_storeu_si128(to.add(i * 4).cast(), px);
        }
        for i in whole..n {
            put(bytes::<false>(acc.get(i)), to.add(i * 4));
        }
    }

    /// The two pixels at each address.
    #[inline(always)]
    unsafe fn pairs(at: [*const u8; 4]) -> __m256i {
        let two = |a: *const u8, b: *const u8| {
            _mm_unpacklo_epi64(_mm_loadl_epi64(a.cast()), _mm_loadl_epi64(b.cast()))
        };
        _mm256_set_m128i(two(at[2], at[3]), two(at[0], at[1]))
    }

    /// The pixels at (x, y) and, for `BILINEAR`, those below them, each with its
    /// right neighbour, if all of them are opaque and in the frame. Else only
    /// the lower halves of the first count.
    #[inline(always)]
    unsafe fn taps<const BILINEAR: bool>(
        frame: &Frame,
        x: __m128i,
        y: __m128i,
        ahead: isize,
    ) -> Option<[__m256i; 2]> {
        if frame.src.len() > i32::MAX as usize {
            return None;
        }
        let last = |n: i32| _mm_set1_epi32(n - 1 - BILINEAR as i32);
        let x_out = _mm_or_si128(x, _mm_sub_epi32(last(frame.w), x));
        let y_out = _mm_or_si128(y, _mm_sub_epi32(last(frame.h), y));
        if _mm_movemask_ps(_mm_castsi128_ps(_mm_or_si128(x_out, y_out))) != 0 {
            return None;
        }
        let stride = _mm_set1_epi32(frame.stride as i32);
        let at = _mm_add_epi32(_mm_mullo_epi32(y, stride), _mm_slli_epi32::<2>(x));
        let base = frame.src.as_ptr();
        let alpha = _mm256_set1_epi32(0xff00_0000u32 as i32);
        // Loads one by one: gathers are slow on many CPUs since their microcode
        // keeps them from leaking data.
        let mut ats = [0i32; 4];
        _mm_storeu_si128(ats.as_mut_ptr().cast(), at);
        let ats = ats.map(|at| base.add(at as usize));
        for at in ats {
            _mm_prefetch::<_MM_HINT_T0>(at.wrapping_offset(ahead).cast());
        }
        // SAFETY: all of them are pixels of the frame, see above.
        let (p, q) = if BILINEAR {
            let down = ats.map(|at| at.add(frame.stride));
            (pairs(ats), pairs(down))
        } else {
            let one = |k: usize| ats[k].cast::<i32>().read_unaligned();
            let p = _mm256_cvtepu32_epi64(_mm_setr_epi32(one(0), one(1), one(2), one(3)));
            // Nothing to the right.
            (_mm256_or_si256(p, _mm256_slli_epi64::<32>(alpha)), alpha)
        };
        let both = _mm256_and_si256(_mm256_and_si256(p, q), alpha);
        let opaque = _mm256_movemask_epi8(_mm256_cmpeq_epi32(both, alpha)) == -1;
        opaque.then_some([p, q])
    }

    /// The lowest byte of each pixel of four pairs, as straight values mixed.
    #[inline(always)]
    unsafe fn across<const BILINEAR: bool>(pairs: __m256i, tx: __m256d) -> __m256d {
        let c = _mm256_and_si256(pairs, _mm256_set1_epi32(255));
        let c = unit(_mm256_cvtepi32_ps(c));
        let order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        let c = _mm256_permutevar8x32_ps(c, order);
        let left = _mm256_cvtps_pd(_mm256_castps256_ps128(c));
        if !BILINEAR {
            return left;
        }
        mix(left, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(c)), tx)
    }

    /// [`sample`] for one channel of four opaque pixels.
    #[inline(always)]
    unsafe fn channel<const BILINEAR: bool>(
        p: __m256i,
        q: __m256i,
        tx: __m256d,
        ty: __m256d,
    ) -> __m256d {
        let p = across::<BILINEAR>(p, tx);
        if !BILINEAR {
            return p;
        }
        mix(p, across::<BILINEAR>(q, tx), ty)
    }

    /// Straight f64 within 0..=1 to 8-bit integers.
    #[inline(always)]
    unsafe fn byte(v: __m256d) -> __m128i {
        let v = _mm_mul_ps(_mm256_cvtpd_ps(v), _mm_set1_ps(255.0));
        _mm_cvttps_epi32(_mm_add_ps(v, _mm_set1_ps(0.5)))
    }

    /// The premultiplied sum of what is in front for one tile, a plane per
    /// channel in every row.
    #[derive(Clone, Copy)]
    struct Acc(*mut f64);

    impl Acc {
        #[inline(always)]
        unsafe fn at(&self, row: usize, x: usize) -> Self {
            Self(self.0.add(row * 4 * TILE + x % TILE))
        }

        #[inline(always)]
        unsafe fn plane(&self, c: usize, i: usize) -> *mut f64 {
            self.0.add(c * TILE + i)
        }

        #[inline(always)]
        unsafe fn get(&self, x: usize) -> __m256d {
            let v = |c| *self.plane(c, x);
            _mm256_setr_pd(v(0), v(1), v(2), v(3))
        }

        #[inline(always)]
        unsafe fn set(&self, x: usize, v: __m256d) {
            let mut lanes = [0.0; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), v);
            for (c, v) in lanes.into_iter().enumerate() {
                *self.plane(c, x) = v;
            }
        }
    }

    /// Composites one run; see [`Walk::tiles`] for the result.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run<const BILINEAR: bool>(
        walk: &Walk,
        frame: &Frame,
        l: &Line,
        x: usize,
        n: usize,
        acc: Acc,
        to: *mut u8,
        fresh: bool,
    ) -> (u64, u64) {
        let all = |v: f64| _mm256_set1_pd(v);
        let m = &l.copy.inv;
        let direct = fresh && l.copy.opacity >= 1.0;
        let (mut covered, mut kept) = (0u64, 0u64);
        let place = |lx: __m256d, k: f64, b: f64, e: f64, o: f64| {
            let u = _mm256_add_pd(_mm256_mul_pd(all(k), lx), all(b));
            let u = _mm256_sub_pd(_mm256_add_pd(u, all(e)), all(o));
            let u = if BILINEAR {
                _mm256_sub_pd(u, all(0.5))
            } else {
                u
            };
            let f = _mm256_floor_pd(u);
            // Inside the reach of the copy, so it fits.
            (_mm256_cvttpd_epi32(f), _mm256_sub_pd(u, f))
        };
        // Where the pixels some rows below are read: for a turned copy, no
        // hardware sees that coming.
        let ahead = (m.d * AHEAD).round() as isize * frame.stride as isize
            + (m.b * AHEAD).round() as isize * 4;
        for i in (0..n).step_by(4) {
            let lx = _mm256_add_pd(all((x + i) as f64), _mm256_setr_pd(0.5, 1.5, 2.5, 3.5));
            let (sx, tx) = place(lx, m.a, l.bu, m.e, walk.origin.0);
            let (sy, ty) = place(lx, m.c, l.bv, m.f, walk.origin.1);
            if i + 4 <= n {
                if let Some([p, q]) = taps::<BILINEAR>(frame, sx, sy, ahead) {
                    if direct && !BILINEAR {
                        let low = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
                        let px = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(p, low));
                        _mm_storeu_si128(to.add(i * 4).cast(), px);
                        covered |= 15 << i;
                        continue;
                    }
                    let (p1, q1) = (_mm256_srli_epi32::<8>(p), _mm256_srli_epi32::<8>(q));
                    let (p2, q2) = (_mm256_srli_epi32::<16>(p), _mm256_srli_epi32::<16>(q));
                    let colour = [
                        channel::<BILINEAR>(p, q, tx, ty),
                        channel::<BILINEAR>(p1, q1, tx, ty),
                        channel::<BILINEAR>(p2, q2, tx, ty),
                    ];
                    if direct {
                        let px =
                            _mm_or_si128(byte(colour[0]), _mm_slli_epi32::<8>(byte(colour[1])));
                        let px = _mm_or_si128(px, _mm_slli_epi32::<16>(byte(colour[2])));
                        let px = _mm_or_si128(px, _mm_set1_epi32(0xff00_0000u32 as i32));
                        _mm_storeu_si128(to.add(i * 4).cast(), px);
                        covered |= 15 << i;
                        continue;
                    }
                    let opacity = all(l.copy.opacity.min(1.0));
                    let behind = acc.plane(3, i);
                    let rest = _mm256_sub_pd(all(1.0), _mm256_loadu_pd(behind));
                    let under = |v: __m256d, to: *mut f64| {
                        if fresh {
                            v
                        } else {
                            _mm256_add_pd(_mm256_loadu_pd(to), _mm256_mul_pd(v, rest))
                        }
                    };
                    for (c, v) in colour.into_iter().enumerate() {
                        let to = acc.plane(c, i);
                        _mm256_storeu_pd(to, under(_mm256_mul_pd(v, opacity), to));
                    }
                    let a = _mm256_min_pd(under(opacity, behind), all(1.0));
                    _mm256_storeu_pd(behind, a);
                    kept |= 15 << i;
                    let full = _mm256_cmp_pd::<_CMP_GE_OQ>(a, all(OPAQUE_EPS));
                    covered |= (_mm256_movemask_pd(full) as u64) << i;
                    continue;
                }
            }
            let ints = |v: __m128i| std::mem::transmute::<__m128i, [i32; 4]>(v);
            let doubles = |v: __m256d| std::mem::transmute::<__m256d, [f64; 4]>(v);
            let (sx, sy, tx, ty) = (ints(sx), ints(sy), doubles(tx), doubles(ty));
            for k in 0..(n - i).min(4) {
                let bit = 1u64 << (i + k);
                let smp = if BILINEAR {
                    let p = frame.pair(sx[k], sy[k]);
                    let q = frame.pair(sx[k], sy[k] + 1);
                    const ALPHA: u64 = 0xff00_0000_ff00_0000;
                    if direct && p & q & ALPHA == ALPHA {
                        let v = sample::<true>(p, q, tx[k], ty[k]);
                        put(bytes::<true>(v), to.add((i + k) * 4));
                        covered |= bit;
                        continue;
                    }
                    sample::<false>(p, q, tx[k], ty[k])
                } else {
                    let p = frame.pair(sx[k], sy[k]) as u32;
                    if direct && p >> 24 == 255 {
                        to.add((i + k) * 4).cast::<u32>().write_unaligned(p);
                        covered |= bit;
                        continue;
                    }
                    two::<false>(p as u64)[0]
                };
                let smp = if l.copy.opacity < 1.0 {
                    _mm256_mul_pd(smp, all(l.copy.opacity))
                } else {
                    smp
                };
                // See `under`: the accumulated alpha is within 0..=1 already.
                let one = all(1.0);
                let sum = if fresh {
                    smp
                } else {
                    let acc = acc.get(i + k);
                    let ia = _mm256_sub_pd(one, _mm256_permute4x64_pd::<0xff>(acc));
                    _mm256_add_pd(acc, _mm256_mul_pd(smp, ia))
                };
                // The colour is not below 0 and must not be cut above 1.
                let sum = _mm256_blend_pd::<8>(sum, _mm256_min_pd(sum, one));
                acc.set(i + k, sum);
                kept |= bit;
                let a = _mm256_cmp_pd::<_CMP_GE_OQ>(sum, all(OPAQUE_EPS));
                covered |= ((_mm256_movemask_pd(a) >> 3) as u64) << (i + k);
            }
        }
        (covered, kept)
    }
}

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_inner(
        settings,
        input,
        Region::full(input.width, input.height),
        (0, 0),
        workers,
    )
}

#[cfg(test)]
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    render_inner(
        settings,
        input,
        Region::full(input.width, input.height),
        (0, 0),
        workers,
    )
}

/// `region` of the result when `input`'s top-left pixel
/// sits at `origin` in layer coordinates (a partial
/// checkout). The transform maths runs in layer space,
/// so the two buffers do not have to be aligned: a region
/// render with the correspondingly grown input equals the
/// crop of the full render bit for bit.
pub fn render_region_at(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
) -> Image {
    let workers = workers_for(
        region.width * region.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_inner(settings, input, region, origin, workers)
}

#[cfg(test)]
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render_region_at(settings, input, region, (0, 0))
}

fn render_inner(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
    workers: usize,
) -> Image {
    let s = settings.sanitized();
    let (w, h) = (region.width, region.height);
    if w == 0 || h == 0 || input.width == 0 || input.height == 0 {
        return Image::new(w, h, vec![[0.0; 4]; w * h]);
    }
    let size = (input.width, input.height);
    let walk = Walk::new(&s, size, origin);
    let fetch = |x: usize, y: usize| decode_premul(input.pixels[y * input.width + x]);
    /* Layer coordinate of the output's left edge. */
    let x0 = origin.0 as f64 + region.x as f64;
    // SAFETY: every pixel of every row is written.
    let out = unsafe {
        new_rows(w * h, w, ROWS, workers, |y0, rows| {
            with_avx2(|| {
                let acc = std::cell::RefCell::new([[0.0f64; 4]; TILE * ROWS]);
                let at = |y: usize, x: usize| y * TILE + x % TILE;
                walk.tiles(
                    x0,
                    w,
                    0..rows.len() / w,
                    |y| origin.1 as f64 + (region.y + y0 + y) as f64 + 0.5,
                    |l, x, n, fresh| {
                        let acc = &mut acc.borrow_mut()[at(l.y, x)..][..n];
                        composite(&walk, l, x0, x, acc, fresh, &fetch)
                    },
                    |y, x, n, touched| {
                        let row = &mut rows[y * w + x..][..n];
                        for (d, a) in row.iter_mut().zip(&acc.borrow()[at(y, x)..]) {
                            *d = encode(if touched { *a } else { [0.0; 4] });
                        }
                    },
                );
            })
        })
    };
    Image::new(w, h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The original test file's defaults.
    fn defaults() -> Settings {
        Settings {
            copies: 5,
            off_x: 40.0,
            off_y: 12.0,
            rot: 0.15,
            scale: 0.9,
            anchor_x: 320.0,
            anchor_y: 180.0,
            op_start: 1.0,
            op_end: 0.2,
            ..Settings::default()
        }
    }

    /* -- 1. copy 0 is always the untouched original ------- */
    #[test]
    fn unit_is_the_division_for_every_byte() {
        for c in 0..=255u8 {
            let c = c as f32;
            assert_eq!(c * UNIT[0] + c * UNIT[1], c / 255.0);
        }
    }

    /// The 8-bit path writes what decoding, rendering and encoding write, for
    /// opaque, transparent and not premultiplied pixels.
    #[test]
    fn bgra8_frames_equal_the_float_path() {
        for (w, h) in [(1, 1), (7, 5), (3, 40), (131, 61)] {
            for opaque in [true, false] {
                let stride = w * 4 + 12;
                let src: Vec<u8> = (0..stride * h)
                    .map(|i| match (i % stride % 4, opaque) {
                        (3, true) => 255,
                        (3, false) if i % 7 < 2 => 0,
                        _ => (i as u32).wrapping_mul(0x9E37_79B1).to_be_bytes()[0],
                    })
                    .collect();
                let mut cases = Vec::new();
                for (rot, scale, off_x) in [(0.0, 1.0, 6.0), (0.4, 0.9, 6.3), (-1.9, 1.3, 0.0)] {
                    for (op_end, sampling) in [(1.0, Sampling::Bilinear), (0.2, Sampling::Nearest)]
                    {
                        for order in [Stacking::Behind, Stacking::InFront] {
                            cases.push(Settings {
                                copies: 9,
                                off_x,
                                rot,
                                scale,
                                anchor_x: 20.0,
                                anchor_y: 11.5,
                                op_end,
                                order,
                                sampling,
                                ..Settings::default()
                            });
                        }
                    }
                }
                for s in cases {
                    let img = host_pixels::decode_bgra8(&src, stride, w, h);
                    let mut want = vec![7u8; src.len()];
                    host_pixels::encode_bgra8(&render(s, &img), &mut want, stride);
                    let mut got = vec![7u8; src.len()];
                    render_bgra8(s, &src, stride, &mut got, stride, (w, h));
                    assert_eq!(got, want, "{w}x{h} opaque {opaque} {s:?}");
                }
            }
        }
    }

    #[test]
    fn copy0_is_identity() {
        let p = defaults();
        let st = build_stack(&p);
        assert_eq!(st.fwd.len(), 5);
        let f0 = st.fwd[0];
        assert_eq!(
            (f0.a, f0.b, f0.c, f0.d, f0.e, f0.f),
            (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        );
        assert!(near(st.op[0], p.op_start, 1e-12));
        assert!(near(st.op[st.op.len() - 1], p.op_end, 1e-12));
    }

    /* -- 2. inv[k] really inverts fwd[k] ------------------ */
    #[test]
    fn inverse_round_trips_for_drawn_copies() {
        let mut p = defaults();
        p.copies = COPIES_MAX;
        let st = build_stack(&p);
        /* Only copies the renderer will actually draw are
        measured: past a certain depth the accumulated
        scale collapses and the build says so with op = 0.
        The property worth asserting is that every copy is
        EITHER accurate OR skipped. */
        let mut worst = 0.0f64;
        let mut live = 0;
        for k in 0..st.fwd.len() {
            let mut wk = 0.0f64;
            for s in 0..8 {
                let (x, y) = (13.0 * s as f64 - 40.0, 7.0 * s as f64 + 5.0);
                let (u, v) = st.fwd[k].apply(x, y);
                let (bx, by) = st.inv[k].apply(u, v);
                wk = wk.max((bx - x).abs() + (by - y).abs());
            }
            if st.op[k] > 0.0 {
                live += 1;
                worst = worst.max(wk);
            }
        }
        assert!(worst < 0.25, "worst round-trip {worst}");
        assert!(live > 0);

        /* Without the shrink there is no amplification, so
        the round trip must be tight — the case that
        actually shows on screen. */
        let mut q = defaults();
        q.copies = COPIES_MAX;
        q.scale = 1.0;
        let st = build_stack(&q);
        let mut worst_q = 0.0f64;
        for k in 0..st.fwd.len() {
            for s in 0..8 {
                let (x, y) = (13.0 * s as f64 - 40.0, 7.0 * s as f64 + 5.0);
                let (u, v) = st.fwd[k].apply(x, y);
                let (bx, by) = st.inv[k].apply(u, v);
                worst_q = worst_q.max((bx - x).abs() + (by - y).abs());
            }
        }
        assert!(worst_q < 0.01, "worst round-trip at 100%: {worst_q}");
    }

    /* -- 3. M^k really is M applied k times --------------- */
    #[test]
    fn powers_match_chained_application() {
        let mut p = defaults();
        p.copies = 9;
        let st = build_stack(&p);
        for k in 1..st.fwd.len() {
            let (mut x, mut y) = (100.0, 60.0);
            for _ in 0..k {
                (x, y) = st.fwd[1].apply(x, y);
            }
            let (dx, dy) = st.fwd[k].apply(100.0, 60.0);
            assert!(near(dx, x, 1e-6), "chained x == fwd[k] x (k={k})");
            assert!(near(dy, y, 1e-6), "chained y == fwd[k] y (k={k})");
        }
    }

    /* -- 4. pure translation leaves the linear part alone - */
    #[test]
    fn pure_translation() {
        let mut p = defaults();
        p.rot = 0.0;
        p.scale = 1.0;
        p.off_x = 25.0;
        p.off_y = -10.0;
        let st = build_stack(&p);
        for (k, f) in st.fwd.iter().enumerate() {
            assert!(near(f.a, 1.0, 1e-12));
            assert!(near(f.d, 1.0, 1e-12));
            assert!(near(f.b, 0.0, 1e-12));
            assert!(near(f.c, 0.0, 1e-12));
            assert!(near(f.e, 25.0 * k as f64, 1e-9));
            assert!(near(f.f, -10.0 * k as f64, 1e-9));
        }
        /* The anchor must be irrelevant when there is no
        rotation or scale. */
        let mut p2 = p;
        p2.anchor_x = -999.0;
        p2.anchor_y = 4321.0;
        let st2 = build_stack(&p2);
        for k in 0..st.fwd.len() {
            assert!(near(st2.fwd[k].e, st.fwd[k].e, 1e-9));
            assert!(near(st2.fwd[k].f, st.fwd[k].f, 1e-9));
        }
    }

    /* -- 5. the anchor is a fixed point of rotate+scale --- */
    #[test]
    fn anchor_is_fixed_without_offset() {
        let mut p = defaults();
        p.off_x = 0.0;
        p.off_y = 0.0;
        let st = build_stack(&p);
        for f in &st.fwd {
            let (u, v) = f.apply(p.anchor_x, p.anchor_y);
            assert!(near(u, p.anchor_x, 1e-9));
            assert!(near(v, p.anchor_y, 1e-9));
        }
    }

    /* -- 6. singular scale is dropped, never NaN ---------- */
    #[test]
    fn scale_zero_drops_copies() {
        let mut p = defaults();
        p.scale = 0.0;
        p.op_start = 1.0;
        p.op_end = 1.0;
        let st = build_stack(&p);
        assert!(near(st.op[0], 1.0, 1e-12));
        for k in 1..st.op.len() {
            assert_eq!(st.op[k], 0.0, "collapsed copy {k} dropped");
        }
        for iv in &st.inv {
            let (u, v) = iv.apply(10.0, 20.0);
            assert!(u.is_finite() && v.is_finite());
        }
    }

    /* -- 7. copies clamping ------------------------------- */
    #[test]
    fn copies_clamp() {
        let mut p = defaults();
        p.copies = 999;
        assert_eq!(build_stack(&p).fwd.len(), COPIES_MAX as usize);
        p.copies = -3;
        assert_eq!(build_stack(&p).fwd.len(), 1);
        p.copies = 1;
        let st = build_stack(&p);
        assert_eq!(st.fwd.len(), 1);
        assert!(
            near(st.op[0], p.op_start, 1e-12),
            "single copy uses op_start"
        );
    }

    /* -- 8. bounds contain every mapped corner ------------ */
    #[test]
    fn bounds_contain_mapped_corners() {
        let mut p = defaults();
        p.scale = 1.1;
        let st = build_stack(&p);
        let b = bounds(&st.fwd, 0.0, 0.0, 640.0, 360.0);
        assert!(b[0] <= 0.0 && b[1] <= 0.0);
        assert!(b[2] >= 640.0 && b[3] >= 360.0);
        for f in &st.fwd {
            for (cx, cy) in [(0.0, 0.0), (640.0, 0.0), (0.0, 360.0), (640.0, 360.0)] {
                let (u, v) = f.apply(cx, cy);
                assert!(u >= b[0] - 1e-9 && u <= b[2] + 1e-9);
                assert!(v >= b[1] - 1e-9 && v <= b[3] + 1e-9);
            }
        }
        /* Identity-only: bounds are exactly the rect. */
        let mut q = defaults();
        q.copies = 1;
        let st = build_stack(&q);
        let b = bounds(&st.fwd, 0.0, 0.0, 640.0, 360.0);
        assert!(near(b[0], 0.0, 1e-12));
        assert!(near(b[3], 360.0, 1e-12));
    }

    /* -- 9. premultiplied "over" -------------------------- */
    #[test]
    fn over_compositing() {
        let mut acc = [0.0; 4];
        let opaque = [0.5, 0.25, 0.125, 1.0];
        over(opaque, &mut acc);
        assert!(near(acc[0], 0.5, 1e-12));
        assert!(near(acc[3], 1.0, 1e-12));

        /* An opaque layer hides whatever is behind it. */
        let mut acc2 = [1.0, 1.0, 1.0, 1.0];
        over(opaque, &mut acc2);
        assert!(near(acc2[0], 0.5, 1e-12));
        assert!(near(acc2[3], 1.0, 1e-12));

        /* Fully transparent contributes nothing. */
        let mut acc3 = [0.3, 0.4, 0.5, 0.6];
        over([0.0; 4], &mut acc3);
        assert!(near(acc3[0], 0.3, 1e-12));
        assert!(near(acc3[3], 0.6, 1e-12));

        /* Half coverage blends 50/50 (premultiplied: rgb
        already scaled). */
        let mut acc4 = [0.0, 1.0, 0.0, 1.0];
        over([0.5, 0.0, 0.0, 0.5], &mut acc4);
        assert!(near(acc4[0], 0.5, 1e-12));
        assert!(near(acc4[1], 0.5, 1e-12));
        assert!(near(acc4[3], 1.0, 1e-12));

        /* An out-of-range 32 bpc alpha must not invert the
        background. */
        let mut acc5 = [1.0, 1.0, 1.0, 1.0];
        over([4.0, 4.0, 4.0, 3.0], &mut acc5);
        assert!(near(acc5[0], 4.0, 1e-12));
    }

    /* -- 9b. front-to-back "under" == back-to-front "over"  */
    #[test]
    fn under_matches_over() {
        let mut stack = [[0.0f64; 4]; 6];
        for i in 0..6 {
            let a = 0.1 + 0.13 * i as f64;
            stack[i] = [0.9 * a, 0.4 * a, 0.1 * i as f64 * a, a];
        }
        let mut back_to_front = [0.0; 4];
        for i in (0..6).rev() {
            over(stack[i], &mut back_to_front);
        }
        let mut front_to_back = [0.0; 4];
        for i in 0..6 {
            under(stack[i], &mut front_to_back);
        }
        for c in 0..4 {
            assert!(near(front_to_back[c], back_to_front[c], 1e-9));
        }

        /* The early-out is only legal once coverage is
        saturated: an opaque front layer makes every layer
        behind it irrelevant. */
        let mut acc = [0.0; 4];
        under([0.2, 0.3, 0.4, 1.0], &mut acc);
        assert!(acc[3] >= OPAQUE_EPS);
        let before = acc;
        for i in 0..6 {
            under(stack[i], &mut acc);
        }
        for c in 0..4 {
            assert!(near(acc[c], before[c], 1e-12));
        }
    }

    /* -- 9c. accumulated alpha never escapes [0,1] -------- */
    #[test]
    fn out_of_range_alpha_cannot_escape() {
        let hot = [4.0, 4.0, 4.0, 3.0];
        let mut acc = [0.0; 4];
        under(hot, &mut acc);
        assert!(acc[3] <= 1.0);
        assert!(near(acc[0], 4.0, 1e-12), "overbright RGB survives");

        let mut acc2 = [0.0; 4];
        over(hot, &mut acc2);
        assert!(acc2[3] <= 1.0);
        assert!(near(acc2[0], 4.0, 1e-12));

        /* Saturated coverage hides everything behind it. */
        let before = acc;
        under([1.0, 1.0, 1.0, 1.0], &mut acc);
        for c in 0..4 {
            assert!(near(acc[c], before[c], 1e-12));
        }

        /* A negative alpha must not amplify the background
        either. */
        let mut acc3 = [0.5, 0.5, 0.5, 0.5];
        under([0.0, 0.0, 0.0, -2.0], &mut acc3);
        assert!(acc3[3] >= 0.0 && acc3[3] <= 1.0);
    }

    /* -- 9d. bounds stay finite at extreme scale ---------- */
    #[test]
    fn extreme_scale_bounds_stay_finite() {
        let mut p = defaults();
        p.copies = COPIES_MAX;
        p.scale = 10.0;
        let st = build_stack(&p);
        let b = bounds(&st.fwd, 0.0, 0.0, 1920.0, 1080.0);
        for v in b {
            assert!(!v.is_nan(), "forward bound is not NaN");
        }
        assert!(b[2] > 1920.0, "forward bound actually grew");
        let b = bounds(&st.inv, 0.0, 0.0, 1920.0, 1080.0);
        for v in b {
            assert!(!v.is_nan(), "inverse bound is not NaN");
        }
    }

    /* -- 10. determinism ---------------------------------- */
    #[test]
    fn build_is_deterministic() {
        let p = defaults();
        let a = build_stack(&p);
        let b = build_stack(&p);
        assert_eq!(a.fwd.len(), b.fwd.len());
        for k in 0..a.fwd.len() {
            assert_eq!(a.fwd[k], b.fwd[k], "bit-identical transform");
            assert_eq!(a.op[k], b.op[k], "bit-identical opacity");
        }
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

    #[test]
    fn single_copy_is_a_verbatim_copy() {
        let img = test_image();
        let mut s = defaults();
        s.copies = 1;
        s.rot = 0.7;
        s.scale = 0.3;
        s.off_x = -123.0;
        let out = render(s, &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn defaults_on_opaque_are_identity() {
        /* Copies Behind at full opacity: copy 0 covers
        every pixel, so an opaque frame passes through
        untouched — the stack only shows where the front
        copy is transparent. */
        let img = Image::new(
            4,
            3,
            (0..12).map(|i| [i as f32 / 12.0, 0.5, 0.25, 1.0]).collect(),
        );
        let mut s = Settings::default();
        s.anchor_x = 2.0;
        s.anchor_y = 1.5;
        let out = render(s, &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn stacking_order_and_offset() {
        /* A 6x1 opaque strip, two copies, +2 px offset,
        no rotation/scale: sampling is exact either way. */
        let img = Image::new(
            6,
            1,
            (0..6).map(|i| [i as f32 / 5.0, 0.0, 0.0, 1.0]).collect(),
        );
        let base = Settings {
            copies: 2,
            off_x: 2.0,
            off_y: 0.0,
            rot: 0.0,
            scale: 1.0,
            anchor_x: 3.0,
            anchor_y: 0.5,
            op_start: 1.0,
            op_end: 1.0,
            order: Stacking::Behind,
            sampling: Sampling::Nearest,
        };
        /* Behind: copy 0 is in front and opaque — nothing
        changes. */
        let out = render(base, &img);
        assert_eq!(out.pixels, img.pixels);
        /* In Front: the shifted copy leads; where it falls
        off the left edge, copy 0 shows through. */
        let out = render(
            Settings {
                order: Stacking::InFront,
                ..base
            },
            &img,
        );
        let want: Vec<[f32; 4]> = [0usize, 1, 0, 1, 2, 3]
            .iter()
            .map(|&i| img.pixels[i])
            .collect();
        assert_eq!(out.pixels, want);
    }

    #[test]
    fn opacity_ramp_composites_under() {
        /* One semi-transparent pixel, two coincident
        copies at opacities 1 and 1/2: premul red 1/2,
        then (1/2 * 1/2) of it behind — all dyadic, so
        the result is exact. */
        let img = Image::new(1, 1, vec![[1.0, 0.0, 0.0, 0.5]]);
        let s = Settings {
            copies: 2,
            off_x: 0.0,
            off_y: 0.0,
            op_start: 1.0,
            op_end: 0.5,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_eq!(out.pixels, vec![[1.0, 0.0, 0.0, 0.625]]);
    }

    #[test]
    fn region_render_equals_crop() {
        let (w, h) = (40usize, 30usize);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let a = if (x + y) % 7 == 0 { 0.4 } else { 1.0 };
                px.push([
                    (x as f32 / w as f32) * a,
                    (y as f32 / h as f32) * a,
                    0.3 * a,
                    a,
                ]);
            }
        }
        let img = Image::new(w, h, px);
        let s = Settings {
            copies: 6,
            off_x: 7.0,
            off_y: -3.0,
            rot: 0.3,
            scale: 0.9,
            anchor_x: 20.0,
            anchor_y: 15.0,
            op_start: 1.0,
            op_end: 0.3,
            order: Stacking::Behind,
            sampling: Sampling::Bilinear,
        };
        let full = render(s, &img);
        let region = Region {
            x: 5,
            y: 4,
            width: 20,
            height: 15,
        };
        let part = render_region(s, &img, region);
        assert_eq!(part.pixels, full.crop(region).pixels);

        /* The same render with the input sitting at a
        layer offset: pad the image with transparency and
        shift both the region and the origin. */
        let (pad_x, pad_y) = (3usize, 2usize);
        let mut big = Image::transparent(w + pad_x, h + pad_y);
        for y in 0..h {
            for x in 0..w {
                big.pixels[(y + pad_y) * big.width + (x + pad_x)] = img.pixels[y * w + x];
            }
        }
        let shifted = Region {
            x: region.x + pad_x,
            y: region.y + pad_y,
            width: region.width,
            height: region.height,
        };
        let part2 = render_region_at(s, &big, shifted, (-(pad_x as i32), -(pad_y as i32)));
        assert_eq!(part2.pixels, part.pixels);
    }

    #[test]
    fn worker_count_does_not_change_the_picture() {
        let img = test_image();
        let s = Settings {
            copies: 8,
            rot: 0.2,
            scale: 0.95,
            op_end: 0.4,
            ..defaults()
        };
        assert_eq!(
            render_with_workers(s, &img, 1).pixels,
            render_with_workers(s, &img, 4).pixels
        );
    }

    // -----------------------------------------------------------------
    // Checkout margins

    #[test]
    fn margins_for_a_single_copy_are_the_bilinear_pixel() {
        let mut s = Settings::default();
        s.copies = 1;
        s.rot = 0.9;
        s.scale = 0.5;
        let m = s.checkout_margins(Rect::new(0, 0, 1920, 1080));
        assert_eq!(
            m,
            EdgeMargins {
                left: 1,
                top: 1,
                right: 1,
                bottom: 1
            }
        );
    }

    #[test]
    fn margins_follow_the_offset_direction() {
        /* Five copies at +60 px: the inverse stack reads
        240 px further left and nowhere else. */
        let s = Settings {
            copies: 5,
            off_x: 60.0,
            off_y: 0.0,
            rot: 0.0,
            scale: 1.0,
            anchor_x: 960.0,
            anchor_y: 540.0,
            ..Settings::default()
        };
        let m = s.checkout_margins(Rect::new(0, 0, 1920, 1080));
        assert_eq!(m.left, 241);
        assert_eq!(m.right, 1);
        assert_eq!(m.top, 1);
        assert_eq!(m.bottom, 1);
        /* And the mirror image for a negative offset. */
        let s = Settings { off_x: -60.0, ..s };
        let m = s.checkout_margins(Rect::new(0, 0, 1920, 1080));
        assert_eq!(m.left, 1);
        assert_eq!(m.right, 241);
    }

    #[test]
    fn margins_cap_at_max_margin() {
        /* Scale 5% inverses grow the request by hundreds
        of thousands of pixels; every side caps. */
        let s = Settings {
            copies: 256,
            off_x: 0.0,
            off_y: 0.0,
            rot: 0.0,
            scale: 0.05,
            anchor_x: 960.0,
            anchor_y: 540.0,
            ..Settings::default()
        };
        let m = s.checkout_margins(Rect::new(0, 0, 1920, 1080));
        assert_eq!(
            m,
            EdgeMargins {
                left: MAX_MARGIN + 1,
                top: MAX_MARGIN + 1,
                right: MAX_MARGIN + 1,
                bottom: MAX_MARGIN + 1
            }
        );
    }

    #[test]
    fn sanitized_clamps_and_defaults() {
        let s = Settings {
            copies: 0,
            off_x: f64::NAN,
            scale: 99.0,
            rot: f64::INFINITY,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.copies, COPIES_MIN);
        assert_eq!(s.off_x, Settings::default().off_x);
        assert_eq!(s.scale, SCALE_MAX / 100.0);
        assert_eq!(s.rot, 0.0);
    }
}
