//! Anaflare core: an anamorphic lens flare simulated from the
//! frame's own bright sources — no textures, no stamps. A port of
//! the director-approved Python prototype `proto_anaflare.py`
//! (four tuning rounds; approved looks archived under
//! `test_image_archive/outputs/87_anaflare_proto/`).
//!
//! The pipeline, all of it derived from the input frame alone:
//!
//! 1. **Bright-pass.** Rec.709 luminance through a soft threshold
//!    (smoothstep over a 0.25 knee above the threshold) gives `bp`,
//!    the energy the virtual lens gets to work with.
//! 2. **Source detection.** Compact bright blobs with real local
//!    energy become "lights": score = local contrast (luminance
//!    minus its σ9 blur, clipped at 0) × a brightness weight
//!    (`(lum − 0.45) / 0.55` clipped), smoothed at σ3; greedy peaks
//!    at least 45 px apart, keeping peaks ≥ 18 % of the top score,
//!    each with `strength = score / top`. Detection runs on a
//!    quarter-resolution luminance (sigmas and the minimum
//!    distance scaled by the same factor) — the brief's sanctioned
//!    speed trade; the peak grid is therefore 4 px-quantised,
//!    which the soft flare shapes do not show.
//! 3. **The lens.** Each light produces, in a half-resolution
//!    flare buffer (ghosts and streaks are soft; the composite
//!    upsamples bilinearly):
//!    - a long **horizontal streak**: the light's own bright patch
//!      (±12 px) smeared horizontally — a wide soft body (σy 0.8)
//!      plus a thin bright core (σy 0.30, 1.7× longer) — under the
//!      blue anamorphic coating tint (0.55, 0.70, 1.25);
//!    - a soft vertically-elongated **halo** at the source (the
//!      anamorphic aperture's bokeh shape), radius 0.34 · base_r;
//!    - a train of **ghosts** along the optical axis (the line
//!      source → frame centre → beyond): ghost k sits at
//!      `centre + (centre − source) · f_k`, a soft ellipse
//!      (vertical radius = horizontal · Squeeze) with a faint rim,
//!      a spectral tint, distance attenuation `1 / (1 + 0.35 f_k)`
//!      and a fade when it lands close to its own source.
//!    `base_r = min(w, h) · 0.16` sets the flare's overall scale.
//! 4. **Composite.** `out = rgb + flare · Intensity`; alpha is the
//!    sanitised input alpha, passed through untouched.
//!
//! Gaussian blurs are separable 3-cascaded sliding-window box
//! blurs (the standard box approximation of a Gaussian; the
//! prototype used scipy's true Gaussian — the look matches, bit
//! equality with the prototype is not a goal). Box widths come
//! from the usual variance-matching formula, so cost is
//! independent of σ: the streak stays O(1) per pixel even at
//! Streak Length 100 %.
//!
//! The effect is **global**: a source anywhere affects the whole
//! frame, so [`render_region`] renders the full frame and crops.
//! Everything is fixed-order arithmetic over row-partitioned
//! buffers, so the output is bit-identical for any worker count.
//! A frame with no detected sources (or Intensity 0) comes out
//! bit-identical to the sanitised input — flare exactly 0.

// Index loops: iterator closures would not be inlined into the AVX2 kernels.
#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;

use ae_plugin_kit::image::sanitize;
use ae_plugin_kit::parallel::{
    new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

#[path = "effect_lanes.rs"]
mod lanes;
#[cfg(target_arch = "x86_64")]
use lanes::Avx2;
use lanes::{eight, flat, flat_mut, Frame, Lane, Pixel, Vector, ZERO};

// ---------------------------------------------------------------------------
// Parameters

/// Threshold (bright-pass), as a fraction.
pub const THRESHOLD_MIN: f32 = 0.0;
pub const THRESHOLD_MAX: f32 = 1.0;
/// Intensity (flare gain), as a multiple.
pub const INTENSITY_MIN: f32 = 0.0;
pub const INTENSITY_MAX: f32 = 10.0;

/// The slider's range end for Nsity Max (larger values can be typed in).
pub const SLIDER_INTENSITY_MAX: f32 = 3.0;
/// Streak Length, as a fraction.
pub const STREAK_LEN_MIN: f32 = 0.0;
pub const STREAK_LEN_MAX: f32 = 2.0;

/// The slider's range end for Ak Len Max (larger values can be typed in).
pub const SLIDER_STREAK_LEN_MAX: f32 = 1.0;
/// Streak Intensity, as a multiple.
pub const STREAK_INTENSITY_MIN: f32 = 0.0;
pub const STREAK_INTENSITY_MAX: f32 = 10.0;

/// The slider's range end for Ak Intensity Max (larger values can be typed in).
pub const SLIDER_STREAK_INTENSITY_MAX: f32 = 2.0;
/// Ghost Intensity, as a multiple.
pub const GHOST_INTENSITY_MIN: f32 = 0.0;
pub const GHOST_INTENSITY_MAX: f32 = 10.0;

/// The slider's range end for T Intensity Max (larger values can be typed in).
pub const SLIDER_GHOST_INTENSITY_MAX: f32 = 2.0;
/// Squeeze (ghost/halo vertical elongation), as a multiple.
pub const SQUEEZE_MIN: f32 = 1.0;
pub const SQUEEZE_MAX: f32 = 3.0;
/// Sources (maximum detected lights).
pub const SOURCES_MIN: i32 = 0;
pub const SOURCES_MAX: i32 = 32;

/// The slider's range end for Ces Max (larger values can be typed in).
pub const SLIDER_SOURCES_MAX: i32 = 8;

/// Core settings, in core units (fractions / multiples). The AE
/// boundary divides the percent sliders by 100 to get here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Bright-pass threshold (fraction); the soft knee spans
    /// 0.25 above it.
    pub threshold: f32,
    /// Overall flare gain (0–3).
    pub intensity: f32,
    /// Streak horizontal extent (fraction of the frame width).
    pub streak_len: f32,
    /// Streak gain (0–2).
    pub streak_intensity: f32,
    /// Ghost-train gain (0–2). The halo is not scaled by this.
    pub ghost_intensity: f32,
    /// Vertical elongation of ghosts and halo (1–3).
    pub squeeze: f32,
    /// Maximum number of detected light sources (1–8).
    pub sources: i32,
}

impl Default for Settings {
    fn default() -> Self {
        // Every default is exactly representable in f32, so the
        // host's f32-widened defaults equal these numbers exactly.
        Settings {
            threshold: 0.55,
            intensity: 1.0,
            streak_len: 0.55,
            streak_intensity: 1.0,
            ghost_intensity: 1.0,
            squeeze: 1.8,
            sources: 5,
        }
    }
}

impl Settings {
    /// Clamp every field to its valid range; a non-finite float
    /// field falls back to that field's default. Applied by
    /// [`render`] (and therefore at every host boundary that goes
    /// through it), so the AE glue, preview and FFI all share one
    /// sanitisation.
    pub fn sanitized(self) -> Settings {
        let d = Settings::default();
        Settings {
            threshold: sanitize(self.threshold, THRESHOLD_MIN, THRESHOLD_MAX, d.threshold),
            intensity: sanitize(self.intensity, INTENSITY_MIN, INTENSITY_MAX, d.intensity),
            streak_len: sanitize(
                self.streak_len,
                STREAK_LEN_MIN,
                STREAK_LEN_MAX,
                d.streak_len,
            ),
            streak_intensity: sanitize(
                self.streak_intensity,
                STREAK_INTENSITY_MIN,
                STREAK_INTENSITY_MAX,
                d.streak_intensity,
            ),
            ghost_intensity: sanitize(
                self.ghost_intensity,
                GHOST_INTENSITY_MIN,
                GHOST_INTENSITY_MAX,
                d.ghost_intensity,
            ),
            squeeze: sanitize(self.squeeze, SQUEEZE_MIN, SQUEEZE_MAX, d.squeeze),
            sources: self.sources.clamp(SOURCES_MIN, SOURCES_MAX),
        }
    }

    /// The effect is global: SmartPreRender must ask for the
    /// whole layer whatever was requested, so the margin is the
    /// layer itself (the diffusioncurves arrangement).
    pub fn margin(self, layer: (i32, i32)) -> (i32, i32) {
        (layer.0.max(0), layer.1.max(0))
    }
}

// ---------------------------------------------------------------------------
// Prototype constants (proto_anaflare.py, final tuned version)

/// Soft knee width above the bright-pass threshold.
const KNEE: f32 = 0.25;
/// Rec.709 luma weights (on the stored, non-linearised values —
/// the prototype works on display-referred frames).
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// Blue anamorphic coating tint on the streak.
const STREAK_TINT: [f32; 3] = [0.55, 0.70, 1.25];
/// Streak component gains: wide body, thin core, total.
const STREAK_BODY_GAIN: f32 = 0.8;
const STREAK_CORE_GAIN: f32 = 1.1;
const STREAK_TOTAL_GAIN: f32 = 2.4;
/// Streak sigmas (full-res): body σy, core σy, core σx multiple.
const STREAK_BODY_SIGMA_Y: f32 = 0.8;
const STREAK_CORE_SIGMA_Y: f32 = 0.30;
const STREAK_CORE_LEN_MUL: f32 = 1.7;
/// Half-size of the bright patch each source seeds its streak
/// with (full-res pixels).
const SEED_PATCH_R: f32 = 12.0;
/// Halo: radius as a fraction of base_r, gain, disc softness,
/// and the blue-white colour the source colour mixes toward.
const HALO_R_SCALE: f32 = 0.34;
const HALO_GAIN: f32 = 0.15;
const HALO_SOFT: f32 = 0.55;
const HALO_TINT: [f32; 3] = [0.6, 0.75, 1.0];
const HALO_SRC_MIX: f32 = 0.35;
/// Flare scale: base_r = min(w, h) · BASE_R_FRAC.
const BASE_R_FRAC: f32 = 0.16;
/// Ghost shape: disc weight, rim weight, rim inner radius,
/// disc softness, radius boost over the table's scale.
const GHOST_DISC_W: f32 = 0.42;
const GHOST_RIM_W: f32 = 0.30;
const GHOST_RIM_INNER: f32 = 0.78;
const GHOST_SOFT: f32 = 0.95;
const GHOST_R_BOOST: f32 = 1.2;
/// Ghost gain factor on top of the table strength, and the
/// distance attenuation `1 / (1 + GHOST_ATTEN · f)`.
const GHOST_GAIN: f32 = 0.5;
const GHOST_ATTEN: f32 = 0.35;
/// Tint desaturation toward white and source-colour mix.
const TINT_DESAT: f32 = 0.55;
const GHOST_SRC_MIX: f32 = 0.45;
/// The ghost train: (axis fraction f, radius scale, tint,
/// strength). Position = centre + (centre − source) · f.
const GHOSTS: [(f32, f32, [f32; 3], f32); 7] = [
    (0.15, 0.35, [0.45, 0.65, 1.00], 0.50),
    (0.35, 0.18, [1.00, 0.55, 0.35], 0.42),
    (0.60, 0.55, [0.40, 0.90, 0.80], 0.38),
    (1.00, 0.28, [0.65, 0.50, 1.00], 0.55),
    (1.45, 0.80, [0.35, 0.55, 1.00], 0.34),
    (2.10, 0.45, [1.00, 0.75, 0.40], 0.30),
    (3.00, 1.15, [0.50, 0.45, 0.95], 0.26),
];
/// Detection: luminance-contrast blur sigma and score-smoothing
/// sigma (full-res), brightness-weight ramp, peak minimum
/// distance (full-res px), keep fraction of the top score, and
/// the downsample factor detection runs at.
const DETECT_BLUR_SIGMA: f32 = 9.0;
const DETECT_SMOOTH_SIGMA: f32 = 3.0;
const DETECT_WEIGHT_LO: f32 = 0.45;
const DETECT_WEIGHT_HI: f32 = 0.55;
const DETECT_MIN_DIST: f32 = 45.0;
const DETECT_KEEP_FRAC: f32 = 0.18;
const DETECT_EPS: f32 = 1e-6;
const DETECT_DOWN: usize = 4;

// ---------------------------------------------------------------------------
// Small numeric helpers

fn smoothstep01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The three box widths whose cascade approximates a Gaussian of
/// the given sigma (variance matching; boxes are odd, ≥ 1). A
/// width-1 box is the identity, so callers skip it — a sigma below
/// ~0.45 therefore blurs (almost) not at all, which at the streak
/// core's σy is the intended hair-thin profile.
fn box_widths(sigma: f32) -> [usize; 3] {
    if !(sigma > 0.01) {
        return [1, 1, 1];
    }
    let w_ideal = (12.0 * sigma * sigma / 3.0 + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m = ((12.0 * sigma * sigma - 3.0 * (wl * wl) as f32 - 12.0 * wl as f32 - 9.0)
        / (-4.0 * wl as f32 - 4.0))
        .round()
        .clamp(0.0, 3.0) as usize;
    let mut widths = [wu; 3];
    widths[..m].fill(wl);
    widths
}

/// Compiles the kernel `$body` for AVX2 as well and picks one per call (a
/// call does a group of rows, so the check costs nothing).
macro_rules! dispatch {
    ($name:ident = $body:ident $(<$p:ident>)? ($($a:ident: $t:ty),* $(,)?)) => {
        fn $name$(<$p: Pixel>)?($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                #[target_feature(enable = "avx2")]
                fn avx2$(<$p: Pixel>)?($($a: $t),*) {
                    $body::<Avx2 $(, $p)?>($($a),*)
                }
                // SAFETY: AVX2 is present.
                return unsafe { avx2($($a),*) };
            }
            $body::<Lane $(, $p)?>($($a),*)
        }
    };
}

// ---------------------------------------------------------------------------
// Box blurs of many lines side by side (designed in
// blood/effects/87_anaflare/anaflare.blood)
//
// A running sum cannot be split along its line, so eight (or 24, or 32)
// lines run together, one position after the other.

/// One sliding-window box pass over `8 C` lines, edge-replicated. O(1) per
/// position whatever the width.
#[inline(always)]
fn box_line<V: Vector, const C: usize>(src: &[[Lane; C]], dst: &mut [[Lane; C]], width: usize) {
    let r = width / 2;
    let inv = V::splat(1.0 / width as f32);
    let last = src.len() - 1;
    let dst = &mut dst[..src.len()];
    let mut acc = [V::splat(0.0); C];
    for i in 0..2 * r + 1 {
        let v = &src[i.saturating_sub(r).min(last)];
        for c in 0..C {
            acc[c] = acc[c].add(V::load(&v[c]));
        }
    }
    for x in 0..=last {
        let enter = &src[(x + r + 1).min(last)];
        let leave = &src[x.saturating_sub(r)];
        for c in 0..C {
            acc[c].mul(inv).store(&mut dst[x][c]);
            acc[c] = acc[c].add(V::load(&enter[c]).sub(V::load(&leave[c])));
        }
    }
}

/// The box cascade over `a`, with `b` as working memory of the same length.
#[inline(always)]
fn boxes<V: Vector, const C: usize>(
    a: &mut Vec<[Lane; C]>,
    b: &mut Vec<[Lane; C]>,
    widths: [usize; 3],
) {
    for width in widths {
        if width > 1 {
            box_line::<V, C>(a, b, width);
            std::mem::swap(a, b);
        }
    }
}

/// Eight rows of `wide` lanes as lines of `n` positions.
#[inline(always)]
fn to_lines<V: Vector>(rows: [&[Lane]; 8], n: usize) -> Vec<[Lane; 1]> {
    let mut lines = vec![[ZERO]; n.next_multiple_of(8)];
    for (b, out) in lines.chunks_exact_mut(8).enumerate() {
        let mut m = [V::splat(0.0); 8];
        for i in 0..8 {
            m[i] = V::load(&rows[i][b]);
        }
        let m = V::transpose(m);
        for i in 0..8 {
            m[i].store(&mut out[i][0]);
        }
    }
    lines.truncate(n);
    lines
}

/// Lane `c` of `lines` back as the eight rows `put(row, block)`.
#[inline(always)]
fn to_rows<V: Vector, const C: usize>(
    lines: &[[Lane; C]],
    c: usize,
    out: &mut [Lane],
    place: impl Fn(usize, usize) -> usize,
) {
    for (b, lines) in lines.chunks(8).enumerate() {
        let mut m = [V::splat(0.0); 8];
        for i in 0..lines.len() {
            m[i] = V::load(&lines[i][c]);
        }
        let m = V::transpose(m);
        for i in 0..8 {
            m[i].store(&mut out[place(i, b)]);
        }
    }
}

// ---------------------------------------------------------------------------
// Source detection

/// A detected light: full-res position (on the 4 px detection
/// grid) and relative strength (top source = 1).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Source {
    x: f32,
    y: f32,
    strength: f32,
}

/// A column strip of the quarter-resolution planes: 32 pixels of a row.
type Strip = [Lane; 4];

/// The quarter-resolution luminance and its horizontal blur for (up to) eight
/// rows from `first`: `out` holds eight rows of the one, then of the other.
/// Every cell is the average of a 4x4 block in row-major order (partial
/// blocks at the edges average what exists).
#[inline(always)]
fn front<V: Vector, P: Pixel>(src: &Frame<P>, first: usize, widths: [usize; 3], out: &mut [Lane]) {
    let (w, h) = (src.w, src.h);
    let (dw, dh) = (w.div_ceil(DETECT_DOWN), h.div_ceil(DETECT_DOWN));
    let wide = out.len() / 16;
    let (small, blurred) = out.split_at_mut(8 * wide);
    small.fill(ZERO);
    for (dy, row) in (first..dh).zip(small.chunks_exact_mut(wide)) {
        let sy = dy * DETECT_DOWN;
        let y_end = (sy + DETECT_DOWN).min(h);
        let (blocks, _) = row.split_at_mut(w / 32);
        let count = V::splat((DETECT_DOWN * (y_end - sy)) as f32);
        for (b, cells) in blocks.iter_mut().enumerate() {
            let mut sum = V::splat(0.0);
            for y in sy..y_end {
                let mut l = [sum; 4];
                for i in 0..4 {
                    let [r, g, b, _] = P::read::<V>(&eight(src.row(y), b * 32 + i * 8));
                    l[i] = luma(r, g, b);
                }
                let l = V::every_fourth(l);
                for j in 0..4 {
                    sum = sum.add(l[j]);
                }
            }
            sum.div(count).in_order().store(cells);
        }
        for (dx, cell) in flat_mut(row)[..dw].iter_mut().enumerate().skip(w / 32 * 8) {
            let sx = dx * DETECT_DOWN;
            let x_end = (sx + DETECT_DOWN).min(w);
            let mut sum = 0.0f32;
            for y in sy..y_end {
                for p in &src.row(y)[sx..x_end] {
                    sum += pixel_luma(p.clean());
                }
            }
            *cell = sum / ((x_end - sx) * (y_end - sy)) as f32;
        }
    }
    let mut lines = to_lines::<V>(std::array::from_fn(|i| &small[i * wide..][..wide]), dw);
    let mut spare = lines.clone();
    boxes::<V, 1>(&mut lines, &mut spare, widths);
    blurred.fill(ZERO);
    to_rows::<V, 1>(&lines, 0, blurred, |row, b| row * wide + b);
}
dispatch!(front_rows = front<P>(
    src: &Frame<P>,
    first: usize,
    widths: [usize; 3],
    out: &mut [Lane],
));

#[inline(always)]
fn luma<V: Vector>(r: V, g: V, b: V) -> V {
    let rg = V::splat(LUMA[0]).mul(r).add(V::splat(LUMA[1]).mul(g));
    rg.add(V::splat(LUMA[2]).mul(b))
}

fn pixel_luma(p: [f32; 4]) -> f32 {
    LUMA[0] * p[0] + LUMA[1] * p[1] + LUMA[2] * p[2]
}

/// Finishes the blur of strip `s` (the columns) and scores it: local contrast
/// times a brightness weight.
#[inline(always)]
fn score<V: Vector>(rows: &[Lane], wide: usize, s: usize, widths: [usize; 3], out: &mut [Strip]) {
    let at = |y: usize, half: usize| (y / 8 * 16 + half * 8 + y % 8) * wide + s * 4;
    let mut blurred = vec![[ZERO; 4]; out.len()];
    for (y, v) in blurred.iter_mut().enumerate() {
        v.copy_from_slice(&rows[at(y, 1)..][..4]);
    }
    let mut spare = blurred.clone();
    boxes::<V, 4>(&mut blurred, &mut spare, widths);
    let (lo, hi) = (V::splat(DETECT_WEIGHT_LO), V::splat(DETECT_WEIGHT_HI));
    for (y, (out, b)) in out.iter_mut().zip(&blurred).enumerate() {
        let small = &rows[at(y, 0)..][..4];
        for c in 0..4 {
            let l = V::load(&small[c]);
            let weight = l.sub(lo).div(hi).clamp01();
            let contrast = l.sub(V::load(&b[c])).above_zero();
            contrast.mul(weight).store(&mut out[c]);
        }
    }
}
dispatch!(score_strip = score(rows: &[Lane], wide: usize, s: usize, widths: [usize; 3], out: &mut [Strip]));

/// Smooths eight rows of the score from `first`; `out` holds them as rows.
#[inline(always)]
fn smooth_across<V: Vector>(
    strips: &[Strip],
    (dw, dh): (usize, usize),
    first: usize,
    widths: [usize; 3],
    out: &mut [Lane],
) {
    let wide = out.len() / 8;
    let mut lines = vec![[ZERO]; dw.next_multiple_of(8)];
    let mut m = [V::splat(0.0); 8];
    for (b, out) in lines.chunks_exact_mut(8).enumerate() {
        for i in 0..8.min(dh - first) {
            m[i] = V::load(&strips[b / 4 * dh + first + i][b % 4]);
        }
        let m = V::transpose(m);
        for i in 0..8 {
            m[i].store(&mut out[i][0]);
        }
    }
    lines.truncate(dw);
    let mut spare = lines.clone();
    boxes::<V, 1>(&mut lines, &mut spare, widths);
    out.fill(ZERO);
    to_rows::<V, 1>(&lines, 0, out, |row, b| row * wide + b);
}
dispatch!(smooth_rows = smooth_across(
    strips: &[Strip],
    size: (usize, usize),
    first: usize,
    widths: [usize; 3],
    out: &mut [Lane],
));

/// The same down the columns of strip `s`.
#[inline(always)]
fn smooth_down<V: Vector>(
    rows: &[Lane],
    wide: usize,
    s: usize,
    widths: [usize; 3],
    out: &mut [Strip],
) {
    let mut lines = vec![[ZERO; 4]; out.len()];
    for (y, v) in lines.iter_mut().enumerate() {
        v.copy_from_slice(&rows[y * wide + s * 4..][..4]);
    }
    let mut spare = lines.clone();
    boxes::<V, 4>(&mut lines, &mut spare, widths);
    out.copy_from_slice(&lines);
}
dispatch!(smooth_strip = smooth_down(
    rows: &[Lane],
    wide: usize,
    s: usize,
    widths: [usize; 3],
    out: &mut [Strip],
));

/// The largest score of each row (NaN never counts).
#[inline(always)]
fn maxima<V: Vector>(strips: &[Strip], dh: usize, first: usize, out: &mut [f32]) {
    for (y, out) in (first..).zip(out) {
        let mut max = V::splat(f32::NEG_INFINITY);
        for strip in strips.chunks_exact(dh) {
            for c in 0..4 {
                max = V::load(&strip[y][c]).larger(max);
            }
        }
        let mut lane = ZERO;
        max.store(&mut lane);
        *out = lane.0.into_iter().fold(f32::NEG_INFINITY, f32::max);
    }
}
dispatch!(row_maxima = maxima(strips: &[Strip], dh: usize, first: usize, out: &mut [f32]));

/// Find the frame's light sources from its luminance,
/// following the prototype's scoring (see the module docs).
/// Runs on a quarter-resolution box-averaged luminance with the
/// sigmas and minimum distance scaled by the same factor.
fn detect_sources<P: Pixel>(src: &Frame<P>, max_sources: usize, workers: usize) -> Vec<Source> {
    let dw = src.w.div_ceil(DETECT_DOWN);
    let dh = src.h.div_ceil(DETECT_DOWN);
    let scale = DETECT_DOWN as f32;
    let blur = box_widths(DETECT_BLUR_SIGMA / scale);
    let smooth = box_widths(DETECT_SMOOTH_SIGMA / scale);
    let strips = dw.div_ceil(32);
    let wide = strips * 4;
    let groups = dh.div_ceil(8);
    // The passes over the small planes take microseconds.
    let few = workers.min(1 + dw * dh / 32_768);
    // SAFETY (all four): the kernels write every lane they are given.
    let rows: Vec<Lane> = unsafe {
        new_rows(groups * 16 * wide, 16 * wide, 1, workers, |g, out| {
            front_rows(src, g * 8, blur, out)
        })
    };
    let score: Vec<Strip> = unsafe {
        new_rows(strips * dh, dh, 1, few, |s, out| {
            score_strip(&rows, wide, s, blur, out)
        })
    };
    let rows: Vec<Lane> = unsafe {
        new_rows(groups * 8 * wide, 8 * wide, 1, few, |g, out| {
            smooth_rows(&score, (dw, dh), g * 8, smooth, out)
        })
    };
    let mut score: Vec<Strip> = unsafe {
        new_rows(strips * dh, dh, 1, few, |s, out| {
            smooth_strip(&rows, wide, s, smooth, out)
        })
    };
    let mut best = vec![0.0f32; dh];
    row_maxima(&score, dh, 0, &mut best);
    let top = best.iter().fold(0.0f32, |a, &b| a.max(b));
    if !(top > DETECT_EPS) {
        return Vec::new();
    }
    // Greedy peaks: take the strongest remaining score, blank a
    // disc of the minimum distance around it, repeat. The first
    // of any tied maxima in row-major order counts. Only the
    // rows a disc touches get a new maximum.
    let min_d = DETECT_MIN_DIST / scale;
    let min_d2 = min_d * min_d;
    let rad = min_d.ceil() as i32;
    let mut sources = Vec::new();
    for _ in 0..max_sources {
        let (mut py, mut best_v) = (0usize, f32::NEG_INFINITY);
        for (y, &v) in best.iter().enumerate() {
            if v > best_v {
                best_v = v;
                py = y;
            }
        }
        if !(best_v > DETECT_KEEP_FRAC * top) {
            break;
        }
        let px = (0..dw)
            .find(|x| score[x / 32 * dh + py][x / 8 % 4].0[x % 8] == best_v)
            .expect("the maximum of the row");
        sources.push(Source {
            x: (px * DETECT_DOWN) as f32,
            y: (py * DETECT_DOWN) as f32,
            strength: best_v / top,
        });
        let (y0, y1) = (
            (py as i32 - rad).max(0),
            (py as i32 + rad).min(dh as i32 - 1),
        );
        for yy in y0..=y1 {
            for xx in (px as i32 - rad).max(0)..=(px as i32 + rad).min(dw as i32 - 1) {
                let ddx = xx - px as i32;
                let ddy = yy - py as i32;
                if (ddx * ddx + ddy * ddy) as f32 <= min_d2 {
                    let x = xx as usize;
                    score[x / 32 * dh + yy as usize][x / 8 % 4].0[x % 8] = 0.0;
                }
            }
        }
        row_maxima(
            &score,
            dh,
            y0 as usize,
            &mut best[y0 as usize..=y1 as usize],
        );
    }
    sources
}

// ---------------------------------------------------------------------------
// Flare construction (half resolution)

/// The bright-pass of one pixel. Only the streak seeds and the
/// source colours need it.
fn bright<P: Pixel>(s: &Settings, src: &Frame<P>, x: usize, y: usize) -> [f32; 3] {
    let p = src.row(y)[x].clean();
    let weight = smoothstep01((pixel_luma(p) - s.threshold) / KNEE);
    [p[0] * weight, p[1] * weight, p[2] * weight]
}

/// The rows of the flare that carry streaks.
struct Streaks {
    /// Row of the half-resolution flare -> row of `data`.
    at: Vec<Option<usize>>,
    /// R, G, B planes of each row.
    data: Vec<Lane>,
}

/// The finished streaks of eight rows from their seeds: a wide body plus a
/// thin core, 1.7 times as long.
#[inline(always)]
fn smear<V: Vector>(
    seeds: Vec<[Lane; 3]>,
    body: [usize; 3],
    core: [usize; 3],
    gain: f32,
    out: &mut [Lane],
) {
    let wide = seeds.len().div_ceil(8);
    let mut spare = seeds.clone();
    let mut a = seeds.clone();
    boxes::<V, 3>(&mut a, &mut spare, body);
    let mut b = seeds;
    boxes::<V, 3>(&mut b, &mut spare, core);
    let gain = V::splat(gain);
    let (body, core) = (V::splat(STREAK_BODY_GAIN), V::splat(STREAK_CORE_GAIN));
    for (a, b) in a.iter_mut().zip(&b) {
        for c in 0..3 {
            let v = V::load(&a[c]).mul(body).add(V::load(&b[c]).mul(core));
            let v = v.mul(V::splat(STREAK_TINT[c])).mul(gain);
            V::splat(0.0).add(v).store(&mut a[c]);
        }
    }
    for c in 0..3 {
        to_rows::<V, 3>(&a, c, out, |row, b| (row * 3 + c) * wide + b);
    }
}
dispatch!(smear_rows = smear(
    seeds: Vec<[Lane; 3]>,
    body: [usize; 3],
    core: [usize; 3],
    gain: f32,
    out: &mut [Lane],
));

/// Streak: every source seeds its own bright patch, then one shared pair of
/// horizontal smears (the prototype blurs the summed seed field, which is
/// what makes close sources merge into one continuous streak). The vertical
/// sigmas are sub-half-pixel at half resolution, where the box cascade is
/// the identity, so the energy never leaves the rows of the patches.
fn streaks<P: Pixel>(s: &Settings, src: &Frame<P>, sources: &[Source], workers: usize) -> Streaks {
    let (w, h) = (src.w, src.h);
    let (fw, fh) = (w.div_ceil(2), h.div_ceil(2));
    let mut at = vec![None; fh];
    if !(s.streak_intensity > 0.0) {
        return Streaks {
            at,
            data: Vec::new(),
        };
    }
    let pr = (SEED_PATCH_R * 0.5).round() as i32; // 12 px full-res → 6
    let patch = |v: f32, n: usize| {
        let c = (v * 0.5) as i32;
        (c - pr).max(0) as usize..((c + pr).min(n as i32 - 1) + 1) as usize
    };
    for source in sources {
        at[patch(source.y, fh)].fill(Some(0));
    }
    let mut rows = Vec::new();
    for (y, at) in at.iter_mut().enumerate() {
        if let Some(at) = at {
            *at = rows.len();
            rows.push(y);
        }
    }
    let sx_full = (w as f32 * s.streak_len / 6.0).max(2.0);
    let gain = STREAK_TOTAL_GAIN * s.streak_intensity;
    let body = box_widths(sx_full * 0.5);
    let core = box_widths(sx_full * STREAK_CORE_LEN_MUL * 0.5);
    let row = 3 * fw.div_ceil(8);
    // SAFETY: `smear_rows` writes eight whole rows.
    let data = unsafe {
        let len = rows.len().next_multiple_of(8) * row;
        new_rows(len, 8 * row, 1, workers, |g, out| {
            let mut seeds = vec![[ZERO; 3]; fw];
            for (i, &yy) in rows[g * 8..].iter().take(8).enumerate() {
                for source in sources.iter().filter(|v| patch(v.y, fh).contains(&yy)) {
                    for xx in patch(source.x, fw) {
                        // Half-res bright-pass: 2×2 box average (partial at
                        // edges).
                        let mut sum = [0.0f32; 3];
                        let (y_end, x_end) = ((yy * 2 + 2).min(h), (xx * 2 + 2).min(w));
                        for y in yy * 2..y_end {
                            for x in xx * 2..x_end {
                                let v = bright(s, src, x, y);
                                for c in 0..3 {
                                    sum[c] += v[c];
                                }
                            }
                        }
                        let n = ((x_end - xx * 2) * (y_end - yy * 2)) as f32;
                        for c in 0..3 {
                            seeds[xx][c].0[i] += sum[c] / n * source.strength;
                        }
                    }
                }
            }
            smear_rows(seeds, body, core, gain, out)
        })
    };
    Streaks { at, data }
}

/// A soft ellipse of the flare: the halo, or a ghost with its rim. The disc
/// is 1 inside, smoothstepping with the transition width `soft` to 0 at
/// normalised distance 1.
struct Shape {
    cx: f32,
    cy: f32,
    /// Half axes.
    rx: f32,
    ry: f32,
    soft: f32,
    /// Half axes of the disc cut out of a ghost's rim.
    inner: Option<(f32, f32)>,
    colour: [f32; 3],
    gain: f32,
}

/// Halo + ghost train per source, in the order they are added.
fn shapes<P: Pixel>(s: &Settings, src: &Frame<P>, sources: &[Source]) -> Vec<Shape> {
    let (w, h) = (src.w, src.h);
    let (fw, fh) = (w.div_ceil(2), h.div_ceil(2));
    let base_r_h = (w.min(h) as f32 * BASE_R_FRAC) * 0.5;
    let cxh = w as f32 * 0.25;
    let cyh = h as f32 * 0.25;
    let mut shapes = Vec::new();
    for source in sources {
        // Source colour: bright-pass at the source pixel,
        // normalised by its max (the prototype's `col`).
        let mut col = bright(s, src, source.x as usize, source.y as usize);
        let m = col[0].max(col[1]).max(col[2]);
        if m > DETECT_EPS {
            col = [col[0] / m, col[1] / m, col[2] / m];
        }
        let sxh = source.x * 0.5;
        let syh = source.y * 0.5;
        // Halo: the anamorphic aperture's bokeh at the source.
        let halo_r = base_r_h * HALO_R_SCALE;
        shapes.push(Shape {
            cx: sxh,
            cy: syh,
            rx: halo_r.max(0.5),
            ry: (halo_r * s.squeeze).max(0.5),
            soft: HALO_SOFT,
            inner: None,
            colour: [0, 1, 2].map(|c| col[c] * HALO_SRC_MIX + HALO_TINT[c] * (1.0 - HALO_SRC_MIX)),
            gain: HALO_GAIN * source.strength,
        });
        // Ghost train along the optical axis.
        if !(s.ghost_intensity > 0.0) {
            continue;
        }
        let vx = cxh - sxh;
        let vy = cyh - syh;
        for &(f, rscale, tint, gstr) in &GHOSTS {
            let gx = cxh + vx * f;
            let gy = cyh + vy * f;
            if gx < -base_r_h
                || gx >= fw as f32 + base_r_h
                || gy < -base_r_h
                || gy >= fh as f32 + base_r_h
            {
                continue;
            }
            let r = base_r_h * rscale * GHOST_R_BOOST;
            let ry = r * s.squeeze;
            let near =
                ((gx - sxh) * (gx - sxh) + (gy - syh) * (gy - syh)).sqrt() / base_r_h.max(1e-6);
            let atten = (1.0 / (1.0 + GHOST_ATTEN * f)) * ((near - 0.35) / 0.65).clamp(0.15, 1.0);
            shapes.push(Shape {
                cx: gx,
                cy: gy,
                rx: r.max(0.5),
                ry: ry.max(0.5),
                soft: GHOST_SOFT,
                inner: Some((
                    (r * GHOST_RIM_INNER).max(0.5),
                    (ry * GHOST_RIM_INNER).max(0.5),
                )),
                colour: [0, 1, 2].map(|c| {
                    (tint[c] * TINT_DESAT + (1.0 - TINT_DESAT))
                        * (col[c] * GHOST_SRC_MIX + (1.0 - GHOST_SRC_MIX))
                }),
                gain: gstr * GHOST_GAIN * s.ghost_intensity * source.strength * atten,
            });
        }
    }
    shapes
}

/// The disc at a squared normalised distance.
#[inline(always)]
fn disc<V: Vector>(d2: V, soft: V) -> V {
    let t = V::splat(1.0).sub(d2.sqrt()).div(soft).clamp01();
    t.mul(t).mul(V::splat(3.0).sub(V::splat(2.0).mul(t)))
}

/// The blocks of eight columns where an ellipse can be above 0 in a row at
/// normalised height `dy` from its centre. A little too many, for what the
/// disc rounds up to a distance below 1.
fn reach(cx: f32, rx: f32, dy: f32, fw: usize) -> std::ops::Range<usize> {
    let rest = 1.0 - dy * dy;
    if !(rest > 0.0) {
        return 0..0;
    }
    let half = rx * rest.sqrt() + 2.0 + rx * 1e-3;
    let lo = (cx - half).floor().max(0.0) as usize / 8;
    let hi = (cx + half).ceil();
    if hi < 0.0 {
        return 0..0;
    }
    let hi = (hi as usize).min(fw - 1) / 8 + 1;
    lo.min(hi)..hi
}

/// Adds the part of a shape in the given blocks of row `yy`. `KIND` 0 is the
/// halo, 1 a ghost outside of the disc cut out of its rim, 2 one inside.
#[inline(always)]
fn add_blocks<V: Vector, const KIND: usize>(
    s: &Shape,
    yy: f32,
    blocks: std::ops::Range<usize>,
    flare: &mut [Lane],
) {
    let (irx, cx, soft) = (V::splat(1.0 / s.rx), V::splat(s.cx), V::splat(s.soft));
    let dy = (yy - s.cy) / s.ry;
    let dy2 = V::splat(dy * dy);
    let (rx, ry) = s.inner.unwrap_or((1.0, 1.0));
    let (iirx, idy) = (V::splat(1.0 / rx), (yy - s.cy) / ry);
    let idy2 = V::splat(idy * idy);
    let colour = [
        V::splat(s.colour[0]),
        V::splat(s.colour[1]),
        V::splat(s.colour[2]),
    ];
    let gain = V::splat(s.gain);
    let ramp = V::load(&Lane([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]));
    let wide = flare.len() / 3;
    let (r, rest) = flare.split_at_mut(wide);
    let (g, b) = rest.split_at_mut(wide);
    let planes = [
        &mut r[blocks.clone()],
        &mut g[blocks.clone()],
        &mut b[blocks.clone()],
    ];
    for i in 0..blocks.len() {
        let x = V::splat(((blocks.start + i) * 8) as f32).add(ramp).sub(cx);
        let dx = x.mul(irx);
        let d = disc(dx.mul(dx).add(dy2), soft);
        let shape = if KIND == 0 {
            d
        } else {
            let rim = if KIND == 1 {
                d.clamp01()
            } else {
                let dx = x.mul(iirx);
                d.sub(disc(dx.mul(dx).add(idy2), soft)).clamp01()
            };
            d.mul(V::splat(GHOST_DISC_W))
                .add(rim.mul(V::splat(GHOST_RIM_W)))
        };
        for c in 0..3 {
            // Nothing where the disc is 0, even for an infinite colour.
            let v = shape.mul(colour[c]).mul(gain).where_positive(d);
            let cell = &mut planes[c][i];
            V::load(cell).add(v).store(cell);
        }
    }
}

/// Adds row `yy` of a shape and returns the blocks it touched.
#[inline(always)]
fn add_shape<V: Vector>(
    s: &Shape,
    yy: usize,
    fw: usize,
    flare: &mut [Lane],
) -> std::ops::Range<usize> {
    let yy = yy as f32;
    let all = reach(s.cx, s.rx, (yy - s.cy) / s.ry, fw);
    let Some((rx, ry)) = s.inner else {
        add_blocks::<V, 0>(s, yy, all.clone(), flare);
        return all;
    };
    // The inner disc is exactly 0 beyond its own reach.
    let inner = reach(s.cx, rx, (yy - s.cy) / ry, fw);
    let lo = inner.start.clamp(all.start, all.end);
    let hi = inner.end.clamp(lo, all.end);
    add_blocks::<V, 1>(s, yy, all.start..lo, flare);
    add_blocks::<V, 2>(s, yy, lo..hi, flare);
    add_blocks::<V, 1>(s, yy, hi..all.end, flare);
    all
}

// ---------------------------------------------------------------------------
// Render

/// What the last pass needs besides the source.
struct Flare {
    fw: usize,
    fh: usize,
    streaks: Streaks,
    shapes: Vec<Shape>,
    /// For each output column (and up to seven repeated ones) the flare
    /// columns it lies between and the weight of the right one.
    left: Vec<i32>,
    right: Vec<i32>,
    tx: Vec<f32>,
}

/// One row of the flare at full width.
struct Wide {
    /// The flare row it holds.
    row: usize,
    /// Blocks of eight output columns that are not 0.
    blocks: std::ops::Range<usize>,
    /// R, G, B planes.
    data: Vec<Lane>,
}

impl Flare {
    /// The columns depend only on x, so they are computed once.
    fn new<P: Pixel>(s: &Settings, src: &Frame<P>, sources: &[Source], workers: usize) -> Self {
        let (w, h) = (src.w, src.h);
        let (fw, fh) = (w.div_ceil(2), h.div_ceil(2));
        let scale = fw as f32 / w as f32;
        let n = w.next_multiple_of(8);
        let (mut left, mut right, mut tx) = (vec![0; n], vec![0; n], vec![0.0; n]);
        for x in 0..n {
            let fx = ((x.min(w - 1) as f32 + 0.5) * scale - 0.5).clamp(0.0, (fw - 1) as f32);
            let xa = fx.floor() as usize;
            left[x] = xa as i32;
            right[x] = (xa + 1).min(fw - 1) as i32;
            tx[x] = fx - xa as f32;
        }
        Flare {
            fw,
            fh,
            streaks: streaks(s, src, sources, workers),
            shapes: shapes(s, src, sources),
            left,
            right,
            tx,
        }
    }

    /// Renders row `row` of the flare, stretched to the output's width.
    /// `line` is working memory: three planes with a spare block before and
    /// after each.
    #[inline(always)]
    fn stretch<V: Vector>(&self, w: usize, row: usize, line: &mut [Lane], out: &mut Wide) {
        let fw = self.fw;
        let wide = fw.div_ceil(8);
        let plane = wide + 2;
        // The shapes need the three planes evenly spaced, no more.
        let body = &mut line[1..1 + 3 * plane];
        body.fill(ZERO);
        let mut span = 0..0;
        if let Some(i) = self.streaks.at[row] {
            for c in 0..3 {
                let data = &self.streaks.data[(i * 3 + c) * wide..][..wide];
                body[c * plane..][..wide].copy_from_slice(data);
            }
            span = 0..wide;
        }
        for s in &self.shapes {
            let b = add_shape::<V>(s, row, fw, body);
            if !b.is_empty() {
                span = if span.is_empty() {
                    b
                } else {
                    span.start.min(b.start)..span.end.max(b.end)
                };
            }
        }
        out.row = row;
        out.blocks = 0..0;
        if span.is_empty() {
            return;
        }
        // Output columns with a tap in the span, in pairs of blocks.
        let (f0, f1) = (span.start as i32 * 8, span.end as i32 * 8);
        let x0 = self.right[..w].partition_point(|&x| x < f0) / 16;
        let x1 = self.left[..w].partition_point(|&x| x < f1).div_ceil(16);
        let len = out.data.len() / 3;
        for (c, out) in out.data.chunks_exact_mut(len).enumerate() {
            let flare = flat(&line[c * plane..][..plane]);
            // Columns beside the span may hold older rows.
            out[..x0 * 2].fill(ZERO);
            out[x1 * 2..].fill(ZERO);
            if fw * 2 == w {
                // Every flare column gives two, a quarter to its left and
                // to its right.
                let (near, far) = (V::splat(0.75), V::splat(0.25));
                for b in x0..x1 {
                    let mid = V::load_at(flare, 8 + b * 8).mul(near);
                    let even = V::load_at(flare, 7 + b * 8).mul(far).add(mid);
                    let odd = mid.add(V::load_at(flare, 9 + b * 8).mul(far));
                    let v = even.interleave(odd);
                    v[0].store(&mut out[b * 2]);
                    v[1].store(&mut out[b * 2 + 1]);
                }
                // The outer half pixels lie on the edge; the other tap
                // still counts when it is infinite.
                if x0 == 0 {
                    out[0].0[0] = flare[8] * 1.0 + flare[8 + 1.min(fw - 1)] * 0.0;
                }
                if x1 * 16 >= w {
                    let edge = flare[8 + fw - 1];
                    flat_mut(out)[w - 1] = edge * 1.0 + edge * 0.0;
                }
            } else {
                let one = V::splat(1.0);
                let flare = &flare[8..8 + fw];
                for b in x0 * 2..(x1 * 2).min(self.tx.len() / 8) {
                    let at = |v: &[i32]| -> [i32; 8] { v[b * 8..][..8].try_into().unwrap() };
                    let tx = V::load_at(&self.tx, b * 8);
                    let left = V::gather(flare, &at(&self.left)).mul(one.sub(tx));
                    let right = V::gather(flare, &at(&self.right)).mul(tx);
                    left.add(right).store(&mut out[b]);
                }
            }
        }
        out.blocks = x0 * 2..(x1 * 2).min(w.div_ceil(8));
    }
}

/// Composite: out = clean + bilinear(flare) · intensity, for whole rows from
/// `y0`. The flare is rendered row by row right before it is used.
#[inline(always)]
fn composite<V: Vector, P: Pixel>(
    src: &Frame<P>,
    flare: &Flare,
    intensity: f32,
    y0: usize,
    pitch: usize,
    out: &mut [P],
) {
    let (w, h) = (src.w, src.h);
    let (fw, fh) = (flare.fw, flare.fh);
    let scale = fh as f32 / h as f32;
    let mut line = vec![ZERO; 3 * (fw.div_ceil(8) + 2) + 2];
    let len = 3 * w.div_ceil(16) * 2;
    let mut rows: [Wide; 2] = std::array::from_fn(|_| Wide {
        row: usize::MAX,
        blocks: 0..0,
        data: vec![ZERO; len],
    });
    let len = len / 3;
    let intensity = V::splat(intensity);
    for (y, out) in (y0..h).zip(out.chunks_mut(pitch)) {
        let fy = ((y as f32 + 0.5) * scale - 0.5).clamp(0.0, (fh - 1) as f32);
        let ya = fy.floor() as usize;
        let yb = (ya + 1).min(fh - 1);
        let ty = fy - ya as f32;
        for row in [ya, yb] {
            if rows[row % 2].row != row {
                flare.stretch::<V>(w, row, &mut line, &mut rows[row % 2]);
            }
        }
        let (a, b) = (&rows[ya % 2], &rows[yb % 2]);
        let span = match (a.blocks.is_empty(), b.blocks.is_empty()) {
            (true, true) => 0..0,
            (true, false) => b.blocks.clone(),
            (false, true) => a.blocks.clone(),
            _ => a.blocks.start.min(b.blocks.start)..a.blocks.end.max(b.blocks.end),
        };
        let src = src.row(y);
        let out = &mut out[..w];
        // Without flare the pixels stay.
        let (lo, hi) = (span.start * 8, (span.end * 8).min(w));
        for (o, p) in out[..lo].iter_mut().zip(&src[..lo]) {
            *o = p.unlit();
        }
        for (o, p) in out[hi..].iter_mut().zip(&src[hi..]) {
            *o = p.unlit();
        }
        let (top, bottom) = (V::splat(1.0 - ty), V::splat(ty));
        let zero = ZERO;
        for block in span {
            let px = eight(src, block * 8);
            let mut v = P::read::<V>(&px);
            for c in 0..3 {
                // A row without flare holds something else.
                let take = |r: &Wide| -> V {
                    V::load(if r.blocks.is_empty() {
                        &zero
                    } else {
                        &r.data[c * len + block]
                    })
                };
                let f = take(a).mul(top).add(take(b).mul(bottom));
                v[c] = v[c].add(f.mul(intensity));
            }
            match out[block * 8..].first_chunk_mut::<8>() {
                Some(out) => P::write(v, &px, out),
                None => {
                    let mut last = px;
                    P::write(v, &px, &mut last);
                    let out = &mut out[block * 8..];
                    out.copy_from_slice(&last[..out.len()]);
                }
            }
        }
    }
}
dispatch!(composite_rows = composite<P>(
    src: &Frame<P>,
    flare: &Flare,
    intensity: f32,
    y0: usize,
    pitch: usize,
    out: &mut [P],
));

fn workers_for_frame(w: usize, h: usize) -> usize {
    workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS)
}

/// Finds the lights of `src` and returns the function that writes whole
/// output rows, `pitch` pixels apart, from a given one.
fn prepare<'a, P: Pixel>(
    settings: Settings,
    src: &'a Frame<'a, P>,
    pitch: usize,
    workers: usize,
) -> impl Fn(usize, &mut [P]) + Sync + 'a {
    let s = settings.sanitized();
    // Intensity 0 or no lights: the flare is exactly 0.
    let sources = if s.intensity == 0.0 || s.sources == 0 {
        Vec::new()
    } else {
        detect_sources(src, s.sources as usize, workers)
    };
    let flare = (!sources.is_empty()).then(|| Flare::new(&s, src, &sources, workers));
    move |y0, out| match &flare {
        Some(flare) => composite_rows(src, flare, s.intensity, y0, pitch, out),
        None => {
            for (y, out) in (y0..src.h).zip(out.chunks_mut(pitch)) {
                for (o, p) in out[..src.w].iter_mut().zip(src.row(y)) {
                    *o = p.copied();
                }
            }
        }
    }
}

/// Rows a worker takes at a time. Every block renders the flare rows at its
/// ends again.
fn block_rows(h: usize, workers: usize) -> usize {
    (h / (workers * 4)).clamp(16, 64)
}

/// Render the effect at the kit's worker decision.
pub fn render(settings: Settings, input: &Image) -> Image {
    render_with_workers(
        settings,
        input,
        workers_for_frame(input.width, input.height),
    )
}

/// Render with an explicit worker count (the preview's timing
/// sweep and the worker-invariance tests use this; the output is
/// bit-identical for every count).
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    let src = Frame::from(input);
    let rows = prepare(settings, &src, w, workers);
    // SAFETY: every pixel of the rows is written, none is read.
    let pixels = unsafe { new_rows(w * h, w, block_rows(h, workers), workers, rows) };
    Image::new(w, h, pixels)
}

/// [`render`] from a premultiplied BGRA8 frame to another one, without
/// images in between: the bytes that `decode_bgra8`, [`render`] and
/// `encode_bgra8` would give. Strides count pixels.
pub fn render_bgra8(
    settings: Settings,
    (w, h): (usize, usize),
    input: &[[u8; 4]],
    in_stride: usize,
    out: &mut [[u8; 4]],
    out_stride: usize,
) {
    let workers = workers_for_frame(w, h);
    let src = Frame {
        data: input,
        stride: in_stride,
        w,
        h,
    };
    let rows = prepare(settings, &src, out_stride, workers);
    par_rows(out, out_stride, block_rows(h, workers), workers, rows);
}

/// Render the requested region of the output. The effect is
/// global, so this renders the full frame from the full input
/// and crops — the region always sees the whole layer's lights.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render(settings, input).crop(region)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize, px: [f32; 4]) -> Image {
        Image::new(w, h, vec![px; w * h])
    }

    fn set_block(img: &mut Image, cx: usize, cy: usize, half: usize, px: [f32; 4]) {
        for y in cy.saturating_sub(half)..=(cy + half).min(img.height - 1) {
            for x in cx.saturating_sub(half)..=(cx + half).min(img.width - 1) {
                img.pixels[y * img.width + x] = px;
            }
        }
    }

    fn at(img: &Image, x: usize, y: usize) -> [f32; 4] {
        img.pixels[y * img.width + x]
    }

    #[test]
    fn defaults_are_the_briefs() {
        let d = Settings::default();
        assert_eq!(d.threshold, 0.55);
        assert_eq!(d.intensity, 1.0);
        assert_eq!(d.streak_len, 0.55);
        assert_eq!(d.streak_intensity, 1.0);
        assert_eq!(d.ghost_intensity, 1.0);
        assert_eq!(d.squeeze, 1.8);
        assert_eq!(d.sources, 5);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            threshold: f32::NAN,
            intensity: 99.0,
            streak_len: -1.0,
            streak_intensity: f32::INFINITY,
            ghost_intensity: 1.5,
            squeeze: 0.5,
            sources: 42,
        }
        .sanitized();
        assert_eq!(s.threshold, 0.55);
        assert_eq!(s.intensity, INTENSITY_MAX);
        assert_eq!(s.streak_len, 0.0);
        assert_eq!(s.streak_intensity, 1.0);
        assert_eq!(s.ghost_intensity, 1.5);
        assert_eq!(s.squeeze, SQUEEZE_MIN);
        assert_eq!(s.sources, SOURCES_MAX);
    }

    #[test]
    fn box_widths_match_variance_targets() {
        // Width-1 boxes are identity: sub-half-pixel sigmas blur
        // (almost) not at all.
        assert_eq!(box_widths(0.15), [1, 1, 1]);
        assert_eq!(box_widths(0.0), [1, 1, 1]);
        // Larger sigmas pick odd widths whose summed box variance
        // (b² − 1)/12 lands near σ².
        for sigma in [0.75f32, 2.25, 9.0, 80.0, 272.0] {
            let ws = box_widths(sigma);
            assert!(
                ws.iter().all(|b| b % 2 == 1 && *b >= 1),
                "sigma {sigma}: {ws:?}"
            );
            let var: f32 = ws.iter().map(|b| (b * b - 1) as f32 / 12.0).sum();
            assert!(
                (var - sigma * sigma).abs() <= (sigma * sigma).max(1.0) * 0.35,
                "sigma {sigma}: variance {var} vs {}",
                sigma * sigma
            );
        }
    }

    #[test]
    fn dark_frame_without_sources_is_identity() {
        // Everything below the detection brightness weight's
        // floor (lum ≤ 0.45): no sources, flare exactly 0.
        let mut img = frame(64, 48, [0.0, 0.0, 0.0, 1.0]);
        for (i, px) in img.pixels.iter_mut().enumerate() {
            let v = (i % 29) as f32 / 100.0; // 0.00..=0.28
            *px = [v, v * 0.5, v * 0.25, 1.0];
        }
        let out = render(Settings::default(), &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn intensity_zero_is_identity_even_with_sources() {
        let mut img = frame(200, 120, [0.0, 0.0, 0.0, 1.0]);
        set_block(&mut img, 40, 60, 4, [1.0, 1.0, 1.0, 1.0]);
        let s = Settings {
            intensity: 0.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn detection_finds_one_block_as_one_source() {
        let mut img = frame(400, 240, [0.0, 0.0, 0.0, 1.0]);
        set_block(&mut img, 100, 120, 4, [1.0, 1.0, 1.0, 1.0]);
        let sources = detect_sources(&Frame::from(&img), 5, 1);
        assert_eq!(sources.len(), 1, "sources: {sources:?}");
        assert!((sources[0].x - 100.0).abs() <= 4.0, "x = {}", sources[0].x);
        assert!((sources[0].y - 120.0).abs() <= 4.0, "y = {}", sources[0].y);
        assert_eq!(sources[0].strength, 1.0);
    }

    /// The brief's look test: one bright block left of centre on
    /// a black frame must throw a horizontal streak along its own
    /// row and a ghost train on the optical axis — the f = 1
    /// ghost sits at the mirror point (300, 120), brighter than
    /// the off-axis point at the same distance from the centre.
    #[test]
    fn one_dot_makes_a_streak_and_axis_ghosts() {
        let mut img = frame(400, 240, [0.0, 0.0, 0.0, 1.0]);
        set_block(&mut img, 100, 120, 4, [1.0, 1.0, 1.0, 1.0]);
        let out = render(Settings::default(), &img);
        // Streak: on the source row, 60 px toward the centre,
        // the blue channel (coating tint 1.25) is clearly lit;
        // 40 px off the row it is not.
        let row_blue = at(&out, 160, 120)[2];
        let off_blue = at(&out, 160, 80)[2];
        assert!(row_blue > 0.02, "streak row blue = {row_blue}");
        assert!(
            off_blue < row_blue * 0.25,
            "off-row blue {off_blue} vs row {row_blue}"
        );
        // Ghost: the mirror point on the axis carries energy;
        // the off-axis point 60 px above it does not.
        let ghost = at(&out, 300, 120);
        let ghost_e = ghost[0] + ghost[1] + ghost[2];
        let off = at(&out, 300, 60);
        let off_e = off[0] + off[1] + off[2];
        assert!(ghost_e > 0.03, "mirror ghost energy = {ghost_e}");
        assert!(off_e < ghost_e * 0.3, "off-axis {off_e} vs ghost {ghost_e}");
        // Alpha passes through untouched everywhere.
        assert!(out.pixels.iter().all(|p| p[3] == 1.0));
    }

    #[test]
    fn worker_count_does_not_change_a_single_bit() {
        let mut img = frame(320, 180, [0.05, 0.04, 0.08, 1.0]);
        set_block(&mut img, 60, 90, 5, [1.0, 0.9, 0.7, 1.0]);
        set_block(&mut img, 250, 60, 3, [0.8, 0.95, 1.0, 1.0]);
        let s = Settings::default();
        let one = render_with_workers(s, &img, 1);
        let eight = render_with_workers(s, &img, 8);
        assert_eq!(one.pixels.len(), eight.pixels.len());
        for (a, b) in one.pixels.iter().zip(&eight.pixels) {
            for c in 0..4 {
                assert_eq!(a[c].to_bits(), b[c].to_bits(), "channel {c}");
            }
        }
    }

    /// The fused byte path against the way through images, on transparent
    /// pixels, odd sizes and padded rows too.
    #[test]
    fn bytes_equal_the_way_through_images() {
        use ae_plugin_kit::host_pixels::{decode_bgra8, encode_bgra8};
        for (w, h) in [(1, 1), (2, 1), (7, 5), (317, 211), (320, 200)] {
            let (stride, pitch) = (w + 3, w + 1);
            let mut px = vec![[9u8; 4]; stride * h];
            for (i, p) in px.iter_mut().enumerate() {
                let (x, y) = (i % stride, i / stride);
                let lit = (x % 97).abs_diff(40) + (y % 83).abs_diff(30) < 6;
                let a = (x * 2 + y).min(255) as u8;
                let v = if lit {
                    a
                } else {
                    ((i * 31) >> 3) as u8 % (a / 3 + 1)
                };
                *p = [v, v / 2 + v / 4, v, a];
            }
            for (squeeze, sources) in [(1.8, 5), (3.0, 32), (1.0, 0)] {
                let s = Settings {
                    squeeze,
                    sources,
                    ..Settings::default()
                };
                let img = decode_bgra8(px.as_flattened(), stride * 4, w, h);
                let mut want = vec![7; pitch * h * 4];
                encode_bgra8(&render(s, &img), &mut want, pitch * 4);
                let mut got = vec![[7; 4]; pitch * h];
                render_bgra8(s, (w, h), &px, stride, &mut got, pitch);
                assert!(got.as_flattened() == want, "{w}x{h} {s:?}");
            }
        }
    }

    #[test]
    fn region_render_is_the_full_render_cropped() {
        let mut img = frame(320, 180, [0.05, 0.04, 0.08, 1.0]);
        set_block(&mut img, 60, 90, 5, [1.0, 0.9, 0.7, 1.0]);
        let s = Settings::default();
        let region = Region {
            x: 50,
            y: 40,
            width: 120,
            height: 90,
        };
        let cropped = render(s, &img).crop(region);
        let direct = render_region(s, &img, region);
        assert_eq!(direct.width, cropped.width);
        assert_eq!(direct.height, cropped.height);
        assert_eq!(direct.pixels, cropped.pixels);
    }

    #[test]
    fn nonfinite_inputs_stay_finite() {
        let mut img = frame(120, 90, [0.1, 0.1, 0.1, 1.0]);
        set_block(&mut img, 30, 45, 4, [1.0, 1.0, 1.0, 1.0]);
        img.pixels[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        img.pixels[500] = [f32::INFINITY, 0.5, 0.5, 2.0];
        let out = render(Settings::default(), &img);
        assert!(out.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn alpha_is_passed_through_with_flare_present() {
        let mut img = frame(200, 120, [0.0, 0.0, 0.0, 0.5]);
        set_block(&mut img, 40, 60, 4, [1.0, 1.0, 1.0, 0.25]);
        let out = render(Settings::default(), &img);
        for (o, i) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(o[3], i[3]);
        }
        // And the flare really is present (the test above is not
        // vacuously guarding an identity render).
        assert!(at(&out, 100, 60)[2] > 0.0);
    }
    #[test]
    fn zero_sources_is_identity_and_wide_gains_stay_finite() {
        let (w, h) = (96usize, 64usize);
        let mut px = vec![[0.1f32, 0.1, 0.1, 1.0]; w * h];
        for y in 28..36 {
            for x in 40..48 {
                px[y * w + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        let img = Image::new(w, h, px);
        let none = render(
            Settings {
                sources: 0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(
            none.pixels,
            render(
                Settings {
                    intensity: 0.0,
                    ..Settings::default()
                },
                &img
            )
            .pixels
        );
        let hot = Settings {
            intensity: INTENSITY_MAX,
            streak_len: STREAK_LEN_MAX,
            streak_intensity: STREAK_INTENSITY_MAX,
            ghost_intensity: GHOST_INTENSITY_MAX,
            sources: SOURCES_MAX,
            ..Settings::default()
        };
        assert!(render(hot, &img)
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let (w, h) = (1920usize, 1080usize);
        let mut px = vec![[0.05f32, 0.05, 0.05, 1.0]; w * h];
        for k in 0..40 {
            let (cx, cy) = (100 + k * 43 % 1700, 80 + k * 97 % 900);
            for y in cy..cy + 10 {
                for x in cx..cx + 10 {
                    px[y * w + x] = [1.0, 1.0, 1.0, 1.0];
                }
            }
        }
        let img = Image::new(w, h, px);
        for (name, s) in [
            ("default", Settings::default()),
            (
                "old max",
                Settings {
                    sources: 8,
                    streak_len: 1.0,
                    intensity: 3.0,
                    ..Settings::default()
                },
            ),
            (
                "new max",
                Settings {
                    sources: SOURCES_MAX,
                    streak_len: STREAK_LEN_MAX,
                    intensity: INTENSITY_MAX,
                    streak_intensity: STREAK_INTENSITY_MAX,
                    ghost_intensity: GHOST_INTENSITY_MAX,
                    ..Settings::default()
                },
            ),
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!("BENCH {name}: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }
}
