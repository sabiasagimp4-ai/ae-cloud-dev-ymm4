//! Sa_paint: the painterly family as one plug-in. A port of
//! the look-approved Python prototypes `fx_painterly`
//! (siggraph_trawl.py) and the five successors in
//! painterly_successors.py; the Mode popup selects which
//! algorithm repaints the frame:
//!
//! - **Painterly** — Hertzmann, "Painterly Rendering with
//!   Curved Brush Strokes of Multiple Sizes" (SIGGRAPH
//!   1998): coarse-to-fine layers of curved strokes that
//!   follow the image gradient; a layer paints only where
//!   the canvas still differs from a blurred reference.
//! - **Paint Texture** — Hertzmann, "Fast Paint Texture"
//!   (NPAR 2002): the same strokes also deposit a height
//!   field (nested brush profile + 45% of the paint already
//!   there, modulated by a smoothed-noise grain); the
//!   finished painting is lit from the height gradient
//!   (diffuse + Blinn specular) — impasto relief.
//! - **Moments** — Shiraishi & Yamaguchi, "An Algorithm for
//!   Automatic Painterly Rendering Based on Local Source
//!   Image Approximation" (NPAR 2000): each stroke is the
//!   equivalent rectangle of a local colour-similarity blob
//!   I = (1 − (d/d0)²)² — centroid from the 1st moments,
//!   length/width √(12λ) from the covariance eigenvalues,
//!   orientation from its eigenvector. The distance d is
//!   plain RGB (the paper uses CIE-Luv), as in the
//!   prototype.
//! - **Artistic Vision** — Gooch, Coombe & Shirley,
//!   "Artistic Vision: Painterly Rendering Using Computer
//!   Vision Techniques" (NPAR 2002): segment into regions,
//!   thin each region's distance-transform ridge to its
//!   medial axis, and stroke ONLY along the axes over a
//!   pale region wash — economy of strokes. The paper's
//!   intensity flood-fill segmentation is replaced by
//!   quantised-colour connected components + closest-colour
//!   merging of small regions (the prototype's stand-in).
//! - **Impressionism / Pointillism / Van Gogh** — the style
//!   presets of Hays & Essa, "Image and Video Based
//!   Painterly Animation" (NPAR 2004): stroke objects on a
//!   jittered anchor mesh, orientation from a Gaussian-
//!   smoothed structure-tensor field (the standard
//!   equivalent of the paper's RBF gathering). Everything
//!   temporal is dropped (stills). Van Gogh additionally
//!   rotates the field by a smoothed-noise swirl (≤ 0.85 rad
//!   at Swirl = 1).
//! - **Composition** — Lindemeier, Spicker & Deussen,
//!   "Artistic Composition for Painterly Rendering" (VMV
//!   2016): two-level hierarchical segmentation, regions
//!   classified background / mid / detail by area, internal
//!   variance and border contact, painted back-to-front
//!   with per-class brushes, strokes composited strictly
//!   inside their region (no overpainting); the ground is
//!   the coarse region mosaic itself.
//!
//! Shared conventions with the prototypes: every size is
//! scaled by max(width, height)/1000 of the buffer (the
//! prototypes' `scale`), so the same settings show the same
//! painting at any resolution; the canvas is an 8-bit canvas
//! like the prototypes' PIL images — stroke colours are
//! truncated to u8 steps (int(c·255)) and the ground is
//! quantised the same way, because the error maps that gate
//! the strokes read that quantised canvas. Stroke
//! rasterisation is a capsule/polygon coverage test where
//! PIL used its aliased polygon fill, so individual stroke
//! edges can differ from the Python renders by a pixel; the
//! looks agree (see the track README's cross-check).
//!
//! Randomness: numpy's PCG64 streams are NOT reproduced.
//! All draws come from seeded SplitMix64 streams (the repo's
//! usual deterministic RNG) with the prototypes' seed values
//! as the bases (11 painterly, 5 paint-texture grain, 3
//! moments, 23 Hays & Essa), offset by the Seed parameter.
//! The statistics and placement rules are the prototypes';
//! the exact stroke order / jitter realisation differs from
//! Python's, as with Track 83.
//!
//! Alpha: everything runs in premultiplied space (the repo
//! convention) and the input alpha is preserved; on opaque
//! layers — every prototype render — that is exactly the
//! prototypes' straight-RGB pipeline. Mix blends in
//! premultiplied space.
//!
//! The construction is global in every mode (whole-frame
//! statistics, strokes anywhere), so there is no checkout
//! margin smaller than the layer itself: SmartPreRender
//! asks for the whole layer and SmartRender crops the
//! requested region out of the full render (the watercolor
//! track's arrangement).
//!
//! Precision: f32 pixel math like the prototypes, f64 for
//! stroke geometry and moment accumulations; every
//! transcendental goes through `ae_detmath` (Gaussian
//! kernel exp, atan2, sin/cos, Box–Muller ln/sin_cos) and
//! sqrt is IEEE-exact, so the native preview and the
//! Windows .aex agree bit for bit. Row-parallel passes are
//! per-pixel independent, hence worker-count invariant.

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::is_opaque;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, new_rows, par_map, par_rows, workers_for, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::separable::{convolve_map, Sampled};
use ae_plugin_kit::simd::with_avx2;
use std::sync::{Arc, Mutex};

// This file is also compiled by path into the preview and the FFI.
#[path = "blur.rs"]
mod blur;
#[path = "frame.rs"]
mod frame;
#[path = "raster.rs"]
mod raster;
#[path = "segment.rs"]
mod segment;
#[path = "steps.rs"]
mod steps;

use blur::{Blur, SIDE};
use raster::{dist2_to_segment, Strokes};
#[cfg(test)]
use segment::{edt_squared, segment, thin};

type Rgb = [f32; 3];

/// Stroke Scale valid range (multiplies the prototypes'
/// brush sizes; 1 = the prototypes' radii).
pub const STROKE_SCALE_MIN: f32 = 0.05;
/// See [`STROKE_SCALE_MIN`].
pub const STROKE_SCALE_MAX: f32 = 16.0;
/// Detail valid range (divides the prototypes' error
/// thresholds; 1 = the prototypes' thresholds).
pub const DETAIL_MIN: f32 = 0.1;
/// See [`DETAIL_MIN`].
pub const DETAIL_MAX: f32 = 10.0;
/// Relief valid ceiling (Paint Texture shading strength;
/// 1 = the prototype's default lighting, 2 = its boost).
pub const RELIEF_MAX: f32 = 10.0;
/// Swirl valid ceiling (Van Gogh field rotation; 1 = the
/// prototype's 0.85 rad amplitude).
pub const SWIRL_MAX: f32 = 4.0;
/// Seed valid range (offsets the prototypes' stream seeds).
pub const SEED_MIN: i32 = -100_000;
/// See [`SEED_MIN`].
pub const SEED_MAX: i32 = 100_000;

/// Hertzmann 1998 layer radii at image scale 1 (×1000 px).
const PAINTERLY_RADII: [f64; 3] = [15.0, 8.0, 4.0];
/// The prototypes' seed-gating error threshold (fx_painterly
/// `thresh`); Detail divides it.
const PAINTERLY_THRESH: f64 = 0.055;
/// Stroke colour-drift tolerance (fx_painterly `tol`).
const PAINTERLY_TOL: f64 = 0.16;
/// Stroke trace step cap (fx_painterly `max_steps`).
const PAINTERLY_MAX_STEPS: usize = 18;
/// Stream seed bases, the prototypes' values.
const SEED_PAINTERLY: u64 = 11;
const SEED_PAINT_TEXTURE_GRAIN: u64 = 5;
const SEED_MOMENTS: u64 = 3;
const SEED_HAYS_ESSA: u64 = 23;

/// Shiraishi & Yamaguchi passes: (window, d0).
const MOMENTS_PASSES: [(f64, f64); 2] = [(44.0, 0.17), (22.0, 0.17)];
/// Artistic Vision segmentation / token constants
/// (fx_artisticvision defaults).
const AV_STEP: f32 = 0.10;
const AV_MIN_SIZE: f64 = 200.0;
const AV_BLUR: f32 = 1.2;
const AV_LIGHTEN: f32 = 0.50;
const AV_WIDTH_FACTOR: f64 = 0.5;
const AV_CHUNK: usize = 12;
/// Hays & Essa pointillism layers: (spacing, radius).
const POINTILLISM_LAYERS: [(f64, f64); 2] = [(9.0, 4.6), (6.0, 3.1)];
/// Hays & Essa stroke layers: (spacing, length, width,
/// edge-gated).
const IMPRESSIONISM_LAYERS: [(f64, f64, f64, bool); 2] =
    [(15.0, 30.0, 11.0, false), (9.0, 17.0, 6.5, true)];
/// See [`IMPRESSIONISM_LAYERS`].
const VANGOGH_LAYERS: [(f64, f64, f64, bool); 2] =
    [(14.0, 52.0, 7.5, false), (10.0, 30.0, 4.5, true)];
/// Composition segmentation (fx_composition).
const COMP_FINE_STEP: f32 = 0.07;
const COMP_FINE_MIN_SIZE: f64 = 45.0;
const COMP_FINE_BLUR: f32 = 0.8;
const COMP_MERGE_DIST: f64 = 0.15;
const COMP_MAX_REGIONS: usize = 30;
/// Composition per-class brush radii, coarse to fine:
/// class 0 background, 1 mid, 2 detail.
const COMP_BRUSH: [[f64; 2]; 3] = [[26.0, 14.0], [14.0, 8.0], [8.0, 4.5]];
/// Composition seed-gating error threshold; Detail divides
/// it.
const COMP_ERR_THRESH: f64 = 0.04;

/// Which painterly algorithm repaints the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Hertzmann 1998 curved brush strokes.
    Painterly = 0,
    /// Hertzmann 2002: the 1998 painting, lit as impasto.
    PaintTexture = 1,
    /// Shiraishi & Yamaguchi 2000 moment rectangles.
    Moments = 2,
    /// Gooch, Coombe & Shirley 2002 medial-axis strokes.
    ArtisticVision = 3,
    /// Hays & Essa 2004 preset: broken-colour dabs.
    Impressionism = 4,
    /// Hays & Essa 2004 preset: dot layers.
    Pointillism = 5,
    /// Hays & Essa 2004 preset: swirling flow strokes.
    VanGogh = 6,
    /// Lindemeier, Spicker & Deussen 2016 region treatment.
    Composition = 7,
}

impl Mode {
    pub const LABELS: [&'static str; 8] = [
        "Painterly",
        "Paint Texture",
        "Moments",
        "Artistic Vision",
        "Impressionism",
        "Pointillism",
        "Van Gogh",
        "Composition",
    ];
    pub const DEFAULT: Mode = Mode::Painterly;

    /// AE popup values are 1-based.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::PaintTexture,
            3 => Self::Moments,
            4 => Self::ArtisticVision,
            5 => Self::Impressionism,
            6 => Self::Pointillism,
            7 => Self::VanGogh,
            8 => Self::Composition,
            _ => Self::Painterly,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Stroke Scale: multiplies every mode's brush sizes
    /// (1 = the prototypes' radii at the buffer's own scale).
    pub stroke_scale: f32,
    /// Detail: divides the error thresholds that gate
    /// strokes in the Painterly / Paint Texture /
    /// Composition modes (1 = the prototypes' thresholds;
    /// higher paints more, finer strokes).
    pub detail: f32,
    /// Mix as a fraction (1 == full effect).
    pub mix: f32,
    /// Relief: Paint Texture lighting strength (1 = the
    /// prototype's default shading, 2 = its cranked relief).
    pub relief: f32,
    /// Swirl: Van Gogh field-rotation amplitude (1 = the
    /// prototype's 0.85 rad).
    pub swirl: f32,
    /// Seed: offsets every mode's RNG stream seed.
    pub seed: i32,
    /// Mode: which algorithm (the popup is the LAST
    /// parameter).
    pub mode: Mode,
}

impl Default for Settings {
    /// The prototypes' settings. Every default is exactly
    /// representable in f32, so AE's f32-widened host
    /// defaults need no modelling in the preview.
    fn default() -> Self {
        Self {
            stroke_scale: 1.0,
            detail: 1.0,
            mix: 1.0,
            relief: 1.0,
            swirl: 1.0,
            seed: 0,
            mode: Mode::Painterly,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back
    /// to the defaults.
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
            stroke_scale: keep(
                self.stroke_scale,
                STROKE_SCALE_MIN,
                STROKE_SCALE_MAX,
                d.stroke_scale,
            ),
            detail: keep(self.detail, DETAIL_MIN, DETAIL_MAX, d.detail),
            mix: keep(self.mix, 0.0, 1.0, d.mix),
            relief: keep(self.relief, 0.0, RELIEF_MAX, d.relief),
            swirl: keep(self.swirl, 0.0, SWIRL_MAX, d.swirl),
            seed: self.seed.clamp(SEED_MIN, SEED_MAX),
            mode: self.mode,
        }
    }
}

/// A prototype stream seed offset by the Seed parameter.
fn stream_seed(base: u64, seed: i32) -> u64 {
    (base as i64).wrapping_add(seed as i64) as u64
}

/// The prototypes' `scale`: sizes are relative to a
/// 1000 px longest side.
fn image_scale(w: usize, h: usize) -> f64 {
    w.max(h) as f64 / 1000.0
}

// ---------------------------------------------------------------------------
// Deterministic RNG (SplitMix64 streams; numpy's PCG64 is not
// reproduced — see the module docs)

struct Rng {
    sm: ae_detmath::SplitMix64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            sm: ae_detmath::SplitMix64::new(seed),
        }
    }

    fn next_f64(&mut self) -> f64 {
        self.sm.next_f64()
    }

    /// numpy `rng.uniform(lo, hi)`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// numpy `rng.integers(lo, hi)` (hi exclusive).
    fn integers(&mut self, lo: i64, hi: i64) -> i64 {
        if hi <= lo {
            return lo;
        }
        lo + (self.sm.next_u64() % ((hi - lo) as u64)) as i64
    }

    /// A Fisher–Yates shuffle of 0..n (numpy `rng.permutation`
    /// is a different realisation of the same distribution).
    fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.next_f64() * (i as f64 + 1.0)) as usize;
            v.swap(i, j.min(i));
        }
        v
    }
}

/// A stream of standard-normal samples (SplitMix64 +
/// Box–Muller through `ae_detmath`, the watercolor pattern).
struct Gauss {
    rng: ae_detmath::SplitMix64,
    spare: Option<f32>,
}

impl Gauss {
    fn new(seed: u64) -> Self {
        Self {
            rng: ae_detmath::SplitMix64::new(seed),
            spare: None,
        }
    }

    fn next(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = 1.0 - self.rng.next_f64(); // (0, 1]
        let u2 = self.rng.next_f64();
        let r = (-2.0 * ae_detmath::ln(u1)).sqrt();
        let (sin, cos) = ae_detmath::sin_cos(2.0 * std::f64::consts::PI * u2);
        self.spare = Some((r * sin) as f32);
        (r * cos) as f32
    }
}

/// `Gauss::new(seed).field(n)`, computed in parallel: pair k
/// of the stream uses SplitMix64 draws 2k and 2k + 1, whose
/// state is `seed + 2k * increment`, so any pair can be
/// produced independently with identical arithmetic.
fn gauss_field_par(seed: u64, n: usize, workers: usize) -> Vec<f32> {
    const INC: u64 = 0x9e37_79b9_7f4a_7c15;
    let pairs = n.div_ceil(2);
    let mut buf = vec![[0.0f32; 2]; pairs];
    let chunk = pairs.div_ceil(workers.max(1)).max(1);
    ae_plugin_kit::scoped::scope(|sc| {
        for (ci, part) in buf.chunks_mut(chunk).enumerate() {
            sc.spawn(move || {
                let k0 = (ci * chunk) as u64;
                let mut g = Gauss::new(seed.wrapping_add(k0.wrapping_mul(2).wrapping_mul(INC)));
                for o in part.iter_mut() {
                    let a = g.next();
                    let b = g.next();
                    *o = [a, b];
                }
            });
        }
    });
    let mut out: Vec<f32> = buf.into_iter().flatten().collect();
    out.truncate(n);
    out
}

// ---------------------------------------------------------------------------
// Small numeric helpers (numpy / scipy equivalents)

/// `f(i)` for every pixel of a `w`-wide image.
fn per_pixel<T: Copy + Send>(
    n: usize,
    w: usize,
    workers: usize,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    // SAFETY: every element is written; used with numbers and arrays of
    // them only.
    unsafe {
        new_rows(n, w, 16, workers, |y0, chunk| {
            with_avx2(|| {
                for (k, o) in chunk.iter_mut().enumerate() {
                    *o = f(y0 * w + k);
                }
            })
        })
    }
}

struct Noise {
    field: Vec<f32>,
    min: f32,
    max: f32,
}

/// The smoothed standard-normal field of a seed. It does not depend on
/// the picture, so the last one is kept for the next frame.
fn smooth_noise(seed: u64, w: usize, h: usize, sigma: f32, workers: usize) -> Arc<Noise> {
    type Key = (u64, usize, usize, u32);
    static LAST: Mutex<Option<(Key, Arc<Noise>)>> = Mutex::new(None);
    let key = (seed, w, h, sigma.to_bits());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((k, field)) = &*last {
        if *k == key {
            return field.clone();
        }
    }
    let raw = gauss_field_par(seed, w * h, workers);
    let field = gauss_plane(&raw, w, h, sigma, workers);
    let min = field.iter().copied().fold(f32::INFINITY, f32::min);
    let max = field.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let field = Arc::new(Noise { field, min, max });
    *last = Some((key, field.clone()));
    field
}

/// Rec.709 luma (the prototypes' weights, in their order).
fn luma3(p: Rgb) -> f32 {
    p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722
}

/// Undo premultiplication (the repo convention): alpha
/// exactly 1 is bit-exact, alpha at or below 1e-6 leaves the
/// colour at zero.
fn unpremul(rgba: [f32; 4]) -> [f32; 4] {
    let a = rgba[3];
    if a == 1.0 {
        return rgba;
    }
    if a <= 1e-6 {
        return [0.0, 0.0, 0.0, a];
    }
    let k = 1.0 / a;
    [rgba[0] * k, rgba[1] * k, rgba[2] * k, a]
}

/// The PIL canvas quantisation: (clip(v, 0, 1) · 255) truncated to an
/// integer step (the prototypes' `int(c * 255)` colours and uint8 canvas
/// values), the three channels in one number.
#[inline(always)]
fn pack(c: Rgb) -> u32 {
    let step = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as i32 as u32;
    step(c[0]) | step(c[1]) << 8 | step(c[2]) << 16
}

/// The colour of [`pack`]ed steps.
#[inline(always)]
fn unpack(c: u32) -> Rgb {
    [c & 255, c >> 8 & 255, c >> 16 & 255].map(|v| v as i32 as f32 / 255.0)
}

/// The value at percentile `pct` (0..100) of an ascending
/// sorted slice, with linear interpolation between closest
/// ranks — numpy's default `percentile` method, computed in
/// f64 and narrowed once.
fn percentile(values: &[f32], pct: f64, workers: usize) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let rank = pct / 100.0 * (values.len() - 1) as f64;
    let frac = rank - rank.floor();
    let mut rank = rank.floor() as usize;
    // Non-negative floats sort like their bits: find the bucket of the
    // rank by its leading bits and sort only that.
    let bucket = |v: f32| (v.to_bits() >> 17) as usize;
    let parts = workers.max(1);
    let per = values.len().div_ceil(parts);
    let counts = par_map(parts, workers, |p| {
        let mut count = vec![0u32; 1 << 15];
        for &v in values.iter().skip(p * per).take(per) {
            count[bucket(v)] += 1;
        }
        count
    });
    let mut b = 0;
    loop {
        let n: usize = counts.iter().map(|c| c[b] as usize).sum();
        if rank < n {
            break;
        }
        rank -= n;
        b += 1;
    }
    let mut near: Vec<f32> = values.iter().copied().filter(|&v| bucket(v) == b).collect();
    near.sort_unstable_by(f32::total_cmp);
    let lo = near[rank];
    let hi = if frac == 0.0 {
        lo
    } else if rank + 1 < near.len() {
        near[rank + 1]
    } else {
        values
            .iter()
            .copied()
            .filter(|&v| bucket(v) > b)
            .fold(f32::INFINITY, f32::min)
    };
    (lo as f64 * (1.0 - frac) + hi as f64 * frac) as f32
}

/// scipy's `_gaussian_kernel1d` for order 0: radius
/// `int(4 * sigma + 0.5)` (truncate = 4.0), weights
/// exp(-0.5 (i/sigma)^2), normalised. The exp goes through
/// `ae_detmath` in f64 so both builds use the same kernel.
fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let radius = (4.0 * sigma as f64 + 0.5) as usize;
    let mut w: Vec<f64> = Vec::with_capacity(2 * radius + 1);
    let mut sum = 0.0f64;
    for i in 0..=(2 * radius) {
        let x = i as f64 - radius as f64;
        let v = ae_detmath::exp(-0.5 * (x / sigma as f64) * (x / sigma as f64));
        w.push(v);
        sum += v;
    }
    w.iter().map(|v| (v / sum) as f32).collect()
}

/// Separable Gaussian blur of a single plane, edge-clamped
/// (scipy's mode "nearest"). Sigma 0 is the identity.
fn gauss_plane(plane: &[f32], w: usize, h: usize, sigma: f32, workers: usize) -> Vec<f32> {
    gauss_map(w, h, sigma, workers, |i| [plane[i]], |v| v[0])
}

/// [`gauss_plane`] for an RGB field — per channel, with the
/// channel axis untouched (the prototypes' `gauss` helper
/// pins the channel sigma to 0).
fn gauss_rgb(img: &[Rgb], w: usize, h: usize, sigma: f32, workers: usize) -> Vec<Rgb> {
    gauss_map(w, h, sigma, workers, |i| img[i], |v| v)
}

/// [`gauss_map`] for a few pixels only.
fn gauss_sampled<const C: usize>(
    w: usize,
    h: usize,
    sigma: f32,
    workers: usize,
    get: impl Fn(usize) -> [f32; C] + Sync,
) -> Sampled<C> {
    let kernel = if sigma <= 0.0 {
        vec![1.0]
    } else {
        gaussian_kernel(sigma)
    };
    Sampled::new(w, h, kernel, workers, get)
}

/// The blur of the image `get(pixel)`, as `put(blurred)` per pixel.
fn gauss_map<const C: usize, T: Copy + Send>(
    w: usize,
    h: usize,
    sigma: f32,
    workers: usize,
    get: impl Fn(usize) -> [f32; C] + Sync,
    put: impl Fn([f32; C]) -> T + Sync,
) -> Vec<T> {
    let kernel = if sigma <= 0.0 {
        vec![]
    } else {
        gaussian_kernel(sigma)
    };
    if kernel.is_empty() {
        return per_pixel(w * h, w, workers, |i| put(get(i)));
    }
    // SAFETY: used with numbers and arrays of them only.
    unsafe { convolve_map(w, h, &kernel, workers, get, put) }
}

/// numpy `gradient` as (d/dx, d/dy): central differences inside,
/// one-sided at the borders.
fn gradient(plane: &[f32], w: usize, h: usize, workers: usize) -> Vec<[f32; 2]> {
    // SAFETY: every pair is written.
    unsafe {
        new_rows(w * h, w, 32, workers, |y0, rows| {
            with_avx2(|| {
                for (dy, row) in rows.chunks_mut(w).enumerate() {
                    for (x, o) in row.iter_mut().enumerate() {
                        *o = gradient_at(plane, w, h, x, y0 + dy);
                    }
                }
            })
        })
    }
}

/// [`gradient`] at one pixel.
#[inline(always)]
fn gradient_at(plane: &[f32], w: usize, h: usize, x: usize, y: usize) -> [f32; 2] {
    let (l, r) = (x.saturating_sub(1), (x + 1).min(w - 1));
    let (up, dn) = (y.saturating_sub(1), (y + 1).min(h - 1));
    let half = |gap: usize| if gap == 2 { 0.5 } else { 1.0 };
    [
        (plane[y * w + r] - plane[y * w + l]) * half(r - l),
        (plane[dn * w + x] - plane[up * w + x]) * half(dn - up),
    ]
}

/// [`gradient`] of the blurred luma of `img`.
fn luma_gradient(img: &[Rgb], w: usize, h: usize, sigma: f32, workers: usize) -> Vec<[f32; 2]> {
    gradient(&blurred_luma(img, w, h, sigma, workers), w, h, workers)
}

fn blurred_luma(img: &[Rgb], w: usize, h: usize, sigma: f32, workers: usize) -> Vec<f32> {
    gauss_map(w, h, sigma, workers, |i| [luma3(img[i])], |v| v[0])
}

/// Bilinear sample of a plane at a continuous position,
/// coordinates clamped to the frame (scipy `map_coordinates`
/// order 1, mode "nearest").
fn sample_bilinear(
    uv: &impl Fn(usize) -> [f32; 2],
    w: usize,
    h: usize,
    sx: f64,
    sy: f64,
) -> [f32; 2] {
    let x = sx.clamp(0.0, (w - 1) as f64);
    let y = sy.clamp(0.0, (h - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let corners = [y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1].map(uv);
    std::array::from_fn(|c| {
        let top = corners[0][c] * (1.0 - fx) + corners[1][c] * fx;
        let bot = corners[2][c] * (1.0 - fx) + corners[3][c] * fx;
        top * (1.0 - fy) + bot * fy
    })
}

/// An RGB painting in progress: [`pack`]ed colours, or [`BARE`] where the
/// ground still shows.
struct Canvas {
    w: usize,
    px: Vec<u32>,
}

/// Not a colour: nothing has been painted here.
const BARE: u32 = u32::MAX;

impl Canvas {
    fn bare(w: usize, h: usize, workers: usize) -> Self {
        // SAFETY: numbers, all written.
        let px = unsafe { new_rows(w * h, w, 64, workers, |_, rows| rows.fill(BARE)) };
        Self { w, px }
    }

    /// A ground from a float field, quantised to u8 steps
    /// (the prototypes build their PIL canvas from a uint8
    /// conversion of the blurred source).
    fn from_field(w: usize, h: usize, field: &[Rgb], workers: usize) -> Self {
        Self {
            w,
            px: per_pixel(w * h, w, workers, |i| pack(field[i])),
        }
    }

    fn draw(&mut self, strokes: Strokes, workers: usize) {
        strokes.draw(&mut self.px, self.w, None, workers);
    }

    /// Puts the ground, a blurred picture, where nothing has been painted.
    fn ground(&mut self, blurred: &Blur, workers: usize) {
        let (w, h) = (self.w, self.px.len() / self.w);
        let px = blur::Shared(self.px.as_mut_ptr());
        // SAFETY (all three): every pixel belongs to one cell, and a cell to
        // one thread.
        let row = |x: usize, y: usize| unsafe { px.part(y * w + x, SIDE.min(w - x)) };
        let wanted = |x: usize, y: usize| {
            (y..(y + SIDE).min(h))
                .any(|y| row(x, y).iter().fold(false, |any, &p| any | (p == BARE)))
        };
        blurred.for_cells(workers, wanted, |x, y, colours| {
            for (p, c) in row(x, y).iter_mut().zip(colours) {
                if *p == BARE {
                    *p = pack(*c);
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------
// The Hertzmann 1998 stroke engine (Painterly + Paint Texture)

/// One painted stroke, in paint order (Paint Texture needs
/// the geometry again for its height field).
struct Stroke {
    pts: Vec<(f64, f64)>,
    r: f64,
}

/// Trace one curved stroke from a seed, exactly the
/// prototype's `_trace_stroke`: step along the direction
/// perpendicular to the reference gradient with momentum
/// (0.85 new + 0.15 old), stopping when the reference colour
/// at the current position drifts from the stroke colour by
/// more than `tol` (after at least two steps) or the walk
/// leaves the frame. Positions are f64, as in Python.
#[allow(clippy::too_many_arguments)]
fn trace_stroke(
    ref_img: impl Fn(usize, usize) -> Rgb,
    grad: impl Fn(usize, usize) -> [f32; 2],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    r: f64,
    colour: Rgb,
    max_steps: usize,
    tol: f64,
) -> Vec<(f64, f64)> {
    let mut pts = vec![(x as f64, y as f64)];
    let (mut dx, mut dy) = (0.0f64, 0.0f64);
    let (mut cx, mut cy) = (x as f64, y as f64);
    for _ in 0..max_steps {
        // Python round(): half to even.
        let ix = cx.round_ties_even() as i64;
        let iy = cy.round_ties_even() as i64;
        if !(0 <= ix && ix < w as i64 && 0 <= iy && iy < h as i64) {
            break;
        }
        let (ix, iy) = (ix as usize, iy as usize);
        let rp = ref_img(ix, iy);
        let drift = (rp[0] - colour[0])
            .abs()
            .max((rp[1] - colour[1]).abs())
            .max((rp[2] - colour[2]).abs());
        if drift as f64 > tol && pts.len() > 2 {
            break;
        }
        let [vx, vy] = grad(ix, iy).map(|v| v as f64);
        let mag = (vx * vx + vy * vy).sqrt();
        let (mut nx, mut ny) = if mag < 1e-6 {
            if dx == 0.0 && dy == 0.0 {
                break;
            }
            (dx, dy)
        } else {
            (-vy / mag, vx / mag) // perpendicular to the gradient
        };
        if nx * dx + ny * dy < 0.0 {
            // keep heading consistent
            nx = -nx;
            ny = -ny;
        }
        if dx == 0.0 && dy == 0.0 {
            dx = nx;
            dy = ny;
        } else {
            dx = 0.85 * nx + 0.15 * dx;
            dy = 0.85 * ny + 0.15 * dy;
            let n = (dx * dx + dy * dy).sqrt();
            dx /= n;
            dy /= n;
        }
        cx += dx * r;
        cy += dy * r;
        pts.push((cx, cy));
    }
    pts
}

/// [`gradient`] at a pixel of the blur (by the 9 numbers of `kernel`) of the
/// luma of `img`.
#[inline(always)]
fn gray_gradient(
    img: &Blur,
    kernel: &[f32; 9],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
) -> [f32; 2] {
    let lumas = img.lumas(x, y);
    // Along x for the columns before, at and after x.
    let mut rows = [[0.0f32; 4]; 11];
    for (row, l) in rows.iter_mut().zip(&lumas) {
        for (k, &kw) in kernel.iter().enumerate() {
            for (a, v) in row.iter_mut().zip(&l[k..k + 4]) {
                *a += v * kw;
            }
        }
    }
    let (l, r) = (x.saturating_sub(1), (x + 1).min(w - 1));
    let (up, dn) = (y.saturating_sub(1), (y + 1).min(h - 1));
    // The columns and the first rows of the four neighbours.
    let at = [
        (r + 1 - x, 1),
        (l + 1 - x, 1),
        (1, dn + 1 - y),
        (1, up + 1 - y),
    ];
    let mut near = [0.0f32; 4];
    for (k, &kw) in kernel.iter().enumerate() {
        for (a, (x, y)) in near.iter_mut().zip(at) {
            *a += rows[y + k][x] * kw;
        }
    }
    let half = |gap: usize| if gap == 2 { 0.5 } else { 1.0 };
    [
        (near[0] - near[1]) * half(r - l),
        (near[2] - near[3]) * half(dn - up),
    ]
}

/// The shared engine of `fx_painterly` / `paint98`: layers
/// of decreasing radius over a quantised ground; each layer
/// seeds a jittered-free grid where |canvas − ref| exceeds
/// `thresh`, visits the seeds in a shuffled order, and skips
/// seeds an earlier stroke already covered. Returns the
/// canvas and the strokes in paint order.
#[allow(clippy::too_many_arguments)]
fn paint98(
    src: &[Rgb],
    w: usize,
    h: usize,
    radii: &[f64],
    thresh: f64,
    tol: f64,
    max_steps: usize,
    seed: u64,
    workers: usize,
) -> (Canvas, Vec<Stroke>) {
    let scale = image_scale(w, h);
    let mut canvas = Canvas {
        w,
        px: Blur::new(src, w, h, gaussian_kernel((radii[0] * scale) as f32)).packed(workers),
    };
    let mut rng = Rng::new(seed);
    let mut strokes: Vec<Stroke> = Vec::new();
    let gray_kernel: [f32; 9] = gaussian_kernel(1.0).try_into().expect("radius 4");
    for &radius in radii {
        let rs = (radius * scale).max(2.0);
        // Only looked at where a stroke might start and along the strokes.
        let ref_img = Blur::new(src, w, h, gaussian_kernel((rs * 0.6) as f32));
        let grad = |x: usize, y: usize| gray_gradient(&ref_img, &gray_kernel, w, h, x, y);
        let step = ((rs * 0.9) as i64).max(3) as usize;
        let rows: Vec<usize> = (step / 2..h).step_by(step).collect();
        let columns: Vec<usize> = (step / 2..w).step_by(step).collect();
        let refs = ref_img.grid(&columns, &rows, workers);
        let seeds = par_map(rows.len(), workers, |k| {
            let y = rows[k];
            let mut seeds: Vec<(usize, usize, Rgb)> = Vec::new();
            for (&x, &rp) in columns.iter().zip(&refs[k * columns.len()..]) {
                let c = unpack(canvas.px[y * w + x]);
                let err =
                    ((c[0] - rp[0]).abs() + (c[1] - rp[1]).abs() + (c[2] - rp[2]).abs()) / 3.0;
                if err as f64 > thresh {
                    seeds.push((x, y, rp));
                }
            }
            seeds
        })
        .concat();
        let order = rng.permutation(seeds.len());
        // Only the seed points are ever asked whether they are painted.
        let (gw, gh) = (w.div_ceil(step), h.div_ceil(step));
        let mut painted = vec![false; gw * gh];
        let cells = |lo: f64, hi: f64, limit: usize, n: usize| {
            let lo = lo.max(0.0) as usize;
            let hi = hi.min(limit as f64) as usize;
            let cell = |v: usize| v.saturating_sub(step / 2).div_ceil(step).min(n);
            cell(lo)..cell(hi).max(cell(lo))
        };
        let mut drawn = Strokes::default();
        let cell = |(x, y, _): (usize, usize, Rgb)| y / step * gw + x / step;
        let trace = |(x, y, colour): (usize, usize, Rgb)| {
            let at = |x, y| ref_img.at(x, y);
            let pts = trace_stroke(at, grad, w, h, x, y, rs, colour, max_steps, tol);
            if pts.len() < 2 {
                vec![(x as f64, y as f64), (x as f64 + rs, y as f64)]
            } else {
                pts
            }
        };
        // A stroke is wanted only if no earlier one has covered its seed.
        // The next seeds that are still bare are traced side by side; the
        // few that an earlier one of them covers are dropped in order.
        let mut order = order.into_iter().map(|i| seeds[i]).peekable();
        while order.peek().is_some() {
            let batch: Vec<(usize, usize, Rgb)> = order
                .by_ref()
                .filter(|&s| !painted[cell(s)])
                .take(1024)
                .collect();
            let mut traced = par_map(batch.len().div_ceil(32), workers, |b| {
                batch[b * 32..]
                    .iter()
                    .take(32)
                    .map(|&s| trace(s))
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten();
            for &s in &batch {
                let pts = traced.next().expect("one path per seed");
                if painted[cell(s)] {
                    continue;
                }
                drawn.capsule(&pts, rs, pack(s.2), 0);
                // Mark the stroke's footprint so later seeds skip it.
                for &(px, py) in &pts {
                    let across = cells(px - rs, px + rs, w, gw);
                    for row in cells(py - rs, py + rs, h, gh) {
                        painted[row * gw..][across.clone()].fill(true);
                    }
                }
                strokes.push(Stroke { pts, r: rs });
            }
        }
        canvas.draw(drawn, workers);
    }
    (canvas, strokes)
}

/// Mode::Painterly — Hertzmann 1998 at the settings the
/// user approved (Detail divides the seed threshold).
fn painterly(src: &[Rgb], w: usize, h: usize, s: &Settings, workers: usize) -> Vec<u32> {
    let ss = s.stroke_scale as f64;
    let radii: Vec<f64> = PAINTERLY_RADII.iter().map(|r| r * ss).collect();
    let (canvas, _) = paint98(
        src,
        w,
        h,
        &radii,
        PAINTERLY_THRESH / s.detail as f64,
        PAINTERLY_TOL,
        PAINTERLY_MAX_STEPS,
        stream_seed(SEED_PAINTERLY, s.seed),
        workers,
    );
    canvas.px
}

// ---------------------------------------------------------------------------
// Paint Texture (Hertzmann 2002)

/// Deposits the strokes' heights into the height field: the
/// nested brush profile (widest = faintest, drawn widest
/// first) plus the end discs, modulated by the grain; where
/// the profile is visible the new height is
/// profile · hscale + 0.45 · existing (paint builds up).
fn deposit_heights(
    strokes: &[Stroke],
    w: usize,
    h: usize,
    grain: impl Fn(usize) -> f32 + Sync,
    workers: usize,
) -> Vec<f32> {
    const BAND: usize = 16;
    // Strokes per band of rows, in order: every row has one thread.
    let mut bands: Vec<Vec<u32>> = vec![Vec::new(); h.div_ceil(BAND)];
    for (i, st) in strokes.iter().enumerate() {
        let lo = st.pts.iter().fold(f64::INFINITY, |m, p| m.min(p.1)) - st.r - 1.0;
        let hi = st.pts.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.1)) + st.r + 1.0;
        if hi < 0.0 || lo >= h as f64 {
            continue;
        }
        for band in &mut bands[lo.max(0.0) as usize / BAND..=(hi as usize).min(h - 1) / BAND] {
            band.push(i as u32);
        }
    }
    let mut hmap = vec![0.0f32; w * h];
    par_rows(&mut hmap, w, BAND, workers, |first, rows| {
        // Squared distance to the stroke, where one has been near. Single
        // precision tells on which side of a brush edge nearly every
        // pixel is; the few in doubt are measured again.
        let mut near = vec![f32::INFINITY; w];
        for &i in &bands[first / BAND] {
            let Stroke { pts, r } = &strokes[i as usize];
            let r = *r;
            let reach = r + 1.0;
            let hscale = (0.55 + 0.05 * r) as f32;
            let ends = [pts[0], pts[pts.len() - 1]];
            let end_r = r * 0.95;
            let halves = [(2.0f64, 80u8), (1.45, 140), (0.95, 195), (0.45, 255)]
                .map(|(wf, val)| (((wf * r) as i64).max(1) as f64 / 2.0, val));
            let exact = |px: f64, py: f64| {
                let d = pts
                    .windows(2)
                    .map(|s| dist2_to_segment(px, py, s[0].0, s[0].1, s[1].0, s[1].1))
                    .fold(f64::INFINITY, f64::min)
                    .sqrt();
                halves
                    .iter()
                    .fold(0u8, |v, &(half, val)| if d <= half { val } else { v })
            };
            let edges = halves.map(|(half, val)| ((half * half) as f32, val));
            let doubt = 1e-3 * (reach * reach) as f32;
            for (dy, row) in rows.chunks_mut(w).enumerate() {
                let y = first + dy;
                let py = y as f64;
                let (mut lo, mut hi) = (w, 0);
                for s in pts.windows(2) {
                    let ((ax, ay), (bx, by)) = (s[0], s[1]);
                    if py < ay.min(by) - reach || py > ay.max(by) + reach {
                        continue;
                    }
                    let x0 = (ax.min(bx) - reach).max(0.0) as usize;
                    let x1 = ((ax.max(bx) + reach).max(0.0) as usize + 1).min(w);
                    if x0 >= x1 {
                        continue;
                    }
                    (lo, hi) = (lo.min(x0), hi.max(x1));
                    // Relative to a, so that nothing large is squared.
                    let (dx, dy) = ((bx - ax) as f32, (by - ay) as f32);
                    let (ox, oy) = ((x0 as f64 - ax) as f32, (py - ay) as f32);
                    let len2 = dx * dx + dy * dy;
                    let inv = if len2 > 0.0 { 1.0 / len2 } else { 0.0 };
                    with_avx2(|| {
                        for (k, d) in near[x0..x1].iter_mut().enumerate() {
                            let qx = ox + k as i32 as f32;
                            let t = ((qx * dx + oy * dy) * inv).clamp(0.0, 1.0);
                            let (ex, ey) = (qx - t * dx, oy - t * dy);
                            *d = d.min(ex * ex + ey * ey);
                        }
                    });
                }
                for x in lo..hi {
                    let d = std::mem::replace(&mut near[x], f32::INFINITY);
                    let px = x as f64;
                    let mut v = 0u8;
                    let mut close = false;
                    for (edge, val) in edges {
                        close |= (d - edge).abs() < doubt;
                        if d <= edge {
                            v = val;
                        }
                    }
                    if close {
                        v = exact(px, py);
                    }
                    for &(ex, ey) in &ends {
                        let (dx, dy) = (px - ex, py - ey);
                        if dx * dx + dy * dy <= end_r * end_r {
                            v = 195;
                        }
                    }
                    if v == 0 {
                        continue;
                    }
                    let prof = (v as f32 / 255.0) * grain(y * w + x);
                    if prof > 0.01 {
                        row[x] = prof * hscale + 0.45 * row[x];
                    }
                }
            }
        }
    });
    hmap
}

/// Light the painting from the height field (the
/// prototype's `_shade_relief`): normals from the smoothed
/// height gradient, fixed directional light, diffuse +
/// Blinn specular (the ^26 by repeated squaring — pure IEEE
/// multiplication, identical on every platform).
#[allow(clippy::too_many_arguments)]
fn shade_relief(
    colour: &[u32],
    height: &[f32],
    w: usize,
    h: usize,
    strength: f32,
    ambient: f32,
    kd: f32,
    ks: f32,
    workers: usize,
) -> Vec<Rgb> {
    let hs = gauss_plane(height, w, h, 0.7, workers);
    let l = {
        let v = [-0.5f64, -0.72, 0.48];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let hv = {
        let v = [l[0], l[1], l[2] + 1.0];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    per_pixel(w * h, w, workers, |i| {
        let [gx, gy] = gradient_at(&hs, w, h, i % w, i / w);
        let (mut nx, mut ny, mut nz) = (-gx * strength, -gy * strength, 1.0f32);
        let nl = (nx * nx + ny * ny + nz * nz).sqrt();
        nx /= nl;
        ny /= nl;
        nz /= nl;
        let diff = (nx * l[0] as f32 + ny * l[1] as f32 + nz * l[2] as f32).clamp(0.0, 1.0);
        let ndh = (nx * hv[0] as f32 + ny * hv[1] as f32 + nz * hv[2] as f32).clamp(0.0, 1.0);
        let p2 = ndh * ndh;
        let p4 = p2 * p2;
        let p8 = p4 * p4;
        let p16 = p8 * p8;
        let spec = p16 * p8 * p2; // ndh^26
        let light = ambient + kd * diff;
        let c = unpack(colour[i]);
        [
            (c[0] * light + ks * spec).clamp(0.0, 1.0),
            (c[1] * light + ks * spec).clamp(0.0, 1.0),
            (c[2] * light + ks * spec).clamp(0.0, 1.0),
        ]
    })
}

/// Mode::PaintTexture — the 1998 painting re-struck as an
/// impasto relief. The Relief parameter interpolates the
/// prototype's two documented lightings: at 1 the default
/// (strength 2.3, ambient 0.42, kd 0.85, ks 0.33), at 2 the
/// cranked one (5.2 / 0.30 / 1.05 / 0.62); below 1 only the
/// strength scales down.
fn paint_texture(src: &[Rgb], w: usize, h: usize, s: &Settings, workers: usize) -> Vec<Rgb> {
    let ss = s.stroke_scale as f64;
    let radii: Vec<f64> = PAINTERLY_RADII.iter().map(|r| r * ss).collect();
    let (canvas, strokes) = paint98(
        src,
        w,
        h,
        &radii,
        PAINTERLY_THRESH / s.detail as f64,
        PAINTERLY_TOL,
        PAINTERLY_MAX_STEPS,
        stream_seed(SEED_PAINTERLY, s.seed),
        workers,
    );
    // Grain: smoothed standard-normal field normalised to
    // 0.8..1.2 (the prototype's recipe).
    let noise = smooth_noise(
        stream_seed(SEED_PAINT_TEXTURE_GRAIN, s.seed),
        w,
        h,
        1.1,
        workers,
    );
    let (mn, mx) = (noise.min, noise.max);
    let grain = |i: usize| 0.8 + 0.4 * (noise.field[i] - mn) / (mx - mn + 1e-9);
    let hmap = deposit_heights(&strokes, w, h, grain, workers);
    let relief = s.relief;
    let t = (relief - 1.0).clamp(0.0, 1.0);
    let strength = if relief <= 1.0 {
        2.3 * relief
    } else {
        2.3 + 2.9 * (relief - 1.0)
    };
    shade_relief(
        &canvas.px,
        &hmap,
        w,
        h,
        strength,
        0.42 - 0.12 * t,
        0.85 + 0.20 * t,
        0.33 + 0.29 * t,
        workers,
    )
}

// ---------------------------------------------------------------------------
// Moments (Shiraishi & Yamaguchi 2000)

/// One moment-fitted rectangle stroke.
struct MomentStroke {
    cx: f64,
    cy: f64,
    theta: f64,
    len: f64,
    wid: f64,
    colour: Rgb,
}

/// numpy `pad(mode="reflect")` index mapping (mirror about
/// the edge sample, edge not repeated): the generalised
/// reflection for any pad width.
fn reflect_index(i: i64, n: i64) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * n - 2;
    let mut m = i.rem_euclid(period);
    if m >= n {
        m = period - m;
    }
    m as usize
}

/// Fit one pass of moment strokes (the prototype's
/// `_moment_strokes`): at each jittered grid point, form the
/// colour-difference image of the window against the sampled
/// colour and take the equivalent rectangle of its moments.
/// Window sums accumulate in f64 (the prototype's are f32;
/// the ratios agree to look precision).
fn moment_strokes(
    src_blur: &[Rgb],
    w: usize,
    h: usize,
    win: i32,
    d0: f64,
    spacing: i32,
    seed: u64,
    workers: usize,
) -> Vec<MomentStroke> {
    let r = (win / 2) as i64;
    let d0f = d0 as f32;
    let mut rng = Rng::new(seed);
    let mut spots = Vec::new();
    let jit = spacing / 4;
    let mut cy = spacing / 2;
    while cy < h as i32 {
        let mut cx = spacing / 2;
        while cx < w as i32 {
            let jx =
                (cx + rng.integers(-(jit as i64), jit as i64 + 1) as i32).clamp(0, w as i32 - 1);
            let jy =
                (cy + rng.integers(-(jit as i64), jit as i64 + 1) as i32).clamp(0, h as i32 - 1);
            spots.push((jx, jy));
            cx += spacing;
        }
        cy += spacing;
    }
    let fit = |k: usize| -> Option<MomentStroke> {
        let (jx, jy) = spots[k];
        let c = src_blur[jy as usize * w + jx as usize];
        // Raw moment sums of I over the window (coords
        // relative to the window centre).
        let (mut s0, mut sx, mut sy, mut sxx, mut syy, mut sxy) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let xs: Vec<usize> = (-r..=r)
            .map(|wx| reflect_index(jx as i64 + wx, w as i64))
            .collect();
        let mut weights = vec![0.0f32; xs.len()];
        for wy in -r..=r {
            let row = reflect_index(jy as i64 + wy, h as i64) * w;
            let row = &src_blur[row..row + w];
            with_avx2(|| {
                for (iv, &x) in weights.iter_mut().zip(&xs) {
                    let p = row[x];
                    let d2 = ((p[0] - c[0]) * (p[0] - c[0])
                        + (p[1] - c[1]) * (p[1] - c[1])
                        + (p[2] - c[2]) * (p[2] - c[2]))
                        / 3.0;
                    let d = d2.sqrt();
                    let t = d / d0f;
                    *iv = if d < d0f {
                        (1.0 - t * t) * (1.0 - t * t)
                    } else {
                        0.0
                    };
                }
            });
            let yf = wy as f64;
            for (k, &iv) in weights.iter().enumerate() {
                if iv > 0.0 {
                    let iv = iv as f64;
                    let xf = (k as i64 - r) as f64;
                    s0 += iv;
                    sx += iv * xf;
                    sy += iv * yf;
                    sxx += iv * xf * xf;
                    syy += iv * yf * yf;
                    sxy += iv * xf * yf;
                }
            }
        }
        if s0 < 1e-3 {
            return None;
        }
        let mx = sx / s0;
        let my = sy / s0;
        let mu20 = sxx / s0 - mx * mx;
        let mu02 = syy / s0 - my * my;
        let mu11 = sxy / s0 - mx * my;
        let tr = mu20 + mu02;
        let det = (((mu20 - mu02) * (mu20 - mu02)) / 4.0 + mu11 * mu11)
            .max(0.0)
            .sqrt();
        let lam1 = tr / 2.0 + det;
        let lam2 = (tr / 2.0 - det).max(0.05);
        let theta = 0.5 * ae_detmath::atan2(2.0 * mu11, mu20 - mu02);
        let len = (12.0 * lam1).sqrt().clamp(4.0, win as f64 * 1.35);
        let wid = (12.0 * lam2).sqrt().clamp(3.0, win as f64 * 0.95);
        Some(MomentStroke {
            cx: jx as f64 + mx,
            cy: jy as f64 + my,
            theta,
            len,
            wid,
            colour: c,
        })
    };
    par_map(spots.len(), workers, fit)
        .into_iter()
        .flatten()
        .collect()
}

/// Mode::Moments — rotated flat tiles fitted to local
/// colour blobs, largest first over a blurred ground.
fn moments(src: &[Rgb], w: usize, h: usize, s: &Settings, workers: usize) -> Vec<u32> {
    let scale = image_scale(w, h);
    let ss = s.stroke_scale as f64;
    let src_blur = gauss_rgb(src, w, h, 1.2, workers);
    let mut strokes: Vec<MomentStroke> = Vec::new();
    for (win_base, d0) in MOMENTS_PASSES {
        let win = ((win_base * ss * scale) as i32).max(6);
        let spacing = ((win_base * ss * scale * 0.55) as i32).max(6);
        strokes.extend(moment_strokes(
            &src_blur,
            w,
            h,
            win,
            d0,
            spacing,
            stream_seed(SEED_MOMENTS, s.seed),
            workers,
        ));
    }
    // Largest first; the sort is stable, like Python's.
    strokes.sort_by(|a, b| {
        (b.len * b.wid)
            .partial_cmp(&(a.len * a.wid))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut canvas = Canvas::bare(w, h, workers);
    let mut drawn = Strokes::default();
    for st in &strokes {
        let (sin, cos) = ae_detmath::sin_cos(st.theta);
        let (u, v) = ((cos, sin), (-sin, cos));
        let (hl, hw) = (st.len / 2.0, st.wid / 2.0);
        let mut corners = [(0.0, 0.0); 4];
        for (i, (a, b)) in [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)]
            .iter()
            .enumerate()
        {
            corners[i] = (
                st.cx + a * hl * u.0 + b * hw * v.0,
                st.cy + a * hl * u.1 + b * hw * v.1,
            );
        }
        drawn.quad(corners, pack(st.colour));
    }
    canvas.draw(drawn, workers);
    let ground = Blur::new(src, w, h, gaussian_kernel((16.0 * scale) as f32));
    canvas.ground(&ground, workers);
    canvas.px
}

// ---------------------------------------------------------------------------
// Artistic Vision (Gooch, Coombe & Shirley 2002)

/// First and last column and row of a region.
fn bounds(runs: &[segment::Run], w: usize) -> (usize, usize, usize, usize) {
    let (mut x0, mut x1) = (usize::MAX, 0);
    for r in runs {
        x0 = x0.min(r.start as usize % w);
        x1 = x1.max((r.end - 1) as usize % w);
    }
    (
        x0,
        x1,
        runs[0].start as usize / w,
        runs[runs.len() - 1].start as usize / w,
    )
}

/// Mode::ArtisticVision — a pale region wash with sparse
/// strokes along each region's medial axis.
fn artistic_vision(src: &[Rgb], w: usize, h: usize, s: &Settings, workers: usize) -> Vec<u32> {
    let seg = segment::segment(src, w, h, AV_STEP, AV_MIN_SIZE, AV_BLUR, workers);
    // Ground: region means lightened toward white, softened.
    let pale = seg.per_pixel(workers, |l| {
        seg.means[l].map(|m| m + (1.0 - m) * AV_LIGHTEN)
    });
    let mut canvas = Canvas {
        w,
        // SAFETY: numbers, all written.
        px: gauss_map(w, h, 1.0, workers, |i| pale[i], pack),
    };
    let ss = s.stroke_scale as f64;
    let members = seg.members();
    // Every region's strokes are independent of the canvas: make them in
    // parallel, draw them in order.
    let prep = |r: usize, workers: usize| -> Option<Strokes> {
        if seg.sizes[r] < 12.0 {
            return None;
        }
        let (x0, x1, y0, y1) = bounds(&members[r], w);
        let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
        let mut sub = vec![false; bw * bh];
        for run in &members[r] {
            let (x, y) = (run.start as usize % w, run.start as usize / w);
            sub[(y - y0) * bw + (x - x0)..][..(run.end - run.start) as usize].fill(true);
        }
        let dt2 = segment::edt_squared(&sub, bw, bh, workers);
        let dt = per_pixel(bw * bh, bw, workers, |i| (dt2[i] as f32).sqrt());
        // Ridge: local DT maxima (3x3, edge-clamped — scipy
        // maximum_filter's reflect at ±1), at least 1 px deep.
        let mut ridge = vec![false; bw * bh];
        for_each_row_chunk(&mut ridge, bw, workers, |first, chunk| {
            let mut high = vec![0.0f32; bw + 2];
            for (dy, out) in chunk.chunks_mut(bw).enumerate() {
                let y = first + dy;
                let row = |y: usize| &dt[y * bw..(y + 1) * bw];
                let (a, b, c) = (row(y.saturating_sub(1)), row(y), row((y + 1).min(bh - 1)));
                with_avx2(|| {
                    for x in 0..bw {
                        high[x + 1] = a[x].max(b[x]).max(c[x]);
                    }
                    for x in 0..bw {
                        let m = high[x].max(high[x + 1]).max(high[x + 2]);
                        out[x] = b[x] >= 1.0 && b[x] == m;
                    }
                });
            }
        });
        let skel = segment::thin(&ridge, bw, bh, workers);
        let mut drawn = Strokes::default();
        let colour = pack(seg.means[r]);
        if !skel.contains(&true) {
            // Skeleton-less region: a dot at its centroid.
            let (mut mx, mut my) = (0.0f64, 0.0f64);
            for p in members[r]
                .iter()
                .flat_map(|run| run.start as usize..run.end as usize)
            {
                mx += (p % w) as f64;
                my += (p / w) as f64;
            }
            let n = seg.sizes[r];
            let rr = ((seg.sizes[r] / std::f64::consts::PI).sqrt() * 0.5).max(1.5);
            drawn.disc(mx / n, my / n, rr * ss, colour);
            return Some(drawn);
        }
        for path in segment::skeleton_paths(&skel, bw, bh) {
            // Local -> image coordinates.
            let path: Vec<(f64, f64)> = path
                .iter()
                .map(|&(px, py)| (px + x0 as f64, py + y0 as f64))
                .collect();
            for i in (0..path.len()).step_by(AV_CHUNK) {
                let tok = &path[i..(i + AV_CHUNK + 1).min(path.len())];
                if tok.len() < 2 {
                    continue;
                }
                let mean_dt: f64 = tok
                    .iter()
                    .map(|&(px, py)| {
                        dt[(py.round() as usize - y0) * bw + (px.round() as usize - x0)] as f64
                    })
                    .sum::<f64>()
                    / tok.len() as f64;
                let width = (2.0 * mean_dt * AV_WIDTH_FACTOR * ss).clamp(2.5, 14.0);
                let line: Vec<(f64, f64)> = if tok.len() > 2 {
                    let mut v: Vec<(f64, f64)> = tok.iter().step_by(2).copied().collect();
                    v.push(tok[tok.len() - 1]);
                    v
                } else {
                    tok.to_vec()
                };
                drawn.capsule(&line, (width as i64) as f64 / 2.0, colour, 0);
            }
        }
        Some(drawn)
    };
    // Large regions one after the other on every core, then the many
    // small ones side by side.
    let large = |r: usize| seg.sizes[r] > (w * h / 16) as f64;
    let mut preps = par_map(seg.n, workers, |r| if large(r) { None } else { prep(r, 1) });
    for r in (0..seg.n).filter(|&r| large(r)) {
        preps[r] = prep(r, workers);
    }
    let mut drawn = Strokes::default();
    for region in preps.into_iter().flatten() {
        drawn.append(region);
    }
    canvas.draw(drawn, workers);
    canvas.px
}

// ---------------------------------------------------------------------------
// Hays & Essa 2004: tensor orientation field + field tracing

/// The smoothed structure tensor (xx, xy, yy).
fn smooth_tensor(
    grad: &[[f32; 2]],
    w: usize,
    h: usize,
    sigma: f32,
    workers: usize,
) -> Vec<[f32; 3]> {
    gauss_map(w, h, sigma, workers, |i| products(grad[i]), |v| v)
}

fn products([x, y]: [f32; 2]) -> [f32; 3] {
    [x * x, x * y, y * y]
}

/// Stroke direction (perpendicular to the gradient) from the
/// Gaussian-smoothed structure tensor — the standard equivalent of the
/// paper's RBF orientation gathering. A unit vector whose sign is
/// arbitrary (a stroke direction is an axis, not an arrow).
fn tensor_direction([jxx, jxy, jyy]: [f32; 3]) -> [f32; 2] {
    let theta =
        0.5 * ae_detmath::atan2(2.0 * jxy as f64, (jxx - jyy) as f64) + std::f64::consts::FRAC_PI_2;
    let (sin, cos) = ae_detmath::sin_cos(theta);
    [cos as f32, sin as f32]
}

/// Walk the direction field from an anchor, both ways (the
/// prototype's `trace_field` with back = true): each step
/// samples the field bilinearly at the current position,
/// flips it to keep heading, blends 0.8 new + 0.2 old, and
/// advances. The anchor itself is part of the polyline.
fn trace_field(
    uv: &impl Fn(usize) -> [f32; 2],
    w: usize,
    h: usize,
    x: f64,
    y: f64,
    step: f64,
    n_steps: usize,
) -> Vec<(f64, f64)> {
    fn sample(
        uv: &impl Fn(usize) -> [f32; 2],
        w: usize,
        h: usize,
        cx: f64,
        cy: f64,
        dx: f64,
        dy: f64,
    ) -> Option<(f64, f64)> {
        let ix = cx.round_ties_even() as i64;
        let iy = cy.round_ties_even() as i64;
        if !(0 <= ix && ix < w as i64 && 0 <= iy && iy < h as i64) {
            return None;
        }
        let [vx, vy] = sample_bilinear(uv, w, h, cx, cy);
        let (mut vx, mut vy) = (vx as f64, vy as f64);
        if vx * dx + vy * dy < 0.0 {
            vx = -vx;
            vy = -vy;
        }
        let n = (vx * vx + vy * vy).sqrt();
        if n < 1e-6 {
            return None;
        }
        Some((vx / n, vy / n))
    }
    fn walk(
        uv: &impl Fn(usize) -> [f32; 2],
        w: usize,
        h: usize,
        sx: f64,
        sy: f64,
        mut dx: f64,
        mut dy: f64,
        step: f64,
        n_steps: usize,
    ) -> Vec<(f64, f64)> {
        let mut pts = Vec::new();
        let (mut cx, mut cy) = (sx, sy);
        for _ in 0..n_steps {
            let Some(d) = sample(uv, w, h, cx, cy, dx, dy) else {
                break;
            };
            dx = 0.8 * d.0 + 0.2 * dx;
            dy = 0.8 * d.1 + 0.2 * dy;
            let n = (dx * dx + dy * dy).sqrt();
            dx /= n;
            dy /= n;
            cx += dx * step;
            cy += dy * step;
            if !(0.0 <= cx && cx < w as f64 && 0.0 <= cy && cy < h as f64) {
                break;
            }
            pts.push((cx, cy));
        }
        pts
    }
    let ix = (x.round_ties_even() as usize).min(w - 1);
    let iy = (y.round_ties_even() as usize).min(h - 1);
    let [dx0, dy0] = uv(iy * w + ix).map(|v| v as f64);
    let fwd = walk(uv, w, h, x, y, dx0, dy0, step, n_steps);
    let bwd = walk(uv, w, h, x, y, -dx0, -dy0, step, n_steps);
    let mut out: Vec<(f64, f64)> = bwd.into_iter().rev().collect();
    out.push((x, y));
    out.extend(fwd);
    out
}

/// Jittered anchor grid (the prototype's `_anchors`): two
/// RNG draws per anchor, x then y, in row-major order.
fn anchors(w: usize, h: usize, spacing: i32, rng: &mut Rng, jitter: f64) -> Vec<(f64, f64)> {
    let mut pts = Vec::new();
    let mut y = spacing / 2;
    while y < h as i32 {
        let mut x = spacing / 2;
        while x < w as i32 {
            let jx = (x as f64 + rng.uniform(-jitter, jitter) * spacing as f64)
                .clamp(0.0, (w - 1) as f64);
            let jy = (y as f64 + rng.uniform(-jitter, jitter) * spacing as f64)
                .clamp(0.0, (h - 1) as f64);
            pts.push((jx, jy));
            x += spacing;
        }
        y += spacing;
    }
    pts
}

/// Per-channel uniform colour jitter, clipped (the
/// prototype's `_jitter_colour`): three draws, r, g, b.
fn jitter_colour(c: Rgb, rng: &mut Rng, amt: f64) -> Rgb {
    [
        (c[0] as f64 + rng.uniform(-amt, amt)).clamp(0.0, 1.0) as f32,
        (c[1] as f64 + rng.uniform(-amt, amt)).clamp(0.0, 1.0) as f32,
        (c[2] as f64 + rng.uniform(-amt, amt)).clamp(0.0, 1.0) as f32,
    ]
}

/// The frame's mean colour (the Hays & Essa colour
/// equalisation target).
fn mean_colour(src: &[Rgb], workers: usize) -> [f64; 3] {
    const UNIT: f32 = (1u32 << 31) as f32;
    // 8-bit material is made of whole multiples of 2^-31, whose f64 sums
    // are exact in any order. Anything else is added up in order.
    let parts = workers.max(1);
    let per = src.len().div_ceil(parts).max(1);
    let sums = par_map(parts, workers, |p| {
        with_avx2(|| {
            let mut sum = [0.0f64; 3];
            let mut whole = true;
            for px in src.iter().skip(p * per).take(per) {
                for c in 0..3 {
                    let v = px[c] * UNIT;
                    whole &= (0.0..=UNIT).contains(&v) && v.floor() == v;
                    sum[c] += px[c] as f64;
                }
            }
            (sum, whole)
        })
    });
    let mut sum = [0.0f64; 3];
    if src.len() < 1 << 21 && sums.iter().all(|s| s.1) {
        for (s, _) in sums {
            for c in 0..3 {
                sum[c] += s[c];
            }
        }
    } else {
        for p in src {
            for c in 0..3 {
                sum[c] += p[c] as f64;
            }
        }
    }
    let n = src.len().max(1) as f64;
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

/// Mode::Pointillism — two jittered dot layers over a
/// blurred ground, with the preset's saturation lift.
fn pointillism(src: &[Rgb], w: usize, h: usize, s: &Settings, workers: usize) -> Vec<u32> {
    let scale = image_scale(w, h);
    let eff = scale * s.stroke_scale as f64;
    let mut rng = Rng::new(stream_seed(SEED_HAYS_ESSA, s.seed));
    let mut canvas = Canvas::bare(w, h, workers);
    let mut drawn = Strokes::default();
    let mean = mean_colour(src, workers);
    for (spacing, rad) in POINTILLISM_LAYERS {
        let sp = ((spacing * eff) as i32).max(3);
        for (x, y) in anchors(w, h, sp, &mut rng, 0.3) {
            let ix = x.round_ties_even() as usize;
            let iy = y.round_ties_even() as usize;
            let c = src[iy * w + ix];
            let lum = luma3(c) as f64;
            // Equalise toward the mean by 1.0 (a no-op blend,
            // kept for the formula), then the saturation lift.
            let mut col = [0.0f64; 3];
            for ch in 0..3 {
                let eq = (mean[ch] + (c[ch] as f64 - mean[ch]) * 1.0).clamp(0.0, 1.0);
                col[ch] = (lum + (eq - lum) * 1.18).clamp(0.0, 1.0);
            }
            let col = jitter_colour(
                [col[0] as f32, col[1] as f32, col[2] as f32],
                &mut rng,
                0.045,
            );
            let rr = rad * eff * rng.uniform(0.8, 1.25);
            drawn.disc(x, y, rr, pack(col));
        }
    }
    canvas.draw(drawn, workers);
    let ground = Blur::new(src, w, h, gaussian_kernel((7.0 * scale) as f32));
    canvas.ground(&ground, workers);
    canvas.px
}

/// Modes Impressionism and Van Gogh — one engine, two
/// presets (the prototype's `fx_haysessa` stroke branch).
fn hays_essa_strokes(
    src: &[Rgb],
    w: usize,
    h: usize,
    s: &Settings,
    vangogh: bool,
    workers: usize,
) -> Vec<u32> {
    let scale = image_scale(w, h);
    let eff = scale * s.stroke_scale as f64;
    let mut rng = Rng::new(stream_seed(SEED_HAYS_ESSA, s.seed));
    let grad = luma_gradient(src, w, h, 1.5, workers);
    let gmag = per_pixel(w * h, w, workers, |i| {
        let [gx, gy] = grad[i];
        (gx * gx + gy * gy).sqrt()
    });
    let edge_thr = percentile(&gmag, 55.0, workers);
    // Directions are only computed where a stroke asks for one.
    let sigma = if vangogh { 16.0 } else { 5.0 };
    let tensor = smooth_tensor(&grad, w, h, (sigma * scale) as f32, workers);
    // Swirl: rotate the field by a smoothed-noise angle
    // field (amplitude 0.85 rad at Swirl = 1).
    let noise = vangogh.then(|| {
        smooth_noise(
            stream_seed(SEED_HAYS_ESSA, s.seed),
            w,
            h,
            (26.0 * scale) as f32,
            workers,
        )
    });
    let mx = noise
        .as_ref()
        .map_or(0.0, |n| 0.0f32.max(n.min.abs()).max(n.max.abs()));
    let amp = 0.85 * s.swirl as f64;
    let uv = |i: usize| {
        let d = tensor_direction(tensor[i]);
        let Some(noise) = &noise else { return d };
        let phi = (noise.field[i] / (mx + 1e-9)) as f64 * amp;
        let (sin, cos) = ae_detmath::sin_cos(phi);
        let [x, y] = d.map(|v| v as f64);
        [(x * cos - y * sin) as f32, (x * sin + y * cos) as f32]
    };
    let mut canvas = Canvas::bare(w, h, workers);
    let mut drawn = Strokes::default();
    let ref_img = gauss_sampled(w, h, (4.0 * scale) as f32, workers, |i| src[i]);
    let mean = mean_colour(src, workers);
    let layers = if vangogh {
        &VANGOGH_LAYERS
    } else {
        &IMPRESSIONISM_LAYERS
    };
    for &(spacing, len, wid, edge_only) in layers {
        let sp = ((spacing * eff) as i32).max(3);
        // Van Gogh's strokes: the draws first, in order, then the paths.
        let mut starts = Vec::new();
        for (x, y) in anchors(w, h, sp, &mut rng, 0.38) {
            let ix = x.round_ties_even() as usize;
            let iy = y.round_ties_even() as usize;
            if edge_only && gmag[iy * w + ix] < edge_thr {
                continue;
            }
            let c = ref_img.at(iy * w + ix);
            let col = if vangogh {
                jitter_colour(c, &mut rng, 0.03)
            } else {
                // Equalise toward the mean, then jitter.
                let eq = [
                    (mean[0] + (c[0] as f64 - mean[0]) * 0.88).clamp(0.0, 1.0) as f32,
                    (mean[1] + (c[1] as f64 - mean[1]) * 0.88).clamp(0.0, 1.0) as f32,
                    (mean[2] + (c[2] as f64 - mean[2]) * 0.88).clamp(0.0, 1.0) as f32,
                ];
                jitter_colour(eq, &mut rng, 0.055)
            };
            let qcol = pack(col);
            if vangogh {
                starts.push((x, y, qcol));
            } else {
                let [mut dx, mut dy] = uv(iy * w + ix).map(|v| v as f64);
                let ang = rng.uniform(-0.06, 0.06);
                let (sin, cos) = ae_detmath::sin_cos(ang);
                let rx = dx * cos - dy * sin;
                let ry = dx * sin + dy * cos;
                dx = rx;
                dy = ry;
                let lh = len * eff / 2.0;
                let pts = [(x - dx * lh, y - dy * lh), (x + dx * lh, y + dy * lh)];
                drawn.capsule(&pts, wid * eff / 2.0, qcol, 0);
            }
        }
        let steps = ((len * eff / 3.5) as i32).max(2) as usize;
        let paths = par_map(starts.len(), workers, |k| {
            trace_field(&uv, w, h, starts[k].0, starts[k].1, 3.5 * eff, steps)
        });
        for (pts, &(_, _, qcol)) in paths.iter().zip(&starts) {
            if pts.len() >= 2 {
                drawn.capsule(pts, wid * eff / 2.0, qcol, 0);
            }
        }
    }
    canvas.draw(drawn, workers);
    let ground_sigma = if vangogh { 13.0 } else { 11.0 };
    let ground = Blur::new(src, w, h, gaussian_kernel((ground_sigma * scale) as f32));
    canvas.ground(&ground, workers);
    canvas.px
}

// ---------------------------------------------------------------------------
// Composition (Lindemeier, Spicker & Deussen 2016)

/// Mode::Composition — hierarchical regions painted
/// back-to-front with per-class brushes, strokes clipped to
/// their region.
fn composition(src: &[Rgb], w: usize, h: usize, s: &Settings, workers: usize) -> Vec<u32> {
    let scale = image_scale(w, h);
    let ss = s.stroke_scale as f64;
    let fine = segment::segment(
        src,
        w,
        h,
        COMP_FINE_STEP,
        COMP_FINE_MIN_SIZE,
        COMP_FINE_BLUR,
        workers,
    );
    let seg = segment::agglomerative(fine, src, COMP_MERGE_DIST, COMP_MAX_REGIONS, workers);
    let members = seg.members();
    // Internal variance per region.
    let var = par_map(seg.n, workers, |r| {
        let m = seg.means[r];
        let mut acc = 0.0f64;
        for run in &members[r] {
            for px in &src[run.start as usize..run.end as usize] {
                for c in 0..3 {
                    let d = px[c] as f64 - m[c] as f64;
                    acc += d * d;
                }
            }
        }
        acc / seg.sizes[r].max(1.0)
    });
    let boxes: Vec<_> = members.iter().map(|m| bounds(m, w)).collect();
    let border: Vec<bool> = boxes
        .iter()
        .map(|b| b.0 == 0 || b.1 == w - 1 || b.2 == 0 || b.3 == h - 1)
        .collect();
    // Region classes: 0 background, 1 mid, 2 detail.
    let total = (w * h) as f64;
    let mut cls = vec![1i32; seg.n];
    for r in 0..seg.n {
        let frac = seg.sizes[r] / total;
        cls[r] = if frac > 0.06 || (border[r] && frac > 0.025 && var[r] < 0.010) {
            0
        } else if var[r] > 0.016 || frac < 0.0035 {
            2
        } else {
            1
        };
    }
    // Paint order: class, then largest first (stable).
    let mut order: Vec<usize> = (0..seg.n).collect();
    order.sort_by(|&a, &b| {
        cls[a].cmp(&cls[b]).then_with(|| {
            seg.sizes[b]
                .partial_cmp(&seg.sizes[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    let grad = luma_gradient(src, w, h, 1.5, workers);
    // Directions and colours are only read along the strokes.
    let tensor = gauss_sampled(w, h, (6.0 * scale) as f32, workers, |i| products(grad[i]));
    let uv = |i: usize| tensor_direction(tensor.at(i));
    // Ground: the coarse region mosaic itself.
    let ground = seg.per_pixel(workers, |l| seg.means[l]);
    let mut canvas = Canvas::from_field(w, h, &ground, workers);
    let labels = seg.labels(workers);
    let thresh = COMP_ERR_THRESH / s.detail as f64;
    // Strokes only overwrite, so drawing through the region mask equals
    // drawing on a temp canvas and compositing the region back: zero
    // overpainting. A region therefore never sees another one's strokes,
    // and all regions can take their coarse brushes first.
    let mut sizes: Vec<f64> = order
        .iter()
        .flat_map(|&r| COMP_BRUSH[cls[r] as usize])
        .map(|b| b * scale * ss)
        .collect();
    sizes.sort_unstable_by(f64::total_cmp);
    sizes.dedup();
    let refs: Vec<Sampled<3>> = sizes
        .iter()
        .map(|rs| gauss_sampled(w, h, (rs * 0.6) as f32, workers, |i| src[i]))
        .collect();
    for level in 0..2 {
        let brush = |r: usize| COMP_BRUSH[cls[r] as usize][level] * scale * ss;
        // Rows of seeds, region by region: (region, row).
        let grid = |r: usize| ((brush(r) * 0.9) as i32).max(3) as usize;
        let rows: Vec<(usize, usize)> = order
            .iter()
            .filter(|&&r| seg.sizes[r] >= 8.0)
            .flat_map(|&r| {
                let (_, _, y0, y1) = boxes[r];
                (y0 + grid(r) / 2..=y1)
                    .step_by(grid(r))
                    .map(move |y| (r, y))
            })
            .collect();
        let strokes = par_map(rows.len(), workers, |k| {
            let (r, y) = rows[k];
            let (x0, x1, ..) = boxes[r];
            let rs = brush(r);
            let ref_img = &refs[sizes.partition_point(|&v| v < rs)];
            let mut out = Vec::new();
            for x in (x0 + grid(r) / 2..=x1).step_by(grid(r)) {
                if labels[y * w + x] != r as i32 {
                    continue;
                }
                let c = unpack(canvas.px[y * w + x]);
                let rp = ref_img.at(y * w + x);
                let err =
                    ((c[0] - rp[0]).abs() + (c[1] - rp[1]).abs() + (c[2] - rp[2]).abs()) / 3.0;
                if err as f64 <= thresh {
                    continue;
                }
                let steps = ((2.2 * rs) / (rs * 0.55)) as i32;
                let steps = steps.max(2) as usize;
                let mut pts = trace_field(&uv, w, h, x as f64, y as f64, rs * 0.55, steps);
                if pts.len() < 2 {
                    pts = vec![(x as f64, y as f64), (x as f64 + rs, y as f64)];
                }
                out.push((pts, pack(rp)));
            }
            out
        });
        let mut drawn = Strokes::default();
        for (&(r, _), strokes) in rows.iter().zip(&strokes) {
            for (pts, colour) in strokes {
                drawn.capsule(pts, 0.75 * brush(r), *colour, r as i32);
            }
        }
        drawn.draw(&mut canvas.px, w, Some(&labels), workers);
    }
    canvas.px
}

// ---------------------------------------------------------------------------
// Render entry points

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    render_with_workers(settings, input, workers(input.width * input.height))
}

/// Threads for a frame of `pixels` pixels.
pub fn workers(pixels: usize) -> usize {
    workers_for(pixels, DEFAULT_MIN_ELEMENTS, 32)
}

/// `region` of the result: every mode's construction is
/// global, so the whole input is painted and the region
/// cropped — the result equals the same pixels of [`render`]
/// bit for bit whenever `input` is the whole layer.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    full.crop(region)
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    let painting = Painting::new(settings, w, h, workers, |i| input.pixels[i]);
    Image::new(w, h, per_pixel(w * h, w, workers, |i| painting.pixel(i)))
}

/// A finished painting next to its (premultiplied) source.
pub struct Painting {
    w: usize,
    src: Vec<Rgb>,
    /// Empty if it is 1 everywhere.
    alpha: Vec<f32>,
    painted: Painted,
    mix: f32,
}

/// The painting of a mode.
enum Painted {
    /// [`pack`]ed.
    Flat(Vec<u32>),
    Shaded(Vec<Rgb>),
}

impl Painting {
    /// Paints the straight image `get(pixel index)`.
    pub fn new(
        settings: Settings,
        w: usize,
        h: usize,
        workers: usize,
        get: impl Fn(usize) -> [f32; 4] + Sync,
    ) -> Self {
        // Clean and premultiply.
        let alpha = per_pixel(w * h, w, workers, |i| sanitize(get(i)[3], 0.0, 1.0, 0.0));
        let src: Vec<Rgb> = per_pixel(w * h, w, workers, |i| {
            let (p, a) = (get(i), alpha[i]);
            [
                finite_or_zero(p[0]) * a,
                finite_or_zero(p[1]) * a,
                finite_or_zero(p[2]) * a,
            ]
        });
        Self::of(settings, w, h, workers, src, alpha)
    }

    /// Paints a premultiplied BGRA8 frame.
    pub fn of_bgra8(
        settings: Settings,
        w: usize,
        h: usize,
        workers: usize,
        data: &[u8],
        stride: usize,
    ) -> Self {
        let mut alpha: Vec<f32> = Vec::new();
        let opaque = is_opaque(data, stride, w, h);
        if !opaque {
            alpha.reserve_exact(w * h);
        }
        let a = blur::Shared(alpha.as_mut_ptr());
        // SAFETY: every number is written, and so is every row of `alpha`,
        // each by one thread.
        let src = unsafe {
            new_rows(w * h, w, 16, workers, |y0, rows: &mut [Rgb]| {
                for (k, row) in rows.chunks_exact_mut(w).enumerate() {
                    let y = y0 + k;
                    let alpha = (!opaque).then(|| a.part(y * w, w));
                    frame::row_in(&data[y * stride..][..4 * w], row, alpha);
                }
            })
        };
        if !opaque {
            // SAFETY: written above.
            unsafe { alpha.set_len(w * h) };
        }
        Self::of(settings, w, h, workers, src, alpha)
    }

    fn of(
        settings: Settings,
        w: usize,
        h: usize,
        workers: usize,
        src: Vec<Rgb>,
        alpha: Vec<f32>,
    ) -> Self {
        let s = settings.sanitized();
        let painted = match s.mode {
            // Nothing of the painting is seen.
            _ if w == 0 || h == 0 || s.mix == 0.0 => Painted::Flat(vec![0; w * h]),
            Mode::Painterly => Painted::Flat(painterly(&src, w, h, &s, workers)),
            Mode::PaintTexture => Painted::Shaded(paint_texture(&src, w, h, &s, workers)),
            Mode::Moments => Painted::Flat(moments(&src, w, h, &s, workers)),
            Mode::ArtisticVision => Painted::Flat(artistic_vision(&src, w, h, &s, workers)),
            Mode::Impressionism => Painted::Flat(hays_essa_strokes(&src, w, h, &s, false, workers)),
            Mode::Pointillism => Painted::Flat(pointillism(&src, w, h, &s, workers)),
            Mode::VanGogh => Painted::Flat(hays_essa_strokes(&src, w, h, &s, true, workers)),
            Mode::Composition => Painted::Flat(composition(&src, w, h, &s, workers)),
        };
        Self {
            w,
            src,
            alpha,
            painted,
            mix: s.mix,
        }
    }

    /// One straight pixel: the mix blends in premultiplied space.
    pub fn pixel(&self, i: usize) -> [f32; 4] {
        let painted = match &self.painted {
            Painted::Flat(px) => unpack(px[i]),
            Painted::Shaded(px) => px[i],
        };
        let alpha = self.alpha.get(i).copied().unwrap_or(1.0);
        frame::blend(self.src[i], painted, self.mix, alpha)
    }

    /// The painting of a BGRA8 frame as one.
    pub fn write_bgra8(&self, out: &mut [u8], stride: usize, workers: usize) {
        let w = self.w;
        if w == 0 {
            return;
        }
        let opaque = self.alpha.is_empty();
        par_rows(out, stride, 32, workers, |y0, rows| {
            for (k, out) in rows.chunks_mut(stride).enumerate() {
                let row = (y0 + k) * w..(y0 + k + 1) * w;
                let out = &mut out[..4 * w];
                let paint = match &self.painted {
                    Painted::Flat(px) if opaque && self.mix == 1.0 => {
                        with_avx2(|| frame::row_plain(&px[row.clone()], out));
                        continue;
                    }
                    Painted::Flat(px) => frame::Paint::Flat(&px[row.clone()]),
                    Painted::Shaded(px) => frame::Paint::Shaded(&px[row.clone()]),
                };
                let alpha = (!opaque).then(|| &self.alpha[row.clone()]);
                frame::row_out(&self.src[row], paint, self.mix, alpha, out);
            }
        });
    }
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

    /// A colourful synthetic "photo": smooth gradient plus
    /// two discs plus fine deterministic texture (so the
    /// painters' error maps have something to bite on),
    /// opaque.
    fn photo(w: usize, h: usize) -> Image {
        image(w, h, |x, y| {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let tex = ((x * 7 + y * 13) % 5) as f32 * 0.03 - 0.06;
            let mut p = [
                fx * 0.7 + 0.1 + tex,
                fy * 0.6 + 0.15 - tex,
                0.5 - fx * 0.3 + tex * 0.5,
                1.0,
            ];
            let d1 =
                ((x as f32 - w as f32 * 0.3).powi(2) + (y as f32 - h as f32 * 0.4).powi(2)).sqrt();
            if d1 < w as f32 * 0.18 {
                p = [0.85, 0.3, 0.25, 1.0];
            }
            let d2 =
                ((x as f32 - w as f32 * 0.7).powi(2) + (y as f32 - h as f32 * 0.65).powi(2)).sqrt();
            if d2 < w as f32 * 0.13 {
                p = [0.2, 0.35, 0.8, 1.0];
            }
            p
        })
    }

    const ALL_MODES: [Mode; 8] = [
        Mode::Painterly,
        Mode::PaintTexture,
        Mode::Moments,
        Mode::ArtisticVision,
        Mode::Impressionism,
        Mode::Pointillism,
        Mode::VanGogh,
        Mode::Composition,
    ];

    #[test]
    fn defaults_are_the_prototypes() {
        let d = Settings::default();
        assert_eq!(d.stroke_scale, 1.0);
        assert_eq!(d.detail, 1.0);
        assert_eq!(d.mix, 1.0);
        assert_eq!(d.relief, 1.0);
        assert_eq!(d.swirl, 1.0);
        assert_eq!(d.seed, 0);
        assert_eq!(d.mode, Mode::Painterly);
        // All defaults are f32-exact (no host widening to model).
        for v in [d.stroke_scale, d.detail, d.mix, d.relief, d.swirl] {
            assert_eq!(v as f64, (v as f32) as f64);
        }
        assert_eq!(PAINTERLY_RADII, [15.0, 8.0, 4.0]);
        assert_eq!(PAINTERLY_THRESH, 0.055);
        assert_eq!(PAINTERLY_TOL, 0.16);
        assert_eq!(MOMENTS_PASSES, [(44.0, 0.17), (22.0, 0.17)]);
        assert_eq!(Mode::LABELS.len(), 8);
        assert_eq!(Mode::from_popup(1), Mode::Painterly);
        assert_eq!(Mode::from_popup(8), Mode::Composition);
        assert_eq!(Mode::from_popup(99), Mode::Painterly);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            stroke_scale: 100.0,
            detail: 0.0,
            mix: 2.0,
            relief: f32::NAN,
            swirl: -1.0,
            seed: i32::MAX,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.stroke_scale, STROKE_SCALE_MAX);
        assert_eq!(s.detail, DETAIL_MIN);
        assert_eq!(s.mix, 1.0);
        assert_eq!(s.relief, 1.0);
        assert_eq!(s.swirl, 0.0);
        assert_eq!(s.seed, SEED_MAX);
    }

    #[test]
    fn percentile_interpolates_like_numpy() {
        let v: Vec<f32> = (0..=10).map(|i| i as f32).collect();
        assert_eq!(percentile(&v, 0.0, 3), 0.0);
        assert_eq!(percentile(&v, 50.0, 3), 5.0);
        assert_eq!(percentile(&v, 100.0, 3), 10.0);
        assert!((percentile(&v, 55.0, 3) - 5.5).abs() < 1e-6);
        assert_eq!(percentile(&[], 55.0, 3), 0.0);
    }

    #[test]
    fn gaussian_blur_keeps_constants_and_spreads_a_delta() {
        let flat = vec![0.7f32; 64];
        let out = gauss_plane(&flat, 8, 8, 1.0, 1);
        assert!(out.iter().all(|&v| (v - 0.7).abs() < 1e-6));
        let mut delta = vec![0.0f32; 81];
        delta[40] = 1.0;
        let out = gauss_plane(&delta, 9, 9, 1.0, 1);
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "mass preserved: {sum}");
        assert!(out[40] > out[41] && out[41] > out[42]);
        assert_eq!(gauss_plane(&delta, 9, 9, 0.0, 1), delta);
    }

    #[test]
    fn gradient_is_numpy_central_differences() {
        // f(x, y) = x + 10y on a 5x4 plane.
        let (w, h) = (5, 4);
        let plane: Vec<f32> = (0..w * h)
            .map(|i| (i % w) as f32 + 10.0 * (i / w) as f32)
            .collect();
        let grad = gradient(&plane, w, h, 1);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(grad[y * w + x][0], 1.0, "gx at ({x},{y})");
                assert_eq!(grad[y * w + x][1], 10.0, "gy at ({x},{y})");
            }
        }
    }

    #[test]
    fn reflect_index_mirrors_about_the_edge() {
        // numpy pad 'reflect' of [a, b, c]: indices -2..=4 map
        // to c b | a b c | b a.
        let want = [2, 1, 0, 1, 2, 1, 0];
        for (k, i) in (-2..=4).enumerate() {
            assert_eq!(reflect_index(i, 3), want[k], "index {i}");
        }
        assert_eq!(reflect_index(-5, 1), 0);
    }

    #[test]
    fn edt_matches_brute_force() {
        let (w, h) = (13, 11);
        let mut rng = Rng::new(42);
        let mut mask = vec![false; w * h];
        for m in mask.iter_mut() {
            *m = rng.next_f64() < 0.7;
        }
        mask[0] = false; // guarantee a background pixel
        let dt = edt_squared(&mask, w, h, 1);
        for y in 0..h {
            for x in 0..w {
                let mut best = i32::MAX;
                for by in 0..h {
                    for bx in 0..w {
                        if !mask[by * w + bx] {
                            let d = (x as i32 - bx as i32).pow(2) + (y as i32 - by as i32).pow(2);
                            best = best.min(d);
                        }
                    }
                }
                if mask[y * w + x] {
                    assert_eq!(dt[y * w + x], best, "at ({x},{y})");
                } else {
                    assert_eq!(dt[y * w + x], 0, "background at ({x},{y})");
                }
            }
        }
        // A solid block: centre distance is to its border.
        let solid = vec![true; 25];
        let mut ring = solid.clone();
        for i in 0..25 {
            let (x, y) = (i % 5, i / 5);
            if x == 0 || y == 0 || x == 4 || y == 4 {
                ring[i] = false;
            }
        }
        let dt = edt_squared(&ring, 5, 5, 1);
        assert_eq!(dt[2 * 5 + 2], 4); // centre is 2 px from the ring of zeros
    }

    #[test]
    fn thinning_keeps_a_line_and_shrinks_a_block() {
        // A 1-px horizontal line is already a skeleton.
        let (w, h) = (16, 16);
        let mut line = vec![false; w * h];
        for x in 2..14 {
            line[8 * w + x] = true;
        }
        assert_eq!(thin(&line, w, h, 1), line);
        // A solid 9x9 block thins to something strictly inside
        // with far fewer pixels.
        let mut block = vec![false; w * h];
        for y in 3..12 {
            for x in 3..12 {
                block[y * w + x] = true;
            }
        }
        let skel = thin(&block, w, h, 1);
        let n: usize = skel.iter().filter(|&&b| b).count();
        assert!(n > 0 && n < 20, "skeleton pixels: {n}");
        for y in 0..h {
            for x in 0..w {
                if skel[y * w + x] {
                    assert!((4..11).contains(&x) && (4..11).contains(&y));
                }
            }
        }
    }

    #[test]
    fn segmentation_splits_two_colours() {
        let (w, h) = (40, 30);
        let src: Vec<Rgb> = (0..w * h)
            .map(|i| {
                if i % w < w / 2 {
                    [0.1, 0.1, 0.1]
                } else {
                    [0.9, 0.85, 0.8]
                }
            })
            .collect();
        let seg = segment(&src, w, h, 0.10, 200.0, 1.2, 1);
        assert_eq!(seg.n, 2, "two regions, got {}", seg.n);
        let labels = seg.labels(1);
        assert!(labels.iter().all(|&l| l == 0 || l == 1));
        assert_eq!(labels[0], labels[5]);
        assert_ne!(labels[0], labels[w - 1]);
    }

    #[test]
    fn mix_zero_is_identity_for_every_mode() {
        let img = photo(72, 54);
        for mode in ALL_MODES {
            let s = Settings {
                mix: 0.0,
                mode,
                ..Settings::default()
            };
            let out = render_with_workers(s, &img, 1);
            assert_eq!(out.pixels, img.pixels, "mode {mode:?}");
        }
    }

    #[test]
    fn every_mode_changes_a_photo_and_stays_in_range() {
        let img = photo(160, 120);
        for mode in ALL_MODES {
            let s = Settings {
                mode,
                ..Settings::default()
            };
            let out = render_with_workers(s, &img, 1);
            assert_eq!((out.width, out.height), (160, 120));
            let mut changed = 0usize;
            for (a, b) in out.pixels.iter().zip(&img.pixels) {
                for c in 0..4 {
                    assert!(a[c].is_finite(), "mode {mode:?} channel {c}");
                    assert!((-0.001..=1.001).contains(&a[c]), "mode {mode:?}: {a:?}");
                }
                if (a[0] - b[0]).abs() > 0.02
                    || (a[1] - b[1]).abs() > 0.02
                    || (a[2] - b[2]).abs() > 0.02
                {
                    changed += 1;
                }
            }
            assert!(
                changed > (160 * 120) / 6,
                "mode {mode:?} changed only {changed} pixels"
            );
            assert!(
                out.pixels.iter().all(|p| p[3] == 1.0),
                "mode {mode:?} keeps alpha"
            );
        }
    }

    #[test]
    fn renders_are_deterministic_and_seed_sensitive() {
        let img = photo(160, 120);
        for mode in [Mode::Painterly, Mode::VanGogh, Mode::Moments] {
            let s = Settings {
                mode,
                ..Settings::default()
            };
            let a = render_with_workers(s, &img, 1);
            let b = render_with_workers(s, &img, 1);
            assert_eq!(a.pixels, b.pixels, "mode {mode:?} deterministic");
            let s2 = Settings { seed: 5, ..s };
            let c = render_with_workers(s2, &img, 1);
            assert_ne!(a.pixels, c.pixels, "mode {mode:?} reacts to Seed");
        }
    }

    #[test]
    fn worker_count_does_not_change_the_result() {
        let img = photo(96, 80);
        for mode in [Mode::Painterly, Mode::PaintTexture, Mode::Composition] {
            let s = Settings {
                mode,
                ..Settings::default()
            };
            let a = render_with_workers(s, &img, 1);
            let b = render_with_workers(s, &img, 4);
            assert_eq!(a.pixels, b.pixels, "mode {mode:?}");
        }
    }

    #[test]
    fn region_render_is_the_full_render_cropped() {
        let img = photo(96, 80);
        let s = Settings {
            mode: Mode::Painterly,
            ..Settings::default()
        };
        let full = render_with_workers(s, &img, 1);
        let region = Region {
            x: 10,
            y: 12,
            width: 50,
            height: 38,
        };
        let part = render_region(s, &img, region);
        assert_eq!((part.width, part.height), (50, 38));
        for y in 0..38 {
            for x in 0..50 {
                assert_eq!(
                    part.pixels[y * 50 + x],
                    full.pixels[(y + 12) * 96 + (x + 10)]
                );
            }
        }
    }

    #[test]
    fn alpha_is_preserved_and_colours_do_not_leak() {
        // Left half opaque red, right half transparent with a
        // hidden green: the painting must not turn the hidden
        // green into visible colour (premultiplied pipeline).
        let img = image(64, 48, |x, _| {
            if x < 32 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 1.0, 0.0, 0.0]
            }
        });
        let out = render_with_workers(Settings::default(), &img, 1);
        for (i, p) in out.pixels.iter().enumerate() {
            if i % 64 >= 32 {
                assert_eq!(p[3], 0.0);
                assert_eq!([p[0], p[1], p[2]], [0.0, 0.0, 0.0], "no leak at {i}");
            }
        }
    }

    #[test]
    fn trace_stroke_follows_the_perpendicular() {
        // Constant gradient pointing +x: strokes run along y.
        let (w, h) = (40, 40);
        let ref_img: Vec<Rgb> = (0..w * h)
            .map(|i| {
                let v = (i % w) as f32 / w as f32;
                [v, v, v]
            })
            .collect();
        let grad = |_: usize, _: usize| [1.0f32, 0.0];
        let pts = trace_stroke(
            |x, y| ref_img[y * w + x],
            grad,
            w,
            h,
            20,
            20,
            2.0,
            [0.5, 0.5, 0.5],
            10,
            10.0,
        );
        assert!(pts.len() > 2);
        for &(px, _) in &pts {
            assert!((px - 20.0).abs() < 0.01, "x stays: {px}");
        }
        let last_y = pts[pts.len() - 1].1;
        assert!((last_y - 20.0).abs() > 5.0, "walked along y: {last_y}");
    }

    #[test]
    fn flat_image_paints_without_panicking() {
        let img = image(48, 36, |_, _| [0.4, 0.5, 0.6, 1.0]);
        for mode in ALL_MODES {
            let s = Settings {
                mode,
                ..Settings::default()
            };
            let out = render_with_workers(s, &img, 1);
            assert!(out.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
    }
    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = photo(1920, 1080);
        for mode in [
            Mode::Painterly,
            Mode::PaintTexture,
            Mode::Moments,
            Mode::ArtisticVision,
            Mode::Composition,
            Mode::VanGogh,
        ] {
            for (name, s) in [
                (
                    "default",
                    Settings {
                        mode,
                        ..Settings::default()
                    },
                ),
                (
                    "stroke 0.25",
                    Settings {
                        mode,
                        stroke_scale: 0.25,
                        ..Settings::default()
                    },
                ),
                (
                    "stroke 0.05",
                    Settings {
                        mode,
                        stroke_scale: STROKE_SCALE_MIN,
                        ..Settings::default()
                    },
                ),
                (
                    "detail 0.1 relief max",
                    Settings {
                        mode,
                        detail: DETAIL_MIN,
                        relief: RELIEF_MAX,
                        ..Settings::default()
                    },
                ),
            ] {
                let t = std::time::Instant::now();
                let out = render(s, &img);
                assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
                eprintln!(
                    "BENCH {mode:?} {name}: {:.0} ms",
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }
}
