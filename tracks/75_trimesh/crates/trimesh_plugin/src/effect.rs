//! Sa_trimesh: approximate the frame with a triangle
//! mesh. A faithful Rust port of the author's own
//! `Sa_trimesh` (After Effects C++, `Sabia_effects`
//! pack; core in `Sa_trimeshMath.h`, render passes in
//! `Sa_trimesh.cpp`).
//!
//! The pipeline is the original's seven stages:
//!
//! 1. decode the input into a float plane in the
//!    working colour space, reduced by S;
//! 2. score every plane pixel by how much a triangle
//!    there would have to average away (importance);
//! 3. choose the vertices, density following the score
//!    (border ring + a 512-bin log histogram that lands
//!    on the requested count exactly);
//! 4. Delaunay-triangulate them (Bowyer-Watson, robust
//!    determinant in-circle test);
//! 5. paint triangle indices into the reduced plane,
//!    and separately into a window of the full frame;
//! 6. average the reduced plane over each triangle;
//! 7. write the output from the full-resolution ids and
//!    those averages.
//!
//! THE MESH IS GLOBAL. A vertex outside the requested
//! rectangle can own a triangle covering pixels inside
//! it, and vertex placement depends on the importance
//! of the whole picture, so there is no finite margin
//! that makes a sub-region exact. The plug-in therefore
//! asks AE for the whole layer (input margin = layer
//! width + height, output margin 0 — the original's
//! PreRender, the pack's "whole layer" exception), and
//! this core always builds the mesh over the entire
//! input it is handed. Only the painting and shading
//! are windowed, which the original's test [7] pins as
//! answer-preserving.
//!
//! Everything is anchored to LAYER coordinates:
//! candidate points come from a grid indexed in layer
//! space and jittered by a hash of that index, so the
//! same layer position always produces the same
//! candidate, whatever buffer the caller holds.
//!
//! Precision: the original computes in f32 (the
//! in-circle test and cross products in f64, as here).
//! This port runs in f64 with `ae_detmath`
//! transcendentals (pow for the Detail exponent, ln for
//! the selection histogram) and `ae_color::cbrt` for
//! OKLab, so the native preview and the Windows .aex
//! agree bit for bit. Against the f32 original the
//! difference is confined to the residue class the
//! cross-check in the track README measures: pixels
//! whose triangle id flips where an f32/f64 rounding
//! difference crosses a histogram bin edge, an
//! in-circle sign, or a rasteriser edge test.

pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Triangle Count valid minimum (SA_TRI_COUNT_MIN).
pub const COUNT_MIN: i32 = 4;
/// Triangle Count valid maximum (SA_TRI_COUNT_MAX).
pub const COUNT_MAX: i32 = 30000;
/// Triangle Count default (SA_TRI_COUNT_DFLT).
pub const COUNT_DEFAULT: i32 = 2000;
/// Triangle Count slider travel maximum (the valid
/// range runs to [`COUNT_MAX`]).
pub const COUNT_SLIDER_MAX: i32 = 8000;
/// A Delaunay triangulation of n points never exceeds
/// 2n triangles, so the point budget follows from the
/// triangle budget (SA_TRI_POINTS_MAX).
pub const POINTS_MAX: i32 = COUNT_MAX / 2 + 64;
/// Analysis samples wanted per triangle
/// (SA_TRI_ANALYSIS_PPT). 64 is not arbitrary: the
/// candidate grid puts vertices about
/// sqrt(W*H / (4*count)) output pixels apart, so at 64
/// analysis pixels per triangle there are still four
/// analysis samples between neighbouring candidates
/// and the density estimate is not aliased by the
/// reduction.
pub const ANALYSIS_PPT: i32 = 64;
/// The analysis reduction cap (SA_TRI_ANALYSIS_MAX):
/// where the loss of fine detail in the importance map
/// starts to show as vertices no longer finding thin
/// bright lines.
pub const ANALYSIS_MAX: i32 = 4;
/// Point-selection histogram resolution
/// (SA_TRI_SEL_BINS).
pub const SEL_BINS: usize = 512;
/// Detail valid range (SA_TRI_DETAIL_MIN / MAX).
pub const DETAIL_MIN: f64 = 0.0;
/// See [`DETAIL_MIN`].
pub const DETAIL_MAX: f64 = 10.0;

/// The slider's range end for Il Max (larger values can be typed in).
pub const SLIDER_DETAIL_MAX: f64 = 4.0;
/// Detail default (SA_TRI_DETAIL_DFLT).
pub const DETAIL_DEFAULT: f64 = 1.0;
/// Importance weight valid maximum, percent
/// (SA_TRI_WEIGHT_MAX).
pub const WEIGHT_MAX: f64 = 1000.0;

/// The slider's range end for Ht Max (larger values can be typed in).
pub const SLIDER_WEIGHT_MAX: f64 = 200.0;
/// Random Seed valid maximum (SA_TRI_SEED_MAX).
pub const SEED_MAX: i32 = 9999;
/// Random Seed slider travel maximum.
pub const SEED_SLIDER_MAX: i32 = 100;
/// How far outside the point cloud the Bowyer-Watson
/// super-triangle sits, as a multiple of the cloud's
/// own radius (SA_TRI_SUPER_SCALE). Measured by the
/// original, not guessed: too small a super-triangle
/// silently loses triangles along the hull; 1024 is
/// twice past where the hull area converges and still
/// far from where the doubles in the in-circle test
/// start to suffer.
pub const SUPER_SCALE: f64 = 1024.0;

/// The analysis reduction for a layer of `w` x `h`
/// and a triangle target: chosen so each triangle
/// still gets at least [`ANALYSIS_PPT`] samples. A
/// function of the LAYER size and the count only —
/// never of the buffer that happened to arrive — so
/// every request agrees about S and therefore about
/// the whole mesh (the original's
/// `sa_tri_analysis_scale`).
pub fn analysis_scale(w: i32, h: i32, target_tris: i32) -> i32 {
    if w < 1 || h < 1 || target_tris < 1 {
        return 1;
    }
    let want = target_tris as f64 * ANALYSIS_PPT as f64;
    let mut s = ((w as f64 * h as f64) / want).sqrt().floor() as i32;
    if s < 1 {
        s = 1;
    }
    if s > ANALYSIS_MAX {
        s = ANALYSIS_MAX;
    }
    s
}

/// Colour space, for both the importance measure and
/// the triangle averages (the Color Space popup). The
/// order is the popup's order and is persisted in
/// saved projects: append only, never reorder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Rgb,
    Oklab,
}

impl Space {
    pub const LABELS: [&str; 2] = ["RGB", "OKLab"];
    pub const DEFAULT: Space = Space::Rgb;

    /// Popup values are 1-based, as in the original's
    /// enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Space::Oklab,
            _ => Space::Rgb,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            Space::Rgb => 1,
            Space::Oklab => 2,
        }
    }
}

/// What is drawn (the Output popup). Persisted order,
/// as above.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Flat,
    Wireframe,
    FlatWire,
}

impl Output {
    pub const LABELS: [&str; 3] = ["Flat", "Wireframe", "Flat + Wireframe"];
    pub const DEFAULT: Output = Output::Flat;

    /// Popup values are 1-based, as in the original's
    /// enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Output::Wireframe,
            3 => Output::FlatWire,
            _ => Output::Flat,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            Output::Flat => 1,
            Output::Wireframe => 2,
            Output::FlatWire => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Triangle Count: the triangle budget the point
    /// selection lands on (valid 4..20000).
    pub count: i32,
    /// Detail: exponent on the importance (0.1..4).
    /// Above 1 the busy areas take points away from
    /// the quiet ones; below 1 the mesh flattens out
    /// towards uniform.
    pub detail: f64,
    /// Edge Importance, as a fraction (host: 0..200%).
    pub w_edge: f64,
    /// Luminance Importance, as a fraction.
    pub w_luma: f64,
    /// Color Importance, as a fraction.
    pub w_color: f64,
    /// Uniform: floor under the importance, as a
    /// fraction, so flat areas still get some points.
    pub uniform: f64,
    /// Random: hashed noise added to the importance,
    /// as a fraction.
    pub random: f64,
    /// Working colour space.
    pub space: Space,
    /// What is drawn.
    pub output: Output,
    /// Wire colour, straight RGB (host: 8-bit colour
    /// divided by 255).
    pub wire_color: [f64; 3],
    /// Random Seed (host: 0..9999).
    pub seed: i32,
    /// Blend with the original, 0..1.
    pub amount: f64,
    /// Source pixels per analysis pixel, decided at
    /// PreRender from the LAYER size; 0 means "compute
    /// it from the input" (the preview, whose input IS
    /// the layer at the rendered resolution).
    pub ascale: i32,
}

impl Default for Settings {
    /// The original's parameter defaults
    /// (`sa_tri_params_init` plus the ParamsSetup
    /// defaults).
    fn default() -> Self {
        Self {
            count: COUNT_DEFAULT,
            detail: DETAIL_DEFAULT,
            w_edge: 1.0,
            w_luma: 0.5,
            w_color: 0.5,
            uniform: 0.15,
            random: 0.0,
            space: Space::DEFAULT,
            output: Output::DEFAULT,
            wire_color: [0.0, 0.0, 0.0],
            seed: 0,
            amount: 1.0,
            ascale: 0,
        }
    }
}

impl Settings {
    /// The original's read-path clamps (`sa_read_params`
    /// plus the SmartRender `sa_clamp01` on Amount),
    /// applied to host-converted values; non-finite
    /// values fall back to the defaults (the kit's
    /// convention — the original's clamps would pass a
    /// NaN through). The importance weights are NOT
    /// clamped: the original does not clamp them on
    /// read either (the host's valid range does).
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f64, lo: f64, hi: f64, fallback: f64| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let finite = |v: f64, fallback: f64| if v.is_finite() { v } else { fallback };
        Self {
            count: self.count.clamp(COUNT_MIN, COUNT_MAX),
            detail: keep(self.detail, DETAIL_MIN, DETAIL_MAX, d.detail),
            w_edge: finite(self.w_edge, d.w_edge),
            w_luma: finite(self.w_luma, d.w_luma),
            w_color: finite(self.w_color, d.w_color),
            uniform: keep(self.uniform, 0.0, 1.0, d.uniform),
            random: keep(self.random, 0.0, 1.0, d.random),
            space: self.space,
            output: self.output,
            wire_color: [
                finite(self.wire_color[0], 0.0),
                finite(self.wire_color[1], 0.0),
                finite(self.wire_color[2], 0.0),
            ],
            seed: self.seed,
            amount: keep(self.amount, 0.0, 1.0, d.amount),
            ascale: self.ascale.clamp(0, ANALYSIS_MAX),
        }
    }

    /// The input checkout margin the original's
    /// PreRender asks for: the whole layer, on purpose
    /// (`in_data->width + in_data->height` when Amount
    /// is positive, else 0). The mesh is global — a
    /// partial region does not give a slightly worse
    /// answer, it gives a DIFFERENT triangulation, and
    /// the boundary between two such regions is a hard
    /// geometric seam. The OUTPUT margin is zero: the
    /// mesh is clipped to the picture, so nothing is
    /// ever painted outside where the input already had
    /// content.
    pub fn checkout_margin(&self, layer_w: i32, layer_h: i32) -> i32 {
        if self.sanitized().amount > 0.0 {
            layer_w.max(0) + layer_h.max(0)
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar helpers (the original's SaMath.h, in f64)

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

fn clampi(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Rec.709 luma, the same weights AE's own effects use.
fn luminance(r: f64, g: f64, b: f64) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Undo premultiplication, the original's
/// `sa_unpremul`: at alpha 1 the pixel passes through
/// untouched; at (near-)zero alpha the colour is
/// unrecoverable and reads as zero — nothing
/// downstream can see it, because it is multiplied by
/// the alpha again on the way out.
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

/// The original's `sa_premul`.
fn premul(rgba: &mut [f64; 4]) {
    let a = rgba[3];
    if a == 1.0 {
        return;
    }
    rgba[0] *= a;
    rgba[1] *= a;
    rgba[2] *= a;
}

// ---------------------------------------------------------------------------
// Deterministic hashing (SaMath.h's Wang hash; integer
// arithmetic, so identical in any float precision)

fn hash_u32(mut x: u32) -> u32 {
    x = (x ^ 61) ^ (x >> 16);
    x = x.wrapping_add(x << 3);
    x = x ^ (x >> 4);
    x = x.wrapping_mul(0x27d4eb2d);
    x = x ^ (x >> 15);
    x
}

fn hash2(x: i32, y: i32) -> u32 {
    hash_u32((x as u32).wrapping_mul(0x9e3779b9) ^ hash_u32(y as u32))
}

/// Uniform value in [0, 1) from an integer lattice
/// point. The value is k / 2^24 with k < 2^24, exactly
/// representable in f64 (and in the original's f32).
fn rand2(x: i32, y: i32) -> f64 {
    (hash2(x, y) >> 8) as f64 * (1.0 / 16777216.0)
}

fn rand3(x: i32, y: i32, z: i32) -> f64 {
    (hash_u32(hash2(x, y) ^ hash_u32((z as u32).wrapping_mul(0x85ebca6b))) >> 8) as f64
        * (1.0 / 16777216.0)
}

// ---------------------------------------------------------------------------
// Colour space (Sa_trimeshMath.h)
//
// The original's OKLab is applied to the working
// values as they stand (no linearisation step), with
// Ottosson's constants. ae_color's OKLab converts
// LINEAR RGB, so it is not a drop-in for this; only
// its deterministic cube root is reused.

/// Sign-preserving cube root: AE's float pipeline is
/// allowed to carry negative channel values and the
/// cube root of a negative is well defined, but
/// pow(x, 1/3) of one is not.
fn cbrt_signed(x: f64) -> f64 {
    if x > 0.0 {
        ae_color::cbrt(x)
    } else if x < 0.0 {
        -ae_color::cbrt(-x)
    } else {
        0.0
    }
}

fn oklab_from_rgb(rgb: [f64; 3]) -> [f64; 3] {
    let l = 0.4122214708 * rgb[0] + 0.5363325363 * rgb[1] + 0.0514459929 * rgb[2];
    let m = 0.2119034982 * rgb[0] + 0.6806995451 * rgb[1] + 0.1073969566 * rgb[2];
    let s = 0.0883024619 * rgb[0] + 0.2817188376 * rgb[1] + 0.6299787005 * rgb[2];

    let l_ = cbrt_signed(l);
    let m_ = cbrt_signed(m);
    let s_ = cbrt_signed(s);

    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn lab4(samples: [[f64; 4]; 4]) -> [[f64; 4]; 3] {
    use std::arch::x86_64::*;
    let f = _mm256_set1_pd;
    let add = _mm256_add_pd;
    let sub = _mm256_sub_pd;
    let mul = _mm256_mul_pd;
    let load =
        |i: usize| _mm256_setr_pd(samples[0][i], samples[1][i], samples[2][i], samples[3][i]);
    let (r, g, b) = (load(0), load(1), load(2));
    let root = |x: __m256d| {
        // Mirror ae_color::cbrt's seed and all six Newton steps.
        let bits: [u64; 4] = unsafe { std::mem::transmute(x) };
        let mut y: __m256d =
            unsafe { std::mem::transmute(bits.map(|v| v / 3 + 0x2A9F_7893_782D_A1CE)) };
        for _ in 0..6 {
            y = sub(
                y,
                _mm256_div_pd(sub(mul(mul(y, y), y), x), mul(mul(f(3.), y), y)),
            );
        }
        _mm256_and_pd(y, _mm256_cmp_pd::<_CMP_GT_OQ>(x, f(0.)))
    };
    let mix = |a, c, d| root(add(add(mul(f(a), r), mul(f(c), g)), mul(f(d), b)));
    let l = mix(0.4122214708, 0.5363325363, 0.0514459929);
    let m = mix(0.2119034982, 0.6806995451, 0.1073969566);
    let s = mix(0.0883024619, 0.2817188376, 0.6299787005);
    let v = [
        sub(
            add(mul(f(0.2104542553), l), mul(f(0.7936177850), m)),
            mul(f(0.0040720468), s),
        ),
        add(
            sub(mul(f(1.9779984951), l), mul(f(2.4285922050), m)),
            mul(f(0.4505937099), s),
        ),
        sub(
            add(mul(f(0.0259040371), l), mul(f(0.7827717662), m)),
            mul(f(0.8086757660), s),
        ),
    ];
    unsafe { std::mem::transmute(v) }
}

fn rgb_from_oklab(lab: [f64; 3]) -> [f64; 3] {
    let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
    let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
    let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

/// Into the working space. Channel 0 is always the
/// lightness-like one, so the importance measure can
/// split "brightness changed" from "colour changed"
/// without caring which space it is in.
pub fn to_space(rgb: [f64; 3], space: Space) -> [f64; 3] {
    match space {
        Space::Oklab => oklab_from_rgb(rgb),
        Space::Rgb => {
            let l = luminance(rgb[0], rgb[1], rgb[2]);
            [l, rgb[0] - l, rgb[2] - l]
        }
    }
}

/// Out of the working space.
pub fn from_space(v: [f64; 3], space: Space) -> [f64; 3] {
    match space {
        Space::Oklab => rgb_from_oklab(v),
        Space::Rgb => {
            /* The RGB "space" above is an exactly
            invertible rotation, not an approximation:
            r and b come straight back and g falls out
            of the luminance definition. */
            let r = v[1] + v[0];
            let b = v[2] + v[0];
            let g = (v[0] - 0.2126 * r - 0.0722 * b) / 0.7152;
            [r, g, b]
        }
    }
}

// ---------------------------------------------------------------------------
// The mesh core (Sa_trimeshMath.h)

/// A mesh vertex, in the coordinate space of the
/// plane it was selected on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pt {
    pub x: f64,
    pub y: f64,
}

/// A mesh triangle: three indices into the point
/// array, counter-clockwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tri {
    pub a: i32,
    pub b: i32,
    pub c: i32,
}

/// The core's working parameters (the original's
/// `SaTriParams`): the settings with the plane origin
/// and the analysis scale resolved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriParams {
    pub target_tris: i32,
    /// Exponent on importance: >1 concentrates.
    pub detail: f64,
    pub w_edge: f64,
    pub w_luma: f64,
    pub w_color: f64,
    /// Floor, so flat areas still get some points.
    pub uniform: f64,
    /// Hashed noise added to the importance.
    pub random: f64,
    pub space: Space,
    pub seed: i32,
    /// Plane origin in LAYER pixels.
    pub ox: i32,
    /// See [`TriParams::ox`].
    pub oy: i32,
    /// Output pixels per analysis pixel. Everything
    /// hashed for a position is hashed at LAYER scale
    /// — analysis coordinate times this, plus the
    /// origin — so reducing the analysis plane moves
    /// no vertex and changes no noise value.
    pub scale: i32,
}

impl TriParams {
    pub fn from_settings(s: &Settings, origin: (i32, i32), scale: i32) -> Self {
        Self {
            target_tris: s.count,
            detail: s.detail,
            w_edge: s.w_edge,
            w_luma: s.w_luma,
            w_color: s.w_color,
            uniform: s.uniform,
            random: s.random,
            space: s.space,
            seed: s.seed,
            ox: origin.0,
            oy: origin.1,
            scale,
        }
    }
}

/// Analysis coordinate -> layer coordinate, for
/// anything that hashes a position.
fn layer_x(x: i32, p: &TriParams) -> i32 {
    x * p.scale + p.ox
}

/// See [`layer_x`].
fn layer_y(y: i32, p: &TriParams) -> i32 {
    y * p.scale + p.oy
}

fn minf3(a: f64, b: f64, c: f64) -> f64 {
    let m = if a < b { a } else { b };
    if m < c {
        m
    } else {
        c
    }
}

fn maxf3(a: f64, b: f64, c: f64) -> f64 {
    let m = if a > b { a } else { b };
    if m > c {
        m
    } else {
        c
    }
}

/// Edge-clamped plane fetch (the original's
/// `sa_tri_at`).
fn plane_at(plane: &[[f64; 4]], w: i32, h: i32, x: i32, y: i32) -> [f64; 4] {
    let cx = clampi(x, 0, w - 1);
    let cy = clampi(y, 0, h - 1);
    plane[cy as usize * w as usize + cx as usize]
}

/// How much a triangle placed here would have to
/// average away.
///
/// Three separable measures rather than one, because
/// they pick out different pictures: `edge` finds
/// outlines, `luma` finds shading gradients that have
/// no outline at all, and `color` finds boundaries
/// between areas of equal brightness that an edge
/// detector on luminance cannot see. A single combined
/// metric would make all three sliders do the same
/// thing.
pub fn importance_at(plane: &[[f64; 4]], w: i32, h: i32, x: i32, y: i32, p: &TriParams) -> f64 {
    let c = plane_at(plane, w, h, x, y);
    let xm = plane_at(plane, w, h, x - 1, y);
    let xp = plane_at(plane, w, h, x + 1, y);
    let ym = plane_at(plane, w, h, x, y - 1);
    let yp = plane_at(plane, w, h, x, y + 1);

    /* Central-difference gradient of the lightness
    channel. */
    let gx = (xp[0] - xm[0]) * 0.5;
    let gy = (yp[0] - ym[0]) * 0.5;
    let edge = (gx * gx + gy * gy).sqrt();

    /* Local range of lightness: catches a smooth ramp,
    which has a small gradient everywhere and no edge
    anywhere, but still cannot be approximated by one
    flat triangle. */
    let mut lo = c[0];
    let mut hi = c[0];
    let n = [xm, xp, ym, yp];
    for t in n {
        if t[0] < lo {
            lo = t[0];
        }
        if t[0] > hi {
            hi = t[0];
        }
    }
    let luma = hi - lo;

    /* Chroma difference across the same neighbourhood,
    lightness excluded. */
    let mut chroma = 0.0f64;
    for t in n {
        let d1 = t[1] - c[1];
        let d2 = t[2] - c[2];
        let d = (d1 * d1 + d2 * d2).sqrt();
        if d > chroma {
            chroma = d;
        }
    }

    let mut v = p.w_edge * edge + p.w_luma * luma + p.w_color * chroma;

    if p.random > 0.0 {
        v += p.random * rand3(layer_x(x, p), layer_y(y, p), p.seed + 991);
    }

    /* NaN-rejecting: a non-finite importance would
    poison the normalisation and take every point
    placement with it. */
    if !(v >= 0.0) {
        v = 0.0;
    }
    v
}

/// Importance for rows [y0, y1) of the plane, written
/// into `imp`, which holds exactly those rows (row
/// y0 first). The original's
/// `sa_tri_importance_rows` writes into the full
/// buffer at absolute rows; the values are the same,
/// and banded == whole, as each pixel is a pure
/// function of the plane.
pub fn importance_rows(
    plane: &[[f64; 4]],
    imp: &mut [f64],
    w: i32,
    h: i32,
    p: &TriParams,
    y0: i32,
    y1: i32,
) {
    let y0 = y0.max(0);
    let y1 = y1.min(h);
    if y0 >= y1 {
        return;
    }
    for y in y0..y1 {
        let row = &mut imp[(y - y0) as usize * w as usize..(y - y0 + 1) as usize * w as usize];
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = importance_at(plane, w, h, x as i32, y, p);
        }
    }
}

// ---------------------------------------------------------------------------
// Point selection

/// Candidate positions come from a grid of `step`
/// pixels, one per cell, offset within the cell by a
/// hash of the cell's LAYER index. Stratified rather
/// than purely random: pure rejection sampling clumps,
/// and clumped vertices make slivers, which are the
/// one triangle shape that looks like a bug rather
/// than like a style.
fn candidate(cx: i32, cy: i32, step: i32, p: &TriParams) -> (f64, f64) {
    let lx = layer_x(cx * step, p);
    let ly = layer_y(cy * step, p);
    (
        (cx * step) as f64 + rand3(lx, ly, p.seed) * step as f64,
        (cy * step) as f64 + rand3(lx, ly, p.seed + 7717) * step as f64,
    )
}

/// The candidate for this cell, and whether it may be
/// used at all.
///
/// Rejected here rather than after thresholding,
/// which is where it used to happen: a candidate
/// dropped afterwards has already been counted against
/// the budget, so every off-frame or on-the-border
/// cell made the mesh come out smaller than the
/// Triangle Count asked for.
fn candidate_ok(cx: i32, cy: i32, step: i32, w: i32, h: i32, p: &TriParams) -> Option<(f64, f64)> {
    let (x, y) = candidate(cx, cy, step, p);

    if x >= w as f64 || y >= h as f64 {
        return None;
    }

    /* Keep the border ring the only thing on the
    border: an interior point landing on the frame
    edge would be a duplicate vertex. */
    if x <= 0.5 || y <= 0.5 || x >= w as f64 - 0.5 || y >= h as f64 - 0.5 {
        return None;
    }

    Some((x, y))
}

fn accept_value(
    imp: &[f64],
    w: i32,
    h: i32,
    fx: f64,
    fy: f64,
    p: &TriParams,
    inv_mean: f64,
) -> f64 {
    let x = clampi(fx as i32, 0, w - 1);
    let y = clampi(fy as i32, 0, h - 1);
    let v = imp[y as usize * w as usize + x as usize] * inv_mean;

    /* `detail` is an exponent, not a multiplier: it
    changes how sharply the budget is redistributed
    rather than how many points there are. Above 1 the
    busy areas take points away from the quiet ones;
    below 1 the mesh flattens out towards uniform. */
    let mut a = ae_detmath::pow(v, p.detail);
    if !(a >= 0.0) {
        a = 0.0;
    }
    a + p.uniform
}

/// Fill the returned vector with the selected points.
///
/// Border points first — the four corners and a ring
/// along each edge — so the convex hull is the whole
/// rectangle and no pixel of the frame falls outside
/// the mesh. Without them the triangulation stops at
/// the outermost interior point and the border is left
/// to a handful of enormous slivers.
///
/// Deterministic: same parameters and same layer
/// region, same points, in the same order, regardless
/// of how the caller banded anything.
pub fn select_points(imp: &[f64], w: i32, h: i32, p: &TriParams, max_points: i32) -> Vec<Pt> {
    let mut out: Vec<Pt> = Vec::new();
    if w < 2 || h < 2 || max_points < 8 {
        return out;
    }

    let mut budget = p.target_tris / 2;
    if budget < 4 {
        budget = 4;
    }
    if budget > max_points - 8 {
        budget = max_points - 8;
    }

    /* ---- border ring ------------------------------------------- */

    /* The mesh spans the whole PIXEL AREA, corner to
    corner at 0 and W — not 0 and W-1, which is the
    last pixel's CENTRE. A hull that stops at the last
    centre leaves the final row and column of pixel
    centres outside every triangle, and they fall
    through to the source: a one-pixel band of
    untouched original picture down two edges of the
    frame. */
    let fw = w as f64;
    let fh = h as f64;

    /* One border point per `bstep` pixels, so the edge
    is subdivided about as finely as the interior. */
    let mut bstep = ((fw * fh / budget as f64).sqrt() + 0.5) as i32;
    if bstep < 2 {
        bstep = 2;
    }

    out.push(Pt { x: 0.0, y: 0.0 });
    out.push(Pt { x: fw, y: 0.0 });
    out.push(Pt { x: fw, y: fh });
    out.push(Pt { x: 0.0, y: fh });

    let mut x = bstep;
    while x < w && out.len() as i32 + 2 <= max_points {
        out.push(Pt {
            x: x as f64,
            y: 0.0,
        });
        out.push(Pt { x: x as f64, y: fh });
        x += bstep;
    }
    let mut y = bstep;
    while y < h && out.len() as i32 + 2 <= max_points {
        out.push(Pt {
            x: 0.0,
            y: y as f64,
        });
        out.push(Pt { x: fw, y: y as f64 });
        y += bstep;
    }

    /* The border ring comes OUT of the budget, not on
    top of it. Triangle Count is the one number the
    user is steering by, and at a few hundred
    triangles the ring is most of the mesh — charging
    it separately would overshoot the request by a
    third right where the setting matters most. */
    let mut target = budget - out.len() as i32;
    if target < 4 {
        target = 4;
    }

    /* ---- interior ---------------------------------------------- */

    /* Mean importance, so the acceptance value is
    scale-free and the same Detail setting behaves the
    same on a flat frame and a busy one. */
    let mut sum = 0.0f64;
    for v in imp {
        sum += v;
    }
    let mean = sum / (w as f64 * h as f64);
    let inv_mean = if mean > 1e-9 { 1.0 / mean } else { 0.0 };

    /* Oversample the candidate grid so there is
    something to choose between; four candidates per
    wanted point is enough for the acceptance to shape
    the distribution without the grid itself showing
    through. */
    let mut step = ((w as f64 * h as f64 / (target * 4) as f64).sqrt() + 0.5) as i32;
    if step < 1 {
        step = 1;
    }
    let cx_count = (w + step - 1) / step;
    let cy_count = (h + step - 1) / step;

    /* Take the `target` best candidates, via a
    histogram.

    What this replaces was a bisection on a global
    threshold: forty passes to grow an upper bound,
    then twenty-four to halve it, every one of them
    evaluating every candidate. Sixty-four passes to
    converge on a count that a histogram gives in
    three — and gives exactly, because the shortfall
    inside the cut bin is made up in candidate order,
    which is fixed. Triangle Count stops being a
    number the mesh approaches.

    The bins are spaced by log1p rather than linearly.
    Importance is heavily skewed — most of any picture
    is quiet — so a linear axis would drop nearly every
    candidate into the first bin and leave the cut,
    which almost always falls down there, with no
    resolution at all. */
    let bin = |v: f64, kbin: f64| -> usize {
        clampi(
            (ae_detmath::ln(1.0 + v) * kbin) as i32,
            0,
            SEL_BINS as i32 - 1,
        ) as usize
    };

    let mut vmax = 0.0f64;
    for cy in 0..cy_count {
        for cx in 0..cx_count {
            if let Some((px, py)) = candidate_ok(cx, cy, step, w, h, p) {
                let v = accept_value(imp, w, h, px, py, p, inv_mean);
                if v > vmax {
                    vmax = v;
                }
            }
        }
    }

    let lmax = ae_detmath::ln(1.0 + vmax);
    let kbin = if lmax > 1e-9 {
        (SEL_BINS - 1) as f64 / lmax
    } else {
        0.0
    };

    let mut hist = [0i32; SEL_BINS];
    for cy in 0..cy_count {
        for cx in 0..cx_count {
            if let Some((px, py)) = candidate_ok(cx, cy, step, w, h, p) {
                hist[bin(accept_value(imp, w, h, px, py, p, inv_mean), kbin)] += 1;
            }
        }
    }

    /* Walk down from the top bin while the running
    total still fits. `cut` is the first bin that does
    not fit whole; everything above it is taken
    outright and `quota` says how many more come from
    inside it. */
    let mut cut = SEL_BINS as i32 - 1;
    let mut above = 0i32;
    while cut > 0 && above + hist[cut as usize] <= target {
        above += hist[cut as usize];
        cut -= 1;
    }
    let mut quota = target - above;
    if quota < 0 {
        quota = 0;
    }

    for cy in 0..cy_count {
        if out.len() as i32 >= max_points {
            break;
        }
        for cx in 0..cx_count {
            if out.len() as i32 >= max_points {
                break;
            }
            let Some((px, py)) = candidate_ok(cx, cy, step, w, h, p) else {
                continue;
            };
            let b = bin(accept_value(imp, w, h, px, py, p, inv_mean), kbin) as i32;
            if b < cut {
                continue;
            }
            if b == cut {
                if quota <= 0 {
                    continue;
                }
                quota -= 1;
            }
            out.push(Pt { x: px, y: py });
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Delaunay (Bowyer-Watson)

/// Is `d` strictly inside the circumcircle of the CCW
/// triangle abc?
///
/// In double precision throughout. The points come
/// from a jittered grid so exact cocircularity is
/// unlikely, but "unlikely" over a few thousand
/// insertions per frame and thirty frames a second is
/// not a safety argument — a wrong answer here does
/// not degrade the mesh, it corrupts the cavity and
/// produces overlapping triangles.
pub fn in_circle(a: Pt, b: Pt, c: Pt, d: Pt) -> bool {
    let ax = a.x - d.x;
    let ay = a.y - d.y;
    let bx = b.x - d.x;
    let by = b.y - d.y;
    let cx = c.x - d.x;
    let cy = c.y - d.y;

    let det = (ax * ax + ay * ay) * (bx * cy - by * cx) - (bx * bx + by * by) * (ax * cy - ay * cx)
        + (cx * cx + cy * cy) * (ax * by - ay * bx);

    det > 0.0
}

/// Twice the signed area of triangle abc (positive
/// when counter-clockwise).
pub fn cross(a: Pt, b: Pt, c: Pt) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[derive(Clone, Copy, Default)]
struct Edge {
    u: i32,
    v: i32,
}

// Keep vertex coordinates contiguous for independent determinant tests.
struct Circles([Vec<f64>; 6]);
impl Circles {
    fn set(&mut self, i: usize, a: Pt, b: Pt, c: Pt) {
        for (col, v) in self.0.iter_mut().zip([a.x, a.y, b.x, b.y, c.x, c.y]) {
            col[i] = v;
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn hits(&self, n: usize, d: Pt, ids: &mut Vec<usize>) -> usize {
        use std::arch::x86_64::*;
        let end = n / 4 * 4;
        let dx = _mm256_set1_pd(d.x);
        let dy = _mm256_set1_pd(d.y);
        let mul = _mm256_mul_pd;
        let add = _mm256_add_pd;
        let sub = _mm256_sub_pd;
        for i in (0..end).step_by(4) {
            let get = |c: usize| unsafe { _mm256_loadu_pd(self.0[c][i..][..4].as_ptr()) };
            let (ax, ay) = (sub(get(0), dx), sub(get(1), dy));
            let (bx, by) = (sub(get(2), dx), sub(get(3), dy));
            let (cx, cy) = (sub(get(4), dx), sub(get(5), dy));
            let norm = |x, y| add(mul(x, x), mul(y, y));
            let det = add(
                sub(
                    mul(norm(ax, ay), sub(mul(bx, cy), mul(by, cx))),
                    mul(norm(bx, by), sub(mul(ax, cy), mul(ay, cx))),
                ),
                mul(norm(cx, cy), sub(mul(ax, by), mul(ay, bx))),
            );
            let mut bits =
                _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(det, _mm256_setzero_pd()));
            while bits != 0 {
                ids.push(i + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
        }
        end
    }
}

/// Triangulate `pts` into at most `max_tris`
/// triangles, returning them.
///
/// Every triangle comes out counter-clockwise. The
/// straightforward Bowyer-Watson: every insertion
/// tests every existing triangle, O(N^2) in the point
/// count — about 10^8 circumcircle tests at the top
/// of the Triangle Count range. Deliberately not
/// optimised with cached circumcentres: the closed
/// form divides by the triangle's own area and so is
/// least accurate on exactly the slivers this code
/// already warns about — and a wrong in-circle answer
/// does not blur the mesh, it corrupts the cavity. The
/// robust determinant stays.
pub fn delaunay(pts: &[Pt], max_tris: i32) -> Vec<Tri> {
    let n = pts.len() as i32;
    if n < 3 || max_tris < 1 {
        return Vec::new();
    }

    /* Bounding box, then a super-triangle comfortably
    outside it. The margin is generous on purpose: a
    super-triangle that only just contains the points
    leaves their circumcircles poking outside it, and
    the cavity walks off the end of the mesh. */
    let mut minx = pts[0].x;
    let mut maxx = pts[0].x;
    let mut miny = pts[0].y;
    let mut maxy = pts[0].y;
    for pt in &pts[1..] {
        if pt.x < minx {
            minx = pt.x;
        }
        if pt.x > maxx {
            maxx = pt.x;
        }
        if pt.y < miny {
            miny = pt.y;
        }
        if pt.y > maxy {
            maxy = pt.y;
        }
    }
    let dx = maxx - minx;
    let dy = maxy - miny;
    let mx = 0.5 * (minx + maxx);
    let my = 0.5 * (miny + maxy);

    /* An equilateral triangle around a circle of
    radius R centred on the points, with its vertices
    at 2R.

    R is the radius that encloses everything, times
    SUPER_SCALE. The usual snippet — a squat triangle
    20 times the bounding box wide but only one box
    tall — is not enough: near the hull, circumcircles
    reach outside a triangle that close, and the
    cavity for a later insertion then comes out wrong.

    The symptom is subtle and looks like nothing at a
    glance: the mesh still renders, still passes the
    empty-circumcircle test, and is simply missing a
    few triangles along the hull, leaving slivers of
    background showing through. Only "the triangles
    tile the hull exactly" catches it, which is why
    the tests check the area and not just the count. */
    let mut r = 0.5 * (dx * dx + dy * dy).sqrt();
    if r < 1.0 {
        r = 1.0;
    }
    r *= SUPER_SCALE;

    /* The three super vertices live at indices n, n+1,
    n+2 of a virtual point array. */
    let sup = [
        Pt {
            x: mx,
            y: my + 2.0 * r,
        },
        Pt {
            x: mx - 1.7320508 * r,
            y: my - r,
        },
        Pt {
            x: mx + 1.7320508 * r,
            y: my - r,
        },
    ];
    let pt_at = |i: i32| -> Pt {
        if i < n {
            pts[i as usize]
        } else {
            sup[(i - n) as usize]
        }
    };

    let cap = max_tris + 8;
    let mut work: Vec<Tri> = vec![Tri::default(); cap as usize];
    let mut edges: Vec<Edge> = vec![Edge::default(); 3 * cap as usize];

    let mut nt = 0usize;
    work[nt] = Tri {
        a: n,
        b: n + 1,
        c: n + 2,
    };
    nt += 1;
    #[cfg(target_arch = "x86_64")]
    let simd = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    let mut circles = Circles(std::array::from_fn(|_| {
        vec![0.; if simd { cap as usize } else { 0 }]
    }));
    if simd {
        circles.set(0, sup[0], sup[1], sup[2]);
    }
    let mut hits = Vec::new();
    for i in 0..n {
        let p = pts[i as usize];

        /* Collect the cavity: every triangle whose
        circumcircle contains p. */
        let mut ne = 0usize;
        hits.clear();
        #[cfg(target_arch = "x86_64")]
        let start = if simd {
            unsafe { circles.hits(nt, p, &mut hits) }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let start = 0;
        for t in start..nt {
            let tri = work[t];
            if in_circle(pt_at(tri.a), pt_at(tri.b), pt_at(tri.c), p) {
                hits.push(t);
            }
        }
        for &t in &hits {
            let tri = work[t];
            /* Its three edges go on the list. An
            edge shared by two cavity triangles is
            interior and must not become a wall, so
            it is cancelled against the copy already
            there rather than added twice — that
            cancellation IS the boundary
            extraction. */
            let e = [(tri.a, tri.b), (tri.b, tri.c), (tri.c, tri.a)];
            for (eu, ev) in e {
                let mut found: Option<usize> = None;
                for (j, edge) in edges.iter().enumerate().take(ne) {
                    if (edge.u == eu && edge.v == ev) || (edge.u == ev && edge.v == eu) {
                        found = Some(j);
                        break;
                    }
                }
                if let Some(j) = found {
                    ne -= 1;
                    edges[j] = edges[ne];
                } else {
                    edges[ne] = Edge { u: eu, v: ev };
                    ne += 1;
                }
            }
        }
        // Stable compaction preserves the cavity and shared-edge ordering.
        let mut first = 0;
        for (removed, t) in hits.iter().copied().chain(std::iter::once(nt)).enumerate() {
            if removed > 0 && first < t {
                work.copy_within(first..t, first - removed);
                if simd {
                    for col in &mut circles.0 {
                        col.copy_within(first..t, first - removed);
                    }
                }
            }
            first = t + 1;
        }
        nt -= hits.len();

        for edge in edges.iter().take(ne) {
            if nt as i32 >= cap {
                break; /* budget exhausted; keep what we have */
            }
            let (mut a, mut b) = (edge.u, edge.v);
            /* Orient every triangle counter-clockwise so
            the rasteriser can use one sign test instead
            of two. */
            if cross(pt_at(a), pt_at(b), p) < 0.0 {
                std::mem::swap(&mut a, &mut b);
            }
            work[nt] = Tri { a, b, c: i };
            if simd {
                circles.set(nt, pt_at(a), pt_at(b), p);
            }
            nt += 1;
        }
    }

    /* Drop everything still touching the
    super-triangle. */
    let mut out: Vec<Tri> = Vec::new();
    for tri in work.iter().take(nt) {
        if out.len() as i32 >= max_tris {
            break;
        }
        if tri.a >= n || tri.b >= n || tri.c >= n {
            continue;
        }
        if cross(
            pts[tri.a as usize],
            pts[tri.b as usize],
            pts[tri.c as usize],
        ) <= 0.0
        {
            continue; /* degenerate */
        }
        out.push(*tri);
    }
    out
}

// ---------------------------------------------------------------------------
// Rasterisation

/// Paint triangle indices into one row band of a
/// window. The window is `rw` wide; its rows
/// [y_base, y_base + rows) are held in `chunk`
/// (row-major, `rows * rw` entries, pre-filled with
/// -1 by the caller). The points live in the
/// coordinate space where the window's top-left is
/// (rx, ry). This is the original's
/// `sa_tri_rasterize_rect`, banded.
///
/// Later triangles overwrite earlier ones on a shared
/// edge, which is exactly what is wanted: the
/// alternative is a fill rule, and a fill rule that is
/// even slightly wrong leaves a one-pixel crack of
/// background along every single edge in the mesh.
/// Overwriting cannot crack.
///
/// Bands write disjoint rows and accumulate nothing,
/// so this goes straight onto the thread pool — and
/// windowing cannot change the answer: a pixel's
/// triangle depends on that pixel and on the order
/// triangles are visited, and both are the same here
/// as in a whole-frame pass. The tests pin that
/// against a full rasterisation.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_rows(
    pts: &[Pt],
    tris: &[Tri],
    chunk: &mut [i32],
    rx: i32,
    ry: i32,
    rw: i32,
    y_base: i32,
    rows: i32,
) {
    spans(pts, tris, rx, ry, rw, y_base, rows, |y, l, h, t| {
        let start = y * rw as usize;
        chunk[start + l..start + h].fill(t as i32);
    });
}

#[allow(clippy::too_many_arguments)]
fn spans(
    pts: &[Pt],
    tris: &[Tri],
    rx: i32,
    ry: i32,
    rw: i32,
    y_base: i32,
    rows: i32,
    mut paint: impl FnMut(usize, usize, usize, usize),
) {
    if rows < 1 || rw < 1 {
        return;
    }
    let by0 = y_base;
    let by1 = y_base + rows;

    for (t, tri) in tris.iter().enumerate() {
        let a = pts[tri.a as usize];
        let b = pts[tri.b as usize];
        let c = pts[tri.c as usize];

        let mut x0 = minf3(a.x, b.x, c.x).floor() as i32 - rx;
        let mut x1 = maxf3(a.x, b.x, c.x).ceil() as i32 - rx;
        let mut y0 = minf3(a.y, b.y, c.y).floor() as i32 - ry;
        let mut y1 = maxf3(a.y, b.y, c.y).ceil() as i32 - ry;

        if x0 < 0 {
            x0 = 0;
        }
        if y0 < by0 {
            y0 = by0;
        }
        if x1 > rw - 1 {
            x1 = rw - 1;
        }
        if y1 > by1 - 1 {
            y1 = by1 - 1;
        }
        if x0 > x1 || y0 > y1 {
            continue;
        }

        let mut cuts = [x0; 3];
        for y in y0..=y1 {
            let qy = (y + ry) as f64 + 0.5;
            // Each signed edge test is monotone along this scanline.
            let (mut lo, mut hi) = (x0, x1 + 1);
            for ((u, v), cut) in [(a, b), (b, c), (c, a)].into_iter().zip(&mut cuts) {
                let prefix = v.y > u.y;
                let before = |x: i32| {
                    (cross(
                        u,
                        v,
                        Pt {
                            x: (x + rx) as f64 + 0.5,
                            y: qy,
                        },
                    ) >= 0.)
                        == prefix
                };
                // Adjacent rows usually cross the edge near the same column.
                let mut l = (*cut).clamp(lo, hi);
                while l < hi && before(l) {
                    l += 1;
                }
                while l > lo && !before(l - 1) {
                    l -= 1;
                }
                *cut = l;
                if prefix {
                    hi = l;
                } else {
                    lo = l;
                }
            }
            if lo < hi {
                paint((y - y_base) as usize, lo as usize, hi as usize, t);
            }
        }
    }
}

/// Whole-window convenience form (the original's
/// `sa_tri_rasterize`): clears `id` to -1 and paints
/// every row in one band.
pub fn rasterize(pts: &[Pt], tris: &[Tri], id: &mut [i32], w: i32, h: i32) {
    for cell in id.iter_mut() {
        *cell = -1;
    }
    rasterize_rows(pts, tris, id, 0, 0, w, 0, h);
}

/// Average the plane over each triangle.
///
/// The returned sums always come out usable; a
/// triangle can cover no pixel centre at all — a
/// sliver, or anything smaller than one analysis cell
/// now that the plane is reduced — and such a triangle
/// falls back to a single sample at its centroid. The
/// alternative, leaving the caller to fall through to
/// the source, puts a sliver of untouched original
/// picture in the middle of a low-poly render, which
/// reads as a crack rather than as a triangle.
///
/// The counts still report the honest number, because
/// "how many pixels went into this" and "is there a
/// colour here" are different questions and the tests
/// ask the first one.
pub fn average(
    plane: &[[f64; 4]],
    id: &[i32],
    w: i32,
    h: i32,
    pts: &[Pt],
    tris: &[Tri],
) -> (Vec<[f64; 4]>, Vec<i32>) {
    let ntris = tris.len();
    let mut sum = vec![[0.0f64; 4]; ntris];
    let mut count = vec![0i32; ntris];
    for (i, &t) in id.iter().enumerate() {
        if t < 0 || t as usize >= ntris {
            continue;
        }
        let p = plane[i];
        let s = &mut sum[t as usize];
        for k in 0..4 {
            s[k] += p[k];
        }
        count[t as usize] += 1;
    }
    for t in 0..ntris {
        if count[t] > 0 {
            let k = 1.0 / count[t] as f64;
            for q in 0..4 {
                sum[t][q] *= k;
            }
        } else {
            let a = pts[tris[t].a as usize];
            let b = pts[tris[t].b as usize];
            let c = pts[tris[t].c as usize];
            let cx = (a.x + b.x + c.x) * (1.0 / 3.0);
            let cy = (a.y + b.y + c.y) * (1.0 / 3.0);
            sum[t] = plane_at(plane, w, h, cx as i32, cy as i32);
        }
    }
    (sum, count)
}

/// Is this pixel on a mesh edge? True when any
/// 4-neighbour belongs to a different triangle. Read
/// off the id buffer rather than by re-walking the
/// mesh: the wire then lands exactly where the fill
/// changes, so it can never be a pixel off from the
/// thing it is supposed to outline.
pub fn is_wire(id: &[i32], w: i32, h: i32, x: i32, y: i32) -> bool {
    let t = id[y as usize * w as usize + x as usize];
    if x > 0 && id[y as usize * w as usize + (x - 1) as usize] != t {
        return true;
    }
    if x < w - 1 && id[y as usize * w as usize + (x + 1) as usize] != t {
        return true;
    }
    if y > 0 && id[(y - 1) as usize * w as usize + x as usize] != t {
        return true;
    }
    if y < h - 1 && id[(y + 1) as usize * w as usize + x as usize] != t {
        return true;
    }
    false
}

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

/// One input pixel as the render sees it: PREMULTIPLIED,
/// in f64. Multiplying by the (sanitized) alpha is exact
/// in f64 for f32 inputs, so the Amount blend at 0
/// returns the pixel bit for bit through [`encode`].
fn decode_premul(p: [f32; 4]) -> [f64; 4] {
    let c = clean(p);
    let a = c[3] as f64;
    [c[0] as f64 * a, c[1] as f64 * a, c[2] as f64 * a, a]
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
/// `input_origin`. The input must be the WHOLE layer
/// (the plug-in's checkout margin guarantees it): the
/// mesh is built over the entire input, and only the
/// painting and shading are windowed to the output
/// rect, so a partial render equals the crop of the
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
    let (sw, sh) = (input.width as i32, input.height as i32);
    if sw < 1 || sh < 1 {
        return Image::new(out_w, out_h, vec![[0.0; 4]; out_w * out_h]);
    }

    let mut out = vec![[0.; 4]; out_w * out_h];
    render_into(
        s,
        sw,
        sh,
        input_origin,
        output_origin,
        out_w,
        out_h,
        workers,
        |x, y| decode_premul(input.pixels[y as usize * sw as usize + x as usize]),
        &mut out,
        out_w,
        |p| p,
        |row, x, p| row[x] = p,
        |_, _| false,
    );
    Image::new(out_w, out_h, out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_into<T: Send, P: Copy + Sync>(
    s: Settings,
    sw: i32,
    sh: i32,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    out_w: usize,
    out_h: usize,
    workers: usize,
    read: impl Fn(i32, i32) -> [f64; 4] + Sync,
    out: &mut [T],
    pitch: usize,
    pack: impl Fn([f32; 4]) -> P + Sync,
    write: impl Fn(&mut [T], usize, P) + Sync,
    init: impl Fn(usize, &mut [T]) -> bool + Sync,
) {
    /* The analysis scale: from PreRender's layer size
    when the plug-in supplies it, else from the input
    itself (the preview's input IS the layer at the
    rendered resolution). */
    let scale = if s.ascale > 0 {
        s.ascale
    } else {
        analysis_scale(sw, sh, s.count)
    };
    let lw = (sw + scale - 1) / scale;
    let lh = (sh + scale - 1) / scale;

    /* ---- stage 1: decode into the working space, reduced ---- */
    let mut plane = vec![[0.0f64; 4]; lw as usize * lh as usize];
    {
        let (lw_u, lh_u) = (lw as usize, lh as usize);
        for_each_row_chunk(&mut plane, lw_u, workers, |y0, chunk| {
            for (dy, row) in chunk.chunks_mut(lw_u).enumerate() {
                let ay = (y0 + dy) as i32;
                let sy0 = ay * scale;
                let sy1 = (sy0 + scale).min(sh);
                for (ax, cell) in row.iter_mut().enumerate() {
                    let ax = ax as i32;
                    let sx0 = ax * scale;
                    let sx1 = (sx0 + scale).min(sw);
                    /* Averaged in the WORKING SPACE, not
                    in RGB. That is the space the
                    triangle averages are taken in, so
                    reducing here and averaging there
                    compose into one mean over the same
                    numbers — a reduced plane and a full
                    one give the same triangle colour. */
                    let mut acc = [0.0f64; 4];
                    let mut ns = 0i32;
                    #[cfg(target_arch = "x86_64")]
                    if s.space == Space::Oklab
                        && sx1 - sx0 == 4
                        && std::is_x86_feature_detected!("avx2")
                    {
                        for sy in sy0..sy1 {
                            let samples = std::array::from_fn(|i| read(sx0 + i as i32, sy));
                            if samples
                                .iter()
                                .all(|q| q[3] == 1. && q[..3].iter().all(|&v| v >= 0.))
                            {
                                let channels = unsafe { lab4(samples) };
                                for i in 0..4 {
                                    for c in 0..3 {
                                        acc[c] += channels[c][i];
                                    }
                                    acc[3] += 1.;
                                }
                            } else {
                                for mut q in samples {
                                    unpremul(&mut q);
                                    let v = oklab_from_rgb([q[0], q[1], q[2]]);
                                    for c in 0..3 {
                                        acc[c] += v[c];
                                    }
                                    acc[3] += q[3];
                                }
                            }
                            ns += 4;
                        }
                        let k = 1. / ns as f64;
                        *cell = acc.map(|v| v * k);
                        continue;
                    }
                    for sy in sy0..sy1 {
                        for sx in sx0..sx1 {
                            let q = read(sx, sy);
                            /* Straight colour, not
                            premultiplied. The mesh is an
                            approximation of what the
                            picture LOOKS like: left
                            premultiplied, everything under
                            a soft matte would read as
                            darker than it is and attract
                            vertices to the matte instead
                            of to the image. */
                            let mut straight = q;
                            unpremul(&mut straight);
                            let v = to_space([straight[0], straight[1], straight[2]], s.space);
                            acc[0] += v[0];
                            acc[1] += v[1];
                            acc[2] += v[2];
                            acc[3] += q[3];
                            ns += 1;
                        }
                    }
                    if ns > 0 {
                        let k = 1.0 / ns as f64;
                        for i in 0..4 {
                            acc[i] *= k;
                        }
                        *cell = acc;
                    }
                }
            }
            let _ = lh_u;
        });
    }

    let p = TriParams::from_settings(&s, input_origin, scale);

    /* ---- stage 2: importance ---- */
    let mut imp = vec![0.0f64; lw as usize * lh as usize];
    for_each_row_chunk(&mut imp, lw as usize, workers, |y0, chunk| {
        let rows = chunk.len() / lw as usize;
        importance_rows(&plane, chunk, lw, lh, &p, y0 as i32, (y0 + rows) as i32);
    });

    /* ---- stages 3 + 4: the mesh, on this thread ----
    Point selection and triangulation are inherently
    sequential. */
    let max_points = s.count / 2 + 8;
    let pts = select_points(&imp, lw, lh, &p, max_points);
    let max_tris = 2 * max_points + 16;
    let tris = if pts.len() >= 3 {
        delaunay(&pts, max_tris)
    } else {
        Vec::new()
    };
    let ntris = tris.len() as i32;

    /* The same mesh in source coordinates. Scaling the
    points once is cheaper than dividing every pixel
    centre by S, and it keeps the rasteriser ignorant
    of there being two resolutions at all. */
    let pts_hi: Vec<Pt> = pts
        .iter()
        .map(|q| Pt {
            x: q.x * scale as f64,
            y: q.y * scale as f64,
        })
        .collect();

    /* ---- stage 6 (first half): reduced ids + averages ---- */
    let mut id_lo = vec![-1i32; lw as usize * lh as usize];
    for_each_row_chunk(&mut id_lo, lw as usize, workers, |y0, chunk| {
        let rows = (chunk.len() / lw as usize) as i32;
        rasterize_rows(&pts, &tris, chunk, 0, 0, lw, y0 as i32, rows);
    });
    let (avg, _cnt) = average(&plane, &id_lo, lw, lh, &pts, &tris);

    /* ---- stage 5 (second half): full-resolution ids over a window ----
    The window is the requested output rectangle grown
    by one pixel on every side, because is_wire looks
    at the four neighbours: without the apron, every
    triangle edge that happened to run along the edge
    of the request would go undrawn. Clipped to the
    source, so at the real frame boundary there is no
    apron and is_wire's own bounds guards decline to
    read outside — which is what a whole-frame pass
    does there too. */
    let bx0 = output_origin.0 - input_origin.0;
    let by0 = output_origin.1 - input_origin.1;
    let rx = (bx0 - 1).max(0);
    let rx1 = (bx0 + out_w as i32 + 1).min(sw);
    let rw = (rx1 - rx).max(0);
    /* ---- stage 7: shade ---- */
    let draw_fill = s.output != Output::Wireframe;
    let draw_wire = s.output != Output::Flat;
    let amount = s.amount;
    let wire = s.wire_color;
    let space = s.space;

    let palette: Vec<_> = avg
        .iter()
        .map(|q| {
            let [r, g, b] = from_space([q[0], q[1], q[2]], space);
            [r, g, b, q[3]]
        })
        .collect();
    let flat: Vec<_> = if draw_fill && amount >= 1. {
        palette
            .iter()
            .map(|&q| {
                let mut v = q;
                premul(&mut v);
                pack(encode(v))
            })
            .collect()
    } else {
        Vec::new()
    };

    let wires: Vec<_> = if draw_wire && amount >= 1. {
        avg.iter()
            .map(|q| {
                let mut v = [wire[0], wire[1], wire[2], q[3]];
                premul(&mut v);
                pack(encode(v))
            })
            .collect()
    } else {
        Vec::new()
    };
    let empty = pack([0.; 4]);
    ae_plugin_kit::parallel::par_rows(out, pitch, 64, workers, |y0, chunk| {
        // A full-strength flat fill can overwrite the original in triangle order.
        if !draw_wire
            && amount >= 1.
            && bx0 == 0
            && by0 == 0
            && out_w == sw as usize
            && out_h == sh as usize
            && init(y0, chunk)
        {
            spans(
                &pts_hi,
                &tris,
                0,
                0,
                sw,
                y0 as i32,
                chunk.len().div_ceil(pitch) as i32,
                |y, l, h, t| {
                    let row = &mut chunk[y * pitch..];
                    let color = flat[t];
                    for x in l..h {
                        write(row, x, color);
                    }
                },
            );
            return;
        }
        let top = by0 + y0 as i32;
        let ry = (top - 1).max(0);
        let rh = ((top + chunk.len().div_ceil(pitch) as i32 + 1).min(sh) - ry).max(0);
        let mut id_hi = vec![-1; rw as usize * rh as usize];
        rasterize_rows(&pts_hi, &tris, &mut id_hi, rx, ry, rw, 0, rh);
        for (dy, row) in chunk.chunks_mut(pitch).enumerate() {
            let y = y0 + dy;
            let sy = by0 + y as i32;
            let by = sy - ry;
            if bx0 == rx && rw as usize == out_w && by >= 0 && by < rh {
                let ids = &id_hi[by as usize * out_w..][..out_w];
                if amount >= 1. && draw_wire && ids.iter().all(|&t| t >= 0) {
                    let above = &id_hi[by.saturating_sub(1).max(0) as usize * out_w..][..out_w];
                    let below = &id_hi[(by + 1).min(rh - 1) as usize * out_w..][..out_w];
                    for (x, &t) in ids.iter().enumerate() {
                        let edge = above[x] != t
                            || below[x] != t
                            || ids[x.saturating_sub(1)] != t
                            || ids[(x + 1).min(out_w - 1)] != t;
                        let color = if edge {
                            wires[t as usize]
                        } else if draw_fill {
                            flat[t as usize]
                        } else {
                            empty
                        };
                        write(row, x, color);
                    }
                    continue;
                }
                if !draw_wire {
                    for (x, &t) in ids.iter().enumerate() {
                        if t >= 0 && amount >= 1. {
                            write(row, x, flat[t as usize]);
                            continue;
                        }
                        let o = read(bx0 + x as i32, sy);
                        let mut color = o;
                        if t >= 0 {
                            color = palette[t as usize];
                            if o[3] == 1. && color[3] == 1. {
                                let channel = |k: usize| lerp(o[k], color[k], amount) as f32;
                                write(row, x, pack([channel(0), channel(1), channel(2), 1.]));
                                continue;
                            }
                            premul(&mut color);
                            for k in 0..4 {
                                color[k] = lerp(o[k], color[k], amount);
                            }
                        }
                        write(row, x, pack(encode(color)));
                    }
                    continue;
                }
            }
            for x in 0..out_w {
                let sx = bx0 + x as i32;
                let bx = sx - rx;

                /* The original, premultiplied; empty
                outside the checked-out input. */
                let o = || {
                    if sx >= 0 && sy >= 0 && sx < sw && sy < sh {
                        read(sx, sy)
                    } else {
                        [0.0; 4]
                    }
                };

                let t = if rw > 0 && bx >= 0 && by >= 0 && bx < rw && by < rh {
                    id_hi[by as usize * rw as usize + bx as usize]
                } else {
                    -1
                };

                if amount >= 1. && t >= 0 && t < ntris {
                    let color = if draw_wire && is_wire(&id_hi, rw, rh, bx, by) {
                        wires[t as usize]
                    } else if draw_fill {
                        flat[t as usize]
                    } else {
                        empty
                    };
                    write(row, x, color);
                    continue;
                }
                let mut p4: [f64; 4];
                /* No `cnt[t] > 0` here: average gives
                every triangle a colour, falling back
                to its centroid when it covered no
                sample. The only way to have no colour
                is to have no triangle. */
                if draw_fill && t >= 0 && t < ntris {
                    p4 = palette[t as usize];
                } else if draw_fill {
                    /* No triangle owns this pixel.
                    Should not happen — the border ring
                    makes the hull the whole frame — but
                    falling through to the source is the
                    one behaviour that degrades quietly
                    instead of punching a hole. The
                    original stores the source verbatim
                    here, bypassing the Amount blend. */
                    write(row, x, pack(encode(o())));
                    continue;
                } else {
                    /* Wireframe only: everything that is
                    not a line is empty, so the mesh can
                    be laid over the footage. */
                    p4 = [0.0; 4];
                }

                if draw_wire
                    && rw > 0
                    && bx >= 0
                    && by >= 0
                    && bx < rw
                    && by < rh
                    && is_wire(&id_hi, rw, rh, bx, by)
                {
                    p4[0] = wire[0];
                    p4[1] = wire[1];
                    p4[2] = wire[2];
                    /* The wire takes the coverage of the
                    triangle it outlines rather than a
                    flat 1, so the mesh does not draw
                    lines out across a transparent
                    area. */
                    if t >= 0 && t < ntris {
                        p4[3] = avg[t as usize][3];
                    } else if !draw_fill {
                        p4[3] = o()[3];
                    }
                }

                /* Everything above is straight colour;
                the frame it blends against is
                premultiplied. */
                premul(&mut p4);
                if amount < 1.0 {
                    let o = o();
                    for k in 0..4 {
                        p4[k] = lerp(o[k], p4[k], amount);
                    }
                }

                write(row, x, pack(encode(p4)));
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Tests: the original's test/test_math.cpp, ported,
// plus render-level checks. Section numbers match
// the original file's.

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /* A picture with a genuinely uneven distribution
    of detail: a flat left half and a busy right half,
    so importance-driven placement has something to
    get right or wrong. */
    fn make_image(w: i32, h: i32) -> Vec<[f64; 4]> {
        let mut img = vec![[0.0f64; 4]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = &mut img[(y * w + x) as usize];
                if x < w / 2 {
                    p[0] = 0.25;
                    p[1] = 0.5;
                    p[2] = 0.75;
                } else {
                    p[0] = rand2(x, y);
                    p[1] = rand2(x + 41, y);
                    p[2] = rand2(x, y + 17);
                }
                p[3] = 1.0;
            }
        }
        img
    }

    fn to_space_plane(rgba: &[[f64; 4]], space: Space) -> Vec<[f64; 4]> {
        rgba.iter()
            .map(|p| {
                let v = to_space([p[0], p[1], p[2]], space);
                [v[0], v[1], v[2], p[3]]
            })
            .collect()
    }

    fn default_params() -> TriParams {
        TriParams {
            target_tris: COUNT_DEFAULT,
            detail: DETAIL_DEFAULT,
            w_edge: 1.0,
            w_luma: 0.5,
            w_color: 0.5,
            uniform: 0.15,
            random: 0.0,
            space: Space::Rgb,
            seed: 0,
            ox: 0,
            oy: 0,
            scale: 1,
        }
    }

    fn importance_full(plane: &[[f64; 4]], w: i32, h: i32, p: &TriParams) -> Vec<f64> {
        let mut imp = vec![0.0; (w * h) as usize];
        importance_rows(plane, &mut imp, w, h, p, 0, h);
        imp
    }

    /* Convex hull by monotone chain, keeping points
    that lie ON a hull edge — the border ring puts a
    lot of those in, and the triangulation counts
    them. Returns the hull area; the second value is
    the number of boundary points. */
    fn hull_area(mut p: Vec<Pt>) -> (f64, i32) {
        let n = p.len();
        if n < 3 {
            return (0.0, n as i32);
        }
        p.sort_by(|a, b| {
            if a.x != b.x {
                a.x.partial_cmp(&b.x).unwrap()
            } else {
                a.y.partial_cmp(&b.y).unwrap()
            }
        });

        /* Strict hull: collinear points are popped.
        Keeping them in the chain makes the polygon
        degenerate at the ends and the shoelace area
        comes out wrong, so the boundary count is taken
        separately below. */
        let mut h = vec![Pt::default(); 2 * n];
        let mut k = 0usize;
        for i in 0..n {
            while k >= 2 && cross(h[k - 2], h[k - 1], p[i]) <= 0.0 {
                k -= 1;
            }
            h[k] = p[i];
            k += 1;
        }
        let lower = k + 1;
        for i in (0..n - 1).rev() {
            while k >= lower && cross(h[k - 2], h[k - 1], p[i]) <= 0.0 {
                k -= 1;
            }
            h[k] = p[i];
            k += 1;
        }
        k -= 1; /* the first point is repeated at the end */
        let hull = &h[..k];

        let mut area = 0.0;
        for i in 0..k {
            let a = hull[i];
            let b = hull[(i + 1) % k];
            area += a.x * b.y - b.x * a.y;
        }

        /* Euler's 2n - 2 - h counts every point ON the
        boundary, not just the corners of it. */
        let mut on = 0;
        for i in 0..n {
            for j in 0..k {
                let a = hull[j];
                let b = hull[(j + 1) % k];
                let ex = b.x - a.x;
                let ey = b.y - a.y;
                let len2 = ex * ex + ey * ey;
                if len2 < 1e-18 {
                    continue;
                }
                let cr = cross(a, b, p[i]);
                if cr.abs() > 1e-4 * len2.sqrt() {
                    continue;
                }
                let t = ((p[i].x - a.x) * ex + (p[i].y - a.y) * ey) / len2;
                if t >= -1e-9 && t <= 1.0 + 1e-9 {
                    on += 1;
                    break;
                }
            }
        }

        (0.5 * area.abs(), on)
    }

    /* -- 1. colour space round trip ---------------- */
    #[test]
    fn colour_spaces_invert() {
        for space in [Space::Rgb, Space::Oklab] {
            for i in 0..400 {
                let rgb = [rand2(i, 1), rand2(i, 2), rand2(i, 3)];
                let back = from_space(to_space(rgb, space), space);
                for k in 0..3 {
                    assert!(near(back[k], rgb[k], 1e-4), "round trip");
                }
            }
        }

        /* Channel 0 must be the lightness-like one in
        both spaces, or the importance measure's split
        between "brightness" and "colour" means
        different things depending on the setting. */
        for space in [Space::Rgb, Space::Oklab] {
            let lb = to_space([0.0, 0.0, 0.0], space);
            let lw = to_space([1.0, 1.0, 1.0], space);
            assert!(lw[0] > lb[0], "channel 0 rises with lightness");
            assert!(near(lb[1], 0.0, 1e-4), "black is neutral in channel 1");
            assert!(near(lb[2], 0.0, 1e-4), "black is neutral in channel 2");
        }

        /* OKLab has to beat RGB at the job it is there
        for: judging that two colours look different. A
        mid grey and a saturated blue of the same
        channel-average are far apart perceptually. */
        let g1 = to_space([0.45, 0.45, 0.45], Space::Oklab);
        let b1 = to_space([0.10, 0.20, 1.00], Space::Oklab);
        let chroma = ((g1[1] - b1[1]).powi(2) + (g1[2] - b1[2]).powi(2)).sqrt();
        assert!(chroma > 0.05, "OKLab separates grey from saturated blue");
    }

    /* -- 2. importance follows the picture --------- */
    #[test]
    fn importance_is_where_the_detail_is() {
        let (w, h) = (64, 48);
        let img = make_image(w, h);
        let plane = to_space_plane(&img, Space::Rgb);
        let p = default_params();
        let imp = importance_full(&plane, w, h, &p);

        let (mut flat, mut busy) = (0.0f64, 0.0f64);
        let (mut nf, mut nb) = (0i32, 0i32);
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                if x < w / 2 - 2 {
                    flat += imp[(y * w + x) as usize];
                    nf += 1;
                } else if x > w / 2 + 2 {
                    busy += imp[(y * w + x) as usize];
                    nb += 1;
                }
            }
        }
        assert!(
            busy / nb as f64 > 10.0 * (flat / nf as f64),
            "the busy half scores far higher (flat {}, busy {})",
            flat / nf as f64,
            busy / nb as f64
        );

        /* Everything must be finite and non-negative or
        the normalisation and the histogram both come
        apart. */
        for v in &imp {
            assert!(
                *v >= 0.0 && *v < 1e30,
                "importance is finite and non-negative"
            );
        }

        /* Banded == whole: the effect dispatches this
        pass across threads. */
        for bands in 2..=5i32 {
            let mut b2 = vec![-1.0f64; (w * h) as usize];
            for i in 0..bands {
                let y0 = (h * i / bands) as usize;
                let y1 = (h * (i + 1) / bands) as usize;
                let (head, rest) = b2.split_at_mut(y1 * w as usize);
                let chunk = &mut head[y0 * w as usize..];
                let _ = rest;
                importance_rows(&plane, chunk, w, h, &p, y0 as i32, y1 as i32);
            }
            assert_eq!(b2, imp, "banded == whole");
        }
    }

    /* -- 3. point selection ------------------------ */
    #[test]
    fn point_selection_lands_on_the_budget() {
        let (w, h) = (64, 48);
        let img = make_image(w, h);
        let plane = to_space_plane(&img, Space::Rgb);
        let mut p = default_params();
        let imp = importance_full(&plane, w, h, &p);

        /* Triangle Count is a setting, not a
        suggestion: the histogram has to land near the
        requested budget across the whole range. */
        for wanted in [50, 200, 600, 1500] {
            p.target_tris = wanted;
            let pts = select_points(&imp, w, h, &p, POINTS_MAX);
            let budget = wanted / 2;
            assert!(!pts.is_empty(), "some points came out");
            /* The point budget is a ceiling, not a
            target the selection may overshoot: the
            border ring comes out of it. The slack of 4
            is the floor under the interior count. */
            assert!(
                pts.len() as i32 <= budget + 4,
                "did not blow the budget ({} > {} + 4)",
                pts.len(),
                budget
            );
        }

        /* And it must actually REACH the budget, not sit
        under it. This is what the histogram bought over
        the bisection it replaced. */
        p.target_tris = 600;
        let pts = select_points(&imp, w, h, &p, POINTS_MAX);
        assert!(
            pts.len() as i32 >= 600 / 2 - 2,
            "and lands on it rather than under it"
        );

        /* Every point inside the frame. The mesh spans
        the pixel AREA, so the far corner is at W, not
        W-1. */
        for q in &pts {
            assert!(q.x >= 0.0 && q.x <= w as f64, "x in frame");
            assert!(q.y >= 0.0 && q.y <= h as f64, "y in frame");
        }

        /* The four corners must be present or the hull
        is not the frame. */
        let corners = pts
            .iter()
            .filter(|q| (q.x == 0.0 || q.x == w as f64) && (q.y == 0.0 || q.y == h as f64))
            .count();
        assert_eq!(corners, 4, "all four corners are in");

        /* No duplicates: two coincident vertices make a
        zero-area triangle. */
        let mut dup = 0;
        for i in 0..pts.len() {
            for j in i + 1..pts.len() {
                if pts[i] == pts[j] {
                    dup += 1;
                }
            }
        }
        assert_eq!(dup, 0, "no duplicate points");

        /* Density follows importance: the busy half
        must get more vertices. */
        let (mut left, mut right) = (0i32, 0i32);
        for q in &pts {
            if q.x > 1.0 && q.x < (w - 2) as f64 {
                if q.x < (w / 2) as f64 {
                    left += 1;
                } else {
                    right += 1;
                }
            }
        }
        assert!(
            right > left * 2,
            "the detailed half gets most of the points"
        );

        /* Determinism. */
        let again = select_points(&imp, w, h, &p, POINTS_MAX);
        assert_eq!(again, pts, "same points on a second run");
    }

    /* -- 4. Delaunay ------------------------------- */
    #[test]
    fn delaunay_is_delaunay() {
        /* Jittered grid: general position, so the count
        identity below is not defeated by four
        cocircular points. */
        let mut pts: Vec<Pt> = Vec::new();
        for y in 0..9 {
            for x in 0..9 {
                pts.push(Pt {
                    x: x as f64 * 10.0 + rand2(x, y) * 3.0,
                    y: y as f64 * 10.0 + rand2(x + 50, y) * 3.0,
                });
            }
        }
        let n = pts.len() as i32;
        let cap = 2 * n + 16;
        let tris = delaunay(&pts, cap);
        let nt = tris.len() as i32;
        assert!(nt > 0, "produced triangles");

        /* Every triangle counter-clockwise and
        non-degenerate. */
        for t in &tris {
            assert!(
                cross(pts[t.a as usize], pts[t.b as usize], pts[t.c as usize]) > 0.0,
                "counter-clockwise and non-degenerate"
            );
            assert!(
                t.a != t.b && t.b != t.c && t.a != t.c,
                "three distinct vertices"
            );
            for idx in [t.a, t.b, t.c] {
                assert!((0..n).contains(&idx), "indices in range");
            }
        }

        /* THE Delaunay property: no point lies inside
        any triangle's circumcircle. This is the one
        check that distinguishes a correct
        triangulation from a merely plausible-looking
        one. */
        let mut violations = 0;
        for t in &tris {
            for (i, q) in pts.iter().enumerate() {
                let i = i as i32;
                if i == t.a || i == t.b || i == t.c {
                    continue;
                }
                if in_circle(pts[t.a as usize], pts[t.b as usize], pts[t.c as usize], *q) {
                    violations += 1;
                }
            }
        }
        assert_eq!(violations, 0, "empty circumcircle property holds");

        /* The triangles must tile the convex hull
        exactly: their areas sum to the hull's, so
        there is no gap and no overlap. */
        let (harea, hcount) = hull_area(pts.clone());
        let tarea: f64 = tris
            .iter()
            .map(|t| 0.5 * cross(pts[t.a as usize], pts[t.b as usize], pts[t.c as usize]))
            .sum();
        assert!(
            (tarea - harea).abs() < 1e-3 * harea,
            "the triangles tile the hull exactly ({tarea} vs {harea})"
        );

        /* And with the true hull size, the Euler
        identity does hold. */
        assert_eq!(nt, 2 * n - 2 - hcount, "triangle count matches Euler");

        /* No triangle repeated. */
        let mut dup = 0;
        for i in 0..tris.len() {
            for j in i + 1..tris.len() {
                let mut a = [tris[i].a, tris[i].b, tris[i].c];
                let mut b = [tris[j].a, tris[j].b, tris[j].c];
                a.sort();
                b.sort();
                if a == b {
                    dup += 1;
                }
            }
        }
        assert_eq!(dup, 0, "no duplicate triangles");
    }

    /* -- 5. the mesh covers every pixel ------------ */
    #[test]
    fn the_mesh_covers_every_pixel() {
        let (w, h) = (64, 48);
        let img = make_image(w, h);
        let plane = to_space_plane(&img, Space::Rgb);
        let mut p = default_params();
        p.target_tris = 400;
        let imp = importance_full(&plane, w, h, &p);
        let pts = select_points(&imp, w, h, &p, POINTS_MAX);
        let cap = 2 * pts.len() as i32 + 16;
        let tris = delaunay(&pts, cap);
        assert!(!tris.is_empty(), "mesh built");
        let nt = tris.len();

        let mut id = vec![0i32; (w * h) as usize];
        rasterize(&pts, &tris, &mut id, w, h);
        let uncovered = id.iter().filter(|&&t| t < 0).count();
        assert_eq!(uncovered, 0, "no pixel left uncovered");

        /* Averaging: every triangle that owns pixels
        gets a mean that lies inside the range of what
        it covers. */
        let (sum, cnt) = average(&plane, &id, w, h, &pts, &tris);
        let owned = cnt.iter().filter(|&&c| c > 0).count();
        assert!(owned > nt / 2, "most triangles own pixels");

        for t in 0..nt {
            if cnt[t] <= 0 {
                continue;
            }
            let (mut lo, mut hi) = (1e30f64, -1e30f64);
            for y in 0..h {
                for x in 0..w {
                    if id[(y * w + x) as usize] == t as i32 {
                        let v = plane[(y * w + x) as usize][0];
                        if v < lo {
                            lo = v;
                        }
                        if v > hi {
                            hi = v;
                        }
                    }
                }
            }
            let m = sum[t][0];
            assert!(
                m >= lo - 1e-4 && m <= hi + 1e-4,
                "the mean is inside the range"
            );
        }

        /* A flat region must average back to exactly
        itself. */
        for t in 0..nt {
            if cnt[t] <= 0 {
                continue;
            }
            let mut inside_flat = true;
            'scan: for y in 0..h {
                for x in 0..w {
                    if id[(y * w + x) as usize] == t as i32 && x >= w / 2 - 3 {
                        inside_flat = false;
                        break 'scan;
                    }
                }
            }
            if !inside_flat {
                continue;
            }
            let rgb = from_space([sum[t][0], sum[t][1], sum[t][2]], Space::Rgb);
            assert!(near(rgb[0], 0.25, 1e-3), "flat area reproduces its red");
            assert!(near(rgb[1], 0.50, 1e-3), "flat area reproduces its green");
            assert!(near(rgb[2], 0.75, 1e-3), "flat area reproduces its blue");
        }

        /* The wire runs where the fill changes, and
        nowhere else. */
        let mut wire = 0;
        for y in 0..h {
            for x in 0..w {
                if is_wire(&id, w, h, x, y) {
                    wire += 1;
                }
            }
        }
        assert!(
            wire > 0 && wire < w * h,
            "the wireframe is neither empty nor everything"
        );
    }

    /* -- 6. degenerate inputs do not explode ------- */
    #[test]
    fn degenerate_inputs_do_not_explode() {
        /* Fewer than three points is not a
        triangulation. */
        let two = [Pt { x: 0.0, y: 0.0 }, Pt { x: 1.0, y: 1.0 }];
        assert!(
            delaunay(&two, 64).is_empty(),
            "two points give no triangles"
        );

        /* All collinear: every candidate is rejected by
        the orientation test rather than emitted as a
        sliver. */
        let line: Vec<Pt> = (0..5)
            .map(|i| Pt {
                x: i as f64,
                y: 0.0,
            })
            .collect();
        assert!(
            delaunay(&line, 64).is_empty(),
            "collinear points give no triangles"
        );

        /* A frame too small to mesh must return nothing
        rather than index off the end of something. */
        let tiny = vec![0.5f64; 4];
        let p = default_params();
        assert!(
            select_points(&tiny, 1, 1, &p, 64).is_empty(),
            "a one-pixel frame selects nothing"
        );

        /* A completely flat picture: importance is zero
        everywhere, so the normalisation divides by
        nothing. It must still place points — the
        Uniform floor is what keeps this from returning
        an empty mesh. */
        let (fw, fh) = (32, 32);
        let flat: Vec<[f64; 4]> = (0..fw * fh).map(|_| [0.5, 0.5, 0.5, 1.0]).collect();
        let mut p = default_params();
        let fimp = importance_full(&flat, fw, fh, &p);
        for v in &fimp {
            assert!(
                near(*v, 0.0, 1e-6),
                "a flat picture has no importance anywhere"
            );
        }

        p.target_tris = 200;
        let fpts = select_points(&fimp, fw, fh, &p, POINTS_MAX);
        assert!(fpts.len() >= 4, "a flat picture still gets a mesh");
        let fcap = 2 * fpts.len() as i32 + 16;
        let ft = delaunay(&fpts, fcap);
        assert!(!ft.is_empty(), "and it triangulates");

        let mut fid = vec![0i32; (fw * fh) as usize];
        rasterize(&fpts, &ft, &mut fid, fw, fh);
        let unc = fid.iter().filter(|&&t| t < 0).count();
        assert_eq!(unc, 0, "and still covers every pixel");
    }

    /* -- 7. windowing and banding change nothing --- */
    #[test]
    fn windowed_and_banded_rasterisation_match_whole() {
        let (w, h) = (64, 48);
        let img = make_image(w, h);
        let plane = to_space_plane(&img, Space::Rgb);
        let mut p = default_params();
        p.target_tris = 500;
        let imp = importance_full(&plane, w, h, &p);
        let pts = select_points(&imp, w, h, &p, POINTS_MAX);
        let cap = 2 * pts.len() as i32 + 16;
        let tris = delaunay(&pts, cap);
        assert!(!tris.is_empty(), "mesh built");

        let mut whole = vec![0i32; (w * h) as usize];
        rasterize(&pts, &tris, &mut whole, w, h);

        /* Banded, whole frame. */
        for bands in 2..=5i32 {
            let mut b = vec![-1i32; (w * h) as usize];
            for i in 0..bands {
                let y0 = (h * i / bands) as usize;
                let y1 = (h * (i + 1) / bands) as usize;
                let rows = (y1 - y0) as i32;
                let chunk = &mut b[y0 * w as usize..y1 * w as usize];
                rasterize_rows(&pts, &tris, chunk, 0, 0, w, y0 as i32, rows);
            }
            assert_eq!(b, whole, "banded == whole");
        }

        /* Windowed, including windows that touch no
        frame edge and windows that touch two. */
        for (rx, ry, rw, rh) in [
            (0, 0, w, h),
            (7, 5, 20, 13),
            (30, 20, w - 30, h - 20),
            (1, 1, 1, 1),
        ] {
            let mut b = vec![-1i32; (rw * rh) as usize];
            /* Banded as well, so the two optimisations
            are checked together. */
            for i in 0..3 {
                let y0 = (rh * i / 3) as usize;
                let y1 = (rh * (i + 1) / 3) as usize;
                let rows = (y1 - y0) as i32;
                let chunk = &mut b[y0 * rw as usize..y1 * rw as usize];
                rasterize_rows(&pts, &tris, chunk, rx, ry, rw, y0 as i32, rows);
            }
            for y in 0..rh {
                for x in 0..rw {
                    assert_eq!(
                        b[(y * rw + x) as usize],
                        whole[((y + ry) * w + (x + rx)) as usize],
                        "windowed == the same part of whole"
                    );
                }
            }
        }

        /* Scaling the mesh instead of the frame. The
        effect triangulates on the reduced plane and
        multiplies the points up, so a mesh built at
        scale 1 and painted at scale S must still cover
        the bigger frame. */
        for s in 2..=4 {
            let up: Vec<Pt> = pts
                .iter()
                .map(|q| Pt {
                    x: q.x * s as f64,
                    y: q.y * s as f64,
                })
                .collect();
            let mut big = vec![0i32; (w * s * h * s) as usize];
            rasterize(&up, &tris, &mut big, w * s, h * s);
            let uncovered = big.iter().filter(|&&t| t < 0).count();
            assert_eq!(uncovered, 0, "the scaled mesh still covers every pixel");
        }
    }

    /* -- 8. the analysis scale --------------------- */
    #[test]
    fn analysis_scale_behaves() {
        assert_eq!(
            analysis_scale(1920, 1080, 2000),
            4,
            "HD at the default reduces by 4"
        );
        assert_eq!(analysis_scale(3840, 2160, 2000), 4, "and 4K is capped at 4");

        /* A dense mesh must fall back to full
        resolution on its own. */
        assert_eq!(
            analysis_scale(1920, 1080, COUNT_MAX),
            1,
            "a dense mesh analyses at full resolution"
        );

        /* Monotone in the count, and never zero or
        negative — it is used as a divisor and as a
        buffer stride. */
        let mut prev = ANALYSIS_MAX + 1;
        let mut count = 4;
        while count <= COUNT_MAX {
            let s = analysis_scale(1920, 1080, count);
            assert!((1..=ANALYSIS_MAX).contains(&s), "in range");
            assert!(s <= prev, "more triangles never means a coarser analysis");
            prev = s;
            count = count * 3 / 2 + 1;
        }
        let mut w = 64;
        while w <= 8192 {
            let s = analysis_scale(w, w, 2000);
            assert!(
                (1..=ANALYSIS_MAX).contains(&s),
                "in range on any frame size"
            );
            w *= 2;
        }

        /* Degenerate arguments must not divide by zero
        or return 0. */
        assert_eq!(analysis_scale(0, 0, 2000), 1, "an empty frame gives 1");
        assert_eq!(analysis_scale(1920, 1080, 0), 1, "no triangles gives 1");

        /* Every position hashed by the effect is hashed
        at LAYER scale, so the same layer pixel gives
        the same value whatever the analysis plane was
        reduced by. */
        let mut a = default_params();
        a.scale = 1;
        a.ox = 100;
        a.oy = 40;
        let mut b = default_params();
        b.scale = 4;
        b.ox = 100;
        b.oy = 40;
        assert_eq!(
            layer_x(8, &b),
            layer_x(32, &a),
            "layer x survives the reduction"
        );
        assert_eq!(
            layer_y(8, &b),
            layer_y(32, &a),
            "layer y survives the reduction"
        );
    }

    // -----------------------------------------------------------------
    // Render level

    /// A small image with an alpha variety
    /// (premultiplied-legal: alpha 0 only where rgb
    /// is 0).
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

    /// A busier picture: per-pixel hash noise, opaque,
    /// plus a flat block.
    fn busy_image(w: usize, h: usize) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                if x < w / 4 && y < h / 4 {
                    px.push([0.25, 0.5, 0.75, 1.0]);
                } else {
                    px.push([
                        rand2(x as i32, y as i32) as f32,
                        rand2(x as i32 + 41, y as i32) as f32,
                        rand2(x as i32, y as i32 + 17) as f32,
                        1.0,
                    ]);
                }
            }
        }
        Image::new(w, h, px)
    }

    #[test]
    fn amount_zero_is_a_verbatim_copy() {
        let img = test_image();
        let s = Settings {
            amount: 0.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_eq!(
            out.pixels, img.pixels,
            "Amount 0 copies the source bit for bit"
        );
        /* Also in Wireframe mode: the wire is part of
        the effect side of the blend. */
        let s = Settings {
            amount: 0.0,
            output: Output::Wireframe,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_eq!(out.pixels, img.pixels, "Amount 0 copies in Wireframe too");
    }

    #[test]
    fn a_flat_picture_renders_flat() {
        let img = Image::new(40, 30, vec![[0.25, 0.5, 0.75, 1.0]; 40 * 30]);
        for space in [Space::Rgb, Space::Oklab] {
            let s = Settings {
                space,
                ..Settings::default()
            };
            let out = render(s, &img);
            for px in &out.pixels {
                for k in 0..3 {
                    assert!(
                        (px[k] - img.pixels[0][k]).abs() <= 1e-6,
                        "a flat picture averages back to itself ({space:?})"
                    );
                }
                assert_eq!(px[3], 1.0);
            }
        }
    }

    #[test]
    fn wireframe_output_is_lines_over_empty() {
        let img = busy_image(96, 72);
        let s = Settings {
            output: Output::Wireframe,
            wire_color: [1.0, 0.0, 0.0],
            count: 300,
            ..Settings::default()
        };
        let out = render(s, &img);
        let mut empty = 0;
        let mut lined = 0;
        for px in &out.pixels {
            if px[3] == 0.0 {
                assert_eq!(*px, [0.0, 0.0, 0.0, 0.0], "off-wire is transparent black");
                empty += 1;
            } else {
                /* The wire colour, straight: red at the
                triangle's coverage. */
                assert!(near(px[0] as f64, 1.0, 1e-6), "wire is the wire colour");
                assert_eq!(px[1], 0.0);
                assert_eq!(px[2], 0.0);
                lined += 1;
            }
        }
        assert!(empty > 0 && lined > 0, "both lines and gaps appear");
    }

    #[test]
    fn region_matches_the_full_frame() {
        let img = busy_image(120, 90);
        let s = Settings {
            count: 800,
            ..Settings::default()
        };
        let full = render(s, &img);
        let (ox, oy, w, h) = (17, 11, 64, 48);
        let part = render_rect(s, &img, (0, 0), (ox, oy), w, h);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    part.pixels[y * w + x],
                    full.pixels[(oy as usize + y) * img.width + (ox as usize + x)],
                    "a partial render is the crop of the full one"
                );
            }
        }
    }

    #[test]
    fn worker_count_changes_nothing() {
        let img = busy_image(160, 120);
        let s = Settings::default();
        let one = render_with_workers(s, &img, 1);
        let many = render_with_workers(s, &img, 4);
        assert_eq!(one.pixels, many.pixels, "banding is invisible");
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let mut px = vec![[0.5f32, 0.25, 0.75, 1.0]; 64];
        px[0] = [f32::NAN, 0.0, 0.0, 1.0];
        px[1] = [8.0, -2.0, 0.5, 0.75];
        px[2] = [0.0, 0.0, 0.0, 0.0];
        let img = Image::new(8, 8, px);
        for space in [Space::Rgb, Space::Oklab] {
            let out = render(
                Settings {
                    space,
                    ..Settings::default()
                },
                &img,
            );
            for p in &out.pixels {
                for v in p {
                    assert!(v.is_finite(), "output is finite ({space:?})");
                }
            }
        }
    }

    #[test]
    fn the_default_mesh_is_near_the_requested_count() {
        let img = busy_image(1170, 658);
        let s = Settings::default();
        /* Rebuild the mesh the way the render does and
        count it. */
        let scale = analysis_scale(img.width as i32, img.height as i32, s.count);
        // floor(sqrt(1170*658 / (2000*64))) = floor(2.45) = 2.
        assert_eq!(scale, 2, "the showcase size analyses at S=2");
        let lw = (img.width as i32 + scale - 1) / scale;
        let lh = (img.height as i32 + scale - 1) / scale;
        let premul: Vec<[f64; 4]> = img.pixels.iter().map(|p| decode_premul(*p)).collect();
        /* S=4 box decode, straight colour in the
        working space (the render's stage 1). */
        let mut plane = vec![[0.0f64; 4]; (lw * lh) as usize];
        for ay in 0..lh {
            for ax in 0..lw {
                let mut acc = [0.0f64; 4];
                let mut ns = 0;
                for sy in ay * scale..(ay * scale + scale).min(img.height as i32) {
                    for sx in ax * scale..(ax * scale + scale).min(img.width as i32) {
                        let q = premul[(sy * img.width as i32 + sx) as usize];
                        let mut straight = q;
                        unpremul(&mut straight);
                        let v = to_space([straight[0], straight[1], straight[2]], s.space);
                        acc[0] += v[0];
                        acc[1] += v[1];
                        acc[2] += v[2];
                        acc[3] += q[3];
                        ns += 1;
                    }
                }
                let k = 1.0 / ns as f64;
                for i in 0..4 {
                    acc[i] *= k;
                }
                plane[(ay * lw + ax) as usize] = acc;
            }
        }
        let p = TriParams::from_settings(&s, (0, 0), scale);
        let imp = importance_full(&plane, lw, lh, &p);
        let pts = select_points(&imp, lw, lh, &p, s.count / 2 + 8);
        let tris = delaunay(&pts, 2 * (s.count / 2 + 8) + 16);
        assert!(
            tris.len() > 1500 && tris.len() <= 2 * pts.len(),
            "default mesh: {} points -> {} triangles",
            pts.len(),
            tris.len()
        );
    }

    #[test]
    fn margin_is_the_whole_layer_or_nothing() {
        let d = Settings::default();
        assert_eq!(d.checkout_margin(1920, 1080), 3000);
        let off = Settings { amount: 0.0, ..d };
        assert_eq!(off.checkout_margin(1920, 1080), 0);
    }
    #[test]
    fn widened_range_ends_render_finite() {
        let img = busy_image(96, 64);
        for s in [
            Settings {
                detail: 0.0,
                ..Settings::default()
            },
            Settings {
                detail: DETAIL_MAX,
                ..Settings::default()
            },
            Settings {
                count: COUNT_MAX,
                ..Settings::default()
            },
        ] {
            assert!(render(s, &img)
                .pixels
                .iter()
                .flatten()
                .all(|v| v.is_finite()));
        }
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = busy_image(1920, 1080);
        for (name, s) in [
            ("default", Settings::default()),
            (
                "old max 20000",
                Settings {
                    count: 20000,
                    ..Settings::default()
                },
            ),
            (
                "new max",
                Settings {
                    count: COUNT_MAX,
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

#[cfg(test)]
mod scan_tests {
    use super::*;

    #[test]
    fn shared_edges_match_individual_cross_tests() {
        let pts = [
            Pt { x: 0.5, y: 0.5 },
            Pt { x: 128.5, y: 0.5 },
            Pt { x: 128.5, y: 128.5 },
            Pt { x: 0.5, y: 128.5 },
        ];
        let tris = [Tri { a: 0, b: 1, c: 2 }, Tri { a: 0, b: 2, c: 3 }];
        let mut ids = vec![-1; 130 * 130];
        rasterize(&pts, &tris, &mut ids, 130, 130);
        for (i, &id) in ids.iter().enumerate() {
            let p = Pt {
                x: (i % 130) as f64 + 0.5,
                y: (i / 130) as f64 + 0.5,
            };
            let mut expected = -1;
            for (t, tri) in tris.iter().enumerate() {
                let [a, b, c] = [tri.a, tri.b, tri.c].map(|v| pts[v as usize]);
                if cross(a, b, p) >= 0. && cross(b, c, p) >= 0. && cross(c, a, p) >= 0. {
                    expected = t as i32;
                }
            }
            assert_eq!(id, expected);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn lab_vectors_match_scalar_bits() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for n in 0..256 {
            let x = (n as f32 / 255.) as f64;
            let samples = [
                [0., 0., 0., 1.],
                [x, 0., 1., 1.],
                [1., x, x, 1.],
                [x, x, x, 1.],
            ];
            let channels = unsafe { lab4(samples) };
            for (i, &[r, g, b, _]) in samples.iter().enumerate() {
                for (c, v) in oklab_from_rgb([r, g, b]).into_iter().enumerate() {
                    assert_eq!(v.to_bits(), channels[c][i].to_bits());
                }
            }
        }
    }
}
