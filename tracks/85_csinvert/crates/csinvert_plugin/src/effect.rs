//! Csinvert: convert each pixel into a chosen colour space,
//! invert the selected components *inside that space*, convert
//! back and blend with the source by Mix. Alpha passes through
//! unchanged. A Rust implementation of the director's verified
//! Python prototype (`proto_track85_86.py`); the look was
//! approved from that prototype's contact sheet.
//!
//! The six spaces and the inversion of each component:
//!
//! | Space  | ch 1          | ch 2    | ch 3    |
//! |--------|---------------|---------|---------|
//! | RGB    | R -> 1 - R    | G       | B       |
//! | HSV    | H -> H + 1/2  | S -> 1-S| V -> 1-V|
//! | HSL    | H -> H + 1/2  | S -> 1-S| L -> 1-L|
//! | YIQ    | Y -> 1 - Y    | I -> -I | Q -> -Q |
//! | CIELAB | L -> 1 - L    | a -> -a | b -> -b |
//! | Oklab  | L -> 1 - L    | a -> -a | b -> -b |
//!
//! (hue rotation is modulo 1; Lab's L is normalized to 0..1
//! inside the conversion, a/b stay raw, exactly as the
//! prototype carries them.)
//!
//! Conversions are the standard ones, transcribed from the
//! prototype: sRGB with the broken-line transfer function,
//! XYZ with the prototype's matrix and D65 white, CIE Lab with
//! epsilon = 216/24389 and kappa = 24389/27, Oklab with Björn
//! Ottosson's matrices, YIQ with the NTSC matrix (the inverse
//! matrices are the numerical inverses of the forward ones,
//! as `numpy.linalg.inv` produced for the prototype).
//!
//! Two implementations of the same formulas live here:
//!
//! - the f64 reference ([`apply_reference`] and the `*_ref`
//!   conversion functions), a formula-for-formula transcription
//!   of the prototype, transcendentals routed through
//!   `ae_detmath` / `ae_color` so the preview and the .aex agree;
//! - the f32 fast path the renderer uses ([`apply_fast`]): the
//!   sRGB transfer functions are read from lookup tables over
//!   [0, 4] with linear interpolation and an exact-formula
//!   fallback outside (the Track 38 pattern), and cube roots
//!   use a division-free f32 reciprocal-cube-root iteration
//!   (~4e-7 relative error). The fast path deviates from the
//!   f64 reference by ~1e-5 at most (the test suite sweeps
//!   random pixels and requires 1e-4 per channel). With AVX2 it
//!   runs on eight pixels at once (`effect_avx2.rs`, the same bits).
//!
//! Identity shortcut: with no channel inverted, or Mix = 0,
//! the conversion round trip is mathematically the identity,
//! so the renderer copies the (finite-sanitized) input — the
//! output is then *exactly* the input, which the roundtrip
//! tests assert.
//!
//! Host independent (straight, normalized RGBA) so it can be
//! unit tested and previewed without After Effects. Input
//! values are made finite first (NaN is 0, per the repo's
//! alpha contract); the colour itself is otherwise fed to the
//! conversions raw, so HDR values behave as the formulas say
//! (the transfer functions' linear segments and the gamut
//! clamp inside `linear_to_srgb` — negative linear light
//! becomes 0 — are the prototype's own behaviour).
//!
//! The effect is pixel-independent, so a partial render is a
//! crop of the whole result by construction, and every output
//! pixel is computed independently of the row chunking.

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::{from_bgra8, to_bgra8};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

#[cfg(target_arch = "x86_64")]
#[path = "effect_avx2.rs"]
mod avx2;

/// The six colour spaces, in the popup's order. Discriminants
/// are the 1-based AE popup values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Rgb = 1,
    Hsv = 2,
    Hsl = 3,
    Yiq = 4,
    Lab = 5,
    Oklab = 6,
}

impl Space {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 6] = ["RGB", "HSV", "HSL", "YIQ", "CIELAB", "Oklab"];

    /// All spaces, in popup order (tests and sweeps).
    pub const ALL: [Space; 6] = [
        Space::Rgb,
        Space::Hsv,
        Space::Hsl,
        Space::Yiq,
        Space::Lab,
        Space::Oklab,
    ];

    /// The default popup value.
    pub const DEFAULT: Self = Space::Rgb;

    /// From a 1-based AE popup value; anything else is the default.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Space::Hsv,
            3 => Space::Hsl,
            4 => Space::Yiq,
            5 => Space::Lab,
            6 => Space::Oklab,
            _ => Space::Rgb,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The colour space the inversion happens in.
    pub space: Space,
    /// Which of the space's three components to invert.
    pub invert: [bool; 3],
    /// How far each of them goes, 0 to 1: the fraction of the way to the
    /// inverted value (of the half turn for a hue). Always 1 in the AE
    /// plug-in; the YMM4 version has a slider for each.
    pub amount: [f32; 3],
    /// Blend with the inverted colour, as a fraction (AE slider
    /// percent / 100). 1 is the full inversion, 0 the source.
    pub mix: f32,
}

impl Default for Settings {
    /// The registered defaults: RGB, all three channels
    /// inverted, Mix 100 %.
    fn default() -> Self {
        Self {
            space: Space::Rgb,
            invert: [true, true, true],
            amount: [1.0; 3],
            mix: 1.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; a non-finite Mix falls back to
    /// the default (full inversion).
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        Self {
            space: self.space,
            invert: std::array::from_fn(|k| {
                self.invert[k] && sanitize(self.amount[k], 0.0, 1.0, 1.0) > 0.0
            }),
            amount: self.amount.map(|a| sanitize(a, 0.0, 1.0, 1.0)),
            mix: sanitize(self.mix, 0.0, 1.0, d.mix),
        }
    }

    /// True when the settings cannot change any pixel: no
    /// channel inverted, or Mix = 0. The conversion round trip
    /// is the identity in that case.
    fn is_identity(&self) -> bool {
        self.mix <= 0.0 || !self.invert.iter().any(|&b| b)
    }
}

// ---------------------------------------------------------------------------
// f64 reference (transcribed from the Python prototype)

fn srgb_to_linear_ref(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ae_detmath::pow((c + 0.055) / 1.055, 2.4)
    }
}

fn linear_to_srgb_ref(c: f64) -> f64 {
    let c = c.max(0.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * ae_detmath::pow(c, 1.0 / 2.4) - 0.055
    }
}

fn rgb_to_hsv_ref(r: f64, g: f64, b: f64) -> [f64; 3] {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let mut h = 0.0;
    if d != 0.0 {
        h = if mx == r {
            ((g - b) / d).rem_euclid(6.0)
        } else if mx == g {
            (b - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        };
    }
    h /= 6.0;
    let s = if mx == 0.0 { 0.0 } else { d / mx.max(1e-12) };
    [h, s, mx]
}

fn hsv_to_rgb_ref(h: f64, s: f64, v: f64) -> [f64; 3] {
    let h = h.rem_euclid(1.0);
    let h6 = h * 6.0;
    let i = (h6.floor() as i32).rem_euclid(6);
    let f = h6 - h6.floor();
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

fn rgb_to_hsl_ref(r: f64, g: f64, b: f64) -> [f64; 3] {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let l = (mx + mn) / 2.0;
    let hsv = rgb_to_hsv_ref(r, g, b);
    let d = mx - mn;
    let s = if d == 0.0 {
        0.0
    } else {
        d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-12)
    };
    [hsv[0], s, l]
}

fn hsl_to_rgb_ref(h: f64, s: f64, l: f64) -> [f64; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let h6 = h * 6.0;
    let x = c * (1.0 - (h6.rem_euclid(2.0) - 1.0).abs());
    let m = l - c / 2.0;
    let i = (h6.floor() as i32).rem_euclid(6);
    let base = match i {
        0 => [c, x, 0.0],
        1 => [x, c, 0.0],
        2 => [0.0, c, x],
        3 => [0.0, x, c],
        4 => [x, 0.0, c],
        _ => [c, 0.0, x],
    };
    [base[0] + m, base[1] + m, base[2] + m]
}

/// sRGB (linear) -> CIE XYZ, the prototype's matrix.
const XYZ_FROM_LINEAR: [[f64; 3]; 3] = [
    [0.41239080, 0.35758434, 0.18048079],
    [0.21263901, 0.71516868, 0.07219232],
    [0.01933082, 0.11919478, 0.95053215],
];

/// The numerical inverse of [`XYZ_FROM_LINEAR`] (the prototype
/// computes it with `numpy.linalg.inv`).
const LINEAR_FROM_XYZ: [[f64; 3]; 3] = [
    [3.240969956886719, -1.5373831848246122, -0.4986107617124822],
    [-0.9692436579718211, 1.8759675106107703, 0.04155505340627138],
    [
        0.055630078074015224,
        -0.2039769586936403,
        1.0569715179397963,
    ],
];

/// CIE D65 reference white.
const D65: [f64; 3] = [0.95047, 1.0, 1.08883];

const LAB_EPSILON: f64 = 216.0 / 24389.0;
const LAB_KAPPA: f64 = 24389.0 / 27.0;

fn lab_f(t: f64) -> f64 {
    if t > LAB_EPSILON {
        ae_color::cbrt(t)
    } else {
        (LAB_KAPPA * t + 16.0) / 116.0
    }
}

fn lab_finv(f: f64) -> f64 {
    let f3 = f * f * f;
    if f3 > LAB_EPSILON {
        f3
    } else {
        (116.0 * f - 16.0) / LAB_KAPPA
    }
}

fn rgb_to_lab_ref(r: f64, g: f64, b: f64) -> [f64; 3] {
    let lin = [
        srgb_to_linear_ref(r),
        srgb_to_linear_ref(g),
        srgb_to_linear_ref(b),
    ];
    let xyz = [
        XYZ_FROM_LINEAR[0][0] * lin[0]
            + XYZ_FROM_LINEAR[0][1] * lin[1]
            + XYZ_FROM_LINEAR[0][2] * lin[2],
        XYZ_FROM_LINEAR[1][0] * lin[0]
            + XYZ_FROM_LINEAR[1][1] * lin[1]
            + XYZ_FROM_LINEAR[1][2] * lin[2],
        XYZ_FROM_LINEAR[2][0] * lin[0]
            + XYZ_FROM_LINEAR[2][1] * lin[1]
            + XYZ_FROM_LINEAR[2][2] * lin[2],
    ];
    let f = [
        lab_f(xyz[0] / D65[0]),
        lab_f(xyz[1] / D65[1]),
        lab_f(xyz[2] / D65[2]),
    ];
    [
        (116.0 * f[1] - 16.0) / 100.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

fn lab_to_rgb_ref(l: f64, a: f64, b: f64) -> [f64; 3] {
    let lin = lab_to_linear_ref(l, a, b);
    [
        linear_to_srgb_ref(lin[0]),
        linear_to_srgb_ref(lin[1]),
        linear_to_srgb_ref(lin[2]),
    ]
}

fn rgb_to_oklab_ref(r: f64, g: f64, b: f64) -> [f64; 3] {
    let lin = [
        srgb_to_linear_ref(r),
        srgb_to_linear_ref(g),
        srgb_to_linear_ref(b),
    ];
    let l = ae_color::cbrt(
        (0.4122214708 * lin[0] + 0.5363325363 * lin[1] + 0.0514459929 * lin[2]).max(0.0),
    );
    let m = ae_color::cbrt(
        (0.2119034982 * lin[0] + 0.6806995451 * lin[1] + 0.1073969566 * lin[2]).max(0.0),
    );
    let s = ae_color::cbrt(
        (0.0883024619 * lin[0] + 0.2817188376 * lin[1] + 0.6299787005 * lin[2]).max(0.0),
    );
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

fn oklab_to_rgb_ref(l: f64, a: f64, b: f64) -> [f64; 3] {
    let lin = oklab_to_linear_ref(l, a, b);
    [
        linear_to_srgb_ref(lin[0]),
        linear_to_srgb_ref(lin[1]),
        linear_to_srgb_ref(lin[2]),
    ]
}

/// CIELAB -> linear sRGB (no gamma, no clamp). The backward
/// LUT stores this: cubes + a matrix are smooth, unlike the
/// clamped, gamma-encoded result.
fn lab_to_linear_ref(l: f64, a: f64, b: f64) -> [f64; 3] {
    let fy = (l * 100.0 + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    let xyz = [
        lab_finv(fx) * D65[0],
        lab_finv(fy) * D65[1],
        lab_finv(fz) * D65[2],
    ];
    mat3(&LINEAR_FROM_XYZ, xyz)
}

/// Oklab -> linear sRGB (no gamma, no clamp).
fn oklab_to_linear_ref(l: f64, a: f64, b: f64) -> [f64; 3] {
    let ll = l + 0.3963377774 * a + 0.2158037573 * b;
    let mm = l - 0.1055613458 * a - 0.0638541728 * b;
    let ss = l - 0.0894841775 * a - 1.2914855480 * b;
    let (l3, m3, s3) = (ll * ll * ll, mm * mm * mm, ss * ss * ss);
    [
        4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
        -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
        -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3,
    ]
}

/// RGB -> YIQ, the NTSC matrix of the prototype.
const YIQ_FROM_RGB: [[f64; 3]; 3] = [
    [0.299, 0.587, 0.114],
    [0.5959, -0.2746, -0.3213],
    [0.2115, -0.5227, 0.3112],
];

/// The numerical inverse of [`YIQ_FROM_RGB`].
const RGB_FROM_YIQ: [[f64; 3]; 3] = [
    [1.0, 0.9560502263958944, 0.6207549413271235],
    [1.0, -0.2720523436889242, -0.6472057134551779],
    [1.0, -1.1067043153243323, 1.7044212836963109],
];

fn mat3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Forward conversion of the reference implementation.
pub fn rgb_to_space_ref(space: Space, rgb: [f64; 3]) -> [f64; 3] {
    match space {
        Space::Rgb => rgb,
        Space::Hsv => rgb_to_hsv_ref(rgb[0], rgb[1], rgb[2]),
        Space::Hsl => rgb_to_hsl_ref(rgb[0], rgb[1], rgb[2]),
        Space::Yiq => mat3(&YIQ_FROM_RGB, rgb),
        Space::Lab => rgb_to_lab_ref(rgb[0], rgb[1], rgb[2]),
        Space::Oklab => rgb_to_oklab_ref(rgb[0], rgb[1], rgb[2]),
    }
}

/// Backward conversion of the reference implementation.
pub fn space_to_rgb_ref(space: Space, c: [f64; 3]) -> [f64; 3] {
    match space {
        Space::Rgb => c,
        Space::Hsv => hsv_to_rgb_ref(c[0], c[1], c[2]),
        Space::Hsl => hsl_to_rgb_ref(c[0], c[1], c[2]),
        Space::Yiq => mat3(&RGB_FROM_YIQ, c),
        Space::Lab => lab_to_rgb_ref(c[0], c[1], c[2]),
        Space::Oklab => oklab_to_rgb_ref(c[0], c[1], c[2]),
    }
}

/// Invert the selected components inside the space (shared by
/// the reference and the fast path; the operation is exact in
/// both precisions).
fn invert_components<T>(
    space: Space,
    mut c: [T; 3],
    invert: [bool; 3],
    amount: [T; 3],
    one: T,
    half: T,
) -> [T; 3]
where
    T: Copy
        + core::ops::Sub<Output = T>
        + core::ops::Neg<Output = T>
        + core::ops::Add<Output = T>
        + core::ops::Mul<Output = T>
        + PartialOrd,
{
    for k in 0..3 {
        if !invert[k] {
            continue;
        }
        if k == 0 && matches!(space, Space::Hsv | Space::Hsl) {
            // (h + 1/2) mod 1 for h in [0, 1) — the only
            // hues the conversions produce — written as a
            // conditional subtract so the fast path needs
            // no libm `fmod` (exactly equal there).
            let h = c[0] + half * amount[0];
            c[0] = if h >= one { h - one } else { h };
            continue;
        }
        let signed = k > 0 && matches!(space, Space::Yiq | Space::Lab | Space::Oklab);
        let to = if signed { -c[k] } else { one - c[k] };
        c[k] = if amount[k] == one {
            to
        } else {
            c[k] + (to - c[k]) * amount[k]
        };
    }
    c
}

/// The whole effect on one pixel, f64 reference: convert,
/// invert, convert back, blend by Mix.
pub fn apply_reference(settings: &Settings, rgb: [f64; 3]) -> [f64; 3] {
    let s = settings.sanitized();
    if s.is_identity() {
        return rgb;
    }
    let space = rgb_to_space_ref(s.space, rgb);
    let inverted = invert_components(
        s.space,
        space,
        s.invert,
        s.amount.map(f64::from),
        1.0f64,
        0.5f64,
    );
    let back = space_to_rgb_ref(s.space, inverted);
    let m = s.mix as f64;
    [
        rgb[0] + (back[0] - rgb[0]) * m,
        rgb[1] + (back[1] - rgb[1]) * m,
        rgb[2] + (back[2] - rgb[2]) * m,
    ]
}

// ---------------------------------------------------------------------------
// Fast path (rendering)
//
// The same formulas in f32. The sRGB transfer functions come
// from lookup tables with linear interpolation and an
// exact-formula fallback outside the tables' range (the
// Track 38 pattern): a 4096-interval table over [0, 1] (the
// in-gamut range, where the compression curve's curvature
// near the linear segment demands the fine step — worst
// interpolation error ~2e-5) plus a 1024-interval table over
// [1, 4] for HDR values (both curves are gentle there).
// Together they are ~41 KiB, cache-resident where a single
// 16384-interval table is not. Cube roots use `cbrt_f32`
// below, divisions are replaced by reciprocal multiplies
// wherever the divisor is a constant, and the hue arithmetic
// avoids `rem_euclid` (a libm `fmod` call) in favour of
// conditional adds — the values it sees are in [0, 1) by
// construction, where the two are exactly equal.

/// Intervals of the [0, 1] gamma tables.
const GAMMA_LUT_LO_STEPS: usize = 4096;
/// Intervals of the [1, GAMMA_LUT_MAX] gamma tables.
const GAMMA_LUT_HI_STEPS: usize = 1024;
/// The gamma tables span [0, GAMMA_LUT_MAX] — past 1.0, so
/// HDR highlights stay on the fast path too.
const GAMMA_LUT_MAX: f32 = 4.0;

/// One transfer function's two tables: the nodes over [0, 1], then
/// those over [1, GAMMA_LUT_MAX].
struct GammaLut {
    values: [f32; GAMMA_LUT_LO_STEPS + 1 + GAMMA_LUT_HI_STEPS + 1],
}

/// Both transfer functions' tables, built once from the exact
/// f64 formulas.
struct GammaTables {
    to_linear: GammaLut,
    to_srgb: GammaLut,
}

fn gamma_tables() -> &'static GammaTables {
    static TABLES: std::sync::OnceLock<GammaTables> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let lo = |i: usize| i as f64 / GAMMA_LUT_LO_STEPS as f64;
        let hi =
            |i: usize| 1.0 + i as f64 * (GAMMA_LUT_MAX as f64 - 1.0) / GAMMA_LUT_HI_STEPS as f64;
        let build = |f: fn(f64) -> f64| GammaLut {
            values: core::array::from_fn(|i| {
                f(if i <= GAMMA_LUT_LO_STEPS {
                    lo(i)
                } else {
                    hi(i - GAMMA_LUT_LO_STEPS - 1)
                }) as f32
            }),
        };
        GammaTables {
            to_linear: build(srgb_to_linear_ref),
            to_srgb: build(linear_to_srgb_ref),
        }
    })
}

/// Linear-interpolated table read; `x` must be in
/// [0, GAMMA_LUT_MAX].
#[inline(always)]
fn lut_lookup(lut: &GammaLut, x: f32) -> f32 {
    let (lo, hi) = lut.values.split_at(GAMMA_LUT_LO_STEPS + 1);
    if x <= 1.0 {
        let pos = x * GAMMA_LUT_LO_STEPS as f32;
        let idx = (pos as usize).min(GAMMA_LUT_LO_STEPS - 1);
        let frac = pos - idx as f32;
        lo[idx] + (lo[idx + 1] - lo[idx]) * frac
    } else {
        let pos = (x - 1.0) * (GAMMA_LUT_HI_STEPS as f32 / (GAMMA_LUT_MAX - 1.0));
        let idx = (pos as usize).min(GAMMA_LUT_HI_STEPS - 1);
        let frac = pos - idx as f32;
        hi[idx] + (hi[idx + 1] - hi[idx]) * frac
    }
}

#[inline(always)]
fn srgb_to_linear_fast(lut: &GammaLut, c: f32) -> f32 {
    if c <= 0.04045 {
        // The exact formula's linear segment (also covers every
        // negative input).
        c * (1.0 / 12.92)
    } else if c <= GAMMA_LUT_MAX {
        lut_lookup(lut, c)
    } else {
        srgb_to_linear_ref(c as f64) as f32
    }
}

#[inline(always)]
fn linear_to_srgb_fast(lut: &GammaLut, c: f32) -> f32 {
    if c <= 0.0 {
        // The reference clamps negative linear light to 0 first.
        0.0
    } else if c <= 0.0031308 {
        c * 12.92
    } else if c <= GAMMA_LUT_MAX {
        lut_lookup(lut, c)
    } else {
        linear_to_srgb_ref(c as f64) as f32
    }
}

/// f32 cube root, division-free: a bit-hack seed for the
/// *reciprocal* cube root (max relative error ~4 %), three
/// Newton iterations `z = z(4 - x z^3)/3` (pure multiply-add,
/// ~4e-7 relative error — measured against `ae_color::cbrt`
/// in the tests), then `cbrt(x) = x z^2`. Sign-correct for
/// negative inputs (Lab's f curve can see small negative t
/// for HDR colours); 0 maps to 0.
#[inline(always)]
fn cbrt_f32(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    // bits / 3 via the magic-multiply form (0xAAAAAAAB >> 33):
    // a u32 division per cube root costs ~25 cycles, this is 3.
    let third = ((ax.to_bits() as u64 * 0xAAAA_AAAB) >> 33) as u32;
    let mut z = f32::from_bits(0x54a0_0000 - third);
    for _ in 0..3 {
        z = z * (4.0 - ax * z * z * z) * (1.0 / 3.0);
    }
    sign * (ax * z * z)
}

#[inline(always)]
fn rgb_to_hsv_fast(r: f32, g: f32, b: f32) -> [f32; 3] {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let mut h = 0.0;
    if d != 0.0 {
        h = if mx == r {
            // The reference's rem_euclid(6.0) of a value in
            // [-1, 1]: a conditional add is exactly that, with
            // no libm call.
            let t = (g - b) / d;
            if t < 0.0 {
                t + 6.0
            } else {
                t
            }
        } else if mx == g {
            (b - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        };
    }
    h *= 1.0 / 6.0;
    let s = if mx == 0.0 { 0.0 } else { d / mx.max(1e-12) };
    [h, s, mx]
}

#[inline(always)]
fn hsv_to_rgb_fast(h: f32, s: f32, v: f32) -> [f32; 3] {
    // h is in [0, 1) by construction; fract() is the reference's
    // rem_euclid(1.0) there, without the libm call.
    let h = h.fract();
    let h6 = h * 6.0;
    let h6_floor = h6.floor();
    // (h6_floor as i32) mod 6 for h6_floor in [0, 6]: a
    // conditional subtract, not an integer division.
    let i0 = h6_floor as i32;
    let i = if i0 >= 6 { i0 - 6 } else { i0 };
    let f = h6 - h6_floor;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

#[inline(always)]
fn rgb_to_hsl_fast(r: f32, g: f32, b: f32) -> [f32; 3] {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let l = (mx + mn) / 2.0;
    let hsv = rgb_to_hsv_fast(r, g, b);
    let d = mx - mn;
    let s = if d == 0.0 {
        0.0
    } else {
        d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-12)
    };
    [hsv[0], s, l]
}

#[inline(always)]
fn hsl_to_rgb_fast(h: f32, s: f32, l: f32) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let h6 = h * 6.0;
    // rem_euclid(2.0) of a value in [0, 6), without libm.
    let x = c * (1.0 - (h6 - 2.0 * (h6 * 0.5).floor() - 1.0).abs());
    let m = l - c / 2.0;
    // Sector index: (h6.floor() as i32) mod 6 for h6 in [0, 6],
    // as a conditional subtract instead of an integer division.
    let i0 = h6.floor() as i32;
    let i = if i0 >= 6 { i0 - 6 } else { i0 };
    let base = match i {
        0 => [c, x, 0.0],
        1 => [x, c, 0.0],
        2 => [0.0, c, x],
        3 => [0.0, x, c],
        4 => [x, 0.0, c],
        _ => [c, 0.0, x],
    };
    [base[0] + m, base[1] + m, base[2] + m]
}

#[inline(always)]
fn lab_f_fast(t: f32) -> f32 {
    if t > LAB_EPSILON as f32 {
        cbrt_f32(t)
    } else {
        (LAB_KAPPA as f32 * t + 16.0) * (1.0 / 116.0)
    }
}

#[inline(always)]
fn lab_finv_fast(f: f32) -> f32 {
    let f3 = f * f * f;
    if f3 > LAB_EPSILON as f32 {
        f3
    } else {
        (116.0 * f - 16.0) * (27.0 / 24389.0)
    }
}

#[inline(always)]
fn mat3_f32(m: &[[f64; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        (m[0][0] as f32 * v[0] + m[0][1] as f32 * v[1] + m[0][2] as f32 * v[2]),
        (m[1][0] as f32 * v[0] + m[1][1] as f32 * v[1] + m[1][2] as f32 * v[2]),
        (m[2][0] as f32 * v[0] + m[2][1] as f32 * v[1] + m[2][2] as f32 * v[2]),
    ]
}

/// The whole effect on one pixel, f32 fast path (the renderer's
/// per-pixel function). `settings` must already be sanitized.
/// The colour space is a const generic (its `Space`
/// discriminant) so each render loop is specialized: no
/// per-pixel dispatch, and the other spaces' code does not
/// compete for registers or instruction cache.
#[inline(always)]
fn apply_fast<const SPACE: u8>(
    settings: &Settings,
    tables: &GammaTables,
    rgb: [f32; 3],
) -> [f32; 3] {
    let space: [f32; 3] = if SPACE == 1 {
        rgb
    } else if SPACE == 2 {
        rgb_to_hsv_fast(rgb[0], rgb[1], rgb[2])
    } else if SPACE == 3 {
        rgb_to_hsl_fast(rgb[0], rgb[1], rgb[2])
    } else if SPACE == 4 {
        mat3_f32(&YIQ_FROM_RGB, rgb)
    } else if SPACE == 5 {
        let lin = [
            srgb_to_linear_fast(&tables.to_linear, rgb[0]),
            srgb_to_linear_fast(&tables.to_linear, rgb[1]),
            srgb_to_linear_fast(&tables.to_linear, rgb[2]),
        ];
        let xyz = mat3_f32(&XYZ_FROM_LINEAR, lin);
        let f = [
            lab_f_fast(xyz[0] * (1.0 / D65[0]) as f32),
            lab_f_fast(xyz[1] * (1.0 / D65[1]) as f32),
            lab_f_fast(xyz[2] * (1.0 / D65[2]) as f32),
        ];
        [
            (116.0 * f[1] - 16.0) * 0.01,
            500.0 * (f[0] - f[1]),
            200.0 * (f[1] - f[2]),
        ]
    } else {
        let lin = [
            srgb_to_linear_fast(&tables.to_linear, rgb[0]),
            srgb_to_linear_fast(&tables.to_linear, rgb[1]),
            srgb_to_linear_fast(&tables.to_linear, rgb[2]),
        ];
        let l = cbrt_f32(
            (0.4122214708 * lin[0] + 0.5363325363 * lin[1] + 0.0514459929 * lin[2]).max(0.0),
        );
        let m = cbrt_f32(
            (0.2119034982 * lin[0] + 0.6806995451 * lin[1] + 0.1073969566 * lin[2]).max(0.0),
        );
        let s = cbrt_f32(
            (0.0883024619 * lin[0] + 0.2817188376 * lin[1] + 0.6299787005 * lin[2]).max(0.0),
        );
        [
            0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
        ]
    };
    let inverted = invert_components(
        settings.space,
        space,
        settings.invert,
        settings.amount,
        1.0f32,
        0.5f32,
    );
    let back: [f32; 3] = if SPACE == 1 {
        inverted
    } else if SPACE == 2 {
        hsv_to_rgb_fast(inverted[0], inverted[1], inverted[2])
    } else if SPACE == 3 {
        hsl_to_rgb_fast(inverted[0], inverted[1], inverted[2])
    } else if SPACE == 4 {
        mat3_f32(&RGB_FROM_YIQ, inverted)
    } else if SPACE == 5 {
        let fy = (inverted[0] * 100.0 + 16.0) * (1.0 / 116.0);
        let fx = fy + inverted[1] * 0.002;
        let fz = fy - inverted[2] * 0.005;
        let xyz = [
            lab_finv_fast(fx) * D65[0] as f32,
            lab_finv_fast(fy) * D65[1] as f32,
            lab_finv_fast(fz) * D65[2] as f32,
        ];
        let lin = mat3_f32(&LINEAR_FROM_XYZ, xyz);
        [
            linear_to_srgb_fast(&tables.to_srgb, lin[0]),
            linear_to_srgb_fast(&tables.to_srgb, lin[1]),
            linear_to_srgb_fast(&tables.to_srgb, lin[2]),
        ]
    } else {
        let ll = inverted[0] + 0.3963377774 * inverted[1] + 0.2158037573 * inverted[2];
        let mm = inverted[0] - 0.1055613458 * inverted[1] - 0.0638541728 * inverted[2];
        let ss = inverted[0] - 0.0894841775 * inverted[1] - 1.2914855480 * inverted[2];
        let (l3, m3, s3) = (ll * ll * ll, mm * mm * mm, ss * ss * ss);
        [
            linear_to_srgb_fast(
                &tables.to_srgb,
                4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
            ),
            linear_to_srgb_fast(
                &tables.to_srgb,
                -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
            ),
            linear_to_srgb_fast(
                &tables.to_srgb,
                -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3,
            ),
        ]
    };
    let m = settings.mix;
    [
        rgb[0] + (back[0] - rgb[0]) * m,
        rgb[1] + (back[1] - rgb[1]) * m,
        rgb[2] + (back[2] - rgb[2]) * m,
    ]
}

/// Dispatch to the const-specialized [`apply_fast`] for the
/// settings' space (used by the tests; the renderer dispatches
/// once per frame instead).
fn apply_fast_any(settings: &Settings, tables: &GammaTables, rgb: [f32; 3]) -> [f32; 3] {
    match settings.space {
        Space::Rgb => apply_fast::<1>(settings, tables, rgb),
        Space::Hsv => apply_fast::<2>(settings, tables, rgb),
        Space::Hsl => apply_fast::<3>(settings, tables, rgb),
        Space::Yiq => apply_fast::<4>(settings, tables, rgb),
        Space::Lab => apply_fast::<5>(settings, tables, rgb),
        Space::Oklab => apply_fast::<6>(settings, tables, rgb),
    }
}

// ---------------------------------------------------------------------------
// 3D LUT path (CIELAB / Oklab, in-gamut pixels; evaluation only)
//
// A third implementation of the same formulas,
// for the two spaces whose exact conversions dominate the
// frame cost: two 3D lookup tables per space with tetrahedral
// interpolation —
//
//   RGB --forward LUT--> space components --invert (exact)-->
//   inverted components --backward LUT--> linear RGB
//   --gamma (exact)--> RGB
//
// so the only approximation is the two interpolations; the
// inversion itself is the same exact arithmetic as the other
// paths. The tables' nodes are computed from the f64 reference
// conversions, they are built lazily per space on first use
// and cached process-wide, and any pixel with a channel
// outside [0, 1] (or non-finite, already sanitized away) takes
// the exact f32 fast path instead, so HDR behaviour is
// unchanged. RGB and YIQ are cheap already and stay exact;
// HSV/HSL stay exact too (see `LutKind::HueVec`).
//
// Two refinements make the Plain tables meet the error
// budget (max 2.55 LSB against the f64 reference):
//
// - The forward table is indexed by *warped* coordinates,
//   per-channel cbrt(linear) instead of sRGB (see
//   [`warp_coord`]): both spaces cube-root a linear
//   combination of the linearised channels, so the unwarped
//   map's curvature at black otherwise dominates the error.
// - The backward table stores *linear* RGB and the exact
//   gamma is applied after the lookup: the sRGB-encoded map
//   has a hard clamp kink at the gamut surface and a ~13x
//   gamma slope at black, which cost 25-33 LSB of
//   interpolation error at 48^3 before this split; the linear
//   map (cubes + a matrix) is smooth.
//
// The renderer does not use this path: the exact path computes eight
// pixels at once and beats the scattered loads from ~13 MB of tables,
// and one path gives the same pixels on every machine. The preview's
// error sweep still measures it.
//
// - HSV / HSL (`LutKind::HueVec`, evaluated, not shipped): a
//   plain (H, S, V) table cannot work — H wraps 1 -> 0 on the
//   red plane, and interpolating stored hues across that seam
//   mixes ~1 with ~0 into a wrong hue for saturated reds.
//   Instead the forward table stores the *hue vector*
//   (S·cos 2πH, S·sin 2πH, V or L), which is continuous across
//   the seam and on the gray axis (S -> 0 there). Inverting in
//   this embedding needs no atan2: the hue rotation negates
//   the vector, the saturation inversion rescales it along its
//   own direction. The backward table is indexed by the same
//   embedding (its nodes decode direction/magnitude back to
//   (H, S, ·) for the reference conversion at build time).

/// How a space's components are stored in its LUTs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutKind {
    /// The components themselves.
    Plain,
    /// (S·cos 2πH, S·sin 2πH, third component). Evaluated for
    /// HSV/HSL and rejected: at 64^3 the full-path error stays
    /// at 14.1 LSB (HSV, hue interpolation across cells that
    /// straddle the gray axis) and 4.9 LSB (HSL), over the
    /// 2.55 LSB budget, so those spaces stay on the exact
    /// path; the machinery remains for [`lut_error`]
    /// evaluation.
    #[allow(dead_code)]
    HueVec,
}

impl Space {
    /// The LUT representation used by the render path, or
    /// `None` for the spaces that stay exact (RGB, YIQ for
    /// cost; HSV, HSL because the HueVec tables miss the
    /// error budget — see [`LutKind::HueVec`]).
    fn lut_kind(self) -> Option<LutKind> {
        match self {
            Space::Lab | Space::Oklab => Some(LutKind::Plain),
            _ => None,
        }
    }
}

/// Nodes per axis of the production LUTs (both directions).
/// 64^3 x 3 x f32 = 3.1 MB per table; the four production
/// tables (Lab/Oklab, forward + backward) total ~12.6 MB.
pub const LUT_N: usize = 64;

/// Steps of the forward-axis warp table (see [`warp_coord`]).
const WARP_STEPS: usize = 4096;

/// The forward warp, sRGB -> cbrt(linear), as a 1D table.
/// Both Plain spaces take a cube root of a positive linear
/// combination of the linearised channels, so their forward
/// maps have unbounded curvature at black; indexing the
/// forward 3D table by per-channel cbrt(linear) instead of
/// sRGB concentrates its nodes near black and makes the
/// interpolated map nearly linear in the warped coordinates.
/// Measured effect at 64^3 (50k random colours, full path):
/// Oklab max error 3.96 -> 1.89 LSB, Lab 2.33 -> 2.08 LSB.
fn warp_table() -> &'static [f32; WARP_STEPS + 1] {
    static TABLE: std::sync::OnceLock<[f32; WARP_STEPS + 1]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        core::array::from_fn(|i| {
            ae_color::cbrt(srgb_to_linear_ref(i as f64 / WARP_STEPS as f64)) as f32
        })
    })
}

/// Warp one sRGB channel into forward-table coordinates.
#[inline(always)]
fn warp_coord(x: f32) -> f32 {
    let t = warp_table();
    let g = (x * WARP_STEPS as f32).clamp(0.0, WARP_STEPS as f32);
    let i = (g as usize).min(WARP_STEPS - 1);
    let f = g - i as f32;
    t[i] + (t[i + 1] - t[i]) * f
}

/// Warp an sRGB colour into forward-table coordinates.
#[inline(always)]
fn warp_fwd(rgb: [f32; 3]) -> [f32; 3] {
    [warp_coord(rgb[0]), warp_coord(rgb[1]), warp_coord(rgb[2])]
}

/// Inverse warp at table-build time: warped coordinate ->
/// sRGB (exact f64: linear = u^3, then the sRGB encode).
fn unwarp_coord(u: f64) -> f64 {
    linear_to_srgb_ref(u * u * u)
}

/// One 3D lookup table over an axis-aligned box, tetrahedral
/// interpolation. `data` is x-fastest: ((z * n) + y) * n + x.
struct Lut3 {
    n: usize,
    min: [f32; 3],
    /// (n - 1) / (max - min) per axis: box -> grid coordinates.
    scale: [f32; 3],
    data: Vec<[f32; 3]>,
}

impl Lut3 {
    /// Build the table by evaluating `f` (an f64 reference
    /// conversion) at every node. Parallel over z slabs.
    fn build(
        n: usize,
        min: [f64; 3],
        max: [f64; 3],
        f: &(dyn Fn([f64; 3]) -> [f64; 3] + Sync),
    ) -> Lut3 {
        let mut data = vec![[0.0f32; 3]; n * n * n];
        let threads = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(8)
            .min(n);
        let slabs_per_thread = n.div_ceil(threads);
        ae_plugin_kit::scoped::scope(|scope| {
            let mut rest = &mut data[..];
            let mut z0 = 0usize;
            while !rest.is_empty() {
                let take = (slabs_per_thread * n * n).min(rest.len());
                let (slab, tail) = rest.split_at_mut(take);
                rest = tail;
                let start = z0;
                z0 += take / (n * n);
                scope.spawn(move || {
                    for (i, cell) in slab.iter_mut().enumerate() {
                        let iz = start + i / (n * n);
                        let iy = (i / n) % n;
                        let ix = i % n;
                        let idx = [ix, iy, iz];
                        let p = core::array::from_fn(|k| {
                            min[k] + (max[k] - min[k]) * idx[k] as f64 / (n - 1) as f64
                        });
                        let v = f(p);
                        *cell = [v[0] as f32, v[1] as f32, v[2] as f32];
                    }
                });
            }
        });
        Lut3 {
            n,
            min: [min[0] as f32, min[1] as f32, min[2] as f32],
            scale: core::array::from_fn(|k| ((n - 1) as f64 / (max[k] - min[k])) as f32),
            data,
        }
    }

    /// Tetrahedral-interpolated read; coordinates clamp to the
    /// box. The interpolation weights are a convex combination,
    /// so the result stays within the nodes' range per channel.
    /// Written on scalar locals (no indexed stack arrays) with
    /// a conditional-swap sorting network, so the four node
    /// addresses are simple register arithmetic; the cost is
    /// then dominated by the four scattered loads themselves.
    #[inline(always)]
    fn lookup(&self, p: [f32; 3]) -> [f32; 3] {
        let n = self.n;
        let nf = (n - 1) as f32;
        let gx = ((p[0] - self.min[0]) * self.scale[0]).clamp(0.0, nf);
        let gy = ((p[1] - self.min[1]) * self.scale[1]).clamp(0.0, nf);
        let gz = ((p[2] - self.min[2]) * self.scale[2]).clamp(0.0, nf);
        let ix = (gx as usize).min(n - 2);
        let iy = (gy as usize).min(n - 2);
        let iz = (gz as usize).min(n - 2);
        let fx = gx - ix as f32;
        let fy = gy - iy as f32;
        let fz = gz - iz as f32;
        // Sort the fractions descending, carrying each axis's
        // node stride along (x: 1, y: n, z: n^2). Ties are safe:
        // with two fractions equal the point lies on the face
        // shared by the two candidate tetrahedra, where both
        // interpolations agree.
        let (mut v0, mut s0) = (fx, 1usize);
        let (mut v1, mut s1) = (fy, n);
        let (mut v2, mut s2) = (fz, n * n);
        if v0 < v1 {
            core::mem::swap(&mut v0, &mut v1);
            core::mem::swap(&mut s0, &mut s1);
        }
        if v1 < v2 {
            core::mem::swap(&mut v1, &mut v2);
            core::mem::swap(&mut s1, &mut s2);
        }
        if v0 < v1 {
            core::mem::swap(&mut v0, &mut v1);
            core::mem::swap(&mut s0, &mut s1);
        }
        let idx = (iz * n + iy) * n + ix;
        let d = &self.data;
        let n0 = d[idx];
        let n1 = d[idx + s0];
        let n2 = d[idx + s0 + s1];
        let n3 = d[idx + 1 + n + n * n];
        let (w0, w1, w2, w3) = (1.0 - v0, v0 - v1, v1 - v2, v2);
        [
            w0 * n0[0] + w1 * n1[0] + w2 * n2[0] + w3 * n3[0],
            w0 * n0[1] + w1 * n1[1] + w2 * n2[1] + w3 * n3[1],
            w0 * n0[2] + w1 * n1[2] + w2 * n2[2] + w3 * n3[2],
        ]
    }
}

/// A space's forward + backward tables.
struct SpaceLuts {
    kind: LutKind,
    /// True when the forward table is indexed by warped
    /// coordinates ([`warp_fwd`]): the Plain spaces.
    warped: bool,
    fwd: Lut3,
    bwd: Lut3,
}

impl SpaceLuts {
    /// Forward lookup at an sRGB colour, applying the axis
    /// warp first when the table is warped.
    #[inline(always)]
    fn fwd_lookup(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.warped {
            self.fwd.lookup(warp_fwd(rgb))
        } else {
            self.fwd.lookup(rgb)
        }
    }
}

/// The component box the backward table spans, per space: it
/// must contain every *inverted* component an in-gamut pixel
/// can produce. For Lab/Oklab the a/b ranges are the measured
/// sRGB-gamut extremes (65^3 grid: Lab a [-86.2, 98.2],
/// b [-107.9, 94.5]; Oklab a [-0.234, 0.276], b [-0.312,
/// 0.199]) symmetrized with ~4 % headroom, since the inversion
/// negates them; L stays in [0, 1] under its inversion.
fn backward_box(space: Space, kind: LutKind) -> ([f64; 3], [f64; 3]) {
    match (space, kind) {
        (Space::Lab, _) => ([0.0, -104.0, -112.0], [1.0, 104.0, 112.0]),
        (Space::Oklab, _) => ([0.0, -0.29, -0.325], [1.0, 0.29, 0.325]),
        (_, LutKind::HueVec) => ([-1.0, -1.0, 0.0], [1.0, 1.0, 1.0]),
        (_, LutKind::Plain) => ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
    }
}

/// Build both tables of a space at `n` nodes per axis.
fn build_space_luts(space: Space, kind: LutKind, n: usize) -> SpaceLuts {
    let warped = kind == LutKind::Plain;
    let fwd = Lut3::build(n, [0.0; 3], [1.0; 3], &|p| {
        // For warped tables the node coordinate is in warped
        // space; map it back to sRGB before converting.
        let rgb = if warped {
            [unwarp_coord(p[0]), unwarp_coord(p[1]), unwarp_coord(p[2])]
        } else {
            p
        };
        let c = rgb_to_space_ref(space, rgb);
        match kind {
            LutKind::Plain => c,
            LutKind::HueVec => {
                let ang = 2.0 * core::f64::consts::PI * c[0];
                [c[1] * ang.cos(), c[1] * ang.sin(), c[2]]
            }
        }
    });
    let (bmin, bmax) = backward_box(space, kind);
    let bwd = Lut3::build(n, bmin, bmax, &|p| {
        let c = match kind {
            LutKind::Plain => p,
            LutKind::HueVec => {
                let s = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let h = if s > 0.0 {
                    (p[1].atan2(p[0]) / (2.0 * core::f64::consts::PI)).rem_euclid(1.0)
                } else {
                    0.0
                };
                [h, s, p[2]]
            }
        };
        match kind {
            // Plain tables store LINEAR RGB: the clamp/gamma
            // kink of the sRGB-encoded map is what made the
            // backward interpolation error explode (measured
            // 25-33 LSB at 48^3); the linear map (cubes +
            // matrix) is smooth, and the exact gamma is
            // applied after the lookup instead.
            LutKind::Plain => match space {
                Space::Lab => lab_to_linear_ref(c[0], c[1], c[2]),
                _ => oklab_to_linear_ref(c[0], c[1], c[2]),
            },
            LutKind::HueVec => space_to_rgb_ref(space, c),
        }
    });
    SpaceLuts {
        kind,
        warped,
        fwd,
        bwd,
    }
}

/// The production tables of a LUT space, built once per space
/// per process.
fn space_luts(space: Space) -> &'static SpaceLuts {
    static HSV: std::sync::OnceLock<SpaceLuts> = std::sync::OnceLock::new();
    static HSL: std::sync::OnceLock<SpaceLuts> = std::sync::OnceLock::new();
    static LAB: std::sync::OnceLock<SpaceLuts> = std::sync::OnceLock::new();
    static OKLAB: std::sync::OnceLock<SpaceLuts> = std::sync::OnceLock::new();
    let cell = match space {
        Space::Hsv => &HSV,
        Space::Hsl => &HSL,
        Space::Lab => &LAB,
        _ => &OKLAB,
    };
    cell.get_or_init(|| build_space_luts(space, space.lut_kind().unwrap(), LUT_N))
}

/// Invert inside the hue-vector embedding: decode the
/// direction and magnitude, apply the exact component
/// inversions (hue rotation = direction negation, saturation
/// inversion = rescale along the direction), re-encode.
#[inline(always)]
fn invert_huevec(c: [f32; 3], invert: [bool; 3]) -> [f32; 3] {
    let s = (c[0] * c[0] + c[1] * c[1]).sqrt();
    let (mut dx, mut dy) = if s > 1e-12 {
        (c[0] / s, c[1] / s)
    } else {
        (1.0, 0.0)
    };
    if invert[0] {
        dx = -dx;
        dy = -dy;
    }
    let s = if invert[1] { 1.0 - s } else { s };
    let t = if invert[2] { 1.0 - c[2] } else { c[2] };
    [dx * s, dy * s, t]
}

/// The whole effect on one in-gamut pixel via the LUTs:
/// forward lookup, exact inversion, backward lookup, Mix
/// blend — the same composition as [`apply_fast`].
#[inline(always)]
fn apply_lut(
    luts: &SpaceLuts,
    tables: &GammaTables,
    settings: &Settings,
    rgb: [f32; 3],
) -> [f32; 3] {
    let c = luts.fwd_lookup(rgb);
    let inv = match luts.kind {
        LutKind::Plain => invert_components(
            settings.space,
            c,
            settings.invert,
            settings.amount,
            1.0f32,
            0.5f32,
        ),
        LutKind::HueVec => invert_huevec(c, settings.invert),
    };
    let lin = luts.bwd.lookup(inv);
    // Plain backward tables store linear RGB; the exact
    // (LUT-accelerated) gamma finishes the conversion. HueVec
    // tables store sRGB directly.
    let back = match luts.kind {
        LutKind::Plain => [
            linear_to_srgb_fast(&tables.to_srgb, lin[0]),
            linear_to_srgb_fast(&tables.to_srgb, lin[1]),
            linear_to_srgb_fast(&tables.to_srgb, lin[2]),
        ],
        LutKind::HueVec => lin,
    };
    let m = settings.mix;
    [
        rgb[0] + (back[0] - rgb[0]) * m,
        rgb[1] + (back[1] - rgb[1]) * m,
        rgb[2] + (back[2] - rgb[2]) * m,
    ]
}

/// True when every channel is in [0, 1] (the LUT domain).
/// Non-finite values fail the comparisons, as required: they
/// belong to the exact path (the renderer sanitizes first, so
/// in practice this sees only finite values).
#[inline(always)]
fn in_gamut(rgb: [f32; 3]) -> bool {
    (0.0..=1.0).contains(&rgb[0]) && (0.0..=1.0).contains(&rgb[1]) && (0.0..=1.0).contains(&rgb[2])
}

/// What the renderer computes for one pixel (settings already
/// sanitized): the exact fast path. Exposed for the preview's error
/// sweep and the tests.
#[allow(dead_code)]
pub fn render_pixel(settings: &Settings, rgb: [f32; 3]) -> [f32; 3] {
    if settings.is_identity() {
        return rgb;
    }
    apply_fast_any(settings, gamma_tables(), rgb)
}

/// One pixel through the LUT path unconditionally (when the
/// space has LUTs and the pixel is in gamut; the exact path
/// otherwise), for the preview's `--lut-error` report.
#[allow(dead_code)]
pub fn render_pixel_lut(settings: &Settings, rgb: [f32; 3]) -> [f32; 3] {
    if settings.is_identity() {
        return rgb;
    }
    if settings.space.lut_kind().is_some() && in_gamut(rgb) {
        return apply_lut(space_luts(settings.space), gamma_tables(), settings, rgb);
    }
    apply_fast_any(settings, gamma_tables(), rgb)
}

/// Error of the LUT path against the f64 reference over
/// deterministic pseudo-random in-gamut colours and a
/// structured grid, in 8-bit LSB (1.0 = 1/255). `n` is the
/// LUT size to evaluate; the production path uses [`LUT_N`].
/// Returns (max, mean) over all channels and samples, taking
/// the worst over three inversion masks at Mix 1 (smaller Mix
/// only shrinks the error, which is linear in the inverted
/// colour's deviation).
#[allow(dead_code)]
pub fn lut_error(space: Space, kind: LutKind, n: usize, random_samples: usize) -> (f64, f64) {
    let luts = build_space_luts(space, kind, n);
    let mut worst = 0.0f64;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    let masks: [[bool; 3]; 3] = [
        [true, true, true],
        [true, false, false],
        [false, true, true],
    ];
    let mut check = |settings: &Settings, rgb: [f32; 3]| {
        let got = apply_lut(&luts, gamma_tables(), settings, rgb);
        let want = apply_reference(settings, [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64]);
        for k in 0..3 {
            let d = (got[k] as f64 - want[k]).abs() * 255.0;
            worst = worst.max(d);
            sum += d;
            count += 1;
        }
    };
    let mut rng = Rng::new(0x85_1234);
    for mask in masks {
        let settings = Settings {
            space,
            invert: mask,
            amount: [1.0; 3],
            mix: 1.0,
        };
        for _ in 0..random_samples {
            check(
                &settings,
                [rng.next(0.0, 1.0), rng.next(0.0, 1.0), rng.next(0.0, 1.0)],
            );
        }
        // Structured grid, 17^3 (includes the cube corners,
        // the gray axis and the hue seam planes).
        let g = 17usize;
        for i in 0..g {
            for j in 0..g {
                for k in 0..g {
                    check(
                        &settings,
                        [
                            i as f32 / (g - 1) as f32,
                            j as f32 / (g - 1) as f32,
                            k as f32 / (g - 1) as f32,
                        ],
                    );
                }
            }
        }
    }
    (worst, sum / count.max(1) as f64)
}

/// Deterministic pseudo-random values in [lo, hi) (the LCG
/// the test suite uses, shared with the error sweep).
#[allow(dead_code)]
struct Rng(u32);

#[allow(dead_code)]
impl Rng {
    fn new(seed: u32) -> Self {
        Rng(seed)
    }
    fn next(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        lo + ((self.0 >> 8) as f32 / (1 << 24) as f32) * (hi - lo)
    }
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, workers)
}

/// `region` of the result. The effect is pixel-independent, so
/// this is the same pixels as [`render`], cropped.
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
    let identity = s.is_identity();
    let tables = gamma_tables();
    // SAFETY: both branches write every pixel of every row.
    let out = unsafe {
        new_rows(w * h, w, BLOCK, workers, |y0, rows| {
            let src = &input.pixels[y0 * w..][..rows.len()];
            if identity {
                // Mathematically the identity (no inversion, or Mix 0):
                // copy the finite-sanitized input verbatim, so the
                // output is exactly the input for every finite pixel.
                for (o, p) in rows.iter_mut().zip(src) {
                    *o = p.map(finite_or_zero);
                }
                return;
            }
            match s.space {
                Space::Rgb => row_f32::<1>(&s, tables, src, rows),
                Space::Hsv => row_f32::<2>(&s, tables, src, rows),
                Space::Hsl => row_f32::<3>(&s, tables, src, rows),
                Space::Yiq => row_f32::<4>(&s, tables, src, rows),
                Space::Lab => row_f32::<5>(&s, tables, src, rows),
                Space::Oklab => row_f32::<6>(&s, tables, src, rows),
            }
        })
    };
    Image::new(w, h, out)
}

/// Rows a thread takes at a time.
const BLOCK: usize = 16;

/// A premultiplied BGRA8 frame straight to the result: the bytes of decoding
/// it, [`render`] and encoding that, without the two f32 images. Strides are
/// in bytes; the last row may end after its pixels.
#[allow(dead_code)] // the After Effects plug-in has f32 images only
pub fn render_bgra8(
    settings: Settings,
    (input, in_stride): (&[u8], usize),
    (out, out_stride): (&mut [u8], usize),
    w: usize,
) {
    let s = settings.sanitized();
    let identity = s.is_identity();
    let tables = gamma_tables();
    let h = out.len().div_ceil(out_stride);
    // An eighth of the usual minimum: threads of the pool start fast.
    let workers = workers_for(w * h * 8, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    par_rows(out, out_stride, BLOCK, workers, |y0, rows| {
        for (y, row) in (y0..).zip(rows.chunks_mut(out_stride)) {
            let src = &input[y * in_stride..][..w * 4];
            let dst = &mut row[..w * 4];
            if identity {
                same_bgra8(src, dst);
                continue;
            }
            match s.space {
                Space::Rgb => row_bgra8::<1>(&s, tables, src, dst),
                Space::Hsv => row_bgra8::<2>(&s, tables, src, dst),
                Space::Hsl => row_bgra8::<3>(&s, tables, src, dst),
                Space::Yiq => row_bgra8::<4>(&s, tables, src, dst),
                Space::Lab => row_bgra8::<5>(&s, tables, src, dst),
                Space::Oklab => row_bgra8::<6>(&s, tables, src, dst),
            }
        }
    });
}

/// Decoding and encoding BGRA8 keeps every pixel, except that transparent
/// ones become 0.
fn same_bgra8(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        let px = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        d.copy_from_slice(&(if px >> 24 == 0 { 0 } else { px }).to_le_bytes());
    }
}

/// [`apply_fast`] of premultiplied BGRA8 pixels.
fn row_bgra8<const SPACE: u8>(s: &Settings, tables: &GammaTables, src: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::row_bgra8::<SPACE>(s, tables, src, dst) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let pixels = src.chunks_exact(4).zip(dst.chunks_exact_mut(4));
    for (px, d) in pixels.skip(done) {
        let [r, g, b, a] = from_bgra8([px[0], px[1], px[2], px[3]]);
        let [r, g, b] = apply_fast::<SPACE>(s, tables, [r, g, b]);
        d.copy_from_slice(&to_bgra8([r, g, b, a]));
    }
}

/// [`apply_fast`] of straight pixels, which are made finite first.
fn row_f32<const SPACE: u8>(
    s: &Settings,
    tables: &GammaTables,
    src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
) {
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::row_f32::<SPACE>(s, tables, src, dst) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    row_scalar::<SPACE>(s, tables, &src[done..], &mut dst[done..]);
}

fn row_scalar<const SPACE: u8>(
    s: &Settings,
    tables: &GammaTables,
    src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
) {
    for (cell, p) in dst.iter_mut().zip(src) {
        let [r, g, b, a] = p.map(finite_or_zero);
        let [r, g, b] = apply_fast::<SPACE>(s, tables, [r, g, b]);
        *cell = [r, g, b, a];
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

    /// Deterministic pseudo-random values in [lo, hi).
    struct Rng(u32);
    impl Rng {
        fn next(&mut self, lo: f32, hi: f32) -> f32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            lo + ((self.0 >> 8) as f32 / (1 << 24) as f32) * (hi - lo)
        }
    }

    #[test]
    fn defaults_are_the_registered_ones() {
        let d = Settings::default();
        assert_eq!(d.space, Space::Rgb);
        assert_eq!(d.invert, [true, true, true]);
        assert_eq!(d.mix, 1.0);
        assert_eq!(
            Space::LABELS,
            ["RGB", "HSV", "HSL", "YIQ", "CIELAB", "Oklab"]
        );
        assert_eq!(Space::from_popup(1), Space::Rgb);
        assert_eq!(Space::from_popup(5), Space::Lab);
        assert_eq!(Space::from_popup(6), Space::Oklab);
        assert_eq!(Space::from_popup(0), Space::DEFAULT);
        assert_eq!(Space::from_popup(99), Space::DEFAULT);
    }

    #[test]
    fn reference_roundtrip_is_identity_per_space() {
        // The f64 reference must undo itself. Tolerance is
        // 1e-5, not machine precision: the Oklab forward and
        // inverse matrices are independent 10-digit constants
        // (as in the prototype), so they are not exact inverses
        // of each other below ~1e-6.
        let colors: [[f64; 3]; 8] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.25, 0.5, 0.75],
            [0.83, 0.12, 0.44],
        ];
        for space in Space::ALL {
            for c in colors {
                let rt = space_to_rgb_ref(space, rgb_to_space_ref(space, c));
                for k in 0..3 {
                    assert!((rt[k] - c[k]).abs() < 1e-5, "{space:?} {c:?} -> {rt:?}");
                }
            }
        }
    }

    #[test]
    fn no_inversion_is_exact_identity_in_render() {
        // With every checkbox off (any space, Mix 100) and with
        // Mix 0 (any checkboxes), the render must equal the
        // input bit-for-bit.
        let img = image(31, 17, |x, y| {
            [
                ((x * 7 + y * 3) % 13) as f32 / 12.0,
                x as f32 / 30.0,
                y as f32 / 16.0,
                ((x + y) % 5) as f32 * 0.25,
            ]
        });
        for space in Space::ALL {
            let out = render(
                Settings {
                    space,
                    invert: [false, false, false],
                    amount: [1.0; 3],
                    mix: 1.0,
                },
                &img,
            );
            assert_eq!(out.pixels, img.pixels, "{space:?} no-invert");
            let out = render(
                Settings {
                    space,
                    invert: [true, true, true],
                    amount: [1.0; 3],
                    mix: 0.0,
                },
                &img,
            );
            assert_eq!(out.pixels, img.pixels, "{space:?} mix 0");
        }
    }

    #[test]
    fn inversion_spot_values() {
        let px = |settings: Settings, rgb: [f32; 3]| {
            render(
                settings,
                &Image::new(1, 1, vec![[rgb[0], rgb[1], rgb[2], 1.0]]),
            )
            .pixels[0]
        };
        let all = [true, true, true];
        // RGB: white -> black, red -> cyan; alpha untouched.
        let out = px(
            Settings {
                space: Space::Rgb,
                invert: all,
                amount: [1.0; 3],
                mix: 1.0,
            },
            [1.0, 1.0, 1.0],
        );
        assert_eq!(out, [0.0, 0.0, 0.0, 1.0]);
        let out = px(
            Settings {
                space: Space::Rgb,
                invert: all,
                amount: [1.0; 3],
                mix: 1.0,
            },
            [1.0, 0.0, 0.0],
        );
        assert_eq!(out, [0.0, 1.0, 1.0, 1.0]);
        // RGB, only channel 1 inverted: red -> black.
        let out = px(
            Settings {
                space: Space::Rgb,
                invert: [true, false, false],
                amount: [1.0; 3],
                mix: 1.0,
            },
            [1.0, 0.0, 0.0],
        );
        assert_eq!(out, [0.0, 0.0, 0.0, 1.0]);
        // HSV hue rotation only: pure red (H=0) -> cyan (H=1/2).
        let out = px(
            Settings {
                space: Space::Hsv,
                invert: [true, false, false],
                amount: [1.0; 3],
                mix: 1.0,
            },
            [1.0, 0.0, 0.0],
        );
        for k in 0..3 {
            assert!((out[k] - [0.0, 1.0, 1.0][k]).abs() < 1e-6, "{out:?}");
        }
        // HSV V inversion only: white -> black.
        let out = px(
            Settings {
                space: Space::Hsv,
                invert: [false, false, true],
                amount: [1.0; 3],
                mix: 1.0,
            },
            [1.0, 1.0, 1.0],
        );
        assert_eq!(out, [0.0, 0.0, 0.0, 1.0]);
        // YIQ Y inversion only: white (Y=1, I=Q=0) -> black.
        let out = px(
            Settings {
                space: Space::Yiq,
                invert: [true, false, false],
                amount: [1.0; 3],
                mix: 1.0,
            },
            [1.0, 1.0, 1.0],
        );
        for k in 0..3 {
            assert!(out[k].abs() < 1e-6, "{out:?}");
        }
        // Lab L inversion of 50 % gray: L* ~= 0.5339 -> 0.4661,
        // still a gray, darker than the source. The expected
        // value comes from the f64 reference. Lab renders via
        // the LUT path, so agreement is the LUT error budget
        // (2.55 LSB = 0.01), not bit-exactness; the dedicated
        // budget test below sweeps it properly.
        let gray = [0.5f32; 3];
        let settings = Settings {
            space: Space::Lab,
            invert: [true, false, false],
            amount: [1.0; 3],
            mix: 1.0,
        };
        let expected = apply_reference(&settings, [0.5, 0.5, 0.5]);
        let out = px(settings, gray);
        for k in 0..3 {
            assert!(
                (out[k] as f64 - expected[k]).abs() < 0.01,
                "channel {k}: {out:?} vs {expected:?}"
            );
            assert!(out[k] < 0.5 && out[k] > 0.3, "{out:?}");
        }
        assert!((out[0] - out[1]).abs() < 0.01 && (out[1] - out[2]).abs() < 0.01);
        // Oklab L inversion of white (L=1 -> 0) -> black.
        let out = px(
            Settings {
                space: Space::Oklab,
                invert: [true, false, false],
                amount: [1.0; 3],
                mix: 1.0,
            },
            [1.0, 1.0, 1.0],
        );
        for k in 0..3 {
            assert!(out[k].abs() < 1e-4, "{out:?}");
        }
        // Mix 50 in RGB is the exact midpoint: red -> (0.5, 0.5, 0.5).
        let out = px(
            Settings {
                space: Space::Rgb,
                invert: all,
                amount: [1.0; 3],
                mix: 0.5,
            },
            [1.0, 0.0, 0.0],
        );
        assert_eq!(out, [0.5, 0.5, 0.5, 1.0]);
        // Alpha passes through even at partial alpha.
        let out = render(
            Settings {
                space: Space::Lab,
                invert: all,
                amount: [1.0; 3],
                mix: 1.0,
            },
            &Image::new(1, 1, vec![[0.2, 0.4, 0.6, 0.25]]),
        );
        assert_eq!(out.pixels[0][3], 0.25);
    }

    #[test]
    fn cbrt_f32_matches_f64_reference() {
        let mut rng = Rng(0x2545_0001);
        for _ in 0..20000 {
            let t = rng.next(1e-4, 8.0);
            let got = cbrt_f32(t) as f64;
            let want = ae_color::cbrt(t as f64);
            assert!(
                (got - want).abs() / want < 1e-5,
                "cbrt({t}) = {got}, want {want}"
            );
            let got = cbrt_f32(-t) as f64;
            assert!((got + want).abs() / want < 1e-5, "cbrt(-{t}) = {got}");
        }
        assert_eq!(cbrt_f32(0.0), 0.0);
        assert!((cbrt_f32(1.0) - 1.0).abs() < 1e-6);
        assert!((cbrt_f32(27.0) - 3.0).abs() < 1e-5);
    }

    #[test]
    fn fast_path_agrees_with_f64_reference() {
        // Random pixels (in-gamut, HDR and negative), every
        // space, several inversion masks and Mix values: the
        // f32 fast path must stay within 1e-4 per channel of
        // the f64 reference after the full round trip.
        let mut rng = Rng(0x85_0001);
        let tables = gamma_tables();
        let masks: [[bool; 3]; 5] = [
            [true, true, true],
            [true, false, false],
            [false, true, false],
            [false, false, true],
            [false, true, true],
        ];
        for space in Space::ALL {
            for mask in masks {
                for mix in [1.0f32, 0.5, 0.25] {
                    let settings = Settings {
                        space,
                        invert: mask,
                        amount: [1.0; 3],
                        mix,
                    };
                    for _ in 0..3000 {
                        let rgb = [
                            rng.next(-0.2, 1.4),
                            rng.next(-0.2, 1.4),
                            rng.next(-0.2, 1.4),
                        ];
                        // Skip the pixels where the prototype's
                        // own formula is singular: HSV/HSL
                        // saturation divides by max(denominator,
                        // 1e-12), and when that guard engages
                        // (all-negative colours, HDR lightness
                        // outside 0..1) the saturation is ~1e11
                        // and the output is representation noise
                        // in any finite precision — the f64 and
                        // f32 paths produce different garbage.
                        // Those pixels are covered by the
                        // stays-finite test instead.
                        let components =
                            rgb_to_space_ref(space, [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64]);
                        if components.iter().any(|c| c.abs() > 100.0) {
                            continue;
                        }
                        let fast = apply_fast_any(&settings, tables, rgb);
                        let want = apply_reference(
                            &settings,
                            [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64],
                        );
                        for k in 0..3 {
                            let diff = (fast[k] as f64 - want[k]).abs();
                            assert!(
                                diff < 1e-4,
                                "{space:?} {mask:?} mix {mix} rgb {rgb:?}: \
                                 fast {} vs ref {}",
                                fast[k],
                                want[k]
                            );
                        }
                    }
                }
            }
        }
    }

    /// Every pixel of rows of any length equals the scalar path, also for
    /// values outside the tables and huge or non-finite ones.
    #[test]
    fn lanes_equal_the_scalar_path() {
        let mut rng = Rng(7);
        let odd = [0.0, -0.0, 1.0, 4.0, 4.1, 300.0, 2.0e4, 3.0e38, f32::NAN];
        let src: Vec<[f32; 4]> = (0..4001usize)
            .map(|i| {
                std::array::from_fn(|c| match i % 5 {
                    0 => odd[(i / 5 + c * 4) % odd.len()],
                    1 => (i % 256) as f32 / 255.0,
                    2 => rng.next(-1.0, 6.0),
                    _ => rng.next(0.0, 1.0),
                })
            })
            .collect();
        // Every colour byte with every alpha, also the impossible ones.
        let bytes: Vec<u8> = (0..65536usize + 3)
            .flat_map(|i| [i as u8, (i * 7) as u8, (i / 3) as u8, (i >> 8) as u8])
            .collect();
        let tables = gamma_tables();
        for space in Space::ALL {
            for (invert, amount, mix) in [
                ([true; 3], [1.0; 3], 1.0),
                ([true, false, true], [0.4, 1.0, 0.7], 0.6),
            ] {
                let s = Settings {
                    space,
                    invert,
                    amount,
                    mix,
                };
                let img = Image::new(4001, 1, src.clone());
                for (o, p) in render(s, &img).pixels.iter().zip(&src) {
                    let [r, g, b, a] = p.map(finite_or_zero);
                    let [r, g, b] = apply_fast_any(&s, tables, [r, g, b]);
                    let bits = |p: [f32; 4]| p.map(|v| if v.is_nan() { 0 } else { v.to_bits() });
                    assert_eq!(bits(*o), bits([r, g, b, a]), "{space:?} {p:?}");
                }
                let mut out = vec![0; bytes.len()];
                let stride = bytes.len();
                render_bgra8(s, (&bytes, stride), (&mut out, stride), stride / 4);
                for (o, p) in out.chunks_exact(4).zip(bytes.chunks_exact(4)) {
                    let [r, g, b, a] = from_bgra8([p[0], p[1], p[2], p[3]]);
                    let [r, g, b] = apply_fast_any(&s, tables, [r, g, b]);
                    assert_eq!(o, to_bgra8([r, g, b, a]), "{space:?} {p:?}");
                }
            }
        }
        // The identity: the bytes of decoding and encoding.
        let mut out = vec![0; bytes.len()];
        let s = Settings {
            mix: 0.0,
            ..Settings::default()
        };
        render_bgra8(
            s,
            (&bytes, bytes.len()),
            (&mut out, bytes.len()),
            bytes.len() / 4,
        );
        for (o, p) in out.chunks_exact(4).zip(bytes.chunks_exact(4)) {
            assert_eq!(o, to_bgra8(from_bgra8([p[0], p[1], p[2], p[3]])));
        }
    }

    #[test]
    fn worker_invariance_and_region_crop() {
        let img = image(41, 23, |x, y| {
            [
                ((x * 5 + y * 11) % 17) as f32 / 16.0,
                ((x + y * 2) % 9) as f32 / 8.0,
                ((x * 3 + y) % 7) as f32 / 6.0,
                ((x + y) % 4) as f32 / 3.0,
            ]
        });
        let s = Settings {
            space: Space::Lab,
            invert: [true, true, false],
            amount: [1.0; 3],
            mix: 0.8,
        };
        let one = render_with_workers(s, &img, 1);
        let many = render_with_workers(s, &img, 8);
        assert_eq!(one, many);
        let region = Region {
            x: 5,
            y: 3,
            width: 20,
            height: 12,
        };
        let cropped = render_region(s, &img, region);
        assert_eq!(cropped, one.crop(region));
    }

    #[test]
    fn nonfinite_and_hdr_inputs_stay_finite() {
        let img = image(6, 1, |x, _| match x {
            0 => [f32::NAN, 0.5, 0.5, 1.0],
            1 => [f32::INFINITY, 0.0, 0.0, 1.0],
            2 => [2.0, 2.0, 2.0, 1.0],
            // HDR with lightness > 1 and all-negative colour:
            // the HSV/HSL saturation guard (max(denominator,
            // 1e-12)) engages; the outputs are huge but must
            // stay finite.
            3 => [1.29, 1.02, 1.15, 1.0],
            4 => [-0.17, -0.11, -0.14, 1.0],
            _ => [0.1, 0.1, 0.1, f32::NAN],
        });
        for space in Space::ALL {
            for mask in [[true; 3], [true, false, true]] {
                let out = render(
                    Settings {
                        space,
                        invert: mask,
                        amount: [1.0; 3],
                        mix: 1.0,
                    },
                    &img,
                );
                for p in &out.pixels {
                    assert!(p.iter().all(|v| v.is_finite()), "{space:?}: {p:?}");
                }
                // NaN alpha counts as 0 and passes through.
                assert_eq!(out.pixels[5][3], 0.0);
            }
        }
    }

    #[test]
    fn lut_path_within_error_budget() {
        // The shipped LUT configuration (warped 64^3 tables,
        // linear-RGB backward) must stay within the project
        // error budget against the f64 reference: max
        // per-channel |Δ| <= 2.55 LSB (8-bit scale) over
        // pseudo-random colours and a structured grid, worst
        // over three inversion masks at Mix 1. Measured at
        // introduction: Lab max 2.08 / mean 0.025 LSB, Oklab
        // max 1.89 / mean 0.031 LSB (50k samples; the preview's
        // `--lut-error` mode runs the full 1M-sample + test
        // image sweep). Sample count here is smaller so the
        // suite stays fast; the assertion is the budget.
        for space in [Space::Lab, Space::Oklab] {
            let (max, mean) = lut_error(space, LutKind::Plain, LUT_N, 20_000);
            assert!(
                max <= 2.55,
                "{space:?} LUT max error {max:.2} LSB exceeds the 2.55 LSB budget"
            );
            assert!(mean < 0.5, "{space:?} LUT mean error {mean:.3} LSB");
        }
    }

    #[test]
    fn amounts_go_part_of_the_way_in_every_space() {
        let rgb = [0.8f64, 0.3, 0.45];
        for space in Space::ALL {
            for k in 0..3 {
                let one = |a: f32| Settings {
                    space,
                    invert: std::array::from_fn(|c| c == k),
                    amount: [a; 3],
                    mix: 1.0,
                };
                let near = |a: [f64; 3], b: [f64; 3]| (0..3).all(|c| (a[c] - b[c]).abs() < 2e-3);
                assert!(near(apply_reference(&one(0.0), rgb), rgb), "{space:?} {k}");
                // Halfway inside the space, except where RGB clips.
                let half = apply_reference(&one(0.5), rgb);
                let c = rgb_to_space_ref(space, rgb);
                let to = invert_components(space, c, one(1.0).invert, [1.0; 3], 1.0, 0.5);
                let mut mid: [f64; 3] = std::array::from_fn(|i| (c[i] + to[i]) / 2.0);
                if k == 0 && matches!(space, Space::Hsv | Space::Hsl) {
                    mid[0] = (c[0] + 0.25) % 1.0;
                }
                assert!(near(half, space_to_rgb_ref(space, mid)), "{space:?} {k}");
                let fast =
                    apply_fast_any(&one(0.5).sanitized(), gamma_tables(), rgb.map(|v| v as f32));
                assert!(near(half, fast.map(f64::from)), "{space:?} {k}");
            }
        }
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            mix: 7.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.mix, 1.0);
        let s = Settings {
            mix: f32::NAN,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.mix, 1.0);
        let s = Settings {
            mix: -1.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.mix, 0.0);
    }
}
