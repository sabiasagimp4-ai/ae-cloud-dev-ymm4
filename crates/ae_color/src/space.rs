//! Colour spaces as an enum: convert a pixel between any two of them, and
//! change its saturation in any of them.
//!
//! Every space is reached from RGB as it is stored in the image (`rgb`,
//! encoded with a [`Transfer`]):
//!
//! - video and hue spaces (YIQ, YUV, YCbCr, HSV, HSL, ...) are defined on the
//!   encoded R'G'B' values, so they use `rgb` directly;
//! - CIE and perceptual spaces (XYZ, Lab, Luv, Oklab, ICtCp, Jzazbz, ...)
//!   need linear light: `rgb` is decoded with the transfer first.
//!
//! RGB primaries are sRGB / BT.709 with a D65 white. Hue angles are degrees
//! in [0, 360); HSV / HSL / HSI / HWB saturation, whiteness and blackness are
//! 0..1 for in-gamut colours. CIELAB and CIELUV use the usual units (L 0..100);
//! ICtCp and Jzazbz put RGB 1.0 at 203 cd/m² (BT.2408 reference white).

// `!(x > y)` is deliberate (NaN goes to the safe branch); channel loops
// index several arrays at once.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

use crate::matrix::{inverse, luma_chroma, mul, product, scaled, Mat3};
use crate::transfer::{pq_decode, pq_decode_with, pq_encode, pq_encode_with, Transfer};
use crate::{RGB_TO_XYZ, WHITE};
use ae_detmath::{atan2, sin_cos_precise as sin_cos, to_radians};

/// A colour space. See the module documentation for the conventions.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Space {
    /// R'G'B' as stored.
    Rgb,
    /// Linear-light RGB.
    LinearRgb,
    /// 1 - R'G'B'.
    Cmy,
    /// NTSC (FCC 1953) YIQ.
    Yiq,
    /// Analog BT.601 YUV (U 0..±0.436, V 0..±0.615).
    Yuv,
    /// SECAM YDbDr (Db, Dr 0..±1.333).
    YDbDr,
    /// BT.601 YCbCr, full range, chroma centred on 0 (±0.5).
    YCbCr601,
    /// BT.709 YCbCr, full range, chroma centred on 0 (±0.5).
    YCbCr709,
    /// BT.2020 (non-constant luminance) YCbCr, full range, chroma centred on 0.
    YCbCr2020,
    /// YCoCg (Co, Cg 0..±0.5).
    YCoCg,
    /// Hue (degrees), saturation, value.
    Hsv,
    /// Hue (degrees), saturation, lightness.
    Hsl,
    /// Hue (degrees, geometric), saturation, intensity (mean of R'G'B').
    Hsi,
    /// Hue (degrees), whiteness, blackness.
    Hwb,
    /// CIE 1931 XYZ (D65, Y = 1 for RGB white).
    Xyz,
    /// CIE xy chromaticity and luminance Y.
    XyY,
    /// CIE 1976 L*a*b* (D65).
    Lab,
    /// CIELAB as lightness, chroma and hue (degrees).
    LchAb,
    /// CIE 1976 L*u*v* (D65).
    Luv,
    /// CIELUV as lightness, chroma and hue (degrees).
    LchUv,
    /// Oklab (Björn Ottosson, 2020).
    Oklab,
    /// Oklab as lightness, chroma and hue (degrees).
    Oklch,
    /// Cone responses, Hunt-Pointer-Estevez normalized to D65.
    Lms,
    /// BT.2100 ICtCp with PQ.
    ICtCp,
    /// Jzazbz (Safdar et al., 2017).
    Jzazbz,
}

// ---------------------------------------------------------------- matrices

pub(crate) const YIQ: Mat3 = [
    [0.299, 0.587, 0.114],
    [0.5959, -0.2746, -0.3213],
    [0.2115, -0.5227, 0.3112],
];
pub(crate) const YUV: Mat3 = luma_chroma(0.299, 0.114, 0.436, 0.615);
pub(crate) const YDBDR: Mat3 = luma_chroma(0.299, 0.114, 1.333, -1.333);
pub(crate) const YCBCR601: Mat3 = luma_chroma(0.299, 0.114, 0.5, 0.5);
pub(crate) const YCBCR709: Mat3 = luma_chroma(0.2126, 0.0722, 0.5, 0.5);
pub(crate) const YCBCR2020: Mat3 = luma_chroma(0.2627, 0.0593, 0.5, 0.5);
pub(crate) const YCOCG: Mat3 = [[0.25, 0.5, 0.25], [0.5, 0.0, -0.5], [-0.25, 0.5, -0.25]];

/// Hunt-Pointer-Estevez, normalized to D65 (XYZ to LMS).
pub(crate) const LMS_HPE: Mat3 = [
    [0.400_24, 0.707_6, -0.080_81],
    [-0.226_3, 1.165_32, 0.045_7],
    [0.0, 0.0, 0.918_22],
];
/// Oklab: linear sRGB to LMS, and cube-rooted LMS to Lab.
pub(crate) const OK_M1: Mat3 = [
    [0.412_221_470_8, 0.536_332_536_3, 0.051_445_992_9],
    [0.211_903_498_2, 0.680_699_545_1, 0.107_396_956_6],
    [0.088_302_461_9, 0.281_718_837_6, 0.629_978_700_5],
];
pub(crate) const OK_M2: Mat3 = [
    [0.210_454_255_3, 0.793_617_785_0, -0.004_072_046_8],
    [1.977_998_495_1, -2.428_592_205_0, 0.450_593_709_9],
    [0.025_904_037_1, 0.782_771_766_2, -0.808_675_766_0],
];
/// BT.709 primaries to BT.2020 primaries (both D65).
const BT709_TO_2020: Mat3 = [
    [
        0.627_403_895_934_699,
        0.329_283_038_377_884,
        0.043_313_065_687_417,
    ],
    [
        0.069_097_289_358_232,
        0.919_540_395_075_458,
        0.011_362_315_566_309,
    ],
    [
        0.016_391_438_875_150,
        0.088_013_307_877_226,
        0.895_595_253_247_624,
    ],
];
pub(crate) const ICTCP_LMS: Mat3 = product(
    &scaled(
        &[
            [1688.0, 2146.0, 262.0],
            [683.0, 2951.0, 462.0],
            [99.0, 309.0, 3688.0],
        ],
        1.0 / 4096.0,
    ),
    &BT709_TO_2020,
);
pub(crate) const ICTCP: Mat3 = scaled(
    &[
        [2048.0, 2048.0, 0.0],
        [6610.0, -13613.0, 7003.0],
        [17933.0, -17390.0, -543.0],
    ],
    1.0 / 4096.0,
);
pub(crate) const JZ_M1: Mat3 = [
    [0.414_789_72, 0.579_999, 0.014_648],
    [-0.201_51, 1.120_649, 0.053_100_8],
    [-0.016_600_8, 0.264_8, 0.668_479_9],
];
pub(crate) const JZ_M2: Mat3 = [
    [0.5, 0.5, 0.0],
    [3.524, -4.066_708, 0.542_708],
    [0.199_076, 1.096_799, -1.295_875],
];

/// The exact inverse of RGB_TO_XYZ (the fixed `xyz_to_rgb` helper keeps its
/// own, shorter constants).
pub(crate) const XYZ_TO_RGB: Mat3 = inverse(&RGB_TO_XYZ);
pub(crate) const YIQ_INV: Mat3 = inverse(&YIQ);
pub(crate) const YUV_INV: Mat3 = inverse(&YUV);
pub(crate) const YDBDR_INV: Mat3 = inverse(&YDBDR);
pub(crate) const YCBCR601_INV: Mat3 = inverse(&YCBCR601);
pub(crate) const YCBCR709_INV: Mat3 = inverse(&YCBCR709);
pub(crate) const YCBCR2020_INV: Mat3 = inverse(&YCBCR2020);
pub(crate) const YCOCG_INV: Mat3 = inverse(&YCOCG);
pub(crate) const LMS_HPE_INV: Mat3 = inverse(&LMS_HPE);
pub(crate) const OK_M1_INV: Mat3 = inverse(&OK_M1);
pub(crate) const OK_M2_INV: Mat3 = inverse(&OK_M2);
pub(crate) const ICTCP_LMS_INV: Mat3 = inverse(&ICTCP_LMS);
pub(crate) const ICTCP_INV: Mat3 = inverse(&ICTCP);
pub(crate) const JZ_M1_INV: Mat3 = inverse(&JZ_M1);
pub(crate) const JZ_M2_INV: Mat3 = inverse(&JZ_M2);

/// RGB 1.0 in cd/m² for the absolute spaces (BT.2408 HDR reference white).
pub const REFERENCE_WHITE_NITS: f64 = 203.0;
pub(crate) const JZ_B: f64 = 1.15;
pub(crate) const JZ_G: f64 = 0.66;
pub(crate) const JZ_D: f64 = -0.56;
pub(crate) const JZ_D0: f64 = 1.629_549_953_282_156_6e-11;
pub(crate) const JZ_P: f64 = 1.7 * 2523.0 / 32.0;

/// u', v' of the white point.
pub(crate) const WHITE_UV: [f64; 2] = {
    let d = WHITE[0] + 15.0 * WHITE[1] + 3.0 * WHITE[2];
    [4.0 * WHITE[0] / d, 9.0 * WHITE[1] / d]
};
/// x, y of the white point.
pub(crate) const WHITE_XY: [f64; 2] = {
    let s = WHITE[0] + WHITE[1] + WHITE[2];
    [WHITE[0] / s, WHITE[1] / s]
};
pub(crate) const WHITE_LMS: [f64; 3] = {
    let m = LMS_HPE;
    [
        m[0][0] * WHITE[0] + m[0][1] * WHITE[1] + m[0][2] * WHITE[2],
        m[1][0] * WHITE[0] + m[1][1] * WHITE[1] + m[1][2] * WHITE[2],
        m[2][0] * WHITE[0] + m[2][1] * WHITE[1] + m[2][2] * WHITE[2],
    ]
};

// ---------------------------------------------------------------- helpers

#[inline]
fn rgb_to_xyz(lin: [f64; 3]) -> [f64; 3] {
    mul(&RGB_TO_XYZ, lin)
}

#[inline]
fn xyz_to_rgb(xyz: [f64; 3]) -> [f64; 3] {
    mul(&XYZ_TO_RGB, xyz)
}

pub(crate) const DELTA: f64 = 6.0 / 29.0;
pub(crate) const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;
pub(crate) const SQRT3_2: f64 = 0.866_025_403_784_438_6;

/// Cube root of `x > 0`: Halley's method (cubic convergence) from a
/// bit-level first guess, three steps (one division each) to full
/// precision. Faster than the fixed `crate::cbrt`, whose bits
/// ChannelKuwahara depends on.
#[inline]
fn cbrt(x: f64) -> f64 {
    if x < f64::MIN_POSITIVE {
        // Subnormal: scale by 2^54 (cube root 2^18) for a good first guess.
        return cbrt(x * 18_014_398_509_481_984.0) * (1.0 / 262_144.0);
    }
    let mut y = f64::from_bits(x.to_bits() / 3 + 0x2A9F_7893_782D_A1CE);
    for _ in 0..3 {
        let y3 = y * y * y;
        y *= (y3 + 2.0 * x) / (2.0 * y3 + x);
    }
    y
}

/// Cube root of any finite value.
#[inline]
fn cbrt_signed(x: f64) -> f64 {
    if x > 0.0 {
        cbrt(x)
    } else if x < 0.0 {
        -cbrt(-x)
    } else {
        0.0
    }
}

/// The CIE lightness function (odd extension below 0).
#[inline]
fn lab_f(t: f64) -> f64 {
    if t > DELTA * DELTA * DELTA {
        cbrt(t)
    } else {
        t / (3.0 * DELTA * DELTA) + 4.0 / 29.0
    }
}

#[inline]
fn lab_f_inv(f: f64) -> f64 {
    if f > DELTA {
        f * f * f
    } else {
        3.0 * DELTA * DELTA * (f - 4.0 / 29.0)
    }
}

/// Degrees into [0, 360).
#[inline]
fn wrap_degrees(h: f64) -> f64 {
    if !h.is_finite() {
        return 0.0;
    }
    let h = h % 360.0;
    let h = if h < 0.0 { h + 360.0 } else { h };
    if h >= 360.0 {
        0.0
    } else {
        h
    }
}

#[inline]
fn cos_degrees(d: f64) -> f64 {
    sin_cos(to_radians(d)).1
}

/// `(a, b)` as chroma and hue (degrees).
#[inline]
fn to_polar(a: f64, b: f64) -> (f64, f64) {
    (
        (a * a + b * b).sqrt(),
        wrap_degrees(atan2(b, a) * RAD_TO_DEG),
    )
}

#[inline]
fn from_polar(c: f64, h: f64) -> (f64, f64) {
    let (s, co) = sin_cos(to_radians(h));
    (c * co, c * s)
}

/// Max, min and the hexagonal hue (degrees) of an RGB triple.
#[inline]
fn hex_hue(rgb: [f64; 3]) -> (f64, f64, f64) {
    let [r, g, b] = rgb;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let c = max - min;
    let h = if !(c > 0.0) {
        0.0
    } else if max == r {
        60.0 * ((g - b) / c)
    } else if max == g {
        60.0 * ((b - r) / c + 2.0)
    } else {
        60.0 * ((r - g) / c + 4.0)
    };
    (max, min, wrap_degrees(h))
}

/// RGB with chroma `c` at hue `h` above the minimum `m`.
#[inline]
fn hex_rgb(h: f64, c: f64, m: f64) -> [f64; 3] {
    let hp = wrap_degrees(h) / 60.0;
    let x = c * (1.0 - ((hp % 2.0) - 1.0).abs());
    let (r, g, b) = match hp as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}

fn rgb_to_hsv(rgb: [f64; 3]) -> [f64; 3] {
    let (max, min, h) = hex_hue(rgb);
    let s = if max > 0.0 { (max - min) / max } else { 0.0 };
    [h, s, max]
}

fn hsv_to_rgb([h, s, v]: [f64; 3]) -> [f64; 3] {
    let c = v * s;
    hex_rgb(h, c, v - c)
}

fn rgb_to_hsl(rgb: [f64; 3]) -> [f64; 3] {
    let (max, min, h) = hex_hue(rgb);
    let l = 0.5 * (max + min);
    let d = 1.0 - (2.0 * l - 1.0).abs();
    let s = if d > 1e-12 { (max - min) / d } else { 0.0 };
    [h, s, l]
}

fn hsl_to_rgb([h, s, l]: [f64; 3]) -> [f64; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    hex_rgb(h, c, l - 0.5 * c)
}

fn rgb_to_hsi([r, g, b]: [f64; 3]) -> [f64; 3] {
    let i = (r + g + b) / 3.0;
    let min = r.min(g).min(b);
    let s = if i > 0.0 { 1.0 - min / i } else { 0.0 };
    let h = if s > 0.0 {
        wrap_degrees(atan2(SQRT3_2 * (g - b), r - 0.5 * (g + b)) * RAD_TO_DEG)
    } else {
        0.0
    };
    [h, s, i]
}

fn hsi_to_rgb([h, s, i]: [f64; 3]) -> [f64; 3] {
    let h = wrap_degrees(h);
    let (sector, hr) = if h < 120.0 {
        (0, h)
    } else if h < 240.0 {
        (1, h - 120.0)
    } else {
        (2, h - 240.0)
    };
    let low = i * (1.0 - s);
    let high = i * (1.0 + s * cos_degrees(hr) / cos_degrees(60.0 - hr));
    let third = 3.0 * i - low - high;
    match sector {
        0 => [high, third, low],
        1 => [low, high, third],
        _ => [third, low, high],
    }
}

fn rgb_to_hwb(rgb: [f64; 3]) -> [f64; 3] {
    let (max, min, h) = hex_hue(rgb);
    [h, min, 1.0 - max]
}

fn hwb_to_rgb([h, w, b]: [f64; 3]) -> [f64; 3] {
    if w + b >= 1.0 {
        let g = if w + b > 0.0 { w / (w + b) } else { 0.0 };
        return [g; 3];
    }
    hex_rgb(h, 1.0 - w - b, w)
}

fn xyz_to_xyy([x, y, z]: [f64; 3]) -> [f64; 3] {
    let s = x + y + z;
    if s == 0.0 {
        return [WHITE_XY[0], WHITE_XY[1], y];
    }
    [x / s, y / s, y]
}

fn xyy_to_xyz([x, y, lum]: [f64; 3]) -> [f64; 3] {
    if y == 0.0 {
        return [0.0, lum, 0.0];
    }
    [x * lum / y, lum, (1.0 - x - y) * lum / y]
}

fn xyz_to_lab(xyz: [f64; 3]) -> [f64; 3] {
    let f: [f64; 3] = std::array::from_fn(|i| lab_f(xyz[i] / WHITE[i]));
    [
        116.0 * f[1] - 16.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

fn lab_to_xyz([l, a, b]: [f64; 3]) -> [f64; 3] {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    [
        lab_f_inv(fx) * WHITE[0],
        lab_f_inv(fy) * WHITE[1],
        lab_f_inv(fz) * WHITE[2],
    ]
}

fn xyz_to_luv(xyz: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = xyz;
    let l = 116.0 * lab_f(y / WHITE[1]) - 16.0;
    let d = x + 15.0 * y + 3.0 * z;
    let (u, v) = if d != 0.0 {
        (4.0 * x / d, 9.0 * y / d)
    } else {
        (WHITE_UV[0], WHITE_UV[1])
    };
    [
        l,
        13.0 * l * (u - WHITE_UV[0]),
        13.0 * l * (v - WHITE_UV[1]),
    ]
}

fn luv_to_xyz([l, u, v]: [f64; 3]) -> [f64; 3] {
    let y = lab_f_inv((l + 16.0) / 116.0) * WHITE[1];
    if l == 0.0 {
        return [0.0, y, 0.0];
    }
    let up = u / (13.0 * l) + WHITE_UV[0];
    let vp = v / (13.0 * l) + WHITE_UV[1];
    if vp == 0.0 {
        return [0.0, y, 0.0];
    }
    [
        y * 9.0 * up / (4.0 * vp),
        y,
        y * (12.0 - 3.0 * up - 20.0 * vp) / (4.0 * vp),
    ]
}

fn lin_to_oklab(lin: [f64; 3]) -> [f64; 3] {
    mul(&OK_M2, mul(&OK_M1, lin).map(cbrt_signed))
}

fn oklab_to_lin(lab: [f64; 3]) -> [f64; 3] {
    mul(&OK_M1_INV, mul(&OK_M2_INV, lab).map(|c| c * c * c))
}

fn lin_to_ictcp(lin: [f64; 3]) -> [f64; 3] {
    let k = REFERENCE_WHITE_NITS / 10000.0;
    mul(&ICTCP, mul(&ICTCP_LMS, lin).map(|c| pq_encode(c * k)))
}

fn ictcp_to_lin(v: [f64; 3]) -> [f64; 3] {
    let k = 10000.0 / REFERENCE_WHITE_NITS;
    mul(&ICTCP_LMS_INV, mul(&ICTCP_INV, v).map(|c| pq_decode(c) * k))
}

fn xyz_to_jzazbz(xyz: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = xyz.map(|c| c * REFERENCE_WHITE_NITS);
    let xp = JZ_B * x - (JZ_B - 1.0) * z;
    let yp = JZ_G * y - (JZ_G - 1.0) * x;
    let lms = mul(&JZ_M1, [xp, yp, z]).map(|c| pq_encode_with(c / 10000.0, JZ_P));
    let [iz, az, bz] = mul(&JZ_M2, lms);
    let jz = (1.0 + JZ_D) * iz / (1.0 + JZ_D * iz) - JZ_D0;
    [jz, az, bz]
}

fn jzazbz_to_xyz([jz, az, bz]: [f64; 3]) -> [f64; 3] {
    let j = jz + JZ_D0;
    let iz = j / (1.0 + JZ_D - JZ_D * j);
    let lms = mul(&JZ_M2_INV, [iz, az, bz]).map(|c| pq_decode_with(c, JZ_P) * 10000.0);
    let [xp, yp, z] = mul(&JZ_M1_INV, lms);
    let x = (xp + (JZ_B - 1.0) * z) / JZ_B;
    let y = (yp + (JZ_G - 1.0) * x) / JZ_G;
    [x, y, z].map(|c| c / REFERENCE_WHITE_NITS)
}

/// `s * k`, kept at or below 1 (or the original `s` if it was above) when
/// raising: a hue space's saturation cannot exceed its gamut.
#[inline]
fn scale_saturation(s: f64, k: f64) -> f64 {
    let t = s * k;
    if k > 1.0 {
        t.min(s.max(1.0))
    } else {
        t
    }
}

/// Chromaticities of the spectral locus at 700, 520 and 380 nm (CIE 1931
/// 2°). The locus is convex, so the triangle they span holds only real
/// colours, and its y stays above 0.005 (xyY divides by y).
pub(crate) const SPECTRAL_TRIANGLE: [[f64; 2]; 3] =
    [[0.7347, 0.2653], [0.0743, 0.8338], [0.1741, 0.0050]];

/// The largest `t >= 0` for which `WHITE_XY + t d` is inside
/// [`SPECTRAL_TRIANGLE`] (infinite for d = 0).
fn xy_ray_limit(d: [f64; 2]) -> f64 {
    let mut t = f64::INFINITY;
    for i in 0..3 {
        let p = SPECTRAL_TRIANGLE[i];
        let q = SPECTRAL_TRIANGLE[(i + 1) % 3];
        // Inward normal of the counter-clockwise edge p -> q.
        let n = [-(q[1] - p[1]), q[0] - p[0]];
        let nd = n[0] * d[0] + n[1] * d[1];
        if nd < 0.0 {
            let inside = n[0] * (WHITE_XY[0] - p[0]) + n[1] * (WHITE_XY[1] - p[1]);
            t = t.min(inside / -nd);
        }
    }
    t
}

/// `a + k (v - a)` per channel.
#[inline]
fn towards(v: [f64; 3], a: [f64; 3], k: f64) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + k * (v[i] - a[i]))
}

// ------------------------------------------------------------------ Space

impl Space {
    /// Every space, in declaration order.
    pub const ALL: [Space; 25] = [
        Space::Rgb,
        Space::LinearRgb,
        Space::Cmy,
        Space::Yiq,
        Space::Yuv,
        Space::YDbDr,
        Space::YCbCr601,
        Space::YCbCr709,
        Space::YCbCr2020,
        Space::YCoCg,
        Space::Hsv,
        Space::Hsl,
        Space::Hsi,
        Space::Hwb,
        Space::Xyz,
        Space::XyY,
        Space::Lab,
        Space::LchAb,
        Space::Luv,
        Space::LchUv,
        Space::Oklab,
        Space::Oklch,
        Space::Lms,
        Space::ICtCp,
        Space::Jzazbz,
    ];

    /// Display name.
    pub fn name(self) -> &'static str {
        match self {
            Space::Rgb => "RGB",
            Space::LinearRgb => "Linear RGB",
            Space::Cmy => "CMY",
            Space::Yiq => "YIQ",
            Space::Yuv => "YUV (BT.601)",
            Space::YDbDr => "YDbDr",
            Space::YCbCr601 => "YCbCr (BT.601)",
            Space::YCbCr709 => "YCbCr (BT.709)",
            Space::YCbCr2020 => "YCbCr (BT.2020)",
            Space::YCoCg => "YCoCg",
            Space::Hsv => "HSV",
            Space::Hsl => "HSL",
            Space::Hsi => "HSI",
            Space::Hwb => "HWB",
            Space::Xyz => "CIE XYZ",
            Space::XyY => "CIE xyY",
            Space::Lab => "CIELAB",
            Space::LchAb => "CIE LCh(ab)",
            Space::Luv => "CIELUV",
            Space::LchUv => "CIE LCh(uv)",
            Space::Oklab => "Oklab",
            Space::Oklch => "Oklch",
            Space::Lms => "LMS",
            Space::ICtCp => "ICtCp",
            Space::Jzazbz => "Jzazbz",
        }
    }

    /// Channel names.
    pub fn channels(self) -> [&'static str; 3] {
        match self {
            Space::Rgb | Space::LinearRgb => ["R", "G", "B"],
            Space::Cmy => ["C", "M", "Y"],
            Space::Yiq => ["Y", "I", "Q"],
            Space::Yuv => ["Y", "U", "V"],
            Space::YDbDr => ["Y", "Db", "Dr"],
            Space::YCbCr601 | Space::YCbCr709 | Space::YCbCr2020 => ["Y", "Cb", "Cr"],
            Space::YCoCg => ["Y", "Co", "Cg"],
            Space::Hsv => ["H", "S", "V"],
            Space::Hsl => ["H", "S", "L"],
            Space::Hsi => ["H", "S", "I"],
            Space::Hwb => ["H", "W", "B"],
            Space::Xyz => ["X", "Y", "Z"],
            Space::XyY => ["x", "y", "Y"],
            Space::Lab => ["L*", "a*", "b*"],
            Space::Luv => ["L*", "u*", "v*"],
            Space::LchAb | Space::LchUv => ["L*", "C*", "h"],
            Space::Oklab => ["L", "a", "b"],
            Space::Oklch => ["L", "C", "h"],
            Space::Lms => ["L", "M", "S"],
            Space::ICtCp => ["I", "Ct", "Cp"],
            Space::Jzazbz => ["Jz", "az", "bz"],
        }
    }

    /// True when the space is defined on linear light (the RGB values are
    /// decoded with the transfer before converting).
    pub fn is_linear_light(self) -> bool {
        matches!(
            self,
            Space::LinearRgb
                | Space::Xyz
                | Space::XyY
                | Space::Lab
                | Space::LchAb
                | Space::Luv
                | Space::LchUv
                | Space::Oklab
                | Space::Oklch
                | Space::Lms
                | Space::ICtCp
                | Space::Jzazbz
        )
    }

    /// Stored RGB (encoded with `tf`) to this space.
    pub fn from_rgb(self, rgb: [f64; 3], tf: Transfer) -> [f64; 3] {
        self.rgb_into_space(rgb, || tf.decode3(rgb))
    }

    /// [`Space::from_rgb`] with the linear values already at hand: `lin`
    /// must be `tf.decode3(rgb)` (for example from a
    /// [`DecodeCache`](crate::transfer::DecodeCache)); it is only read by
    /// linear-light spaces.
    pub fn from_rgb_and_linear(self, rgb: [f64; 3], lin: [f64; 3]) -> [f64; 3] {
        self.rgb_into_space(rgb, || lin)
    }

    #[inline]
    fn rgb_into_space(self, rgb: [f64; 3], lin: impl FnOnce() -> [f64; 3]) -> [f64; 3] {
        match self {
            Space::Rgb => rgb,
            Space::LinearRgb => lin(),
            Space::Cmy => rgb.map(|c| 1.0 - c),
            Space::Yiq => mul(&YIQ, rgb),
            Space::Yuv => mul(&YUV, rgb),
            Space::YDbDr => mul(&YDBDR, rgb),
            Space::YCbCr601 => mul(&YCBCR601, rgb),
            Space::YCbCr709 => mul(&YCBCR709, rgb),
            Space::YCbCr2020 => mul(&YCBCR2020, rgb),
            Space::YCoCg => mul(&YCOCG, rgb),
            Space::Hsv => rgb_to_hsv(rgb),
            Space::Hsl => rgb_to_hsl(rgb),
            Space::Hsi => rgb_to_hsi(rgb),
            Space::Hwb => rgb_to_hwb(rgb),
            Space::Xyz => rgb_to_xyz(lin()),
            Space::XyY => xyz_to_xyy(rgb_to_xyz(lin())),
            Space::Lab => xyz_to_lab(rgb_to_xyz(lin())),
            Space::LchAb => {
                let [l, a, b] = xyz_to_lab(rgb_to_xyz(lin()));
                let (c, h) = to_polar(a, b);
                [l, c, h]
            }
            Space::Luv => xyz_to_luv(rgb_to_xyz(lin())),
            Space::LchUv => {
                let [l, u, v] = xyz_to_luv(rgb_to_xyz(lin()));
                let (c, h) = to_polar(u, v);
                [l, c, h]
            }
            Space::Oklab => lin_to_oklab(lin()),
            Space::Oklch => {
                let [l, a, b] = lin_to_oklab(lin());
                let (c, h) = to_polar(a, b);
                [l, c, h]
            }
            Space::Lms => mul(&LMS_HPE, rgb_to_xyz(lin())),
            Space::ICtCp => lin_to_ictcp(lin()),
            Space::Jzazbz => xyz_to_jzazbz(rgb_to_xyz(lin())),
        }
    }

    /// This space back to stored RGB (encoded with `tf`).
    pub fn to_rgb(self, v: [f64; 3], tf: Transfer) -> [f64; 3] {
        let enc = |lin: [f64; 3]| tf.encode3(lin);
        match self {
            Space::Rgb => v,
            Space::LinearRgb => enc(v),
            Space::Cmy => v.map(|c| 1.0 - c),
            Space::Yiq => mul(&YIQ_INV, v),
            Space::Yuv => mul(&YUV_INV, v),
            Space::YDbDr => mul(&YDBDR_INV, v),
            Space::YCbCr601 => mul(&YCBCR601_INV, v),
            Space::YCbCr709 => mul(&YCBCR709_INV, v),
            Space::YCbCr2020 => mul(&YCBCR2020_INV, v),
            Space::YCoCg => mul(&YCOCG_INV, v),
            Space::Hsv => hsv_to_rgb(v),
            Space::Hsl => hsl_to_rgb(v),
            Space::Hsi => hsi_to_rgb(v),
            Space::Hwb => hwb_to_rgb(v),
            Space::Xyz => enc(xyz_to_rgb(v)),
            Space::XyY => enc(xyz_to_rgb(xyy_to_xyz(v))),
            Space::Lab => enc(xyz_to_rgb(lab_to_xyz(v))),
            Space::LchAb => {
                let (a, b) = from_polar(v[1], v[2]);
                enc(xyz_to_rgb(lab_to_xyz([v[0], a, b])))
            }
            Space::Luv => enc(xyz_to_rgb(luv_to_xyz(v))),
            Space::LchUv => {
                let (u, w) = from_polar(v[1], v[2]);
                enc(xyz_to_rgb(luv_to_xyz([v[0], u, w])))
            }
            Space::Oklab => enc(oklab_to_lin(v)),
            Space::Oklch => {
                let (a, b) = from_polar(v[1], v[2]);
                enc(oklab_to_lin([v[0], a, b]))
            }
            Space::Lms => enc(xyz_to_rgb(mul(&LMS_HPE_INV, v))),
            Space::ICtCp => enc(ictcp_to_lin(v)),
            Space::Jzazbz => enc(xyz_to_rgb(jzazbz_to_xyz(v))),
        }
    }

    /// Changes the saturation of a colour given in this space: `k = 1`
    /// keeps it, `k = 0` removes the colour (the space's own gray), `k > 1`
    /// strengthens it. `k` should be >= 0.
    ///
    /// - RGB, linear RGB, CMY: towards / away from the mean of the three.
    /// - luma-chroma spaces (YIQ, YUV, YDbDr, YCbCr, YCoCg, Lab, Luv, Oklab,
    ///   ICtCp, Jzazbz): both chroma channels times `k`.
    /// - LCh spaces: chroma times `k`.
    /// - HSV, HSL, HSI: S times `k`, not raised above 1; HWB: the chroma
    ///   1 - W - B likewise, keeping B.
    /// - XYZ, LMS: towards / away from the white with the same luminance (Y,
    ///   or L + M + S).
    /// - xyY: chromaticity towards / away from the white point, Y kept; when
    ///   raising, not beyond the triangle of the spectral locus at 700, 520
    ///   and 380 nm (real colours only, y > 0).
    pub fn saturate(self, v: [f64; 3], k: f64) -> [f64; 3] {
        let [a, b, c] = v;
        match self {
            Space::Rgb | Space::LinearRgb | Space::Cmy => {
                let m = (a + b + c) / 3.0;
                towards(v, [m; 3], k)
            }
            Space::Yiq
            | Space::Yuv
            | Space::YDbDr
            | Space::YCbCr601
            | Space::YCbCr709
            | Space::YCbCr2020
            | Space::YCoCg
            | Space::Lab
            | Space::Luv
            | Space::Oklab
            | Space::ICtCp
            | Space::Jzazbz => [a, b * k, c * k],
            Space::LchAb | Space::LchUv | Space::Oklch => [a, (b * k).max(0.0), c],
            Space::Hsv | Space::Hsl | Space::Hsi => [a, scale_saturation(b, k), c],
            Space::Hwb => {
                let chroma = 1.0 - b - c;
                if !(chroma > 0.0) {
                    return v;
                }
                let t = chroma * k;
                let t = if k > 1.0 {
                    t.min(chroma.max(1.0 - c))
                } else {
                    t
                };
                [a, 1.0 - c - t, c]
            }
            Space::Xyz => {
                let t = b / WHITE[1];
                towards(v, [WHITE[0] * t, b, WHITE[2] * t], k)
            }
            Space::Lms => {
                let t = (a + b + c) / (WHITE_LMS[0] + WHITE_LMS[1] + WHITE_LMS[2]);
                towards(v, WHITE_LMS.map(|w| w * t), k)
            }
            Space::XyY => {
                let d = [a - WHITE_XY[0], b - WHITE_XY[1]];
                // Raising stops at the spectral triangle: beyond it y can
                // reach 0 and X = x Y / y flips sign.
                let k = if k > 1.0 {
                    k.min(xy_ray_limit(d).max(1.0))
                } else {
                    k
                };
                [WHITE_XY[0] + k * d[0], WHITE_XY[1] + k * d[1], c]
            }
        }
    }
}

/// Converts `v` from one space to another (through stored RGB encoded with
/// `tf`).
pub fn convert(v: [f64; 3], from: Space, to: Space, tf: Transfer) -> [f64; 3] {
    if from == to {
        return v;
    }
    to.from_rgb(from.to_rgb(v, tf), tf)
}

/// Changes the saturation of stored RGB (encoded with `tf`) in `space`; see
/// [`Space::saturate`]. `k = 1` returns `rgb` unchanged.
pub fn saturate_rgb(rgb: [f64; 3], space: Space, tf: Transfer, k: f64) -> [f64; 3] {
    if k == 1.0 {
        return rgb;
    }
    space.to_rgb(space.saturate(space.from_rgb(rgb, tf), k), tf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic sample colours in `lo..hi`.
    fn samples(n: usize, lo: f64, hi: f64) -> Vec<[f64; 3]> {
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            lo + (hi - lo) * ((h >> 11) as f64 / (1u64 << 53) as f64)
        };
        let mut v: Vec<[f64; 3]> = (0..n).map(|_| [next(), next(), next()]).collect();
        // Corners, grays and primaries.
        for r in [0.0, 0.5, 1.0] {
            for g in [0.0, 0.5, 1.0] {
                for b in [0.0, 0.5, 1.0] {
                    v.push([r, g, b]);
                }
            }
        }
        v
    }

    fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
        (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn every_space_round_trips_for_every_transfer() {
        for space in Space::ALL {
            for tf in Transfer::ALL {
                for rgb in samples(400, 0.0, 1.0) {
                    let v = space.from_rgb(rgb, tf);
                    assert!(
                        v.iter().all(|c| c.is_finite()),
                        "{space:?} {tf:?} {rgb:?} {v:?}"
                    );
                    let back = space.to_rgb(v, tf);
                    // Linear-light spaces are compared in linear light: the
                    // pure power curves have an infinite slope at 0, where a
                    // residual of 1e-13 encodes to ~1e-6.
                    let err = if space.is_linear_light() {
                        dist(tf.decode3(back), tf.decode3(rgb))
                    } else {
                        dist(back, rgb)
                    };
                    assert!(err < 1e-11, "{space:?} {tf:?} {rgb:?} -> {v:?} -> {back:?}");
                }
            }
        }
    }

    #[test]
    fn non_hue_spaces_round_trip_out_of_range_values() {
        let hue = [Space::Hsv, Space::Hsl, Space::Hsi, Space::Hwb];
        for space in Space::ALL.into_iter().filter(|s| !hue.contains(s)) {
            for rgb in samples(300, -0.5, 4.0) {
                let back = space.to_rgb(space.from_rgb(rgb, Transfer::Srgb), Transfer::Srgb);
                let tol = 1e-9 * rgb.iter().fold(1.0f64, |m, c| m.max(c.abs()));
                assert!(dist(back, rgb) < tol, "{space:?} {rgb:?} {back:?}");
            }
        }
    }

    #[test]
    fn known_values() {
        let s = Transfer::Srgb;
        let close = |a: [f64; 3], b: [f64; 3], eps: f64| dist(a, b) < eps;
        // sRGB red in CIELAB / LCh / Oklab (published values).
        let red = [1.0, 0.0, 0.0];
        assert!(close(
            Space::Lab.from_rgb(red, s),
            [53.2408, 80.0925, 67.2032],
            2e-3
        ));
        assert!(close(
            Space::LchAb.from_rgb(red, s),
            [53.2408, 104.5518, 39.9990],
            2e-3
        ));
        assert!(close(
            Space::Oklab.from_rgb(red, s),
            [0.62796, 0.22486, 0.12585],
            1e-4
        ));
        assert!(close(
            Space::Luv.from_rgb(red, s),
            [53.2408, 175.0151, 37.7564],
            5e-3
        ));
        // White.
        let white = [1.0; 3];
        assert!(close(
            Space::Lab.from_rgb(white, s),
            [100.0, 0.0, 0.0],
            1e-4
        ));
        assert!(close(
            Space::Luv.from_rgb(white, s),
            [100.0, 0.0, 0.0],
            1e-4
        ));
        assert!(close(
            Space::Oklab.from_rgb(white, s),
            [1.0, 0.0, 0.0],
            1e-4
        ));
        assert!(close(
            Space::XyY.from_rgb(white, s),
            [0.3127, 0.3290, 1.0],
            1e-4
        ));
        assert!(close(Space::Yiq.from_rgb(white, s), [1.0, 0.0, 0.0], 1e-12));
        let ictcp = Space::ICtCp.from_rgb(white, s);
        assert!(ictcp[1].abs() < 1e-3 && ictcp[2].abs() < 1e-3, "{ictcp:?}");
        let jz = Space::Jzazbz.from_rgb(white, s);
        assert!(
            jz[0] > 0.0 && jz[1].abs() < 2e-3 && jz[2].abs() < 2e-3,
            "{jz:?}"
        );
        // Hue spaces.
        assert_eq!(Space::Hsv.from_rgb(red, s), [0.0, 1.0, 1.0]);
        assert_eq!(Space::Hsl.from_rgb([0.0, 1.0, 0.0], s), [120.0, 1.0, 0.5]);
        assert_eq!(Space::Hwb.from_rgb([0.0, 0.0, 1.0], s), [240.0, 0.0, 0.0]);
        let hsi = Space::Hsi.from_rgb([0.0, 0.0, 1.0], s);
        assert!(close(hsi, [240.0, 1.0, 1.0 / 3.0], 1e-12), "{hsi:?}");
        // Gray has no chroma anywhere.
        let gray = [0.4; 3];
        for space in [
            Space::YCbCr601,
            Space::YCbCr2020,
            Space::Yuv,
            Space::YDbDr,
            Space::YCoCg,
        ] {
            let v = space.from_rgb(gray, s);
            assert!(v[1].abs() < 1e-15 && v[2].abs() < 1e-15, "{space:?}");
        }
        // Linear spaces see the decoded values.
        assert!(
            (Space::LinearRgb.from_rgb([0.5; 3], s)[0] - 0.214_041_140_482_232_5).abs() < 1e-15
        );
        assert_eq!(
            Space::Xyz.from_rgb(gray, Transfer::Linear),
            crate::rgb_to_xyz(gray)
        );
    }

    #[test]
    fn cube_root_is_accurate() {
        let mut x = 1e-310;
        while x < 1e300 {
            let r = cbrt(x);
            assert!(
                (r - x.cbrt()).abs() <= 2.0 * f64::EPSILON * x.cbrt(),
                "{x}: {r}"
            );
            x *= 1.731;
        }
        assert_eq!(cbrt_signed(-8.0), -2.0);
        assert_eq!(cbrt_signed(0.0), 0.0);
    }

    #[test]
    fn saturation_one_is_identity_and_zero_is_gray() {
        for space in Space::ALL {
            for tf in [Transfer::Srgb, Transfer::Linear] {
                for rgb in samples(200, 0.02, 0.98) {
                    assert_eq!(saturate_rgb(rgb, space, tf, 1.0), rgb);
                    let v = space.from_rgb(rgb, tf);
                    let same = space.to_rgb(space.saturate(v, 1.0), tf);
                    assert!(dist(same, rgb) < 1e-9, "{space:?}");
                    let g = saturate_rgb(rgb, space, tf, 0.0);
                    // Oklab, ICtCp and Jzazbz put their neutral axis within
                    // ~1e-3 of D65 RGB gray; the rest exactly.
                    let tol = match space {
                        Space::Oklab | Space::Oklch => 2e-3,
                        Space::ICtCp | Space::Jzazbz => 2e-2,
                        Space::XyY | Space::Xyz | Space::Lms => 1e-9,
                        _ => 1e-9,
                    };
                    let spread = g.iter().fold(f64::MIN, |m, &c| m.max(c))
                        - g.iter().fold(f64::MAX, |m, &c| m.min(c));
                    assert!(spread < tol, "{space:?} {tf:?} {rgb:?} -> {g:?}");
                }
            }
        }
    }

    #[test]
    fn more_saturation_moves_away_from_gray_and_keeps_the_space_lightness() {
        let rgb = [0.6, 0.45, 0.35];
        let spread = |c: [f64; 3]| {
            c.iter().fold(f64::MIN, |m, &v| m.max(v)) - c.iter().fold(f64::MAX, |m, &v| m.min(v))
        };
        for space in Space::ALL {
            let up = saturate_rgb(rgb, space, Transfer::Srgb, 1.5);
            let down = saturate_rgb(rgb, space, Transfer::Srgb, 0.5);
            assert!(
                spread(up) > spread(rgb) && spread(down) < spread(rgb),
                "{space:?} {up:?} {down:?}"
            );
            // The non-chroma channels of the space do not move.
            let (v, u) = (
                space.from_rgb(rgb, Transfer::Srgb),
                space.from_rgb(up, Transfer::Srgb),
            );
            let kept: &[usize] = match space {
                Space::Hsv | Space::Hsl | Space::Hsi => &[0, 2],
                Space::Hwb => &[0, 2],
                Space::Rgb | Space::LinearRgb | Space::Cmy | Space::Xyz | Space::Lms => &[],
                Space::XyY => &[2],
                Space::LchAb | Space::LchUv | Space::Oklch => &[0, 2],
                _ => &[0],
            };
            for &i in kept {
                assert!(
                    (v[i] - u[i]).abs() < 1e-9,
                    "{space:?} channel {i}: {v:?} {u:?}"
                );
            }
        }
    }

    #[test]
    fn hue_spaces_do_not_exceed_full_saturation() {
        let rgb = [0.9, 0.2, 0.1];
        for space in [Space::Hsv, Space::Hsl, Space::Hsi, Space::Hwb] {
            let out = saturate_rgb(rgb, space, Transfer::Srgb, 10.0);
            assert!(out.iter().all(|&c| c >= -1e-12), "{space:?} {out:?}");
            let s = space.from_rgb(out, Transfer::Srgb);
            if space != Space::Hwb {
                assert!(s[1] <= 1.0 + 1e-12, "{space:?} {s:?}");
            }
        }
    }

    #[test]
    fn xyy_stays_inside_the_spectral_triangle() {
        let tri = SPECTRAL_TRIANGLE;
        // Counter-clockwise, and white is inside.
        let cross = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1])
            - (tri[1][1] - tri[0][1]) * (tri[2][0] - tri[0][0]);
        assert!(cross > 0.0);
        for rgb in samples(300, 0.0, 1.0) {
            for k in [1.5, 3.0, 4.0, 100.0] {
                let v = Space::XyY.saturate(Space::XyY.from_rgb(rgb, Transfer::Srgb), k);
                assert!(
                    v[1] >= 0.005 - 1e-12 && v[0] >= 0.0 && v[0] + v[1] <= 1.0,
                    "{rgb:?} {k} {v:?}"
                );
                let out = Space::XyY.to_rgb(v, Transfer::Srgb);
                assert!(out.iter().all(|c| c.is_finite()));
            }
        }
        // Pure sRGB blue (y = 0.06) at 180 %: limited, not flipped.
        let blue = Space::XyY.from_rgb([0.0, 0.0, 1.0], Transfer::Srgb);
        let up = Space::XyY.saturate(blue, 1.8);
        assert!(up[1] > 0.0 && up[1] < blue[1], "{blue:?} {up:?}");
        assert_eq!(xy_ray_limit([0.0, 0.0]), f64::INFINITY);
    }

    #[test]
    fn from_rgb_and_linear_matches_from_rgb() {
        for space in Space::ALL {
            for rgb in samples(50, -0.2, 1.5) {
                let lin = Transfer::Rec709.decode3(rgb);
                assert_eq!(
                    space.from_rgb_and_linear(rgb, lin),
                    space.from_rgb(rgb, Transfer::Rec709),
                    "{space:?}"
                );
            }
        }
    }

    #[test]
    fn convert_goes_through_rgb() {
        let rgb = [0.3, 0.6, 0.2];
        let lab = Space::Lab.from_rgb(rgb, Transfer::Srgb);
        let hsv = convert(lab, Space::Lab, Space::Hsv, Transfer::Srgb);
        assert!(dist(hsv, Space::Hsv.from_rgb(rgb, Transfer::Srgb)) < 1e-9);
        assert_eq!(convert(lab, Space::Lab, Space::Lab, Transfer::Srgb), lab);
        let names: std::collections::HashSet<_> = Space::ALL.iter().map(|s| s.name()).collect();
        assert_eq!(names.len(), Space::ALL.len());
    }
}
