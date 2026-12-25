//! Colour spaces for effects, in f64 and without libm (only +, -, *, /,
//! sqrt and the deterministic functions of `ae_detmath`), so every function
//! gives the same bits on every platform: a native preview and the .aex can
//! be compared pixel for pixel.
//!
//! All functions take and return straight (not premultiplied) values.
//!
//! **Any space to any space** ([`space`]): [`Space`] lists 25 spaces (RGB,
//! linear RGB, CMY, YIQ, YUV, YDbDr, YCbCr BT.601 / 709 / 2020, YCoCg, HSV,
//! HSL, HSI, HWB, CIE XYZ, xyY, CIELAB, LCh(ab), CIELUV, LCh(uv), Oklab, Oklch,
//! LMS, ICtCp, Jzazbz). [`Space::from_rgb`] / [`Space::to_rgb`] go between a
//! space and RGB as stored in the image, whose encoding is a [`Transfer`]
//! (linear, sRGB, BT.709, gamma 2.2 / 2.4); [`convert`] goes between two
//! spaces; [`Space::saturate`] and [`saturate_rgb`] change the saturation in
//! a space.
//!
//! ```
//! use ae_color::{saturate_rgb, Space, Transfer};
//! let lab = Space::Lab.from_rgb([1.0, 0.0, 0.0], Transfer::Srgb);
//! assert!((lab[0] - 53.24).abs() < 0.01); // sRGB red: L* 53.24
//! let muted = saturate_rgb([0.8, 0.3, 0.2], Space::Hsv, Transfer::Srgb, 0.5);
//! assert!(muted[0] - muted[2] < 0.8 - 0.2);
//! ```
//!
//! **Fixed helpers** (used by ChannelKuwahara; their bits never change):
//!
//! - [`luma`]: BT.709 luma, `0.2126 R + 0.7152 G + 0.0722 B`.
//! - [`rgb_to_ycbcr`] / [`ycbcr_to_rgb`]: BT.709, full range, chroma centred
//!   on 0 (Cb and Cr in -0.5..0.5 for RGB in 0..1).
//! - [`rgb_to_xyz`] / [`xyz_to_rgb`]: linear sRGB (D65).
//! - [`rgb_to_lab`] / [`lab_to_rgb`]: CIE Lab of linear sRGB (D65), with L, a
//!   and b divided by 100 (L in 0..1, so the channels have the same order of
//!   magnitude as RGB). [`Space::Lab`] uses the usual units instead.
//! - [`cbrt`]: a cube root that does not depend on the platform's libm.
//!
//! Every pair is inverted exactly up to rounding (round trips agree to
//! about 1e-12; the inverse matrices are computed at compile time).

pub mod matrix;
pub mod space;
pub mod transfer;
#[cfg(target_arch = "x86_64")]
pub mod x4;

pub use space::{convert, saturate_rgb, Space, REFERENCE_WHITE_NITS};
pub use transfer::{pq_decode, pq_encode, DecodeCache, Transfer};

/// BT.709 luma weights (R, G, B).
pub const LUMA_709: [f64; 3] = [KR, KG, KB];

const KR: f64 = 0.2126;
const KG: f64 = 0.7152;
const KB: f64 = 0.0722;
/// Range of B - Y, `2 (1 - KB)`.
pub const CB_SCALE: f64 = 1.8556;
/// Range of R - Y, `2 (1 - KR)`.
pub const CR_SCALE: f64 = 1.5748;

/// Linear sRGB (D65) to XYZ.
pub const RGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];
/// XYZ to linear sRGB (D65).
pub const XYZ_TO_RGB: [[f64; 3]; 3] = [
    [
        3.240_454_836_021_408_7,
        -1.537_138_850_102_575_1,
        -0.498_531_546_868_481,
    ],
    [
        -0.969_266_389_875_653_8,
        1.876_010_928_842_491,
        0.041_556_082_346_673_545,
    ],
    [
        0.055_643_419_604_213_67,
        -0.204_025_854_267_698_18,
        1.057_225_162_457_929,
    ],
];
/// White point: the rows' sums, so RGB white has a = b = 0.
pub const WHITE: [f64; 3] = [0.95047, 1.0000001, 1.08883];
/// Lab is linear below the cube of this.
pub const DELTA: f64 = 6.0 / 29.0;

/// BT.709 luma of straight RGB.
#[inline]
pub fn luma(rgb: [f64; 3]) -> f64 {
    KR * rgb[0] + KG * rgb[1] + KB * rgb[2]
}

/// RGB to Y Cb Cr (BT.709, full range, chroma centred on 0).
#[inline]
pub fn rgb_to_ycbcr(rgb: [f64; 3]) -> [f64; 3] {
    let [r, _, b] = rgb;
    let y = luma(rgb);
    [y, (b - y) / CB_SCALE, (r - y) / CR_SCALE]
}

/// Y Cb Cr back to RGB.
#[inline]
pub fn ycbcr_to_rgb(ycc: [f64; 3]) -> [f64; 3] {
    let [y, cb, cr] = ycc;
    let r = y + CR_SCALE * cr;
    let b = y + CB_SCALE * cb;
    [r, (y - KR * r - KB * b) / KG, b]
}

#[inline]
fn mul(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

/// Linear sRGB (D65) to CIE XYZ.
#[inline]
pub fn rgb_to_xyz(rgb: [f64; 3]) -> [f64; 3] {
    mul(&RGB_TO_XYZ, rgb)
}

/// CIE XYZ to linear sRGB (D65).
#[inline]
pub fn xyz_to_rgb(xyz: [f64; 3]) -> [f64; 3] {
    mul(&XYZ_TO_RGB, xyz)
}

/// Cube root of `x > 0` by Newton's method from a bit-level first guess
/// (no libm, so it is the same on every platform; within 2 ulp of
/// `f64::cbrt`).
#[inline]
pub fn cbrt(x: f64) -> f64 {
    let mut y = f64::from_bits(x.to_bits() / 3 + 0x2A9F_7893_782D_A1CE);
    for _ in 0..6 {
        y -= (y * y * y - x) / (3.0 * y * y);
    }
    y
}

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

/// Linear sRGB (D65) to Lab / 100 (white is `[1, 0, 0]`).
#[inline]
pub fn rgb_to_lab(rgb: [f64; 3]) -> [f64; 3] {
    let xyz = rgb_to_xyz(rgb);
    let f: [f64; 3] = std::array::from_fn(|i| lab_f(xyz[i] / WHITE[i]));
    [
        (116.0 * f[1] - 16.0) / 100.0,
        5.0 * (f[0] - f[1]),
        2.0 * (f[1] - f[2]),
    ]
}

/// Lab / 100 back to linear sRGB (D65).
#[inline]
pub fn lab_to_rgb(lab: [f64; 3]) -> [f64; 3] {
    let fy = (lab[0] * 100.0 + 16.0) / 116.0;
    let fx = fy + lab[1] / 5.0;
    let fz = fy - lab[2] / 2.0;
    xyz_to_rgb([
        lab_f_inv(fx) * WHITE[0],
        lab_f_inv(fy) * WHITE[1],
        lab_f_inv(fz) * WHITE[2],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> impl Iterator<Item = [f64; 3]> {
        let mut h = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            (h >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..2000).map(move |_| [next() * 1.2 - 0.1, next(), next() * 3.0])
    }

    fn close(a: [f64; 3], b: [f64; 3], eps: f64) -> bool {
        (0..3).all(|c| (a[c] - b[c]).abs() < eps)
    }

    #[test]
    fn every_pair_round_trips() {
        for rgb in samples() {
            assert!(
                close(ycbcr_to_rgb(rgb_to_ycbcr(rgb)), rgb, 1e-12),
                "{rgb:?}"
            );
            assert!(close(xyz_to_rgb(rgb_to_xyz(rgb)), rgb, 1e-9), "{rgb:?}");
            assert!(close(lab_to_rgb(rgb_to_lab(rgb)), rgb, 1e-9), "{rgb:?}");
        }
    }

    #[test]
    fn cube_root_matches_libm() {
        for rgb in samples() {
            let x = 1e-6 + rgb[1] * 50.0;
            assert!((cbrt(x) - x.cbrt()).abs() <= 2.0 * f64::EPSILON * x.cbrt());
        }
    }

    #[test]
    fn white_and_grays() {
        let white = rgb_to_lab([1.0; 3]);
        assert!(close(white, [1.0, 0.0, 0.0], 1e-6), "{white:?}");
        let black = rgb_to_lab([0.0; 3]);
        assert!(close(black, [0.0; 3], 1e-12), "{black:?}");
        let gray = rgb_to_ycbcr([0.3; 3]);
        assert!(close(gray, [0.3, 0.0, 0.0], 1e-12), "{gray:?}");
        assert!((luma([1.0; 3]) - 1.0).abs() < 1e-12);
        assert_eq!(LUMA_709.iter().sum::<f64>(), 1.0);
    }

    #[test]
    fn primaries_have_the_expected_signs() {
        let red = rgb_to_ycbcr([1.0, 0.0, 0.0]);
        assert!(red[2] > 0.49 && red[1] < 0.0);
        let blue = rgb_to_lab([0.0, 0.0, 1.0]);
        assert!(blue[2] < 0.0);
        let green = rgb_to_lab([0.0, 1.0, 0.0]);
        assert!(green[1] < 0.0);
    }
}
