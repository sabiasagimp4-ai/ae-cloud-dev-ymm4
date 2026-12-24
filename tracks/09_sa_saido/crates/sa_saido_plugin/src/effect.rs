//! Sa_saido: changes only the saturation of the layer, in a colour space of
//! your choice. Host independent (straight, normalized RGBA) so it can be
//! unit tested and previewed without After Effects.
//!
//! Each pixel goes to the chosen space ([`ae_color::Space`]), its chroma is
//! scaled there by 彩度 (100 % keeps it, 0 % gives the space's own gray), and
//! it comes back to RGB. The spaces differ in what they keep while the
//! colour changes: luma (YIQ, YUV, YCbCr), CIE lightness (CIELAB, CIELUV),
//! perceptual lightness (Oklab, Jzazbz, ICtCp), HSV value, HSL lightness,
//! the RGB mean, luminance Y (XYZ, xyY), so the same amount looks different
//! in each. See `ae_color::Space::saturate` for each space's rule.
//!
//! 入力のガンマ says how the layer's RGB is encoded: video and hue spaces
//! work on the encoded values as they are defined to; CIE and perceptual
//! spaces decode to linear light first. Choose Linear in a linearized
//! project.
//!
//! Alpha contract (docs/alpha-contract.md): a per-pixel colour operation on
//! straight RGB; alpha is copied. 彩度 100 % returns the input unchanged.
//!
//! Only +, -, *, /, sqrt and ae_detmath's functions: bit-identical on every
//! platform and for every worker count (scripts/cloud/parity.py saido
//! compares the preview with the .aex).
//!
//! Speed: decoded channel values ([`DecodeCache`]) and the results of recent
//! colours (`Memo`, for the costly spaces) are remembered per worker. Both
//! are direct mapped on the exact input bits, so they change no result.

use ae_color::DecodeCache;
pub use ae_color::{Space, Transfer};
pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::pixels::Rgba;

/// Parameter names (in parameter order). Never rename after a release.
pub mod names {
    pub const SPACE: &str = "色空間";
    pub const SATURATION: &str = "彩度";
    pub const GAMMA: &str = "入力のガンマ";

    #[allow(dead_code)] // used by the tests
    pub const ALL: [&str; 3] = [SPACE, SATURATION, GAMMA];
}

/// Largest 彩度 (%).
pub const MAX_SATURATION: f32 = 400.0;
pub const DEFAULT_SATURATION: f32 = 100.0;

/// The 色空間 popup, 1-based. Append only: projects store the number.
pub const SPACES: [Space; 25] = [
    Space::Yiq,
    Space::Lab,
    Space::Hsv,
    Space::Rgb,
    Space::Xyz,
    Space::Hsl,
    Space::Hsi,
    Space::Hwb,
    Space::Yuv,
    Space::YDbDr,
    Space::YCbCr601,
    Space::YCbCr709,
    Space::YCbCr2020,
    Space::YCoCg,
    Space::XyY,
    Space::LchAb,
    Space::Luv,
    Space::LchUv,
    Space::Oklab,
    Space::Oklch,
    Space::Lms,
    Space::ICtCp,
    Space::Jzazbz,
    Space::LinearRgb,
    Space::Cmy,
];
/// Labels of [`SPACES`] (`Space::name`, checked by a test).
pub const SPACE_LABELS: [&str; 25] = [
    "YIQ",
    "CIELAB",
    "HSV",
    "RGB",
    "CIE XYZ",
    "HSL",
    "HSI",
    "HWB",
    "YUV (BT.601)",
    "YDbDr",
    "YCbCr (BT.601)",
    "YCbCr (BT.709)",
    "YCbCr (BT.2020)",
    "YCoCg",
    "CIE xyY",
    "CIE LCh(ab)",
    "CIELUV",
    "CIE LCh(uv)",
    "Oklab",
    "Oklch",
    "LMS",
    "ICtCp",
    "Jzazbz",
    "Linear RGB",
    "CMY",
];
/// CIELAB.
pub const DEFAULT_SPACE: i32 = 2;

/// The 入力のガンマ popup, 1-based. Append only.
pub const TRANSFERS: [Transfer; 5] = [
    Transfer::Srgb,
    Transfer::Linear,
    Transfer::Rec709,
    Transfer::Gamma22,
    Transfer::Gamma24,
];
pub const TRANSFER_LABELS: [&str; 5] = ["sRGB", "Linear", "Rec.709", "Gamma 2.2", "Gamma 2.4"];
/// sRGB.
pub const DEFAULT_TRANSFER: i32 = 1;

/// Popup value (1-based) to a space; unknown values (a newer project) fall
/// back to the default.
pub fn space_from_popup(value: i32) -> Space {
    let i = if (1..=SPACES.len() as i32).contains(&value) {
        value
    } else {
        DEFAULT_SPACE
    };
    SPACES[(i - 1) as usize]
}

pub fn transfer_from_popup(value: i32) -> Transfer {
    let i = if (1..=TRANSFERS.len() as i32).contains(&value) {
        value
    } else {
        DEFAULT_TRANSFER
    };
    TRANSFERS[(i - 1) as usize]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub space: Space,
    /// 彩度 as a factor (1 = unchanged).
    pub saturation: f32,
    pub transfer: Transfer,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            space: space_from_popup(DEFAULT_SPACE),
            saturation: DEFAULT_SATURATION / 100.0,
            transfer: transfer_from_popup(DEFAULT_TRANSFER),
        }
    }
}

/// One straight pixel's colour. Non-finite results keep the input channel.
/// `dec` decodes with the settings' transfer.
#[inline]
fn colour(space: Space, k: f64, p: Rgba, dec: &mut DecodeCache) -> [f32; 3] {
    let rgb = [p[0], p[1], p[2]].map(|c| finite_or_zero(c) as f64);
    let lin = if space.is_linear_light() {
        dec.decode3(rgb)
    } else {
        rgb
    };
    let v = space.saturate(space.from_rgb_and_linear(rgb, lin), k);
    let out = space.to_rgb(v, dec.transfer());
    std::array::from_fn(|c| {
        let v = out[c] as f32;
        if v.is_finite() {
            v
        } else {
            finite_or_zero(p[c])
        }
    })
}

/// True when a pixel costs enough (pow, cube roots, atan2) that remembering
/// results pays off. The other spaces cost about as much as a cache lookup.
fn expensive(space: Space) -> bool {
    space.is_linear_light() || space == Space::Hsi
}

/// Remembers the colours of recent input colours (images repeat colours:
/// flat areas, 8 bpc gradients, graphics). Direct mapped and keyed by the
/// exact input bits, so a pixel always gets exactly `colour`'s result: the
/// output does not depend on the pixel order or the worker split.
struct Memo {
    keys: Vec<[u32; 3]>,
    values: Vec<[f32; 3]>,
}

impl Memo {
    const BITS: u32 = 13;

    /// Every slot starts as a valid entry (black).
    fn new(space: Space, k: f64, dec: &mut DecodeCache) -> Self {
        let black = colour(space, k, [0.0; 4], dec);
        let n = 1usize << Self::BITS;
        Self {
            keys: vec![[0; 3]; n],
            values: vec![black; n],
        }
    }

    #[inline]
    fn get(&mut self, space: Space, k: f64, p: Rgba, dec: &mut DecodeCache) -> [f32; 3] {
        let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let h = (key[0] as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((key[1] as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
            .wrapping_add((key[2] as u64).wrapping_mul(0x1656_67b1_9e37_79f9));
        let slot = (h >> (64 - Self::BITS)) as usize;
        if self.keys[slot] == key {
            return self.values[slot];
        }
        let v = colour(space, k, p, dec);
        self.keys[slot] = key;
        self.values[slot] = v;
        v
    }
}

pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

/// Renders `region` of the input (the output is `region`-sized). Per-pixel,
/// so a region equals the same pixels of a full render.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    // Nonlinear spaces cost ~100 operations a pixel.
    let workers = workers_for(
        region
            .width
            .saturating_mul(region.height)
            .saturating_mul(64),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, region, workers)
}

pub fn render_with_workers(
    settings: Settings,
    input: &Image,
    region: Region,
    workers: usize,
) -> Image {
    let region = region.clipped(input.width, input.height);
    let k = sanitize(
        settings.saturation,
        0.0,
        MAX_SATURATION / 100.0,
        DEFAULT_SATURATION / 100.0,
    ) as f64;
    if k == 1.0 {
        return input.crop(region);
    }
    let (space, tf) = (settings.space, settings.transfer);
    let mut out = vec![[0.0f32; 4]; region.width * region.height];
    if region.width == 0 {
        return Image::new(region.width, region.height, out);
    }
    for_each_row_chunk(&mut out, region.width, workers, |y0, chunk| {
        // Per worker: the caches change no result, only the time.
        let mut dec = DecodeCache::new(tf);
        let mut memo = expensive(space).then(|| Memo::new(space, k, &mut dec));
        for (row, line) in chunk.chunks_mut(region.width).enumerate() {
            let start = region.input_index(input.width, 0, y0 + row);
            let src = &input.pixels[start..start + region.width];
            for (o, &p) in line.iter_mut().zip(src) {
                let c = match memo.as_mut() {
                    Some(m) => m.get(space, k, p, &mut dec),
                    None => colour(space, k, p, &mut dec),
                };
                *o = [c[0], c[1], c[2], p[3]];
            }
        }
    });
    Image::new(region.width, region.height, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noisy(w: usize, h: usize) -> Image {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        let pixels = (0..w * h)
            .map(|i| {
                let a = if i % 7 == 0 {
                    0.0
                } else if i % 5 == 0 {
                    0.5
                } else {
                    1.0
                };
                [next(), next(), next(), a]
            })
            .collect();
        Image::new(w, h, pixels)
    }

    fn with(space: Space, saturation: f32) -> Settings {
        Settings {
            space,
            saturation,
            transfer: Transfer::Srgb,
        }
    }

    #[test]
    fn labels_and_popups() {
        for (space, label) in SPACES.iter().zip(SPACE_LABELS) {
            assert_eq!(space.name(), label);
        }
        let mut all = SPACES.to_vec();
        all.dedup();
        assert_eq!(all.len(), Space::ALL.len(), "every space is in the popup");
        for s in Space::ALL {
            assert!(SPACES.contains(&s));
        }
        assert_eq!(space_from_popup(1), Space::Yiq);
        assert_eq!(space_from_popup(2), Space::Lab);
        assert_eq!(space_from_popup(3), Space::Hsv);
        assert_eq!(space_from_popup(4), Space::Rgb);
        assert_eq!(space_from_popup(5), Space::Xyz);
        assert_eq!(space_from_popup(0), Space::Lab);
        assert_eq!(space_from_popup(99), Space::Lab);
        assert_eq!(transfer_from_popup(2), Transfer::Linear);
        assert_eq!(transfer_from_popup(-3), Transfer::Srgb);
        assert_eq!(Settings::default(), with(Space::Lab, 1.0));
    }

    #[test]
    fn parameter_names_and_labels_fit_ae() {
        // PF_ParamDef::name is 32 bytes including the terminating NUL; the
        // popup string joins the labels with '|'.
        for n in names::ALL {
            assert!(n.len() <= 31, "{n}: {} bytes", n.len());
        }
        let mut sorted = names::ALL.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names::ALL.len());
        for l in SPACE_LABELS.iter().chain(&TRANSFER_LABELS) {
            assert!(!l.contains('|') && l.is_ascii(), "{l}");
        }
    }

    #[test]
    fn hundred_percent_is_the_input() {
        let img = noisy(31, 17);
        for space in SPACES {
            assert_eq!(render(with(space, 1.0), &img).pixels, img.pixels);
        }
    }

    #[test]
    fn zero_percent_removes_the_colour_and_alpha_is_kept() {
        let img = noisy(23, 11);
        for space in SPACES {
            let out = render(with(space, 0.0), &img);
            let tol = match space {
                Space::Oklab | Space::Oklch => 3e-3,
                Space::ICtCp | Space::Jzazbz => 3e-2,
                _ => 1e-5,
            };
            for (o, p) in out.pixels.iter().zip(&img.pixels) {
                assert_eq!(o[3], p[3]);
                let spread = o[0].max(o[1]).max(o[2]) - o[0].min(o[1]).min(o[2]);
                assert!(spread < tol, "{space:?} {p:?} -> {o:?}");
            }
        }
    }

    #[test]
    fn more_saturation_spreads_the_channels() {
        let img = noisy(16, 16);
        let spread = |p: &Rgba| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
        let total = |i: &Image| i.pixels.iter().map(spread).sum::<f32>();
        for space in SPACES {
            let up = render(with(space, 1.5), &img);
            let down = render(with(space, 0.5), &img);
            assert!(
                total(&up) > total(&img) && total(&down) < total(&img),
                "{space:?}"
            );
        }
    }

    #[test]
    fn spaces_give_different_results() {
        let img = noisy(16, 16);
        let outs: Vec<Vec<Rgba>> = [Space::Yiq, Space::Lab, Space::Hsv, Space::Rgb, Space::Xyz]
            .iter()
            .map(|&s| render(with(s, 1.8), &img).pixels)
            .collect();
        for i in 0..outs.len() {
            for j in i + 1..outs.len() {
                assert_ne!(outs[i], outs[j], "{i} {j}");
            }
        }
    }

    #[test]
    fn the_gamma_choice_matters_only_for_linear_light_spaces() {
        let img = noisy(12, 9);
        for space in SPACES {
            let a = render(with(space, 0.3), &img);
            let b = render(
                Settings {
                    transfer: Transfer::Linear,
                    ..with(space, 0.3)
                },
                &img,
            );
            assert_eq!(a.pixels == b.pixels, !space.is_linear_light(), "{space:?}");
        }
    }

    #[test]
    fn the_caches_change_no_result() {
        // Many repeated colours (memo hits) and every pixel against the
        // uncached reference `ae_color::saturate_rgb`.
        let base = noisy(37, 23);
        let pixels: Vec<Rgba> = (0..base.pixels.len() * 3)
            .map(|i| base.pixels[(i * 7919) % base.pixels.len()])
            .collect();
        let img = Image::new(111, 23, pixels);
        for space in SPACES {
            for tf in [Transfer::Srgb, Transfer::Gamma24, Transfer::Linear] {
                let s = Settings {
                    space,
                    saturation: 1.7,
                    transfer: tf,
                };
                let out = render(s, &img);
                for (o, p) in out.pixels.iter().zip(&img.pixels) {
                    let rgb = [p[0], p[1], p[2]].map(|c| c as f64);
                    let want = ae_color::saturate_rgb(rgb, space, tf, 1.7f32 as f64);
                    for c in 0..3 {
                        assert_eq!(
                            o[c].to_bits(),
                            (want[c] as f32).to_bits(),
                            "{space:?} {tf:?}"
                        );
                    }
                    assert_eq!(o[3], p[3]);
                }
            }
        }
    }

    #[test]
    fn a_region_equals_the_same_pixels_of_a_full_render() {
        let img = noisy(40, 30);
        let s = with(Space::Luv, 1.7);
        let full = render(s, &img);
        let r = Region {
            x: 7,
            y: 5,
            width: 19,
            height: 13,
        };
        assert_eq!(render_region(s, &img, r).pixels, full.crop(r).pixels);
    }

    #[test]
    fn bit_identical_for_any_worker_count() {
        let img = noisy(64, 48);
        let s = with(Space::Jzazbz, 2.5);
        let r = Region::full(64, 48);
        let one = render_with_workers(s, &img, r, 1);
        for w in [2, 3, 5, 8] {
            assert_eq!(render_with_workers(s, &img, r, w).pixels, one.pixels);
        }
    }

    #[test]
    fn hdr_and_bad_values_stay_finite() {
        let img = Image::new(
            4,
            1,
            vec![
                [f32::NAN, 0.5, 0.2, 1.0],
                [4.0, -0.5, 0.3, 1.0],
                [f32::INFINITY, 0.0, 0.0, 0.5],
                [1e30, 1e-30, 0.0, 1.0],
            ],
        );
        for space in SPACES {
            for k in [0.0, 0.5, 2.0, 4.0] {
                let out = render(with(space, k), &img);
                assert!(
                    out.pixels.iter().flatten().all(|v| v.is_finite()),
                    "{space:?} {k}"
                );
            }
        }
        // Saturation is clamped to 0..400 %; NaN means 100 %.
        let img = noisy(5, 5);
        assert_eq!(render(with(Space::Rgb, f32::NAN), &img).pixels, img.pixels);
        assert_eq!(
            render(with(Space::Rgb, 9.0), &img).pixels,
            render(with(Space::Rgb, 4.0), &img).pixels
        );
    }
}
