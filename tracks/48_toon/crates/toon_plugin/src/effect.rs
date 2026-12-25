//! Cel shading and Sobel ink, ported from `Sa_toonMath.h` and `SaFilter.h`.

use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::for_each_row_chunk;
use ae_plugin_kit::sobel;

const ALPHA_EPSILON: f32 = 1.0e-6;
const HDR_LIMIT: f32 = f32::MAX / 16.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub levels: i32,
    /// UI percent, 0..100.
    pub band_softness: f64,
    /// UI percent, 0..300.
    pub saturation: f64,
    /// UI percent, 0..100.
    pub edge_threshold: f64,
    /// UI percent, 0..100.
    pub edge_softness: f64,
    pub ink_color: [f32; 3],
    /// UI percent, 0..100.
    pub amount: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            levels: 4,
            band_softness: 15.0,
            saturation: 120.0,
            edge_threshold: 25.0,
            edge_softness: 15.0,
            ink_color: [0.0; 3],
            amount: 100.0,
        }
    }
}

impl Settings {
    pub fn sanitized(self) -> Self {
        Self {
            levels: self.levels.clamp(2, 32),
            band_softness: finite_clamp(self.band_softness, 0.0, 100.0, 15.0),
            saturation: finite_clamp(self.saturation, 0.0, 300.0, 120.0),
            edge_threshold: finite_clamp(self.edge_threshold, 0.0, 100.0, 25.0),
            edge_softness: finite_clamp(self.edge_softness, 0.0, 100.0, 15.0),
            ink_color: self.ink_color.map(|v| finite_clamp_f32(v, 0.0, 1.0, 0.0)),
            amount: finite_clamp(self.amount, 0.0, 100.0, 100.0),
        }
    }
}

fn finite_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

fn finite_clamp_f32(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

fn finite_hdr(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-HDR_LIMIT, HDR_LIMIT)
    } else {
        0.0
    }
}

/// Sobel's one-pixel neighborhood is the complete input halo.
pub fn halo(_settings: Settings) -> i32 {
    1
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn band(l: f32, levels: i32, softness: f32) -> f32 {
    let l = if l.is_finite() {
        l.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let n1 = (levels - 1) as f32;
    let s = l * n1;
    let mut i = s.floor();
    if i > n1 - 1.0 {
        i = n1 - 1.0;
    }
    let f = s - i;
    let lo = i / n1;
    let hi = (i + 1.0) / n1;
    let soft = softness.clamp(0.0, 1.0);
    let t = if soft <= 0.0 {
        if f < 0.5 {
            0.0
        } else {
            1.0
        }
    } else {
        smoothstep(0.5 - soft * 0.5, 0.5 + soft * 0.5, f)
    };
    lo + (hi - lo) * t
}

fn ink_coverage(mag: f32, threshold: f32, softness: f32) -> f32 {
    let t = threshold.clamp(0.0, 1.0) * 8.0;
    let w = softness.clamp(0.0, 1.0) * 8.0 + 1.0e-4f32;
    smoothstep(t, t + w, mag)
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn shade(mut rgb: [f32; 3], banded_luma: f32, saturation: f32) -> [f32; 3] {
    let l = luma(rgb);
    if l > 1.0e-5 {
        let k = banded_luma / l;
        rgb[0] *= k;
        rgb[1] *= k;
        rgb[2] *= k;
    } else {
        rgb = [banded_luma; 3];
    }
    if saturation != 1.0 {
        let g = luma(rgb);
        for c in &mut rgb {
            *c = g + (*c - g) * saturation;
        }
    }
    rgb
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn finite_alpha(a: f32) -> f32 {
    if a.is_finite() {
        a.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn luma_plane(input: &Image, workers: usize) -> Vec<f32> {
    let mut plane = vec![0.; input.pixels.len()];
    for_each_row_chunk(&mut plane, input.width, workers, |first, rows| {
        for (out, p) in rows.iter_mut().zip(&input.pixels[first * input.width..]) {
            if finite_alpha(p[3]) > ALPHA_EPSILON {
                *out = finite_hdr(luma([finite_hdr(p[0]), finite_hdr(p[1]), finite_hdr(p[2])]));
            }
        }
    });
    plane
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn edges(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let mut x = 1;
    let two = _mm256_set1_ps(2.);
    while x + 8 < out.len() {
        let read = |line: &[f32], i: usize| unsafe { _mm256_loadu_ps(line[i..i + 8].as_ptr()) };
        let triple = |l, m, r| _mm256_add_ps(_mm256_add_ps(l, _mm256_mul_ps(two, m)), r);
        let tl = read(a, x - 1);
        let tr = read(a, x + 1);
        let bl = read(c, x - 1);
        let br = read(c, x + 1);
        let gx = _mm256_sub_ps(
            triple(tr, read(b, x + 1), br),
            triple(tl, read(b, x - 1), bl),
        );
        let gy = _mm256_sub_ps(triple(bl, read(c, x), br), triple(tl, read(a, x), tr));
        let mag = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy)));
        unsafe { _mm256_storeu_ps(out[x..x + 8].as_mut_ptr(), mag) };
        x += 8;
    }
    x
}

fn render_pixel(
    settings: Settings,
    luma_plane: &[f32],
    mag: f32,
    input: &Image,
    x: usize,
    y: usize,
) -> [f32; 4] {
    let s = settings;
    let idx = y * input.width + x;
    let source = input.pixels[idx];
    shade_pixel(s, source, luma_plane[idx], mag)
}

pub(crate) fn shade_pixel(s: Settings, source: [f32; 4], level: f32, mag: f32) -> [f32; 4] {
    let amount = (s.amount / 100.) as f32;
    let alpha = finite_alpha(source[3]);
    let mut color = shade(
        [
            finite_hdr(source[0]),
            finite_hdr(source[1]),
            finite_hdr(source[2]),
        ],
        band(level, s.levels, (s.band_softness / 100.0) as f32),
        (s.saturation / 100.0) as f32,
    );
    let threshold = (s.edge_threshold / 100.0) as f32;
    if threshold < 1.0 {
        let coverage = ink_coverage(mag, threshold, (s.edge_softness / 100.0) as f32);
        for (v, ink) in color.iter_mut().zip(s.ink_color) {
            *v = lerp(*v, ink, coverage);
        }
    }
    let effect_rgb = [
        finite_hdr(color[0]) * alpha,
        finite_hdr(color[1]) * alpha,
        finite_hdr(color[2]) * alpha,
    ];
    let mixed_rgb = if amount >= 1.0 {
        effect_rgb
    } else {
        let original = [
            finite_hdr(source[0]) * alpha,
            finite_hdr(source[1]) * alpha,
            finite_hdr(source[2]) * alpha,
        ];
        [
            finite_hdr(lerp(original[0], effect_rgb[0], amount)),
            finite_hdr(lerp(original[1], effect_rgb[1], amount)),
            finite_hdr(lerp(original[2], effect_rgb[2], amount)),
        ]
    };
    if alpha > ALPHA_EPSILON {
        [
            finite_hdr(mixed_rgb[0] / alpha),
            finite_hdr(mixed_rgb[1] / alpha),
            finite_hdr(mixed_rgb[2] / alpha),
            alpha,
        ]
    } else {
        [0.0, 0.0, 0.0, alpha]
    }
}

fn render_rect_at_with_workers(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    width: usize,
    height: usize,
    workers: usize,
) -> Image {
    if width == 0 || height == 0 {
        return Image::new(width, height, Vec::new());
    }
    if input.width == 0 || input.height == 0 {
        return Image::transparent(width, height);
    }
    let s = settings.sanitized();
    if s.amount == 0.0 {
        let mut out = vec![[0.0; 4]; width * height];
        for y in 0..height {
            for x in 0..width {
                let sx = output_origin.0 as i64 + x as i64 - input_origin.0 as i64;
                let sy = output_origin.1 as i64 + y as i64 - input_origin.1 as i64;
                if sx >= 0 && sy >= 0 && sx < input.width as i64 && sy < input.height as i64 {
                    out[y * width + x] = input.pixels[sy as usize * input.width + sx as usize]
                        .map(|value| if value.is_finite() { value } else { 0.0 });
                    out[y * width + x][3] =
                        finite_alpha(input.pixels[sy as usize * input.width + sx as usize][3]);
                }
            }
        }
        return Image::new(width, height, out);
    }
    let luma_plane = luma_plane(input, workers);
    let mut out = vec![[0.0f32; 4]; width * height];
    for_each_row_chunk(&mut out, width, workers, |row0, rows| {
        let w = input.width;
        let mut mags = vec![0.; w];
        for (local_y, row) in rows.chunks_mut(width).enumerate() {
            let y = row0 + local_y;
            let sy = output_origin.1 as i64 + y as i64 - input_origin.1 as i64;
            if !(0..input.height as i64).contains(&sy) {
                continue;
            }
            let sy = sy as usize;
            if ((s.edge_threshold / 100.) as f32) < 1.0 {
                #[cfg(target_arch = "x86_64")]
                let end = if std::is_x86_feature_detected!("avx2") {
                    let at = |y: usize| &luma_plane[y * w..(y + 1) * w];
                    // The first and last columns require clamping.
                    unsafe {
                        edges(
                            at(sy.saturating_sub(1)),
                            at(sy),
                            at((sy + 1).min(input.height - 1)),
                            &mut mags,
                        )
                    }
                } else {
                    1
                };
                #[cfg(not(target_arch = "x86_64"))]
                let end = 1;
                for x in std::iter::once(0).chain(end..w) {
                    mags[x] = sobel::magnitude(&luma_plane, w, input.height, x, sy);
                }
            }
            for (x, dst) in row.iter_mut().enumerate() {
                let sx = output_origin.0 as i64 + x as i64 - input_origin.0 as i64;
                if (0..w as i64).contains(&sx) {
                    *dst = render_pixel(s, &luma_plane, mags[sx as usize], input, sx as usize, sy);
                }
            }
        }
    });
    Image::new(width, height, out)
}

/// Render the full input frame.
pub fn render(settings: Settings, input: &Image) -> Image {
    render_rect_at(settings, input, (0, 0), (0, 0), input.width, input.height)
}

/// Render a rectangle in layer coordinates from an input tile with a one-pixel halo.
pub fn render_rect_at(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    width: usize,
    height: usize,
) -> Image {
    let workers = ae_plugin_kit::parallel::workers_for(
        width.saturating_mul(height),
        ae_plugin_kit::parallel::DEFAULT_MIN_ELEMENTS,
        ae_plugin_kit::parallel::DEFAULT_MAX_WORKERS,
    );
    render_rect_at_with_workers(
        settings,
        input,
        input_origin,
        output_origin,
        width,
        height,
        workers,
    )
}

/// Test helper: worker count partitions only independent output rows.
#[cfg(test)]
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    render_rect_at_with_workers(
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
mod tests {
    use super::*;
    use ae_plugin_kit::geometry::Region;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push(f(x, y));
            }
        }
        Image::new(w, h, pixels)
    }

    #[test]
    fn defaults_and_settings_are_sanitized() {
        let d = Settings::default();
        assert_eq!(
            (
                d.levels,
                d.band_softness,
                d.saturation,
                d.edge_threshold,
                d.edge_softness,
                d.amount
            ),
            (4, 15.0, 120.0, 25.0, 15.0, 100.0)
        );
        let s = Settings {
            levels: 100,
            band_softness: f64::NAN,
            saturation: 999.0,
            edge_threshold: -1.0,
            edge_softness: f64::INFINITY,
            ink_color: [f32::NAN, -2.0, 2.0],
            amount: f64::NAN,
        }
        .sanitized();
        assert_eq!(
            s,
            Settings {
                levels: 32,
                band_softness: 15.0,
                saturation: 300.0,
                edge_threshold: 0.0,
                edge_softness: 15.0,
                ink_color: [0.0, 0.0, 1.0],
                amount: 100.0
            }
        );
        assert_eq!(halo(d), 1);
    }

    #[test]
    fn amount_zero_is_identity_and_amount_one_hundred_is_effect() {
        let input = image(3, 1, |x, _| {
            [
                [0.7, 0.2, 0.1, 0.0],
                [0.8, 0.4, 0.2, 0.5],
                [f32::MAX, f32::MIN, f32::INFINITY, f32::NAN],
            ][x]
        });
        let out = render(
            Settings {
                amount: 0.0,
                ..Settings::default()
            },
            &input,
        );
        assert_eq!(out.pixels[0], input.pixels[0]);
        assert_eq!(out.pixels[1], input.pixels[1]);
        assert_eq!(out.pixels[2], [f32::MAX, f32::MIN, 0.0, 0.0]);
        let full = render(
            Settings {
                edge_threshold: 100.0,
                band_softness: 0.0,
                saturation: 100.0,
                ..Settings::default()
            },
            &image(1, 1, |_, _| [0.5, 0.5, 0.5, 1.0]),
        );
        assert!(full.pixels[0][0] != 0.5);
    }

    #[test]
    fn banding_uses_nearest_levels_and_source_softstep() {
        assert_eq!(band(0.0, 4, 0.0), 0.0);
        assert_eq!(band(0.5, 4, 0.0), 2.0 / 3.0);
        assert_eq!(band(1.0, 4, 0.0), 1.0);
        // The source applies smoothstep across the full gap at 100%; this is not identity.
        assert!((band(0.25, 4, 1.0) - 0.28125).abs() < 1e-6);
    }

    #[test]
    fn flat_field_has_no_ink_and_luma_ramp_has_sobel_ink() {
        let flat = image(5, 5, |_, _| [0.5, 0.5, 0.5, 1.0]);
        let ramp = image(5, 5, |x, _| {
            let v = x as f32 / 4.0;
            [v, v, v, 1.0]
        });
        let no_ink = Settings {
            edge_threshold: 100.0,
            edge_softness: 0.0,
            band_softness: 100.0,
            ..Settings::default()
        };
        let with_ink = Settings {
            edge_threshold: 0.0,
            ..no_ink
        };

        let flat_without_ink = render(no_ink, &flat);
        let flat_with_ink = render(with_ink, &flat);
        for (without, with) in flat_without_ink.pixels.iter().zip(flat_with_ink.pixels) {
            assert_eq!(&without[..3], &with[..3]);
        }

        let ramp_without_ink = render(no_ink, &ramp);
        let ramp_with_ink = render(with_ink, &ramp);
        assert!(ramp_without_ink.pixels[12][0] > 0.1);
        assert_eq!(&ramp_with_ink.pixels[12][..3], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn alpha_is_preserved_and_bad_hdr_values_become_finite() {
        let input = image(3, 2, |x, y| {
            [
                if x == 0 { f32::NAN } else { 1.0e30 },
                f32::INFINITY,
                -1.0e30,
                if y == 0 { 0.25 } else { f32::NAN },
            ]
        });
        let out = render(Settings::default(), &input);
        assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
        for (a, b) in input.pixels.iter().zip(out.pixels) {
            assert_eq!(b[3], finite_alpha(a[3]));
        }
    }

    #[test]
    fn actual_halo_crop_negative_origins_and_worker_count_are_stable() {
        let input = image(11, 9, |x, y| {
            [x as f32 / 10.0, y as f32 / 8.0, (x + y) as f32 / 20.0, 1.0]
        });
        let s = Settings::default();
        let full = render(s, &input);
        let tile = input.crop(Region {
            x: 2,
            y: 2,
            width: 7,
            height: 6,
        });
        let crop = render_rect_at(s, &tile, (2, 2), (3, 3), 5, 4);
        assert_eq!(
            crop,
            full.crop(Region {
                x: 3,
                y: 3,
                width: 5,
                height: 4
            })
        );
        let negative_origin = render_rect_at(s, &input, (-2, -2), (0, 0), 2, 2);
        assert_eq!(
            negative_origin,
            full.crop(Region {
                x: 2,
                y: 2,
                width: 2,
                height: 2
            })
        );
        assert_eq!(
            render_with_workers(s, &input, 1),
            render_with_workers(s, &input, 7)
        );
    }

    #[test]
    fn shared_sobel_keeps_source_grouping_and_clamped_edges() {
        let horizontal: Vec<f32> = (0..25).map(|i| (i % 5) as f32).collect();
        assert_eq!(sobel::gradient_clamped(&horizontal, 5, 5, 2, 2), [8.0, 0.0]);
        assert_eq!(sobel::gradient_clamped(&horizontal, 5, 5, 0, 2), [4.0, 0.0]);
    }
}
