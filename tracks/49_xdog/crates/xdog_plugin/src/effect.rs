//! XDoG line drawing, ported from `Sa_xdogMath.h` and `SaFilter.h`.

use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::for_each_row_chunk;

pub(crate) const K: f32 = 1.6;
const SIGMA_MIN: f32 = 0.1;
const SIGMA_MAX: f32 = 20.0;
const MAX_RADIUS: usize = 64;
pub(crate) const ALPHA_EPSILON: f32 = 1.0e-6;
const HDR_LIMIT: f32 = f32::MAX / 16.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub sigma: f32,
    /// UI percent, 0..100.
    pub tau: f64,
    /// UI percent, 0..200.
    pub epsilon: f64,
    pub phi: f32,
    pub ink_color: [f32; 3],
    pub paper_color: [f32; 3],
    /// UI percent, 0..100.
    pub paper_opacity: f64,
    /// UI percent, 0..100.
    pub amount: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            sigma: 1.0,
            tau: 97.0,
            epsilon: 72.0,
            phi: 18.0,
            ink_color: [0.0; 3],
            paper_color: [1.0; 3],
            paper_opacity: 100.0,
            amount: 100.0,
        }
    }
}

impl Settings {
    pub fn sanitized(self) -> Self {
        let finite_clamp = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            // The source clamps the already-downsampled sigma to 0.1..20.
            sigma: finite_clamp(self.sigma, SIGMA_MIN, SIGMA_MAX, 1.0),
            tau: finite_clamp_f64(self.tau, 0.0, 100.0, 97.0),
            epsilon: finite_clamp_f64(self.epsilon, 0.0, 200.0, 72.0),
            phi: finite_clamp(self.phi, 0.0, 200.0, 18.0),
            ink_color: self.ink_color.map(|v| finite_clamp(v, 0.0, 1.0, 0.0)),
            paper_color: self.paper_color.map(|v| finite_clamp(v, 0.0, 1.0, 1.0)),
            paper_opacity: finite_clamp_f64(self.paper_opacity, 0.0, 100.0, 100.0),
            amount: finite_clamp_f64(self.amount, 0.0, 100.0, 100.0),
        }
    }
}

fn finite_clamp_f64(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Gaussian support radius for the wider, `1.6 * sigma` blur.
pub fn halo(settings: Settings) -> i32 {
    let sigma = settings.sanitized().sigma * K;
    radius(sigma) as i32
}

fn radius(sigma: f32) -> usize {
    if sigma <= 0.0 || sigma.is_nan() {
        return 0;
    }
    ((sigma * 3.0).ceil() as usize).clamp(1, MAX_RADIUS)
}

pub(crate) fn kernel(sigma: f32) -> (Vec<f32>, usize) {
    let r = radius(sigma);
    if r == 0 {
        return (vec![1.0], 0);
    }
    // Preserve SaFilter's operation order: reciprocal of (2*sigma*sigma),
    // taps accumulated from -r through +r, then normalized by their sum.
    let inv2s2 = 1.0f32 / (2.0f32 * sigma * sigma);
    let mut weights = Vec::with_capacity(2 * r + 1);
    let mut sum = 0.0f32;
    for i in -(r as i32)..=(r as i32) {
        let x = i as f32;
        let w = ae_detmath::exp((-x * x * inv2s2) as f64) as f32;
        weights.push(w);
        sum += w;
    }
    let inv = 1.0 / sum;
    for w in &mut weights {
        *w *= inv;
    }
    (weights, r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn convolve(src: &[f32], weights: &[f32], out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    assert!(src.len() >= out.len() + weights.len() - 1);
    let mut x = 0;
    while x + 96 <= out.len() {
        let mut sums = [_mm256_setzero_ps(); 12];
        for (i, &k) in weights.iter().enumerate() {
            let weight = _mm256_set1_ps(k);
            for (j, sum) in sums.iter_mut().enumerate() {
                let v = unsafe { _mm256_loadu_ps(src.as_ptr().add(x + i + 8 * j)) };
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(weight, v));
            }
        }
        for (j, v) in sums.into_iter().enumerate() {
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(x + 8 * j), v) };
        }
        x += 96;
    }
    // Four independent vectors hide latency without regrouping taps.
    while x + 32 <= out.len() {
        let mut sums = [_mm256_setzero_ps(); 4];
        for (i, &k) in weights.iter().enumerate() {
            let weight = _mm256_set1_ps(k);
            for (j, sum) in sums.iter_mut().enumerate() {
                let v = unsafe { _mm256_loadu_ps(src.as_ptr().add(x + i + 8 * j)) };
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(weight, v));
            }
        }
        for (j, v) in sums.into_iter().enumerate() {
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(x + 8 * j), v) };
        }
        x += 32;
    }
    x
}

fn blur_h(src: &[f32], width: usize, height: usize, weights: &[f32], workers: usize) -> Vec<f32> {
    let mut dst = vec![0.0; src.len()];
    if width == 0 || height == 0 {
        return dst;
    }
    let r = weights.len() / 2;
    let padded_width = width + 2 * r;
    for_each_row_chunk(&mut dst, width, workers, |y0, rows| {
        let mut padded = vec![0.0f32; padded_width];
        for (local_y, out_row) in rows.chunks_mut(width).enumerate() {
            let src_row = &src[(y0 + local_y) * width..(y0 + local_y + 1) * width];
            padded[..r].fill(src_row[0]);
            padded[r..r + width].copy_from_slice(src_row);
            padded[r + width..].fill(src_row[width - 1]);
            #[cfg(target_arch = "x86_64")]
            let done = if std::is_x86_feature_detected!("avx2") {
                // The row includes both halos.
                unsafe { convolve(&padded, weights, out_row) }
            } else {
                0
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done = 0;
            for (tap, &weight) in weights.iter().enumerate() {
                for (out, &v) in out_row[done..].iter_mut().zip(&padded[done + tap..]) {
                    *out += weight * v;
                }
            }
        }
    });
    dst
}

fn blur(src: &[f32], width: usize, height: usize, sigma: f32, workers: usize) -> Vec<f32> {
    let (weights, _) = kernel(sigma);
    let tmp = blur_h(src, width, height, &weights, workers);
    ae_plugin_kit::imaging::blur_plane_v(&tmp, width, height, &weights, workers)
}

fn finite_hdr(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-HDR_LIMIT, HDR_LIMIT)
    } else {
        0.0
    }
}

pub(crate) fn threshold(u: f32, epsilon: f32, phi: f32) -> f32 {
    if u >= epsilon {
        return 1.0;
    }
    // tanh(x) = (exp(2x)-1)/(exp(2x)+1), evaluated through deterministic exp.
    let x = (phi * (u - epsilon)) as f64;
    let e = ae_detmath::exp(2.0 * x);
    let free = if e.is_finite() {
        (e - 1.0) / (e + 1.0)
    } else {
        1.0
    };
    (1.0 + free as f32).clamp(0.0, 1.0)
}

fn straight_to_premul(p: [f32; 4]) -> [f32; 4] {
    let a = if p[3].is_finite() {
        p[3].clamp(0.0, 1.0)
    } else {
        0.0
    };
    [
        finite_hdr(p[0]) * a,
        finite_hdr(p[1]) * a,
        finite_hdr(p[2]) * a,
        a,
    ]
}

fn premul_to_straight(p: [f32; 4]) -> [f32; 4] {
    let a = p[3].clamp(0.0, 1.0);
    if a > ALPHA_EPSILON {
        [p[0] / a, p[1] / a, p[2] / a, a]
    } else {
        [0.0, 0.0, 0.0, a]
    }
}

pub(crate) fn composite(effect: [f32; 4], source: [f32; 4], amount: f32) -> [f32; 4] {
    let mut mixed = effect;
    if amount < 1.0 {
        let original = straight_to_premul(source);
        for c in 0..4 {
            // Match sa_lerpf(a, b, t): a + (b - a) * t.
            mixed[c] = finite_hdr(original[c] + (effect[c] - original[c]) * amount);
        }
    }
    premul_to_straight(mixed)
}

fn effect_pixels(settings: Settings, input: &Image, workers: usize) -> Vec<[f32; 4]> {
    let s = settings.sanitized();
    let count = input.width * input.height;
    let mut luma = vec![0.0f32; count];
    if input.width != 0 {
        for_each_row_chunk(&mut luma, input.width, workers, |y0, rows| {
            for (dy, row) in rows.chunks_mut(input.width).enumerate() {
                let y = y0 + dy;
                let src = &input.pixels[y * input.width..(y + 1) * input.width];
                for (value, p) in row.iter_mut().zip(src) {
                    let a = if p[3].is_finite() {
                        p[3].clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    if a > ALPHA_EPSILON {
                        let rr = finite_hdr(p[0]);
                        let gg = finite_hdr(p[1]);
                        let bb = finite_hdr(p[2]);
                        *value = finite_hdr(0.2126 * rr + 0.7152 * gg + 0.0722 * bb);
                    }
                }
            }
        });
    }
    let g1 = blur(&luma, input.width, input.height, s.sigma, workers);
    let g2 = blur(&luma, input.width, input.height, s.sigma * K, workers);
    let tau = (s.tau / 100.0) as f32;
    let epsilon = (s.epsilon / 100.0) as f32;
    let opacity = (s.paper_opacity / 100.0) as f32;
    let paper_premul = s.paper_color.map(|c| c * opacity);
    let mut out = vec![[0.0f32; 4]; count];
    if input.width != 0 {
        for_each_row_chunk(&mut out, input.width, workers, |y0, rows| {
            for (dy, row) in rows.chunks_mut(input.width).enumerate() {
                let y = y0 + dy;
                let start = y * input.width;
                for (x, pixel) in row.iter_mut().enumerate() {
                    let i = start + x;
                    let response = finite_hdr((1.0 + tau) * g1[i] - tau * g2[i]);
                    let free = threshold(response, epsilon, s.phi);
                    let ink = 1.0 - free;
                    let alpha = (ink + opacity * (1.0 - ink)).clamp(0.0, 1.0);
                    *pixel = [
                        s.ink_color[0] * ink + paper_premul[0] * (1.0 - ink),
                        s.ink_color[1] * ink + paper_premul[1] * (1.0 - ink),
                        s.ink_color[2] * ink + paper_premul[2] * (1.0 - ink),
                        alpha,
                    ];
                }
            }
        });
    }
    out
}

/// Render the full input frame.
pub fn render(settings: Settings, input: &Image) -> Image {
    render_region_at(
        settings,
        input,
        Region::full(input.width, input.height),
        (0, 0),
    )
}

/// Render the full input frame. Worker count only partitions the final rows;
/// all blur reductions keep the source tap order.
#[cfg(test)]
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    render_region_workers(
        settings,
        input,
        Region::full(input.width, input.height),
        (0, 0),
        workers,
    )
}

/// Render a rectangle from an input tile whose top-left is at `origin` in
/// layer coordinates. The caller supplies a tile with at least `halo(settings)`
/// pixels around the requested region (where the layer bounds allow it).
pub fn render_region_at(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
) -> Image {
    let workers = ae_plugin_kit::parallel::workers_for(
        region.width.saturating_mul(region.height),
        ae_plugin_kit::parallel::DEFAULT_MIN_ELEMENTS,
        ae_plugin_kit::parallel::DEFAULT_MAX_WORKERS,
    );
    render_region_workers(settings, input, region, origin, workers)
}

/// Render an output rectangle in layer coordinates. Output samples beyond the
/// checked-out input rectangle use the nearest edge response, while the source
/// pixel blended there is transparent black. This preserves in-bounds filters
/// and gives a deterministic result for the source's undefined exterior.
pub fn render_rect_at(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    width: usize,
    height: usize,
) -> Image {
    if width == 0 || height == 0 {
        return Image::new(width, height, Vec::new());
    }
    if input.width == 0 || input.height == 0 {
        return Image::transparent(width, height);
    }
    let s = settings.sanitized();
    let rel_x = output_origin.0 as i64 - input_origin.0 as i64;
    let rel_y = output_origin.1 as i64 - input_origin.1 as i64;
    if rel_x >= 0
        && rel_y >= 0
        && rel_x + width as i64 <= input.width as i64
        && rel_y + height as i64 <= input.height as i64
    {
        return render_region_at(
            s,
            input,
            Region {
                x: rel_x as usize,
                y: rel_y as usize,
                width,
                height,
            },
            input_origin,
        );
    }
    let amount = (s.amount / 100.0) as f32;
    let workers = ae_plugin_kit::parallel::workers_for(
        width.saturating_mul(height),
        ae_plugin_kit::parallel::DEFAULT_MIN_ELEMENTS,
        ae_plugin_kit::parallel::DEFAULT_MAX_WORKERS,
    );
    let effect = if amount > 0.0 {
        Some(effect_pixels(s, input, workers))
    } else {
        None
    };
    let mut out = vec![[0.0f32; 4]; width * height];
    for y in 0..height {
        let ay = output_origin.1 as i64 + y as i64;
        for x in 0..width {
            let ax = output_origin.0 as i64 + x as i64;
            let sx = ax - input_origin.0 as i64;
            let sy = ay - input_origin.1 as i64;
            let dst = y * width + x;
            if sx >= 0 && sy >= 0 && sx < input.width as i64 && sy < input.height as i64 {
                let idx = sy as usize * input.width + sx as usize;
                out[dst] = if let Some(effect) = effect.as_ref() {
                    composite(effect[idx], input.pixels[idx], amount)
                } else {
                    input.pixels[idx].map(|v| if v.is_finite() { v } else { 0.0 })
                };
            } else {
                let Some(effect) = effect.as_ref() else {
                    out[dst] = [0.0; 4];
                    continue;
                };
                let cx = sx.clamp(0, input.width as i64 - 1) as usize;
                let cy = sy.clamp(0, input.height as i64 - 1) as usize;
                out[dst] = composite(effect[cy * input.width + cx], [0.0; 4], amount);
            }
        }
    }
    Image::new(width, height, out)
}

fn render_region_workers(
    settings: Settings,
    input: &Image,
    region: Region,
    _origin: (i32, i32),
    workers: usize,
) -> Image {
    let r = region.clipped(input.width, input.height);
    if r.is_empty() || input.width == 0 || input.height == 0 {
        return Image::new(r.width, r.height, Vec::new());
    }
    let s = settings.sanitized();
    // Preserve hidden RGB and every finite bit-pattern for Amount=0.
    if s.amount == 0.0 {
        let mut identity = input.crop(r);
        for pixel in &mut identity.pixels {
            for component in pixel {
                if !component.is_finite() {
                    *component = 0.0;
                }
            }
        }
        return identity;
    }
    let effects = effect_pixels(s, input, workers);
    let mut out = vec![[0.0f32; 4]; r.width * r.height];
    let amount = (s.amount / 100.0) as f32;
    for_each_row_chunk(&mut out, r.width, workers, |row0, rows| {
        for (local_y, row) in rows.chunks_mut(r.width).enumerate() {
            let y = r.y + row0 + local_y;
            for (local_x, dst) in row.iter_mut().enumerate() {
                let x = r.x + local_x;
                let idx = y * input.width + x;
                *dst = composite(effects[idx], input.pixels[idx], amount);
            }
        }
    });
    Image::new(r.width, r.height, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_blur(src: &[f32], width: usize, height: usize, sigma: f32) -> Vec<f32> {
        let (weights, r) = kernel(sigma);
        let mut horizontal = vec![0.0f32; src.len()];
        for y in 0..height {
            let row = y * width;
            for i in -(r as isize)..=(r as isize) {
                let weight = weights[(i + r as isize) as usize];
                for x in 0..width {
                    let sx = (x as isize + i).clamp(0, width.saturating_sub(1) as isize) as usize;
                    horizontal[row + x] += weight * src[row + sx];
                }
            }
        }
        let mut output = vec![0.0f32; src.len()];
        for y in 0..height {
            for i in -(r as isize)..=(r as isize) {
                let weight = weights[(i + r as isize) as usize];
                let sy = (y as isize + i).clamp(0, height.saturating_sub(1) as isize) as usize;
                for x in 0..width {
                    output[y * width + x] += weight * horizontal[sy * width + x];
                }
            }
        }
        output
    }

    fn legacy_render(settings: Settings, input: &Image) -> Image {
        let s = settings.sanitized();
        let mut luma = vec![0.0f32; input.width * input.height];
        for (i, p) in input.pixels.iter().enumerate() {
            let a = if p[3].is_finite() {
                p[3].clamp(0.0, 1.0)
            } else {
                0.0
            };
            if a > ALPHA_EPSILON {
                let rr = finite_hdr(p[0]);
                let gg = finite_hdr(p[1]);
                let bb = finite_hdr(p[2]);
                luma[i] = finite_hdr(0.2126 * rr + 0.7152 * gg + 0.0722 * bb);
            }
        }
        let g1 = legacy_blur(&luma, input.width, input.height, s.sigma);
        let g2 = legacy_blur(&luma, input.width, input.height, s.sigma * K);
        let tau = (s.tau / 100.0) as f32;
        let epsilon = (s.epsilon / 100.0) as f32;
        let opacity = (s.paper_opacity / 100.0) as f32;
        let paper_premul = s.paper_color.map(|c| c * opacity);
        let amount = (s.amount / 100.0) as f32;
        let mut output = vec![[0.0f32; 4]; input.pixels.len()];
        for i in 0..output.len() {
            let response = finite_hdr((1.0 + tau) * g1[i] - tau * g2[i]);
            let free = threshold(response, epsilon, s.phi);
            let ink = 1.0 - free;
            let alpha = (ink + opacity * (1.0 - ink)).clamp(0.0, 1.0);
            let effect = [
                s.ink_color[0] * ink + paper_premul[0] * (1.0 - ink),
                s.ink_color[1] * ink + paper_premul[1] * (1.0 - ink),
                s.ink_color[2] * ink + paper_premul[2] * (1.0 - ink),
                alpha,
            ];
            output[i] = composite(effect, input.pixels[i], amount);
        }
        Image::new(input.width, input.height, output)
    }

    fn assert_same_bits(actual: &Image, expected: &Image) {
        assert_eq!(
            (actual.width, actual.height),
            (expected.width, expected.height)
        );
        for (i, (actual, expected)) in actual.pixels.iter().zip(&expected.pixels).enumerate() {
            for channel in 0..4 {
                assert_eq!(
                    actual[channel].to_bits(),
                    expected[channel].to_bits(),
                    "pixel {i}, channel {channel}"
                );
            }
        }
    }

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push(f(x, y));
            }
        }
        Image::new(w, h, pixels)
    }

    fn assert_finite(img: &Image) {
        assert!(img.pixels.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn source_defaults_and_halo_follow_original_constants() {
        let s = Settings::default();
        assert_eq!((s.sigma, s.tau, s.epsilon, s.phi), (1.0, 97.0, 72.0, 18.0));
        assert_eq!(halo(s), 5); // ceil(3 * (1.6 * 1.0))
        assert_eq!(halo(Settings { sigma: 20.0, ..s }), 64);
        assert_eq!(
            halo(Settings {
                sigma: f32::NAN,
                ..s
            }),
            5
        );
    }

    #[test]
    fn amount_zero_is_exact_identity_including_hidden_rgb() {
        let img = image(3, 2, |x, y| {
            [
                x as f32 + 0.125,
                -2.0 - y as f32,
                4.0,
                if x == 0 { 0.0 } else { 0.5 },
            ]
        });
        let s = Settings {
            amount: 0.0,
            ..Settings::default()
        };
        assert_eq!(render(s, &img), img);
        let crop = render_region_at(
            s,
            &img,
            Region {
                x: 1,
                y: 0,
                width: 2,
                height: 2,
            },
            (-8, 13),
        );
        assert_eq!(
            crop,
            img.crop(Region {
                x: 1,
                y: 0,
                width: 2,
                height: 2
            })
        );
        let nonfinite = image(1, 1, |_, _| [f32::NAN, f32::INFINITY, 3.0, 0.0]);
        assert_eq!(render(s, &nonfinite).pixels[0], [0.0, 0.0, 3.0, 0.0]);
    }

    #[test]
    fn flat_bright_field_is_paper_and_dark_field_is_ink() {
        let bright = image(9, 7, |_, _| [1.0, 1.0, 1.0, 1.0]);
        let dark = image(9, 7, |_, _| [0.0, 0.0, 0.0, 1.0]);
        let white = render(Settings::default(), &bright);
        let black = render(Settings::default(), &dark);
        assert!(white.pixels.iter().all(|p| p[0] > 0.99 && p[3] == 1.0));
        assert!(black.pixels.iter().all(|p| p[0] < 0.01 && p[3] == 1.0));
    }

    #[test]
    fn phi_zero_is_source_paper_branch_below_threshold() {
        let dark = image(4, 4, |_, _| [0.0, 0.0, 0.0, 1.0]);
        let out = render(
            Settings {
                phi: 0.0,
                ..Settings::default()
            },
            &dark,
        );
        assert!(out.pixels.iter().all(|p| *p == [1.0, 1.0, 1.0, 1.0]));
        assert_eq!(threshold(0.72, 0.72, 18.0), 1.0);
        assert_eq!(threshold(-10.0, 0.72, 0.0), 1.0);
        let soft = threshold(0.5, 0.72, 18.0);
        assert!(soft > 0.0 && soft < 1.0, "soft-band free coverage={soft}");
        assert_eq!(threshold(0.8, 0.72, 18.0), 1.0);
    }

    #[test]
    fn transparent_rgb_does_not_create_luma_edges_but_ink_can_raise_alpha() {
        let transparent = image(7, 5, |x, _| [if x < 3 { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0]);
        let out = render(Settings::default(), &transparent);
        assert!(out.pixels.iter().all(|p| p[3].is_finite()));
        assert!(out.pixels.iter().any(|p| p[3] > 0.9));
        assert!(out.pixels.iter().all(|p| p[0] == 0.0));
    }

    #[test]
    fn premultiplied_amount_blend_and_paper_opacity_are_bounded() {
        let img = image(5, 5, |_, _| [0.25, 0.5, 0.75, 0.4]);
        let s = Settings {
            amount: 45.0,
            paper_opacity: 30.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_finite(&out);
        assert!(out.pixels.iter().all(|p| (0.0..=1.0).contains(&p[3])));
    }

    #[test]
    fn nonfinite_and_extreme_hdr_inputs_and_settings_stay_finite() {
        let img = image(8, 6, |x, y| match (x + y) % 4 {
            0 => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
            1 => [f32::MAX, -f32::MAX, 3.0e30, 1.0],
            _ => [x as f32 * 2.0, y as f32 * 3.0, 0.5, 0.5],
        });
        let s = Settings {
            sigma: f32::INFINITY,
            tau: f64::NAN,
            epsilon: f64::INFINITY,
            phi: f32::NAN,
            ink_color: [f32::NAN, -2.0, 2.0],
            paper_color: [f32::INFINITY, 0.5, 0.25],
            paper_opacity: f64::NAN,
            amount: 80.0,
        };
        assert_finite(&render(s, &img));
    }

    #[test]
    fn worker_counts_are_bit_identical() {
        let img = image(53, 37, |x, y| {
            let v = ((x * 37 + y * 19 + x * y * 3) % 101) as f32 / 100.0;
            [
                v,
                (v * 0.7).min(1.0),
                1.0 - v,
                if (x + y) % 7 == 0 { 0.0 } else { 1.0 },
            ]
        });
        let s = Settings::default();
        let expected = render_with_workers(s, &img, 1);
        for workers in [0, 2, 3, 8, 64] {
            assert_eq!(
                render_with_workers(s, &img, workers),
                expected,
                "workers={workers}"
            );
        }
    }

    #[test]
    fn tap_major_parallel_blur_and_render_match_legacy_bits_at_clamped_borders() {
        let img = image(9, 5, |x, y| {
            let signed_zero = if (x + y) % 2 == 0 { 0.0 } else { -0.0 };
            let v = if x == 0 || x == 8 || y == 0 || y == 4 {
                signed_zero
            } else {
                ((x * 13 + y * 7) % 23) as f32 / 22.0
            };
            [v, -v, signed_zero, if (x + y) % 6 == 0 { 0.0 } else { 1.0 }]
        });
        let settings = Settings {
            sigma: 20.0,
            amount: 43.0,
            paper_opacity: 61.0,
            ..Settings::default()
        };
        assert_same_bits(
            &render_with_workers(settings, &img, 3),
            &legacy_render(settings, &img),
        );
    }

    #[test]
    fn cropped_halo_tile_at_nonzero_origin_matches_full_render() {
        let img = image(47, 39, |x, y| {
            let v = ((x * 11 + y * 17 + x * y) % 97) as f32 / 96.0;
            [v, v * 0.8, 1.0 - v, 1.0]
        });
        let s = Settings {
            sigma: 2.25,
            ..Settings::default()
        };
        let full = render(s, &img);
        let wanted = Region {
            x: 13,
            y: 9,
            width: 12,
            height: 11,
        };
        let h = halo(s) as usize;
        let tile_x = wanted.x.saturating_sub(h);
        let tile_y = wanted.y.saturating_sub(h);
        let tile_right = (wanted.x + wanted.width + h).min(img.width);
        let tile_bottom = (wanted.y + wanted.height + h).min(img.height);
        let tile_rect = Region {
            x: tile_x,
            y: tile_y,
            width: tile_right - tile_x,
            height: tile_bottom - tile_y,
        };
        let tile = img.crop(tile_rect);
        let actual = render_region_at(
            s,
            &tile,
            Region {
                x: wanted.x - tile_x,
                y: wanted.y - tile_y,
                width: wanted.width,
                height: wanted.height,
            },
            (tile_x as i32, tile_y as i32),
        );
        assert_eq!(actual, full.crop(wanted));
    }

    #[test]
    fn expanded_output_uses_transparent_black_and_in_bounds_matches_region() {
        let img = image(13, 11, |x, y| {
            let v = ((x * 5 + y * 7) % 19) as f32 / 18.0;
            [v, v, v, 1.0]
        });
        let s = Settings::default();
        let full = render(s, &img);
        let inner = render_rect_at(s, &img, (-20, 30), (-17, 32), 6, 5);
        assert_eq!(
            inner,
            full.crop(Region {
                x: 3,
                y: 2,
                width: 6,
                height: 5
            })
        );

        let expanded = render_rect_at(s, &img, (-20, 30), (-22, 28), 17, 15);
        assert_eq!((expanded.width, expanded.height), (17, 15));
        assert_finite(&expanded);
        // Out-of-input pixels use the nearest edge response and transparent
        // black as the source for Amount blending.
        assert!(expanded.pixels.iter().any(|p| p[3] > 0.9));
        assert_eq!(
            expanded.crop(Region {
                x: 2,
                y: 2,
                width: 13,
                height: 11
            }),
            full
        );

        let partial = Settings { amount: 43.0, ..s };
        let straddling = render_rect_at(partial, &img, (-20, 30), (-21, 29), 15, 13);
        assert_eq!(
            straddling.crop(Region {
                x: 1,
                y: 1,
                width: 13,
                height: 11
            }),
            render(partial, &img)
        );
        let full_effect = render(
            Settings {
                amount: 100.0,
                ..partial
            },
            &img,
        );
        assert_eq!(straddling.pixels[0][0], full_effect.pixels[0][0]);
        assert_eq!(straddling.pixels[0][3], full_effect.pixels[0][3] * 0.43);

        let identity = render_rect_at(
            Settings { amount: 0.0, ..s },
            &img,
            (-20, 30),
            (-22, 28),
            17,
            15,
        );
        assert!(identity.pixels.iter().take(2 * 17).all(|p| *p == [0.0; 4]));
        assert_eq!(
            identity.crop(Region {
                x: 2,
                y: 2,
                width: 13,
                height: 11
            }),
            img
        );
    }

    #[test]
    fn radius_clamps_at_filter_limit_and_sanitization_is_total() {
        let s = Settings {
            sigma: 1.0e20,
            tau: f64::NEG_INFINITY,
            epsilon: f64::NAN,
            phi: f32::INFINITY,
            amount: -3.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.sigma, 20.0);
        assert_eq!(s.tau, 97.0);
        assert_eq!(s.epsilon, 72.0);
        assert_eq!(s.phi, 18.0);
        assert_eq!(s.amount, 0.0);
        assert_eq!(
            halo(Settings {
                sigma: 20.0,
                ..Settings::default()
            }),
            64
        );
        assert_eq!(
            halo(Settings {
                sigma: 0.025,
                ..Settings::default()
            }),
            1
        );
    }
}
