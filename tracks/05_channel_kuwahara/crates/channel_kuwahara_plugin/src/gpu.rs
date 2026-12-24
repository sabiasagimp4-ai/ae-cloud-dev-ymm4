//! GPU mode for Channel Kuwahara: Circle and Anisotropic windows (the
//! eight-sector filter, one pass per channel) run on the GPU through
//! `ae_kuwahara::sector_gpu`, edge directions included. Square windows
//! (summed-area table, already fast) stay on the CPU. f32 on the GPU
//! instead of f64: accepted bound max |Δ| <= 1 % of full scale (tests).
//! Any GPU failure or `ONMK_NO_GPU` falls back to the CPU reference.

use ae_kuwahara::sector::{tensor_radius, Window};
use ae_kuwahara::sector_gpu::{sectors, Pass, ShapeSource, NO_WINDOW};
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::{finite_or_zero, Image};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

use crate::effect::{self, compose, premultiplied, straight, Settings};

pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    try_gpu(settings, input, region)
        .unwrap_or_else(|| effect::render_region(settings, input, region))
}

pub fn try_gpu(settings: Settings, input: &Image, region: Region) -> Option<Image> {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let region = region.clipped(w, h);
    let (rw, rh) = (region.width, region.height);
    let active: Vec<usize> = (0..3).filter(|&c| s.size(c) > 0.0).collect();
    if region.is_empty() || active.is_empty() || s.window == Window::Square {
        return None;
    }
    ae_gpu::run(rw * rh, ae_gpu::DEFAULT_MIN_PIXELS, |gpu| {
        let workers = workers_for(
            input.pixels.len().saturating_mul(16),
            DEFAULT_MIN_ELEMENTS,
            DEFAULT_MAX_WORKERS,
        );
        let ds = s.stretch();
        let oriented = s.window == Window::Anisotropic;
        let mut values = vec![[0.0f32; 4]; w * h];
        for_each_row_chunk(&mut values, w, workers, |first_row, chunk| {
            let start = first_row * w;
            for (j, v) in chunk.iter_mut().enumerate() {
                *v = premultiplied(s.space, input.pixels[start + j]).map(|x| x as f32);
            }
        });
        // edge directions come from premultiplied straight R G B
        let mut rgb = Vec::new();
        if oriented {
            rgb = vec![[0.0f32; 4]; w * h];
            for_each_row_chunk(&mut rgb, w, workers, |first_row, chunk| {
                let start = first_row * w;
                for (j, v) in chunk.iter_mut().enumerate() {
                    let p = input.pixels[start + j];
                    let a = finite_or_zero(p[3]).max(0.0) as f64;
                    let f = |c: usize| (finite_or_zero(p[c]) as f64 * a) as f32;
                    *v = [f(0), f(1), f(2), 0.0];
                }
            });
        }
        let size_maps: Vec<Vec<f32>> = active
            .iter()
            .map(|&c| {
                if oriented {
                    vec![s.size(c) as f32; rw * rh]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let passes: Vec<Pass> = active
            .iter()
            .zip(&size_maps)
            .map(|(&c, sizes)| {
                let mut qw = [0.0f32; 3];
                qw[c] = 1.0;
                let shape = if oriented {
                    ShapeSource::Oriented {
                        sizes,
                        rgb: Some(&rgb),
                        radius: tensor_radius(s.downsample.max()),
                        binned: true,
                    }
                } else {
                    ShapeSource::Uniform([s.size(c) as f32, 1.0, 0.0, 0.0])
                };
                Pass { qw, shape }
            })
            .collect();
        let ms = sectors(
            gpu,
            w,
            h,
            (region.x, region.y, rw, rh),
            &values,
            s.sharpness,
            ds,
            &passes,
        )?;
        let mut out = vec![[0.0f32; 4]; rw * rh];
        for_each_row_chunk(&mut out, rw, workers, |first_row, chunk| {
            for (k, o) in chunk.iter_mut().enumerate() {
                let j = first_row * rw + k;
                let (x, y) = (region.x + j % rw, region.y + j / rw);
                let p = input.pixels[y * w + x];
                let visible = finite_or_zero(p[3]) > TRANSPARENT_EPSILON;
                let mut filtered = [None; 3];
                for (pi, &c) in active.iter().enumerate() {
                    let m = ms[pi][j];
                    if m[3] != NO_WINDOW {
                        filtered[c] = Some(straight(m[c], m[3], visible));
                    }
                }
                *o = compose(&s, p, filtered);
            }
        });
        Some(Image::new(rw, rh, out))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect::ColorSpace;

    fn frame(w: usize, h: usize) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let n = (((x * 7919 + y * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.15;
                let r = (0.5 + 0.5 * (fx * 13.0 + fy * 3.0).sin() + n).clamp(0.0, 1.0);
                let g = (0.5 + 0.5 * (fy * 9.0 - fx * 5.0).cos() - n).clamp(0.0, 1.0);
                let b = ((x / 64 + y / 64) % 2) as f32 * 0.6 + 0.2 * fx;
                let a = if (x / 200 + y / 150) % 5 == 0 {
                    0.0
                } else if x % 97 < 10 {
                    0.5
                } else {
                    1.0
                };
                px.push([r, g, b, a]);
            }
        }
        Image::new(w, h, px)
    }

    #[test]
    fn gpu_matches_cpu_within_tolerance() {
        let img = frame(1920, 1080);
        let full = Region::full(1920, 1080);
        for (window, space, scale) in [
            (Window::Circle, ColorSpace::Rgb, 1.0),
            (Window::Circle, ColorSpace::Lab, 2.0),
            (Window::Anisotropic, ColorSpace::Rgb, 1.0),
            (Window::Anisotropic, ColorSpace::YCbCr, 2.0),
        ] {
            let s = Settings {
                window,
                space,
                scale,
                ..Settings::default()
            };
            let Some(gpu) = try_gpu(s, &img, full) else {
                eprintln!("no GPU; skipping");
                return;
            };
            let st = stats(&gpu.pixels, &effect::render(s, &img).pixels);
            eprintln!("{window:?} {space:?} scale={scale}: {st}");
            assert!(st.0 <= 0.01, "{st:?}");
        }
        let s = Settings {
            window: Window::Anisotropic,
            ..Settings::default()
        };
        let r = Region {
            x: 300,
            y: 200,
            width: 900,
            height: 500,
        };
        let a = try_gpu(s, &img, r).expect("gpu");
        let st = stats(&a.pixels, &effect::render_region(s, &img, r).pixels);
        eprintln!("region: {st}");
        assert!(st.0 <= 0.01);
    }

    #[test]
    #[ignore]
    fn zz_gpu_bench() {
        let img = frame(1920, 1080);
        for window in [Window::Circle, Window::Anisotropic] {
            let s = Settings {
                window,
                ..Settings::default()
            };
            let _ = render(s, &img);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let _ = render(s, &img);
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            let t = std::time::Instant::now();
            let cpu = effect::render(s, &img);
            let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
            let st = stats(&render(s, &img).pixels, &cpu.pixels);
            eprintln!("ZZGPU {window:?} gpu {best:.1}ms cpu {cpu_ms:.1}ms {st}");
        }
    }

    #[derive(Debug)]
    struct St(f64, f64, usize);
    impl std::fmt::Display for St {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(
                f,
                "max|Δ| {:.3e} ({:.3} LSB) RMSE {:.3e} 8bit-diff px {}",
                self.0,
                self.0 * 255.0,
                self.1,
                self.2
            )
        }
    }
    fn stats(a: &[[f32; 4]], b: &[[f32; 4]]) -> St {
        let (mut m, mut ss, mut d8) = (0.0f64, 0.0f64, 0usize);
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
        for (x, y) in a.iter().zip(b) {
            let mut differs = false;
            for c in 0..4 {
                let d = (x[c] - y[c]) as f64;
                m = m.max(d.abs());
                ss += d * d;
                differs |= q(x[c]) != q(y[c]);
            }
            d8 += differs as usize;
        }
        St(m, (ss / (a.len() * 4) as f64).sqrt(), d8)
    }
}
