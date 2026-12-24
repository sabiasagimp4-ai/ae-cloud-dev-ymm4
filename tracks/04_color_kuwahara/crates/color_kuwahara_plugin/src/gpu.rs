//! GPU mode for Color Kuwahara: the Circle and Anisotropic windows (the
//! eight-sector filter) run on the GPU through
//! `ae_kuwahara::sector_gpu`; the size map and the edge directions are
//! size map on the CPU as in `effect.rs`, edge directions on the GPU. Square windows (one
//! summed-area table, already fast) and the size-map view stay on the
//! CPU. f32 on the GPU instead of f64: not bit-identical, accepted
//! bound max |Δ| <= 1 % of full scale (see the tests). Any GPU failure
//! or `ONMK_NO_GPU` falls back to the CPU reference.

use ae_kuwahara::sector::{tensor_radius, CircleKernels, Window};
use ae_kuwahara::sector_gpu::{sectors, Pass, ShapeSource, NO_WINDOW};
use ae_plugin_kit::alpha::unpremultiply;
use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::{finite_or_zero, Image};
use ae_plugin_kit::parallel::for_each_row_chunk;

use crate::effect::{self, channels, size_map_region, workers, Settings, View};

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
    if region.is_empty() || s.view == View::SizeMap || s.window == Window::Square {
        return None;
    }
    ae_gpu::run(rw * rh, ae_gpu::DEFAULT_MIN_PIXELS, |gpu| {
        let workers = workers(input);
        let ds = s.stretch();
        let sizes = size_map_region(&s, input, region, workers);
        let mut values = vec![[0.0f32; 4]; w * h];
        for_each_row_chunk(&mut values, w, workers, |first_row, chunk| {
            let start = first_row * w;
            for (j, v) in chunk.iter_mut().enumerate() {
                let c = channels(input.pixels[start + j]);
                *v = [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32];
            }
        });
        let circles: Vec<f32>;
        let shape = if s.window == Window::Anisotropic {
            ShapeSource::Oriented {
                sizes: &sizes,
                rgb: None,
                radius: tensor_radius(s.downsample.max()),
                binned: false,
            }
        } else {
            let k = CircleKernels::new(s.max_size() as f64, ds);
            let mut c = vec![0.0f32; rw * rh];
            for_each_row_chunk(&mut c, rw, workers, |first_row, chunk| {
                let start = first_row * rw;
                for (j, v) in chunk.iter_mut().enumerate() {
                    let r = k.binned_radius(sizes[start + j] as f64).unwrap_or(0.0);
                    *v = r as f32;
                }
            });
            circles = c;
            ShapeSource::Circles(&circles)
        };
        let pass = Pass {
            qw: [0.2126, 0.7152, 0.0722],
            shape,
        };
        let m = sectors(
            gpu,
            w,
            h,
            (region.x, region.y, rw, rh),
            &values,
            s.sharpness,
            ds,
            &[pass],
        )?
        .pop()?;
        let out = m
            .iter()
            .enumerate()
            .map(|(j, &m)| {
                if m[3] == NO_WINDOW {
                    let (x, y) = (region.x + j % rw, region.y + j / rw);
                    input.pixels[y * w + x].map(finite_or_zero)
                } else {
                    unpremultiply(m)
                }
            })
            .collect();
        Some(Image::new(rw, rh, out))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn settings(window: Window, scale: f32, sharpness: u32) -> Settings {
        Settings {
            window,
            scale,
            sharpness,
            ..Settings::default()
        }
    }

    #[test]
    fn gpu_matches_cpu_within_tolerance() {
        let img = frame(1920, 1080);
        let full = Region::full(1920, 1080);
        for (win, scale, k) in [
            (Window::Circle, 1.0, 4),
            (Window::Circle, 2.5, 8),
            (Window::Anisotropic, 1.0, 4),
            (Window::Anisotropic, 2.0, 12),
        ] {
            let s = settings(win, scale, k);
            let Some(gpu) = try_gpu(s, &img, full) else {
                eprintln!("no GPU; skipping");
                return;
            };
            let cpu = effect::render(s, &img);
            let st = stats(&gpu.pixels, &cpu.pixels);
            eprintln!("{win:?} scale={scale} k={k}: {st}");
            assert!(st.0 <= 0.01, "{st:?}");
        }
        // a region render equals the same pixels of the full one (GPU)
        let s = settings(Window::Anisotropic, 1.0, 4);
        let r = Region {
            x: 300,
            y: 200,
            width: 900,
            height: 500,
        };
        let a = try_gpu(s, &img, r).expect("gpu");
        let b = effect::render_region(s, &img, r);
        let st = stats(&a.pixels, &b.pixels);
        eprintln!("region: {st}");
        assert!(st.0 <= 0.01);
    }

    #[test]
    #[ignore]
    fn zz_gpu_bench() {
        let img = frame(1920, 1080);
        for win in [Window::Circle, Window::Anisotropic] {
            let s = settings(win, 1.0, Settings::default().sharpness);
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
            eprintln!("ZZGPU {win:?} gpu {best:.1}ms cpu {cpu_ms:.1}ms {st}");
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
