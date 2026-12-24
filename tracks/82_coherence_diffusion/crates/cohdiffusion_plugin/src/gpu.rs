//! GPU implementation of CohDiffusion using the shared AE wgpu engine.
//! The CPU implementation in `effect` remains the fallback and reference.

use ae_gpu::wgpu;
use ae_plugin_kit::{geometry::Region, image::Image};
use bytemuck::{Pod, Zeroable};

use crate::effect::{self, Settings};

#[path = "shaders.rs"]
mod shaders;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    r: u32,
    dt: f32,
    coh: f32,
    alp: f32,
    mix: f32,
    _pad: f32,
}

/// Render via GPU when the frame is large enough and a shared device is
/// available. Every failure cleanly lands on the CPU implementation.
pub fn render(settings: Settings, input: &Image) -> Image {
    try_gpu(settings, input).unwrap_or_else(|| effect::render(settings, input))
}

pub fn render_region(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
) -> Image {
    let Some(full) = try_gpu(settings, input) else {
        return effect::render_region_at(settings, input, region, origin);
    };
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

fn try_gpu(settings: Settings, input: &Image) -> Option<Image> {
    let (w, h) = (input.width, input.height);
    let pixels = ae_gpu::filter(&input.pixels, |gpu, src| record(settings, gpu, src, w, h))?;
    if pixels.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    Some(Image::new(w, h, pixels))
}

/// Records the effect on the straight frame in `input` (see
/// [`ae_gpu::Recorded`]).
pub fn record(
    settings: Settings,
    gpu: &mut ae_gpu::Gpu,
    input: &wgpu::Buffer,
    w: usize,
    h: usize,
) -> ae_gpu::Recorded {
    let s = settings.sanitized();
    if w == 0 || h == 0 || s.iterations == 0 || s.mix == 0.0 {
        return None;
    }
    let n = w.checked_mul(h)?;
    let vec4_bytes = (n as u64).checked_mul(16)?;
    let f32_bytes = (n as u64).checked_mul(4)?;
    let groups = ae_gpu::groups(n, 256);
    if vec4_bytes > gpu.max_binding()
        || groups > gpu.device.limits().max_compute_workgroups_per_dimension
    {
        return None;
    }
    let params = Params {
        w: u32::try_from(w).ok()?,
        h: u32::try_from(h).ok()?,
        r: 0,
        dt: s.dt as f32,
        coh: s.coherence as f32,
        alp: s.min_diffusion as f32,
        mix: s.mix as f32,
        _pad: 0.0,
    };
    let gray = gpu.reuse("ced.gray", f32_bytes);
    let tmp = gpu.reuse("ced.tmp", f32_bytes);
    let gx = gpu.reuse("ced.gx", f32_bytes);
    let gy = gpu.reuse("ced.gy", f32_bytes);
    let jxx = gpu.reuse("ced.jxx", f32_bytes);
    let jxy = gpu.reuse("ced.jxy", f32_bytes);
    let jyy = gpu.reuse("ced.jyy", f32_bytes);
    let d = gpu.reuse("ced.d", vec4_bytes);
    let u_a = gpu.reuse("ced.u_a", vec4_bytes);
    let u_b = gpu.reuse("ced.u_b", vec4_bytes);
    let out = gpu.reuse("ced.out", vec4_bytes);
    let ks_data = effect::gaussian_kernel_f32(s.sigma);
    let kr_data = effect::gaussian_kernel_f32(s.rho);
    let ks = gpu.reuse_upload("ced.ks", &ks_data);
    let kr = gpu.reuse_upload("ced.kr", &kr_data);
    let common = gpu.reuse_upload("ced.params", &[params]);
    let sigma_params = Params {
        r: (ks_data.len() / 2) as u32,
        ..params
    };
    let rho_params = Params {
        r: (kr_data.len() / 2) as u32,
        ..params
    };
    let sigma = gpu.reuse_upload("ced.sigma_params", &[sigma_params]);
    let rho = gpu.reuse_upload("ced.rho_params", &[rho_params]);
    let mut enc = gpu.encoder();
    gpu.dispatch(
        &mut enc,
        shaders::GRAY.storage,
        &[input, &gray, &common],
        (groups, 1, 1),
    );
    if sigma_params.r > 0 {
        blur(gpu, &mut enc, &gray, &tmp, &ks, &sigma, groups);
    }
    gpu.dispatch(
        &mut enc,
        shaders::GRADIENT.storage,
        &[&gray, &gx, &gy, &common],
        (groups, 1, 1),
    );
    gpu.dispatch(
        &mut enc,
        shaders::PRODUCTS.storage,
        &[&gx, &gy, &jxx, &jxy, &jyy, &common],
        (groups, 1, 1),
    );
    if rho_params.r > 0 {
        for plane in [&jxx, &jxy, &jyy] {
            blur(gpu, &mut enc, plane, &tmp, &kr, &rho, groups);
        }
    }
    gpu.dispatch(
        &mut enc,
        shaders::TENSOR.storage,
        &[&jxx, &jxy, &jyy, &d, &common],
        (groups, 1, 1),
    );
    gpu.dispatch(
        &mut enc,
        shaders::PREMULT.storage,
        &[input, &u_a, &common],
        (groups, 1, 1),
    );
    for i in 0..s.iterations {
        if i % 2 == 0 {
            gpu.dispatch(
                &mut enc,
                shaders::STEP.storage,
                &[&u_a, &d, &u_b, &common],
                (groups, 1, 1),
            );
        } else {
            gpu.dispatch(
                &mut enc,
                shaders::STEP.storage,
                &[&u_b, &d, &u_a, &common],
                (groups, 1, 1),
            );
        }
    }
    let last = if s.iterations % 2 == 0 { &u_a } else { &u_b };
    gpu.dispatch(
        &mut enc,
        shaders::FINALIZE.storage,
        &[last, input, &out, &common],
        (groups, 1, 1),
    );
    Some((enc, out))
}

fn blur(
    gpu: &mut ae_gpu::Gpu,
    enc: &mut wgpu::CommandEncoder,
    plane: &wgpu::Buffer,
    tmp: &wgpu::Buffer,
    kern: &wgpu::Buffer,
    params: &wgpu::Buffer,
    groups: u32,
) {
    gpu.dispatch(
        enc,
        shaders::BLUR_H.storage,
        &[plane, tmp, kern, params],
        (groups, 1, 1),
    );
    gpu.dispatch(
        enc,
        shaders::BLUR_V.storage,
        &[tmp, plane, kern, params],
        (groups, 1, 1),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_stats(actual: &Image, expected: &Image) {
        assert_eq!(
            (actual.width, actual.height),
            (expected.width, expected.height)
        );
        let mut max = 0.0_f64;
        let mut sum_sq = 0.0;
        let mut diff8 = 0;
        let quantize = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        for (a, b) in actual.pixels.iter().zip(&expected.pixels) {
            let mut changed = false;
            for c in 0..4 {
                let delta = f64::from(a[c]) - f64::from(b[c]);
                assert!(delta.is_finite());
                max = max.max(delta.abs());
                sum_sq += delta * delta;
                changed |= quantize(a[c]) != quantize(b[c]);
            }
            diff8 += usize::from(changed);
        }
        let rmse = (sum_sq / (actual.pixels.len() * 4) as f64).sqrt();
        eprintln!("CED stats: max|?|={max:.8e} RMSE={rmse:.8e} 8bit-diff px={diff8}");
        assert!(max <= 0.01, "max error = {max}");
        assert!(rmse <= 0.001, "RMSE = {rmse}");
        assert!(
            diff8 <= actual.pixels.len() / 100,
            "8-bit changed pixels: {diff8}"
        );
    }

    #[test]
    fn gpu_vs_cpu_full_and_region() {
        if !ae_gpu::available() {
            eprintln!("CohDiffusion: no hardware Vulkan adapter");
            return;
        }
        let (w, h) = (1920, 1080);
        let pixels = (0..w * h)
            .map(|i| {
                let x = (i % w) as f32 / w as f32;
                let y = (i / w) as f32 / h as f32;
                let a = [0.0, 0.4, 1.0][((i % w) / 64 + (i / w) / 64) % 3];
                [0.5 + 0.5 * (13.0 * x + 3.0 * y).sin(), y, x, a]
            })
            .collect();
        let mut input = Image::new(w, h, pixels);
        input.pixels[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let region = Region {
            x: 131,
            y: 233,
            width: 159,
            height: 107,
        };
        for settings in [
            Settings::default(),
            Settings {
                iterations: 1000,
                sigma: 10.0,
                rho: 20.0,
                mix: 0.7,
                ..Settings::default()
            },
        ] {
            eprintln!("CED settings: {settings:?}");
            let gpu = try_gpu(settings, &input).expect("hardware Vulkan render");
            let cpu = effect::render(settings, &input);
            check_stats(&gpu, &cpu);
            let crop = render_region(settings, &input, region, (-4, 9));
            assert_eq!(crop, gpu.crop(region));
            check_stats(&crop, &cpu.crop(region));
        }
    }
}
