//! GPU version of XDoG (wgpu compute through `ae_gpu`): the same
//! kernels, threshold and composite as `effect::render` in f32. Used
//! by the FFI only.

use ae_gpu::fx::Edge;
use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;

use crate::effect::{self, Settings, K};

const LUMA: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let s = src[i];
    dst[i] = vec4<f32>(select(0.0, luma(fz3(s.xyz)), fz(s.w) > 1e-6), 0.0, 0.0, 0.0);
}
"#
);

/// k: tau, epsilon, phi, paper opacity, ink rgb, paper rgb, amount
const DRAW: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> narrow: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wide: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let response = (1.0 + k(0u)) * narrow[i].x - k(0u) * wide[i].x;
    var free = 1.0;
    if (response < k(1u)) { free = clamp(1.0 + tanh(clamp(k(2u) * (response - k(1u)), -20.0, 0.0)), 0.0, 1.0); }
    let ink = 1.0 - free;
    var c = vec4<f32>(
        vec3<f32>(k(4u), k(5u), k(6u)) * ink + vec3<f32>(k(7u), k(8u), k(9u)) * k(3u) * free,
        clamp(ink + k(3u) * free, 0.0, 1.0));
    if (k(10u) < 1.0) {
        let a = clamp(fz(src[i].w), 0.0, 1.0);
        c = mix(vec4<f32>(fz3(src[i].xyz) * a, a), c, k(10u));
    }
    let a = clamp(c.w, 0.0, 1.0);
    dst[i] = vec4<f32>(select(vec3<f32>(0.0), c.xyz / max(a, 1e-6), a > 1e-6), a);
}
"#
);

pub fn render(settings: Settings, input: &Image) -> Image {
    try_gpu(settings, input).unwrap_or_else(|| effect::render(settings, input))
}

fn try_gpu(settings: Settings, input: &Image) -> Option<Image> {
    let (w, h) = (input.width, input.height);
    let out = ae_gpu::filter(&input.pixels, |gpu, src| record(settings, gpu, src, w, h))?;
    Some(Image::new(w, h, out))
}

pub fn record(
    settings: Settings,
    gpu: &mut Gpu,
    src: &wgpu::Buffer,
    w: usize,
    h: usize,
) -> Recorded {
    let s = settings.sanitized();
    if s.amount == 0.0 {
        return None;
    }
    let mut enc = gpu.encoder();
    let lum = gpu.plane("xdog.luma", w, h);
    let tmp = gpu.plane("xdog.tmp", w, h);
    let narrow = gpu.plane("xdog.narrow", w, h);
    let wide = gpu.plane("xdog.wide", w, h);
    let dst = gpu.plane("xdog.dst", w, h);
    let (ink, paper) = (s.ink_color, s.paper_color);
    let u = gpu.block(
        w,
        h,
        [0; 2],
        &[
            (s.tau / 100.0) as f32,
            (s.epsilon / 100.0) as f32,
            s.phi,
            (s.paper_opacity / 100.0) as f32,
            ink[0],
            ink[1],
            ink[2],
            paper[0],
            paper[1],
            paper[2],
            (s.amount / 100.0) as f32,
        ],
    );
    gpu.pass(&mut enc, LUMA, &[src, &lum, &u], w, h);
    for (sigma, to) in [(s.sigma, &narrow), (s.sigma * K, &wide)] {
        let (kernel, _) = effect::kernel(sigma);
        gpu.blur(
            &mut enc,
            &lum,
            &tmp,
            to,
            &kernel,
            &kernel,
            Edge::Clamp,
            w,
            h,
        );
    }
    gpu.pass(&mut enc, DRAW, &[src, &narrow, &wide, &dst, &u], w, h);
    Some((enc, dst))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_matches_cpu() {
        let (w, h) = (900, 600);
        let img = Image::new(w, h, ae_gpu::fx::testing::frame(w, h, false));
        let d = Settings::default();
        for (name, s) in [
            ("defaults", d),
            (
                "wide, tinted",
                Settings {
                    sigma: 20.0,
                    ink_color: [0.1, 0.0, 0.4],
                    paper_color: [0.9, 0.8, 0.6],
                    paper_opacity: 40.0,
                    ..d
                },
            ),
            (
                "mix",
                Settings {
                    amount: 35.0,
                    phi: 2.0,
                    ..d
                },
            ),
            ("hard", Settings { phi: 200.0, ..d }),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            // phi 200 is almost a step: f32 rounding moves a few pixels
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 1e-3);
        }
    }
}
