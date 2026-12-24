//! GPU version of Abstraction (wgpu compute through `ae_gpu`): the
//! same passes as `effect::render` in f32, with the three channels of
//! the self-guided bilateral filter in one pass and the exact range
//! exponential instead of its table. Used by the FFI only.

use ae_gpu::fx::Edge;
use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::imaging::gaussian_kernel;

use crate::effect::{
    self, Settings, BILATERAL_SIGMA_R, BILATERAL_SIGMA_S, DOG_GAIN, DOG_SIGMA_NARROW,
    DOG_SIGMA_WIDE, QUANTIZE_PHI, QUANTIZE_STEPS,
};

/// Finite colour, luma in w.
const PREPARE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let c = fz3(src[i].xyz);
    dst[i] = vec4<f32>(c, luma(c));
}
"#
);

const BILATERAL: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let c = src[i];
    var acc = vec3<f32>(0.0);
    var sum = vec3<f32>(0.0);
    for (var dy = -4; dy <= 4; dy++) {
        let row = clampi(i32(g.y) + dy, i32(u.h)) * i32(u.w);
        for (var dx = -4; dx <= 4; dx++) {
            let v = src[row + clampi(i32(g.x) + dx, i32(u.w))].xyz;
            let d = v - c.xyz;
            let t = exp(-(f32(dx * dx + dy * dy) * k(0u) + d * d * k(1u)));
            acc += t * v;
            sum += t;
        }
    }
    dst[i] = vec4<f32>(acc / max(sum, vec3<f32>(1e-9)), c.w);
}
"#
);

const COMPOSE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> flat_: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> narrow: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> wide: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let s = src[i];
    let steps = vec3<f32>(k(0u), k(1u), k(2u));
    let x = flat_[i].xyz * steps;
    let q = (floor(x) + 0.5 + 0.5 * tanh((fract(x) - 0.5) * k(3u))) / steps;
    let line = 1.0 - k(4u) * clamp(-(narrow[i].w - wide[i].w) * k(5u), 0.0, 1.0);
    dst[i] = vec4<f32>(fz3(s.xyz) * (1.0 - k(6u)) + q * line * k(6u), clamp(fz(s.w), 0.0, 1.0));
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
    if s.mix == 0.0 {
        return None;
    }
    let mut enc = gpu.encoder();
    let clean = gpu.plane("abs.clean", w, h);
    let mut flat = gpu.plane("abs.a", w, h);
    let mut other = gpu.plane("abs.b", w, h);
    let narrow = gpu.plane("abs.narrow", w, h);
    let wide = gpu.plane("abs.wide", w, h);
    let dst = gpu.plane("abs.dst", w, h);
    let u = gpu.block(
        w,
        h,
        [0; 2],
        &[
            (1.0 / (2.0 * BILATERAL_SIGMA_S * BILATERAL_SIGMA_S)) as f32,
            (1.0 / (2.0 * BILATERAL_SIGMA_R * BILATERAL_SIGMA_R)) as f32,
        ],
    );
    gpu.pass(&mut enc, PREPARE, &[src, &clean, &u], w, h);
    if s.edge > 0.0 {
        for (sigma, to) in [(DOG_SIGMA_NARROW, &narrow), (DOG_SIGMA_WIDE, &wide)] {
            let kernel = gaussian_kernel(sigma);
            gpu.blur(
                &mut enc,
                &clean,
                &other,
                to,
                &kernel,
                &kernel,
                Edge::Clamp,
                w,
                h,
            );
        }
    }
    let mut from = &clean;
    for _ in 0..s.smooth {
        gpu.pass(&mut enc, BILATERAL, &[from, &other, &u], w, h);
        std::mem::swap(&mut flat, &mut other);
        from = &flat;
    }
    let steps = QUANTIZE_STEPS.map(|q| q * s.quantize);
    let u = gpu.block(
        w,
        h,
        [0; 2],
        &[
            steps[0],
            steps[1],
            steps[2],
            QUANTIZE_PHI as f32,
            s.edge,
            DOG_GAIN,
            s.mix,
        ],
    );
    gpu.pass(
        &mut enc,
        COMPOSE,
        &[src, from, &narrow, &wide, &dst, &u],
        w,
        h,
    );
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
            ("no smoothing", Settings { smooth: 0, ..d }),
            (
                "strong",
                Settings {
                    smooth: 10,
                    quantize: 4.0,
                    edge: 1.5,
                    mix: 0.6,
                },
            ),
            ("no edges", Settings { edge: 0.0, ..d }),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            // the quantizer has steps: a few pixels may fall on the other side
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 1e-3);
        }
    }
}
