//! GPU version of Anamorphic (wgpu compute through `ae_gpu`): the same
//! passes and kernels as `effect::render` in f32. Used by the FFI only.

use ae_gpu::fx::{Axis, Edge};
use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::imaging::gaussian_kernel;

use crate::effect::{
    self, Settings, BOKEH_SIGMA_Y, KNEE, STREAK_SHORT_RATIO, STREAK_SHORT_WEIGHT, TINT,
};

/// Linear colour scaled by the luminance mask.
const BRIGHT: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let c = s2l3(fz3(src[i].xyz));
    let t = clamp((luma(c) - k(0u)) / k(1u), 0.0, 1.0);
    dst[i] = vec4<f32>(c * (t * t * (3.0 - 2.0 * t)), 0.0);
}
"#
);

const COMPOSE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> long_: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> short_: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> glow: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    var c = s2l3(fz3(src[i].xyz));
    if (k(4u) > 0.0) { c += k(4u) * vec3<f32>(k(0u), k(1u), k(2u)) * (long_[i].xyz + k(3u) * short_[i].xyz); }
    if (k(5u) > 0.0) { c += k(5u) * glow[i].xyz; }
    dst[i] = vec4<f32>(l2s3(c), clamp(fz(src[i].w), 0.0, 1.0));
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
    // Both gains at zero are the identity.
    if s.streak_intensity == 0.0 && s.bokeh_intensity == 0.0 {
        return None;
    }
    let mut enc = gpu.encoder();
    let bright = gpu.plane("ana.bright", w, h);
    let long = gpu.plane("ana.long", w, h);
    let short = gpu.plane("ana.short", w, h);
    let tmp = gpu.plane("ana.tmp", w, h);
    let glow = gpu.plane("ana.glow", w, h);
    let dst = gpu.plane("ana.dst", w, h);
    let u = gpu.block(w, h, [0; 2], &[s.threshold, KNEE]);
    gpu.pass(&mut enc, BRIGHT, &[src, &bright, &u], w, h);
    if s.streak_intensity > 0.0 {
        for (sigma, to) in [
            (s.streak_length as f64, &long),
            (s.streak_length as f64 * STREAK_SHORT_RATIO, &short),
        ] {
            gpu.convolve(
                &mut enc,
                &bright,
                to,
                &gaussian_kernel(sigma),
                Axis::X,
                Edge::Clamp,
                w,
                h,
            );
        }
    }
    if s.bokeh_intensity > 0.0 {
        let kx = gaussian_kernel(BOKEH_SIGMA_Y * s.bokeh_aspect as f64);
        gpu.blur(
            &mut enc,
            &bright,
            &tmp,
            &glow,
            &kx,
            &gaussian_kernel(BOKEH_SIGMA_Y),
            Edge::Clamp,
            w,
            h,
        );
    }
    let u = gpu.block(
        w,
        h,
        [0; 2],
        &[
            TINT[0],
            TINT[1],
            TINT[2],
            STREAK_SHORT_WEIGHT,
            s.streak_intensity,
            s.bokeh_intensity,
        ],
    );
    gpu.pass(
        &mut enc,
        COMPOSE,
        &[src, &long, &short, &glow, &dst, &u],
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
            (
                "no streak",
                Settings {
                    streak_intensity: 0.0,
                    threshold: 0.2,
                    ..d
                },
            ),
            (
                "no bokeh",
                Settings {
                    bokeh_intensity: 0.0,
                    threshold: 0.0,
                    ..d
                },
            ),
            (
                "longest",
                Settings {
                    streak_length: 500.0,
                    bokeh_aspect: 1.0,
                    ..d
                },
            ),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 0.0);
        }
    }
}
