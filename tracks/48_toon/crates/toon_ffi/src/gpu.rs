//! GPU version of Toon (wgpu compute through `ae_gpu`): the same
//! bands, saturation and Sobel ink as `effect::render` in f32. Used by
//! the FFI only.

use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;

use crate::effect::{self, Settings};

/// k: levels - 1, band softness, saturation, edge threshold, edge
/// softness, ink rgb, amount
const TOON: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
fn lum(p: vec2<i32>) -> f32 {
    let s = src[u32(clampi(p.y, i32(u.h)) * i32(u.w) + clampi(p.x, i32(u.w)))];
    return select(0.0, luma(fz3(s.xyz)), fz(s.w) > 1e-6);
}
fn ss(lo: f32, hi: f32, x: f32) -> f32 {
    let t = clamp((x - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn band(v: f32) -> f32 {
    let n = k(0u);
    let s = clamp(v, 0.0, 1.0) * n;
    let i = min(floor(s), n - 1.0);
    let f = s - i;
    let soft = clamp(k(1u), 0.0, 1.0);
    var t = select(1.0, 0.0, f < 0.5);
    if (soft > 0.0) { t = ss(0.5 - soft * 0.5, 0.5 + soft * 0.5, f); }
    return (i + t) / n;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let p = vec2<i32>(g.xy);
    let alpha = clamp(fz(src[i].w), 0.0, 1.0);
    if (alpha <= 1e-6) { dst[i] = vec4<f32>(0.0, 0.0, 0.0, alpha); return; }
    let own = fz3(src[i].xyz);
    let l = luma(own);
    let banded = band(l);
    var c = select(vec3<f32>(banded), own * (banded / max(l, 1e-5)), l > 1e-5);
    let grey = luma(c);
    c = grey + (c - grey) * k(2u);
    if (k(3u) < 1.0) {
        let a = lum(p + vec2<i32>(-1, -1)); let b = lum(p + vec2<i32>(0, -1)); let e = lum(p + vec2<i32>(1, -1));
        let d = lum(p + vec2<i32>(-1, 0)); let f = lum(p + vec2<i32>(1, 0));
        let q = lum(p + vec2<i32>(-1, 1)); let r = lum(p + vec2<i32>(0, 1)); let s = lum(p + vec2<i32>(1, 1));
        let grad = vec2<f32>((e + 2.0 * f + s) - (a + 2.0 * d + q), (q + 2.0 * r + s) - (a + 2.0 * b + e));
        let from_ = clamp(k(3u), 0.0, 1.0) * 8.0;
        c = mix(c, vec3<f32>(k(5u), k(6u), k(7u)), ss(from_, from_ + clamp(k(4u), 0.0, 1.0) * 8.0 + 1e-4, length(grad)));
    }
    dst[i] = vec4<f32>(mix(own, c, k(8u)), alpha);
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
    let u = gpu.block(
        w,
        h,
        [0; 2],
        &[
            (s.levels - 1) as f32,
            (s.band_softness / 100.0) as f32,
            (s.saturation / 100.0) as f32,
            (s.edge_threshold / 100.0) as f32,
            (s.edge_softness / 100.0) as f32,
            s.ink_color[0],
            s.ink_color[1],
            s.ink_color[2],
            (s.amount / 100.0) as f32,
        ],
    );
    let dst = gpu.plane("toon.dst", w, h);
    let mut enc = gpu.encoder();
    gpu.pass(&mut enc, TOON, &[src, &dst, &u], w, h);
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
                "hard bands",
                Settings {
                    band_softness: 0.0,
                    levels: 7,
                    saturation: 0.0,
                    ..d
                },
            ),
            (
                "no ink, mix",
                Settings {
                    edge_threshold: 100.0,
                    amount: 50.0,
                    saturation: 300.0,
                    ..d
                },
            ),
            (
                "ink",
                Settings {
                    edge_threshold: 0.0,
                    edge_softness: 5.0,
                    ink_color: [0.3, 0.0, 0.2],
                    ..d
                },
            ),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 1e-3);
        }
    }
}
