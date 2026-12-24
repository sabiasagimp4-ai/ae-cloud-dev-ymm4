//! GPU version of CentroidBlur (wgpu compute through `ae_gpu`): the
//! same half-resolution centroid field as `effect::render`; each pixel
//! walks its whole trajectory in one shader. Used by the FFI only.

use ae_gpu::fx::Edge;
use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::imaging::gaussian_kernel;

use crate::effect::{self, Settings, MIN_MASS, SIGMA_PER_RADIUS, STEP_CAP, WEIGHT_FLOOR};

/// Mean (weight, x * weight, y * weight) of each 2x2 block.
const MOMENTS: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.i0 || g.y >= u.i1) { return; }
    var acc = vec3<f32>(0.0);
    var n = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let p = 2u * g.xy + vec2<u32>(j & 1u, j >> 1u);
        if (p.x < u.w && p.y < u.h) {
            let t = max(luma(s2l3(fz3(src[p.y * u.w + p.x].xyz))) + k(0u), 0.0);
            acc += t * vec3<f32>(1.0, vec2<f32>(p));
            n += 1.0;
        }
    }
    dst[g.y * u.i0 + g.x] = vec4<f32>(acc / n, 0.0);
}
"#
);

const CENTROID: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.i0 || g.y >= u.i1) { return; }
    let i = g.y * u.i0 + g.x;
    let m = src[i];
    dst[i] = vec4<f32>(select(2.0 * vec2<f32>(g.xy) + 0.5, m.yz / m.x, m.x > k(1u)), 0.0, 0.0);
}
"#
);

const WALK: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> centroid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> u: U;
fn target_at(q: vec2<f32>) -> vec2<f32> {
    let top = vec2<u32>(u.i0 - 1u, u.i1 - 1u);
    let p = clamp(q, vec2<f32>(0.0), vec2<f32>(top));
    let a = vec2<u32>(floor(p));
    let b = min(a + 1u, top);
    let f = p - floor(p);
    return mix(
        mix(centroid[a.y * u.i0 + a.x].xy, centroid[a.y * u.i0 + b.x].xy, f.x),
        mix(centroid[b.y * u.i0 + a.x].xy, centroid[b.y * u.i0 + b.x].xy, f.x), f.y);
}
fn colour(x: u32, y: u32) -> vec3<f32> { return fz3(src[y * u.w + x].xyz); }
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let top = vec2<u32>(u.w - 1u, u.h - 1u);
    var pin = 1.0;
    if (k(2u) > 0.0) {
        let e = min(g.xy, top - g.xy);
        let t = clamp(f32(min(e.x, e.y)) / k(2u), 0.0, 1.0);
        pin = t * t * (3.0 - 2.0 * t);
    }
    var p = vec2<f32>(g.xy);
    if (pin > 0.0) {
        for (var n = 0.0; n < k(4u); n += 1.0) {
            let d = target_at((p - 0.5) * 0.5) - p;
            let len2 = dot(d, d);
            let scale = select(1.0, k(3u) / sqrt(max(len2, 1e-30)), len2 > k(3u) * k(3u));
            p = clamp(p + pin * d * scale, vec2<f32>(0.0), vec2<f32>(top));
        }
    }
    let a = vec2<u32>(floor(p));
    let b = min(a + 1u, top);
    let f = p - floor(p);
    let warped = mix(mix(colour(a.x, a.y), colour(b.x, a.y), f.x), mix(colour(a.x, b.y), colour(b.x, b.y), f.x), f.y);
    dst[i] = vec4<f32>(mix(fz3(src[i].xyz), warped, k(5u)), clamp(fz(src[i].w), 0.0, 1.0));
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
    if s.mix == 0.0 || s.radius == 0.0 || s.strength == 0.0 || s.iterations == 0 {
        return None;
    }
    let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
    let u = gpu.block(
        w,
        h,
        [hw as u32, hh as u32],
        &[
            WEIGHT_FLOOR,
            MIN_MASS,
            s.radius * s.edge_pin,
            STEP_CAP * s.strength,
            s.iterations as f32,
            s.mix,
        ],
    );
    let moments = gpu.plane("cb.moments", hw, hh);
    let tmp = gpu.plane("cb.tmp", hw, hh);
    let centroid = gpu.plane("cb.centroid", hw, hh);
    let dst = gpu.plane("cb.dst", w, h);
    let kernel = gaussian_kernel(s.radius as f64 * SIGMA_PER_RADIUS * 0.5);
    let mut enc = gpu.encoder();
    gpu.pass(&mut enc, MOMENTS, &[src, &moments, &u], hw, hh);
    gpu.blur(
        &mut enc,
        &moments,
        &centroid,
        &tmp,
        &kernel,
        &kernel,
        Edge::Clamp,
        hw,
        hh,
    );
    gpu.pass(&mut enc, CENTROID, &[&tmp, &centroid, &u], hw, hh);
    gpu.pass(&mut enc, WALK, &[src, &centroid, &dst, &u], w, h);
    Some((enc, dst))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_matches_cpu() {
        let (w, h) = (901, 600);
        let img = Image::new(w, h, ae_gpu::fx::testing::frame(w, h, false));
        let d = Settings::default();
        for (name, s) in [
            ("defaults", d),
            (
                "strong",
                Settings {
                    radius: 240.0,
                    iterations: 40,
                    strength: 6.0,
                    edge_pin: 0.0,
                    mix: 1.0,
                },
            ),
            (
                "mix",
                Settings {
                    radius: 8.0,
                    mix: 0.4,
                    ..d
                },
            ),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            // a long walk ends on either side of a hard edge now and then
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 5e-3);
        }
    }
}
