//! GPU version of Spectral (wgpu compute through `ae_gpu`): the same
//! thirteen wavelength bands as `effect::render`. Each band's response
//! and the shared inverse are multiplied into one matrix per band in
//! f64 on the CPU, so the shader only adds matrix products. Used by
//! the FFI only.

use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;

use crate::effect::{self, Settings, BAND_COUNT};

const LINEAR: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let s = src[i];
    let c = clamp(s2l3(fz3(s.xyz)), vec3<f32>(-1e30), vec3<f32>(1e30));
    dst[i] = vec4<f32>(c, clamp(fz(s.w), 0.0, 1.0));
}
"#
);

const DISPERSE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> lin: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> u: U;
fn premul(x: u32, y: u32) -> vec4<f32> {
    let p = lin[y * u.w + x];
    return vec4<f32>(p.xyz * p.w, p.w);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let own = lin[i].xyz;
    let c = vec2<f32>(k(0u), k(1u));
    let d = vec2<f32>(g.xy) - c;
    let top = vec2<f32>(f32(u.w - 1u), f32(u.h - 1u));
    var sum = vec3<f32>(0.0);
    for (var b = 0u; b < u.i0; b++) {
        // position = pixel + d * (1 / scale - 1): the small shift keeps
        // its precision where c + d / scale would round
        let q = 4u + b * 10u;
        let shift = d * k(q);
        let base = vec2<f32>(g.xy) + floor(shift);
        var fr = shift - floor(shift);
        let p = clamp(base, vec2<f32>(0.0), top);
        fr = select(vec2<f32>(0.0), fr, (base >= vec2<f32>(0.0)) & (base < top));
        let a = vec2<u32>(p);
        let e = min(a + 1u, vec2<u32>(u.w - 1u, u.h - 1u));
        let s = mix(mix(premul(a.x, a.y), premul(e.x, a.y), fr.x), mix(premul(a.x, e.y), premul(e.x, e.y), fr.x), fr.y);
        let v = select(own, s.xyz / max(s.w, 1e-12), s.w > 0.0);
        sum += vec3<f32>(
            k(q + 1u) * v.x + k(q + 2u) * v.y + k(q + 3u) * v.z,
            k(q + 4u) * v.x + k(q + 5u) * v.y + k(q + 6u) * v.z,
            k(q + 7u) * v.x + k(q + 8u) * v.y + k(q + 9u) * v.z);
    }
    dst[i] = vec4<f32>(l2s3(min(sum, vec3<f32>(1e30))), fz(src[i].w));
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
    if s.dispersion == 0.0 {
        return None;
    }
    let resp: [[f64; 3]; BAND_COUNT] = std::array::from_fn(effect::response);
    let inv = effect::normal_inverse(&resp);
    let mut f = vec![
        ((w - 1) as f64 * s.center_x as f64 / 100.0) as f32,
        ((h - 1) as f64 * s.center_y as f64 / 100.0) as f32,
        0.0,
        0.0,
    ];
    for (band, r) in resp.iter().enumerate() {
        f.push((1.0 / effect::band_scale(&s, band) - 1.0) as f32);
        for row in inv {
            let gain = row[0] * r[0] + row[1] * r[1] + row[2] * r[2];
            f.extend(r.map(|v| (gain * v) as f32));
        }
    }
    let u = gpu.block(w, h, [BAND_COUNT as u32, 0], &f);
    let lin = gpu.plane("spectral.lin", w, h);
    let dst = gpu.plane("spectral.dst", w, h);
    let mut enc = gpu.encoder();
    gpu.pass(&mut enc, LINEAR, &[src, &lin, &u], w, h);
    gpu.pass(&mut enc, DISPERSE, &[src, &lin, &dst, &u], w, h);
    Some((enc, dst))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_matches_cpu() {
        let (w, h) = (900, 600);
        let d = Settings::default();
        for (name, s, opaque) in [
            ("defaults", d, true),
            ("alpha", d, false),
            (
                "strong, off centre",
                Settings {
                    dispersion: 20.0,
                    center_x: 0.0,
                    center_y: 80.0,
                },
                false,
            ),
        ] {
            let img = Image::new(w, h, ae_gpu::fx::testing::frame(w, h, opaque));
            let Some(gpu) = try_gpu(s, &img) else { return };
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 1e-4);
        }
    }
}
