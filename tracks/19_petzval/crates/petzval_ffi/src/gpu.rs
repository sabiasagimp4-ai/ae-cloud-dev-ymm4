//! GPU version of Petzval (wgpu compute through `ae_gpu`): the same
//! layered blur, polar swirl and kernels as `effect::render` in f32.
//! Used by the FFI only.

use ae_gpu::fx::{Axis, Edge};
use ae_gpu::{polar_wgsl, wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::imaging::polar::theta_samples;
use ae_plugin_kit::imaging::{gaussian_kernel_ruled, KernelRadius};

use crate::effect::{self, Settings, ANGULAR_SIGMA, N_THETA, POLAR_PIXEL_CAP, SIGMAS};

/// Premultiplied linear light.
const LINEAR: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let a = clamp(fz(src[i].w), 0.0, 1.0);
    dst[i] = vec4<f32>(min(s2l3(fz3(src[i].xyz)), vec3<f32>(8.0e37)) * a, a);
}
"#
);

/// Each pixel mixes the two blur layers around its squared radius.
const LAYERS: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> l0: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> l1: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> l2: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> l3: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> l4: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> l5: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(7) var<uniform> u: U;
fn layer(n: u32, i: u32) -> vec4<f32> {
    switch (n) {
        case 0u: { return l0[i]; }
        case 1u: { return l1[i]; }
        case 2u: { return l2[i]; }
        case 3u: { return l3[i]; }
        case 4u: { return l4[i]; }
        default: { return l5[i]; }
    }
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let rn = length(vec2<f32>(g.xy) - vec2<f32>(k(0u), k(1u))) / max(k(2u), 1e-20);
    let pos = min(rn * rn, 1.0) * 5.0;
    let lo = u32(floor(pos));
    dst[i] = mix(layer(lo, i), layer(min(lo + 1u, 5u), i), pos - floor(pos));
}
"#
);

/// Swirl: read back from the polar frame, mixed with its angular blur
/// by radius; then straight sRGB.
const FINISH: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> polar: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> angular: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> u: U;
fn polar_at(t: u32, r: u32) -> vec4<f32> {
    let i = t * u.i0 + r;
    let row = f32(r) / max(f32(u.i0 - 1u), 1.0);
    let s = clamp((row - 0.10) / 0.85, 0.0, 1.0);
    return mix(polar[i], angular[i], clamp(0.8 * s * s * (3.0 - 2.0 * s) * k(2u), 0.0, 1.0));
}
"#,
    polar_wgsl!(),
    r#"
fn encode(v: f32) -> f32 { if (v <= 0.0031308) { return v * 12.92; } return l2s(v); }
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    var p: vec4<f32>;
    if (k(2u) > 0.0) {
        let d = vec2<f32>(g.xy) - vec2<f32>(k(0u), k(1u));
        p = polar_sample(polar_turns(d, f32(u.i1)), length(d), u.i0, u.i1);
    } else {
        p = polar[i];
    }
    var c = fz3(src[i].xyz);
    if (p.w > 1e-20) {
        let q = p.xyz / p.w;
        c = fz3(vec3<f32>(encode(q.x), encode(q.y), encode(q.z)));
    }
    dst[i] = vec4<f32>(c, clamp(fz(src[i].w), 0.0, 1.0));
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
    if s.swirl == 0.0 && s.blur == 0.0 {
        return None;
    }
    let cx = (w - 1) as f32 * s.center_x / 100.0;
    let cy = (h - 1) as f32 * s.center_y / 100.0;
    let dxm = cx.abs().max((cx - (w - 1) as f32).abs());
    let dym = cy.abs().max((cy - (h - 1) as f32).abs());
    let rmax = (dxm * dxm + dym * dym).sqrt();
    let nr = (rmax.ceil() as usize).saturating_add(1);
    let nt = theta_samples(nr, N_THETA, POLAR_PIXEL_CAP);
    if (nr * nt * 16) as u64 > gpu.max_binding() {
        return None;
    }
    let u = gpu.block(w, h, [nr as u32, nt as u32], &[cx, cy, rmax]);
    let mut enc = gpu.encoder();
    let lin = gpu.plane("petzval.lin", w, h);
    let base = gpu.plane("petzval.base", w, h);
    let dst = gpu.plane("petzval.dst", w, h);
    gpu.pass(&mut enc, LINEAR, &[src, &lin, &u], w, h);
    let flat = if s.blur > 0.0 {
        let tmp = gpu.plane("petzval.tmp", w, h);
        let names = [
            "petzval.l1",
            "petzval.l2",
            "petzval.l3",
            "petzval.l4",
            "petzval.l5",
        ];
        let layers = names.map(|n| gpu.plane(n, w, h));
        for (layer, sigma) in layers.iter().zip(&SIGMAS[1..]) {
            let kernel = gaussian_kernel_ruled(
                (sigma * (s.blur / 100.0)) as f64,
                KernelRadius::Sigma4Rounded,
            );
            gpu.blur(
                &mut enc,
                &lin,
                &tmp,
                layer,
                &kernel,
                &kernel,
                Edge::Reflect,
                w,
                h,
            );
        }
        let [l1, l2, l3, l4, l5] = &layers;
        gpu.pass(
            &mut enc,
            LAYERS,
            &[&lin, l1, l2, l3, l4, l5, &base, &u],
            w,
            h,
        );
        &base
    } else {
        &lin
    };
    let gain = s.swirl / 100.0;
    let u = gpu.block(w, h, [nr as u32, nt as u32], &[cx, cy, gain]);
    if gain > 0.0 {
        let polar = gpu.plane("petzval.polar", nr, nt);
        let angular = gpu.plane("petzval.angular", nr, nt);
        gpu.to_polar(
            &mut enc,
            flat,
            &polar,
            (w, h),
            (cx, cy),
            (nr, nt),
            &ae_gpu::fx::turns(nt),
        );
        let sigma = (ANGULAR_SIGMA * (nt as f32 / N_THETA as f32)) as f64;
        let kernel = gaussian_kernel_ruled(sigma, KernelRadius::Sigma4Rounded);
        gpu.convolve(
            &mut enc,
            &polar,
            &angular,
            &kernel,
            Axis::Y,
            Edge::Wrap,
            nr,
            nt,
        );
        gpu.pass(&mut enc, FINISH, &[src, &polar, &angular, &dst, &u], w, h);
    } else {
        // no swirl: the flat frame takes the polar one's place, unread angular
        gpu.pass(&mut enc, FINISH, &[src, flat, &lin, &dst, &u], w, h);
    }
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
                "swirl only",
                Settings {
                    blur: 0.0,
                    swirl: 200.0,
                    ..d
                },
            ),
            (
                "blur only",
                Settings {
                    blur: 200.0,
                    swirl: 0.0,
                    ..d
                },
            ),
            (
                "far centre",
                Settings {
                    center_x: -100.0,
                    center_y: 150.0,
                    ..d
                },
            ),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 1e-4);
        }
    }
}
