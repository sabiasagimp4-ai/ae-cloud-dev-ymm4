//! GPU version of Astigmatism (wgpu compute through `ae_gpu`): the
//! same polar frame, radial / tangential blurs and mix as
//! `effect::render` in f32. Used by the FFI only.

use ae_gpu::fx::{Axis, Edge};
use ae_gpu::{polar_wgsl, wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::imaging::gaussian_kernel;
use ae_plugin_kit::imaging::polar::theta_samples;

use crate::effect::{
    self, Settings, FOCUS_HALF_WIDTH, N_THETA, POLAR_PIXEL_CAP, STRENGTH_GAIN, STRENGTH_OFFSET,
};

const LINEAR: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    dst[i] = vec4<f32>(s2l3(fz3(src[i].xyz)), clamp(fz(src[i].w), 0.0, 1.0));
}
"#
);

/// k: centre, radius of the frame, focus ring from / width, strength
/// offset, gain. The polar blurs are read already mixed: the mix
/// depends on the output radius only.
const FINISH: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> lin: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> radial: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tangent: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> u: U;
var<private> weight: f32;
fn polar_at(t: u32, r: u32) -> vec4<f32> {
    let i = t * u.i0 + r;
    return mix(tangent[i], radial[i], weight);
}
"#,
    polar_wgsl!(),
    r#"
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let d = vec2<f32>(g.xy) - vec2<f32>(k(0u), k(1u));
    let r = length(d);
    let rn = r / max(k(2u), 1e-20);
    let t = clamp((rn - k(3u)) / k(4u), 0.0, 1.0);
    weight = t * t * (3.0 - 2.0 * t);
    let blurred = polar_sample(polar_turns(d, f32(u.i1)), r, u.i0, u.i1).xyz;
    let strength = clamp(min(k(5u) + rn, 1.0) * k(6u), 0.0, 1.0);
    dst[i] = vec4<f32>(l2s3(mix(lin[i].xyz, blurred, strength)), lin[i].w);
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
    let cx = (w - 1) as f32 * s.center_x / 100.0;
    let cy = (h - 1) as f32 * s.center_y / 100.0;
    let dxm = cx.abs().max((cx - (w - 1) as f32).abs());
    let dym = cy.abs().max((cy - (h - 1) as f32).abs());
    let rmax = (dxm * dxm + dym * dym).sqrt();
    let nr = rmax.ceil() as usize + 1;
    let nt = theta_samples(nr, N_THETA, POLAR_PIXEL_CAP);
    if (nr * nt * 16) as u64 > gpu.max_binding() {
        return None;
    }
    let u = gpu.block(
        w,
        h,
        [nr as u32, nt as u32],
        &[
            cx,
            cy,
            rmax,
            s.focus / 100.0 - FOCUS_HALF_WIDTH,
            2.0 * FOCUS_HALF_WIDTH,
            STRENGTH_OFFSET,
            STRENGTH_GAIN * (s.amount / 100.0),
        ],
    );
    let mut enc = gpu.encoder();
    let lin = gpu.plane("ast.lin", w, h);
    let dst = gpu.plane("ast.dst", w, h);
    let polar = gpu.plane("ast.polar", nr, nt);
    let radial = gpu.plane("ast.radial", nr, nt);
    let tangent = gpu.plane("ast.tangent", nr, nt);
    let kernel = gaussian_kernel(s.blur as f64);
    gpu.pass(&mut enc, LINEAR, &[src, &lin, &u], w, h);
    gpu.to_polar(
        &mut enc,
        &lin,
        &polar,
        (w, h),
        (cx, cy),
        (nr, nt),
        &ae_gpu::fx::turns(nt),
    );
    gpu.convolve(
        &mut enc,
        &polar,
        &radial,
        &kernel,
        Axis::X,
        Edge::Reflect,
        nr,
        nt,
    );
    gpu.convolve(
        &mut enc,
        &polar,
        &tangent,
        &kernel,
        Axis::Y,
        Edge::Wrap,
        nr,
        nt,
    );
    gpu.pass(&mut enc, FINISH, &[&lin, &radial, &tangent, &dst, &u], w, h);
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
                "strong",
                Settings {
                    amount: 200.0,
                    blur: 100.0,
                    focus: 0.0,
                    ..d
                },
            ),
            (
                "outside centre",
                Settings {
                    center_x: -50.0,
                    center_y: 130.0,
                    focus: 80.0,
                    ..d
                },
            ),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 1e-4);
        }
    }
}
