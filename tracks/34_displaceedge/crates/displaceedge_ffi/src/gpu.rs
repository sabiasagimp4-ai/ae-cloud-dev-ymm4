//! GPU version of DisplaceEdge (wgpu compute through `ae_gpu`): the
//! same edge field, blurs, flow noise and spectral sweep as
//! `effect::render` in f32. Used by the FFI only.
//!
//! The noise hash (`fract(sin(x) * 43758.5)`) needs more bits than a
//! GPU sine has, so its lattice values are made on the CPU and handed
//! over; there are far fewer of them than pixels.

use ae_gpu::fx::Edge;
use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::{par_map, workers_for};

use crate::effect::{self, OutputMode, Settings, EFFECT_EPSILON};

/// Most lattice values made per frame (fine noise at many octaves over
/// a large frame goes to the CPU instead).
const MAX_LATTICE: usize = 400_000;

const PREMULTIPLY: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let a = clamp(fz(src[i].w), 0.0, 1.0);
    dst[i] = vec4<f32>(fz3(src[i].xyz) * a, a);
}
"#
);

macro_rules! sampler {
    () => {
        r#"
fn fetch(x: i32, y: i32) -> vec4<f32> { return premul[u32(clampi(y, i32(u.h)) * i32(u.w) + clampi(x, i32(u.w)))]; }
fn sample(p: vec2<f32>) -> vec4<f32> {
    let c = vec2<i32>(floor(p));
    let f = p - floor(p);
    return mix(
        mix(fetch(c.x, c.y), fetch(c.x + 1, c.y), f.x),
        mix(fetch(c.x, c.y + 1), fetch(c.x + 1, c.y + 1), f.x), f.y);
}
"#
    };
}

/// Scharr gradient of the OKLab lightness, weighted by coverage.
const FIELD: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> premul: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
"#,
    sampler!(),
    r#"
fn light(p: vec2<f32>) -> f32 {
    let c = sample(clamp(p, vec2<f32>(0.0), vec2<f32>(f32(u.w - 1u), f32(u.h - 1u))));
    if (c.w <= 0.0) { return 0.0; }
    let l = s2l3(clamp(c.xyz / min(c.w, 1.0), vec3<f32>(0.0), vec3<f32>(1.0)));
    let q = pow(max(vec3<f32>(
        0.4122214708 * l.x + 0.5363325363 * l.y + 0.0514459929 * l.z,
        0.2119034982 * l.x + 0.6806995451 * l.y + 0.1073969566 * l.z,
        0.0883024619 * l.x + 0.2817188376 * l.y + 0.6299787005 * l.z), vec3<f32>(0.0)), vec3<f32>(1.0 / 3.0));
    return 0.2104542553 * q.x + 0.7936177850 * q.y - 0.0040720468 * q.z;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let p = vec2<f32>(g.xy);
    let s = k(0u);
    let a = light(p + vec2<f32>(-s, -s)); let b = light(p + vec2<f32>(0.0, -s)); let c = light(p + vec2<f32>(s, -s));
    let d = light(p + vec2<f32>(-s, 0.0)); let e = light(p + vec2<f32>(s, 0.0));
    let f = light(p + vec2<f32>(-s, s)); let m = light(p + vec2<f32>(0.0, s)); let n = light(p + vec2<f32>(s, s));
    let v = vec2<f32>(3.0 * (c - a) + 10.0 * (e - d) + 3.0 * (n - f), 3.0 * (f - a) + 10.0 * (m - b) + 3.0 * (n - c)) / 16.0;
    let i = g.y * u.w + g.x;
    let w = premul[i].w;
    dst[i] = vec4<f32>(v, length(v), 1.0) * w;
}
"#
);

/// k: 0 cutoff, 1 1/contrast, 2 turbulence, 5 time, 6 strength, 7 dispersion, 8 warp red, 9 warp blue,
/// 10-11 warp rotation, 12-13 light, 14 iridescence, 15 output mode,
/// 16 needs noise, 17 sweeps. `octaves` and `lattice` are described at
/// [`lattice`].
const COMPOSE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> premul: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> field: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> taps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> octaves: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> lattice: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(7) var<uniform> u: U;
"#,
    sampler!(),
    r#"
fn curl(p: vec2<f32>) -> vec2<f32> {
    var grad = vec2<f32>(0.0);
    var ax = vec2<f32>(1.0, 0.0);
    var ay = vec2<f32>(0.0, 1.0);
    var amp = 0.5;
    var freq = 1.0;
    for (var n = 0u; n < u.i1; n++) {
        let o = octaves[2u * n];
        let m = octaves[2u * n + 1u];
        let z = o.xy + vec2<f32>(dot(m.xy, p), dot(m.zw, p));
        let f = z - floor(z);
        let row = u32(o.z);
        let c = u32(o.w) + u32(floor(z.y)) * row + u32(floor(z.x));
        let a = lattice[c]; let b = lattice[c + 1u];
        let d = lattice[c + row]; let e = lattice[c + row + 1u];
        let s = f * f * (3.0 - 2.0 * f);
        let t = 6.0 * f * (1.0 - f);
        let v = freq * vec2<f32>(((1.0 - s.y) * (b - a) + s.y * (e - d)) * t.x, ((d + (e - d) * s.x) - (a + (b - a) * s.x)) * t.y);
        grad += amp * vec2<f32>(dot(v, ax), dot(v, ay));
        ax = vec2<f32>(0.8 * ax.x + 0.6 * ax.y, -0.6 * ax.x + 0.8 * ax.y);
        ay = vec2<f32>(0.8 * ay.x + 0.6 * ay.y, -0.6 * ay.x + 0.8 * ay.y);
        freq *= 2.03;
        amp *= 0.5;
    }
    return vec2<f32>(grad.y, -grad.x);
}
fn unit_or(v: vec2<f32>, other: vec2<f32>) -> vec2<f32> {
    let l = length(v);
    return select(other, v / max(l, 1e-20), l > 1e-5);
}
fn fold(p: vec2<f32>) -> vec2<f32> {
    let span = vec2<f32>(f32(u.w - 1u), f32(u.h - 1u));
    let period = max(2.0 * span, vec2<f32>(1e-6));
    let f = p - period * floor(p / period);
    return min(f, period - f);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let centre = vec4<f32>(fz3(src[i].xyz), clamp(fz(src[i].w), 0.0, 1.0));
    let e = field[i];
    var grad = vec3<f32>(0.0);
    if (e.w > 1e-5) { grad = e.xyz / e.w; }
    let raw = clamp((grad.z - k(0u)) / 0.05, 0.0, 1.0);
    let m = select(0.0, pow(raw, k(1u)), raw > 0.0);
    let mode = u32(k(15u));
    if (mode == 3u) { dst[i] = vec4<f32>(m, m, m, 1.0); return; }
    if (m <= 0.0 || (mode == 1u && centre.w <= 0.0)) {
        dst[i] = select(vec4<f32>(0.5, 0.5, 0.0, 1.0), centre, mode == 1u);
        return;
    }
    let normal = select(vec2<f32>(0.0), grad.xy / max(grad.z, 1e-20), grad.z > 1e-5);
    var c = vec2<f32>(0.0);
    var dir = vec2<f32>(1.0, 0.0);
    if (k(16u) > 0.0) {
        c = curl(vec2<f32>(g.xy));
        dir = unit_or(c, dir);
    }
    let flow = unit_or(mix(normal, dir, k(2u)), vec2<f32>(0.0));
    if (mode == 2u) { dst[i] = vec4<f32>(0.5 + 0.5 * flow * m, m, 1.0); return; }
    var rgb = centre.xyz;
    if (k(17u) > 0.0) {
        let base = vec2<f32>(g.xy) + flow * k(6u) * m;
        let chroma = vec2<f32>(normal.x * k(10u) - normal.y * k(11u), normal.x * k(11u) + normal.y * k(10u)) * k(6u) * m;
        rgb = vec3<f32>(0.0);
        for (var n = 0u; n < u.i0; n++) {
            let tap = taps[n];
            let t = clamp(0.5 + 0.5 * tap.w, 0.0, 1.0);
            let s = sample(fold(base + chroma * k(7u) * mix(-k(9u), k(8u), t)));
            if (s.w > 0.0) { rgb += s.xyz / min(s.w, 1.0) * tap.xyz; }
        }
    }
    if (k(14u) > 1e-5) {
        let n = clamp(dot(normal, vec2<f32>(k(12u), k(13u))) * 0.5 + 0.5, 0.0, 1.0);
        let n4 = n * n * n * n;
        let phase = grad.z * 10.0 + k(5u) * 0.05 + c.x * 0.6;
        rgb += (0.5 + 0.5 * cos(6.283185307 * fract(phase + vec3<f32>(0.0, 0.33, 0.67)))) * n4 * n4 * m * k(14u);
    }
    dst[i] = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), centre.w);
}
"#
);

/// The hash values each octave of `effect::curl_noise` reads over the
/// frame. `None` when there are too many.
///
/// Two entries per octave go with them: `[x, y, row length, offset]`,
/// where (x, y) is pixel (0, 0) relative to the octave's first lattice
/// value, and the 2x2 matrix from pixels to lattice cells. A large seed
/// puts the noise a million cells from the origin, where an f32 keeps
/// only an eighth of a cell; relative coordinates stay exact.
fn lattice(s: &Settings, w: usize, h: usize) -> Option<(Vec<[f32; 4]>, Vec<f32>)> {
    let scale = 1.0 / s.noise_scale.max(1.0) as f64;
    let turn = |[x, y]: [f64; 2]| [0.8 * x + 0.6 * y, -0.6 * x + 0.8 * y];
    let seed = s.seed as f64 * 17.0;
    let mut origin = [seed + s.anim_time() as f64 * 0.015, seed];
    let (mut dx, mut dy) = ([scale, 0.0], [0.0, scale]);
    let mut freq = 1.0f64;
    let mut octaves = Vec::new();
    let mut rows = Vec::new();
    let mut total = 0usize;
    for _ in 0..s.turbulence_detail.clamp(1, 8) {
        let axis = |i: usize| {
            let (o, mx, my) = (origin[i] * freq, dx[i] * freq, dy[i] * freq);
            let (fx, fy) = (mx * (w - 1) as f64, my * (h - 1) as f64);
            // one cell of slack for rounding, one for the far corner
            let lo = (o + fx.min(0.0) + fy.min(0.0)).floor() - 1.0;
            let hi = (o + fx.max(0.0) + fy.max(0.0)).floor() + 2.0;
            (
                lo as i64,
                (hi - lo) as usize + 1,
                (o - lo) as f32,
                mx as f32,
                my as f32,
            )
        };
        let ((lx, nx, ox, xx, xy), (ly, ny, oy, yx, yy)) = (axis(0), axis(1));
        octaves.push([ox, oy, nx as f32, total as f32]);
        octaves.push([xx, xy, yx, yy]);
        total = total.checked_add(nx.checked_mul(ny)?)?;
        if total > MAX_LATTICE {
            return None;
        }
        rows.extend((0..ny as i64).map(|j| (lx, ly + j, nx as i64)));
        (origin, dx, dy) = (turn(origin), turn(dx), turn(dy));
        freq *= 2.03;
    }
    let values = par_map(rows.len(), workers_for(total, 20_000, 16), |r| {
        let (lx, y, nx) = rows[r];
        (0..nx)
            .map(|i| effect::hash2((lx + i) as f32, y as f32))
            .collect::<Vec<f32>>()
    });
    Some((octaves, values.concat()))
}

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
    if s.is_identity() {
        return None;
    }
    let needs_noise = s.turbulence > EFFECT_EPSILON
        || (s.output_mode == OutputMode::Composite && s.iridescence > EFFECT_EPSILON);
    let (octaves, values) = if needs_noise {
        lattice(&s, w, h)?
    } else {
        (vec![[0.0; 4]; 2], vec![0.0])
    };
    let taps = effect::spectral_table(s.dispersion_steps, s.sampling_quality.is_fast());
    let (warp_sin, warp_cos) =
        ae_detmath::sin_cos(ae_detmath::to_radians(s.warp_rotation_deg as f64));
    let (light_sin, light_cos) =
        ae_detmath::sin_cos(ae_detmath::to_radians(s.light_angle_deg as f64));
    let sweep = s.dispersion > EFFECT_EPSILON && s.strength > 0.0;
    let u = gpu.block(
        w,
        h,
        [taps.len() as u32, octaves.len() as u32 / 2],
        &[
            s.threshold / 255.0 * 0.12,
            1.0 / s.contrast.max(0.01),
            s.turbulence,
            0.0,
            0.0,
            s.anim_time(),
            s.strength,
            s.dispersion,
            s.warp_red,
            s.warp_blue,
            warp_cos as f32,
            warp_sin as f32,
            light_cos as f32,
            light_sin as f32,
            s.iridescence,
            s.output_mode as i32 as f32,
            f32::from(needs_noise),
            f32::from(sweep),
        ],
    );
    let premul = gpu.plane("de.premul", w, h);
    let field = gpu.plane("de.field", w, h);
    let tmp = gpu.plane("de.tmp", w, h);
    let dst = gpu.plane("de.dst", w, h);
    let mut enc = gpu.encoder();
    gpu.pass(&mut enc, PREMULTIPLY, &[src, &premul, &u], w, h);
    let step = gpu.block(w, h, [0; 2], &[s.detection_scale]);
    gpu.pass(&mut enc, FIELD, &[&premul, &field, &step], w, h);
    let r = (s.radius as f64 / 3.0f64.sqrt()).round() as usize;
    if r > 0 {
        let kernel = vec![1.0 / (2 * r + 1) as f32; 2 * r + 1];
        for _ in 0..3 {
            gpu.convolve(
                &mut enc,
                &field,
                &tmp,
                &kernel,
                ae_gpu::fx::Axis::Y,
                Edge::Clamp,
                w,
                h,
            );
            gpu.convolve(
                &mut enc,
                &tmp,
                &field,
                &kernel,
                ae_gpu::fx::Axis::X,
                Edge::Clamp,
                w,
                h,
            );
        }
    }
    let taps = gpu.upload(&taps);
    let octaves = gpu.upload(&octaves);
    let values = gpu.upload(&values);
    let grid = (ae_gpu::groups(w, 8), ae_gpu::groups(h, 8), 1);
    gpu.dispatch(
        &mut enc,
        COMPOSE,
        &[src, &premul, &field, &taps, &octaves, &values, &dst, &u],
        grid,
    );
    Some((enc, dst))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The relative lattice coordinates against the noise position
    /// evaluated in f64, far from the origin.
    #[test]
    fn lattice_coordinates_stay_exact_for_large_seeds() {
        let s = Settings {
            seed: 4096,
            turbulence_detail: 7,
            noise_scale: 430.0,
            ..Settings::default()
        };
        let (octaves, values) = lattice(&s, 1280, 720).unwrap();
        for (x, y) in [
            (0.0f64, 0.0f64),
            (1279.0, 0.0),
            (0.0, 719.0),
            (1279.0, 719.0),
            (333.0, 511.0),
        ] {
            let mut q = [4096.0 * 17.0 + x / 430.0, 4096.0 * 17.0 + y / 430.0];
            let mut freq = 1.0f64;
            for pair in octaves.chunks(2) {
                let ([ox, oy, row, start], [xx, xy, yx, yy]) = (pair[0], pair[1]);
                let z = [
                    ox + (xx * x as f32 + xy * y as f32),
                    oy + (yx * x as f32 + yy * y as f32),
                ];
                let want = [q[0] * freq, q[1] * freq];
                for i in 0..2 {
                    let d = (z[i] as f64 - want[i]).rem_euclid(1.0);
                    assert!(d.min(1.0 - d) < 2e-4, "cell error {d}");
                }
                let at = (start + z[1].floor() * row + z[0].floor()) as usize;
                let near = |v: f64| (v - 0.01).floor() != (v + 0.01).floor();
                if !near(want[0]) && !near(want[1]) {
                    assert_eq!(
                        values[at],
                        effect::hash2(want[0].floor() as f32, want[1].floor() as f32)
                    );
                }
                q = [0.8 * q[0] + 0.6 * q[1], -0.6 * q[0] + 0.8 * q[1]];
                freq *= 2.03;
            }
        }
    }

    #[test]
    fn gpu_matches_cpu() {
        let (w, h) = (900, 600);
        let img = Image::new(w, h, ae_gpu::fx::testing::frame(w, h, false));
        let d = Settings::default();
        for (name, s) in [
            ("defaults", d),
            (
                "fine noise, seed",
                Settings {
                    turbulence: 1.0,
                    turbulence_detail: 7,
                    noise_scale: 90.0,
                    seed: -7,
                    frame: 40,
                    ..d
                },
            ),
            (
                "fast, no noise",
                Settings {
                    turbulence: 0.0,
                    iridescence: 0.0,
                    sampling_quality: effect::SamplingQuality::Fast,
                    warp_rotation_deg: 70.0,
                    ..d
                },
            ),
            (
                "flow",
                Settings {
                    output_mode: OutputMode::Flow,
                    radius: 6.0,
                    ..d
                },
            ),
            (
                "mask",
                Settings {
                    output_mode: OutputMode::Mask,
                    detection_scale: 3.3,
                    contrast: 2.0,
                    ..d
                },
            ),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            // displaced samples land on either side of a hard edge
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 5e-3);
        }
    }
}
