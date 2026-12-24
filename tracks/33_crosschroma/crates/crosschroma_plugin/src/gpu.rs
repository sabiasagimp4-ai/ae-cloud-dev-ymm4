//! GPU mode for CrossChroma: the whole pass (premultiply, Sobel
//! gradients, the three gradient walks, the modulation filter, the
//! mix) runs as two WGSL compute passes per iteration through
//! `ae_gpu`. The shader follows `effect.rs` step for step (same tap
//! order, same fallbacks, same clamps). f32 on the GPU is not
//! bit-identical to the CPU (division / sqrt / pow rounding, fused
//! multiply-adds), accepted bound: max |Δ| <= 1 % of full scale
//! (see the tests). Any GPU failure or `ONMK_NO_GPU` falls back to
//! the CPU reference in `effect.rs`.

use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::Image;

use crate::effect::{self, Channel, Settings};

/// Straight input -> premultiplied working copy. `sanitize = 1` on
/// the first iteration makes the raw host values finite (NaN/Inf ->
/// 0) and clamps alpha to 0..1, exactly as `render_with_workers`.
const PREP: &str = r#"
struct U {
    w: u32, h: u32, steps: u32, fast: u32,
    intensity: f32, edge_radius: f32, edge_gain: f32, edge_gamma: f32,
    sn: f32, cs: f32, blur: f32, morph: f32,
    filter_radius: f32, mix: f32, filter_on: u32, invert: u32,
    drv: vec4<u32>, mods: vec4<u32>, sanitize: vec4<u32>,
};
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> pm: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
fn fz(v: f32) -> f32 {
    if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; }
    return v;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.w * u.h) { return; }
    var p = src[i];
    if (u.sanitize.x == 1u) {
        p = vec4<f32>(fz(p.x), fz(p.y), fz(p.z), clamp(fz(p.w), 0.0, 1.0));
    }
    pm[i] = vec4<f32>(p.x * p.w, p.y * p.w, p.z * p.w, p.w);
}
"#;

const MAIN: &str = r#"
struct U {
    w: u32, h: u32, steps: u32, fast: u32,
    intensity: f32, edge_radius: f32, edge_gain: f32, edge_gamma: f32,
    sn: f32, cs: f32, blur: f32, morph: f32,
    filter_radius: f32, mix: f32, filter_on: u32, invert: u32,
    drv: vec4<u32>, mods: vec4<u32>, sanitize: vec4<u32>,
};
@group(0) @binding(0) var<storage, read> pm: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;

const AEPS: f32 = 1e-6;
const GEPS: f32 = 1e-5;

fn fetch(xi: i32, yi: i32) -> vec4<f32> {
    let x = clamp(xi, 0, i32(u.w) - 1);
    let y = clamp(yi, 0, i32(u.h) - 1);
    return pm[u32(y) * u.w + u32(x)];
}

fn samp(x: f32, y: f32) -> vec4<f32> {
    let x0 = floor(x);
    let y0 = floor(y);
    let fx = x - x0;
    let fy = y - y0;
    let xi = i32(x0);
    let yi = i32(y0);
    let c00 = fetch(xi, yi);
    let c10 = fetch(xi + 1, yi);
    let c01 = fetch(xi, yi + 1);
    let c11 = fetch(xi + 1, yi + 1);
    let top = c00 * (1.0 - fx) + c10 * fx;
    let bottom = c01 * (1.0 - fx) + c11 * fx;
    return top * (1.0 - fy) + bottom * fy;
}

fn unpremul(c: vec4<f32>) -> vec4<f32> {
    if (c.w > AEPS) { return vec4<f32>(c.x / c.w, c.y / c.w, c.z / c.w, c.w); }
    return vec4<f32>(0.0, 0.0, 0.0, c.w);
}

fn luma(s: vec4<f32>) -> f32 {
    return s.x * 0.2126 + s.y * 0.7152 + s.z * 0.0722;
}

fn signals(s: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(s.x, s.y, s.z, luma(s));
}

fn sel(s: vec4<f32>, ch: u32) -> f32 {
    switch ch {
        case 0u: { return s.x; }
        case 1u: { return s.y; }
        case 2u: { return s.z; }
        case 3u: { return luma(s); }
        default: { return 1.0; }
    }
}

fn selg(g: vec4<f32>, ch: u32) -> f32 {
    switch ch {
        case 0u: { return g.x; }
        case 1u: { return g.y; }
        case 2u: { return g.z; }
        case 3u: { return g.w; }
        default: { return 0.0; }
    }
}

fn sample_signals(x: f32, y: f32, fb: vec4<f32>) -> vec4<f32> {
    let c = samp(x, y);
    if (c.w > AEPS) { return signals(unpremul(c)); }
    return fb;
}

fn sample_channel(x: f32, y: f32, ch: u32, fb: f32) -> f32 {
    let c = samp(x, y);
    if (c.w > AEPS) { return sel(unpremul(c), ch); }
    return fb;
}

struct G2 { gx: vec4<f32>, gy: vec4<f32>, };

fn signal_gradient(x: f32, y: f32, fb: vec4<f32>) -> G2 {
    let r = u.edge_radius;
    if (u.fast == 1u) {
        let a = sample_signals(x - 0.5 * r, y - 0.5 * r, fb);
        let b = sample_signals(x + 0.5 * r, y - 0.5 * r, fb);
        let c = sample_signals(x - 0.5 * r, y + 0.5 * r, fb);
        let d = sample_signals(x + 0.5 * r, y + 0.5 * r, fb);
        return G2((b + d) - (a + c), (c + d) - (a + b));
    }
    var gx = vec4<f32>(0.0);
    var gy = vec4<f32>(0.0);
    // row-major taps, skipping the centre; SOBEL_X / SOBEL_Y weights
    var t = sample_signals(x - r, y - r, fb);
    gx += -1.0 * t; gy += -1.0 * t;
    t = sample_signals(x, y - r, fb);
    gy += -2.0 * t;
    t = sample_signals(x + r, y - r, fb);
    gx += 1.0 * t; gy += -1.0 * t;
    t = sample_signals(x - r, y, fb);
    gx += -2.0 * t;
    t = sample_signals(x + r, y, fb);
    gx += 2.0 * t;
    t = sample_signals(x - r, y + r, fb);
    gx += -1.0 * t; gy += 1.0 * t;
    t = sample_signals(x, y + r, fb);
    gy += 2.0 * t;
    t = sample_signals(x + r, y + r, fb);
    gx += 1.0 * t; gy += 1.0 * t;
    return G2(gx * 0.25, gy * 0.25);
}

fn channel_gradient(x: f32, y: f32, ch: u32, fb: f32) -> vec2<f32> {
    let r = u.edge_radius;
    if (u.fast == 1u) {
        let a = sample_channel(x - 0.5 * r, y - 0.5 * r, ch, fb);
        let b = sample_channel(x + 0.5 * r, y - 0.5 * r, ch, fb);
        let c = sample_channel(x - 0.5 * r, y + 0.5 * r, ch, fb);
        let d = sample_channel(x + 0.5 * r, y + 0.5 * r, ch, fb);
        return vec2<f32>((b + d) - (a + c), (c + d) - (a + b));
    }
    var gx = 0.0;
    var gy = 0.0;
    var t = sample_channel(x - r, y - r, ch, fb);
    gx += -1.0 * t; gy += -1.0 * t;
    t = sample_channel(x, y - r, ch, fb);
    gy += -2.0 * t;
    t = sample_channel(x + r, y - r, ch, fb);
    gx += 1.0 * t; gy += -1.0 * t;
    t = sample_channel(x - r, y, ch, fb);
    gx += -2.0 * t;
    t = sample_channel(x + r, y, ch, fb);
    gx += 2.0 * t;
    t = sample_channel(x - r, y + r, ch, fb);
    gx += -1.0 * t; gy += 1.0 * t;
    t = sample_channel(x, y + r, ch, fb);
    gy += 2.0 * t;
    t = sample_channel(x + r, y + r, ch, fb);
    gx += 1.0 * t; gy += 1.0 * t;
    return vec2<f32>(gx * 0.25, gy * 0.25);
}

fn walk(x: f32, y: f32, g0: vec2<f32>, drv: u32, dv: f32) -> vec2<f32> {
    let step_scale = u.intensity / f32(u.steps);
    var d = vec2<f32>(x, y);
    var g = g0;
    for (var step = 0u; step < u.steps; step++) {
        var prev = d;
        if (step > 0u) { g = channel_gradient(d.x, d.y, drv, dv); }
        let len = sqrt(g.x * g.x + g.y * g.y);
        if (len <= GEPS) { break; }
        let inv = 1.0 / len;
        let dx = g.x * inv;
        let dy = g.y * inv;
        let base = clamp(len * u.edge_gain, 0.0, 1.0);
        var amount = base;
        if (u.edge_gamma != 1.0) {
            if (base > 0.0) { amount = pow(base, u.edge_gamma); } else { amount = 0.0; }
        }
        let rx = dx * u.cs - dy * u.sn;
        let ry = dx * u.sn + dy * u.cs;
        d.x += rx * (amount * step_scale);
        d.y += ry * (amount * step_scale);
        if (step > 0u && d.x == prev.x && d.y == prev.y) { break; }
    }
    return d;
}

fn process(x: f32, y: f32, center: vec4<f32>, g: G2, c: u32) -> f32 {
    let drv = u.drv[c];
    let cv = sel(center, c);
    let dv = sel(center, drv);
    let d = walk(x, y, vec2<f32>(selg(g.gx, drv), selg(g.gy, drv)), drv, dv);
    var value = sample_channel(d.x, d.y, c, cv);
    if (u.filter_on == 1u) {
        let fr = u.filter_radius;
        var sum = 0.0;
        var dil = value;
        var ero = value;
        for (var oy = -1; oy <= 1; oy++) {
            for (var ox = -1; ox <= 1; ox++) {
                var tap = value;
                if (ox != 0 || oy != 0) {
                    tap = sample_channel(d.x + f32(ox) * fr, d.y + f32(oy) * fr, c, cv);
                }
                sum += tap;
                dil = max(dil, tap);
                ero = min(ero, tap);
            }
        }
        let blurred = sum / 9.0;
        var m = sel(center, u.mods[c]);
        if (u.invert == 1u) { m = 1.0 - m; }
        value += (blurred - value) * clamp(u.blur * m, 0.0, 1.0);
        value += (dil - value) * clamp(u.morph * m, 0.0, 1.0);
        value += (ero - value) * clamp(-u.morph * m, 0.0, 1.0);
    }
    return value;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.w || gid.y >= u.h) { return; }
    let x = f32(gid.x);
    let y = f32(gid.y);
    let center = unpremul(samp(x, y));
    let g = signal_gradient(x, y, signals(center));
    let r = process(x, y, center, g, 0u);
    let gg = process(x, y, center, g, 1u);
    let b = process(x, y, center, g, 2u);
    let a = center.w;
    var rgb = clamp(center.xyz + (vec3<f32>(r, gg, b) - center.xyz) * u.mix, vec3<f32>(0.0), vec3<f32>(1.0));
    if (a <= 0.0) { rgb = vec3<f32>(0.0); }
    dst[gid.y * u.w + gid.x] = vec4<f32>(rgb, a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    w: u32,
    h: u32,
    steps: u32,
    fast: u32,
    intensity: f32,
    edge_radius: f32,
    edge_gain: f32,
    edge_gamma: f32,
    sn: f32,
    cs: f32,
    blur: f32,
    morph: f32,
    filter_radius: f32,
    mix: f32,
    filter_on: u32,
    invert: u32,
    drv: [u32; 4],
    mods: [u32; 4],
    sanitize: [u32; 4],
}

pub fn render(settings: Settings, input: &Image) -> Image {
    try_gpu(settings, input).unwrap_or_else(|| effect::render(settings, input))
}

/// `region` of the result: the whole layer is rendered and cropped,
/// as in [`effect::render_region`].
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

pub fn try_gpu(settings: Settings, input: &Image) -> Option<Image> {
    let (w, h) = (input.width, input.height);
    let out = ae_gpu::filter(&input.pixels, |gpu, src| record(settings, gpu, src, w, h))?;
    Some(Image::new(w, h, out))
}

/// Records the effect on the straight frame in `src` (see
/// [`ae_gpu::Recorded`]).
pub fn record(
    settings: Settings,
    gpu: &mut ae_gpu::Gpu,
    src: &ae_gpu::wgpu::Buffer,
    w: usize,
    h: usize,
) -> ae_gpu::Recorded {
    let s = settings.sanitized();
    let n = w * h;
    // Iterations 0 is the identity: the CPU path is a plain copy.
    if n == 0 || s.iterations == 0 {
        return None;
    }
    let bytes = (n * 16) as u64;
    let theta = ae_detmath::to_radians(s.angle_deg as f64);
    let (sn, cs) = ae_detmath::sin_cos(theta);
    let ch = |c: Channel| c.index() as u32;
    let d = s.drivers();
    let m = s.modulation_channels();
    let base = Uniforms {
        w: w as u32,
        h: h as u32,
        steps: s.steps,
        fast: (s.edge_radius <= effect::FAST_GRADIENT_MAX_RADIUS) as u32,
        intensity: s.intensity,
        edge_radius: s.edge_radius,
        edge_gain: s.edge_gain,
        edge_gamma: s.edge_gamma,
        sn: sn as f32,
        cs: cs as f32,
        blur: s.blur,
        morph: s.morphology,
        filter_radius: s.filter_radius,
        mix: s.mix,
        filter_on: s.filter_enabled() as u32,
        invert: s.invert_modulation as u32,
        drv: [ch(d[0]), ch(d[1]), ch(d[2]), 0],
        mods: [ch(m[0]), ch(m[1]), ch(m[2]), 0],
        sanitize: [1, 0, 0, 0],
    };
    let first = gpu.uniform(&base);
    let later = gpu.uniform(&Uniforms {
        sanitize: [0; 4],
        ..base
    });
    let pm = gpu.reuse("cc.pm", bytes);
    let dst = gpu.reuse("cc.dst", bytes);
    let mut enc = gpu.encoder();
    for it in 0..s.iterations {
        let (inp, u) = if it == 0 {
            (src, &first)
        } else {
            (&dst, &later)
        };
        gpu.dispatch(
            &mut enc,
            PREP,
            &[inp, &pm, u],
            (ae_gpu::groups(n, 256), 1, 1),
        );
        gpu.dispatch(
            &mut enc,
            MAIN,
            &[&pm, &dst, u],
            (ae_gpu::groups(w, 16), ae_gpu::groups(h, 16), 1),
        );
    }
    Some((enc, dst))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect::{Modulation, Routing};

    fn frame(w: usize, h: usize) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let n = (((x * 7919 + y * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.15;
                let r = (0.5 + 0.5 * (fx * 13.0 + fy * 3.0).sin() + n).clamp(0.0, 1.0);
                let g = (0.5 + 0.5 * (fy * 9.0 - fx * 5.0).cos() - n).clamp(0.0, 1.0);
                let b = ((x / 64 + y / 64) % 2) as f32 * 0.6 + 0.2 * fx;
                let a = if (x / 200 + y / 150) % 5 == 0 {
                    0.0
                } else if x % 97 < 10 {
                    0.5
                } else {
                    1.0
                };
                px.push([r, g, b, a]);
            }
        }
        Image::new(w, h, px)
    }

    fn cases() -> Vec<(&'static str, Settings)> {
        let d = Settings::default();
        vec![
            ("default", d),
            (
                "angle0 luma steps16",
                Settings {
                    angle_deg: 0.0,
                    routing: Routing::Luma,
                    steps: 16,
                    ..d
                },
            ),
            (
                "sobel r3 gamma2 filter",
                Settings {
                    edge_radius: 3.0,
                    edge_gamma: 2.0,
                    blur: 1.0,
                    morphology: 0.5,
                    filter_radius: 2.0,
                    ..d
                },
            ),
            (
                "custom erode invert iter3",
                Settings {
                    routing: Routing::Custom,
                    custom_driver: [Channel::Luma, Channel::R, Channel::None],
                    modulation: Modulation::Custom,
                    custom_mod: [Channel::G, Channel::Luma, Channel::None],
                    invert_modulation: true,
                    morphology: -0.7,
                    iterations: 3,
                    mix: 0.8,
                    ..d
                },
            ),
        ]
    }

    #[test]
    fn gpu_matches_cpu_within_tolerance() {
        let img = frame(1920, 1080);
        for (name, s) in cases() {
            let Some(gpu) = try_gpu(s, &img) else {
                eprintln!("no GPU; skipping");
                return;
            };
            let st = stats(&gpu.pixels, &effect::render(s, &img).pixels);
            eprintln!("{name}: {st}");
            assert!(st.0 <= 0.01, "{name}: {st:?}");
        }
        let s = Settings::default();
        let r = Region {
            x: 300,
            y: 200,
            width: 900,
            height: 500,
        };
        let a = render_region(s, &img, r);
        let st = stats(&a.pixels, &effect::render_region(s, &img, r).pixels);
        eprintln!("region: {st}");
        assert!(st.0 <= 0.01);
    }

    #[test]
    #[ignore]
    fn zz_gpu_bench() {
        let img = frame(1920, 1080);
        for (name, s) in cases() {
            let _ = render(s, &img);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let _ = render(s, &img);
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            let t = std::time::Instant::now();
            let cpu = effect::render(s, &img);
            let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
            let st = stats(&render(s, &img).pixels, &cpu.pixels);
            eprintln!("ZZGPU {name}: gpu {best:.1}ms cpu {cpu_ms:.1}ms {st}");
        }
    }

    #[test]
    #[ignore]
    fn zz_gpu_range_bench() {
        let img = frame(1920, 1080);
        let d = Settings::default();
        for s in [
            Settings {
                steps: 64,
                iterations: 8,
                ..d
            },
            Settings {
                steps: effect::MAX_STEPS,
                iterations: effect::MAX_ITERATIONS,
                blur: 1.0,
                filter_radius: effect::MAX_FILTER_RADIUS,
                edge_radius: effect::MAX_EDGE_RADIUS,
                ..d
            },
        ] {
            let Some(_) = try_gpu(s, &img) else {
                eprintln!("no GPU");
                return;
            };
            let t = std::time::Instant::now();
            let g = try_gpu(s, &img).unwrap();
            eprintln!(
                "ZZGPU steps {} iter {} {:.0}ms finite {}",
                s.steps,
                s.iterations,
                t.elapsed().as_secs_f64() * 1e3,
                g.pixels.iter().flatten().all(|v| v.is_finite())
            );
        }
        // parity at the new Steps / radius maxima, one iteration
        let s = Settings {
            steps: effect::MAX_STEPS,
            edge_radius: effect::MAX_EDGE_RADIUS,
            filter_radius: effect::MAX_FILTER_RADIUS,
            blur: 1.0,
            edge_gain: effect::MAX_EDGE_GAIN,
            ..d
        };
        let st = stats(
            &try_gpu(s, &img).unwrap().pixels,
            &effect::render(s, &img).pixels,
        );
        eprintln!("ZZGPU max parity: {st}");
        let s = Settings {
            steps: 64,
            edge_radius: 64.0,
            filter_radius: 64.0,
            blur: 1.0,
            edge_gain: 20.0,
            ..d
        };
        let st = stats(
            &try_gpu(s, &img).unwrap().pixels,
            &effect::render(s, &img).pixels,
        );
        eprintln!("ZZGPU old-max parity: {st}");
        let s = Settings {
            edge_radius: 0.0,
            ..d
        };
        let st = stats(
            &try_gpu(s, &img).unwrap().pixels,
            &effect::render(s, &img).pixels,
        );
        eprintln!("ZZGPU r0 parity: {st}");
    }

    #[derive(Debug)]
    struct St(f64, f64, usize);
    impl std::fmt::Display for St {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(
                f,
                "max|Δ| {:.3e} ({:.3} LSB) RMSE {:.3e} 8bit-diff px {}",
                self.0,
                self.0 * 255.0,
                self.1,
                self.2
            )
        }
    }
    fn stats(a: &[[f32; 4]], b: &[[f32; 4]]) -> St {
        let (mut m, mut ss, mut d8) = (0.0f64, 0.0f64, 0usize);
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
        for (x, y) in a.iter().zip(b) {
            let mut differs = false;
            for c in 0..4 {
                let d = (x[c] - y[c]) as f64;
                m = m.max(d.abs());
                ss += d * d;
                differs |= q(x[c]) != q(y[c]);
            }
            d8 += differs as usize;
        }
        St(m, (ss / (a.len() * 4) as f64).sqrt(), d8)
    }
}
