//! GPU version of AoHue (wgpu compute through `ae_gpu`): the same line
//! detection, three-fold box blur and OKLab gamut search as
//! `effect::render` in f32. Used by the FFI only.

use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;

use crate::effect::{self, OutputMode, Settings, LINE_THRESHOLD_SCALE};

macro_rules! oklab {
    () => {
        r#"
fn cbrt3(v: vec3<f32>) -> vec3<f32> { return sign(v) * pow(abs(v), vec3<f32>(1.0 / 3.0)); }
fn to_lab(c: vec3<f32>) -> vec3<f32> {
    let q = cbrt3(vec3<f32>(
        0.4122214708 * c.x + 0.5363325363 * c.y + 0.0514459929 * c.z,
        0.2119034982 * c.x + 0.6806995451 * c.y + 0.1073969566 * c.z,
        0.0883024619 * c.x + 0.2817188376 * c.y + 0.6299787005 * c.z));
    return vec3<f32>(
        0.2104542553 * q.x + 0.7936177850 * q.y - 0.0040720468 * q.z,
        1.9779984951 * q.x - 2.4285922050 * q.y + 0.4505937099 * q.z,
        0.0259040371 * q.x + 0.7827717662 * q.y - 0.8086757660 * q.z);
}
fn unit3(v: vec3<f32>) -> vec3<f32> { return clamp(fz3(v), vec3<f32>(0.0), vec3<f32>(1.0)); }
"#
    };
}

/// OKLab lightness in x, coverage in y.
const LIGHTNESS: &str = wgsl!(
    oklab!(),
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    var c = fz3(src[i].xyz);
    if (u.i1 == 0u) { c = s2l3(unit3(c)); }
    dst[i] = vec4<f32>(clamp(to_lab(c).x, 0.0, 1.0), clamp(fz(src[i].w), 0.0, 1.0), 0.0, 0.0);
}
"#
);

/// k: threshold, sign, then the disc taps (dx, dy, weight). The small
/// disc of the CPU code (radius 1) is the pixel itself.
const LINES: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let own = src[i].xy;
    var acc = 0.0;
    var sum = 0.0;
    for (var t = 0u; t < u.i0; t++) {
        let q = 2u + t * 3u;
        let x = clampi(i32(g.x) + i32(k(q)), i32(u.w));
        let y = clampi(i32(g.y) + i32(k(q + 1u)), i32(u.h));
        let v = src[u32(y) * u.w + u32(x)].xy;
        acc += v.x * v.y * k(q + 2u);
        sum += v.y * k(q + 2u);
    }
    let dog = own.x - select(own.x, acc / max(sum, 1e-20), sum > 0.0);
    dst[i] = vec4<f32>(select(0.0, 1.0, dog * k(1u) > k(0u) && own.y > 0.0), own.y, 0.0, 0.0);
}
"#
);

/// Coverage-weighted box of radius `u.i0`, cut at the frame edge.
/// Taps are read from shared memory: a run of 256
/// pixels plus its margins per workgroup.
const BOX: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
var<workgroup> run: array<vec2<f32>, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let vertical = u.i1 != 0u;
    let n = i32(select(u.w, u.h, vertical));
    let r = u.i0;
    let base = i32(wg.x * 256u);
    for (var j = li; j < 256u + 2u * r; j += 256u) {
        let p = base + i32(j) - i32(r);
        var v = vec2<f32>(0.0);
        if (p >= 0 && p < n) {
            let s = src[select(wg.y * u.w + u32(p), u32(p) * u.w + wg.y, vertical)];
            v = vec2<f32>(s.x * s.y, s.y);
        }
        run[j] = v;
    }
    workgroupBarrier();
    let x = base + i32(li);
    if (x >= n) { return; }
    var acc = vec2<f32>(0.0);
    for (var j = li; j <= li + 2u * r; j++) { acc += run[j]; }
    let i = select(wg.y * u.w + u32(x), u32(x) * u.w + wg.y, vertical);
    dst[i] = vec4<f32>(select(src[i].x, acc.x / max(acc.y, 1e-20), acc.y > 0.0), src[i].y, 0.0, 0.0);
}
"#
);
const BOX_MAX_RADIUS: i32 = 384;

/// k: exponent, amount, mode (1 composite, 2 lines, 3 inverted)
const COMPOSE: &str = wgsl!(
    oklab!(),
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> line: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> u: U;
fn from_lab(c: vec3<f32>) -> vec3<f32> {
    let q = vec3<f32>(
        c.x + 0.3963377774 * c.y + 0.2158037573 * c.z,
        c.x - 0.1055613458 * c.y - 0.0638541728 * c.z,
        c.x - 0.0894841775 * c.y - 1.2914855480 * c.z);
    let t = q * q * q;
    return vec3<f32>(
        4.0767416621 * t.x - 3.3077115913 * t.y + 0.2309699292 * t.z,
        -1.2684380046 * t.x + 2.6097574011 * t.y - 0.3413193965 * t.z,
        -0.0041960863 * t.x - 0.7034186147 * t.y + 1.7076147010 * t.z);
}
fn gamut(c: vec3<f32>) -> bool { return all(c >= vec3<f32>(0.0)) && all(c <= vec3<f32>(1.0)); }
fn chroma(rgb: vec3<f32>, mask: f32) -> vec3<f32> {
    if (!gamut(rgb)) { return rgb; }
    let lab = to_lab(select(s2l3(rgb), rgb, u.i1 != 0u));
    var lo = 1.0;
    var hi = 1.0 + k(1u) * mask;
    for (var n = 0u; n < u.i0; n++) {
        let m = (lo + hi) * 0.5;
        if (gamut(from_lab(vec3<f32>(lab.x, lab.yz * m)))) { lo = m; } else { hi = m; }
    }
    if (lo == 1.0) { return rgb; }
    let c = from_lab(vec3<f32>(lab.x, lab.yz * lo));
    return select(l2s3(c), c, u.i1 != 0u);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let a = clamp(fz(src[i].w), 0.0, 1.0);
    let v = clamp(line[i].x, 0.0, 1.0);
    let mask = select(0.0, pow(v, k(0u)), v > 0.0);
    var c = fz3(src[i].xyz);
    if (k(2u) == 1.0) {
        if (k(1u) > 0.0 && a > 0.0 && mask > 0.0) { c = chroma(c, mask); }
    } else {
        c = vec3<f32>(select(mask, 1.0 - mask, k(2u) == 2.0));
    }
    dst[i] = vec4<f32>(c, a);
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
    let r = ((s.radius / 3.0f32.sqrt()).round() as i32).max(1);
    if (s.output_mode == OutputMode::Composite && s.amount == 0.0) || r > BOX_MAX_RADIUS {
        return None;
    }
    let linear = u32::from(s.linear);
    let mut a = gpu.plane("aohue.a", w, h);
    let mut b = gpu.plane("aohue.b", w, h);
    let dst = gpu.plane("aohue.dst", w, h);
    let mut enc = gpu.encoder();
    let u = gpu.block(w, h, [0, linear], &[]);
    gpu.pass(&mut enc, LIGHTNESS, &[src, &a, &u], w, h);
    let taps = effect::disc_kernel(1.6);
    let mut f = vec![
        s.line_threshold * LINE_THRESHOLD_SCALE,
        if s.invert_lines { 1.0 } else { -1.0 },
    ];
    f.extend(
        taps.iter()
            .flat_map(|t| [t.dx as f32, t.dy as f32, t.weight]),
    );
    let u = gpu.block(w, h, [taps.len() as u32, 0], &f);
    gpu.pass(&mut enc, LINES, &[&a, &b, &u], w, h);
    std::mem::swap(&mut a, &mut b);
    if s.radius >= 0.5 {
        for _ in 0..3 {
            for (vertical, n, lines) in [(0, w, h), (1, h, w)] {
                let u = gpu.block(w, h, [r as u32, vertical], &[]);
                gpu.dispatch(
                    &mut enc,
                    BOX,
                    &[&a, &b, &u],
                    (ae_gpu::groups(n, 256), lines as u32, 1),
                );
                std::mem::swap(&mut a, &mut b);
            }
        }
    }
    let u = gpu.block(
        w,
        h,
        [effect::GAMUT_SEARCH_STEPS as u32, linear],
        &[
            1.0 / s.contrast.max(0.1),
            s.amount,
            s.output_mode as i32 as f32,
        ],
    );
    gpu.pass(&mut enc, COMPOSE, &[src, &a, &dst, &u], w, h);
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
                "wide",
                Settings {
                    radius: 512.0,
                    amount: 4.0,
                    contrast: 4.0,
                    ..d
                },
            ),
            (
                "lines",
                Settings {
                    output_mode: OutputMode::Lines,
                    radius: 3.0,
                    ..d
                },
            ),
            (
                "inverted, linear",
                Settings {
                    output_mode: OutputMode::LinesInverted,
                    invert_lines: true,
                    linear: true,
                    ..d
                },
            ),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            // the line test is a step: a few seeds of the blur may differ
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, 5e-3);
        }
    }
}
