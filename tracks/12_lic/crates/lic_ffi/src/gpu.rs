//! GPU version of LIC (wgpu compute through `ae_gpu`): the same
//! smoothed tangent field, streamline steps and kernels as
//! `effect::render`, in f32. The noise (a 64-bit hash) is made on the
//! CPU and kept between frames. Used by the FFI only.
//!
//! Streamline positions are kept relative to their pixel: a position in
//! frame coordinates loses so many bits in f32 that every tenth pixel
//! would pick up a neighbouring noise cell somewhere on its way.

use std::sync::Mutex;

use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

use crate::effect::{self, Settings};

const PREMULTIPLY: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let a = max(fz(src[i].w), 0.0);
    dst[i] = vec4<f32>(fz3(src[i].xyz) * a, a);
}
"#
);

/// Structure tensor (xx, xy, yy) of the premultiplied colour.
const TENSOR: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let xm = g.x - min(g.x, 1u);
    let xp = min(g.x + 1u, u.w - 1u);
    let row = g.y * u.w;
    let up = (g.y - min(g.y, 1u)) * u.w;
    let dn = min(g.y + 1u, u.h - 1u) * u.w;
    let a = src[up + xm].xyz; let b = src[up + g.x].xyz; let c = src[up + xp].xyz;
    let d = src[row + xm].xyz; let e = src[row + xp].xyz;
    let f = src[dn + xm].xyz; let m = src[dn + g.x].xyz; let n = src[dn + xp].xyz;
    let gx = ((c + 2.0 * e + n) - (a + 2.0 * d + f)) * 0.25;
    let gy = ((f + 2.0 * m + n) - (a + 2.0 * b + c)) * 0.25;
    dst[row + g.x] = vec4<f32>(dot(gx, gx), dot(gx, gy), dot(gy, gy), 0.0);
}
"#
);

/// k: 1 / length per channel, reach, lengths, contrast, cells per step,
/// mix. u.i0: texture (1 noise, 2 image, 3 noise on image).
const TRACE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> premul: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tensor: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> noise: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> u: U;
// `Orientation::from_tensor`; l1 - e is taken from the determinant
// where the subtraction would cancel
fn tangent(i: u32) -> vec2<f32> {
    let t = tensor[i];
    let q = t.x - t.z;
    let d = sqrt(q * q + 4.0 * t.y * t.y);
    var a = 0.5 * (d - q);
    if (q > 0.0) { a = 2.0 * t.y * t.y / max(d + q, 1e-37); }
    let v = vec2<f32>(a, -t.y);
    let m = max(abs(v.x), abs(v.y));
    if (m > 0.0) { return normalize(v / m); }
    return select(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), q > 0.0);
}
// positions `p` are relative to the pixel `home`
var<private> home: vec2<i32>;
struct Corner { a: vec2<u32>, b: vec2<u32>, f: vec2<f32> };
fn corner(p: vec2<f32>) -> Corner {
    let q = p - 0.5;
    let top = vec2<i32>(i32(u.w) - 1, i32(u.h) - 1);
    let c = home + vec2<i32>(floor(q));
    return Corner(
        vec2<u32>(clamp(c, vec2<i32>(0), top)),
        vec2<u32>(clamp(c + 1, vec2<i32>(0), top)),
        q - floor(q));
}
fn align(i: u32, d: vec2<f32>) -> vec2<f32> {
    let t = tangent(i);
    return select(t, -t, dot(t, d) < 0.0);
}
fn direction(p: vec2<f32>, nearest: u32, d: vec2<f32>) -> vec2<f32> {
    let c = corner(p);
    let v = mix(
        mix(align(c.a.y * u.w + c.a.x, d), align(c.a.y * u.w + c.b.x, d), c.f.x),
        mix(align(c.b.y * u.w + c.a.x, d), align(c.b.y * u.w + c.b.x, d), c.f.x), c.f.y);
    let l = length(v);
    if (l > 0.0) { return v / l; }
    return align(nearest, d);
}
fn image_at(p: vec2<f32>) -> vec4<f32> {
    let c = corner(p);
    return mix(
        mix(premul[c.a.y * u.w + c.a.x], premul[c.a.y * u.w + c.b.x], c.f.x),
        mix(premul[c.b.y * u.w + c.a.x], premul[c.b.y * u.w + c.b.x], c.f.x), c.f.y);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let alpha = fz(src[i].w);
    if (!(alpha > 1.0 / 65536.0)) { dst[i] = vec4<f32>(0.0, 0.0, 0.0, alpha); return; }
    home = vec2<i32>(g.xy);
    let own = fz3(src[i].xyz);
    let image = u.i0 == 2u;
    let inv = vec3<f32>(k(0u), k(1u), k(2u));
    let lens = vec3<f32>(k(4u), k(5u), k(6u));
    var acc = select(vec3<f32>(noise[i]), premul[i].xyz, image);
    var acc_a = vec3<f32>(select(1.0, premul[i].w, image));
    var sum = vec3<f32>(1.0);
    var sum2 = vec3<f32>(1.0);
    for (var side = 0; side < 2; side++) {
        var p = vec2<f32>(0.5);
        var d = tangent(i);
        if (side == 1) { d = -d; }
        for (var n = 1.0; n * 0.5 < k(3u); n += 1.0) {
            p += 0.5 * d;
            let cell = home + vec2<i32>(floor(p));
            if (cell.x < 0 || cell.y < 0 || cell.x >= i32(u.w) || cell.y >= i32(u.h)) { break; }
            let j = u32(cell.y) * u.w + u32(cell.x);
            let s = n * 0.5;
            let q = 1.0 - (s * inv) * (s * inv);
            let t = select(vec3<f32>(0.0), q * q, vec3<f32>(s) < lens);
            if (image) {
                let c = image_at(p);
                acc += t * c.xyz;
                acc_a += t * c.w;
            } else {
                acc += t * noise[j];
            }
            sum += t;
            sum2 += t * t;
            d = direction(p, j, d);
        }
    }
    var e: vec3<f32>;
    if (image) {
        e = select(vec3<f32>(0.0), acc / max(acc_a, vec3<f32>(1e-6)), acc_a > vec3<f32>(1.0 / 65536.0));
        e = select(e, own, lens == vec3<f32>(0.0));
    } else {
        let cells = max(sum * sum / sum2 / k(8u), vec3<f32>(1.0));
        e = clamp(0.5 + k(7u) * (acc / sum - 0.5) * sqrt(cells), vec3<f32>(0.0), vec3<f32>(1.0));
        if (u.i0 == 3u) {
            e = select(1.0 - 2.0 * (1.0 - own) * (1.0 - e), 2.0 * own * e, own < vec3<f32>(0.5));
        }
    }
    dst[i] = vec4<f32>(mix(own, e, k(9u)), alpha);
}
"#
);

type NoiseKey = (i32, u32, usize, usize);
static NOISE: Mutex<Option<(NoiseKey, Vec<f32>)>> = Mutex::new(None);

/// The noise frame of `effect`, computed again only when the seed, the
/// grain or the size changes.
fn with_noise<T>(s: &Settings, w: usize, h: usize, f: impl FnOnce(&[f32]) -> T) -> T {
    let mut kept = NOISE.lock().unwrap_or_else(|e| e.into_inner());
    let key = (s.seed, s.grain.to_bits(), w, h);
    if kept.as_ref().is_none_or(|(k, _)| *k != key) {
        let cell = (s.grain as f64, s.grain as f64);
        let mut v = vec![0.0f32; w * h];
        let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
        for_each_row_chunk(&mut v, w, workers, |y0, rows| {
            for (dy, row) in rows.chunks_exact_mut(w).enumerate() {
                for (x, v) in row.iter_mut().enumerate() {
                    *v = effect::noise(s.seed, x as i64, (y0 + dy) as i64, cell);
                }
            }
        });
        *kept = Some((key, v));
    }
    f(&kept.as_ref().expect("filled above").1)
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
    // hosts of the FFI render at full resolution
    if !s.active() || s.max_length() == 0.0 || s.downsample.x != 1.0 || s.downsample.y != 1.0 {
        return None;
    }
    let lengths = [0, 1, 2].map(|c| s.length(c));
    let inv = lengths.map(|l| if l > 0.0 { (1.0 / l) as f32 } else { 0.0 });
    let u = gpu.block(
        w,
        h,
        [s.texture as i32 as u32, 0],
        &[
            inv[0],
            inv[1],
            inv[2],
            s.max_length() as f32,
            lengths[0] as f32,
            lengths[1] as f32,
            lengths[2] as f32,
            s.contrast,
            (s.grain * 2.0).max(1.0),
            s.mix,
        ],
    );
    let premul = gpu.plane("lic.premul", w, h);
    let tensor = gpu.plane("lic.tensor", w, h);
    let tmp = gpu.plane("lic.tmp", w, h);
    let dst = gpu.plane("lic.dst", w, h);
    let noise = if s.texture.uses_noise() {
        with_noise(&s, w, h, |v| gpu.reuse_upload("lic.noise", v))
    } else {
        gpu.reuse("lic.noise", (w * h * 4) as u64)
    };
    let mut enc = gpu.encoder();
    gpu.pass(&mut enc, PREMULTIPLY, &[src, &premul, &u], w, h);
    gpu.pass(&mut enc, TENSOR, &[&premul, &tensor, &u], w, h);
    for _ in 0..2 {
        gpu.box_mean(&mut enc, &tensor, &tmp, &tensor, s.tensor_radius(), w, h);
    }
    let grid = (ae_gpu::groups(w, 8), ae_gpu::groups(h, 8), 1);
    gpu.dispatch(
        &mut enc,
        TRACE,
        &[src, &premul, &tensor, &noise, &dst, &u],
        grid,
    );
    Some((enc, dst))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect::Texture;

    #[test]
    fn gpu_matches_cpu() {
        let (w, h) = (900, 600);
        let img = Image::new(w, h, ae_gpu::fx::testing::frame(w, h, false));
        let d = Settings::default();
        for (name, s, share) in [
            (
                "noise",
                Settings {
                    texture: Texture::Noise,
                    ..d
                },
                0.02,
            ),
            (
                "image",
                Settings {
                    texture: Texture::Image,
                    ..d
                },
                0.02,
            ),
            (
                "noise on image",
                Settings {
                    texture: Texture::NoiseOnImage,
                    grain: 3.0,
                    mix: 0.7,
                    ..d
                },
                0.02,
            ),
        ] {
            let Some(gpu) = try_gpu(s, &img) else { return };
            ae_gpu::fx::testing::compare(name, &gpu.pixels, &effect::render(s, &img).pixels, share);
        }
    }
}
