//! GPU mode for PowerBlur (wgpu compute through `ae_gpu`).
//!
//! The same pipeline as `effect::render`: sanitize on
//! the CPU, then on the GPU the linear decode / floor / power stage
//! and the disc sum + root + encode + mix stage. The expression
//! graph and the tap order are identical; the powers are the GPU's
//! f32 `pow` instead of `ae_detmath`'s f64 one, so the result is not
//! bit-identical to the CPU render (the accepted bound is max |Δ| <=
//! 1 % of full scale; the tests below report the measured values).
//! `effect.rs` is untouched and remains the reference; any GPU
//! failure falls back to it, and `ONMK_NO_GPU` forces it.

use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::Image;
use bytemuck::{Pod, Zeroable};

use crate::effect::{self, disc_spans, effective_exponent, Settings};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    taps: u32,
    negative: u32,
    p: f32,
    inv_p: f32,
    mix: f32,
    /// block grid phase and width (`effect::Grid`)
    xoff: u32,
    block: u32,
    _pad: [u32; 3],
}

const PREPARE: &str = r#"
struct P { w: u32, h: u32, taps: u32, negative: u32, p: f32, inv_p: f32, mix: f32, xoff: u32, block: u32, q0: u32, q1: u32, q2: u32 };
const GUARD: f32 = 1.0e30;
fn finite_guard(v: f32) -> f32 {
    if (v != v) { return 0.0; }
    return clamp(v, -GUARD, GUARD);
}
fn pow_g(x: f32, y: f32) -> f32 {
    if (y == 1.0) { return finite_guard(x); }
    if (x <= 0.0) {
        if (y > 0.0) { return 0.0; }
        return GUARD;
    }
    return finite_guard(pow(x, y));
}
fn srgb_to_linear(v: f32) -> f32 {
    if (v <= 0.04045) { return finite_guard(v / 12.92); }
    return pow_g((v + 0.055) / 1.055, 2.4);
}
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
fn fz(v: f32) -> f32 { if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; } return v; }
// the CPU's sanitize: non-finite colour -> 0, alpha clamped to [0, 1] (NaN -> 0)
fn ld(i: u32) -> vec4<f32> { let q = src[i]; return vec4<f32>(fz(q.x), fz(q.y), fz(q.z), clamp(fz(q.w), 0.0, 1.0)); }
@group(0) @binding(1) var<storage, read_write> own: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> packed: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> U: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= U.w * U.h) { return; }
    let s = ld(i);
    var o = vec3<f32>(0.0);
    for (var c = 0u; c < 3u; c++) {
        let v = srgb_to_linear(s[c]);
        if (U.negative != 0u) { o[c] = max(v, 0.01); } else { o[c] = max(v, 0.0); }
    }
    own[i] = vec4<f32>(o, 0.0);
    let a = s.w;
    packed[i] = vec4<f32>(
        finite_guard(a * pow_g(o.x, U.p)),
        finite_guard(a * pow_g(o.y, U.p)),
        finite_guard(a * pow_g(o.z, U.p)),
        a);
}
"#;

const PREFIX: &str = r#"
struct P { w: u32, h: u32, taps: u32, negative: u32, p: f32, inv_p: f32, mix: f32, xoff: u32, block: u32, q0: u32, q1: u32, q2: u32 };
@group(0) @binding(0) var<storage, read> packed: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> pre: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> U: P;
@group(0) @binding(3) var<storage, read_write> suf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> tot: array<vec4<f32>>;
// per row and block (U.block px, phase U.xoff): pre[x] = sum block start..=x,
// suf[x] = sum x..=block end, tot = block sum (plain additions only)
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let B = U.block;
    let nb = (U.w + U.xoff + B - 1u) / B;
    if (g.x >= nb * U.h) { return; }
    let y = g.x / nb;
    let k = g.x % nb;
    let x0 = max(k * B, U.xoff) - U.xoff;
    let x1 = min(k * B + B, U.w + U.xoff) - U.xoff;
    let row = y * U.w;
    var acc = vec4<f32>(0.0);
    for (var x = x0; x < x1; x++) { acc += packed[row + x]; pre[row + x] = acc; }
    tot[g.x] = acc;
    acc = vec4<f32>(0.0);
    for (var x = x1; x > x0; x--) { acc += packed[row + x - 1u]; suf[row + x - 1u] = acc; }
}
"#;

const COMPOSITE: &str = r#"
struct P { w: u32, h: u32, taps: u32, negative: u32, p: f32, inv_p: f32, mix: f32, xoff: u32, block: u32, q0: u32, q1: u32, q2: u32 };
const GUARD: f32 = 1.0e30;
fn finite_guard(v: f32) -> f32 {
    if (v != v) { return 0.0; }
    return clamp(v, -GUARD, GUARD);
}
fn pow_g(x: f32, y: f32) -> f32 {
    if (y == 1.0) { return finite_guard(x); }
    if (x <= 0.0) {
        if (y > 0.0) { return 0.0; }
        return GUARD;
    }
    return finite_guard(pow(x, y));
}
fn linear_to_srgb(v0: f32) -> f32 {
    let v = max(finite_guard(v0), 0.0);
    if (v <= 0.0031308) { return v * 12.92; }
    return finite_guard(1.055 * pow(v, 1.0 / 2.4) - 0.055);
}
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
fn fz(v: f32) -> f32 { if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; } return v; }
// the CPU's sanitize: non-finite colour -> 0, alpha clamped to [0, 1] (NaN -> 0)
fn ld(i: u32) -> vec4<f32> { let q = src[i]; return vec4<f32>(fz(q.x), fz(q.y), fz(q.z), clamp(fz(q.w), 0.0, 1.0)); }
@group(0) @binding(1) var<storage, read> own: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> packed: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> offs: array<vec2<i32>>;
@group(0) @binding(6) var<storage, read> pre: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> suf: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> tot: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;
fn st(i: u32, v: vec4<f32>) { dst[i] = v; }
@group(0) @binding(5) var<uniform> U: P;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= U.w || g.y >= U.h) { return; }
    let i = g.y * U.w + g.x;
    let s = ld(i);
    if (s.w <= 0.0) { st(i, s); return; }
    let wm = i32(U.w) - 1;
    let hm = i32(U.h) - 1;
    var acc = vec4<f32>(0.0);
    // offs[t] = (dy, half width): one row span of the disc per entry
    let x = i32(g.x);
    let nb = (U.w + U.xoff + U.block - 1u) / U.block;
    for (var t = 0u; t < U.taps; t++) {
        let o = offs[t];
        let sy = u32(clamp(i32(g.y) + o.x, 0, hm));
        let x0 = x - o.y;
        let x1 = x + o.y;
        let a = u32(max(x0, 0));
        let b = u32(min(x1, wm));
        let row = sy * U.w;
        let ka = (a + U.xoff) / U.block;
        let kb = (b + U.xoff) / U.block;
        if (ka == kb) {
            for (var q = a; q <= b; q++) { acc += packed[row + q]; }
        } else {
            acc += suf[row + a];
            for (var k = ka + 1u; k < kb; k++) { acc += tot[sy * nb + k]; }
            acc += pre[row + b];
        }
        if (x0 < 0) { acc += f32(-x0) * packed[sy * U.w]; }
        if (x1 > wm) { acc += f32(x1 - wm) * packed[sy * U.w + u32(wm)]; }
    }
    let m = U.mix;
    var out = vec4<f32>(0.0, 0.0, 0.0, s.w);
    for (var c = 0u; c < 3u; c++) {
        var lin: f32;
        if (acc.w > 1.0e-12) {
            lin = pow_g(max(acc[c] / acc.w, 0.0), U.inv_p);
        } else {
            lin = own[i][c];
        }
        out[c] = s[c] * (1.0 - m) + linear_to_srgb(lin) * m;
    }
    st(i, out);
}
"#;

/// Whole frame: GPU when eligible, the CPU reference otherwise.
#[allow(dead_code)] // tests; the plug-in renders through render_region
pub fn render(settings: Settings, input: &Image) -> Image {
    try_gpu(settings, input).unwrap_or_else(|| effect::render(settings, input))
}

/// `region` of the result for an input whose first pixel is at layer
/// x `x_origin` (the whole input is rendered and cropped, as in
/// `effect::render_region_at`), or `None` once `cancel` returns
/// true. `cancel` is polled before the GPU job and between the CPU
/// render's bands; a GPU job is not interrupted once submitted.
pub fn render_region(
    settings: Settings,
    input: &Image,
    region: Region,
    x_origin: i32,
    cancel: &mut dyn FnMut() -> bool,
) -> Option<Image> {
    if cancel() {
        return None;
    }
    let full = match try_gpu_at(settings, input, x_origin) {
        Some(image) => image,
        None => effect::render_cancellable(settings, input, x_origin, cancel)?,
    };
    Some(if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    })
}

/// The GPU render, or `None` when the CPU should do it.
pub fn try_gpu(settings: Settings, input: &Image) -> Option<Image> {
    try_gpu_at(settings, input, 0)
}

/// [`try_gpu`] for an input whose first pixel is at layer x `x_origin`
/// (the block grid follows the layer, as on the CPU).
pub fn try_gpu_at(settings: Settings, input: &Image, x_origin: i32) -> Option<Image> {
    let (w, h) = (input.width, input.height);
    let out = ae_gpu::filter(&input.pixels, |gpu, src| {
        record(settings, gpu, src, w, h, x_origin)
    })?;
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
    x_origin: i32,
) -> ae_gpu::Recorded {
    let s = settings.sanitized();
    if w == 0 || h == 0 || s.mix == 0.0 || effect::is_identity(s) {
        return None;
    }
    let p = effective_exponent(s.exponent);
    let grid = effect::Grid::new(s.radius, x_origin);
    // the disc as row spans (dy, half width); rows are symmetric
    let offsets: Vec<[i32; 2]> = disc_spans(s.radius)
        .into_iter()
        .map(|(dy, half)| [dy, half])
        .collect();
    let params = Params {
        w: w as u32,
        h: h as u32,
        taps: offsets.len() as u32,
        negative: (p < 0.0) as u32,
        p,
        inv_p: 1.0 / p,
        mix: s.mix,
        xoff: grid.off as u32,
        block: grid.bs as u32,
        _pad: [0; 3],
    };
    let n = w * h;
    let own = gpu.reuse("pb.own", (n * 16) as u64);
    let packed = gpu.reuse("pb.packed", (n * 16) as u64);
    let offs = gpu.upload(&offsets);
    let dst = gpu.reuse("pb.dst", (n * 16) as u64);
    let nb = grid.count(w);
    let pre = gpu.reuse("pb.pre", (n * 16) as u64);
    let suf = gpu.reuse("pb.suf", (n * 16) as u64);
    let tot = gpu.reuse("pb.tot", (nb * h * 16) as u64);
    let u = gpu.uniform(&params);
    let mut enc = gpu.encoder();
    gpu.dispatch(
        &mut enc,
        PREPARE,
        &[src, &own, &packed, &u],
        (ae_gpu::groups(n, 256), 1, 1),
    );
    gpu.dispatch(
        &mut enc,
        PREFIX,
        &[&packed, &pre, &u, &suf, &tot],
        (ae_gpu::groups(nb * h, 64), 1, 1),
    );
    gpu.dispatch(
        &mut enc,
        COMPOSITE,
        &[src, &own, &packed, &offs, &dst, &u, &pre, &suf, &tot],
        (ae_gpu::groups(w, 16), ae_gpu::groups(h, 16), 1),
    );
    Some((enc, dst))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let r = 0.5 + 0.5 * (fx * 13.0 + fy * 3.0).sin();
                let g = 0.5 + 0.5 * (fy * 9.0 - fx * 5.0).cos();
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

    /// GPU vs CPU at 1080p for several settings: max |Δ| within 1 %
    /// of full scale; prints the 8-bit difference count and RMSE.
    #[test]
    fn gpu_matches_cpu_within_tolerance() {
        let img = frame(1920, 1080);
        for (e, r, m) in [
            (3.0, 9.0, 1.0),
            (-2.0, 9.0, 1.0),
            (1.0, 4.0, 1.0),
            (4.0, 16.0, 1.0),
            (-4.0, 20.0, 0.6),
            (2.0, 30.0, 1.0),
            (-2.0, 60.0, 1.0),
            (2.0, 256.0, 1.0),
        ] {
            let s = Settings {
                exponent: e,
                radius: r,
                mix: m,
            };
            let Some(gpu) = try_gpu(s, &img) else {
                eprintln!("no GPU; skipping");
                return;
            };
            let cpu = effect::render(s, &img);
            let st = ae_gpu_stats(&gpu.pixels, &cpu.pixels);
            eprintln!("p={e} r={r} mix={m}: {st}");
            assert!(st.max_abs <= 0.01, "{st}");
        }
    }

    #[test]
    #[ignore]
    fn zz_gpu_bench() {
        let img = frame(1920, 1080);
        for r in [1.0f32, 9.0, 30.0, 128.0, 256.0] {
            let s = Settings {
                exponent: 2.0,
                radius: r,
                mix: 1.0,
            };
            let mut best = f64::MAX;
            for _ in 0..8 {
                let t = std::time::Instant::now();
                let _ = render(s, &img);
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            eprintln!("ZZR r={r} {best:.1}ms");
        }
        let s = Settings {
            exponent: 2.0,
            radius: 30.0,
            mix: 1.0,
        };
        let t = std::time::Instant::now();
        let _ = try_gpu(s, &img).expect("gpu");
        eprintln!(
            "first frame (init + compile): {:.1}ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let mut cpu_best = f64::MAX;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let _ = effect::render(s, &img);
            cpu_best = cpu_best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let st = ae_gpu_stats(&render(s, &img).pixels, &effect::render(s, &img).pixels);
        eprintln!("ZZGPU gpu {best:.1}ms cpu {cpu_best:.1}ms {st}");
        for r in [64.0f32, 128.0, 256.0] {
            let s = Settings {
                exponent: 2.0,
                radius: r,
                mix: 1.0,
            };
            let t = std::time::Instant::now();
            let _ = effect::render(s, &img);
            eprintln!("ZZCPU r={r} {:.1}ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    pub struct Stats {
        pub max_abs: f64,
        pub rmse: f64,
        pub diff8: usize,
    }
    impl std::fmt::Display for Stats {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(
                f,
                "max|Δ| {:.3e} ({:.3} LSB) RMSE {:.3e} 8bit-diff px {}",
                self.max_abs,
                self.max_abs * 255.0,
                self.rmse,
                self.diff8
            )
        }
    }
    fn ae_gpu_stats(a: &[[f32; 4]], b: &[[f32; 4]]) -> Stats {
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
        Stats {
            max_abs: m,
            rmse: (ss / (a.len() * 4) as f64).sqrt(),
            diff8: d8,
        }
    }
}
