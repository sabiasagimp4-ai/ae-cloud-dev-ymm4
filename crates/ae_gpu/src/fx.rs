//! Building blocks shared by the GPU versions of the effects: a WGSL
//! prelude, one parameter block, full-frame passes and a separable
//! convolution.
//!
//! Frames are row-major `array<vec4<f32>>` storage buffers of
//! `w * h` pixels.

use bytemuck::{Pod, Zeroable};

use crate::{groups, wgpu, Gpu};

/// Prepends the prelude to a shader body (a string literal). The body
/// must bind the parameter block as `var<uniform> u: U`, and, as the
/// layouts are derived from the shaders, read every buffer it binds.
///
/// The prelude: `U` ([`Block`]), `k(i)` (float parameter `i`), `fz`
/// (NaN and infinities -> 0), `s2l` / `l2s` (the sRGB pair of
/// `ae_plugin_kit::imaging`), `luma` (Rec. 709), `clampi`, `reflecti`
/// and `wrapi` (sample index past the edge; `edgei` picks by [`Edge`]).
#[macro_export]
macro_rules! wgsl {
    ($($body:expr),+ $(,)?) => {
        concat!(
            r#"
struct U { w: u32, h: u32, i0: u32, i1: u32, f: array<vec4<f32>, 40> };
fn k(i: u32) -> f32 { return u.f[i >> 2u][i & 3u]; }
fn fz(v: f32) -> f32 { if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; } return v; }
fn fz3(v: vec3<f32>) -> vec3<f32> { return vec3<f32>(fz(v.x), fz(v.y), fz(v.z)); }
fn s2l(v: f32) -> f32 { if (v <= 0.04045) { return v / 12.92; } return pow((v + 0.055) / 1.055, 2.4); }
fn s2l3(v: vec3<f32>) -> vec3<f32> { return vec3<f32>(s2l(v.x), s2l(v.y), s2l(v.z)); }
fn l2s(x: f32) -> f32 { let v = max(x, 0.0); if (v <= 0.0031308) { return v * 12.92; } return 1.055 * pow(v, 1.0 / 2.4) - 0.055; }
fn l2s3(v: vec3<f32>) -> vec3<f32> { return vec3<f32>(l2s(v.x), l2s(v.y), l2s(v.z)); }
fn luma(c: vec3<f32>) -> f32 { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }
fn clampi(i: i32, n: i32) -> i32 { return clamp(i, 0, n - 1); }
fn reflecti(i: i32, n: i32) -> i32 {
    if (n <= 1) { return 0; }
    let p = 2 * n;
    var j = i % p;
    if (j < 0) { j += p; }
    return select(p - 1 - j, j, j < n);
}
fn wrapi(i: i32, n: i32) -> i32 { let j = i % n; return select(j, j + n, j < 0); }
fn edgei(i: i32, n: i32, mode: u32) -> u32 {
    if (mode == 0u) { return u32(clampi(i, n)); }
    if (mode == 1u) { return u32(reflecti(i, n)); }
    return u32(wrapi(i, n));
}
"#,
            $($body),+
        )
    };
}

/// The parameter block `U` of [`wgsl!`](crate::wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Block {
    pub w: u32,
    pub h: u32,
    pub i0: u32,
    pub i1: u32,
    pub f: [f32; 160],
}

impl Block {
    /// The block of a `w x h` frame with two integers and up to 160 floats.
    pub fn new(w: usize, h: usize, ints: [u32; 2], floats: &[f32]) -> Self {
        let mut b = Block {
            w: w as u32,
            h: h as u32,
            i0: ints[0],
            i1: ints[1],
            f: [0.0; 160],
        };
        b.f[..floats.len()].copy_from_slice(floats);
        b
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
}

/// What a convolution reads past the frame edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    Clamp,
    /// `ae_plugin_kit::imaging::reflect_index`
    Reflect,
    /// The other side of the frame (the angle axis of a polar frame).
    Wrap,
}

/// Cosine and sine of `nt` angles over one turn, for [`Gpu::to_polar`].
pub fn turns(nt: usize) -> Vec<[f32; 2]> {
    (0..nt)
        .map(|j| {
            let (s, c) = (std::f64::consts::TAU * j as f64 / nt as f64).sin_cos();
            [c as f32, s as f32]
        })
        .collect()
}

/// Largest radius of the shared-memory convolution.
const LINE_RADIUS: usize = 512;

/// One workgroup convolves a run of 256 pixels of one line: the run
/// and its margins are read into shared memory once, so the cost per
/// tap is an ALU operation instead of a buffer read.
const CONVOLVE_LINE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kern: array<f32>;
@group(0) @binding(3) var<uniform> u: U;
var<workgroup> run: array<vec4<f32>, 1280>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let vertical = (u.i1 & 1u) != 0u;
    let n = select(u.w, u.h, vertical);
    let r = u.i0;
    let base = wg.x * 256u;
    for (var j = li; j < 256u + 2u * r; j += 256u) {
        let p = i32(base + j) - i32(r);
        let q = edgei(p, i32(n), u.i1 >> 1u);
        run[j] = src[select(wg.y * u.w + q, q * u.w + wg.y, vertical)];
    }
    workgroupBarrier();
    let x = base + li;
    if (x >= n) { return; }
    var acc = kern[r] * run[li + r];
    for (var t = 1u; t <= r; t++) {
        acc += kern[r - t] * run[li + r - t] + kern[r + t] * run[li + r + t];
    }
    dst[select(wg.y * u.w + x, x * u.w + wg.y, vertical)] = acc;
}
"#
);

/// Mean over the part of a box of radius `u.i0` that lies inside the
/// frame, along one axis; memory use as in [`CONVOLVE_LINE`].
const BOX_LINE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
var<workgroup> run: array<vec4<f32>, 1280>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let vertical = u.i1 != 0u;
    let n = i32(select(u.w, u.h, vertical));
    let r = i32(u.i0);
    let base = i32(wg.x * 256u);
    for (var j = i32(li); j < 256 + 2 * r; j += 256) {
        let p = u32(clampi(base + j - r, n));
        run[j] = src[select(wg.y * u.w + p, p * u.w + wg.y, vertical)];
    }
    workgroupBarrier();
    let x = base + i32(li);
    if (x >= n) { return; }
    let from_ = max(x - r, 0);
    let to_ = min(x + r, n - 1);
    var acc = vec4<f32>(0.0);
    for (var p = from_; p <= to_; p++) { acc += run[p - base + r]; }
    dst[select(wg.y * u.w + u32(x), u32(x) * u.w + wg.y, vertical)] = acc / f32(to_ - from_ + 1);
}
"#
);

/// The same sum with every tap read from the buffer, for radii that do
/// not fit in shared memory.
const CONVOLVE_WIDE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kern: array<f32>;
@group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let vertical = (u.i1 & 1u) != 0u;
    let n = i32(select(u.w, u.h, vertical));
    let r = i32(u.i0);
    let x = i32(select(g.x, g.y, vertical));
    var acc = vec4<f32>(0.0);
    for (var t = -r; t <= r; t++) {
        let q = edgei(x + t, n, u.i1 >> 1u);
        acc += kern[u32(t + r)] * src[select(g.y * u.w + q, q * u.w + g.x, vertical)];
    }
    dst[g.y * u.w + g.x] = acc;
}
"#
);

/// WGSL readers of a polar frame (`ae_plugin_kit::imaging::polar`):
/// rows are angle, columns are radius. The body must define
/// `fn polar_at(angle: u32, radius: u32) -> vec4<f32>`.
#[macro_export]
macro_rules! polar_wgsl {
    () => {
        r#"
fn polar_turns(d: vec2<f32>, nt: f32) -> f32 {
    var t = atan2(d.y, d.x);
    if (d.x == 0.0 && d.y == 0.0) { t = 0.0; }
    if (t < 0.0) { t += 6.283185307179586; }
    return t / 6.283185307179586 * nt;
}
fn polar_sample(ft: f32, radius: f32, nr: u32, nt: u32) -> vec4<f32> {
    let fl = floor(ft);
    let t0 = u32(wrapi(i32(fl), i32(nt)));
    let t1 = (t0 + 1u) % nt;
    let r = clamp(radius, 0.0, f32(nr - 1u));
    let r0 = u32(floor(r));
    let r1 = min(r0 + 1u, nr - 1u);
    let fr = r - floor(r);
    return mix(mix(polar_at(t0, r0), polar_at(t0, r1), fr), mix(polar_at(t1, r0), polar_at(t1, r1), fr), ft - fl);
}
"#
    };
}

/// `u.w x u.h` is the source frame, `u.i0 x u.i1` the polar one.
const TO_POLAR: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> trig: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.i0 || g.y >= u.i1) { return; }
    let top = vec2<u32>(u.w - 1u, u.h - 1u);
    let p = clamp(vec2<f32>(k(0u), k(1u)) + f32(g.x) * trig[g.y], vec2<f32>(0.0), vec2<f32>(top));
    let a = vec2<u32>(floor(p));
    let b = min(a + 1u, top);
    let f = p - floor(p);
    dst[g.y * u.i0 + g.x] = mix(
        mix(src[a.y * u.w + a.x], src[a.y * u.w + b.x], f.x),
        mix(src[b.y * u.w + a.x], src[b.y * u.w + b.x], f.x), f.y);
}
"#
);

impl Gpu {
    /// Unwraps `src` around `(cx, cy)` into `nt` angles by `nr` radii
    /// (`ae_plugin_kit::imaging::polar::to_polar`). `trig` holds the
    /// cosine and sine of every angle.
    #[cfg_attr(feature = "probe", track_caller)]
    #[allow(clippy::too_many_arguments)]
    pub fn to_polar(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        (w, h): (usize, usize),
        (cx, cy): (f32, f32),
        (nr, nt): (usize, usize),
        trig: &[[f32; 2]],
    ) {
        let u = self.block(w, h, [nr as u32, nt as u32], &[cx, cy]);
        let trig = self.upload(trig);
        self.pass(enc, TO_POLAR, &[src, &trig, dst, &u], nr, nt);
    }

    /// Uniform holding a [`Block`].
    pub fn block(&self, w: usize, h: usize, ints: [u32; 2], floats: &[f32]) -> wgpu::Buffer {
        self.uniform(&Block::new(w, h, ints, floats))
    }

    /// A pooled frame buffer (`vec4<f32>` per pixel).
    pub fn plane(&mut self, name: &'static str, w: usize, h: usize) -> wgpu::Buffer {
        self.reuse(name, (w * h * 16) as u64)
    }

    /// One pass over the frame with a `@workgroup_size(16, 16)` shader.
    #[cfg_attr(feature = "probe", track_caller)]
    pub fn pass(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        source: &'static str,
        buffers: &[&wgpu::Buffer],
        w: usize,
        h: usize,
    ) {
        self.dispatch(enc, source, buffers, (groups(w, 16), groups(h, 16), 1));
    }

    /// `dst = src * kernel` along one axis (odd kernel length, centred).
    #[cfg_attr(feature = "probe", track_caller)]
    #[allow(clippy::too_many_arguments)]
    pub fn convolve(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        kernel: &[f32],
        axis: Axis,
        edge: Edge,
        w: usize,
        h: usize,
    ) {
        let r = kernel.len() / 2;
        let flags = u32::from(axis == Axis::Y) | (edge as u32) << 1;
        let u = self.block(w, h, [r as u32, flags], &[]);
        let kern = self.upload(kernel);
        if r <= LINE_RADIUS {
            let (n, lines) = if axis == Axis::X { (w, h) } else { (h, w) };
            self.dispatch(
                enc,
                CONVOLVE_LINE,
                &[src, dst, &kern, &u],
                (groups(n, 256), lines as u32, 1),
            );
        } else {
            self.pass(enc, CONVOLVE_WIDE, &[src, dst, &kern, &u], w, h);
        }
    }

    /// Box mean of radius `r` (at most 512), cut at the frame edge:
    /// `src` -> `tmp` -> `dst` (`dst` may be `src`).
    #[cfg_attr(feature = "probe", track_caller)]
    #[allow(clippy::too_many_arguments)]
    pub fn box_mean(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        tmp: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        r: usize,
        w: usize,
        h: usize,
    ) {
        assert!(r <= LINE_RADIUS);
        for (from, to, vertical, n, lines) in [(src, tmp, 0, w, h), (tmp, dst, 1, h, w)] {
            let u = self.block(w, h, [r as u32, vertical], &[]);
            self.dispatch(
                enc,
                BOX_LINE,
                &[from, to, &u],
                (groups(n, 256), lines as u32, 1),
            );
        }
    }

    /// Separable convolution, X then Y: `src` -> `tmp` -> `dst`.
    #[cfg_attr(feature = "probe", track_caller)]
    #[allow(clippy::too_many_arguments)]
    pub fn blur(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        tmp: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        kx: &[f32],
        ky: &[f32],
        edge: Edge,
        w: usize,
        h: usize,
    ) {
        self.convolve(enc, src, tmp, kx, Axis::X, edge, w, h);
        self.convolve(enc, tmp, dst, ky, Axis::Y, edge, w, h);
    }
}

/// Helpers for the effects' GPU-against-CPU tests.
pub mod testing {
    /// A frame with gradients, hard edges, texture and every kind of
    /// alpha, larger than the GPU's minimum.
    pub fn frame(w: usize, h: usize, opaque: bool) -> Vec<[f32; 4]> {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
                let n = ((x as u32).wrapping_mul(0x9E37_79B9)
                    ^ (y as u32).wrapping_mul(0x85EB_CA6B))
                .wrapping_mul(0x7FEB_352D)
                    >> 24;
                let r = 0.5 + 0.45 * (fx * 13.0 + fy * 3.0).sin();
                let g = if (x / 90 + y / 70) % 3 == 0 {
                    0.95
                } else {
                    0.3 + 0.4 * fy
                };
                let b = 0.25 + 0.4 * fx + n as f32 / 255.0 * 0.15;
                let a = match (x / 200 + y / 150) % 6 {
                    _ if opaque => 1.0,
                    0 => 0.0,
                    1 => 0.5,
                    2 => fx,
                    _ => 1.0,
                };
                px.push(if a > 0.0 { [r, g, b, a] } else { [0.0; 4] });
            }
        }
        px
    }

    /// For tests that hold a host wrapper against the CPU reference:
    /// bit for bit when the GPU is switched off (`ONMK_NO_GPU`),
    /// within [`compare`]'s tolerance when it may have been used.
    pub fn matches(name: &str, got: &[[f32; 4]], cpu: &[[f32; 4]], share: f64) {
        if got == cpu {
            return;
        }
        assert!(
            std::env::var_os(crate::NO_GPU_ENV).is_none(),
            "{name}: CPU output is not bit-identical"
        );
        compare(name, got, cpu, share);
    }

    /// Prints how far `gpu` is from `cpu` (premultiplied, i.e. what is
    /// visible) and fails when more than `share` of the pixels differ
    /// by more than 1 % of full scale.
    pub fn compare(name: &str, gpu: &[[f32; 4]], cpu: &[[f32; 4]], share: f64) {
        assert_eq!(gpu.len(), cpu.len());
        let (mut max, mut sum, mut over) = (0.0f64, 0.0f64, 0usize);
        for (g, c) in gpu.iter().zip(cpu) {
            let mut worst = (g[3] - c[3]).abs() as f64;
            for i in 0..3 {
                worst = worst.max((g[i] * g[3] - c[i] * c[3]).abs() as f64);
            }
            assert!(worst.is_finite(), "{name}: non-finite output");
            max = max.max(worst);
            sum += worst * worst;
            over += usize::from(worst > 0.01);
        }
        let rate = over as f64 / gpu.len() as f64;
        eprintln!(
            "{name}: max|d|={max:.5} rms={:.6} >1%: {:.4}%",
            (sum / gpu.len() as f64).sqrt(),
            rate * 100.0
        );
        assert!(
            rate <= share,
            "{name}: {:.4}% of the pixels are off by more than 1 %",
            rate * 100.0
        );
    }
}
