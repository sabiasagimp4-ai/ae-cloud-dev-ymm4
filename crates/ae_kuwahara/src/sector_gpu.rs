//! GPU mode of [`crate::sector::sector_kuwahara`] (feature `gpu`, wgpu
//! compute through `ae_gpu`).
//!
//! The same windows (ellipse, reach, step, tap order, taps outside the
//! image skipped) and the same sector weights, means, variances and
//! [`crate::kuwahara::blend`], in f32 instead of f64. To keep the
//! variances well conditioned in f32 every tap is accumulated relative
//! to the centre pixel (the variance is shift invariant). The CPU code
//! stays the reference; callers fall back to it when this returns
//! `None`.

use ae_gpu::Gpu;
use bytemuck::{Pod, Zeroable};

/// Where a pass takes its window from. A shape is `(r, c, s, anisotropy)`:
/// the ellipse of [`crate::sector::Shape::oriented`] (a circle for
/// `(r, 1, 0, 0)`); `r <= 0` means no window.
pub enum ShapeSource<'a> {
    /// The same window for every pixel.
    Uniform([f32; 4]),
    /// One window per region pixel (row-major, region-sized).
    PerPixel(&'a [[f32; 4]]),
    /// A circle of radius `radii[j]` per region pixel.
    Circles(&'a [f32]),
    /// Radius `sizes[j]` (region-sized) along each pixel's edge, from
    /// the structure tensor of `rgb` (premultiplied R G B of the whole
    /// image, the `value` of [`crate::sector::orientations`]) smoothed
    /// with `radius`, computed on the device. `binned`: snapped like
    /// [`crate::sector::OrientedKernels`].
    Oriented {
        sizes: &'a [f32],
        /// `None`: the passes' own `values` (their R G B).
        rgb: Option<&'a [[f32; 4]]>,
        radius: usize,
        binned: bool,
    },
}

/// One filter pass: the variance is that of `q = dot(rgb, qw)` plus the
/// alpha variance; the means of all four channels are returned.
pub struct Pass<'a> {
    pub qw: [f32; 3],
    pub shape: ShapeSource<'a>,
}

/// Alpha of an output pixel that has no window (keep the input pixel).
pub const NO_WINDOW: f32 = -1.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
    sharp: u32,
    mode: u32,
    q0: f32,
    q1: f32,
    q2: f32,
    dsx: f32,
    dsy: f32,
    sr: f32,
    sc: f32,
    ss: f32,
    sa: f32,
    _p: [f32; 3],
}

const SHADER: &str = r#"
struct P {
    w: u32, h: u32, rx: u32, ry: u32, rw: u32, rh: u32, sharp: u32, mode: u32,
    q0: f32, q1: f32, q2: f32, dsx: f32, dsy: f32, sr: f32, sc: f32, ss: f32,
    sa: f32, p0: f32, p1: f32, p2: f32,
};
const ZETA: f32 = 0.15;
const ETA: f32 = 0.6240774604560367;
const SQRT_HALF: f32 = 0.70710678118654752;
const EPS: f32 = 1.0e-5;
@group(0) @binding(0) var<storage, read> vals: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> shapes: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> U: P;
@group(0) @binding(4) var<storage, read> radii: array<f32>;
fn par(along: f32, across: f32) -> f32 {
    let z = max(along + ZETA - ETA * across * across, 0.0);
    return z * z;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= U.rw || g.y >= U.rh) { return; }
    let o = g.y * U.rw + g.x;
    var sh = vec4<f32>(U.sr, U.sc, U.ss, U.sa);
    if (U.mode == 1u) { sh = shapes[o]; }
    if (U.mode == 2u) { sh = vec4<f32>(radii[o], 1.0, 0.0, 0.0); }
    let r = sh.x;
    var ok = r > 0.0;
    let e = 1.0 + clamp(sh.w, 0.0, 1.0);
    let ea = r * e;
    let eb = r / e;
    let c = sh.y;
    let s = sh.z;
    let fbx = floor(U.dsx * sqrt(ea * ea * c * c + eb * eb * s * s));
    let fby = floor(U.dsy * sqrt(ea * ea * s * s + eb * eb * c * c));
    if (!(fbx >= 1.0 || fby >= 1.0)) { ok = false; }
    if (!ok) { dst[o] = vec4<f32>(0.0, 0.0, 0.0, -1.0); return; }
    let bx = i32(fbx);
    let by = i32(fby);
    let step = max((max(bx, by) + 15) / 16, 1);
    let m0 = c / (ea * U.dsx);
    let m1 = s / (ea * U.dsy);
    let m2 = -s / (eb * U.dsx);
    let m3 = c / (eb * U.dsy);
    let kx = bx / step;
    let ky = by / step;
    let x = i32(U.rx + g.x);
    let y = i32(U.ry + g.y);
    let W = i32(U.w);
    let H = i32(U.h);
    let qw = vec3<f32>(U.q0, U.q1, U.q2);
    let v0 = vals[u32(y * W + x)];
    var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
    var a4 = vec4<f32>(0.0); var a5 = vec4<f32>(0.0); var a6 = vec4<f32>(0.0); var a7 = vec4<f32>(0.0);
    var sqa = vec4<f32>(0.0); var sqb = vec4<f32>(0.0);
    var sa = vec4<f32>(0.0); var sb = vec4<f32>(0.0);
    var wa = vec4<f32>(0.0); var wb = vec4<f32>(0.0);
    for (var j = -ky; j <= ky; j++) {
        let dy = j * step;
        let yy = y + dy;
        if (yy < 0 || yy >= H) { continue; }
        for (var i = -kx; i <= kx; i++) {
            let dx = i * step;
            let xx = x + dx;
            if (xx < 0 || xx >= W) { continue; }
            let fx = f32(dx);
            let fy = f32(dy);
            let X = m0 * fx + m1 * fy;
            let Y = m2 * fx + m3 * fy;
            let r2 = X * X + Y * Y;
            if (!(r2 < 1.0)) { continue; }
            let fall = (1.0 - r2) * (1.0 - r2);
            let u = (X - Y) * SQRT_HALF;
            let v = (X + Y) * SQRT_HALF;
            var za = vec4<f32>(par(Y, X), par(-Y, X), par(X, Y), par(-X, Y));
            var zb = vec4<f32>(par(v, u), par(-v, u), par(u, v), par(-u, v));
            let total = ((za.x + za.y) + (za.z + za.w)) + ((zb.x + zb.y) + (zb.z + zb.w));
            if (!(total > 0.0)) { continue; }
            let kk = fall / total;
            za *= kk;
            zb *= kk;
            let d = vals[u32(yy * W + xx)] - v0;
            let dq = dot(d.xyz, qw);
            let d2 = dq * dq + d.w * d.w;
            a0 += za.x * d; a1 += za.y * d; a2 += za.z * d; a3 += za.w * d;
            a4 += zb.x * d; a5 += zb.y * d; a6 += zb.z * d; a7 += zb.w * d;
            sqa += za * dq; sqb += zb * dq;
            sa += za * d2; sb += zb * d2;
            wa += za; wb += zb;
        }
    }
    var acc = array<vec4<f32>, 8>(a0, a1, a2, a3, a4, a5, a6, a7);
    var aq: array<vec3<f32>, 8>;
    for (var k = 0; k < 4; k++) {
        aq[k] = vec3<f32>(sqa[k], sa[k], wa[k]);
        aq[k + 4] = vec3<f32>(sqb[k], sb[k], wb[k]);
    }
    var means: array<vec4<f32>, 8>;
    var vars: array<f32, 8>;
    var valid: array<bool, 8>;
    var vmin = 3.0e38;
    var found = false;
    for (var k = 0; k < 8; k++) {
        let ws = aq[k].z;
        valid[k] = ws > 0.0;
        if (valid[k]) {
            let md = acc[k] / ws;
            means[k] = v0 + md;
            let mq = aq[k].x / ws;
            vars[k] = max(aq[k].y / ws - mq * mq - md.w * md.w, 0.0);
            vmin = min(vmin, vars[k]);
            found = true;
        }
    }
    if (!found) { dst[o] = v0; return; }
    var out = vec4<f32>(0.0);
    var tot = 0.0;
    for (var k = 0; k < 8; k++) {
        if (!valid[k]) { continue; }
        var b = (vmin + EPS) / (vars[k] + EPS);
        var e2 = U.sharp;
        var wv = 1.0;
        loop {
            if (e2 == 0u) { break; }
            if ((e2 & 1u) == 1u) { wv *= b; }
            b *= b;
            e2 = e2 >> 1u;
        }
        tot += wv;
        out += means[k] * wv;
    }
    dst[o] = out / tot;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TParams {
    w: u32,
    h: u32,
    r: u32,
    binned: u32,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
}

const TENSOR: &str = r#"
struct Q { w: u32, h: u32, r: u32, binned: u32, rx: u32, ry: u32, rw: u32, rh: u32 };
@group(0) @binding(0) var<storage, read> rgb: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> t: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> U: Q;
fn at(x: i32, y: i32) -> vec3<f32> {
    let xx = clamp(x, 0, i32(U.w) - 1);
    let yy = clamp(y, 0, i32(U.h) - 1);
    return rgb[u32(yy) * U.w + u32(xx)].xyz;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= U.w * U.h) { return; }
    let x = i32(i % U.w);
    let y = i32(i / U.w);
    let p0 = at(x - 1, y - 1); let p1 = at(x, y - 1); let p2 = at(x + 1, y - 1);
    let p3 = at(x - 1, y); let p4 = at(x + 1, y);
    let p5 = at(x - 1, y + 1); let p6 = at(x, y + 1); let p7 = at(x + 1, y + 1);
    let gx = ((p2 + 2.0 * p4 + p7) - (p0 + 2.0 * p3 + p5)) * 0.25;
    let gy = ((p5 + 2.0 * p6 + p7) - (p0 + 2.0 * p1 + p2)) * 0.25;
    t[i] = vec4<f32>(dot(gx, gx), dot(gx, gy), dot(gy, gy), 0.0);
}
"#;

const BOX_H: &str = r#"
struct Q { w: u32, h: u32, r: u32, binned: u32, rx: u32, ry: u32, rw: u32, rh: u32 };
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> U: Q;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= U.w * U.h) { return; }
    let x = i32(i % U.w);
    let row = i - u32(x);
    let r = i32(U.r);
    let x0 = max(x - r, 0);
    let x1 = min(x + r, i32(U.w) - 1);
    var acc = vec4<f32>(0.0);
    for (var k = x0; k <= x1; k++) { acc += src[row + u32(k)]; }
    dst[i] = acc / f32(x1 - x0 + 1);
}
"#;

const BOX_V: &str = r#"
struct Q { w: u32, h: u32, r: u32, binned: u32, rx: u32, ry: u32, rw: u32, rh: u32 };
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> U: Q;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= U.w * U.h) { return; }
    let x = i % U.w;
    let y = i32(i / U.w);
    let r = i32(U.r);
    let y0 = max(y - r, 0);
    let y1 = min(y + r, i32(U.h) - 1);
    var acc = vec4<f32>(0.0);
    for (var k = y0; k <= y1; k++) { acc += src[u32(k) * U.w + x]; }
    dst[i] = acc / f32(y1 - y0 + 1);
}
"#;

const ORIENT: &str = r#"
struct Q { w: u32, h: u32, r: u32, binned: u32, rx: u32, ry: u32, rw: u32, rh: u32 };
const PI: f32 = 3.14159265358979;
@group(0) @binding(0) var<storage, read> t: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> sizes: array<f32>;
@group(0) @binding(2) var<storage, read_write> shapes: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> U: Q;
fn half_turn(c0: f32, s0: f32) -> f32 {
    var c = c0;
    var s = s0;
    if (s < 0.0 || (s == 0.0 && c < 0.0)) { c = -c; s = -s; }
    let ac = abs(c);
    let as_ = abs(s);
    var num = as_;
    var den = ac;
    var swap = false;
    if (as_ > ac) { num = ac; den = as_; swap = true; }
    if (!(den > 0.0)) { return 0.0; }
    let tt = num / den;
    let t2 = tt * tt;
    var a = tt * (0.9998660 + t2 * (-0.3302995 + t2 * (0.1801410 + t2 * (-0.0851330 + t2 * 0.0208351))));
    if (swap) { a = PI * 0.5 - a; }
    if (c < 0.0) { a = PI - a; }
    return clamp(a / PI, 0.0, 1.0);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= U.rw || g.y >= U.rh) { return; }
    let o = g.y * U.rw + g.x;
    let v = t[(U.ry + g.y) * U.w + U.rx + g.x];
    let e = v.x;
    let f = v.y;
    let gg = v.z;
    let d = sqrt((e - gg) * (e - gg) + 4.0 * f * f);
    let l1 = 0.5 * (e + gg + d);
    let l2 = 0.5 * (e + gg - d);
    let tx = l1 - e;
    let ty = -f;
    let len = sqrt(tx * tx + ty * ty);
    var c = 1.0;
    var s = 0.0;
    if (len > 0.0) { c = tx / len; s = ty / len; } else if (e > gg) { c = 0.0; s = 1.0; }
    var an = 0.0;
    if (l1 + l2 > 0.0) { an = clamp((l1 - l2) / (l1 + l2), 0.0, 1.0); }
    if (!(abs(c) <= 1.0e30 && abs(s) <= 1.0e30 && abs(an) <= 1.0e30)) { c = 1.0; s = 0.0; an = 0.0; }
    if (U.binned != 0u) {
        let k = u32(floor(half_turn(c, s) * 32.0 + 0.5)) % 32u;
        var cc = 1.0;
        var ss = 0.0;
        for (var q = 0u; q < k; q++) {
            let nc = cc * 0.9951847266721969 - ss * 0.0980171403295606;
            ss = cc * 0.0980171403295606 + ss * 0.9951847266721969;
            cc = nc;
        }
        c = cc;
        s = ss;
        an = floor(clamp(an, 0.0, 1.0) * 7.0 + 0.5) / 7.0;
    }
    shapes[o] = vec4<f32>(sizes[o], c, s, an);
}
"#;

/// Runs `passes` over `region` (`(x, y, width, height)`) of a
/// `width x height` image of premultiplied `values`. Returns one
/// region-sized vector of premultiplied means per pass; a pixel without
/// window has alpha [`NO_WINDOW`]. `None`: do it on the CPU.
#[allow(clippy::too_many_arguments)]
pub fn sectors(
    gpu: &mut Gpu,
    width: usize,
    height: usize,
    region: (usize, usize, usize, usize),
    values: &[[f32; 4]],
    sharpness: u32,
    ds: (f64, f64),
    passes: &[Pass],
) -> Option<Vec<Vec<[f32; 4]>>> {
    let (rx, ry, rw, rh) = region;
    let n = rw * rh;
    if n == 0 || values.len() != width * height || (width * height * 16) as u64 > gpu.max_binding()
    {
        return None;
    }
    let vals = gpu.upload(values);
    let dummy = gpu.storage(16);
    let mut outs = Vec::with_capacity(passes.len());
    // smoothed tensor of the last Oriented pass, keyed by (rgb, radius)
    let mut tensor = None;
    for pass in passes {
        let (mode, sh, buf) = match pass.shape {
            ShapeSource::Uniform(s) => (0u32, s, None),
            ShapeSource::PerPixel(p) => {
                if p.len() != n {
                    return None;
                }
                (1u32, [0.0; 4], Some(gpu.upload(p)))
            }
            ShapeSource::Oriented { .. } => (1u32, [0.0; 4], None),
            ShapeSource::Circles(_) => (2u32, [0.0; 4], None),
        };
        let radii = match pass.shape {
            ShapeSource::Circles(r) if r.len() == n => Some(gpu.upload(r)),
            ShapeSource::Circles(_) => return None,
            _ => None,
        };
        let mut enc = gpu.encoder();
        let buf = match (buf, &pass.shape) {
            (b @ Some(_), _) => b,
            (
                None,
                ShapeSource::Oriented {
                    sizes,
                    rgb,
                    radius,
                    binned,
                },
            ) => {
                if sizes.len() != n || rgb.is_some_and(|r| r.len() != width * height) {
                    return None;
                }
                let tp = TParams {
                    w: width as u32,
                    h: height as u32,
                    r: *radius as u32,
                    binned: *binned as u32,
                    rx: rx as u32,
                    ry: ry as u32,
                    rw: rw as u32,
                    rh: rh as u32,
                };
                let tu = gpu.uniform(&tp);
                let key = (rgb.map_or(0, |r| r.as_ptr() as usize), *radius);
                if !matches!(&tensor, Some((k, _)) if *k == key) {
                    let own_rgb = rgb.map(|r| gpu.upload(r));
                    let rgb = own_rgb.as_ref().unwrap_or(&vals);
                    let bytes = (width * height * 16) as u64;
                    let (ta, tb) = (gpu.storage(bytes), gpu.storage(bytes));
                    let lin = (ae_gpu::groups(width * height, 256), 1, 1);
                    gpu.dispatch(&mut enc, TENSOR, &[rgb, &ta, &tu], lin);
                    for _ in 0..2 {
                        gpu.dispatch(&mut enc, BOX_H, &[&ta, &tb, &tu], lin);
                        gpu.dispatch(&mut enc, BOX_V, &[&tb, &ta, &tu], lin);
                    }
                    tensor = Some((key, ta));
                }
                let ta = &tensor.as_ref()?.1;
                let sz = gpu.upload(sizes);
                let shapes = gpu.storage((n * 16) as u64);
                gpu.dispatch(
                    &mut enc,
                    ORIENT,
                    &[ta, &sz, &shapes, &tu],
                    (ae_gpu::groups(rw, 8), ae_gpu::groups(rh, 8), 1),
                );
                Some(shapes)
            }
            (None, _) => None,
        };
        let params = Params {
            w: width as u32,
            h: height as u32,
            rx: rx as u32,
            ry: ry as u32,
            rw: rw as u32,
            rh: rh as u32,
            sharp: sharpness,
            mode,
            q0: pass.qw[0],
            q1: pass.qw[1],
            q2: pass.qw[2],
            dsx: ds.0 as f32,
            dsy: ds.1 as f32,
            sr: sh[0],
            sc: sh[1],
            ss: sh[2],
            sa: sh[3],
            _p: [0.0; 3],
        };
        let u = gpu.uniform(&params);
        let dst = gpu.storage((n * 16) as u64);
        gpu.dispatch(
            &mut enc,
            SHADER,
            &[
                &vals,
                buf.as_ref().unwrap_or(&dummy),
                &dst,
                &u,
                radii.as_ref().unwrap_or(&dummy),
            ],
            (ae_gpu::groups(rw, 8), ae_gpu::groups(rh, 8), 1),
        );
        outs.push(gpu.finish_and_read::<[f32; 4]>(enc, &dst, n)?);
    }
    Some(outs)
}
