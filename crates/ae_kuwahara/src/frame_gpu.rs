//! Whole-frame Kuwahara filters for 8-bit frames, start to finish on the
//! GPU: every window shape, one size per pixel (Color Kuwahara) or one
//! per channel (Channel Kuwahara). Used by the FFI crates inside
//! `ae_gpu::filter_bgra8`.
//!
//! - Square windows read integer summed-area tables. Sums are taken
//!   modulo 2^32 and only the sums of a window have to fit, so they are
//!   exact, and the cost does not depend on the size.
//! - Round and edge-following windows visit the same taps with the same
//!   weights as [`crate::sector`]. Each tap is one 32-bit load.
//!
//! The CPU code stays the reference (tolerance: see `ae_gpu::fx`).

use ae_gpu::{wgpu, wgsl, Gpu};

use crate::kuwahara::EPS;
use crate::sector::{tensor_radius, Window};

/// A frame inside `ae_gpu::filter_bgra8`.
pub struct Frame<'a> {
    /// The straight image handed to `record`.
    pub src: &'a wgpu::Buffer,
    pub w: usize,
    pub h: usize,
    /// Every pixel has alpha 255 (saves the alpha statistics).
    pub opaque: bool,
}

/// The window of every pixel.
#[derive(Clone, Copy)]
pub struct Windows {
    pub window: Window,
    /// Stretch along x and y (1, 1: as the size says).
    pub stretch: (f64, f64),
    pub sharpness: u32,
}

/// `ae_color`'s spaces as Channel Kuwahara uses them.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Space {
    Rgb = 0,
    YCbCr = 1,
    Lab = 2,
}

/// Premultiplied RGBA of a pixel of the frame as it came in.
macro_rules! packed {
    () => {
        "fn premul(j: u32) -> vec4<f32> { return unpack4x8unorm(px[j]).zyxw; }\n"
    };
}

macro_rules! spaces {
    () => {
        r#"
fn lab_f(t: f32) -> f32 { return select(t * 7.787037037 + 0.1379310345, pow(max(t, 0.0), 1.0 / 3.0), t > 0.008856451679); }
fn lab_g(f: f32) -> f32 { return select(0.1284185493 * (f - 0.1379310345), f * f * f, f > 0.2068965517); }
fn to_space(c: vec3<f32>, space: u32) -> vec3<f32> {
    if (space == 0u) { return c; }
    if (space == 1u) {
        let y = luma(c);
        return vec3<f32>(y, (c.z - y) / 1.8556, (c.x - y) / 1.5748);
    }
    let f = vec3<f32>(
        lab_f(dot(c, vec3<f32>(0.4124564, 0.3575761, 0.1804375)) / 0.95047),
        lab_f(dot(c, vec3<f32>(0.2126729, 0.7151522, 0.0721750)) / 1.0000001),
        lab_f(dot(c, vec3<f32>(0.0193339, 0.1191920, 0.9503041)) / 1.08883));
    return vec3<f32>(1.16 * f.y - 0.16, 5.0 * (f.x - f.y), 2.0 * (f.y - f.z));
}
fn from_space(c: vec3<f32>, space: u32) -> vec3<f32> {
    if (space == 0u) { return c; }
    if (space == 1u) {
        let r = c.x + 1.5748 * c.z;
        let b = c.x + 1.8556 * c.y;
        return vec3<f32>(r, (c.x - 0.2126 * r - 0.0722 * b) / 0.7152, b);
    }
    let y = (c.x + 0.16) / 1.16;
    let v = vec3<f32>(lab_g(y + c.y / 5.0) * 0.95047, lab_g(y) * 1.0000001, lab_g(y - c.z / 2.0) * 1.08883);
    return vec3<f32>(
        dot(v, vec3<f32>(3.2404548360214087, -1.5371388501025751, -0.498531546868481)),
        dot(v, vec3<f32>(-0.9692663898756537, 1.8760109288424913, 0.04155608234667351)),
        dot(v, vec3<f32>(0.05564341960421365, -0.20402585426769815, 1.0572251624579287)));
}
"#
    };
}

// ------------------------------------------------------------- square

/// What the tables hold. k(0): steps per unit of the compared value.
/// i0 = 0: first R G B A in 1/255, second (luma, luma^2, A^2, 0);
/// i0 = 1: first R G B A in 1/255; i0 = 2: first the three values of
/// `vals` (shifted to be positive) and A; second the squares of first.
macro_rules! quantities {
    () => {
        r#"
fn byte4(j: u32) -> vec4<u32> { let p = px[j]; return vec4<u32>((p >> 16u) & 255u, (p >> 8u) & 255u, p & 255u, p >> 24u); }
fn first_of(j: u32) -> vec4<u32> {
    let b = byte4(j);
    if (u.i0 != 2u) { return b; }
    return vec4<u32>(vec3<u32>(clamp(vals[j].xyz + 1.25, vec3<f32>(0.0), vec3<f32>(2.5)) * (k(0u) / 2.5) + 0.5), b.w);
}
fn second_of(j: u32) -> vec4<u32> {
    let f = first_of(j);
    if (u.i0 != 0u) { return f * f; }
    let l = u32(luma(vec3<f32>(f.xyz)) * (k(0u) / 255.0) + 0.5);
    return vec4<u32>(l, l * l, f.w * f.w, 0u);
}
"#
    };
}

const ROWS: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> px: array<u32>;
@group(0) @binding(1) var<storage, read> vals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> first: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> second: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> u: U;
"#,
    quantities!(),
    r#"
@compute @workgroup_size(1, 64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.y >= u.h) { return; }
    var a = vec4<u32>(0u);
    var b = vec4<u32>(0u);
    for (var j = g.y * u.w; j < (g.y + 1u) * u.w; j++) {
        a += first_of(j);
        b += second_of(j);
        first[j] = a;
        second[j] = b;
    }
}
"#
);

const COLUMNS: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read_write> first: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> second: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w) { return; }
    var a = vec4<u32>(0u);
    var b = vec4<u32>(0u);
    for (var j = g.x; j < u.w * u.h; j += u.w) {
        a += first[j];
        b += second[j];
        first[j] = a;
        second[j] = b;
    }
}
"#
);

/// k: 1-2 stretch, 3 sharpness, 4 epsilon, 5 the channel's size;
/// i1: the channel. Channels go into `dst` one by one.
const SQUARE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> px: array<u32>;
@group(0) @binding(1) var<storage, read> vals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> first: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> second: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sizes: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> u: U;
"#,
    quantities!(),
    r#"
struct S { a: vec4<u32>, b: vec4<u32> };
fn at(x: i32, y: i32) -> S {
    if (x < 0 || y < 0) { return S(vec4<u32>(0u), vec4<u32>(0u)); }
    let j = u32(y) * u.w + u32(x);
    return S(first[j], second[j]);
}
struct Q { mean: vec4<f32>, v: f32 };
// one quadrant: x0 and y0 are the column and row before it
fn quadrant(a: S, b: S, c: S, d: S, count: u32, own: S) -> Q {
    let s1 = d.a - b.a - c.a + a.a;
    let s2 = d.b - b.b - c.b + a.b;
    let n = f32(count);
    var one: vec2<u32>;  // sums of the compared value and of alpha
    var two: vec2<u32>;  // sums of their squares
    var mid: vec2<u32>;  // the pixel's own values
    if (u.i0 == 0u) {
        one = vec2<u32>(s2.x, s1.w); two = s2.yz; mid = vec2<u32>(own.b.x, own.a.w);
    } else {
        one = vec2<u32>(s1[u.i1], s1.w); two = vec2<u32>(s2[u.i1], s2.w); mid = vec2<u32>(own.a[u.i1], own.a.w);
    }
    // deviations from the pixel itself: small numbers where it is flat
    let d1 = vec2<f32>(bitcast<vec2<i32>>(one - count * mid)) / n;
    let d2 = vec2<f32>(two - 2u * mid * one + count * mid * mid) / n;
    let unit = vec2<f32>(select(1.0, 2.5, u.i0 == 2u) / k(0u), 1.0 / 255.0);
    let v = (d2 - d1 * d1) * unit * unit;
    var mean = vec4<f32>(s1) / (n * 255.0);
    if (u.i0 == 2u) { mean = vec4<f32>(vec3<f32>(s1.xyz) / n * (2.5 / k(0u)) - 1.25, mean.w); }
    return Q(mean, max(v.x + v.y, 0.0));
}
// premultiplied mean of the four quadrants, weighted by their flatness
fn window(p: vec2<i32>, n: vec2<i32>, own: S) -> vec4<f32> {
    let x0 = max(p.x - n.x, 0); let x1 = min(p.x + n.x, i32(u.w) - 1);
    let y0 = max(p.y - n.y, 0); let y1 = min(p.y + n.y, i32(u.h) - 1);
    let l = u32(p.x - x0 + 1); let r = u32(x1 - p.x + 1);
    let t = u32(p.y - y0 + 1); let b = u32(y1 - p.y + 1);
    let s00 = at(x0 - 1, y0 - 1); let s10 = at(p.x - 1, y0 - 1); let s20 = at(p.x, y0 - 1); let s30 = at(x1, y0 - 1);
    let s01 = at(x0 - 1, p.y - 1); let s11 = at(p.x - 1, p.y - 1); let s21 = at(p.x, p.y - 1); let s31 = at(x1, p.y - 1);
    let s02 = at(x0 - 1, p.y); let s12 = at(p.x - 1, p.y); let s22 = at(p.x, p.y); let s32 = at(x1, p.y);
    let s03 = at(x0 - 1, y1); let s13 = at(p.x - 1, y1); let s23 = at(p.x, y1); let s33 = at(x1, y1);
    let q0 = quadrant(s00, s20, s02, s22, l * t, own);
    let q1 = quadrant(s10, s30, s12, s32, r * t, own);
    let q2 = quadrant(s01, s21, s03, s23, l * b, own);
    let q3 = quadrant(s11, s31, s13, s33, r * b, own);
    let v = vec4<f32>(q0.v, q1.v, q2.v, q3.v);
    let least = min(min(v.x, v.y), min(v.z, v.w));
    let f = pow((least + k(4u)) / (v + k(4u)), vec4<f32>(k(3u)));
    return (f.x * q0.mean + f.y * q1.mean + f.z * q2.mean + f.w * q3.mean) / (f.x + f.y + f.z + f.w);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let size = select(k(5u), sizes[i].x, u.i0 == 0u);
    if (!(size > 0.0)) { return; }
    let own = S(first_of(i), second_of(i));
    let s = size * vec2<f32>(k(1u), k(2u));
    let n = vec2<i32>(floor(s));
    let t = s - floor(s);
    let p = vec2<i32>(g.xy);
    var m = window(p, n, own);
    if (k(1u) == k(2u)) {
        if (t.x > 0.0) { m = mix(m, window(p, n + 1, own), t.x); }
    } else {
        if (t.x > 0.0) { m = mix(m, window(p, n + vec2<i32>(1, 0), own), t.x); }
        if (t.y > 0.0) {
            var low = window(p, n + vec2<i32>(0, 1), own);
            if (t.x > 0.0) { low = mix(low, window(p, n + 1, own), t.x); }
            m = mix(m, low, t.y);
        }
    }
    let seen = m.w > 1.0 / 65536.0;
    if (u.i0 == 0u) {
        dst[i] = select(vec4<f32>(0.0), vec4<f32>(m.xyz / max(m.w, 1e-6), m.w), seen);
    } else {
        dst[i][u.i1] = select(0.0, m[u.i1] / max(m.w, 1e-6), seen && own.a.w > 0u);
    }
}
"#
);

// -------------------------------------------- round and edge-following

const TENSOR: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> px: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
"#,
    packed!(),
    r#"
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let x0 = max(g.x, 1u) - 1u; let x1 = min(g.x + 1u, u.w - 1u);
    let r0 = (max(g.y, 1u) - 1u) * u.w; let r = g.y * u.w; let r1 = min(g.y + 1u, u.h - 1u) * u.w;
    let a = premul(r0 + x0).xyz; let b = premul(r0 + g.x).xyz; let c = premul(r0 + x1).xyz;
    let d = premul(r + x0).xyz; let e = premul(r + x1).xyz;
    let f = premul(r1 + x0).xyz; let m = premul(r1 + g.x).xyz; let n = premul(r1 + x1).xyz;
    let gx = ((c + 2.0 * e + n) - (a + 2.0 * d + f)) * 0.25;
    let gy = ((f + 2.0 * m + n) - (a + 2.0 * b + c)) * 0.25;
    dst[r + g.x] = vec4<f32>(dot(gx, gx), dot(gx, gy), dot(gy, gy), 0.0);
}
"#
);

/// Tensor to (cos, sin, anisotropy) along the edge; i0 = 1: snapped like
/// `OrientedKernels`.
const ORIENT: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read_write> t: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> u: U;
const PI: f32 = 3.14159265358979;
fn half_turn(c0: f32, s0: f32) -> f32 {
    let turn = s0 < 0.0 || (s0 == 0.0 && c0 < 0.0);
    let c = select(c0, -c0, turn);
    let s = select(s0, -s0, turn);
    let low = min(abs(c), abs(s));
    let high = max(abs(c), abs(s));
    if (!(high > 0.0)) { return 0.0; }
    let q = low / high;
    let q2 = q * q;
    var a = q * (0.9998660 + q2 * (-0.3302995 + q2 * (0.1801410 + q2 * (-0.0851330 + q2 * 0.0208351))));
    if (abs(s) > abs(c)) { a = PI * 0.5 - a; }
    if (c < 0.0) { a = PI - a; }
    return clamp(a / PI, 0.0, 1.0);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let e = t[i].x; let f = t[i].y; let h = t[i].z;
    let d = sqrt((e - h) * (e - h) + 4.0 * f * f);
    let l1 = 0.5 * (e + h + d);
    let l2 = 0.5 * (e + h - d);
    let v = vec2<f32>(l1 - e, -f);
    let len = length(v);
    var c = 1.0;
    var s = 0.0;
    if (len > 0.0) { c = v.x / len; s = v.y / len; } else if (e > h) { c = 0.0; s = 1.0; }
    var an = 0.0;
    if (l1 + l2 > 0.0) { an = clamp((l1 - l2) / (l1 + l2), 0.0, 1.0); }
    if (u.i0 == 1u) {
        let turn = f32(u32(floor(half_turn(c, s) * 32.0 + 0.5)) % 32u) * (PI / 32.0);
        c = cos(turn);
        s = sin(turn);
        an = floor(an * 7.0 + 0.5) / 7.0;
    }
    t[i] = vec4<f32>(c, s, an, 0.0);
}
"#
);

/// The taps of `sector::Shape` and their weights; k: 1-2 stretch.
macro_rules! sectors {
    () => {
        r#"
struct Shape { m: vec4<f32>, reach: vec2<i32>, step: i32 };
fn shape(r: f32, c: f32, s: f32, an: f32) -> Shape {
    let ds = vec2<f32>(k(1u), k(2u));
    let e = 1.0 + clamp(an, 0.0, 1.0);
    let a = r * e;
    let b = r / e;
    let reach = vec2<i32>(floor(ds * vec2<f32>(
        sqrt(a * a * c * c + b * b * s * s), sqrt(a * a * s * s + b * b * c * c)) * (1.0 + 1e-6)));
    return Shape(vec4<f32>(c / (a * ds.x), s / (a * ds.y), -s / (b * ds.x), c / (b * ds.y)), reach,
        max((max(reach.x, reach.y) + 15) / 16, 1));
}
// first and last column step inside the ellipse on a row
fn chord(z: Shape, fy: f32) -> vec2<f32> {
    let a = z.m.x * z.m.x + z.m.z * z.m.z;
    let b = (z.m.x * z.m.y + z.m.z * z.m.w) * fy;
    let c = (z.m.y * z.m.y + z.m.w * z.m.w) * fy * fy - 1.0;
    let d = b * b - a * c;
    if (d < 0.0) { return vec2<f32>(1.0, 0.0); }
    let e = sqrt(d);
    return vec2<f32>(-b - e, -b + e) / (a * f32(z.step));
}
// Opposite sectors come in four pairs: half the sum and half the
// difference of the weights of a tap in each pair.
struct W { a: vec4<f32>, b: vec4<f32> };
fn weights(m: vec4<f32>, d: vec2<f32>) -> W {
    let p = vec2<f32>(dot(m.xy, d), dot(m.zw, d));
    let r2 = dot(p, p);
    if (r2 >= 1.0) { return W(vec4<f32>(0.0), vec4<f32>(0.0)); }
    let t = vec4<f32>(p.y, p.x, (p.x + p.y) * 0.70710678118654752, (p.x - p.y) * 0.70710678118654752);
    let base = 0.15 - 0.6240774604560367 * t.yxwz * t.yxwz;
    var one = max(base + t, vec4<f32>(0.0));
    var two = max(base - t, vec4<f32>(0.0));
    one *= one;
    two *= two;
    let sum = one + two;
    let f = 0.5 * (1.0 - r2) * (1.0 - r2) / dot(sum, vec4<f32>(1.0));
    return W(sum * f, (one - two) * f);
}
// from sums and differences back to the sectors, in pairs
fn apart(sum: vec4<f32>, difference: vec4<f32>) -> W {
    let one = sum + difference;
    let two = sum - difference;
    return W(vec4<f32>(one.x, two.x, one.y, two.y), vec4<f32>(one.z, two.z, one.w, two.w));
}
// weights of the eight sectors by their variances; unused ones have w = 0
fn choose(va: vec4<f32>, vb: vec4<f32>, wa: vec4<f32>, wb: vec4<f32>) -> W {
    let a = select(vec4<f32>(3e38), max(va, vec4<f32>(0.0)), wa > vec4<f32>(0.0));
    let b = select(vec4<f32>(3e38), max(vb, vec4<f32>(0.0)), wb > vec4<f32>(0.0));
    let m = min(a, b);
    let least = min(min(m.x, m.y), min(m.z, m.w)) + k(4u);
    let n = vec4<f32>(k(3u));
    return W(
        select(vec4<f32>(0.0), pow(least / (a + k(4u)), n), wa > vec4<f32>(0.0)),
        select(vec4<f32>(0.0), pow(least / (b + k(4u)), n), wb > vec4<f32>(0.0)));
}
"#
    };
}

/// The loop over the taps: calls `add(d, e, w)` for every pair of taps
/// opposite each other, with their values relative to the centre. The
/// second tap has the weights of the first with the sectors of every pair
/// swapped, so `w.a` goes with `d + e` and `w.b` with `d - e`. A tap
/// outside the image gets the factor 0 in `on`.
macro_rules! taps {
    ($add:expr) => {
        concat!(
            r#"
    let steps = z.reach / z.step;
    let size = vec2<i32>(i32(u.w), i32(u.h));
    let inside = all(p >= z.reach) && all(p + z.reach < size);
    for (var y = 0; y <= steps.y; y++) {
        let fy = f32(y * z.step);
        let c = chord(z, fy);
        // the first row is its own mirror image
        for (var x = max(select(-steps.x, 1, y == 0), i32(ceil(c.x - 0.001))); x <= min(steps.x, i32(floor(c.y + 0.001))); x++) {
            let o = vec2<i32>(x, y) * z.step;
            let w = weights(z.m, vec2<f32>(o));
            var q0 = p + o;
            var q1 = p - o;
            var on = vec2<f32>(1.0);
            if (!inside) {
                on = vec2<f32>(
                    f32(all(q0 >= vec2<i32>(0)) && all(q0 < size)),
                    f32(all(q1 >= vec2<i32>(0)) && all(q1 < size)));
                q0 = clamp(q0, vec2<i32>(0), size - 1);
                q1 = clamp(q1, vec2<i32>(0), size - 1);
            }
            let d = (value(u32(q0.y * size.x + q0.x)) - v0) * on.x;
            let e = (value(u32(q1.y * size.x + q1.x)) - v0) * on.y;
"#,
            $add,
            r#"
            wp += 2.0 * w.a;
            if (!inside) {
                wp += w.a * (on.x + on.y - 2.0);
                wm += w.b * (on.x - on.y);
            }
        }
    }
    // the centre: an eighth for every sector
    let ws = apart(wp + 0.125, wm);
    let wa = ws.a;
    let wb = ws.b;
"#
        )
    };
}

/// One window per pixel; i0 = 1: along the edges, else circles with
/// `CircleKernels`' radii up to k(5).
macro_rules! colour {
    ($opaque:expr) => {
        wgsl!(
            r#"
@group(0) @binding(0) var<storage, read> px: array<u32>;
@group(0) @binding(1) var<storage, read> sizes: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> along: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> u: U;
"#,
            $opaque,
            packed!(),
            sectors!(),
            r#"
fn value(j: u32) -> vec4<f32> { return premul(j); }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    var r = sizes[i].x;
    if (!(r > 0.0)) { return; }
    var o = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    if (u.i0 == 1u) {
        o = along[i];
    } else {
        r = min(select(16.0 + floor((r - 16.0) * 4.0 + 0.5) / 4.0, floor(r * 16.0 + 0.5) / 16.0, r <= 16.0), k(5u));
        if (!(r > 0.0)) { return; }
    }
    let z = shape(r, o.x, o.y, o.z);
    if (z.reach.x < 1 && z.reach.y < 1) { return; }
    let p = vec2<i32>(g.xy);
    let v0 = premul(i);
    var a0 = vec3<f32>(0.0); var a1 = a0; var a2 = a0; var a3 = a0;
    var b0 = a0; var b1 = a0; var b2 = a0; var b3 = a0;
    var qp = vec4<f32>(0.0); var qm = qp; var sp = qp; var sm = qp; var ap = qp; var am = qp;
    var wp = vec4<f32>(0.0); var wm = wp;
"#,
            taps!(
                r#"
            let g0 = d.xyz + e.xyz;
            let g1 = d.xyz - e.xyz;
            a0 += w.a.x * g0; a1 += w.a.y * g0; a2 += w.a.z * g0; a3 += w.a.w * g0;
            b0 += w.b.x * g1; b1 += w.b.y * g1; b2 += w.b.z * g1; b3 += w.b.w * g1;
            let l = luma(d.xyz);
            let m = luma(e.xyz);
            qp += w.a * (l + m); qm += w.b * (l - m);
            var s = l * l;
            var t = m * m;
            if (!OPAQUE) {
                s += d.w * d.w;
                t += e.w * e.w;
                ap += w.a * (d.w + e.w); am += w.b * (d.w - e.w);
            }
            sp += w.a * (s + t); sm += w.b * (s - t);
"#
            ),
            r#"
    let ia = select(vec4<f32>(0.0), 1.0 / wa, wa > vec4<f32>(0.0));
    let ib = select(vec4<f32>(0.0), 1.0 / wb, wb > vec4<f32>(0.0));
    let q = apart(qp, qm);
    let al = apart(ap, am);
    let sq = apart(sp, sm);
    let qa = q.a * ia; let qb = q.b * ib; let aa = al.a * ia; let ab = al.b * ib;
    let f = choose(sq.a * ia - qa * qa - aa * aa, sq.b * ib - qb * qb - ab * ab, wa, wb);
    let ga = f.a * ia;
    let gb = f.b * ib;
    let total = dot(f.a + f.b, vec4<f32>(1.0));
    let sum = a0 * (ga.x + ga.y) + b0 * (ga.x - ga.y) + a1 * (ga.z + ga.w) + b1 * (ga.z - ga.w)
        + a2 * (gb.x + gb.y) + b2 * (gb.x - gb.y) + a3 * (gb.z + gb.w) + b3 * (gb.z - gb.w);
    let m = v0 + vec4<f32>(sum, dot(f.a, aa) + dot(f.b, ab)) / total;
    dst[i] = select(vec4<f32>(0.0), vec4<f32>(m.xyz / max(m.w, 1e-6), m.w), m.w > 1.0 / 65536.0);
}
"#
        )
    };
}
const COLOUR: [&str; 2] = [
    colour!("const OPAQUE = false;\n"),
    colour!("const OPAQUE = true;\n"),
];

/// One channel with one size, k(5), into component i1 of `dst`; i0 = 1:
/// along the edges. `value(j)` is (channel, alpha), premultiplied.
macro_rules! one_channel {
    ($opaque:expr, $bindings:expr, $value:expr) => {
        wgsl!(
            r#"
@group(0) @binding(0) var<storage, read> along: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
"#,
            $opaque,
            $bindings,
            $value,
            sectors!(),
            r#"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let o = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), along[i], u.i0 == 1u);
    let z = shape(k(5u), o.x, o.y, o.z);
    if (z.reach.x < 1 && z.reach.y < 1) { return; }
    let p = vec2<i32>(g.xy);
    let v0 = value(i);
    var qp = vec4<f32>(0.0); var qm = qp; var ap = qp; var am = qp; var sp = qp; var sm = qp;
    var wp = vec4<f32>(0.0); var wm = wp;
"#,
            taps!(
                r#"
            var s = d.x * d.x;
            var t = e.x * e.x;
            qp += w.a * (d.x + e.x); qm += w.b * (d.x - e.x);
            if (!OPAQUE) {
                s += d.y * d.y;
                t += e.y * e.y;
                ap += w.a * (d.y + e.y); am += w.b * (d.y - e.y);
            }
            sp += w.a * (s + t); sm += w.b * (s - t);
"#
            ),
            r#"
    let ia = select(vec4<f32>(0.0), 1.0 / wa, wa > vec4<f32>(0.0));
    let ib = select(vec4<f32>(0.0), 1.0 / wb, wb > vec4<f32>(0.0));
    let q = apart(qp, qm);
    let al = apart(ap, am);
    let sq = apart(sp, sm);
    let qa = q.a * ia; let qb = q.b * ib; let aa = al.a * ia; let ab = al.b * ib;
    let f = choose(sq.a * ia - qa * qa - aa * aa, sq.b * ib - qb * qb - ab * ab, wa, wb);
    let m = v0 + vec2<f32>(dot(f.a, qa) + dot(f.b, qb), dot(f.a, aa) + dot(f.b, ab)) / dot(f.a + f.b, vec4<f32>(1.0));
    dst[i][u.i1] = select(0.0, m.x / max(m.y, 1e-6), m.y > 1.0 / 65536.0 && v0.y > 1.0 / 65536.0);
}
"#
        )
    };
}

macro_rules! rgb_channel {
    ($opaque:expr) => {
        one_channel!(
            $opaque,
            "@group(0) @binding(3) var<storage, read> px: array<u32>;\n",
            r#"
fn value(j: u32) -> vec2<f32> {
    let p = px[j];
    let c = f32((p >> (16u - 8u * u.i1)) & 255u) / 255.0;
    if (OPAQUE) { return vec2<f32>(c, 1.0); }
    return vec2<f32>(c, f32(p >> 24u) / 255.0);
}
"#
        )
    };
}
macro_rules! plane_channel {
    ($opaque:expr) => {
        one_channel!(
            $opaque,
            "@group(0) @binding(3) var<storage, read> vals: array<f32>;\n",
            r#"
fn value(j: u32) -> vec2<f32> {
    let c = vals[4u * j + u.i1];
    if (OPAQUE) { return vec2<f32>(c, 1.0); }
    return vec2<f32>(c, vals[4u * j + 3u]);
}
"#
        )
    };
}
const CHANNEL_RGB: [&str; 2] = [
    rgb_channel!("const OPAQUE = false;\n"),
    rgb_channel!("const OPAQUE = true;\n"),
];
const CHANNEL_PLANE: [&str; 2] = [
    plane_channel!("const OPAQUE = false;\n"),
    plane_channel!("const OPAQUE = true;\n"),
];

const COPY: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    dst[i] = src[i];
}
"#
);

/// Straight RGB to the space (`dst`) and premultiplied there (`vals`).
const SPLIT: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vals: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> u: U;
"#,
    spaces!(),
    r#"
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let a = src[i].w;
    let v = to_space(src[i].xyz, u.i0);
    dst[i] = vec4<f32>(v, a);
    vals[i] = vec4<f32>(v * a, a);
}
"#
);

/// `effect::compose`; i0 the space, i1 the view (0: result, 1-3: that
/// channel in gray).
const JOIN: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> u: U;
"#,
    spaces!(),
    r#"
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let v = dst[i];
    if (u.i1 > 0u) {
        let c = u.i1 - 1u;
        var o = v[c];
        if (c > 0u && u.i0 == 1u) { o += 0.5; }
        if (c > 0u && u.i0 == 2u) { o = o * 0.5 + 0.5; }
        dst[i] = vec4<f32>(o, o, o, v.w);
    } else {
        dst[i] = vec4<f32>(from_space(v.xyz, u.i0), v.w);
    }
}
"#
);

// -------------------------------------------------------------- recording

/// Steps per unit so that the squares of a window's `(nx + 1)(ny + 1)`
/// values add up to less than 2^32.
fn steps(size: f64, stretch: (f64, f64)) -> f32 {
    let area = (size * stretch.0 + 2.0).floor() * (size * stretch.1 + 2.0).floor();
    (4_294_967_295.0 / area).sqrt().floor().min(32_767.0) as f32
}

impl Frame<'_> {
    fn packed(&self, gpu: &mut Gpu) -> wgpu::Buffer {
        gpu.reuse("frame.bgra", (self.w * self.h * 4) as u64)
    }

    /// The summed-area tables; `mode` and `scale` as in `quantities!`.
    fn tables(
        &self,
        gpu: &mut Gpu,
        enc: &mut wgpu::CommandEncoder,
        vals: &wgpu::Buffer,
        mode: u32,
        scale: f32,
    ) -> [wgpu::Buffer; 2] {
        let (w, h) = (self.w, self.h);
        let px = self.packed(gpu);
        let first = gpu.plane("kuw.first", w, h);
        let second = gpu.plane("kuw.second", w, h);
        let u = gpu.block(w, h, [mode, 0], &[scale]);
        gpu.dispatch(
            enc,
            ROWS,
            &[&px, vals, &first, &second, &u],
            (1, ae_gpu::groups(h, 64), 1),
        );
        gpu.dispatch(
            enc,
            COLUMNS,
            &[&first, &second, &u],
            (ae_gpu::groups(w, 64), 1, 1),
        );
        [first, second]
    }

    /// Edge directions, `OrientedKernels`-like if `snapped`.
    fn directions(
        &self,
        gpu: &mut Gpu,
        enc: &mut wgpu::CommandEncoder,
        snapped: bool,
    ) -> wgpu::Buffer {
        let (w, h) = (self.w, self.h);
        let px = self.packed(gpu);
        let t = gpu.plane("kuw.along", w, h);
        let tmp = gpu.plane("kuw.tmp", w, h);
        let u = gpu.block(w, h, [u32::from(snapped), 0], &[]);
        gpu.pass(enc, TENSOR, &[&px, &t, &u], w, h);
        for _ in 0..2 {
            gpu.box_mean(enc, &t, &tmp, &t, tensor_radius(1.0), w, h);
        }
        gpu.pass(enc, ORIENT, &[&t, &u], w, h);
        t
    }

    /// `sizes`: the window size of every pixel in x, none above
    /// `max_size`. Returns the straight result.
    pub fn per_pixel(
        &self,
        gpu: &mut Gpu,
        enc: &mut wgpu::CommandEncoder,
        sizes: &wgpu::Buffer,
        max_size: f64,
        win: Windows,
    ) -> wgpu::Buffer {
        let (w, h) = (self.w, self.h);
        let px = self.packed(gpu);
        let dst = gpu.plane("kuw.dst", w, h);
        // Pixels without a window stay as they are.
        let u = gpu.block(w, h, [0; 2], &[]);
        gpu.pass(enc, COPY, &[self.src, &dst, &u], w, h);
        let grid = (ae_gpu::groups(w, 8), ae_gpu::groups(h, 8), 1);
        let (sx, sy) = win.stretch;
        let mut f = [
            0.0,
            sx as f32,
            sy as f32,
            win.sharpness as f32,
            EPS as f32,
            0.0,
        ];
        if win.window == Window::Square {
            f[0] = steps(max_size, win.stretch);
            let [first, second] = self.tables(gpu, enc, self.src, 0, f[0]);
            let u = gpu.block(w, h, [0, 0], &f);
            gpu.dispatch(
                enc,
                SQUARE,
                &[&px, self.src, &first, &second, sizes, &dst, &u],
                grid,
            );
        } else {
            let oriented = win.window == Window::Anisotropic;
            let along = if oriented {
                self.directions(gpu, enc, false)
            } else {
                sizes.clone()
            };
            f[5] = crate::sector::CircleKernels::new(max_size, (1.0, 1.0))
                .binned_radius(max_size)
                .unwrap_or(0.0) as f32;
            let u = gpu.block(w, h, [u32::from(oriented), 0], &f);
            gpu.dispatch(
                enc,
                COLOUR[usize::from(self.opaque)],
                &[&px, sizes, &along, &dst, &u],
                grid,
            );
        }
        dst
    }

    /// `sizes`: one per channel of `space`, 0 keeps it. `view`: 0 the
    /// result, 1-3 a channel in gray.
    pub fn per_channel(
        &self,
        gpu: &mut Gpu,
        enc: &mut wgpu::CommandEncoder,
        space: Space,
        sizes: [f64; 3],
        view: u32,
        win: Windows,
    ) -> wgpu::Buffer {
        let (w, h) = (self.w, self.h);
        let px = self.packed(gpu);
        let dst = gpu.plane("kuw.dst", w, h);
        let vals = if space == Space::Rgb {
            let u = gpu.block(w, h, [0; 2], &[]);
            gpu.pass(enc, COPY, &[self.src, &dst, &u], w, h);
            None
        } else {
            let vals = gpu.plane("kuw.vals", w, h);
            let u = gpu.block(w, h, [space as u32, 0], &[]);
            gpu.pass(enc, SPLIT, &[self.src, &dst, &vals, &u], w, h);
            Some(vals)
        };
        let grid = (ae_gpu::groups(w, 8), ae_gpu::groups(h, 8), 1);
        let (sx, sy) = win.stretch;
        let params = |scale: f32, size: f64| {
            [
                scale,
                sx as f32,
                sy as f32,
                win.sharpness as f32,
                EPS as f32,
                size as f32,
            ]
        };
        let active = (0..3).filter(|&c| sizes[c] > 0.0);
        let largest = sizes.iter().copied().fold(0.0, f64::max);
        if largest <= 0.0 {
            // nothing to filter
        } else if win.window == Window::Square {
            let (mode, scale) = if vals.is_some() {
                (2, steps(largest, win.stretch))
            } else {
                (1, 255.0)
            };
            let vals = vals.as_ref().unwrap_or(self.src);
            let [first, second] = self.tables(gpu, enc, vals, mode, scale);
            for c in active {
                let u = gpu.block(w, h, [mode, c as u32], &params(scale, sizes[c]));
                gpu.dispatch(
                    enc,
                    SQUARE,
                    &[&px, vals, &first, &second, self.src, &dst, &u],
                    grid,
                );
            }
        } else {
            let oriented = win.window == Window::Anisotropic;
            let along = if oriented {
                self.directions(gpu, enc, true)
            } else {
                self.src.clone()
            };
            for c in active {
                let u = gpu.block(
                    w,
                    h,
                    [u32::from(oriented), c as u32],
                    &params(0.0, sizes[c]),
                );
                let (shader, values) = match &vals {
                    Some(vals) => (CHANNEL_PLANE[usize::from(self.opaque)], vals),
                    None => (CHANNEL_RGB[usize::from(self.opaque)], &px),
                };
                gpu.dispatch(enc, shader, &[&along, &dst, &u, values], grid);
            }
        }
        if space != Space::Rgb || view > 0 {
            let u = gpu.block(w, h, [space as u32, view], &[]);
            gpu.pass(enc, JOIN, &[&dst, &u], w, h);
        }
        dst
    }
}
