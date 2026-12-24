//! GPU mode for L0 Gradient (wgpu compute through `ae_gpu`).
//!
//! The same solver as `effect::render` / `ae_l0::solve`, entirely on the
//! GPU: the layer is uploaded as is, a prep pass builds the planes
//! (premultiplied channel, and alpha unless the layer is opaque), the
//! half-quadratic splitting runs, and a compose pass divides by the
//! smoothed alpha and writes the requested region, which is all that
//! comes back. Per iteration three dispatches, each a shared-memory FFT:
//!
//! 1. rows (two real rows per workgroup: one row of two planes, or two
//!    rows of the last plane; only the planes still iterating):
//!    thresholded forward differences (periodic; the premultiplied
//!    plane and its alpha share the edge decision), right-hand side
//!    `I + beta D^T (h, v)`, forward FFT of two real planes packed as one
//!    complex row, split into their half spectra;
//! 2. columns (several adjacent ones per workgroup, so the loads are
//!    coalesced): forward FFT, divide by `1 + beta (dx + dy)` (the
//!    analytic eigenvalues of D^T D), inverse FFT;
//! 3. rows: Hermitian extension of the two half spectra, inverse FFT,
//!    the new planes.
//!
//! Each plane runs its own beta schedule; a plane whose iterations are
//! done is left as it is. The FFT is a mixed-radix (8, 4, 2, 3, 5)
//! Stockham FFT, generated per layer size with the size and the stages
//! baked in, so the periodic boundary is the layer's own size as on the
//! CPU. A side with another prime factor takes Bluestein's algorithm (a
//! chirp convolution through a smooth FFT of at least twice its length).
//! A side above 4096, or one whose FFT does not fit in workgroup memory,
//! takes the CPU path. Twiddles, chirps and eigenvalues come from
//! `ae_detmath::sin_cos_precise`.
//!
//! Precision: everything is f32 (the CPU keeps the state and the
//! threshold decisions in f64 and filters in f32), so pixels sitting on
//! the edge threshold may flip. `effect.rs` is untouched and remains the
//! reference; any GPU failure falls back to it, and `ONMK_NO_GPU`
//! forces it.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Mutex, OnceLock};

use ae_gpu::wgpu;
use ae_l0::Schedule;
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::{workers_for, DEFAULT_MIN_ELEMENTS};
use bytemuck::{Pod, Zeroable};

use crate::effect::{self, Settings, MAX_VALUE};

/// Threads per workgroup (the column pass may use `WIDE_COLS`).
const WG: usize = 256;
/// Threads of a two-column workgroup (and of a Bluestein row one), when
/// the device allows them.
const WIDE_COLS: u32 = 512;
/// Largest supported side (a whole row must fit in workgroup memory).
const MAX_SIDE: usize = 4096;
/// Distinct layer shapes whose shaders are kept. Each costs ~100-150 KB
/// of source and five pipelines for the rest of the process (never
/// freed: the pipeline cache is keyed by the source's address), so a
/// layer whose size changes every frame would otherwise grow without
/// bound; shapes beyond the cap render on the CPU.
const MAX_SHAPES: usize = 64;
/// "No plane" in the compose table.
const NONE: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    lanes: u32,
    /// 1: lanes 2q and 2q + 1 share the edge decision (premultiplied
    /// channel + its alpha); 0: they are independent channels
    pair_shared: u32,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
    inv_wh: f32,
    _p0: u32,
    /// what each lane smooths: channel 0..2 (premultiplied) or 3 (alpha)
    kind: [u32; 8],
    /// per output channel: its premultiplied lane, or NONE (kept)
    chan_lane: [u32; 4],
    /// per output channel: its alpha lane, or NONE (opaque)
    chan_alpha: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Iter {
    beta: [f32; 8],
    thr: [f32; 8],
    on: [u32; 8],
    /// the active lanes in order (the row and column jobs' lanes)
    act: [u32; 8],
    nact: u32,
    _p: [u32; 3],
}

const HEAD: &str = r#"
const NPIX: u32 = W * H;
const NONE: u32 = 0xffffffffu;
struct Dims {
    lanes: u32, pair_shared: u32, rx: u32, ry: u32,
    rw: u32, rh: u32, inv_wh: f32, p0: u32,
    kind: array<vec4<u32>, 2>,
    chan_lane: vec4<u32>,
    chan_alpha: vec4<u32>,
};
@group(0) @binding(4) var<uniform> D: Dims;
// The kit's finite_or_zero / the solver's value() and alpha(), with
// the finiteness test on the bits (immune to fast-math NaN folding).
fn fz(v: f32) -> f32 { return select(0.0, v, (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u); }
fn alpha_of(p: vec4<f32>) -> f32 { return max(fz(p.w), 0.0); }
fn value_of(v: f32) -> f32 { return clamp(fz(v), -MAXV, MAXV); }
"#;

const ITER: &str = r#"
struct Iter {
    beta: array<vec4<f32>, 2>,
    thr: array<vec4<f32>, 2>,
    on: array<vec4<u32>, 2>,
    act: array<vec4<u32>, 2>,
    nact: u32,
};
@group(0) @binding(5) var<uniform> It: Iter;
fn lane_at(i: u32) -> u32 { return It.act[i / 4u][i % 4u]; }
fn beta_of(l: u32) -> f32 { return It.beta[l / 4u][l % 4u]; }
fn thr_of(l: u32) -> f32 { return It.thr[l / 4u][l % 4u]; }
fn active_of(l: u32) -> bool { return It.on[l / 4u][l % 4u] != 0u; }
"#;

const FFT_COMMON: &str = r#"
@group(0) @binding(3) var<storage, read> tw: array<vec2<f32>>;
var<workgroup> buf: array<vec2<f32>, MAXN>;
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
// a * (i s)
fn mul_i(a: vec2<f32>, s: f32) -> vec2<f32> { return vec2<f32>(-s * a.y, s * a.x); }
// exp(-+2 pi i k / n) from the axis tables (`k` includes the axis offset)
fn twid(k: u32, s: f32) -> vec2<f32> {
    let t = tw[k];
    return vec2<f32>(t.x, -s * t.y);
}
"#;

fn butterfly(r: usize) -> &'static str {
    match r {
        2 => "            v[o] = a0 + a1;\n            v[o + 1u] = a0 - a1;",
        3 => {
            "            let t1 = a1 + a2;
            let mm = a0 - 0.5 * t1;
            let dd = mul_i(a1 - a2, s * 0.86602540378443864676);
            v[o] = a0 + t1;
            v[o + 1u] = mm + dd;
            v[o + 2u] = mm - dd;"
        }
        4 => {
            "            let t0 = a0 + a2;
            let t1 = a0 - a2;
            let t2 = a1 + a3;
            let t3 = mul_i(a1 - a3, s);
            v[o] = t0 + t2;
            v[o + 1u] = t1 + t3;
            v[o + 2u] = t0 - t2;
            v[o + 3u] = t1 - t3;"
        }
        8 => {
            "            let e0 = a0 + a4;
            let e1 = a0 - a4;
            let e2 = a2 + a6;
            let e3 = mul_i(a2 - a6, s);
            let ev0 = e0 + e2;
            let ev1 = e1 + e3;
            let ev2 = e0 - e2;
            let ev3 = e1 - e3;
            let o0 = a1 + a5;
            let o1 = a1 - a5;
            let o2 = a3 + a7;
            let o3 = mul_i(a3 - a7, s);
            let od0 = o0 + o2;
            let od1 = o1 + o3;
            let od2 = o0 - o2;
            let od3 = o1 - o3;
            let p1 = 0.70710678118654752440 * (od1 + mul_i(od1, s));
            let p2 = mul_i(od2, s);
            let p3 = 0.70710678118654752440 * (mul_i(od3, s) - od3);
            v[o] = ev0 + od0;
            v[o + 1u] = ev1 + p1;
            v[o + 2u] = ev2 + p2;
            v[o + 3u] = ev3 + p3;
            v[o + 4u] = ev0 - od0;
            v[o + 5u] = ev1 - p1;
            v[o + 6u] = ev2 - p2;
            v[o + 7u] = ev3 - p3;"
        }
        _ => {
            "            let t1 = a1 + a4;
            let t2 = a2 + a3;
            let t3 = a1 - a4;
            let t4 = a2 - a3;
            let m1 = a0 + 0.30901699437494742410 * t1 - 0.80901699437494742410 * t2;
            let m2 = a0 - 0.80901699437494742410 * t1 + 0.30901699437494742410 * t2;
            let s1 = s * 0.95105651629515357212;
            let s2 = s * 0.58778525229247312917;
            let n1 = mul_i(s1 * t3 + s2 * t4, 1.0);
            let n2 = mul_i(s2 * t3 - s1 * t4, 1.0);
            v[o] = a0 + t1 + t2;
            v[o + 1u] = m1 + n1;
            v[o + 2u] = m2 + n2;
            v[o + 3u] = m2 - n2;
            v[o + 4u] = m1 - n1;"
        }
    }
}

/// One Stockham stage of radix `r` in place in `buf`, as a function
/// `fname(lid)` with everything constant baked in (sizes, direction `s`,
/// the per-thread butterflies unrolled): `cnt` lines of length `n` back
/// to back, sub-transform length `ns` so far. Butterfly b of a line reads
/// b + q m (q < r, m = n / r), twiddles by w_{ns r}^{j q} (j = b mod ns;
/// w^j from the table, its powers by products) and writes
/// (b - j) r + j + q ns. A thread's butterflies stay in registers across
/// the barrier between the reads and the writes.
#[allow(clippy::too_many_arguments)]
fn stage_source(
    fname: &str,
    n: usize,
    cnt: usize,
    off: usize,
    r: usize,
    ns: usize,
    s: f32,
    wg: usize,
) -> String {
    use std::fmt::Write;
    let m = n / r;
    let tot = m * cnt;
    let step = n / (ns * r);
    let per = tot.div_ceil(wg);
    let mut o = format!("fn {fname}(lid: u32) {{\n    let s = {s:.1};\n");
    for t in 0..per {
        for q in 0..r {
            let _ = writeln!(o, "    var v{t}_{q}: vec2<f32>;");
        }
    }
    let index = |o: &mut String, t: usize| {
        let _ = writeln!(o, "    {{\n        let b = lid + {}u;", t * wg);
        if cnt == 1 {
            let _ = writeln!(o, "        let line = 0u;\n        let bb = b;");
        } else {
            let _ = writeln!(
                o,
                "        let line = b / {m}u;\n        let bb = b - line * {m}u;"
            );
        }
        let _ = writeln!(o, "        let j = bb % {ns}u;");
        let guard = if (t + 1) * wg <= tot {
            "true".to_string()
        } else {
            format!("b < {tot}u")
        };
        let _ = writeln!(o, "        if ({guard}) {{");
    };
    for t in 0..per {
        index(&mut o, t);
        let _ = writeln!(
            o,
            "            let base = line * {n}u + bb;\n            let a0 = buf[base];"
        );
        if ns > 1 {
            let _ = writeln!(o, "            let w1 = twid({off}u + j * {step}u, s);");
            for q in 2..r {
                let _ = writeln!(o, "            let w{q} = cmul(w{}, w1);", q - 1);
            }
        }
        for q in 1..r {
            if ns == 1 {
                let _ = writeln!(o, "            let a{q} = buf[base + {}u];", q * m);
            } else {
                let _ = writeln!(
                    o,
                    "            let a{q} = cmul(buf[base + {}u], w{q});",
                    q * m
                );
            }
        }
        let mut body = butterfly(r).to_string();
        for q in (1..r).rev() {
            body = body.replace(&format!("v[o + {q}u]"), &format!("v{t}_{q}"));
        }
        o += &body.replace("v[o]", &format!("v{t}_0"));
        o += "\n        }\n    }\n";
    }
    o += "    workgroupBarrier();\n";
    for t in 0..per {
        index(&mut o, t);
        let _ = writeln!(o, "            let d = line * {n}u + (bb - j) * {r}u + j;");
        for q in 0..r {
            let _ = writeln!(o, "            buf[d + {}u] = v{t}_{q};", q * ns);
        }
        o += "        }\n    }\n";
    }
    o += "    workgroupBarrier();\n}\n";
    o
}

/// `<prefix>_f(lid)` (forward) and `<prefix>_i(lid)` (inverse, unscaled):
/// the stages of an `n`-point FFT (`plan`) over `cnt` lines back to back
/// in `buf`, twiddle table at `off`, `wg` threads.
fn stages_source(
    prefix: &str,
    n: usize,
    cnt: usize,
    off: usize,
    plan: &[u32],
    wg: usize,
) -> String {
    let mut out = String::new();
    for (dir, s) in [("f", -1.0f32), ("i", 1.0)] {
        let mut calls = String::new();
        let mut ns = 1usize;
        for (i, &r) in plan.iter().enumerate() {
            let fname = format!("{prefix}_{dir}{i}");
            out += &stage_source(&fname, n, cnt, off, r as usize, ns, s, wg);
            calls += &format!("    {fname}(lid);\n");
            ns *= r as usize;
        }
        out += &format!("fn {prefix}_{dir}(lid: u32) {{\n{calls}}}\n");
    }
    out
}

/// `fft_<name>_f(lid)` (forward) and `fft_<name>_i(lid)` (inverse,
/// unscaled) for one axis: `cnt` lines of `ax.n` values in `buf`, line
/// stride `ax.m`, the axis' table at `off`, `wg` threads. Exact size: the
/// stages themselves. Bluestein: x_j b_j (b_j = exp(-i pi j^2 / n), zero
/// padded to m) convolved with conj(b) through the m-point FFT (the
/// kernel's spectrum, scaled by 1 / m, is in the table), times b_k; the
/// inverse conjugates its input and output.
fn fft_source(name: &str, ax: &Axis, cnt: usize, off: usize, wg: usize) -> String {
    if !ax.blue {
        return stages_source(&format!("fft_{name}"), ax.n, cnt, off, &ax.plan, wg);
    }
    let (n, m) = (ax.n, ax.m);
    let (chirp, kern) = (off + m, off + m + n);
    let inner = format!("blu_{name}");
    let mut out = stages_source(&inner, m, cnt, off, &ax.plan, wg);
    out += &format!(
        "fn {inner}(lid: u32, cj: f32) {{
    for (var i = lid; i < {tot}u; i += {wg}u) {{
        let j = i % {m}u;
        var z = vec2<f32>(0.0);
        if (j < {n}u) {{
            let x = buf[i];
            z = cmul(vec2<f32>(x.x, cj * x.y), tw[{chirp}u + j]);
        }}
        buf[i] = z;
    }}
    workgroupBarrier();
    {inner}_f(lid);
    for (var i = lid; i < {tot}u; i += {wg}u) {{
        buf[i] = cmul(buf[i], tw[{kern}u + i % {m}u]);
    }}
    workgroupBarrier();
    {inner}_i(lid);
    for (var i = lid; i < {tot}u; i += {wg}u) {{
        let j = i % {m}u;
        if (j < {n}u) {{
            let z = cmul(buf[i], tw[{chirp}u + j]);
            buf[i] = vec2<f32>(z.x, cj * z.y);
        }}
    }}
    workgroupBarrier();
}}
fn fft_{name}_f(lid: u32) {{ {inner}(lid, 1.0); }}
fn fft_{name}_i(lid: u32) {{ {inner}(lid, -1.0); }}
",
        tot = cnt * m
    );
    out
}

/// Prep: the planes from the layer (S starts at I).
const PREP: &str = r#"
@group(0) @binding(0) var<storage, read> px: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(7) var<storage, read_write> srcw: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= W) { return; }
    let i = g.y * W + g.x;
    let p = px[i];
    let a = alpha_of(p);
    for (var l = 0u; l < D.lanes; l++) {
        let k = D.kind[l / 4u][l % 4u];
        var v = a;
        if (k < 3u) { v = value_of(p[k]) * a; }
        srcw[l * NPIX + i] = v;
        st[l * NPIX + i] = v;
    }
}
"#;

/// The two (lane, row) a row workgroup takes as one complex row: the
/// same row of active lanes 2p and 2p + 1, or for the last active lane
/// when their count is odd, two of its rows (2j, 2j + 1).
const ROWS_JOB: &str = r#"
struct Job { a: u32, b: u32, ya: u32, yb: u32, has_b: bool };
fn job_of(w: u32) -> Job {
    let full = It.nact / 2u;
    if (w < full * H) {
        let p = w / H;
        let y = w - p * H;
        return Job(lane_at(2u * p), lane_at(2u * p + 1u), y, y, true);
    }
    let j = w - full * H;
    let l = lane_at(It.nact - 1u);
    let yb = 2u * j + 1u;
    return Job(l, l, 2u * j, min(yb, H - 1u), yb < H);
}
fn row_up(y: u32) -> u32 { return select(y - 1u, H - 1u, y == 0u) * W; }
fn row_down(y: u32) -> u32 { return select(y + 1u, 0u, y + 1u == H) * W; }
"#;

/// Rows, forward: right-hand side of two rows + row FFT + split.
const ROWS_FWD: &str = r#"
@group(0) @binding(7) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> st: array<f32>;
@group(0) @binding(2) var<storage, read_write> spec: array<vec2<f32>>;

// forward differences at (x, y), at its left and at its up neighbour
struct G { c: vec2<f32>, l: vec2<f32>, u: vec2<f32> };
fn grads(lb: u32, x: u32, xm: u32, xp: u32, r: u32, rm: u32, rp: u32) -> G {
    let c = st[lb + r + x];
    let gc = vec2<f32>(st[lb + r + xp] - c, st[lb + rp + x] - c);
    let left = st[lb + r + xm];
    let gl = vec2<f32>(c - left, st[lb + rp + xm] - left);
    let up = st[lb + rm + x];
    let gu = vec2<f32>(st[lb + rm + xp] - up, c - up);
    return G(gc, gl, gu);
}
fn mag(g: G) -> vec3<f32> { return vec3<f32>(dot(g.c, g.c), dot(g.l, g.l), dot(g.u, g.u)); }
// D^T of the kept differences: (h(x-1) - h(x)) + (v(y-1) - v(y))
fn adj(g: G, keep: vec3<bool>) -> f32 {
    let c = select(vec2<f32>(0.0), g.c, keep.x);
    let lx = select(0.0, g.l.x, keep.y);
    let uy = select(0.0, g.u.y, keep.z);
    return (lx - c.x) + (uy - c.y);
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let jb = job_of(wid.x);
    let a = jb.a;
    let b = jb.b;
    let has_b = jb.has_b;
    if (!active_of(a) && !(has_b && active_of(b))) { return; }
    let ra = jb.ya * W;
    let rma = row_up(jb.ya);
    let rpa = row_down(jb.ya);
    let rb = jb.yb * W;
    let rmb = row_up(jb.yb);
    let rpb = row_down(jb.yb);
    let la = a * NPIX;
    let lb = b * NPIX;
    let ba = beta_of(a);
    let bb = beta_of(b);
    let ta = vec3<f32>(thr_of(a));
    let tb = vec3<f32>(thr_of(b));
    for (var x = lid; x < W; x += WG) {
        let xm = select(x - 1u, W - 1u, x == 0u);
        let xp = select(x + 1u, 0u, x + 1u == W);
        let ga = grads(la, x, xm, xp, ra, rma, rpa);
        let ma = mag(ga);
        var va: f32;
        var vb = 0.0;
        if (has_b) {
            let gb = grads(lb, x, xm, xp, rb, rmb, rpb);
            let mb = mag(gb);
            var ka: vec3<bool>;
            var kb: vec3<bool>;
            if (D.pair_shared != 0u) {
                ka = (ma + mb) >= ta;
                kb = ka;
            } else {
                ka = ma >= ta;
                kb = mb >= tb;
            }
            va = src[la + ra + x] + ba * adj(ga, ka);
            vb = src[lb + rb + x] + bb * adj(gb, kb);
        } else {
            va = src[la + ra + x] + ba * adj(ga, ma >= ta);
        }
        buf[x] = vec2<f32>(va, vb);
    }
    workgroupBarrier();
    fft_row_f(lid);
    for (var k = lid; k < WC; k += WG) {
        let z = buf[k];
        let zm = buf[select(W - k, 0u, k == 0u)];
        let zc = vec2<f32>(zm.x, -zm.y);
        spec[(a * H + jb.ya) * WS + k] = 0.5 * (z + zc);
        if (has_b) {
            let d = z - zc;
            spec[(b * H + jb.yb) * WS + k] = vec2<f32>(0.5 * d.y, -0.5 * d.x);
        }
    }
}
"#;

/// Columns (C adjacent per workgroup): forward FFT, the solve's divide,
/// inverse FFT.
const COLS: &str = r#"
@group(0) @binding(2) var<storage, read_write> spec: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> eig: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let k0 = wid.x * C;
    let l = lane_at(wid.y);
    let base = l * H * WS + k0;
    for (var i = lid; i < C * H; i += WG) {
        let c = i % C;
        let y = i / C;
        var z = vec2<f32>(0.0);
        if (k0 + c < WC) { z = spec[base + y * WS + c]; }
        buf[c * HS + y] = z;
    }
    workgroupBarrier();
    fft_col_f(lid);
    let beta = beta_of(l);
    for (var i = lid; i < C * H; i += WG) {
        let c = i / H;
        let y = i - c * H;
        let k = min(k0 + c, WC - 1u);
        let at = c * HS + y;
        buf[at] = buf[at] * (D.inv_wh / (1.0 + beta * (eig[k] + eig[WC + y])));
    }
    workgroupBarrier();
    fft_col_i(lid);
    for (var i = lid; i < C * H; i += WG) {
        let c = i % C;
        let y = i / C;
        if (k0 + c < WC) { spec[base + y * WS + c] = buf[c * HS + y]; }
    }
}
"#;

/// Rows, inverse: Hermitian extension of two rows, row FFT, planes.
const ROWS_INV: &str = r#"
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> spec: array<vec2<f32>>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let jb = job_of(wid.x);
    let a = jb.a;
    let b = jb.b;
    let has_b = jb.has_b;
    let act_a = active_of(a);
    let act_b = has_b && active_of(b);
    if (!act_a && !act_b) { return; }
    let ra = (a * H + jb.ya) * WS;
    let rb = (b * H + jb.yb) * WS;
    for (var k = lid; k < W; k += WG) {
        var p: vec2<f32>;
        var q = vec2<f32>(0.0);
        if (k < WC) {
            p = spec[ra + k];
            if (has_b) { q = spec[rb + k]; }
        } else {
            let pa = spec[ra + W - k];
            p = vec2<f32>(pa.x, -pa.y);
            if (has_b) {
                let qb = spec[rb + W - k];
                q = vec2<f32>(qb.x, -qb.y);
            }
        }
        buf[k] = vec2<f32>(p.x - q.y, p.y + q.x);
    }
    workgroupBarrier();
    fft_row_i(lid);
    for (var x = lid; x < W; x += WG) {
        let z = buf[x];
        if (act_a) { st[a * NPIX + jb.ya * W + x] = z.x; }
        if (act_b) { st[b * NPIX + jb.yb * W + x] = z.y; }
    }
}
"#;

/// Compose: straight value = smoothed premultiplied / smoothed alpha;
/// alpha kept from the input; the requested region only.
const COMPOSE: &str = r#"
@group(0) @binding(0) var<storage, read> px: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> st: array<f32>;
@group(0) @binding(8) var<storage, read_write> outp: array<vec4<f32>>;

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= D.rw) { return; }
    let i = (D.ry + g.y) * W + D.rx + g.x;
    let p = px[i];
    let a = alpha_of(p);
    var q = vec4<f32>(0.0, 0.0, 0.0, fz(p.w));
    for (var c = 0u; c < 3u; c++) {
        let l = D.chan_lane[c];
        if (l == NONE) {
            q[c] = fz(p[c]);
        } else if (a > EPS) {
            let al = D.chan_alpha[c];
            var sa = 1.0;
            if (al != NONE) { sa = st[al * NPIX + i]; }
            if (sa > EPS) {
                q[c] = fz(st[l * NPIX + i] / sa);
            } else {
                // alpha smoothed away under a visible pixel: keep its value
                q[c] = value_of(p[c]);
            }
        }
    }
    outp[g.y * D.rw + g.x] = q;
}
"#;

/// The shaders of one layer size.
struct Shaders {
    prep: &'static str,
    rows_fwd: &'static str,
    cols: &'static str,
    rows_inv: &'static str,
    compose: &'static str,
}

/// The shaders for a `w` x `h` layer with `c` columns per column
/// workgroup and `wr` / `wcol` threads per row / column workgroup,
/// generated once per shape and kept for the process (the pipeline
/// cache is keyed by the source's address), or `None` once
/// [`MAX_SHAPES`] other shapes are cached.
fn shaders(w: usize, h: usize, c: usize, wr: usize, wcol: usize) -> Option<&'static Shaders> {
    type Cache = HashMap<(usize, usize, usize, usize, usize), &'static Shaders>;
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let key = (w, h, c, wr, wcol);
    if !cache.contains_key(&key) && cache.len() >= MAX_SHAPES {
        return None;
    }
    Some(*cache.entry(key).or_insert_with(|| {
        let (ra, ca) = (Axis::new(w), Axis::new(h));
        let consts = format!(
            "const W: u32 = {w}u;\nconst H: u32 = {h}u;\nconst WC: u32 = {}u;\nconst WS: u32 = {}u;\nconst C: u32 = {c}u;\nconst EPS: f32 = {:e};\nconst MAXV: f32 = {:e};\n",
            w / 2 + 1,
            spec_stride(w),
            TRANSPARENT_EPSILON,
            MAX_VALUE
        );
        let head = format!("{consts}{HEAD}");
        let rows = format!(
            "const WG: u32 = {wr}u;\nconst MAXN: u32 = {}u;\n{ITER}{FFT_COMMON}{ROWS_JOB}{}",
            ra.m,
            fft_source("row", &ra, 1, 0, wr)
        );
        let cols = format!(
            "const WG: u32 = {wcol}u;\nconst MAXN: u32 = {}u;\nconst HS: u32 = {}u;\n{ITER}{FFT_COMMON}{}",
            c * ca.m,
            ca.m,
            fft_source("col", &ca, c, ra.table_len(), wcol)
        );
        let flat = format!("const WG: u32 = {WG}u;\n");
        let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        Box::leak(Box::new(Shaders {
            prep: leak(format!("{head}{flat}{PREP}")),
            rows_fwd: leak(format!("{head}{rows}{ROWS_FWD}")),
            cols: leak(format!("{head}{cols}{COLS}")),
            rows_inv: leak(format!("{head}{rows}{ROWS_INV}")),
            compose: leak(format!("{head}{flat}{COMPOSE}")),
        }))
    }))
}

/// Every shader of a few sizes (for offline validation).
#[allow(dead_code)]
pub(crate) fn shader_sources() -> Vec<&'static str> {
    [
        (1920, 1080, 2, 512),
        (3840, 2160, 1, 256),
        (4096, 15, 4, 256),
        (6, 1, 1, 256),
        (5, 3, 1, 512),
        (12, 9, 2, 512),
        (1366, 768, 2, 512),
        (1919, 1079, 1, 256),
        (7, 11, 2, 512),
    ]
    .iter()
    .flat_map(|&(w, h, c, wcol)| {
        // rows as `try_render` picks them on a device with 512 threads
        let wr = if Axis::new(w).blue {
            WIDE_COLS as usize
        } else {
            WG
        };
        let s = shaders(w, h, c, wr, wcol).expect("a few shapes fit the cache");
        [s.prep, s.rows_fwd, s.cols, s.rows_inv, s.compose]
    })
    .collect()
}

/// Radices (8 first, then 4 or 2, 3, 5) whose product is `n`; `None` when `n`
/// has another prime factor.
fn plan(n: usize) -> Option<Vec<u32>> {
    let mut rest = n;
    let mut twos = 0;
    while rest.is_multiple_of(2) && rest > 1 {
        rest /= 2;
        twos += 1;
    }
    let mut r = vec![8u32; twos / 3];
    match twos % 3 {
        1 => r.push(2),
        2 => r.push(4),
        _ => {}
    }
    for p in [3usize, 5] {
        while rest.is_multiple_of(p) {
            rest /= p;
            r.push(p as u32);
        }
    }
    (rest == 1).then_some(r)
}

/// One axis' FFT: exact size when `n` is {2, 3, 5}-smooth, else Bluestein
/// through an `m`-point FFT (the smallest smooth m >= 2n - 1).
struct Axis {
    n: usize,
    m: usize,
    /// radices of the m-point FFT
    plan: Vec<u32>,
    blue: bool,
}

impl Axis {
    fn new(n: usize) -> Self {
        if let Some(plan) = plan(n) {
            return Axis {
                n,
                m: n,
                plan,
                blue: false,
            };
        }
        let (m, plan) = (2 * n - 1..)
            .find_map(|m| plan(m).map(|p| (m, p)))
            .expect("smooth sizes are unbounded");
        Axis {
            n,
            m,
            plan,
            blue: true,
        }
    }

    /// Whether the generated FFT reads the table (from its second stage).
    fn uses_table(&self) -> bool {
        self.blue || self.plan.len() > 1
    }

    /// Entries of the axis' table: twiddles of m, then for Bluestein the
    /// chirp (n) and the kernel's spectrum (m).
    fn table_len(&self) -> usize {
        if self.blue {
            2 * self.m + self.n
        } else {
            self.m
        }
    }

    fn table(&self) -> Vec<[f32; 2]> {
        let mut t: Vec<[f32; 2]> = twiddles(self.m).collect();
        if self.blue {
            let (n, m) = (self.n, self.m);
            // b_j = exp(-i pi j^2 / n), the exponent reduced mod 2n exactly
            let chirp: Vec<[f64; 2]> = (0..n)
                .map(|j| {
                    let e = (j as u64 * j as u64 % (2 * n as u64)) as f64;
                    let (s, c) = ae_detmath::sin_cos_precise(std::f64::consts::PI * e / n as f64);
                    [c, -s]
                })
                .collect();
            // kernel conj(b) at d and m - d, its spectrum over m
            let mut k = vec![[0.0f64; 2]; m];
            for (d, b) in chirp.iter().enumerate() {
                k[d] = [b[0], -b[1]];
                if d > 0 {
                    k[m - d] = [b[0], -b[1]];
                }
            }
            let spec = fft64(&k);
            t.extend(chirp.iter().map(|b| [b[0] as f32, b[1] as f32]));
            t.extend(
                spec.iter()
                    .map(|z| [(z[0] / m as f64) as f32, (z[1] / m as f64) as f32]),
            );
        }
        t
    }
}

/// Forward DFT in f64 of a {2, 3, 5}-smooth length (recursive
/// decimation in time), for the Bluestein kernels.
fn fft64(x: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = x.len();
    if n <= 1 {
        return x.to_vec();
    }
    let p = [2, 3, 5]
        .into_iter()
        .find(|&p| n.is_multiple_of(p))
        .unwrap_or(n);
    let m = n / p;
    let subs: Vec<Vec<[f64; 2]>> = (0..p)
        .map(|r| fft64(&x.iter().skip(r).step_by(p).copied().collect::<Vec<_>>()))
        .collect();
    (0..n)
        .map(|k| {
            let mut acc = [0.0f64; 2];
            for (r, sub) in subs.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * ((r * k) % n) as f64 / n as f64;
                let (s, c) = ae_detmath::sin_cos_precise(a);
                let v = sub[k % m];
                acc[0] += v[0] * c - v[1] * s;
                acc[1] += v[0] * s + v[1] * c;
            }
            acc
        })
        .collect()
}

/// Row stride of the half spectrum (w / 2 + 1 bins) in the spectrum
/// buffer, padded to 4 bins so a column workgroup's 4 adjacent bins of a
/// row are one aligned 32-byte sector.
fn spec_stride(w: usize) -> usize {
    (w / 2 + 1).next_multiple_of(4)
}

/// `exp(-2 pi i k / n)` for k in `0..n`.
fn twiddles(n: usize) -> impl Iterator<Item = [f32; 2]> {
    (0..n).map(move |k| {
        let (s, c) = ae_detmath::sin_cos_precise(2.0 * std::f64::consts::PI * k as f64 / n as f64);
        [c as f32, -s as f32]
    })
}

/// `2 - 2 cos(2 pi k / n)` for k in `0..len` (the CPU solver's table).
fn eigenvalues(n: usize, len: usize) -> impl Iterator<Item = f32> {
    (0..len).map(move |k| {
        let (_, c) = ae_detmath::sin_cos_precise(2.0 * std::f64::consts::PI * k as f64 / n as f64);
        (2.0 - 2.0 * c) as f32
    })
}

/// True when every alpha is exactly 1 (the solver's opaque case).
fn all_opaque(pixels: &[[f32; 4]]) -> bool {
    let workers = workers_for(pixels.len(), DEFAULT_MIN_ELEMENTS, 32).max(1);
    let chunk = pixels.len().div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = pixels
            .chunks(chunk)
            .map(|c| scope.spawn(move || c.iter().all(|p| p[3] == 1.0)))
            .collect();
        // Every thread is joined, also after the first `false`.
        ae_plugin_kit::scoped::join_all(handles)
            .into_iter()
            .all(|opaque| opaque)
    })
}

/// The solver's planes ("lanes"): per smoothed channel its premultiplied
/// plane and, unless the layer is opaque, its alpha right after it (they
/// share edges and the channel's schedule).
struct Lanes {
    /// Channel of each lane, 3 for an alpha lane.
    kind: Vec<u32>,
    chan_lane: [u32; 4],
    chan_alpha: [u32; 4],
    lambdas: Vec<f64>,
    /// Iterations of each lane.
    counts: Vec<usize>,
}

impl Lanes {
    fn new(s: &Settings, opaque: bool) -> Self {
        let mut l = Lanes {
            kind: Vec::new(),
            chan_lane: [NONE; 4],
            chan_alpha: [NONE; 4],
            lambdas: Vec::new(),
            counts: Vec::new(),
        };
        let schedule = Schedule::default();
        for c in 0..3 {
            let lambda = s.lambda(c);
            if lambda == 0.0 {
                continue;
            }
            l.chan_lane[c] = l.kind.len() as u32;
            l.kind.push(c as u32);
            if !opaque {
                l.chan_alpha[c] = l.kind.len() as u32;
                l.kind.push(3);
            }
            let per = if opaque { 1 } else { 2 };
            l.lambdas.extend(std::iter::repeat_n(lambda, per));
            l.counts
                .extend(std::iter::repeat_n(schedule.iterations(lambda), per));
        }
        l
    }
}

/// The plug-in's render: the GPU when it can, else `effect.rs`.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    try_render(settings, input, region, ae_gpu::DEFAULT_MIN_PIXELS)
        .unwrap_or_else(|| effect::render_region(settings, input, region))
}

/// The GPU render, `None` when it does not apply (size, factors, no
/// device, failure) and the CPU must take over.
pub(crate) fn try_render(
    settings: Settings,
    input: &Image,
    region: Region,
    min_pixels: usize,
) -> Option<Image> {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let region = region.clipped(w, h);
    if region.is_empty() || (0..3).all(|c| s.lambda(c) == 0.0) {
        return None;
    }
    if w > MAX_SIDE || h > MAX_SIDE || w * h <= min_pixels {
        return None;
    }
    let pixels = ae_gpu::run(w * h, min_pixels, |gpu| {
        if (w * h * 16) as u64 > gpu.max_binding() {
            return None;
        }
        // the upload (bound by the copy into mapped memory) and the
        // opacity scan run side by side; only the lanes need the scan
        let (opaque, px) = std::thread::scope(|scope| {
            let scan = scope.spawn(|| all_opaque(&input.pixels));
            let px = gpu.reuse_upload("l0.px", &input.pixels);
            (scan.join().unwrap_or(false), px)
        });
        let (enc, out) = record(settings, gpu, &px, w, h, region, opaque)?;
        gpu.finish_and_read_reusing::<[f32; 4]>("l0.read", enc, &out, region.width * region.height)
    })?;
    Some(Image::new(region.width, region.height, pixels))
}

/// Records the solve of the straight layer in `px` and the compose of
/// `region` (see [`ae_gpu::Recorded`]). `opaque`: every alpha is 1.
pub fn record(
    settings: Settings,
    gpu: &mut ae_gpu::Gpu,
    px: &wgpu::Buffer,
    w: usize,
    h: usize,
    region: Region,
    opaque: bool,
) -> ae_gpu::Recorded {
    let s = settings.sanitized();
    if w > MAX_SIDE || h > MAX_SIDE || (0..3).all(|c| s.lambda(c) == 0.0) {
        return None;
    }
    let (ra, ca) = (Axis::new(w), Axis::new(h));
    // a one-stage side (8 or less) never reads the table, so the pipeline
    // layout drops it and the bind groups would not match; such layers
    // are far below the GPU minimum anyway
    if !ra.uses_table() || !ca.uses_table() {
        return None;
    }

    let limits = gpu.device.limits();
    let shared = limits.max_compute_workgroup_storage_size as usize;
    if ra.m * 8 > shared {
        return None;
    }
    // column workgroups: 2 adjacent columns on 512 threads where the
    // device allows (measured best on 1080p: 4 columns lose more to
    // occupancy than they gain in coalescing), else 1 on 256. A
    // Bluestein axis (twice the workgroup memory) does better with one
    // column, and its rows with the wider workgroup (measured).
    let big = limits.max_compute_invocations_per_workgroup >= WIDE_COLS
        && limits.max_compute_workgroup_size_x >= WIDE_COLS;
    let wide = big && !ca.blue && 2 * ca.m * 8 <= shared;
    let (cols, wcol) = if wide {
        (2, WIDE_COLS as usize)
    } else {
        (1, WG)
    };
    let wr = if big && ra.blue {
        WIDE_COLS as usize
    } else {
        WG
    };
    if cols * ca.m * 8 > shared {
        return None;
    }
    let wc = w / 2 + 1;
    let n = w * h;
    // the largest lane count (alpha lanes for every channel)
    if [
        n * 16,
        6 * n * 4,
        6 * spec_stride(w) * h * 8,
        region.width * region.height * 16,
    ]
    .iter()
    .any(|&b| b as u64 > gpu.max_binding())
    {
        return None;
    }
    let sh = shaders(w, h, cols, wr, wcol)?;

    let lanes = Lanes::new(&s, opaque);
    let Lanes {
        kind: lane_kind,
        chan_lane,
        chan_alpha,
        lambdas,
        counts,
    } = lanes;
    let lanes = lane_kind.len();
    let iterations = counts.iter().copied().max().unwrap_or(0);
    let schedule = Schedule::default();
    let sizes = [
        n * 16,
        lanes * n * 4,
        lanes * spec_stride(w) * h * 8,
        region.width * region.height * 16,
    ];
    if sizes.iter().any(|&b| b as u64 > gpu.max_binding()) {
        return None;
    }

    // per-lane beta schedule (the CPU's f64 arithmetic)
    let align = limits.min_uniform_buffer_offset_alignment.max(16) as usize;
    let stride = std::mem::size_of::<Iter>().next_multiple_of(align);
    let mut iter_bytes = vec![0u8; stride * iterations.max(1)];
    let mut active = Vec::with_capacity(iterations);
    let mut beta: Vec<f64> = lambdas.iter().map(|&l| 2.0 * l).collect();
    for t in 0..iterations {
        let mut it = Iter::zeroed();
        for l in 0..lanes {
            if t < counts[l] {
                it.beta[l] = beta[l] as f32;
                it.thr[l] = (lambdas[l] / beta[l]) as f32;
                it.on[l] = 1;
                it.act[it.nact as usize] = l as u32;
                it.nact += 1;
                beta[l] *= schedule.kappa;
            }
        }
        iter_bytes[t * stride..t * stride + std::mem::size_of::<Iter>()]
            .copy_from_slice(bytemuck::bytes_of(&it));
        active.push(it.nact as usize);
    }

    let mut dims = Dims::zeroed();
    dims.lanes = lanes as u32;
    dims.pair_shared = u32::from(!opaque);
    dims.rx = region.x as u32;
    dims.ry = region.y as u32;
    dims.rw = region.width as u32;
    dims.rh = region.height as u32;
    dims.inv_wh = (1.0 / (w as f64 * h as f64)) as f32;
    dims.kind[..lanes].copy_from_slice(&lane_kind);
    dims.chan_lane = chan_lane;
    dims.chan_alpha = chan_alpha;

    let tw: Vec<[f32; 2]> = [ra.table(), ca.table()].concat();
    let eig: Vec<f32> = eigenvalues(w, wc).chain(eigenvalues(h, h)).collect();

    let state = gpu.reuse("l0.state", sizes[1] as u64);
    let src = gpu.reuse("l0.src", sizes[1] as u64);
    let spec = gpu.reuse("l0.spec", sizes[2] as u64);
    let out = gpu.reuse("l0.out", sizes[3] as u64);
    let tw_buf = gpu.upload(&tw);
    let eig_buf = gpu.upload(&eig);
    let dims_buf = gpu.uniform(&dims);
    let iter_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: iter_bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&iter_buf, 0, &iter_bytes);

    let p_prep = gpu.pipeline(sh.prep);
    let p_fwd = gpu.pipeline(sh.rows_fwd);
    let p_cols = gpu.pipeline(sh.cols);
    let p_inv = gpu.pipeline(sh.rows_inv);
    let p_compose = gpu.pipeline(sh.compose);
    // `t`: the iteration's uniforms; the inverse rows read no `D`
    let bind = |p: &wgpu::ComputePipeline,
                t: Option<usize>,
                dims: bool,
                entries: &[(u32, &wgpu::Buffer)]| {
        let mut e: Vec<wgpu::BindGroupEntry> = entries
            .iter()
            .map(|&(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        if dims {
            e.push(wgpu::BindGroupEntry {
                binding: 4,
                resource: dims_buf.as_entire_binding(),
            });
        }
        if let Some(t) = t {
            e.push(wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &iter_buf,
                    offset: (t * stride) as u64,
                    size: NonZeroU64::new(std::mem::size_of::<Iter>() as u64),
                }),
            });
        }
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &e,
        })
    };

    let g_prep = bind(&p_prep, None, true, &[(0, px), (1, &state), (7, &src)]);
    let g_compose = bind(&p_compose, None, true, &[(0, px), (1, &state), (8, &out)]);
    let groups: Vec<[wgpu::BindGroup; 3]> = (0..iterations)
        .map(|t| {
            [
                bind(
                    &p_fwd,
                    Some(t),
                    true,
                    &[(7, &src), (1, &state), (2, &spec), (3, &tw_buf)],
                ),
                bind(
                    &p_cols,
                    Some(t),
                    true,
                    &[(2, &spec), (3, &tw_buf), (6, &eig_buf)],
                ),
                bind(
                    &p_inv,
                    Some(t),
                    false,
                    &[(1, &state), (2, &spec), (3, &tw_buf)],
                ),
            ]
        })
        .collect();

    // row workgroups: active lane pairs, then the odd one's row pairs
    let row_groups = |n: usize| ((n / 2) * h + (n % 2) * h.div_ceil(2)) as u32;
    let mut enc = gpu.encoder();
    {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        cp.set_pipeline(&p_prep);
        cp.set_bind_group(0, &g_prep, &[]);
        cp.dispatch_workgroups(w.div_ceil(WG) as u32, h as u32, 1);
        for (g, &n) in groups.iter().zip(&active) {
            cp.set_pipeline(&p_fwd);
            cp.set_bind_group(0, &g[0], &[]);
            cp.dispatch_workgroups(row_groups(n), 1, 1);
            cp.set_pipeline(&p_cols);
            cp.set_bind_group(0, &g[1], &[]);
            cp.dispatch_workgroups(wc.div_ceil(cols) as u32, n as u32, 1);
            cp.set_pipeline(&p_inv);
            cp.set_bind_group(0, &g[2], &[]);
            cp.dispatch_workgroups(row_groups(n), 1, 1);
        }
        cp.set_pipeline(&p_compose);
        cp.set_bind_group(0, &g_compose, &[]);
        cp.dispatch_workgroups(region.width.div_ceil(WG) as u32, region.height as u32, 1);
    }
    Some((enc, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_cover_the_common_sizes() {
        assert_eq!(plan(1920), Some(vec![8, 8, 2, 3, 5]));
        assert_eq!(plan(1080), Some(vec![8, 3, 3, 3, 5]));
        assert_eq!(plan(16), Some(vec![8, 2]));
        assert_eq!(plan(32), Some(vec![8, 4]));
        assert_eq!(plan(1), Some(vec![]));
        assert!(plan(3840).is_some() && plan(2160).is_some() && plan(4096).is_some());
        assert_eq!(plan(7 * 64), None);
        assert_eq!(plan(1013), None);
    }

    #[test]
    fn bluestein_sizes() {
        let a = Axis::new(1366);
        assert!(a.blue && a.m >= 2731 && plan(a.m).is_some());
        assert_eq!(a.table().len(), a.table_len());
        assert!(!Axis::new(1920).blue);
    }

    #[test]
    fn fft64_matches_the_dft() {
        let n = 30;
        let x: Vec<[f64; 2]> = (0..n)
            .map(|i| [(i as f64).sin(), (i as f64 * 0.3).cos()])
            .collect();
        let y = fft64(&x);
        for (k, yk) in y.iter().enumerate() {
            let mut acc = [0.0; 2];
            for (j, xj) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
                acc[0] += xj[0] * a.cos() - xj[1] * a.sin();
                acc[1] += xj[0] * a.sin() + xj[1] * a.cos();
            }
            assert!((acc[0] - yk[0]).abs() < 1e-9 && (acc[1] - yk[1]).abs() < 1e-9);
        }
    }
}
