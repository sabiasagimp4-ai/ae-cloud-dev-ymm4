//! GPU path (wgpu / Vulkan through `ae_gpu`) for the common case: a
//! wide image whose matrices `ae_svd` decomposes reduced
//! (`Svd::new_reduced` with the short side above `MAX_SIDE`).
//!
//! The decomposition itself stays on the CPU in f64, exactly as in
//! [`effect`]: the same matrices, centering, eigen solve, rank choice
//! and right singular vectors v_j. Only the full-resolution work moves
//! to the GPU: the projection coefficients A v_j of every row, the
//! reconstruction Σ_j (A v_j) v_jᵀ and the per-pixel output. The pixels
//! upload while the CPU decomposes.
//!
//! The GPU arithmetic is double-f32 (a value is an unevaluated f32
//! pair hi + lo, ~48 significant bits): Result divides the
//! reconstruction by alpha, so a plain-f32 error of a few 1e-6 would be
//! amplified past tolerance by the tiny alphas of 16/32 bpc edges, and
//! Decompose compares the reconstructed alpha with
//! `TRANSPARENT_EPSILON`.
//!
//! Falls back to the CPU for Spectrum, tall images (decomposed
//! transposed), images whose short side is at most `MAX_SIDE` (not
//! reduced), small frames and buffers over the device's binding limit.

use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::Image;
use ae_svd::{box_reduce, reduce_factor, ReducedBasis};

use crate::effect::{
    self, input_range, matrix_layout, source_value, target, AlphaMode, Channels, Settings, Source,
    Target, View, LUMA, MAX_SIDE,
};

/// Shared declarations: double-f32 arithmetic, the input pixels, the
/// right singular vectors, the column means and the matrix layout.
const COMMON: &str = r#"
struct Mi {
    cols: u32, k: u32, v_off: u32, m_off: u32,
    c_off: u32, full: u32, blocks: u32, pad: u32,
    codes: vec4<u32>,
};
struct U {
    w: u32, h: u32, nmats: u32, view: u32,
    luma_mode: u32, decompose: u32, mix: f32, eps: f32,
    one: f32, pad1: f32, pad2: f32, pad3: f32,
    lo: vec4<f32>, hi: vec4<f32>,
    luma_hi: vec4<f32>, luma_lo: vec4<f32>,
    map_mat: vec4<u32>, map_blk: vec4<u32>,
    mats: array<Mi, 4>,
};
@group(0) @binding(0) var<storage, read> px: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> vv: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> means: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> u: U;

fn fz(v: f32) -> f32 {
    if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; }
    return v;
}
// Double-f32: x = hi + lo with |lo| <= ulp(hi) / 2. The sums are
// intermediates go through `op` (a multiply by `u.one`, 1.0 but opaque
// to the compiler): the driver otherwise simplifies (a + b) - a to b
// and the error terms to 0.
fn op(x: f32) -> f32 { return x * u.one; }
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = op(a + b);
    return vec2<f32>(s, b - op(s - a));
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = op(a + b);
    let bb = op(s - a);
    return vec2<f32>(s, op(a - op(s - bb)) + op(b - bb));
}
fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    return vec2<f32>(p, fma(a, b, -p));
}
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let u1 = quick_two_sum(s.x, s.y + t.x);
    return quick_two_sum(u1.x, u1.y + t.y);
}
fn df_neg(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(-a.x, -a.y); }
fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return df_add(a, df_neg(b)); }
fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, b.x);
    return quick_two_sum(p.x, p.y + (a.x * b.y + a.y * b.x));
}
fn df(v: f32) -> vec2<f32> { return vec2<f32>(v, 0.0); }

// Sanitized straight alpha.
fn alpha_of(p: vec4<f32>) -> f32 { return clamp(fz(p.w), 0.0, 1.0); }
fn chan(p: vec4<f32>, c: u32) -> f32 {
    switch c {
        case 0u: { return fz(p.x); }
        case 1u: { return fz(p.y); }
        default: { return fz(p.z); }
    }
}
// Matrix entry of source `code` (0..2 premultiplied channel, 3 alpha,
// 4 premultiplied luma) for pixel `p`; exact products, as the CPU's
// f64 ones.
fn source_value(p: vec4<f32>, code: u32) -> vec2<f32> {
    let a = alpha_of(p);
    if (code == 3u) { return df(a); }
    if (code < 3u) { return two_prod(chan(p, code), a); }
    var l = df_mul(vec2<f32>(u.luma_hi.x, u.luma_lo.x), two_prod(chan(p, 0u), a));
    l = df_add(l, df_mul(vec2<f32>(u.luma_hi.y, u.luma_lo.y), two_prod(chan(p, 1u), a)));
    l = df_add(l, df_mul(vec2<f32>(u.luma_hi.z, u.luma_lo.z), two_prod(chan(p, 2u), a)));
    return l;
}
// Original (uncentered) entry (row, col) of matrix `m`.
fn original(m: u32, row: u32, col: u32) -> vec2<f32> {
    let blk = col / u.w;
    let x = col - blk * u.w;
    return source_value(px[row * u.w + x], u.mats[m].codes[blk]);
}
"#;

/// Coefficients coef[m][row][j] = Σ_col (A[row][col] − mean[col]) v_j[col]:
/// a 16 x 16 tiled product, one workgroup per (j tile, row tile, matrix).
const COEF: &str = r#"
@group(0) @binding(4) var<storage, read_write> coef: array<vec2<f32>>;
var<workgroup> ta: array<array<vec2<f32>, 16>, 16>;
var<workgroup> tv: array<array<vec2<f32>, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let m = wg.z;
    let cols = u.mats[m].cols;
    let k = u.mats[m].k;
    let j0 = wg.x * 16u;
    if (m >= u.nmats || j0 >= k || u.mats[m].full != 0u) { return; }
    let row = wg.y * 16u + li.y;
    let j = j0 + li.x;
    let jl = j0 + li.y;
    let v_off = u.mats[m].v_off;
    let m_off = u.mats[m].m_off;
    var acc = vec2<f32>(0.0);
    for (var c0 = 0u; c0 < cols; c0 += 16u) {
        let col = c0 + li.x;
        var a = vec2<f32>(0.0);
        if (row < u.h && col < cols) {
            a = df_sub(original(m, row, col), means[m_off + col]);
        }
        ta[li.y][li.x] = a;
        var v = vec2<f32>(0.0);
        if (jl < k && col < cols) { v = vv[v_off + jl * cols + col]; }
        tv[li.y][li.x] = v;
        workgroupBarrier();
        for (var cc = 0u; cc < 16u; cc++) {
            acc = df_add(acc, df_mul(ta[li.y][cc], tv[li.x][cc]));
        }
        workgroupBarrier();
    }
    if (row < u.h && j < k) { coef[u.mats[m].c_off + row * k + j] = acc; }
}
"#;

/// Reconstruction and the per-pixel output of the Result, Residual and
/// Component views (the CPU's output pass, in double-f32).
const OUT: &str = r#"
@group(0) @binding(4) var<storage, read> coef: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> dst: array<vec4<f32>>;

// Centered reconstruction Σ_j coef_j v_j[col] of matrix `m` at `row`.
fn recon(m: u32, row: u32, col: u32) -> vec2<f32> {
    let k = u.mats[m].k;
    let cols = u.mats[m].cols;
    let cb = u.mats[m].c_off + row * k;
    let vb = u.mats[m].v_off + col;
    var s = vec2<f32>(0.0);
    for (var j = 0u; j < k; j++) {
        s = df_add(s, df_mul(coef[cb + j], vv[vb + j * cols]));
    }
    return s;
}
// Approximation (means added back); the matrix itself when its rank
// covers it.
fn approx(m: u32, row: u32, col: u32) -> vec2<f32> {
    if (u.mats[m].full != 0u) { return original(m, row, col); }
    return df_add(recon(m, row, col), means[u.mats[m].m_off + col]);
}
// The component alone (no mean); 0 when nothing was reconstructed.
fn component(m: u32, row: u32, col: u32) -> vec2<f32> {
    if (u.mats[m].full != 0u) { return vec2<f32>(0.0); }
    return recon(m, row, col);
}
fn col_of(ch: u32, x: u32) -> u32 { return u.map_blk[ch] * u.w + x; }
fn same_as_prev(ch: u32) -> bool {
    return u.map_mat[ch] == u.map_mat[ch - 1u] && u.map_blk[ch] == u.map_blk[ch - 1u];
}
fn df_clamp01(v: vec2<f32>) -> vec2<f32> {
    if (v.x < 0.0 || (v.x == 0.0 && v.y < 0.0)) { return vec2<f32>(0.0); }
    if (v.x > 1.0 || (v.x == 1.0 && v.y > 0.0)) { return vec2<f32>(1.0, 0.0); }
    return v;
}
// a + (b - a) * m.
fn df_mix(a: vec2<f32>, b: vec2<f32>, m: f32) -> vec2<f32> {
    return df_add(a, df_mul(df_sub(b, a), df(m)));
}
fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = a.x / b.x;
    let r = df_sub(a, df_mul(df(q1), b));
    let q2 = r.x / b.x;
    return quick_two_sum(q1, q2);
}
// Straight mix of the input and an opaque-or-not straight colour (the
// CPU's f32 `mix_straight`).
fn mix_straight(a: vec4<f32>, b: vec4<f32>, m: f32) -> vec4<f32> {
    if (m >= 1.0) { return b; }
    let aa = alpha_of(a);
    let alpha = aa + (b.w - aa) * m;
    if (alpha <= u.eps) { return vec4<f32>(0.0); }
    var o = vec4<f32>(0.0, 0.0, 0.0, alpha);
    for (var c = 0u; c < 3u; c++) {
        let pa = chan(a, c) * aa;
        let pb = b[c] * b.w;
        o[c] = (pa + (pb - pa) * m) / alpha;
    }
    return o;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= u.w || y >= u.h) { return; }
    let i = y * u.w + x;
    let src = px[i];
    let nch = select(3u, 4u, u.decompose != 0u);
    var out = vec4<f32>(0.0);
    if (u.view == 1u) {
        // Result.
        var k: array<vec2<f32>, 4>;
        for (var ch = 0u; ch < nch; ch++) {
            if (ch > 0u && ch < 3u && same_as_prev(ch)) { k[ch] = k[ch - 1u]; continue; }
            k[ch] = approx(u.map_mat[ch], y, col_of(ch, x));
        }
        let a_in = alpha_of(src);
        var p: array<vec2<f32>, 3>;
        for (var c = 0u; c < 3u; c++) { p[c] = two_prod(chan(src, c), a_in); }
        var prem: array<vec2<f32>, 3>;
        if (u.luma_mode != 0u) {
            let y0 = original(u.map_mat[0], y, col_of(0u, x));
            for (var c = 0u; c < 3u; c++) { prem[c] = df_add(p[c], df_sub(k[c], y0)); }
        } else {
            for (var c = 0u; c < 3u; c++) { prem[c] = k[c]; }
        }
        var a = df(a_in);
        if (u.decompose != 0u) { a = df_clamp01(k[3]); }
        for (var c = 0u; c < 3u; c++) { prem[c] = df_mix(p[c], prem[c], u.mix); }
        a = df_mix(df(a_in), a, u.mix);
        if (a.x > u.eps || (a.x == u.eps && a.y > 0.0)) {
            for (var c = 0u; c < 3u; c++) {
                let q = df_div(prem[c], a);
                out[c] = clamp(q.x + q.y, u.lo[c], u.hi[c]);
            }
            out.w = a.x + a.y;
        }
    } else {
        // Residual (2) / Component (3): opaque 0.5 + value.
        var v: array<vec2<f32>, 3>;
        for (var ch = 0u; ch < 3u; ch++) {
            if (ch > 0u && same_as_prev(ch)) { v[ch] = v[ch - 1u]; continue; }
            let m = u.map_mat[ch];
            let col = col_of(ch, x);
            if (u.view == 2u) {
                v[ch] = df_sub(original(m, y, col), approx(m, y, col));
            } else {
                v[ch] = component(m, y, col);
            }
        }
        var b = vec4<f32>(1.0);
        for (var c = 0u; c < 3u; c++) {
            let t = df_add(df(0.5), v[c]);
            b[c] = t.x + t.y;
        }
        out = mix_straight(src, b, u.mix);
    }
    dst[i] = out;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Mi {
    cols: u32,
    k: u32,
    v_off: u32,
    m_off: u32,
    c_off: u32,
    full: u32,
    blocks: u32,
    pad: u32,
    codes: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    w: u32,
    h: u32,
    nmats: u32,
    view: u32,
    luma_mode: u32,
    decompose: u32,
    mix: f32,
    eps: f32,
    one: f32,
    pad: [f32; 3],
    lo: [f32; 4],
    hi: [f32; 4],
    luma_hi: [f32; 4],
    luma_lo: [f32; 4],
    map_mat: [u32; 4],
    map_blk: [u32; 4],
    mats: [Mi; 4],
}

pub fn render(settings: Settings, input: &Image) -> Image {
    try_gpu(settings, input).unwrap_or_else(|| effect::render(settings, input))
}

/// `region` of the result; `input` must be the whole layer.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

/// The f64 as a double-f32 pair.
fn split(v: f64) -> [f32; 2] {
    let hi = v as f32;
    [hi, (v - hi as f64) as f32]
}

/// What the CPU decides for one matrix: its column means, the right
/// singular vectors to project onto (`None` = the matrix itself).
struct Plan {
    means: Vec<f64>,
    vecs: Option<(Vec<f64>, usize)>,
}

/// The CPU part for one matrix (`h x w·blocks`, wide, reduced by `f`):
/// the same column means, box-reduced matrix, eigen solve, rank and
/// right singular vectors as [`effect`]'s `center_columns` +
/// `Svd::new_reduced`, bit for bit, but read straight from the pixels
/// without materializing the full matrix.
fn plan(layout: &[Source], s: &Settings, input: &Image, f: usize, workers: usize) -> Plan {
    let (w, h) = (input.width, input.height);
    let px = &input.pixels;
    let cols = w * layout.len();
    // Adds matrix row r (minus `means` when centering) into `out`.
    let add_row = |r: usize, out: &mut [f64], means: Option<&[f64]>| {
        let src = &px[r * w..(r + 1) * w];
        for (b, &source) in layout.iter().enumerate() {
            let o = &mut out[b * w..(b + 1) * w];
            match means {
                Some(m) => {
                    for ((o, p), m) in o.iter_mut().zip(src).zip(&m[b * w..(b + 1) * w]) {
                        *o += source_value(p, source) - m;
                    }
                }
                None => {
                    for (o, p) in o.iter_mut().zip(src) {
                        *o += source_value(p, source);
                    }
                }
            }
        }
    };
    let mut means = vec![0.0; cols];
    if s.center {
        // Column sums in row order (as `center_columns`), column bands
        // in parallel.
        let band = w.div_ceil(workers.max(1)).max(1);
        let inv = 1.0 / h as f64;
        ae_plugin_kit::scoped::scope(|sc| {
            let mut rest: &mut [f64] = &mut means;
            let mut c0 = 0;
            while !rest.is_empty() {
                // Bands never straddle a block.
                let len = band.min(w - c0 % w).min(rest.len());
                let (chunk, tail) = rest.split_at_mut(len);
                rest = tail;
                let (b, x0) = (c0 / w, c0 % w);
                let source = layout[b];
                sc.spawn(move || {
                    for r in 0..h {
                        let src = &px[r * w + x0..r * w + x0 + len];
                        for (m, p) in chunk.iter_mut().zip(src) {
                            *m += source_value(p, source);
                        }
                    }
                    chunk.iter_mut().for_each(|m| *m *= inv);
                });
                c0 += len;
            }
        });
    }
    let centered = s.center.then_some(means.as_slice());
    let d = box_reduce(h, f, cols, workers, |r, row| add_row(r, row, centered));
    let basis = ReducedBasis::new(d, workers);
    let (_, t) = target(s, basis.len(), basis.sigma2());
    let vecs = match t {
        Target::Range(r) => Some(basis.right_vectors(r)),
        Target::Matrix => None,
    };
    Plan { means, vecs }
}

pub fn try_gpu(settings: Settings, input: &Image) -> Option<Image> {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let n = w * h;
    if n == 0 || s.view == View::Spectrum {
        return None;
    }
    let layout = matrix_layout(&s);
    // Every matrix must be decomposed reduced and not transposed.
    if layout.iter().any(|l| h > w * l.len()) {
        return None;
    }
    let f = reduce_factor(h, w, MAX_SIDE)?;
    let workers = ae_svd::workers_for(h, w);
    ae_gpu::run(n, ae_gpu::DEFAULT_MIN_PIXELS, |gpu| {
        let px_bytes = (n * 16) as u64;
        let max_k = h.min(MAX_SIDE) as u64;
        let max_cols = layout.iter().map(|l| l.len() * w).max().unwrap_or(0) as u64;
        // Upper bound of the vector buffer (k <= the reduced rows).
        if px_bytes > gpu.max_binding()
            || max_k * max_cols * 8 * layout.len() as u64 > gpu.max_binding()
        {
            return None;
        }
        // The matrices decompose on worker threads while this thread
        // uploads the pixels (and finds the input range): the upload
        // copy and the GPU transfer overlap the CPU work.
        let each = workers.div_ceil(layout.len()).max(1);
        let (plans, px, (lo, hi)) = std::thread::scope(|sc| {
            let jobs: Vec<_> = layout
                .iter()
                .map(|l| sc.spawn(move || plan(l, &s, input, f, each)))
                .collect();
            let px = gpu.reuse_upload("svd.px", &input.pixels);
            gpu.queue.submit([]);
            let range = if s.view == View::Result {
                input_range(&input.pixels, w, workers)
            } else {
                ([0.0; 3], [1.0; 3])
            };
            let plans: Vec<Plan> = ae_plugin_kit::scoped::join_all(jobs);
            (plans, px, range)
        });

        let mut u = Uniforms {
            w: w as u32,
            h: h as u32,
            nmats: layout.len() as u32,
            view: s.view as u32,
            luma_mode: (s.channels == Channels::Luma) as u32,
            decompose: (s.alpha == AlphaMode::Decompose) as u32,
            mix: s.mix,
            eps: ae_plugin_kit::alpha::TRANSPARENT_EPSILON,
            one: 1.0,
            ..Default::default()
        };
        for c in 0..3 {
            u.lo[c] = lo[c] as f32;
            u.hi[c] = hi[c] as f32;
            let [lh, ll] = split(LUMA[c]);
            u.luma_hi[c] = lh;
            u.luma_lo[c] = ll;
        }
        // Output channel (R, G, B, alpha) -> (matrix, block).
        let map: [(usize, usize); 4] = match s.channels {
            Channels::Separate => [(0, 0), (1, 0), (2, 0), (3, 0)],
            Channels::Luma => [(0, 0), (0, 0), (0, 0), (1, 0)],
            Channels::SideBySide => [(0, 0), (0, 1), (0, 2), (0, 3)],
        };
        for (ch, &(m, b)) in map.iter().enumerate() {
            u.map_mat[ch] = m.min(layout.len() - 1) as u32;
            u.map_blk[ch] = b as u32;
        }
        let mut vdata: Vec<[f32; 2]> = Vec::new();
        let mut mdata: Vec<[f32; 2]> = Vec::new();
        let mut coef_len = 0usize;
        for (m, (l, p)) in layout.iter().zip(&plans).enumerate() {
            let cols = l.len() * w;
            let mi = &mut u.mats[m];
            mi.cols = cols as u32;
            mi.blocks = l.len() as u32;
            for (b, src) in l.iter().enumerate() {
                mi.codes[b] = match *src {
                    Source::Channel(c) => c as u32,
                    Source::Luma => 4,
                };
            }
            mi.m_off = mdata.len() as u32;
            mdata.extend(p.means.iter().map(|&v| split(v)));
            mi.v_off = vdata.len() as u32;
            mi.c_off = coef_len as u32;
            match &p.vecs {
                Some((vs, k)) => {
                    mi.k = *k as u32;
                    vdata.extend(vs[..k * cols].iter().map(|&v| split(v)));
                    coef_len += h * k;
                }
                None => mi.full = 1,
            }
        }
        let kmax = u.mats.iter().map(|m| m.k).max().unwrap_or(0);
        if vdata.is_empty() {
            vdata.push([0.0; 2]);
        }
        let vbuf = gpu.reuse_upload("svd.v", &vdata);
        let mbuf = gpu.reuse_upload("svd.means", &mdata);
        let coef = gpu.reuse("svd.coef", (coef_len.max(1) * 8) as u64);
        let dst = gpu.reuse("svd.dst", px_bytes);
        let ub = gpu.uniform(&u);
        let mut enc = gpu.encoder();
        if kmax > 0 {
            gpu.dispatch(
                &mut enc,
                COEF_SRC.get(),
                &[&px, &vbuf, &mbuf, &ub, &coef],
                (
                    kmax.div_ceil(16),
                    ae_gpu::groups(h, 16),
                    layout.len() as u32,
                ),
            );
        }
        gpu.dispatch(
            &mut enc,
            OUT_SRC.get(),
            &[&px, &vbuf, &mbuf, &ub, &coef, &dst],
            (ae_gpu::groups(w, 256), h as u32, 1),
        );
        let out: Vec<[f32; 4]> = gpu.finish_and_read_reusing("svd.read", enc, &dst, n)?;
        Some(Image::new(w, h, out))
    })
}

/// A shader source assembled once (COMMON + body) with a stable
/// address, as `Gpu::pipeline` caches by the source's address.
struct Src {
    cell: std::sync::OnceLock<String>,
    body: &'static str,
}

impl Src {
    const fn new(body: &'static str) -> Self {
        Src {
            cell: std::sync::OnceLock::new(),
            body,
        }
    }

    fn get(&'static self) -> &'static str {
        self.cell
            .get_or_init(|| format!("{COMMON}{}", self.body))
            .as_str()
    }
}

static COEF_SRC: Src = Src::new(COEF);
static OUT_SRC: Src = Src::new(OUT);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect::RankMode;

    fn photo(w: usize, h: usize, alpha: impl Fn(usize, usize) -> f32) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let n = (((x * 7919 + y * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.2;
                let r = (0.5 + 0.4 * (fx * 11.0 + fy * 4.0).sin() + n).clamp(0.0, 1.0);
                let g = (0.5 + 0.4 * (fy * 7.0 - fx * 3.0).cos() - n).clamp(0.0, 1.0);
                let b = ((x / 48 + y / 64) % 2) as f32 * 0.6 + 0.3 * fx;
                px.push([r, g, b, alpha(x, y)]);
            }
        }
        Image::new(w, h, px)
    }

    fn blocky_alpha(x: usize, y: usize) -> f32 {
        if (x / 200 + y / 150) % 5 == 0 {
            0.0
        } else if x % 97 < 10 {
            0.4
        } else {
            1.0
        }
    }

    /// Alpha down to ~1e-5 (16/32 bpc edges), 1/255, 1/32768.
    fn ramp_alpha(x: usize, y: usize) -> f32 {
        match (x / 64 + y / 32) % 6 {
            0 => 1.0 / 255.0,
            1 => 1.0 / 32768.0,
            2 => 1e-5 + (x % 64) as f32 * 2e-6,
            3 => (x % 64) as f32 / 64.0,
            4 => 1.5e-5 + (y % 32) as f32 * 1e-7,
            _ => 1.0,
        }
    }

    fn cases() -> Vec<(&'static str, Settings)> {
        let d = Settings::default();
        vec![
            ("default", d),
            (
                "luma center",
                Settings {
                    channels: Channels::Luma,
                    center: true,
                    ..d
                },
            ),
            (
                "side alpha",
                Settings {
                    channels: Channels::SideBySide,
                    alpha: AlphaMode::Decompose,
                    ..d
                },
            ),
            (
                "energy 99",
                Settings {
                    rank_mode: RankMode::Energy,
                    energy: 99.0,
                    ..d
                },
            ),
            ("rank 200", Settings { rank: 200, ..d }),
            (
                "separate decompose mix",
                Settings {
                    alpha: AlphaMode::Decompose,
                    mix: 0.6,
                    center: true,
                    ..d
                },
            ),
            (
                "luma decompose",
                Settings {
                    channels: Channels::Luma,
                    alpha: AlphaMode::Decompose,
                    ..d
                },
            ),
            (
                "residual",
                Settings {
                    view: View::Residual,
                    ..d
                },
            ),
            (
                "component 3",
                Settings {
                    view: View::Component,
                    rank: 3,
                    ..d
                },
            ),
            (
                "component side",
                Settings {
                    view: View::Component,
                    rank: 1,
                    channels: Channels::SideBySide,
                    ..d
                },
            ),
            ("full rank", Settings { rank: 1000, ..d }),
            (
                "residual full",
                Settings {
                    view: View::Residual,
                    rank: 1000,
                    mix: 0.5,
                    ..d
                },
            ),
        ]
    }

    fn compare(name: &str, a: &Image, b: &Image) -> f32 {
        let (mut max, mut sq, mut diff8) = (0.0f32, 0.0f64, 0usize);
        for (p, q) in a.pixels.iter().zip(&b.pixels) {
            let mut d8 = false;
            for c in 0..4 {
                let d = (p[c] - q[c]).abs();
                max = max.max(d);
                sq += (d as f64) * (d as f64);
                let e = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
                d8 |= e(p[c]) != e(q[c]);
            }
            diff8 += d8 as usize;
        }
        let rmse = (sq / (a.pixels.len() * 4) as f64).sqrt();
        eprintln!("ZZCMP {name}: max {max:.3e} rmse {rmse:.3e} 8bit {diff8}");
        max
    }

    #[test]
    fn gpu_matches_cpu_within_tolerance() {
        if !ae_gpu::available() {
            eprintln!("no GPU; skipped");
            return;
        }
        for (img_name, img) in [
            ("blocky", photo(1920, 1080, blocky_alpha)),
            ("ramp", photo(1920, 1080, ramp_alpha)),
        ] {
            for (name, s) in cases() {
                let gpu = try_gpu(s, &img).expect("gpu path taken");
                let cpu = effect::render(s, &img);
                let max = compare(&format!("{img_name} {name}"), &gpu, &cpu);
                assert!(max <= 0.01, "{img_name} {name}: {max}");
            }
        }
    }

    #[test]
    fn falls_back_for_tall_small_and_spectrum() {
        let d = Settings::default();
        assert!(try_gpu(d, &photo(1080, 1920, blocky_alpha)).is_none());
        assert!(try_gpu(d, &photo(1920, 300, blocky_alpha)).is_none());
        let spec = Settings {
            view: View::Spectrum,
            ..d
        };
        assert!(try_gpu(spec, &photo(1920, 1080, blocky_alpha)).is_none());
    }

    #[test]
    #[ignore]
    fn zz_bench_gpu() {
        let img = photo(1920, 1080, blocky_alpha);
        for (name, s) in cases() {
            let _ = render(s, &img);
            let mut best = f64::MAX;
            for _ in 0..8 {
                let t = std::time::Instant::now();
                let _ = render(s, &img);
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            let mut cbest = f64::MAX;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                let _ = effect::render(s, &img);
                cbest = cbest.min(t.elapsed().as_secs_f64() * 1e3);
            }
            eprintln!("ZZGPU {name}: gpu {best:.1}ms cpu {cbest:.1}ms");
        }
    }
}
