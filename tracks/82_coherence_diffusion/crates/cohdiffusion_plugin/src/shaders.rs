//! CohDiffusion compute stages shared by the AE and FFI backends.

pub struct Shader {
    // Each backend reads only the variant matching its parameter buffer.
    #[allow(dead_code)]
    pub uniform: &'static str,
    #[allow(dead_code)]
    pub storage: &'static str,
}

macro_rules! shader {
    ($before:literal, $after:literal) => {
        Shader {
            uniform: shader_source!($before, "uniform", $after),
            storage: shader_source!($before, "storage, read", $after),
        }
    };
}

macro_rules! shader_source {
    ($before:literal, $address_space:literal, $after:literal) => {
        concat!(
            "struct Params { w: u32, h: u32, r: u32, dt: f32, coh: f32, alp: f32, mix: f32, pad: f32 };",
            $before, "var<", $address_space, "> P: Params;", $after,
        )
    };
}

pub const GRAY: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> base: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> gray: array<f32>;
@group(0) @binding(2) "#,
    r#"
fn clean(v: f32) -> f32 { if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; } return v; }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    let p = base[i];
    gray[i] = 0.2126 * clean(p.x) + 0.7152 * clean(p.y) + 0.0722 * clean(p.z);
}
"#
);

pub const BLUR_H: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> kern: array<f32>;
@group(0) @binding(3) "#,
    r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let n = P.w * P.h;
    if (i >= n) { return; }
    let x = i % P.w;
    let y = i / P.w;
    var acc = 0.0;
    for (var k = 0u; k <= 2u * P.r; k++) {
        let sx = u32(clamp(i32(x) + i32(k) - i32(P.r), 0, i32(P.w) - 1));
        acc += kern[k] * src[y * P.w + sx];
    }
    dst[i] = acc;
}
"#
);

pub const BLUR_V: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> kern: array<f32>;
@group(0) @binding(3) "#,
    r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let n = P.w * P.h;
    if (i >= n) { return; }
    let x = i % P.w;
    let y = i / P.w;
    var acc = 0.0;
    for (var k = 0u; k <= 2u * P.r; k++) {
        let sy = u32(clamp(i32(y) + i32(k) - i32(P.r), 0, i32(P.h) - 1));
        acc += kern[k] * src[sy * P.w + x];
    }
    dst[i] = acc;
}
"#
);

pub const GRADIENT: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> f: array<f32>;
@group(0) @binding(1) var<storage, read_write> gx: array<f32>;
@group(0) @binding(2) var<storage, read_write> gy: array<f32>;
@group(0) @binding(3) "#,
    r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let n = P.w * P.h;
    if (i >= n) { return; }
    let x = i % P.w;
    let y = i / P.w;
    var vx = 0.0;
    if (P.w > 1u) {
        if (x == 0u) { vx = f[i + 1u] - f[i]; }
        else if (x == P.w - 1u) { vx = f[i] - f[i - 1u]; }
        else { vx = 0.5 * (f[i + 1u] - f[i - 1u]); }
    }
    var vy = 0.0;
    if (P.h > 1u) {
        if (y == 0u) { vy = f[i + P.w] - f[i]; }
        else if (y == P.h - 1u) { vy = f[i] - f[i - P.w]; }
        else { vy = 0.5 * (f[i + P.w] - f[i - P.w]); }
    }
    gx[i] = vx;
    gy[i] = vy;
}
"#
);

pub const PRODUCTS: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> gx: array<f32>;
@group(0) @binding(1) var<storage, read> gy: array<f32>;
@group(0) @binding(2) var<storage, read_write> jxx: array<f32>;
@group(0) @binding(3) var<storage, read_write> jxy: array<f32>;
@group(0) @binding(4) var<storage, read_write> jyy: array<f32>;
@group(0) @binding(5) "#,
    r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    let a = gx[i];
    let b = gy[i];
    jxx[i] = a * a;
    jxy[i] = a * b;
    jyy[i] = b * b;
}
"#
);

pub const TENSOR: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> jxx: array<f32>;
@group(0) @binding(1) var<storage, read> jxy: array<f32>;
@group(0) @binding(2) var<storage, read> jyy: array<f32>;
@group(0) @binding(3) var<storage, read_write> d: array<vec4<f32>>;
@group(0) @binding(4) "#,
    r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    let a = jxx[i];
    let b = jxy[i];
    let c = jyy[i];
    let tr = a + c;
    let disc = sqrt(max((a - c) * (a - c) + 4.0 * b * b, 0.0));
    let mu1 = 0.5 * (tr + disc);
    let mu2 = 0.5 * (tr - disc);
    let kappa = (mu1 - mu2) * (mu1 - mu2);
    let lam1 = P.alp;
    let lam2 = lam1 + (1.0 - lam1) * exp(-P.coh / max(kappa, 1e-12));
    let theta = 0.5 * atan2(2.0 * b, a - c);
    let st = sin(theta);
    let ct = cos(theta);
    d[i] = vec4<f32>(
        lam1 * ct * ct + lam2 * st * st,
        (lam1 - lam2) * ct * st,
        lam1 * st * st + lam2 * ct * ct,
        0.0);
}
"#
);

pub const PREMULT: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> base: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> u: array<vec4<f32>>;
@group(0) @binding(2) "#,
    r#"
fn clean(v: f32) -> f32 { if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; } return v; }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    let raw = base[i];
    let p = vec4<f32>(clean(raw.x), clean(raw.y), clean(raw.z), clean(raw.w));
    let a = clamp(p.w, 0.0, 1.0);
    u[i] = vec4<f32>(clamp(p.xyz * a, vec3<f32>(0.0), vec3<f32>(1.0)), a);
}
"#
);

pub const STEP: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> u_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> d: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> u_out: array<vec4<f32>>;
@group(0) @binding(3) "#,
    r#"

fn flux(x: u32, y: u32) -> vec4<f32> {
    let i = y * P.w + x;
    var ux = vec4<f32>(0.0);
    var uy = vec4<f32>(0.0);
    if (x + 1u < P.w) { ux = u_in[i + 1u] - u_in[i]; }
    if (y + 1u < P.h) { uy = u_in[i + P.w] - u_in[i]; }
    let t = d[i];
    return vec4<f32>(
        t.x * ux.x + t.y * uy.x,
        t.x * ux.y + t.y * uy.y,
        t.x * ux.z + t.y * uy.z,
        t.x * ux.w + t.y * uy.w);
}

fn flux_y(x: u32, y: u32) -> vec4<f32> {
    let i = y * P.w + x;
    var ux = vec4<f32>(0.0);
    var uy = vec4<f32>(0.0);
    if (x + 1u < P.w) { ux = u_in[i + 1u] - u_in[i]; }
    if (y + 1u < P.h) { uy = u_in[i + P.w] - u_in[i]; }
    let t = d[i];
    return vec4<f32>(
        t.y * ux.x + t.z * uy.x,
        t.y * ux.y + t.z * uy.y,
        t.y * ux.z + t.z * uy.z,
        t.y * ux.w + t.z * uy.w);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    let x = i % P.w;
    let y = i / P.w;
    var divx = flux(x, y);
    if (x > 0u) { divx -= flux(x - 1u, y); }
    var divy = flux_y(x, y);
    if (y > 0u) { divy -= flux_y(x, y - 1u); }
    u_out[i] = clamp(u_in[i] + P.dt * (divx + divy), vec4<f32>(0.0), vec4<f32>(1.0));
}
"#
);

pub const FINALIZE: Shader = shader!(
    r#"
@group(0) @binding(0) var<storage, read> u: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> base: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(3) "#,
    r#"
fn clean(v: f32) -> f32 { if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; } return v; }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.w * P.h) { return; }
    let p = u[i];
    let a = p.w;
    var straight = vec3<f32>(0.0);
    if (a > 1e-9) { straight = p.xyz / a; }
    let raw = base[i];
    let b = vec4<f32>(clean(raw.x), clean(raw.y), clean(raw.z), clean(raw.w));
    let m = P.mix;
    out[i] = vec4<f32>(
        b.xyz * (1.0 - m) + clamp(straight, vec3<f32>(0.0), vec3<f32>(1.0)) * m,
        b.w * (1.0 - m) + a * m);
}
"#
);
