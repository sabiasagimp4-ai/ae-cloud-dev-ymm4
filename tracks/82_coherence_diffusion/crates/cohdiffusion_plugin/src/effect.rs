//! CohDiffusion: coherence-enhancing diffusion filtering
//! (Weickert, "Coherence-Enhancing Diffusion Filtering",
//! Int. J. Computer Vision 31(2–3), 1999, pp. 111–127; colour
//! version in Image and Vision Computing 17(3–4), 1999).
//!
//! A structure tensor is estimated from the picture's
//! luminance: Gaussian-smoothed gradients (noise scale
//! `sigma`), outer products averaged over the integration
//! scale `rho`. The diffusion tensor shares the structure
//! tensor's eigenvectors; its eigenvalues are `alpha` across
//! the structure and `alpha + (1 - alpha) * exp(-C / kappa)`
//! along it, where `kappa = (mu1 - mu2)^2` measures the local
//! coherence. Diffusion therefore runs along coherent,
//! flow-like structures and nearly stops across them: flat
//! areas and line-like detail are combed along themselves
//! while edges stay sharp — a subtle flow smear, close in
//! spirit to a line-integral convolution but computed as a
//! PDE. The tensor is built once from the input and held
//! fixed for all iterations, as in the paper.
//!
//! The discretisation is the reference prototype's
//! (`paper_effects_round7.py`, `fx_ced`, the approved look):
//! Weickert's explicit scheme — forward differences for the
//! gradient (the flux lives on half-grid points), backward
//! differences for the divergence — with `dt = 0.15` and 250
//! iterations at the defaults, clamping the working image to
//! [0, 1] after every iteration. The structure tensor comes
//! from the Rec. 709 luminance (the paper's colour version
//! averages the per-channel tensors; the prototype — and
//! therefore this port — uses the luminance tensor, which is
//! what the approved renders show).
//!
//! Alpha: the diffusion runs on the PREMULTIPLIED channels
//! (alpha itself is the fourth diffused channel), so a
//! transparent pixel's hidden colour is multiplied by zero
//! coverage before anything can read it and can never leak
//! into the result. On opaque input — every test image —
//! premultiplication is the identity and the render is the
//! prototype's, unchanged. The structure tensor reads the
//! straight luminance, as the prototype reads its RGB input.
//!
//! Precision: the prototype computes in f32 (NumPy). The
//! first port ran the core in f64; the 2026-11-28
//! approximation round (the user's ~1 % error allowance)
//! moved the working planes, the structure/diffusion tensor
//! field and every blur to f32 — the prototype's own
//! precision — while the tensor's per-pixel transcendentals
//! (`exp`, `atan2`, `sin`/`cos`) still run through
//! `ae_detmath` in f64 on the cast-up f32 values, and the
//! input conversion / un-premultiply / mix stay in f64.
//! Every f32 operation is an IEEE `+ - * / sqrt`, whose
//! results are platform-identical, so the native preview and
//! the Windows .aex still agree bit for bit; the Gaussian
//! kernels use scipy's radius rule (truncate at 4 sigma),
//! matching the prototype's `gaussian_filter` (mode
//! "nearest" = clamp to edge, as here). The measured error
//! against the f64 core is in the track README (max |Δ| far
//! below the 1 % allowance).

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::finite_or_zero;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Iterations valid range (a count, never resolution-scaled).
pub const ITERATIONS_MIN: i32 = 0;
/// See [`ITERATIONS_MIN`].
pub const ITERATIONS_MAX: i32 = 1000;
/// Time Step valid range. The explicit scheme is stable up
/// to about dt = 0.25 in 2D (the prototype's note); the
/// slider's top is the stability limit.
pub const DT_MIN: f64 = 0.0;
/// See [`DT_MIN`].
pub const DT_MAX: f64 = 0.25;
/// Coherence (the paper's C) valid range.
pub const COHERENCE_MIN: f64 = 0.0;
/// See [`COHERENCE_MIN`].
pub const COHERENCE_MAX: f64 = 0.01;
/// Min Diffusion (the paper's alpha, the across-structure
/// eigenvalue) valid range.
pub const ALPHA_MIN: f64 = 0.0;
/// See [`ALPHA_MIN`].
pub const ALPHA_MAX: f64 = 0.1;
/// Gradient Sigma (the paper's noise scale sigma) valid
/// range in px, before the host downsample scaling.
pub const SIGMA_MIN: f64 = 0.1;
/// See [`SIGMA_MIN`].
pub const SIGMA_MAX: f64 = 10.0;
/// Integration Scale (the paper's rho) valid range in px,
/// before the host downsample scaling.
pub const RHO_MIN: f64 = 0.0;
/// See [`RHO_MIN`].
pub const RHO_MAX: f64 = 20.0;

/// Host-converted settings. The float fields are f64: an AE
/// float slider's value IS f64 (its untouched default arrives
/// f32-widened — see the preview's `host_default`). The core
/// casts them to f32 internally (see the module's Precision
/// note).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Explicit-scheme iterations (0 = identity).
    pub iterations: i32,
    /// Time step per iteration, 0..=0.25.
    pub dt: f64,
    /// Coherence threshold C of `exp(-C / kappa)`.
    pub coherence: f64,
    /// Across-structure diffusion (the paper's alpha).
    pub min_diffusion: f64,
    /// Noise scale sigma of the gradient smoothing, in px
    /// (already downsample-scaled by the host glue).
    pub sigma: f64,
    /// Integration scale rho of the tensor averaging, in px
    /// (already downsample-scaled by the host glue).
    pub rho: f64,
    /// Output mix, 0..=1 (1 = the full diffusion).
    pub mix: f64,
}

impl Default for Settings {
    /// The prototype's `fx_ced` defaults: 250 iterations at
    /// dt 0.15, C = 1e-3, alpha = 1e-3, sigma = 1, rho = 4.
    fn default() -> Self {
        Settings {
            iterations: 250,
            dt: 0.15,
            coherence: 1e-3,
            min_diffusion: 1e-3,
            sigma: 1.0,
            rho: 4.0,
            mix: 1.0,
        }
    }
}

impl Settings {
    /// Clamp every field into its valid range; a non-finite
    /// float falls back to the default's value for that field
    /// (a host can hand back NaN for an untouched slider in
    /// odd states, and NaN must never reach the solver).
    pub fn sanitized(self) -> Settings {
        let d = Settings::default();
        let f = |v: f64, lo: f64, hi: f64, fallback: f64| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Settings {
            iterations: self.iterations.clamp(ITERATIONS_MIN, ITERATIONS_MAX),
            dt: f(self.dt, DT_MIN, DT_MAX, d.dt),
            coherence: f(self.coherence, COHERENCE_MIN, COHERENCE_MAX, d.coherence),
            min_diffusion: f(self.min_diffusion, ALPHA_MIN, ALPHA_MAX, d.min_diffusion),
            sigma: f(self.sigma, 0.0, SIGMA_MAX, d.sigma),
            rho: f(self.rho, 0.0, RHO_MAX, d.rho),
            mix: f(self.mix, 0.0, 1.0, d.mix),
        }
    }

    /// The host downsample scaling of the two pixel scales,
    /// shared by the plug-in's `settings()` and the preview so
    /// the two can never drift: the raw values are clamped to
    /// their UI ranges first, then scaled, then clamped to
    /// [0, max] (a half-resolution render may take sigma below
    /// its UI minimum, like contour's Cell Size floor).
    pub fn scaled(mut self, ds: f64) -> Settings {
        self.sigma = (self.sigma.clamp(SIGMA_MIN, SIGMA_MAX) * ds).clamp(0.0, SIGMA_MAX);
        self.rho = (self.rho.clamp(RHO_MIN, RHO_MAX) * ds).clamp(0.0, RHO_MAX);
        self
    }
}

/// Gaussian kernel of standard deviation `sigma`, scipy's
/// rule: radius `int(4 * sigma + 0.5)` (truncate = 4), weights
/// `exp(-d^2 / (2 sigma^2))` normalised — the same rule as
/// the kit's `KernelRadius::Sigma4Rounded`, kept in f64 with
/// `ae_detmath::exp`. A sigma of at most 0.05 (or a
/// non-finite one) is the identity kernel.
fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    if !sigma.is_finite() || sigma <= 0.05 {
        return vec![1.0];
    }
    let r = (4.0 * sigma + 0.5) as usize;
    let mut k: Vec<f64> = (0..=2 * r)
        .map(|i| {
            let d = i as f64 - r as f64;
            ae_detmath::exp(-d * d / (2.0 * sigma * sigma))
        })
        .collect();
    let sum: f64 = k.iter().sum();
    for v in &mut k {
        *v /= sum;
    }
    k
}

/// The f64 kernel cast to f32 for the working-precision
/// blurs. The kernel is built once per render from
/// `ae_detmath`, so its values are the same on every
/// platform; the cast is the only rounding.
pub(super) fn gaussian_kernel_f32(sigma: f64) -> Vec<f32> {
    gaussian_kernel(sigma).iter().map(|&v| v as f32).collect()
}

/// Separable Gaussian blur of a scalar f32 plane, horizontal
/// then vertical, clamp-to-edge (scipy's `mode="nearest"`).
///
/// Each pass first pads its input once with edge replication,
/// so the tap loop reads `padded[x + i]` directly instead of
/// clamping an index per element per tap. The padded values
/// ARE the clamped source values and every output element
/// still accumulates the same products in the same tap order,
/// so the result is bit-identical to the clamped form.
fn blur_plane(f: &[f32], w: usize, h: usize, kernel: &[f32], workers: usize) -> Vec<f32> {
    if kernel.len() == 1 {
        return f.to_vec();
    }
    let r = kernel.len() / 2;
    // Horizontal pass over edge-replicated rows of width w + 2r.
    let pw = w + 2 * r;
    let mut padded = vec![0.0f32; pw * h];
    for_each_row_chunk(&mut padded, pw, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(pw).enumerate() {
            let src = &f[(y0 + dy) * w..(y0 + dy + 1) * w];
            row[..r].fill(src[0]);
            row[r..r + w].copy_from_slice(src);
            row[r + w..].fill(src[w - 1]);
        }
    });
    let mut tmp = vec![0.0f32; w * h];
    for_each_row_chunk(&mut tmp, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let src = &padded[(y0 + dy) * pw..(y0 + dy + 1) * pw];
            for (x, cell) in row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (i, &k) in kernel.iter().enumerate() {
                    acc += k * src[x + i];
                }
                *cell = acc;
            }
        }
    });
    // Vertical pass over edge-replicated rows of `tmp`.
    let mut padded = vec![0.0f32; w * (h + 2 * r)];
    for py in 0..h + 2 * r {
        // Row py of the padded buffer is tmp's row clamp(py - r).
        let sy = if py < r {
            0
        } else if py >= h + r {
            h - 1
        } else {
            py - r
        };
        padded[py * w..(py + 1) * w].copy_from_slice(&tmp[sy * w..(sy + 1) * w]);
    }
    let mut out = vec![0.0f32; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            for x in 0..w {
                let mut acc = 0.0f32;
                for (i, &k) in kernel.iter().enumerate() {
                    acc += k * padded[(y + i) * w + x];
                }
                row[x] = acc;
            }
        }
    });
    out
}

/// `np.gradient` (edge_order = 1): central differences in the
/// interior, one-sided at the edges. A degenerate axis
/// (length 1) has zero gradient.
fn gradient(f: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    if w > 1 {
        for y in 0..h {
            let row = &f[y * w..(y + 1) * w];
            let out = &mut gx[y * w..(y + 1) * w];
            out[0] = row[1] - row[0];
            for x in 1..w - 1 {
                out[x] = 0.5 * (row[x + 1] - row[x - 1]);
            }
            out[w - 1] = row[w - 1] - row[w - 2];
        }
    }
    if h > 1 {
        for y in 0..h {
            for x in 0..w {
                gy[y * w + x] = if y == 0 {
                    f[w + x] - f[x]
                } else if y == h - 1 {
                    f[y * w + x] - f[(y - 1) * w + x]
                } else {
                    0.5 * (f[(y + 1) * w + x] - f[(y - 1) * w + x])
                };
            }
        }
    }
    (gx, gy)
}

/// The diffusion tensor field, packed per pixel as
/// `[dxx, dxy, dyy]`, from the structure tensor of `gray`
/// (the prototype's `_structure_tensor` + `_diffusion_tensor`,
/// formula for formula). The field is stored and blurred in
/// f32; the per-pixel eigen decomposition's transcendentals
/// (`exp`, `atan2`, `sin`/`cos`) are evaluated in f64 through
/// `ae_detmath` on the cast-up f32 values, so the field is
/// platform-identical (see the module's Precision note).
fn diffusion_tensor(
    gray: &[f32],
    w: usize,
    h: usize,
    s: &Settings,
    workers: usize,
) -> Vec<[f32; 3]> {
    let smooth = blur_plane(gray, w, h, &gaussian_kernel_f32(s.sigma), workers);
    let (gx, gy) = gradient(&smooth, w, h);
    let krho = gaussian_kernel_f32(s.rho);
    let jxx = blur_plane(
        &gx.iter().map(|a| a * a).collect::<Vec<_>>(),
        w,
        h,
        &krho,
        workers,
    );
    let jxy = blur_plane(
        &gx.iter().zip(&gy).map(|(a, b)| a * b).collect::<Vec<_>>(),
        w,
        h,
        &krho,
        workers,
    );
    let jyy = blur_plane(
        &gy.iter().map(|b| b * b).collect::<Vec<_>>(),
        w,
        h,
        &krho,
        workers,
    );
    let mut d = vec![[0.0f32; 3]; w * h];
    for_each_row_chunk(&mut d, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let base = (y0 + dy) * w;
            for (x, cell) in row.iter_mut().enumerate() {
                let i = base + x;
                let (a, b, c) = (jxx[i], jxy[i], jyy[i]);
                let disc = ((a - c) * (a - c) + 4.0 * b * b).max(0.0).sqrt();
                // kappa = (mu1 - mu2)^2 and mu1 - mu2 == disc,
                // evaluated in f64 for the eigenvalue below.
                let kappa = (disc as f64) * (disc as f64);
                let lam1 = s.min_diffusion;
                let lam2 = lam1 + (1.0 - lam1) * ae_detmath::exp(-s.coherence / kappa.max(1e-12));
                // Eigenvector of mu1 (the across-structure direction).
                let theta = 0.5 * ae_detmath::atan2(2.0 * b as f64, a as f64 - c as f64);
                let (st, ct) = ae_detmath::sin_cos(theta);
                let (lam1, lam2) = (lam1 as f32, lam2 as f32);
                let (st, ct) = (st as f32, ct as f32);
                *cell = [
                    lam1 * ct * ct + lam2 * st * st,
                    (lam1 - lam2) * ct * st,
                    lam1 * st * st + lam2 * ct * ct,
                ];
            }
        }
    });
    d
}

/// One explicit step of the prototype's scheme on every
/// active plane at once, written into `out`: forward
/// differences put the flux on half-grid points, backward
/// differences take its divergence; the "flux from outside
/// the frame" is zero, exactly as the prototype's
/// zero-initialised difference arrays make it. The result
/// is clamped to [0, 1], the prototype's per-iteration
/// clamp.
///
/// The four planes share one sweep because they share the
/// diffusion tensor: stepping the planes in separate sweeps
/// would re-stream the tensor from memory once per plane
/// per iteration. Within the sweep each plane's row work is
/// split into unit-stride passes (forward differences, flux,
/// divergence + update) so the compiler can vectorise them;
/// splitting the passes changes no arithmetic — each output
/// element is the same expression in the same order the
/// fused scalar form computed — so the result is
/// bit-identical to it.
///
/// The flux is evaluated row by row (only the previous
/// row's vertical flux is kept per plane), so no full-frame
/// flux buffer is allocated per step.
fn ced_step_all(
    src: &[Vec<f32>; 4],
    active: &[bool; 4],
    d: &[Vec<f32>; 3],
    w: usize,
    h: usize,
    dt: f32,
    workers: usize,
    out: &mut [Vec<f32>; 4],
) {
    // The flux of one row of one plane, in unit-stride
    // passes over row slices so the compiler can vectorise
    // them: forward differences first (`ux` toward x + 1,
    // `uy` toward y + 1, both zero past the frame edge),
    // then the tensor applied component by component. Every
    // output element is the same expression in the same
    // order the fused scalar form computed, so the result
    // is bit-identical to it.
    let flux_row = |u: &[f32],
                    d: &[Vec<f32>; 3],
                    y: usize,
                    ux: &mut [f32],
                    uy: &mut [f32],
                    fx: &mut [f32],
                    fy: &mut [f32]| {
        let row = &u[y * w..(y + 1) * w];
        if w > 1 {
            for (o, (a, b)) in ux[..w - 1]
                .iter_mut()
                .zip(row[1..].iter().zip(row[..w - 1].iter()))
            {
                *o = a - b;
            }
        }
        ux[w - 1] = 0.0;
        if y + 1 < h {
            let below = &u[(y + 1) * w..(y + 2) * w];
            for (o, (a, b)) in uy.iter_mut().zip(below.iter().zip(row.iter())) {
                *o = a - b;
            }
        } else {
            uy.fill(0.0);
        }
        let dxx = &d[0][y * w..(y + 1) * w];
        let dxy = &d[1][y * w..(y + 1) * w];
        let dyy = &d[2][y * w..(y + 1) * w];
        for (o, (a, (b, (x, yv)))) in fx
            .iter_mut()
            .zip(dxx.iter().zip(dxy.iter().zip(ux.iter().zip(uy.iter()))))
        {
            *o = a * x + b * yv;
        }
        for (o, (b, (c, (x, yv)))) in fy
            .iter_mut()
            .zip(dxy.iter().zip(dyy.iter().zip(ux.iter().zip(uy.iter()))))
        {
            *o = b * x + c * yv;
        }
    };
    let run_chunk = |y0: usize, chunk: &mut [&mut [f32]; 4]| {
        // Vertical flux of the row above this chunk (zero
        // for the frame's first row, where the divergence
        // subtracts the zero-initialised buffer instead —
        // `fy - 0.0 == fy` in IEEE arithmetic, so the update
        // below needs no first-row case).
        let mut prev_fy: [Vec<f32>; 4] = [vec![0.0; w], vec![0.0; w], vec![0.0; w], vec![0.0; w]];
        let mut ux = vec![0.0f32; w];
        let mut uy = vec![0.0f32; w];
        let mut fx = vec![0.0f32; w];
        let mut fy = vec![0.0f32; w];
        if y0 > 0 {
            for p in 0..4 {
                if active[p] {
                    flux_row(
                        &src[p],
                        d,
                        y0 - 1,
                        &mut ux,
                        &mut uy,
                        &mut fx,
                        &mut prev_fy[p],
                    );
                }
            }
        }
        let rows = chunk[0].len() / w;
        for dy in 0..rows {
            let y = y0 + dy;
            for p in 0..4 {
                if !active[p] {
                    continue;
                }
                let u = &src[p];
                flux_row(u, d, y, &mut ux, &mut uy, &mut fx, &mut fy);
                let row = &u[y * w..(y + 1) * w];
                let out_row = &mut chunk[p][dy * w..(dy + 1) * w];
                // x = 0: the divergence uses the flux itself
                // (the flux from outside the frame is zero).
                out_row[0] = (row[0] + dt * (fx[0] + (fy[0] - prev_fy[p][0]))).clamp(0.0, 1.0);
                for (o, (uv, (fxc, (fxp, (fyc, fyp))))) in out_row[1..].iter_mut().zip(
                    row[1..].iter().zip(
                        fx[1..].iter().zip(
                            fx[..w - 1]
                                .iter()
                                .zip(fy[1..].iter().zip(prev_fy[p][1..].iter())),
                        ),
                    ),
                ) {
                    *o = (uv + dt * ((fxc - fxp) + (fyc - fyp))).clamp(0.0, 1.0);
                }
                std::mem::swap(&mut prev_fy[p], &mut fy);
            }
        }
    };
    let workers = workers.clamp(1, h.max(1));
    let rows_per_chunk = h.div_ceil(workers);
    let mut split: [Vec<&mut [f32]>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (p, plane) in out.iter_mut().enumerate() {
        split[p] = plane.chunks_mut(rows_per_chunk * w).collect();
    }
    let [mut i0, mut i1, mut i2, mut i3] = split.map(|v| v.into_iter());
    let mut chunks: Vec<[&mut [f32]; 4]> = Vec::new();
    while let (Some(a), Some(b), Some(c), Some(e)) = (i0.next(), i1.next(), i2.next(), i3.next()) {
        chunks.push([a, b, c, e]);
    }
    if chunks.len() == 1 {
        run_chunk(0, &mut chunks.into_iter().next().unwrap());
        return;
    }
    ae_plugin_kit::scoped::scope(|scope| {
        for (ci, mut chunk) in chunks.into_iter().enumerate() {
            let run_chunk = &run_chunk;
            scope.spawn(move || run_chunk(ci * rows_per_chunk, &mut chunk));
        }
    });
}

/// The full render: diffuse, un-premultiply, mix with the
/// (sanitised) input.
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_inner(settings, input, workers)
}

#[cfg(test)]
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    render_inner(settings, input, workers)
}

/// `region` of the result. The diffusion is a whole-frame
/// operation, so this renders the whole (checked-out) input
/// and crops — SmartPreRender asks for the whole layer, so
/// `input` IS the whole layer and the crop is exact. `origin`
/// (the input's layer position) does not affect the result:
/// nothing in the pipeline is anchored to absolute position.
pub fn render_region_at(
    settings: Settings,
    input: &Image,
    region: Region,
    _origin: (i32, i32),
) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

fn render_inner(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return Image::new(w, h, Vec::new());
    }
    // The sanitised input, straight, in f64: the mix target
    // and the source of the luminance field.
    let base: Vec<[f64; 4]> = input
        .pixels
        .iter()
        .map(|p| {
            [
                finite_or_zero(p[0]) as f64,
                finite_or_zero(p[1]) as f64,
                finite_or_zero(p[2]) as f64,
                finite_or_zero(p[3]) as f64,
            ]
        })
        .collect();
    let to_image = |px: &[[f64; 4]]| -> Image {
        Image::new(
            w,
            h,
            px.iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32])
                .collect(),
        )
    };
    if s.iterations == 0 || s.mix == 0.0 {
        return to_image(&base);
    }
    let gray: Vec<f32> = base
        .iter()
        .map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32)
        .collect();
    let d = diffusion_tensor(&gray, w, h, &s, workers);
    // Deinterleave the tensor into component planes, once:
    // the step's flux passes stream them unit-stride.
    let mut dplanes: [Vec<f32>; 3] = [vec![0.0; w * h], vec![0.0; w * h], vec![0.0; w * h]];
    for (i, c) in d.iter().enumerate() {
        dplanes[0][i] = c[0];
        dplanes[1][i] = c[1];
        dplanes[2][i] = c[2];
    }
    // Premultiplied working planes, clamped into the
    // prototype's [0, 1] working range.
    let mut planes: [Vec<f32>; 4] = [
        vec![0.0; w * h],
        vec![0.0; w * h],
        vec![0.0; w * h],
        vec![0.0; w * h],
    ];
    for (i, p) in base.iter().enumerate() {
        let a = (p[3] as f32).clamp(0.0, 1.0);
        planes[0][i] = (p[0] as f32 * a).clamp(0.0, 1.0);
        planes[1][i] = (p[1] as f32 * a).clamp(0.0, 1.0);
        planes[2][i] = (p[2] as f32 * a).clamp(0.0, 1.0);
        planes[3][i] = a;
    }
    // Ping-pong buffers, allocated once for all iterations.
    let mut scratch: [Vec<f32>; 4] = [
        vec![0.0; w * h],
        vec![0.0; w * h],
        vec![0.0; w * h],
        vec![0.0; w * h],
    ];
    // A plane whose every value is equal has zero flux
    // everywhere — forward differences of equal neighbours
    // are exactly zero — so every step maps it to itself,
    // the [0, 1] clamp included (the working planes are
    // built inside [0, 1]). Such a plane never changes, so
    // it is stepped zero times instead of `iterations`
    // times, with a bit-identical result. The common case
    // is the alpha plane of opaque input (a constant 1).
    let active: [bool; 4] = std::array::from_fn(|p| planes[p].iter().any(|&v| v != planes[p][0]));
    for _ in 0..s.iterations {
        ced_step_all(
            &planes,
            &active,
            &dplanes,
            w,
            h,
            s.dt as f32,
            workers,
            &mut scratch,
        );
        for p in 0..4 {
            if active[p] {
                std::mem::swap(&mut planes[p], &mut scratch[p]);
            }
        }
    }
    // Un-premultiply and mix with the input, in straight
    // space, alpha included.
    let m = s.mix;
    let out: Vec<[f64; 4]> = base
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let a = planes[3][i] as f64;
            let straight = if a > 1e-9 {
                [
                    planes[0][i] as f64 / a,
                    planes[1][i] as f64 / a,
                    planes[2][i] as f64 / a,
                ]
            } else {
                [0.0; 3]
            };
            [
                b[0] * (1.0 - m) + straight[0].clamp(0.0, 1.0) * m,
                b[1] * (1.0 - m) + straight[1].clamp(0.0, 1.0) * m,
                b[2] * (1.0 - m) + straight[2].clamp(0.0, 1.0) * m,
                b[3] * (1.0 - m) + a * m,
            ]
        })
        .collect();
    to_image(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push(f(x, y));
            }
        }
        Image::new(w, h, pixels)
    }

    /// A busy deterministic test image: gradient, sharp colour
    /// blocks, noise, a translucent band.
    fn busy(w: usize, h: usize) -> Image {
        image(w, h, |x, y| {
            let n = ((x * 73856093) ^ (y * 19349663)) as f32;
            let noise = (n % 997.0) / 997.0;
            [
                x as f32 / w as f32 * 0.8 + noise * 0.2,
                y as f32 / h as f32,
                if (x / 8 + y / 8) % 2 == 0 { 0.9 } else { 0.1 },
                if y > h * 3 / 4 { 0.5 } else { 1.0 },
            ]
        })
    }

    #[test]
    fn defaults_are_the_prototypes() {
        let d = Settings::default();
        assert_eq!(d.iterations, 250);
        assert_eq!(d.dt, 0.15);
        assert_eq!(d.coherence, 1e-3);
        assert_eq!(d.min_diffusion, 1e-3);
        assert_eq!(d.sigma, 1.0);
        assert_eq!(d.rho, 4.0);
        assert_eq!(d.mix, 1.0);
    }

    #[test]
    fn sanitize_clamps_and_replaces_non_finite() {
        let s = Settings {
            iterations: 5000,
            dt: f64::NAN,
            coherence: -1.0,
            min_diffusion: 2.0,
            sigma: f64::INFINITY,
            rho: -3.0,
            mix: 1.5,
        }
        .sanitized();
        assert_eq!(s.iterations, ITERATIONS_MAX);
        assert_eq!(s.dt, Settings::default().dt);
        assert_eq!(s.coherence, 0.0);
        assert_eq!(s.min_diffusion, ALPHA_MAX);
        assert_eq!(s.sigma, Settings::default().sigma);
        assert_eq!(s.rho, 0.0);
        assert_eq!(s.mix, 1.0);
    }

    #[test]
    fn flat_image_is_unchanged() {
        // A constant field has no gradients: the tensor is
        // isotropic-tiny and every flux is zero.
        let img = image(24, 16, |_, _| [0.3, 0.55, 0.8, 1.0]);
        let out = render(Settings::default(), &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn zero_iterations_and_zero_mix_are_identity() {
        let img = busy(32, 24);
        let s0 = Settings {
            iterations: 0,
            ..Settings::default()
        };
        assert_eq!(render(s0, &img).pixels, img.pixels);
        let sm = Settings {
            mix: 0.0,
            ..Settings::default()
        };
        assert_eq!(render(sm, &img).pixels, img.pixels);
    }

    #[test]
    fn diffusion_flows_along_structure() {
        // A thin dark line (the strongest coherent structure a
        // still offers) with a bright dot on it. With the
        // prototype's C = 1e-3 the along-structure eigenvalue
        // rises above alpha only on strong structures like
        // this one — on animeA, lambda2 > 0.1 on 0.84 % of
        // pixels (measured with the prototype) — so the flow
        // is real but gentle: the dot's peak falls and its
        // mass travels along the line, while across the line
        // nothing moves at all. Thresholds are the prototype's
        // own numbers on this image (dot 0.9 -> 0.861, line
        // 0.15 -> 0.1603 at +-4 along, background exact).
        let img = image(48, 32, |x, y| {
            let mut v = 0.85;
            if (23..25).contains(&x) {
                v = 0.15;
            }
            if x == 23 && y == 8 {
                v = 0.9;
            }
            [v, v, v, 1.0]
        });
        let s = Settings {
            iterations: 100,
            ..Settings::default()
        };
        let out = render(s, &img);
        let px = |x: usize, y: usize| out.pixels[y * 48 + x][0];
        // Along the line the dot's mass arrived.
        assert!(px(23, 4) > 0.155, "no flow along: {}", px(23, 4));
        assert!(px(23, 12) > 0.155, "no flow along: {}", px(23, 12));
        // The dot's own peak fell.
        assert!(px(23, 8) < 0.88, "dot did not spread: {}", px(23, 8));
        // Across the line, the background is untouched.
        assert!(
            (px(20, 8) - 0.85).abs() < 0.002,
            "flow leaked: {}",
            px(20, 8)
        );
        assert!(
            (px(27, 8) - 0.85).abs() < 0.002,
            "flow leaked: {}",
            px(27, 8)
        );
    }

    #[test]
    fn hard_edge_does_not_bleed() {
        // Two flat halves with a vertical edge: the edge is a
        // coherent structure, diffusion runs vertically along
        // it (a no-op on constant columns) and only alpha =
        // 0.001 leaks across, so the columns next to the edge
        // stay on their own side.
        let img = image(32, 24, |x, _| {
            if x < 16 {
                [0.5, 0.5, 0.5, 1.0]
            } else {
                [0.1, 0.1, 0.1, 1.0]
            }
        });
        let s = Settings {
            iterations: 100,
            ..Settings::default()
        };
        let out = render(s, &img);
        for y in 0..24 {
            assert!(out.pixels[y * 32 + 15][0] > 0.48, "edge bled at y={y}");
            assert!(out.pixels[y * 32 + 16][0] < 0.12, "edge bled at y={y}");
        }
    }

    #[test]
    fn hidden_colour_never_leaks() {
        // Fully transparent, with loud hidden colour: the
        // premultiplied working planes are all zero, so the
        // output is transparent black whatever the tensor says.
        let img = image(16, 16, |_, _| [1.0, 0.0, 0.0, 0.0]);
        let out = render(Settings::default(), &img);
        for p in &out.pixels {
            assert_eq!(*p, [0.0, 0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn non_finite_input_stays_finite() {
        let img = image(8, 8, |x, y| {
            if (x + y) % 3 == 0 {
                [f32::NAN, f32::INFINITY, -1.0, 1.0]
            } else {
                [0.5, 0.25, 0.75, 1.0]
            }
        });
        let out = render(Settings::default(), &img);
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "non-finite output {p:?}");
        }
    }

    #[test]
    fn worker_count_does_not_change_the_result() {
        let img = busy(64, 48);
        let a = render_with_workers(Settings::default(), &img, 1);
        let b = render_with_workers(Settings::default(), &img, 4);
        assert_eq!(a.pixels, b.pixels);
    }

    #[test]
    fn region_is_a_crop_of_the_full_render() {
        let img = busy(40, 30);
        let full = render(Settings::default(), &img);
        let region = Region {
            x: 5,
            y: 4,
            width: 20,
            height: 12,
        };
        let part = render_region_at(Settings::default(), &img, region, (0, 0));
        assert_eq!(part.pixels, full.crop(region).pixels);
    }

    #[test]
    fn kernel_matches_scipy_radius_rule() {
        // sigma = 1: radius int(4.5) = 4, 9 taps, symmetric,
        // normalised; sigma = 4: radius int(16.5) = 16.
        let k = gaussian_kernel(1.0);
        assert_eq!(k.len(), 9);
        assert!((k.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        for i in 0..9 {
            assert_eq!(k[i], k[8 - i]);
        }
        assert_eq!(gaussian_kernel(4.0).len(), 33);
        assert_eq!(gaussian_kernel(0.0), vec![1.0]);
    }
}
