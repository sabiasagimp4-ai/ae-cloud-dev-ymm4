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
    for_each_row_range, new_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::pool;
use ae_plugin_kit::separable::{convolve_map, convolve_spans};
use ae_plugin_kit::simd::with_avx2;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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

/// Memory whose parts are used by different threads.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
// SAFETY: the users touch disjoint parts at any one time.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    /// # Safety
    /// `i` must be inside the allocation.
    unsafe fn at(&self, i: usize) -> *mut f32 {
        self.0.add(i)
    }
}

/// The products `[gx gx, gx gy, gy gy]` of the pixels of row `y` from `x0`
/// on, with `np.gradient`'s derivatives (edge_order = 1) of the plane `f`:
/// central differences in the interior, one-sided at the edges, 0 along an
/// axis of length 1.
#[inline(always)]
fn gradient_products(f: &[f32], w: usize, h: usize, y: usize, x0: usize, out: &mut [[f32; 3]]) {
    let product = |gx: f32, gy: f32| [gx * gx, gx * gy, gy * gy];
    let row = &f[y * w..(y + 1) * w];
    let up = &f[y.saturating_sub(1) * w..][..w];
    let down = &f[(y + 1).min(h - 1) * w..][..w];
    let one_sided_y = y == 0 || y == h - 1;
    let gy = |x: usize| {
        if h == 1 {
            0.0
        } else if one_sided_y {
            down[x] - up[x]
        } else {
            0.5 * (down[x] - up[x])
        }
    };
    let edge = |x: usize| {
        let gx = if w == 1 {
            0.0
        } else if x == 0 {
            row[1] - row[0]
        } else {
            row[w - 1] - row[w - 2]
        };
        product(gx, gy(x))
    };
    let (mut x0, mut out) = (x0, out);
    if x0 == 0 && !out.is_empty() {
        out[0] = edge(0);
        (x0, out) = (1, &mut out[1..]);
    }
    let n = out.len();
    if n > 0 && x0 + n == w {
        out[n - 1] = edge(w - 1);
        out = &mut out[..n - 1];
    }
    let n = out.len();
    if n == 0 {
        return;
    }
    let (next, last) = (&row[x0 + 1..][..n], &row[x0 - 1..][..n]);
    let (up, down) = (&up[x0..][..n], &down[x0..][..n]);
    // 0 - 0 = 0 where h is 1: both rows are the same one.
    if one_sided_y {
        for i in 0..n {
            out[i] = product(0.5 * (next[i] - last[i]), down[i] - up[i]);
        }
    } else {
        for i in 0..n {
            out[i] = product(0.5 * (next[i] - last[i]), 0.5 * (down[i] - up[i]));
        }
    }
}

/// The diffusion tensor `[dxx, dxy, dyy]` of a smoothed structure tensor
/// `[a, b, c]`, formula for formula the prototype's `_diffusion_tensor`.
fn tensor_of([a, b, c]: [f32; 3], s: &Settings) -> [f32; 3] {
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
    [
        lam1 * ct * ct + lam2 * st * st,
        (lam1 - lam2) * ct * st,
        lam1 * st * st + lam2 * ct * ct,
    ]
}

/// [`tensor_of`] every pixel of `j`, written from `d[c]` on.
///
/// # Safety
/// The three planes must have room for `j.len()` values.
unsafe fn tensor_span(j: &[[f32; 3]], s: &Settings, d: [*mut f32; 3]) {
    #[cfg(target_arch = "x86_64")]
    let done = if ae_detmath::x4::available() {
        avx2::tensor_span(j, s, d)
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (i, j) in j.iter().enumerate().skip(done) {
        let t = tensor_of(*j, s);
        for (d, t) in d.iter().zip(t) {
            d.add(i).write(t);
        }
    }
}

/// The diffusion tensor field as the planes `dxx, dxy, dyy`,
/// from the structure tensor of `gray` (the prototype's
/// `_structure_tensor` + `_diffusion_tensor`). The field is
/// blurred and stored in f32; the per-pixel eigen
/// decomposition's transcendentals (`exp`, `atan2`,
/// `sin`/`cos`) are evaluated in f64 through `ae_detmath` on
/// the cast-up f32 values, so the field is platform-identical
/// (see the module's Precision note).
fn diffusion_tensor(
    gray: Vec<f32>,
    w: usize,
    h: usize,
    s: &Settings,
    workers: usize,
) -> [Vec<f32>; 3] {
    let kernel = gaussian_kernel_f32(s.sigma);
    let smooth = if kernel.len() == 1 {
        gray
    } else {
        // SAFETY: floats.
        unsafe { convolve_map(w, h, &kernel, workers, |i| [gray[i]], |[v]| v) }
    };
    let mut d: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(w * h));
    let to = [0, 1, 2].map(|c| Shared(d[c].as_mut_ptr()));
    let fill = |y: usize, x: usize, out: &mut [[f32; 3]]| {
        #[cfg(target_arch = "x86_64")]
        if ae_detmath::x4::available() {
            // SAFETY: AVX2 is present.
            return unsafe { avx2::gradient_products(&smooth, w, h, y, x, out) };
        }
        gradient_products(&smooth, w, h, y, x, out);
    };
    let emit = |y: usize, x: usize, j: &[[f32; 3]]| {
        // SAFETY: inside the planes; every pixel is written once.
        unsafe { tensor_span(j, s, to.map(|t| t.at(y * w + x))) }
    };
    let kernel = gaussian_kernel_f32(s.rho);
    if kernel.len() == 1 {
        for_each_row_range(h, workers, |rows| {
            let mut j = vec![[0.0f32; 3]; w];
            for y in rows {
                fill(y, 0, &mut j);
                emit(y, 0, &j);
            }
        });
    } else {
        convolve_spans(w, h, &kernel, workers, fill, emit);
    }
    for d in &mut d {
        // SAFETY: every pixel was written.
        unsafe { d.set_len(w * h) };
    }
    d
}

/// Steps computed per visit of a tile (see [`diffuse`]).
const BLOCK: usize = 16;

/// `iterations` explicit steps of the prototype's scheme on
/// every active plane, in place: forward differences put the
/// flux on half-grid points, backward differences take its
/// divergence; the "flux from outside the frame" is zero,
/// exactly as the prototype's zero-initialised difference
/// arrays make it. Every step's result is clamped to [0, 1],
/// the prototype's per-iteration clamp.
///
/// A step of a row reads the row, the one below and the flux
/// of the one above, which is kept, so it can overwrite the
/// row. Sweeping the frame once per step would re-stream
/// planes and tensor from memory each time; instead blocks of
/// up to [`BLOCK`] steps run together: first every tile of rows
/// takes all steps, losing a row per step at each end it
/// shares with another tile, then the gaps between the tiles
/// are filled (split tiling). Each value is still the same
/// expression of the previous step's values, whatever the
/// tiles. Designed in
/// `blood/effects/82_coherence_diffusion/cohdiffusion.blood`.
fn diffuse(
    planes: &mut [Vec<f32>; 4],
    active: &[bool; 4],
    d: &[Vec<f32>; 3],
    (w, h): (usize, usize),
    dt: f32,
    iterations: usize,
    workers: usize,
) {
    let which: Vec<usize> = (0..4).filter(|&p| active[p]).collect();
    let n = which.len();
    if n == 0 {
        return;
    }
    let workers = workers.clamp(1, h);
    // A tile must be higher than two halves of gaps, and there
    // should be one for every thread.
    let block = BLOCK.min((h / workers).saturating_sub(2) / 2).max(1);
    let tiles = (h / (2 * block + 2)).clamp(1, workers);
    let edge = |i: usize| h * i / tiles;
    let u = planes.each_mut().map(|p| Shared(p.as_mut_ptr()));
    let size = block * w;
    // Per tile and plane: the flux below the tile and its first rows,
    // before each step. Both are written before they are read.
    let mut kept: Vec<f32> = Vec::with_capacity(tiles * n * size * 2);
    let kept = Shared(kept.as_mut_ptr());
    let run = |i: usize, k: usize, steps: usize, gap: bool| {
        let (top, bottom, lo, hi, dlo, dhi) = if gap {
            let e = edge(i + 1);
            (e - steps - 1, e + steps + 1, e - 1, e + 1, -1, 1)
        } else {
            let (a, b) = (edge(i), edge(i + 1));
            let (first, last) = (i == 0, i + 1 == tiles);
            let lo = if first { a } else { a + 1 };
            let hi = if last { b } else { b - 1 };
            (a, b, lo, hi, !first as isize, -(!last as isize))
        };
        debug_assert!(top <= lo && hi <= bottom && bottom <= h);
        // SAFETY: the tiles of a phase have no rows in common, and
        // neither have their parts of `kept`.
        unsafe {
            Tile {
                u: u[which[k]].0,
                d: [d[0].as_ptr(), d[1].as_ptr(), d[2].as_ptr()],
                fy: kept.at((i * n + k) * size),
                firsts: kept.at(((tiles + i + gap as usize) * n + k) * size),
                w,
                h,
                dt,
                steps,
                lo: lo as isize,
                hi: hi as isize,
                dlo,
                dhi,
            }
            .run()
        }
    };
    let mut left = iterations;
    while left > 0 {
        let steps = block.min(left);
        left -= steps;
        for (count, gap) in [(tiles, false), (tiles - 1, true)] {
            let next = AtomicUsize::new(0);
            pool::run(workers.min(count * n), &|_| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= count * n {
                    break;
                }
                run(i / n, i % n, steps, gap);
            });
        }
    }
}

/// `steps` steps of one plane on a tile that shrinks or grows by a row per
/// step at its ends: step s covers the rows `lo + s * dlo .. hi + s * dhi`.
struct Tile {
    u: *mut f32,
    d: [*const f32; 3],
    /// `steps` rows: the vertical flux of the last row computed in each
    /// step. A tile that shrinks at its top or begins with the frame's
    /// first row sets it, a gap takes it from the tile above.
    fy: *mut f32,
    /// `steps` rows: the tile's first row before each step. Written by a
    /// tile that shrinks at its top, read by the gap above it.
    firsts: *mut f32,
    w: usize,
    h: usize,
    dt: f32,
    steps: usize,
    lo: isize,
    hi: isize,
    dlo: isize,
    dhi: isize,
}

impl Tile {
    /// # Safety
    /// The pointers must be valid for these rows and no other thread may
    /// use them.
    unsafe fn run(&self) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            return avx2::run_tile(self);
        }
        self.sweep::<false>();
    }

    /// Runs the steps as a wave: each follows a row behind the step before
    /// it, two rows at a time, so that only about [`BLOCK`] rows are in use at
    /// any moment.
    #[inline(always)]
    unsafe fn sweep<const AVX2: bool>(&self) {
        let (w, n) = (self.w, self.steps as isize);
        let row = |y: isize| self.u.offset(y * w as isize);
        let d = |y: isize| self.d.map(|d| d.offset(y * w as isize));
        let first = |s: isize| self.lo + s * self.dlo;
        let last = |s: isize| self.hi + s * self.dhi;
        if self.lo == 0 {
            // No flux from outside the frame.
            std::ptr::write_bytes(self.fy, 0, w * self.steps);
        }
        let mut tmp = vec![0.0f32; if AVX2 { 0 } else { 2 * w + 1 }];
        let mut next: Vec<isize> = (0..n).map(first).collect();
        let mut front = self.lo;
        while next[self.steps - 1] < last(n - 1) || next[0] < last(0) {
            front += 2;
            for s in 0..n {
                // The step before has done the row below these.
                let end = last(s).min(front - s);
                let y = &mut next[s as usize];
                let fy = self.fy.offset(s * w as isize);
                let firsts = self.firsts.offset(s * w as isize);
                while *y < end {
                    if *y == first(s) && self.dlo > 0 {
                        std::ptr::copy_nonoverlapping(row(*y), firsts, w);
                        flux_down(row(*y - 1), row(*y), d(*y - 1), fy, w);
                    }
                    let rows = if AVX2 && *y + 2 <= end { 2 } else { 1 };
                    let below = *y + rows;
                    let below = if below == self.h as isize {
                        // The frame's last row: no difference, no flux.
                        row(below - 1)
                    } else if self.dhi > 0 && below == last(s) {
                        firsts
                    } else {
                        row(below)
                    };
                    #[cfg(target_arch = "x86_64")]
                    if AVX2 {
                        if rows == 2 {
                            avx2::step_rows::<2>(row(*y), below, d(*y), fy, w, self.dt);
                        } else {
                            avx2::step_rows::<1>(row(*y), below, d(*y), fy, w, self.dt);
                        }
                        *y += rows;
                        continue;
                    }
                    step_row(row(*y), below, d(*y), fy, w, self.dt, &mut tmp);
                    *y += 1;
                }
            }
        }
    }
}

/// The vertical flux of the row `u`, whose tensor rows are `d`.
///
/// # Safety
/// All pointers need `w` values; `fy` overlaps none of the others.
#[inline(always)]
unsafe fn flux_down(u: *const f32, below: *const f32, d: [*const f32; 3], fy: *mut f32, w: usize) {
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    let (u, below) = (from_raw_parts(u, w), from_raw_parts(below, w));
    let (dxy, dyy) = (from_raw_parts(d[1], w), from_raw_parts(d[2], w));
    let fy = from_raw_parts_mut(fy, w);
    for x in 0..w - 1 {
        fy[x] = dxy[x] * (u[x + 1] - u[x]) + dyy[x] * (below[x] - u[x]);
    }
    let x = w - 1;
    fy[x] = dxy[x] * 0.0 + dyy[x] * (below[x] - u[x]);
}

/// One step of the row `u` in place. `fy` holds the vertical flux of the
/// row above and receives this row's; `tmp` has room for `2 w + 1` values.
///
/// # Safety
/// All pointers need `w` values; `fy` overlaps none of the others.
unsafe fn step_row(
    u: *mut f32,
    below: *const f32,
    d: [*const f32; 3],
    fy: *mut f32,
    w: usize,
    dt: f32,
    tmp: &mut [f32],
) {
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    let (fx, dy) = tmp.split_at_mut(w + 1);
    let d = d.map(|d| from_raw_parts(d, w));
    let fy = from_raw_parts_mut(fy, w);
    {
        // `below` may be `u` itself.
        let (u, below) = (from_raw_parts(u, w), from_raw_parts(below, w));
        for x in 0..w {
            let ux = if x + 1 < w { u[x + 1] - u[x] } else { 0.0 };
            let uy = below[x] - u[x];
            let f = d[1][x] * ux + d[2][x] * uy;
            fx[x + 1] = d[0][x] * ux + d[1][x] * uy;
            dy[x] = f - fy[x];
            fy[x] = f;
        }
    }
    let u = from_raw_parts_mut(u, w);
    fx[0] = 0.0;
    for x in 0..w {
        u[x] = (u[x] + dt * ((fx[x + 1] - fx[x]) + dy[x])).clamp(0.0, 1.0);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Settings, Tile};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub fn gradient_products(
        f: &[f32],
        w: usize,
        h: usize,
        y: usize,
        x0: usize,
        out: &mut [[f32; 3]],
    ) {
        super::gradient_products(f, w, h, y, x0, out);
    }

    /// See [`Tile::run`].
    #[target_feature(enable = "avx2")]
    pub unsafe fn run_tile(tile: &Tile) {
        tile.sweep::<true>();
    }

    /// One step of `ROWS` rows from `u` on, in place; `below` is the row
    /// after them, `d` the first row's tensor. `fy` holds the vertical flux
    /// of the row above and receives the last row's.
    ///
    /// # Safety
    /// The pointers must be valid for these rows; `fy` overlaps no other.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn step_rows<const ROWS: usize>(
        u: *mut f32,
        below: *const f32,
        d: [*const f32; 3],
        fy: *mut f32,
        w: usize,
        dt: f32,
    ) {
        let load = |p: *const f32, x: usize| _mm256_loadu_ps(p.add(x));
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let vdt = _mm256_set1_ps(dt);
        // Lane i takes lane i - 1, lane 0 the last one.
        let turn = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        // The horizontal flux of the eight pixels before, turned.
        let mut before = [zero; ROWS];
        let mut x = 0;
        while x + 8 <= w {
            let end = x + 8 == w;
            let mut c = load(u, x);
            let mut above = load(fy, x);
            for r in 0..ROWS {
                let at = r * w + x;
                let next = if r + 1 < ROWS {
                    load(u, at + w)
                } else {
                    load(below, x)
                };
                let right = if end {
                    // The last difference is 0.
                    _mm256_permutevar8x32_ps(c, _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7))
                } else {
                    load(u, at + 1)
                };
                let ux = _mm256_sub_ps(right, c);
                let uy = _mm256_sub_ps(next, c);
                let xy = load(d[1], at);
                let fx = _mm256_add_ps(_mm256_mul_ps(load(d[0], at), ux), _mm256_mul_ps(xy, uy));
                let f = _mm256_add_ps(_mm256_mul_ps(xy, ux), _mm256_mul_ps(load(d[2], at), uy));
                let turned = _mm256_permutevar8x32_ps(fx, turn);
                let dx = _mm256_sub_ps(fx, _mm256_blend_ps::<1>(turned, before[r]));
                before[r] = turned;
                let div = _mm256_add_ps(dx, _mm256_sub_ps(f, above));
                above = f;
                let o = _mm256_add_ps(c, _mm256_mul_ps(vdt, div));
                // `clamp`: both return their second operand for NaN and
                // for zeros of either sign.
                _mm256_storeu_ps(u.add(at), _mm256_min_ps(one, _mm256_max_ps(zero, o)));
                c = next;
            }
            _mm256_storeu_ps(fy.add(x), above);
            x += 8;
        }
        let mut before = before.map(|v| _mm256_cvtss_f32(v));
        while x < w {
            for (r, before) in before.iter_mut().enumerate() {
                let at = r * w + x;
                let c = *u.add(at);
                let next = if r + 1 < ROWS {
                    *u.add(at + w)
                } else {
                    *below.add(x)
                };
                let ux = if x + 1 < w { *u.add(at + 1) - c } else { 0.0 };
                let uy = next - c;
                let fx = *d[0].add(at) * ux + *d[1].add(at) * uy;
                let f = *d[1].add(at) * ux + *d[2].add(at) * uy;
                let div = (fx - *before) + (f - *fy.add(x));
                *before = fx;
                *fy.add(x) = f;
                *u.add(at) = (c + dt * div).clamp(0.0, 1.0);
            }
            x += 1;
        }
    }

    /// [`super::tensor_of`] four values at a time.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn tensor4(a: __m128, b: __m128, c: __m128, s: &Settings) -> [__m128; 3] {
        use ae_detmath::x4::avx2 as det;
        let set = |v: f64| _mm256_set1_pd(v);
        let amc = _mm_sub_ps(a, c);
        let disc = _mm_add_ps(
            _mm_mul_ps(amc, amc),
            _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(4.0), b), b),
        );
        let disc = _mm256_cvtps_pd(_mm_sqrt_ps(_mm_max_ps(disc, _mm_setzero_ps())));
        let kappa = _mm256_max_pd(_mm256_mul_pd(disc, disc), set(1e-12));
        let e = _mm256_div_pd(set(-s.coherence), kappa);
        // Flat areas: exp is 0 there, without its slow path.
        let none = _mm256_cmp_pd::<_CMP_LT_OQ>(e, set(-745.2));
        let e = det::exp(_mm256_andnot_pd(none, e));
        let e = _mm256_andnot_pd(none, e);
        let lam1 = s.min_diffusion;
        let lam2 = _mm256_add_pd(set(lam1), _mm256_mul_pd(set(1.0 - lam1), e));
        let y = _mm256_mul_pd(set(2.0), _mm256_cvtps_pd(b));
        let x = _mm256_sub_pd(_mm256_cvtps_pd(a), _mm256_cvtps_pd(c));
        let theta = _mm256_mul_pd(set(0.5), det::atan2(y, x));
        let (st, ct) = det::sin_cos(theta);
        let (lam1, lam2) = (_mm_set1_ps(lam1 as f32), _mm256_cvtpd_ps(lam2));
        let (st, ct) = (_mm256_cvtpd_ps(st), _mm256_cvtpd_ps(ct));
        let squares = |p: __m128, q: __m128| {
            _mm_add_ps(
                _mm_mul_ps(_mm_mul_ps(lam1, p), p),
                _mm_mul_ps(_mm_mul_ps(lam2, q), q),
            )
        };
        [
            squares(ct, st),
            _mm_mul_ps(_mm_mul_ps(_mm_sub_ps(lam1, lam2), ct), st),
            squares(st, ct),
        ]
    }

    /// See [`super::tensor_span`]; returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub unsafe fn tensor_span(j: &[[f32; 3]], s: &Settings, d: [*mut f32; 3]) -> usize {
        let n = j.len() / 4 * 4;
        for i in (0..n).step_by(4) {
            let p = j.as_ptr().add(i) as *const f32;
            // a0 b0 c0 a1 | b1 c1 a2 b2 | c2 a3 b3 c3
            let (u, v, w) = (
                _mm_loadu_ps(p),
                _mm_loadu_ps(p.add(4)),
                _mm_loadu_ps(p.add(8)),
            );
            let a23 = _mm_shuffle_ps::<0b01_01_10_10>(v, w); // a2 a2 a3 a3
            let a = _mm_shuffle_ps::<0b10_00_11_00>(u, a23);
            let b01 = _mm_shuffle_ps::<0b00_00_01_01>(u, v); // b0 b0 b1 b1
            let b23 = _mm_shuffle_ps::<0b10_10_11_11>(v, w); // b2 b2 b3 b3
            let b = _mm_shuffle_ps::<0b10_00_10_00>(b01, b23);
            let c01 = _mm_shuffle_ps::<0b01_01_10_10>(u, v); // c0 c0 c1 c1
            let c = _mm_shuffle_ps::<0b11_00_10_00>(c01, w);
            let t = tensor4(a, b, c, s);
            for (d, t) in d.iter().zip(t) {
                _mm_storeu_ps(d.add(i), t);
            }
        }
        n
    }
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

/// Rows handed out at a time by the passes over whole pixels.
const ROWS: usize = 16;

fn render_inner(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return Image::new(w, h, Vec::new());
    }
    // The sanitised input is the mix target and the source of
    // the luminance field.
    let base = |i: usize| input.pixels[i].map(finite_or_zero);
    if s.iterations == 0 || s.mix == 0.0 {
        // SAFETY: every pixel is written.
        let out = unsafe {
            new_rows(w * h, w, ROWS, workers, |y0, rows| {
                for (o, p) in rows.iter_mut().zip(&input.pixels[y0 * w..]) {
                    *o = p.map(finite_or_zero);
                }
            })
        };
        return Image::new(w, h, out);
    }
    // Premultiplied working planes, clamped into the
    // prototype's [0, 1] working range.
    let premultiplied = |p: [f32; 4]| {
        let a = p[3].clamp(0.0, 1.0);
        [
            (p[0] * a).clamp(0.0, 1.0),
            (p[1] * a).clamp(0.0, 1.0),
            (p[2] * a).clamp(0.0, 1.0),
            a,
        ]
    };
    let first = premultiplied(base(0));
    // A plane whose every value is equal has zero flux
    // everywhere — forward differences of equal neighbours
    // are exactly zero — so every step maps it to itself,
    // the [0, 1] clamp included (the working planes are
    // built inside [0, 1]). Such a plane never changes, so
    // it is stepped zero times instead of `iterations`
    // times, with a bit-identical result. The common case
    // is the alpha plane of opaque input (a constant 1).
    let varies: [AtomicBool; 4] = Default::default();
    let mut planes: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(w * h));
    let to = planes.each_mut().map(|p| Shared(p.as_mut_ptr()));
    // SAFETY: every pixel is written, those of the planes too.
    let gray: Vec<f32> = unsafe {
        new_rows(w * h, w, ROWS, workers, |y0, rows| {
            with_avx2(
                #[inline(always)]
                || {
                    let mut differs = [false; 4];
                    for (x, o) in rows.iter_mut().enumerate() {
                        let p = base(y0 * w + x);
                        *o = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                        let v = premultiplied(p);
                        for c in 0..4 {
                            to[c].at(y0 * w + x).write(v[c]);
                            differs[c] |= v[c] != first[c];
                        }
                    }
                    for (v, d) in varies.iter().zip(differs) {
                        v.fetch_or(d, Ordering::Relaxed);
                    }
                },
            )
        })
    };
    for p in &mut planes {
        // SAFETY: see above.
        unsafe { p.set_len(w * h) };
    }
    let active = varies.map(AtomicBool::into_inner);
    let d = diffusion_tensor(gray, w, h, &s, workers);
    let iterations = s.iterations as usize;
    diffuse(
        &mut planes,
        &active,
        &d,
        (w, h),
        s.dt as f32,
        iterations,
        workers,
    );
    drop(d);
    // Un-premultiply and mix with the input, in straight
    // space, alpha included.
    let m = s.mix;
    // SAFETY: every pixel is written.
    let out = unsafe {
        new_rows(w * h, w, ROWS, workers, |y0, rows| {
            with_avx2(
                #[inline(always)]
                || {
                    let n = rows.len();
                    let at = y0 * w;
                    let input = &input.pixels[at..][..n];
                    let u = planes.each_ref().map(|p| &p[at..][..n]);
                    for i in 0..n {
                        let b = input[i].map(finite_or_zero).map(f64::from);
                        let a = u[3][i] as f64;
                        let some = a > 1e-9;
                        let straight = |c: usize| {
                            let v = u[c][i] as f64 / a;
                            (if some { v } else { 0.0 }).clamp(0.0, 1.0)
                        };
                        rows[i] = [
                            (b[0] * (1.0 - m) + straight(0) * m) as f32,
                            (b[1] * (1.0 - m) + straight(1) * m) as f32,
                            (b[2] * (1.0 - m) + straight(2) * m) as f32,
                            (b[3] * (1.0 - m) + a * m) as f32,
                        ];
                    }
                },
            )
        })
    };
    Image::new(w, h, out)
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
