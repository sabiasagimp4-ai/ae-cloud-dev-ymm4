//! AoHue: an illustration-style pseudo ambient occlusion — wherever
//! line art / contours are dense, the local colour's OKLab chroma is
//! lifted, on the theory that lines gather where a surface dents.
//! No depth or geometry is estimated; flat regions pass through
//! unchanged. A faithful Rust port of the author's own `Sa_aohue`
//! (After Effects, C++ `src/core.h` + `src/Sa_aohue.cpp`), current
//! release, which is the Line Art pipeline only (the old MoGe-2 /
//! Depth Anything paths were removed upstream and are not revived).
//! Host independent (straight, normalized RGBA) so it can be unit
//! tested and previewed without After Effects.
//!
//! The pipeline, step for step as in `core.h`:
//! - the field: OKLab `L` of the input (decoded per `RGB Encoding`;
//!   sRGB mode clamps the straight colour to 0..1 first, Linear
//!   mode feeds it raw), plus a validity plane = the pixel alpha.
//! - line detection: `dog = disc(1.0) - disc(1.6)`, two exact
//!   anti-aliased disc averages (validity-weighted, edge pixels
//!   replicated), binarized at `Line Threshold * 0.03` (`Invert
//!   Lines` picks the gradient's sign). **Quirk kept on purpose:**
//!   the radius-1 disc degenerates to the centre tap alone (its
//!   neighbours get AA weight 0), so this is a fixed 3x3 high-pass
//!   `L - pillbox(1.6)`, not a real DoG — upstream
//!   `docs/KNOWN_ISSUES.md` 1-1 measured it, and "fixing" it would
//!   change the look.
//! - the cavity: the binary mask blurred by three valid-weighted
//!   box passes per axis at `r = max(1, round(Radius / sqrt(3)))`
//!   (prefix sums, window truncated at the edges — a different
//!   boundary rule from the disc stage, also kept), then a gamma
//!   `mask^(1 / Contrast)`. **Quirk kept:** the integer rounding
//!   makes Radius 1..2.59 all produce the same blur (KNOWN_ISSUES
//!   2-1).
//! - composite: per pixel, the OKLab chroma gain is binary-searched
//!   (always 12 iterations, so the applied gain lands a hair below
//!   the `1 + Amount * mask` target — KNOWN_ISSUES 3-3, kept) for
//!   the largest gain whose result stays in gamut; pixels outside
//!   the SDR gamut, with alpha 0, or with mask 0 pass through
//!   verbatim. `Output Mode` can instead show the mask itself
//!   (`Lines`) or its inverse (`Lines Inverted`).
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN
//! is 0; alpha clipped to 0..1). The alpha doubles as the validity
//! plane, exactly as the original builds it from the premultiplied
//! source's alpha. Colour is not clipped.
//!
//! A partial render computes the whole layer and crops it (the
//! plug-in asks AE for the whole layer), so it is bit-identical to
//! the full render by construction. Radius is in rendered pixels
//! and is not scaled by the host's downsampling (the original does
//! not scale it either — KNOWN_ISSUES 2-6).
//!
//! Determinism: transcendentals go through `ae_detmath` (cbrt as
//! `pow_signed(x, 1/3)`, the gamma as `pow`) and the shared sRGB
//! pair in `ae_plugin_kit::imaging` (also `ae_detmath` based), so
//! the preview and the .aex agree bit for bit. Everything else is
//! f32 arithmetic in a fixed order: the box passes accumulate
//! prefix sums in the original's order, and every parallel stage
//! computes each output element independently of the chunking.

// The OKLab constants are quoted verbatim from the original C++
// (their decimal digits exceed f32 precision on purpose), and the
// popup label tables follow the other tracks' `'static` style.
#![allow(
    clippy::needless_range_loop,
    clippy::excessive_precision,
    clippy::redundant_static_lifetimes
)]

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::{is_opaque, to_u8};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::{linear_to_srgb_slice, srgb_to_linear_slice};
use ae_plugin_kit::parallel::{
    for_each_row_range, new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use std::sync::OnceLock;

/// Smallest Amount (the AE slider's valid range is 0..400 %).
pub const MIN_AMOUNT: f32 = 0.0;

/// Largest Amount.
pub const MAX_AMOUNT: f32 = 10.0;

/// Smallest Radius in pixels (the cavity blur spread).
pub const MIN_RADIUS: f32 = 0.0;

/// Largest Radius.
pub const MAX_RADIUS: f32 = 512.0;

/// Smallest Contrast (the cavity gamma is `1 / Contrast`).
pub const MIN_CONTRAST: f32 = 0.1;

/// Largest Contrast.
pub const MAX_CONTRAST: f32 = 10.0;

/// The slider's range end for Contrast (larger values can be typed in).
pub const SLIDER_MAX_CONTRAST: f32 = 4.0;

/// The `Line Threshold` slider (0..100 %) maps to a DoG cutoff of
/// `fraction * LINE_THRESHOLD_SCALE` (0..0.03 in the original).
pub const LINE_THRESHOLD_SCALE: f32 = 0.03;

/// Gamut binary-search iterations in the composite (the original
/// always runs all 12, even when the target gain is in gamut).
pub const GAMUT_SEARCH_STEPS: usize = 12;

/// What the plug-in outputs. Discriminants are the 1-based AE
/// popup values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    /// The chroma-boosted image.
    Composite = 1,
    /// The cavity mask itself, inverted (white where there are no
    /// lines) — the original's debug view.
    Lines = 2,
    /// The cavity mask itself.
    LinesInverted = 3,
}

impl OutputMode {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 3] = ["Composite", "Lines", "Lines Inverted"];

    /// The default popup value.
    pub const DEFAULT: Self = OutputMode::Composite;

    /// From a 1-based AE popup value; anything else is the default.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => OutputMode::Lines,
            3 => OutputMode::LinesInverted,
            _ => OutputMode::Composite,
        }
    }
}

/// RGB Encoding popup labels in AE order (1 = sRGB, 2 = Linear sRGB).
pub const ENCODING_LABELS: [&'static str; 2] = ["sRGB", "Linear sRGB"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Chroma gain scale as a fraction (AE slider percent / 100):
    /// the target gain is `1 + amount * mask`.
    pub amount: f32,
    /// Cavity blur spread in pixels.
    pub radius: f32,
    /// Cavity gamma divisor: the mask is raised to `1 / contrast`.
    pub contrast: f32,
    /// Composite / Lines / Lines Inverted.
    pub output_mode: OutputMode,
    /// Detect the bright side of a gradient instead of the dark
    /// side.
    pub invert_lines: bool,
    /// Line Threshold as a fraction (AE slider percent / 100); the
    /// DoG cutoff is `line_threshold * 0.03`.
    pub line_threshold: f32,
    /// RGB Encoding: false = sRGB (decode before OKLab, encode
    /// after), true = Linear sRGB (the stored values are linear).
    pub linear: bool,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        Self {
            amount: 1.0,
            radius: 24.0,
            contrast: 1.0,
            output_mode: OutputMode::Composite,
            invert_lines: false,
            line_threshold: 0.5,
            linear: false,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to the
    /// defaults.
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            amount: keep(self.amount, MIN_AMOUNT, MAX_AMOUNT, d.amount),
            radius: keep(self.radius, MIN_RADIUS, MAX_RADIUS, d.radius),
            contrast: keep(self.contrast, MIN_CONTRAST, MAX_CONTRAST, d.contrast),
            output_mode: self.output_mode,
            invert_lines: self.invert_lines,
            line_threshold: keep(self.line_threshold, 0.0, 1.0, d.line_threshold),
            linear: self.linear,
        }
    }
}

// ---------------------------------------------------------------------------
// Colour (core.h: unit / toLab / fromLab / gamut / chroma)

/// The original's `unit`: clamp to 0..1, non-finite is 0.
#[inline(always)]
fn unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Deterministic cube root (the original's `std::cbrt`): the odd
/// extension of `ae_detmath::pow`, so negative LMS values (from
/// out-of-gamut linear colours) keep their sign.
fn cbrt(v: f32) -> f32 {
    ae_detmath::pow_signed(v as f64, 1.0 / 3.0) as f32
}

/// Linear sRGB -> OKLab (the original's constants).
fn to_lab(c: [f32; 3]) -> [f32; 3] {
    let l = cbrt(0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2]);
    let m = cbrt(0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2]);
    let s = cbrt(0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2]);
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

/// OKLab -> linear sRGB (the original's constants).
fn from_lab(c: [f32; 3]) -> [f32; 3] {
    let l = c[0] + 0.3963377774 * c[1] + 0.2158037573 * c[2];
    let m = c[0] - 0.1055613458 * c[1] - 0.0638541728 * c[2];
    let s = c[0] - 0.0894841775 * c[1] - 1.2914855480 * c[2];
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

/// All channels inside 0..1 (NaN fails, as in the original).
fn gamut(rgb: [f32; 3]) -> bool {
    rgb.iter().all(|&v| (0.0..=1.0).contains(&v))
}

/// The search of the original's `chroma`: the largest gain of the OKLab a/b
/// up to `hi` whose result stays in the SDR gamut, found by binary search.
/// 1 (exactly) when none is found.
fn largest_gain(lab: [f32; 3], mut hi: f32) -> f32 {
    let mut lo = 1.0f32;
    for _ in 0..GAMUT_SEARCH_STEPS {
        let g = (lo + hi) * 0.5;
        if gamut(from_lab([lab[0], lab[1] * g, lab[2] * g])) {
            lo = g;
        } else {
            hi = g;
        }
    }
    lo
}

// ---------------------------------------------------------------------------
// Line detection + cavity blur (core.h: discKernel / discAt /
// boxPassInto / fastBlurInPlace / lineArt)

#[derive(Clone, Copy, Debug)]
pub(crate) struct DiscTap {
    pub(crate) dx: i32,
    pub(crate) dy: i32,
    pub(crate) weight: f32,
}

/// The original's exact anti-aliased disc kernel: a tap survives
/// where the unit-disc coverage `(1 - sqrt(rn2)) * radius` is
/// positive. For radius 1.0 only the centre tap survives — the
/// documented degeneracy, kept.
pub(crate) fn disc_kernel(radius: f32) -> Vec<DiscTap> {
    let mut taps = Vec::new();
    let ir = radius.ceil() as i32;
    for dy in -ir..=ir {
        for dx in -ir..=ir {
            let rn2 = (dx * dx + dy * dy) as f32 / (radius * radius);
            if rn2 > 1.0 {
                continue;
            }
            let aa = ((1.0 - rn2.sqrt()) * radius).clamp(0.0, 1.0);
            if aa <= 0.0 {
                continue;
            }
            taps.push(DiscTap { dx, dy, weight: aa });
        }
    }
    taps
}

/// Defines a function whose loops are compiled twice, once with AVX2.
macro_rules! vectorised {
    ($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        fn $name($($arg: $ty),*) {
            #[inline(always)]
            fn body($($arg: $ty),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn body_avx2($($arg: $ty),*) {
                    body($($arg),*)
                }
                if ae_detmath::x4::available() {
                    // SAFETY: AVX2 is present.
                    return unsafe { body_avx2($($arg),*) };
                }
            }
            body($($arg),*)
        }
    };
}

/// Rows handed to a worker at once: whole groups of the box pass's eight.
const BLOCK: usize = 8;

vectorised! {
    /// Where row 1 of the padded rows `v` (above, here, below; pixel x at
    /// index x + 1) has a line: 1 in `out`, else 0.
    fn line_row(v: &[Vec<f32>; 3], valid: Option<&[Vec<f32>; 3]>, taps: &[DiscTap],
                threshold: f32, invert: bool, out: &mut [f32]) {
        const N: usize = 64;
        for (g, out) in out.chunks_mut(N).enumerate() {
            let (n, from) = (out.len(), g * N);
            if valid.is_none() {
                // The weights add up to the same everywhere.
                let mut total = 0.0f32;
                taps.iter().for_each(|tap| total += tap.weight);
                let here = &v[1][from + 1..][..n];
                let mut acc = [0.0f32; N];
                for tap in taps {
                    let v = &v[(tap.dy + 1) as usize][from + (tap.dx + 1) as usize..][..n];
                    for i in 0..n {
                        acc[i] += v[i] * tap.weight;
                    }
                }
                for i in 0..n {
                    let large = if total > 0.0 { acc[i] / total } else { here[i] };
                    let dog = here[i] - large;
                    let line = if invert { dog > threshold } else { dog < -threshold };
                    out[i] = if line { 1.0 } else { 0.0 };
                }
                continue;
            }
            let (mut acc, mut wsum) = ([0.0f32; N], [0.0f32; N]);
            for tap in taps {
                let at = from + (tap.dx + 1) as usize;
                let row = (tap.dy + 1) as usize;
                let v = &v[row][at..at + n];
                if let Some(valid) = valid {
                    let valid = &valid[row][at..at + n];
                    for i in 0..n {
                        let wgt = tap.weight * valid[i];
                        acc[i] += v[i] * wgt;
                        wsum[i] += wgt;
                    }
                }
            }
            let v = &v[1][from + 1..][..n];
            for i in 0..n {
                let here = valid.map_or(1.0, |valid| valid[1][from + 1 + i]);
                // The radius-1 disc is its centre tap alone, weight 1.
                let small = if here > 0.0 { v[i] * here / here } else { v[i] };
                let large = if wsum[i] > 0.0 { acc[i] / wsum[i] } else { v[i] };
                let dog = small - large;
                let line = if invert { dog > threshold } else { dog < -threshold };
                out[i] = if line && here > 0.0 { 1.0 } else { 0.0 };
            }
        }
    }
}

/// One horizontal axis of the valid-weighted box average, via
/// prefix sums in the original's order: O(w) per row regardless of
/// radius. The window truncates at the edges and the weights
/// renormalize (unlike the disc stage, which replicates edges).
/// Eight rows at a time, side by side: a prefix sum is serial along its row.
fn box_pass_h(v: &[f32], valid: Option<&[f32]>, w: usize, r: usize, workers: usize) -> Vec<f32> {
    let run = |y0: usize, chunk: &mut [f32]| {
        let mut sums = vec![[0.0f32; 8]; 2 * (w + 1)];
        let mut lines = vec![[0.0f32; 8]; 2 * w];
        for (k, out) in chunk.chunks_mut(8 * w).enumerate() {
            let from = (y0 + 8 * k) * w..(y0 + 8 * k) * w + out.len();
            let valid = valid.map(|valid| &valid[from.clone()]);
            box_rows(&v[from], valid, w, r, &mut sums, &mut lines, out);
        }
    };
    // SAFETY: every row is written.
    unsafe { new_rows(v.len(), w, BLOCK, workers, run) }
}

/// Up to eight rows of `w` values as columns, each side by side.
#[inline(always)]
fn rows_to_columns(rows: &[f32], w: usize, columns: &mut [[f32; 8]]) {
    #[allow(unused_mut)]
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if rows.len() == 8 * w && ae_detmath::x4::available() {
        done = w / 8 * 8;
        // SAFETY: AVX2 is present; whole 8x8 blocks.
        unsafe { transpose_avx2(rows, w, columns.as_flattened_mut(), 8, done, 8) };
    }
    for (row, values) in rows.chunks_exact(w).enumerate() {
        for x in done..w {
            columns[x][row] = values[x];
        }
    }
}

/// The inverse of [`rows_to_columns`].
#[inline(always)]
fn columns_to_rows(columns: &[[f32; 8]], w: usize, rows: &mut [f32]) {
    #[allow(unused_mut)]
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if rows.len() == 8 * w && ae_detmath::x4::available() {
        done = w / 8 * 8;
        // SAFETY: AVX2 is present; whole 8x8 blocks.
        unsafe { transpose_avx2(columns.as_flattened(), 8, rows, w, 8, done) };
    }
    for (row, values) in rows.chunks_exact_mut(w).enumerate() {
        for x in done..w {
            values[x] = columns[x][row];
        }
    }
}

/// `to[y * to_stride + x] = from[x * from_stride + y]` for y < `rows`
/// (of `to`), x < `columns`, one of them 8 and both multiples of it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn transpose_avx2(
    from: &[f32],
    from_stride: usize,
    to: &mut [f32],
    to_stride: usize,
    rows: usize,
    columns: usize,
) {
    use std::arch::x86_64::*;
    let columns = columns / 8 * 8;
    assert!(rows % 8 == 0 && rows <= from_stride && columns <= to_stride);
    if rows == 0 || columns == 0 {
        return;
    }
    assert!((columns - 1) * from_stride + rows <= from.len());
    assert!((rows - 1) * to_stride + columns <= to.len());
    for y in (0..rows).step_by(8) {
        for x in (0..columns).step_by(8) {
            // SAFETY: the 8x8 blocks at (x, y) are inside (checked above).
            unsafe {
                let load = |i: usize| _mm256_loadu_ps(from.as_ptr().add((x + i) * from_stride + y));
                let pair = |a: usize| {
                    let (p, q) = (load(a), load(a + 1));
                    (_mm256_unpacklo_ps(p, q), _mm256_unpackhi_ps(p, q))
                };
                let ((a0, a1), (b0, b1), (c0, c1), (d0, d1)) = (pair(0), pair(2), pair(4), pair(6));
                let four = |a: __m256, b: __m256| {
                    (
                        _mm256_shuffle_ps::<0x44>(a, b),
                        _mm256_shuffle_ps::<0xee>(a, b),
                    )
                };
                let ((e0, e1), (e2, e3)) = (four(a0, b0), four(a1, b1));
                let ((f0, f1), (f2, f3)) = (four(c0, d0), four(c1, d1));
                for (i, (e, f)) in [(e0, f0), (e1, f1), (e2, f2), (e3, f3)]
                    .into_iter()
                    .enumerate()
                {
                    let row = |i: usize| (y + i) * to_stride + x;
                    let low = _mm256_permute2f128_ps::<0x20>(e, f);
                    let high = _mm256_permute2f128_ps::<0x31>(e, f);
                    _mm256_storeu_ps(to.as_mut_ptr().add(row(i)), low);
                    _mm256_storeu_ps(to.as_mut_ptr().add(row(i + 4)), high);
                }
            }
        }
    }
}

vectorised! {
    /// The horizontal box average of up to eight rows. `sums` and `lines`
    /// are scratch: prefix sums and columns of the values, then of the
    /// weights.
    fn box_rows(v: &[f32], valid: Option<&[f32]>, w: usize, r: usize,
                sums: &mut [[f32; 8]], lines: &mut [[f32; 8]], out: &mut [f32]) {
        let (sum_v, sum_w) = sums.split_at_mut(w + 1);
        let (line, weights) = lines.split_at_mut(w);
        rows_to_columns(v, w, line);
        sum_v[0] = [0.0; 8];
        let mut acc = [0.0f32; 8];
        match valid {
            None => {
                for (sum, v) in sum_v[1..].iter_mut().zip(&*line) {
                    for i in 0..8 {
                        acc[i] += v[i];
                    }
                    *sum = acc;
                }
            }
            Some(valid) => {
                rows_to_columns(valid, w, weights);
                sum_w[0] = [0.0; 8];
                let mut acc_w = [0.0f32; 8];
                for x in 0..w {
                    for i in 0..8 {
                        acc[i] += line[x][i] * weights[x][i];
                        acc_w[i] += weights[x][i];
                    }
                    sum_v[x + 1] = acc;
                    sum_w[x + 1] = acc_w;
                }
            }
        }
        for x in 0..w {
            let (lo, hi) = (x.saturating_sub(r), (x + r).min(w - 1) + 1);
            let (a, b) = (&sum_v[lo], &sum_v[hi]);
            if valid.is_none() {
                // Weights of 1 add up exactly.
                let wsum = (hi - lo) as f32;
                for i in 0..8 {
                    line[x][i] = (b[i] - a[i]) / wsum;
                }
            } else {
                let (wa, wb) = (&sum_w[lo], &sum_w[hi]);
                for i in 0..8 {
                    let wsum = wb[i] - wa[i];
                    let mean = (b[i] - a[i]) / wsum;
                    line[x][i] = if wsum > 0.0 { mean } else { line[x][i] };
                }
            }
        }
        columns_to_rows(line, w, out);
    }
}

/// A buffer whose columns are written by several threads.
struct Columns(*mut f32);

// SAFETY: every thread writes columns of its own.
unsafe impl Sync for Columns {}

impl Columns {
    /// # Safety
    /// `at..at + n` is inside the buffer and nobody else uses it.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, at: usize, n: usize) -> &mut [f32] {
        // SAFETY: the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), n) }
    }
}

/// The vertical axis into `out`, columns shared between the workers. Each
/// column's prefix sum runs top to bottom in a fixed order. Only its values
/// at the two ends of the window are needed, so it runs twice, `2 r + 1`
/// rows apart, instead of being stored.
fn box_pass_v(
    v: &[f32],
    valid: Option<&[f32]>,
    out: &mut [f32],
    w: usize,
    r: usize,
    workers: usize,
) {
    const N: usize = 64;
    let h = v.len() / w;
    assert!(out.len() == v.len());
    let columns = Columns(out.as_mut_ptr());
    for_each_row_range(w.div_ceil(N), workers, |range| {
        let x = range.start * N..(range.end * N).min(w);
        let n = x.len();
        let row = |plane: &'_ [f32], y: usize| -> *const [f32] { &plane[y * w..][x.clone()] };
        // SAFETY: the slices above, only without their closure's lifetime.
        let row = |plane: &[f32], y: usize| unsafe { &*row(plane, y) };
        let mut sums = vec![0.0f32; 4 * n];
        let (values, weights) = sums.split_at_mut(2 * n);
        let ((lead, trail), (lead_w, trail_w)) = (values.split_at_mut(n), weights.split_at_mut(n));
        for y in 0..r.min(h) {
            accumulate(row(v, y), valid.map(|p| row(p, y)), lead, lead_w);
        }
        for y in 0..h {
            if y + r < h {
                let y = y + r;
                accumulate(row(v, y), valid.map(|p| row(p, y)), lead, lead_w);
            }
            if y > r {
                let y = y - r - 1;
                accumulate(row(v, y), valid.map(|p| row(p, y)), trail, trail_w);
            }
            let rows = (y + r).min(h - 1) + 1 - y.saturating_sub(r);
            // SAFETY: this range's columns of row y.
            let out = unsafe { columns.part(y * w + x.start, n) };
            let weights = valid.map(|_| (&*lead_w, &*trail_w));
            window(row(v, y), lead, trail, weights, rows as f32, out);
        }
    });
}

vectorised! {
    /// Adds a row to the column sums.
    fn accumulate(v: &[f32], valid: Option<&[f32]>, sum_v: &mut [f32], sum_w: &mut [f32]) {
        match valid {
            None => {
                for (sum, v) in sum_v.iter_mut().zip(v) {
                    *sum += v;
                }
            }
            Some(valid) => {
                for (((sum_v, sum_w), v), weight) in
                    sum_v.iter_mut().zip(sum_w).zip(v).zip(valid)
                {
                    *sum_v += v * weight;
                    *sum_w += weight;
                }
            }
        }
    }
}

vectorised! {
    /// The means between two prefix sums; `v` where there is no weight.
    /// Without weights every window holds `count` pixels.
    fn window(v: &[f32], lead: &[f32], trail: &[f32], weights: Option<(&[f32], &[f32])>,
              count: f32, out: &mut [f32]) {
        match weights {
            None => {
                for ((out, a), b) in out.iter_mut().zip(lead).zip(trail) {
                    *out = (a - b) / count;
                }
            }
            Some((lead_w, trail_w)) => {
                let sums = lead.iter().zip(trail);
                let weights = lead_w.iter().zip(trail_w);
                for (((out, v), (a, b)), (wa, wb)) in out.iter_mut().zip(v).zip(sums).zip(weights) {
                    let wsum = wa - wb;
                    let mean = (a - b) / wsum;
                    *out = if wsum > 0.0 { mean } else { *v };
                }
            }
        }
    }
}

/// Three box-average passes (H+V each) at the quantized radius
/// `r = max(1, round(radius / sqrt(3)))` — the quantization is the
/// original's, kept (KNOWN_ISSUES 2-1).
fn fast_blur_in_place(v: &mut [f32], valid: Option<&[f32]>, w: usize, radius: f32, workers: usize) {
    if radius < 0.5 {
        return;
    }
    let r = ((radius / 3.0f32.sqrt()).round() as usize).max(1);
    for _ in 0..3 {
        let rows = box_pass_h(v, valid, w, r, workers);
        box_pass_v(&rows, valid, v, w, r, workers);
    }
}

/// The cavity mask before its gamma: binarized disc difference, blurred.
/// Row y of the OKLab L field starts at `lab[y * lab_stride]`; `valid` is
/// the validity (alpha) plane, `None` for 1 everywhere.
fn line_art(
    lab: &[f32],
    lab_stride: usize,
    valid: Option<&[f32]>,
    (w, h): (usize, usize),
    s: &Settings,
    workers: usize,
) -> Vec<f32> {
    let threshold = s.line_threshold.clamp(0.0, 1.0) * LINE_THRESHOLD_SCALE;
    let taps = disc_kernel(1.6);
    let detect = |y0: usize, chunk: &mut [f32]| {
        let mut l: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; w + 2]);
        let mut weights = l.clone();
        // A row with its edge pixels repeated.
        let load = |plane: &[f32], stride: usize, y: usize, to: &mut [f32]| {
            for (t, v) in to[1..].iter_mut().zip(&plane[y * stride..][..w]) {
                *t = unit(*v);
            }
            to[0] = to[1];
            to[w + 1] = to[w];
        };
        for (dy, row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            l.rotate_left(1);
            weights.rotate_left(1);
            for k in if dy == 0 { 0..3 } else { 2..3 } {
                let y = (y + k).saturating_sub(1).min(h - 1);
                load(lab, lab_stride, y, &mut l[k]);
                if let Some(valid) = valid {
                    load(valid, w, y, &mut weights[k]);
                }
            }
            let weights = valid.map(|_| &weights);
            line_row(&l, weights, &taps, threshold, s.invert_lines, row);
        }
    };
    // SAFETY: every row is written.
    let mut line = unsafe { new_rows(w * h, w, BLOCK, workers, detect) };
    fast_blur_in_place(&mut line, valid, w, s.radius, workers);
    line
}

/// The gamma of the cavity mask, a row at a time.
fn gamma_row(mask: &[f32], contrast: f32, out: &mut [f32], wide: &mut Vec<f64>) {
    let exponent = 1.0 / contrast.max(0.1);
    if exponent == 1.0 {
        // `pow(x, 1)` is x.
        for (o, v) in out.iter_mut().zip(mask) {
            *o = unit(*v);
        }
        return;
    }
    wide.clear();
    wide.extend(mask.iter().map(|v| unit(*v) as f64));
    ae_detmath::x4::pow_slice(wide, exponent as f64);
    for (o, v) in out.iter_mut().zip(wide.iter()) {
        *o = *v as f32;
    }
}

// ---------------------------------------------------------------------------
// Render

/// OKLab of a row of linear colours: three planes of `w` values each. `lab`
/// may hold the first plane, L, only.
fn lab_row(linear: &[f32], w: usize, lab: &mut [f32]) {
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if ae_detmath::x4::available() {
        // SAFETY: AVX2 is present.
        done = unsafe { avx2::lab_row(linear, w, lab) };
    }
    for x in done..w {
        let v = to_lab([linear[x], linear[w + x], linear[2 * w + x]]);
        for (plane, v) in lab.chunks_exact_mut(w).zip(v) {
            plane[x] = v;
        }
    }
}

/// The boosted linear colours of a row and their gains: 1 where the pixel is
/// to be left alone (mask 0 too).
fn boost_row(lab: &[f32], mask: &[f32], amount: f32, gain: &mut [f32], linear: &mut [f32]) {
    let w = mask.len();
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if ae_detmath::x4::available() {
        // SAFETY: AVX2 is present.
        done = unsafe { avx2::boost_row(lab, mask, amount, gain, linear) };
    }
    for x in done..w {
        let lab = [lab[x], lab[w + x], lab[2 * w + x]];
        gain[x] = if mask[x] > 0.0 {
            largest_gain(lab, 1.0 + amount * mask[x])
        } else {
            1.0
        };
        let c = from_lab([lab[0], lab[1] * gain[x], lab[2] * gain[x]]);
        for (plane, c) in linear.chunks_exact_mut(w).zip(c) {
            plane[x] = c;
        }
    }
}

/// Eight pixels at once, the same operations as the scalar functions
/// (designed in blood/effects/32_aohue/aohue.blood).
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::GAMUT_SEARCH_STEPS;
    use ae_detmath::x4::avx2::pow;
    use ae_plugin_kit::imaging::avx2::in_f64;
    use std::arch::x86_64::*;

    /// k0 a + k1 b + k2 c.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mix(k: [f32; 3], v: [__m256; 3]) -> __m256 {
        let t = |i: usize| _mm256_mul_ps(_mm256_set1_ps(k[i]), v[i]);
        _mm256_add_ps(_mm256_add_ps(t(0), t(1)), t(2))
    }

    /// [`super::cbrt`].
    ///
    /// `pow`'s result is the exact root but for 1e-14 of it. So is a cheaper
    /// one from two Newton-like steps, and both round to the same f32 unless
    /// a rounding boundary is next to them: only then `pow` has to be asked.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn cbrt(v: __m256) -> __m256 {
        let set = |v: f32| _mm256_set1_ps(v);
        let set_d = |v: f64| _mm256_set1_pd(v);
        let sign = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_LT_OQ>(v, _mm256_setzero_ps()),
            set(-0.0),
        );
        let a = _mm256_xor_ps(v, sign);
        let zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(a, _mm256_setzero_ps());
        let x = _mm256_blendv_ps(a, set(1.0), zero);
        // r = x^(-1/3): a third of the exponent, within 4 %, then within
        // 2e-5.
        let third = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_castps_si256(x)), set(1.0 / 3.0));
        let r = _mm256_sub_epi32(_mm256_set1_epi32(0x54a2_fa8c), _mm256_cvtps_epi32(third));
        let r = _mm256_castsi256_ps(r);
        let c = _mm256_mul_ps(_mm256_mul_ps(x, r), _mm256_mul_ps(r, r));
        let c = _mm256_sub_ps(set(1.0), c);
        let p = _mm256_add_ps(_mm256_mul_ps(c, set(14.0 / 81.0)), set(2.0 / 9.0));
        let p = _mm256_add_ps(_mm256_mul_ps(c, p), set(1.0 / 3.0));
        let r = _mm256_add_ps(r, _mm256_mul_ps(_mm256_mul_ps(r, c), p));
        // x r^2 with the rest of the error taken out: (1 - c)^(-2/3).
        let root = |x: __m128, r: __m128| {
            let (x, r) = (_mm256_cvtps_pd(x), _mm256_cvtps_pd(r));
            let t = _mm256_mul_pd(x, _mm256_mul_pd(r, r));
            let c = _mm256_sub_pd(set_d(1.0), _mm256_mul_pd(t, r));
            let p = _mm256_add_pd(_mm256_mul_pd(c, set_d(5.0 / 9.0)), set_d(2.0 / 3.0));
            _mm256_add_pd(t, _mm256_mul_pd(_mm256_mul_pd(t, c), p))
        };
        let lo = root(_mm256_castps256_ps128(x), _mm256_castps256_ps128(r));
        let hi = root(_mm256_extractf128_ps::<1>(x), _mm256_extractf128_ps::<1>(r));
        // The bits an f32 drops, within 2^13 of the half: about 2e-12.
        let close = |v: __m256d| {
            let v = _mm256_castpd_si256(v);
            let v = _mm256_sub_epi64(v, _mm256_set1_epi64x((1 << 28) - (1 << 13)));
            let v = _mm256_and_si256(v, _mm256_set1_epi64x((1 << 29) - 1));
            _mm256_cmpgt_epi32(_mm256_set1_epi64x(1 << 14), v)
        };
        // (NaN is outside the range as well.)
        let normal = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GT_OQ>(x, set(1.0e-30)),
            _mm256_cmp_ps::<_CMP_LT_OQ>(x, set(1.0e30)),
        );
        let odd = _mm256_andnot_ps(normal, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
        let odd = _mm256_or_si256(
            _mm256_castps_si256(odd),
            _mm256_or_si256(close(lo), close(hi)),
        );
        if _mm256_testz_si256(odd, odd) == 0 {
            let root = in_f64(a, |v| pow(v, 1.0 / 3.0));
            return _mm256_xor_ps(root, sign);
        }
        let root = _mm256_set_m128(_mm256_cvtpd_ps(hi), _mm256_cvtpd_ps(lo));
        _mm256_xor_ps(_mm256_andnot_ps(zero, root), sign)
    }

    /// Eight values of each of three planes of `w` values, from `x` on.
    ///
    /// # Safety
    /// x + 8 <= w and `p` holds three planes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load3(p: &[f32], w: usize, x: usize) -> [__m256; 3] {
        // SAFETY: the caller's promise.
        [0, 1, 2].map(|c| unsafe { _mm256_loadu_ps(p.as_ptr().add(c * w + x)) })
    }

    /// Returns the number of pixels done, as below.
    #[target_feature(enable = "avx2")]
    pub fn lab_row(linear: &[f32], w: usize, lab: &mut [f32]) -> usize {
        assert!(linear.len() >= 3 * w && (lab.len() == w || lab.len() == 3 * w));
        let n = w / 8 * 8;
        for x in (0..n).step_by(8) {
            // SAFETY: x + 8 <= w.
            let c = unsafe { load3(linear, w, x) };
            let [l, m, s] = [
                cbrt(mix([0.4122214708, 0.5363325363, 0.0514459929], c)),
                cbrt(mix([0.2119034982, 0.6806995451, 0.1073969566], c)),
                cbrt(mix([0.0883024619, 0.2817188376, 0.6299787005], c)),
            ];
            let term = |k: f32, v: __m256| _mm256_mul_ps(_mm256_set1_ps(k), v);
            // Subtractions as in `to_lab`.
            let planes = [
                _mm256_sub_ps(
                    _mm256_add_ps(term(0.2104542553, l), term(0.7936177850, m)),
                    term(0.0040720468, s),
                ),
                _mm256_add_ps(
                    _mm256_sub_ps(term(1.9779984951, l), term(2.4285922050, m)),
                    term(0.4505937099, s),
                ),
                _mm256_sub_ps(
                    _mm256_add_ps(term(0.0259040371, l), term(0.7827717662, m)),
                    term(0.8086757660, s),
                ),
            ];
            for (c, v) in planes.into_iter().enumerate().take(lab.len() / w) {
                // SAFETY: plane c exists.
                unsafe { _mm256_storeu_ps(lab.as_mut_ptr().add(c * w + x), v) };
            }
        }
        n
    }

    /// [`super::from_lab`] of (l, a g, b g).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn from_lab([l, a, b]: [__m256; 3], g: __m256) -> [__m256; 3] {
        let (a, b) = (_mm256_mul_ps(a, g), _mm256_mul_ps(b, g));
        let term = |k: f32, v: __m256| _mm256_mul_ps(_mm256_set1_ps(k), v);
        let cube = |v: __m256| _mm256_mul_ps(_mm256_mul_ps(v, v), v);
        let (add, sub) = (
            |a: __m256, b: __m256| _mm256_add_ps(a, b),
            |a: __m256, b: __m256| _mm256_sub_ps(a, b),
        );
        let u = cube(add(add(l, term(0.3963377774, a)), term(0.2158037573, b)));
        let v = cube(sub(sub(l, term(0.1055613458, a)), term(0.0638541728, b)));
        let s = cube(sub(sub(l, term(0.0894841775, a)), term(1.2914855480, b)));
        [
            add(
                sub(term(4.0767416621, u), term(3.3077115913, v)),
                term(0.2309699292, s),
            ),
            sub(
                add(term(-1.2684380046, u), term(2.6097574011, v)),
                term(0.3413193965, s),
            ),
            add(
                sub(term(-0.0041960863, u), term(0.7034186147, v)),
                term(1.7076147010, s),
            ),
        ]
    }

    /// Two vectors side by side: the search's steps depend on each other.
    #[target_feature(enable = "avx2")]
    pub fn boost_row(
        lab: &[f32],
        mask: &[f32],
        amount: f32,
        gain: &mut [f32],
        linear: &mut [f32],
    ) -> usize {
        const K: usize = 2;
        let w = mask.len();
        assert!(lab.len() >= 3 * w && gain.len() == w && linear.len() >= 3 * w);
        let n = w / (8 * K) * (8 * K);
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        for x in (0..n).step_by(8 * K) {
            // SAFETY: x + 8 K <= w, for all loads and stores below.
            let m = [0, 1].map(|j| unsafe { _mm256_loadu_ps(mask.as_ptr().add(x + 8 * j)) });
            let some = m.map(|m| _mm256_cmp_ps::<_CMP_GT_OQ>(m, zero));
            if _mm256_movemask_ps(_mm256_or_ps(some[0], some[1])) == 0 {
                gain[x..x + 8 * K].fill(1.0);
                continue;
            }
            let lab = [0, 1].map(|j| unsafe { load3(lab, w, x + 8 * j) });
            let mut lo = [one; K];
            let mut hi = m.map(|m| _mm256_add_ps(one, _mm256_mul_ps(_mm256_set1_ps(amount), m)));
            for _ in 0..GAMUT_SEARCH_STEPS {
                for j in 0..K {
                    let g = _mm256_mul_ps(_mm256_add_ps(lo[j], hi[j]), _mm256_set1_ps(0.5));
                    let [r, gr, b] = from_lab(lab[j], g);
                    // All in 0..=1. (The colours are finite where the result
                    // counts: the mask is 0 for out-of-gamut pixels.)
                    let low = _mm256_min_ps(_mm256_min_ps(r, gr), b);
                    let high = _mm256_max_ps(_mm256_max_ps(r, gr), b);
                    let ok = _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_GE_OQ>(low, zero),
                        _mm256_cmp_ps::<_CMP_LE_OQ>(high, one),
                    );
                    // lo = ok ? g : lo, as 0 < lo <= g. hi = ok ? hi : g, as
                    // g <= hi and the minimum with a NaN is its second
                    // operand.
                    lo[j] = _mm256_max_ps(_mm256_and_ps(g, ok), lo[j]);
                    hi[j] = _mm256_min_ps(_mm256_or_ps(g, ok), hi[j]);
                }
            }
            for j in 0..K {
                let g = _mm256_blendv_ps(one, lo[j], some[j]);
                let c = from_lab(lab[j], g);
                // SAFETY: as above.
                unsafe {
                    _mm256_storeu_ps(gain.as_mut_ptr().add(x + 8 * j), g);
                    for (c, v) in c.into_iter().enumerate() {
                        _mm256_storeu_ps(linear.as_mut_ptr().add(c * w + x + 8 * j), v);
                    }
                }
            }
        }
        n
    }
}

/// The fields all output modes share.
struct Fields {
    /// Row by row: the OKLab planes L, a and b, or L alone.
    lab: Vec<f32>,
    lab_stride: usize,
    /// The cavity mask before its gamma.
    mask: Vec<f32>,
}

/// `linear_row(y, planes)` writes the linear r, g and b of row y.
fn fields(
    s: &Settings,
    (w, h): (usize, usize),
    linear_row: impl Fn(usize, &mut [f32]) + Sync,
    valid: Option<&[f32]>,
    workers: usize,
) -> Fields {
    let planes = if s.output_mode == OutputMode::Composite {
        3
    } else {
        1
    };
    let lab_stride = planes * w;
    let run = |y0: usize, chunk: &mut [f32]| {
        let mut linear = vec![0.0f32; 3 * w];
        for (dy, lab) in chunk.chunks_exact_mut(lab_stride).enumerate() {
            linear_row(y0 + dy, &mut linear);
            lab_row(&linear, w, lab);
        }
    };
    // SAFETY: every row is written.
    let lab = unsafe { new_rows(lab_stride * h, lab_stride, BLOCK, workers, run) };
    let mask = line_art(&lab, lab_stride, valid, (w, h), s, workers);
    Fields {
        lab,
        lab_stride,
        mask,
    }
}

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, workers)
}

/// `region` of the result. The whole input is rendered and cropped:
/// equal to the same pixels of [`render`].
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let sanitized = |y0: usize, chunk: &mut [[f32; 4]]| {
        for (cell, p) in chunk.iter_mut().zip(&input.pixels[y0 * w..]) {
            *cell = [
                finite_or_zero(p[0]),
                finite_or_zero(p[1]),
                finite_or_zero(p[2]),
                sanitize(p[3], 0.0, 1.0, 0.0),
            ];
        }
    };
    // SAFETY: every pixel is written.
    let clean = Image::new(w, h, unsafe {
        new_rows(w * h, w, BLOCK, workers, sanitized)
    });
    // Composite at Amount = 0 is already an exact copy; the
    // original bypasses before building any field.
    if s.output_mode == OutputMode::Composite && s.amount == 0.0 {
        return clean;
    }

    // The L / validity fields. Validity is the (sanitized) alpha,
    // as the original builds it from the source alpha. In sRGB mode
    // the straight colour is clamped to 0..1 before decoding; in
    // Linear mode it feeds OKLab raw.
    let linear_row = |y: usize, planes: &mut [f32]| {
        let src = &clean.pixels[y * w..(y + 1) * w];
        for (c, plane) in planes.chunks_exact_mut(w).enumerate() {
            for (v, p) in plane.iter_mut().zip(src) {
                *v = if s.linear { p[c] } else { unit(p[c]) };
            }
        }
        if !s.linear {
            srgb_to_linear_slice(planes);
        }
    };
    let alpha = |y0: usize, chunk: &mut [f32]| {
        for (v, p) in chunk.iter_mut().zip(&clean.pixels[y0 * w..]) {
            *v = p[3];
        }
    };
    // SAFETY: every value is written.
    let valid = unsafe { new_rows(w * h, w, BLOCK, workers, alpha) };
    let f = fields(&s, (w, h), linear_row, Some(&valid), workers);

    let finish = |y0: usize, chunk: &mut [[f32; 4]]| {
        let (mut mask, mut gain) = (vec![0.0f32; w], vec![0.0f32; w]);
        let mut rgb = vec![0.0f32; 3 * w];
        let mut wide = Vec::new();
        for (dy, row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let src = &clean.pixels[y * w..(y + 1) * w];
            gamma_row(
                &f.mask[y * w..(y + 1) * w],
                s.contrast,
                &mut mask,
                &mut wide,
            );
            if s.output_mode != OutputMode::Composite {
                for ((cell, p), &m) in row.iter_mut().zip(src).zip(&mask) {
                    let v = if s.output_mode == OutputMode::Lines {
                        1.0 - m
                    } else {
                        m
                    };
                    *cell = [v, v, v, p[3]];
                }
                continue;
            }
            // HDR, negative and otherwise out-of-gamut colours are
            // preserved verbatim.
            for (m, p) in mask.iter_mut().zip(src) {
                if p[3] <= 0.0 || !gamut([p[0], p[1], p[2]]) {
                    *m = 0.0;
                }
            }
            let lab = &f.lab[y * f.lab_stride..][..f.lab_stride];
            boost_row(lab, &mask, s.amount, &mut gain, &mut rgb);
            if !s.linear {
                linear_to_srgb_slice(&mut rgb);
            }
            for (x, (cell, p)) in row.iter_mut().zip(src).enumerate() {
                *cell = if gain[x] == 1.0 {
                    *p
                } else {
                    [rgb[x], rgb[w + x], rgb[2 * w + x], p[3]]
                };
            }
        }
    };
    // SAFETY: every pixel is written.
    Image::new(w, h, unsafe { new_rows(w * h, w, BLOCK, workers, finish) })
}

// ---------------------------------------------------------------------------
// 8-bit frames without a float image in between

/// The sRGB byte of a linear value, by its leading bits.
///
/// The curve (encoding, then rounding to 8 bits) is monotone and its computed
/// values are within 1e-6 of the exact ones, so an interval of values whose
/// two ends give the same byte, with a much larger margin than that, has one
/// byte. The other intervals (about one value in 40) are marked
/// [`Bytes::EXACT`] and computed.
struct Bytes {
    table: Vec<u16>,
}

impl Bytes {
    const EXACT: u16 = 0x100;
    /// An interval has 2^SHIFT consecutive floats.
    const SHIFT: u32 = 12;
    /// The table covers 2^-16..2; all smaller values are its first interval,
    /// all larger ones its last.
    const FIRST: u32 = (127 - 16) << (23 - Self::SHIFT);
    const LEN: usize = 17 << (23 - Self::SHIFT);
    const MARGIN: f32 = 1.0 / 256.0;

    fn get() -> &'static Self {
        static TABLE: OnceLock<Bytes> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut ends: Vec<f32> = (0..=Self::LEN as u32)
                .map(|i| f32::from_bits((Self::FIRST + i) << Self::SHIFT))
                .collect();
            ends[0] = 0.0;
            linear_to_srgb_slice(&mut ends);
            let mut table: Vec<u16> = ends
                .windows(2)
                .map(|e| {
                    let lo = e[0].min(1.0) * 255.0 + 0.5 - Self::MARGIN;
                    let hi = e[1].min(1.0) * 255.0 + 0.5 + Self::MARGIN;
                    if lo.max(0.0).floor() == hi.floor() {
                        hi as u16
                    } else {
                        Self::EXACT
                    }
                })
                .collect();
            // The gather reads 32 bits per entry.
            table.push(0);
            Bytes { table }
        })
    }

    #[inline(always)]
    fn index(v: f32) -> usize {
        let bits = v.to_bits() >> Self::SHIFT;
        bits.clamp(Self::FIRST, Self::FIRST + Self::LEN as u32 - 1) as usize - Self::FIRST as usize
    }

    /// Writes the pixels of `src` (opaque BGRA8) whose gain is not 1 from
    /// their linear colours, the others as they are.
    fn write_row(&self, gain: &[f32], linear: &[f32], src: &[u8], out: &mut [u8]) {
        let w = gain.len();
        assert!(linear.len() >= 3 * w && src.len() == 4 * w && out.len() == 4 * w);
        // Byte positions and values still to compute.
        let mut exact: (Vec<u32>, Vec<f32>) = Default::default();
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if ae_detmath::x4::available() {
            // SAFETY: AVX2 is present, the sizes are checked.
            start = unsafe { self.write_row_avx2(gain, linear, src, out, &mut exact) };
        }
        for x in start..w {
            out[4 * x..4 * x + 4].copy_from_slice(&src[4 * x..4 * x + 4]);
            if gain[x] == 1.0 {
                continue;
            }
            for c in 0..3 {
                let v = linear[(2 - c) * w + x].max(0.0);
                let byte = self.table[Self::index(v)];
                if byte == Self::EXACT {
                    exact.0.push((4 * x + c) as u32);
                    exact.1.push(v);
                }
                out[4 * x + c] = byte as u8;
            }
        }
        linear_to_srgb_slice(&mut exact.1);
        for (&at, &v) in exact.0.iter().zip(&exact.1) {
            out[at as usize] = to_u8(v);
        }
    }

    /// Eight pixels per step; returns the number of pixels done.
    ///
    /// # Safety
    /// The sizes as `write_row` checks them.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn write_row_avx2(
        &self,
        gain: &[f32],
        linear: &[f32],
        src: &[u8],
        out: &mut [u8],
        exact: &mut (Vec<u32>, Vec<f32>),
    ) -> usize {
        use std::arch::x86_64::*;
        assert!(self.table.len() > Self::LEN);
        let w = gain.len();
        let n = w / 8 * 8;
        let first = _mm256_set1_epi32(Self::FIRST as i32);
        let last = _mm256_set1_epi32(Self::LEN as i32 - 1);
        for x in (0..n).step_by(8) {
            // SAFETY: eight pixels at x.
            let (own, gain) = unsafe {
                (
                    _mm256_loadu_si256(src.as_ptr().add(4 * x).cast()),
                    _mm256_loadu_ps(gain.as_ptr().add(x)),
                )
            };
            let changed = _mm256_cmp_ps::<_CMP_NEQ_UQ>(gain, _mm256_set1_ps(1.0));
            let mut px = own;
            if _mm256_movemask_ps(changed) != 0 {
                let mut new = _mm256_set1_epi32(0xff00_0000u32 as i32);
                for c in 0..3 {
                    // SAFETY: eight values of plane 2 - c; the index is
                    // within the table.
                    let (v, byte) = unsafe {
                        let v = _mm256_loadu_ps(linear.as_ptr().add((2 - c) * w + x));
                        let v = _mm256_max_ps(v, _mm256_setzero_ps());
                        let i = _mm256_srli_epi32::<{ Self::SHIFT as i32 }>(_mm256_castps_si256(v));
                        let i =
                            _mm256_max_epi32(_mm256_sub_epi32(i, first), _mm256_setzero_si256());
                        let i = _mm256_min_epi32(i, last);
                        (
                            v,
                            _mm256_i32gather_epi32::<2>(self.table.as_ptr().cast(), i),
                        )
                    };
                    // EXACT's bit as the sign.
                    let flag = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(byte));
                    let mut todo = _mm256_movemask_ps(_mm256_and_ps(flag, changed)) as u32;
                    if todo != 0 {
                        let mut values = [0.0f32; 8];
                        // SAFETY: eight values.
                        unsafe { _mm256_storeu_ps(values.as_mut_ptr(), v) };
                        while todo != 0 {
                            let lane = todo.trailing_zeros() as usize;
                            exact.0.push((4 * (x + lane) + c) as u32);
                            exact.1.push(values[lane]);
                            todo &= todo - 1;
                        }
                    }
                    let byte = _mm256_and_si256(byte, _mm256_set1_epi32(0xff));
                    let byte = _mm256_sll_epi32(byte, _mm_cvtsi32_si128(8 * c as i32));
                    new = _mm256_or_si256(new, byte);
                }
                px = _mm256_blendv_epi8(own, new, _mm256_castps_si256(changed));
            }
            // SAFETY: eight pixels at x.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x).cast(), px) };
        }
        n
    }
}

vectorised! {
    /// [`Bytes::write_row`] of colours that are not encoded.
    fn write_linear_row(gain: &[f32], linear: &[f32], src: &[u8], out: &mut [u8]) {
        let w = gain.len();
        let (r, rest) = linear.split_at(w);
        let (g, b) = rest.split_at(w);
        let (g, b) = (&g[..w], &b[..w]);
        // `to_u8`, whose result fits any integer.
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as i32 as u32;
        for x in 0..w {
            let own = u32::from_le_bytes([src[4 * x], src[4 * x + 1], src[4 * x + 2], src[4 * x + 3]]);
            let new = byte(b[x]) | byte(g[x]) << 8 | byte(r[x]) << 16 | 0xff00_0000;
            let px = if gain[x] == 1.0 { own } else { new };
            out[4 * x..4 * x + 4].copy_from_slice(&px.to_le_bytes());
        }
    }
}

/// [`render`] of an opaque BGRA8 frame into another (strides in bytes; the
/// last output row may end after its pixels): the bytes of decoding,
/// rendering and encoding it. `false`, and nothing is written, for frames
/// that need the general path.
#[allow(dead_code)] // the FFI's entry
pub fn render_opaque_bgra8(
    settings: Settings,
    input: &[u8],
    in_stride: usize,
    output: &mut [u8],
    out_stride: usize,
    (w, h): (usize, usize),
) -> bool {
    let s = settings.sanitized();
    let composite = s.output_mode == OutputMode::Composite;
    if !is_opaque(input, in_stride, w, h) {
        return false;
    }
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    if composite && s.amount == 0.0 {
        // Bytes survive decoding and encoding.
        par_rows(output, out_stride, BLOCK, workers, |y0, rows| {
            for (dy, row) in rows.chunks_mut(out_stride).enumerate() {
                let src = &input[(y0 + dy) * in_stride..];
                row[..4 * w].copy_from_slice(&src[..4 * w]);
            }
        });
        return true;
    }
    let mut linear: [f32; 256] = std::array::from_fn(|c| c as f32 / 255.0);
    if !s.linear {
        srgb_to_linear_slice(&mut linear);
    }
    let source = |y: usize| &input[y * in_stride..][..4 * w];
    let linear_row = |y: usize, planes: &mut [f32]| {
        for (c, plane) in planes.chunks_exact_mut(w).enumerate() {
            for (v, px) in plane.iter_mut().zip(source(y).chunks_exact(4)) {
                *v = linear[px[2 - c] as usize];
            }
        }
    };
    let f = fields(&s, (w, h), linear_row, None, workers);
    let bytes = Bytes::get();
    par_rows(output, out_stride, BLOCK, workers, |y0, rows| {
        let (mut mask, mut gain) = (vec![0.0f32; w], vec![0.0f32; w]);
        let mut rgb = vec![0.0f32; 3 * w];
        let mut wide = Vec::new();
        for (dy, row) in rows.chunks_mut(out_stride).enumerate() {
            let (y, row) = (y0 + dy, &mut row[..4 * w]);
            gamma_row(
                &f.mask[y * w..(y + 1) * w],
                s.contrast,
                &mut mask,
                &mut wide,
            );
            if composite {
                let lab = &f.lab[y * f.lab_stride..][..f.lab_stride];
                boost_row(lab, &mask, s.amount, &mut gain, &mut rgb);
                if s.linear {
                    write_linear_row(&gain, &rgb, source(y), row);
                } else {
                    bytes.write_row(&gain, &rgb, source(y), row);
                }
                continue;
            }
            for (px, &m) in row.chunks_exact_mut(4).zip(&mask) {
                let v = to_u8(if s.output_mode == OutputMode::Lines {
                    1.0 - m
                } else {
                    m
                });
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::imaging::srgb_to_linear;

    /// Validity-weighted disc average at one pixel; taps clamp to the
    /// frame edge (edge pixels replicate). Falls back to the pixel
    /// itself when no tap carries validity.
    fn disc_at(
        v: &[f32],
        valid: &[f32],
        w: usize,
        h: usize,
        x: usize,
        y: usize,
        taps: &[DiscTap],
    ) -> f32 {
        let (mut acc, mut wsum) = (0.0f32, 0.0f32);
        for tap in taps {
            let xx = (x as i32 + tap.dx).clamp(0, w as i32 - 1) as usize;
            let yy = (y as i32 + tap.dy).clamp(0, h as i32 - 1) as usize;
            let j = yy * w + xx;
            let wgt = tap.weight * valid[j];
            acc += v[j] * wgt;
            wsum += wgt;
        }
        if wsum > 0.0 {
            acc / wsum
        } else {
            v[y * w + x]
        }
    }

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                px.push(f(x, y));
            }
        }
        Image::new(w, h, px)
    }

    /// A dark 1px vertical line on a mid-gray field.
    fn lined(w: usize, h: usize) -> Image {
        image(w, h, |x, _| {
            if x == w / 2 {
                [0.1, 0.1, 0.1, 1.0]
            } else {
                [0.5, 0.5, 0.5, 1.0]
            }
        })
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn vector_cbrt_equals_the_scalar_one() {
        if !ae_detmath::x4::available() {
            return;
        }
        #[target_feature(enable = "avx2")]
        fn check(v: [f32; 8]) {
            use std::arch::x86_64::*;
            let mut got = [0.0f32; 8];
            // SAFETY: eight floats each.
            unsafe { _mm256_storeu_ps(got.as_mut_ptr(), avx2::cbrt(_mm256_loadu_ps(v.as_ptr()))) };
            for (v, got) in v.into_iter().zip(got) {
                let want = cbrt(v);
                let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
                assert!(same, "{v:e}: {got:e} {want:e}");
            }
        }
        // Every magnitude, denser where linear colours are.
        let step = option_env!("CBRT_STEP").map_or(1009, |v| v.parse().expect("a number"));
        let bits = |v: f32| v.to_bits();
        for (from, to, step) in [
            (0, u32::MAX - 8 * 65537, 65537),
            (bits(1.0e-10), bits(16.0), step),
        ] {
            for b in (from..to).step_by(8 * step) {
                let v = std::array::from_fn(|i| f32::from_bits(b + (i * step) as u32));
                // SAFETY: AVX2 is present.
                unsafe { check(v) };
            }
        }
    }

    #[test]
    fn byte_table_equals_the_curve() {
        let w = 200_000;
        let v: Vec<f32> = (0..3 * w as u32)
            .map(|i| f32::from_bits(i.wrapping_mul(3_571) % 0x4100_0000))
            .collect();
        let mut got = vec![0u8; 4 * w];
        Bytes::get().write_row(&vec![2.0; w], &v, &vec![255; 4 * w], &mut got);
        let mut want = v.clone();
        linear_to_srgb_slice(&mut want);
        for x in 0..w {
            for c in 0..3 {
                let i = (2 - c) * w + x;
                assert_eq!(got[4 * x + c], to_u8(want[i]), "{:e}", v[i]);
            }
        }
    }

    #[test]
    fn defaults_are_the_originals() {
        let d = Settings::default();
        assert_eq!(d.amount, 1.0);
        assert_eq!(d.radius, 24.0);
        assert_eq!(d.contrast, 1.0);
        assert_eq!(d.output_mode, OutputMode::Composite);
        assert!(!d.invert_lines);
        assert_eq!(d.line_threshold, 0.5);
        assert!(!d.linear);
        assert_eq!(OutputMode::LABELS, ["Composite", "Lines", "Lines Inverted"]);
        assert_eq!(OutputMode::from_popup(1), OutputMode::Composite);
        assert_eq!(OutputMode::from_popup(2), OutputMode::Lines);
        assert_eq!(OutputMode::from_popup(3), OutputMode::LinesInverted);
        assert_eq!(OutputMode::from_popup(0), OutputMode::DEFAULT);
        assert_eq!(OutputMode::from_popup(9), OutputMode::DEFAULT);
        assert_eq!(ENCODING_LABELS, ["sRGB", "Linear sRGB"]);
        assert_eq!(LINE_THRESHOLD_SCALE, 0.03);
        assert_eq!(GAMUT_SEARCH_STEPS, 12);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            amount: 99.0,
            radius: 9999.0,
            contrast: 0.0,
            line_threshold: -1.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.amount, MAX_AMOUNT);
        assert_eq!(s.radius, MAX_RADIUS);
        assert_eq!(s.contrast, MIN_CONTRAST);
        assert_eq!(s.line_threshold, 0.0);
        let s = Settings {
            amount: f32::NAN,
            radius: f32::INFINITY,
            contrast: f32::NAN,
            line_threshold: f32::NEG_INFINITY,
            ..Settings::default()
        }
        .sanitized();
        let d = Settings::default();
        assert_eq!(s.amount, d.amount);
        assert_eq!(s.radius, d.radius);
        assert_eq!(s.contrast, d.contrast);
        assert_eq!(s.line_threshold, d.line_threshold);
    }

    #[test]
    fn radius_one_disc_is_the_centre_tap_only() {
        // KNOWN_ISSUES 1-1: the radius-1 kernel degenerates to the
        // identity. The radius-1.6 kernel is the 9-tap pillbox:
        // centre 1, edges 0.6, corners ~0.185787.
        let small = disc_kernel(1.0);
        assert_eq!(small.len(), 1);
        assert_eq!((small[0].dx, small[0].dy), (0, 0));
        assert_eq!(small[0].weight, 1.0);
        let large = disc_kernel(1.6);
        assert_eq!(large.len(), 9);
        let weight = |dx: i32, dy: i32| {
            large
                .iter()
                .find(|t| t.dx == dx && t.dy == dy)
                .map(|t| t.weight)
        };
        assert_eq!(weight(0, 0), Some(1.0));
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            assert!((weight(dx, dy).unwrap() - 0.6).abs() < 1e-6, "{dx},{dy}");
        }
        for (dx, dy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
            assert!(
                (weight(dx, dy).unwrap() - 0.185787).abs() < 1e-5,
                "{dx},{dy}"
            );
        }
        let sum: f32 = large.iter().map(|t| t.weight).sum();
        assert!((sum - 4.143).abs() < 1e-3, "sum {sum}");
        // And the small disc really is the identity on any field.
        let v: Vec<f32> = (0..25).map(|i| i as f32 / 24.0).collect();
        let valid = vec![1.0f32; 25];
        for y in 0..5 {
            for x in 0..5 {
                assert_eq!(disc_at(&v, &valid, 5, 5, x, y, &small), v[y * 5 + x]);
            }
        }
    }

    #[test]
    fn amount_zero_is_the_identity() {
        let img = image(23, 17, |x, y| {
            [
                x as f32 / 22.0,
                y as f32 / 16.0,
                0.37,
                0.25 + (x % 4) as f32 * 0.25,
            ]
        });
        let out = render(
            Settings {
                amount: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn flat_image_is_the_identity_in_composite() {
        // No gradients -> no lines -> mask 0 everywhere -> the
        // composite passes every pixel through, at any settings.
        let img = image(37, 29, |_, _| [0.3, 0.55, 0.8, 0.6]);
        for s in [
            Settings::default(),
            Settings {
                amount: MAX_AMOUNT,
                radius: MAX_RADIUS,
                contrast: MAX_CONTRAST,
                line_threshold: 0.0,
                ..Settings::default()
            },
            Settings {
                invert_lines: true,
                linear: true,
                ..Settings::default()
            },
        ] {
            assert_eq!(render(s, &img), img, "{s:?}");
        }
        // Black and white flats too.
        for v in [0.0f32, 1.0] {
            let img = image(15, 11, |_, _| [v, v, v, 1.0]);
            assert_eq!(render(Settings::default(), &img), img);
        }
    }

    #[test]
    fn gray_pixels_never_change() {
        // Zero OKLab chroma stays zero chroma at any gain: a busy
        // grayscale image comes through the composite unchanged
        // (to float dust in the a/b components).
        let img = image(41, 31, |x, y| {
            let v = ((x * 31 + y * 17) % 23) as f32 / 22.0;
            [v, v, v, 1.0]
        });
        let out = render(
            Settings {
                amount: MAX_AMOUNT,
                ..Settings::default()
            },
            &img,
        );
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            for c in 0..3 {
                // The a/b dust of a gray (~1e-7 in Lab) amplified
                // by the gain: observed up to ~2e-6, far below an
                // 8-bit step (3.9e-3).
                assert!((p[c] - q[c]).abs() < 5e-6, "{p:?} vs {q:?}");
            }
            assert_eq!(p[3], q[3]);
        }
    }

    #[test]
    fn hue_is_preserved_and_chroma_grows_near_lines() {
        // Saturated colour with a dark line every 4 px: the mask
        // is strong across the whole frame, so chroma must grow
        // while the OKLab hue direction (a : b ratio) and L stay
        // put.
        let (w, h) = (64, 48);
        let img = image(w, h, |x, _| {
            if x % 4 == 3 {
                [0.05, 0.05, 0.05, 1.0]
            } else {
                [0.85, 0.3, 0.15, 1.0]
            }
        });
        let out = render(Settings::default(), &img);
        let lab_of = |p: [f32; 4]| {
            to_lab([
                srgb_to_linear(p[0]),
                srgb_to_linear(p[1]),
                srgb_to_linear(p[2]),
            ])
        };
        let chroma_of = |p: [f32; 4]| {
            let lab = lab_of(p);
            (lab[1] * lab[1] + lab[2] * lab[2]).sqrt()
        };
        let before = chroma_of(img.pixels[24 * w + 30]);
        let after = chroma_of(out.pixels[24 * w + 30]);
        assert!(after > before + 0.01, "near lines: {before} -> {after}");
        // Hue direction and lightness preserved where it applied.
        let lab_in = lab_of(img.pixels[24 * w + 30]);
        let lab_out = lab_of(out.pixels[24 * w + 30]);
        let ratio_in = lab_in[1] / lab_in[2];
        let ratio_out = lab_out[1] / lab_out[2];
        assert!(
            (ratio_out - ratio_in).abs() < 0.02 * ratio_in.abs(),
            "hue ratio {ratio_in} -> {ratio_out}"
        );
        assert!((lab_out[0] - lab_in[0]).abs() < 0.01, "L must stay");
        // With a small Radius the mask dies a few pixels from a
        // single line: a distant pixel is bit-identical.
        let single = image(w, h, |x, _| {
            if x == w / 2 {
                [0.05, 0.05, 0.05, 1.0]
            } else {
                [0.85, 0.3, 0.15, 1.0]
            }
        });
        let out = render(
            Settings {
                radius: 4.0,
                ..Settings::default()
            },
            &single,
        );
        assert_eq!(out.pixels[24 * w + 2], single.pixels[24 * w + 2]);
    }

    #[test]
    fn lines_modes_show_the_mask() {
        let (w, h) = (48, 32);
        let img = lined(w, h);
        // A small Radius keeps the mask local: it peaks at the
        // line (the blurred single column, ~0.15) and is exactly 0
        // beyond the blur's reach.
        let small = Settings {
            radius: 4.0,
            ..Settings::default()
        };
        let lines = render(
            Settings {
                output_mode: OutputMode::Lines,
                ..small
            },
            &img,
        );
        let inv = render(
            Settings {
                output_mode: OutputMode::LinesInverted,
                ..small
            },
            &img,
        );
        for i in 0..w * h {
            let a = lines.pixels[i];
            let b = inv.pixels[i];
            // Gray, complementary, alpha untouched.
            assert_eq!(a[0], a[1]);
            assert_eq!(a[1], a[2]);
            assert!((a[0] + b[0] - 1.0).abs() < 1e-6, "{a:?} {b:?}");
            assert_eq!(a[3], 1.0);
        }
        let at_line = inv.pixels[16 * w + w / 2][0];
        let far = inv.pixels[16 * w + 2][0];
        assert!(at_line > 0.1, "at the line: {at_line}");
        assert_eq!(far, 0.0, "beyond the blur's reach");
        // A flat image has no lines: Lines is all white, Lines
        // Inverted all black.
        let flat = image(16, 16, |_, _| [0.4, 0.4, 0.4, 1.0]);
        let l = render(
            Settings {
                output_mode: OutputMode::Lines,
                ..Settings::default()
            },
            &flat,
        );
        assert!(l.pixels.iter().all(|p| p[0] == 1.0));
        let li = render(
            Settings {
                output_mode: OutputMode::LinesInverted,
                ..Settings::default()
            },
            &flat,
        );
        assert!(li.pixels.iter().all(|p| p[0] == 0.0));
    }

    #[test]
    fn invert_lines_flips_the_detected_side() {
        // A step edge: dark left, bright right. The default
        // detector fires on the dark side of the step (L below its
        // pillbox average); Invert Lines fires on the bright side.
        let (w, h) = (48, 32);
        let img = image(w, h, |x, _| {
            if x < w / 2 {
                [0.15, 0.15, 0.15, 1.0]
            } else {
                [0.85, 0.85, 0.85, 1.0]
            }
        });
        let mask_of = |invert: bool| {
            render(
                Settings {
                    output_mode: OutputMode::LinesInverted,
                    invert_lines: invert,
                    radius: 1.0,
                    ..Settings::default()
                },
                &img,
            )
        };
        let dark_side = mask_of(false);
        let bright_side = mask_of(true);
        let y = 16 * w;
        assert!(
            dark_side.pixels[y + w / 2 - 1][0] > bright_side.pixels[y + w / 2 - 1][0],
            "dark side of the step"
        );
        assert!(
            bright_side.pixels[y + w / 2 + 1][0] > dark_side.pixels[y + w / 2 + 1][0],
            "bright side of the step"
        );
    }

    #[test]
    fn radius_quantization_plateau() {
        // KNOWN_ISSUES 2-1: Radius 1..2.59 quantize to the same box
        // radius, so the outputs are bit-identical; 2.6 differs.
        let img = lined(48, 32);
        let at = |radius: f32| {
            render(
                Settings {
                    output_mode: OutputMode::LinesInverted,
                    radius,
                    ..Settings::default()
                },
                &img,
            )
        };
        assert_eq!(at(1.0), at(2.0));
        assert_eq!(at(1.0), at(2.5));
        assert_ne!(at(1.0), at(2.6));
    }

    #[test]
    fn out_of_gamut_and_zero_alpha_pass_through() {
        // HDR / negative colours are outside the SDR gamut model:
        // the composite preserves them verbatim even under a mask.
        // (Use a lined image so the mask is nonzero at the line.)
        let (w, h) = (48, 32);
        let mut img = lined(w, h);
        for y in 0..h {
            img.pixels[y * w + w / 2] = [2.0, 0.5, 0.5, 1.0];
            img.pixels[y * w + w / 2 + 1] = [0.5, -0.25, 0.5, 1.0];
            img.pixels[y * w + 4] = [0.9, 0.2, 0.2, 0.0];
        }
        let out = render(
            Settings {
                amount: MAX_AMOUNT,
                ..Settings::default()
            },
            &img,
        );
        for y in 0..h {
            assert_eq!(out.pixels[y * w + w / 2], [2.0, 0.5, 0.5, 1.0]);
            assert_eq!(out.pixels[y * w + w / 2 + 1], [0.5, -0.25, 0.5, 1.0]);
            assert_eq!(out.pixels[y * w + 4], [0.9, 0.2, 0.2, 0.0]);
        }
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = if (x * y) % 7 == 0 { 1.0 } else { 0.2 };
            [v, 0.4, 0.9, ((x + y) % 5) as f32 * 0.25]
        });
        for mode in [
            OutputMode::Composite,
            OutputMode::Lines,
            OutputMode::LinesInverted,
        ] {
            let out = render(
                Settings {
                    output_mode: mode,
                    ..Settings::default()
                },
                &img,
            );
            for (p, q) in out.pixels.iter().zip(&img.pixels) {
                assert_eq!(p[3], q[3], "{mode:?}");
            }
        }
    }

    #[test]
    fn partial_alpha_weights_neighbours() {
        // A fully transparent half contributes no validity: the
        // line detector sees only the opaque half, and the
        // transparent half's mask stays 0 (its own flag needs
        // valid > 0), so Lines Inverted is black there even though
        // the opaque half has a line.
        let (w, h) = (48, 32);
        let img = image(w, h, |x, _| {
            if x < w / 2 {
                if x == w / 4 {
                    [0.1, 0.1, 0.1, 1.0]
                } else {
                    [0.5, 0.5, 0.5, 1.0]
                }
            } else {
                [0.5, 0.5, 0.5, 0.0]
            }
        });
        let out = render(
            Settings {
                output_mode: OutputMode::LinesInverted,
                radius: 1.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(out.pixels[16 * w + w / 4][0] > 0.2, "line in opaque half");
        assert!(
            out.pixels[16 * w + 3 * w / 4][0] == 0.0,
            "transparent half has no lines"
        );
    }

    #[test]
    fn partial_render_equals_full_render() {
        let img = image(50, 40, |x, y| {
            [
                (x * y % 17) as f32 / 16.0,
                x as f32 / 49.0,
                y as f32 / 39.0,
                1.0,
            ]
        });
        let s = Settings::default();
        let full = render(s, &img);
        for r in [
            Region {
                x: 0,
                y: 0,
                width: 50,
                height: 40,
            },
            Region {
                x: 10,
                y: 5,
                width: 20,
                height: 30,
            },
            Region {
                x: 45,
                y: 35,
                width: 5,
                height: 5,
            },
        ] {
            assert_eq!(render_region(s, &img, r), full.crop(r));
        }
    }

    #[test]
    fn same_for_every_worker_count() {
        let img = image(61, 43, |x, y| {
            let v = ((x as f32 * 0.37).sin() * 0.5 + 0.5) * (y as f32 / 42.0);
            [v, 1.0 - v, 0.5, 1.0]
        });
        let s = Settings::default();
        let one = render_with_workers(s, &img, 1);
        for workers in [2, 3, 8] {
            assert_eq!(render_with_workers(s, &img, workers), one, "{workers}");
        }
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let img = image(16, 16, |x, y| match (x + y) % 4 {
            0 => [f32::NAN, 2.0, -1.0, 1.0],
            1 => [f32::INFINITY, 0.5, 1e9, f32::NAN],
            2 => [8.0, 8.0, 8.0, 1.0],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 0.5],
        });
        let out = render(Settings::default(), &img);
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
            assert!((0.0..=1.0).contains(&p[3]), "{p:?}");
        }
    }

    #[test]
    fn oklab_roundtrip_is_tight() {
        // to_lab ∘ from_lab ≈ identity on in-gamut linear colours
        // (the composite's gain-1 shortcut relies on it).
        for rgb in [
            [0.0f32, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.8, 0.2, 0.1],
            [0.05, 0.4, 0.9],
            [0.25, 0.25, 0.25],
        ] {
            let back = from_lab(to_lab(rgb));
            for c in 0..3 {
                assert!((back[c] - rgb[c]).abs() < 1e-5, "{rgb:?} -> {back:?}");
            }
        }
        // Gray has (numerically) zero chroma.
        let lab = to_lab([0.3, 0.3, 0.3]);
        assert!(lab[1].abs() < 1e-6 && lab[2].abs() < 1e-6, "{lab:?}");
    }
}
