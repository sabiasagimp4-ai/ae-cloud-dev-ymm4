//! PowerBlur: a power-mean blur. Each channel is decoded to linear
//! light, raised to the power `p`, averaged over a disc, and the
//! average is raised back to `1 / p`:
//!
//! ```text
//! out = ( sum(a * v^p) / sum(a) )^(1/p)
//! ```
//!
//! (the sums run over the disc taps; `a` is the pixel coverage, see
//! the alpha note below). `p = 1` is a plain disc blur. `p > 1`
//! weights bright samples more, so highlights bleed outward into
//! their surroundings while dark line work stays put (the default
//! `p = 3`). `p < 1` — and especially `p < 0` — weights dark samples
//! more, so shadows spread like wet ink (`p = -2`). Host
//! independent (straight, normalized RGBA) so it can be unit tested
//! and previewed without After Effects.
//!
//! The pipeline is the approved Python prototype's (`blur_proto.py`,
//! `power_blur`): linear-light power mean with a uniform disc kernel
//! (`dx^2 + dy^2 <= r^2 + r / 2`, the prototype's slightly
//! anti-aliased disc edge), edge handling by clamping (the
//! prototype's FFT `mode="edge"` padding), and for negative
//! exponents a floor of 0.01 in linear light applied to each sample
//! before the power, so black cannot divide by zero. Differences
//! from the prototype:
//! - the convolution is spatial (block sums), not FFT. The sums are
//!   the same sums; only the floating-point rounding differs (far
//!   below one 8-bit level), and the spatial form keeps every output pixel
//!   independent with a fixed accumulation order. Note the
//!   prototype's FFT places the kernel origin at the array corner,
//!   which shifts its output by (r, r) px; the spatial form here is
//!   centred. Measured against the approved prototype renders with
//!   that shift compensated, the two agree to a mean difference of
//!   0.000 and a max of 1 (8-bit rounding) on anime A and B.
//! - the powers are `ae_detmath` (no libm), evaluated in f64 and
//!   rounded to f32, where numpy uses the platform libm. Same
//!   rounding class as the difference above.
//! - the blur is coverage weighted (below), where the prototype's
//!   PNG inputs are opaque; on opaque input the two are identical.
//!
//! The exponent guard: the power mean is singular at `p = 0` (the
//! limit there is the geometric mean, deliberately not implemented).
//! Effective exponents are clamped away from zero: `|p| < 0.05`
//! snaps to `+-0.05`, preserving the sign, with `0` itself snapping
//! to `+0.05`. The snap is part of the effect's definition and is
//! applied identically by the plug-in and the preview.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN
//! is 0; alpha clipped to 0..1). Internally the blur is coverage
//! weighted, like tracks 18/19: the powered colour is premultiplied
//! by the coverage before the disc sums and divided by the summed
//! coverage afterwards, so hidden colour under transparent pixels
//! cannot leak into visible ones and visible colour does not darken
//! next to transparency. A pixel whose own alpha is 0 keeps its
//! (sanitized) straight colour exactly. Colour is not clipped:
//! HDR values keep their magnitude, subject to the 1e30 guard the
//! repository's linear-light tracks use against overflow.
//!
//! The disc sums are row-span block sums (see "Disc sums" below):
//! each disc row is added as at most a few precomputed 32-pixel
//! block partial sums instead of tap by tap, with additions only (no
//! prefix differences, so HDR highlights cannot cancel precision).
//! The cost per pixel grows with the radius, not its square. The
//! order of additions is the GPU mode's, so CPU and GPU differ only
//! by their powers.
//!
//! A partial render reads the requested region grown by [`margin`]
//! (the disc extent, clipped to the layer), so it equals the same
//! pixels of the whole-layer render. The radius is in rendered
//! pixels and is not scaled by the host's downsampling. Every
//! output pixel is computed independently with a fixed accumulation
//! order, so the result does not depend on the worker count.

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::{decode_row_bgra8, encode_row_bgra8, is_opaque};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::{linear_to_srgb_slice, srgb_to_linear_slice};
use ae_plugin_kit::parallel::{new_rows, par_rows, workers_for, DEFAULT_MIN_ELEMENTS};
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex};

/// Smallest Exponent (the most shadow-hungry power mean).
pub const MIN_EXPONENT: f32 = -4.0;

/// Largest Exponent (the most highlight-hungry power mean).
pub const MAX_EXPONENT: f32 = 4.0;

/// Effective exponents never come closer to 0 than this (see the
/// module documentation for the snap rule).
pub const MIN_ABS_EXPONENT: f32 = 0.05;

/// Smallest Radius in pixels. Below ~0.78 the disc is the centre tap
/// alone and the render is the identity.
pub const MIN_RADIUS: f32 = 0.0;

/// Largest Radius in pixels.
pub const MAX_RADIUS: f32 = 256.0;

/// The Radius slider's range end (larger values can be typed in).
pub const SLIDER_MAX_RADIUS: f32 = 128.0;

/// Linear-light floor applied to each sample before the power when
/// the exponent is negative (the prototype's `clip(lin, 0.01)`).
pub const NEGATIVE_FLOOR: f32 = 0.01;

/// Guard for linear-light magnitudes (the repository's convention,
/// as in track 18): keeps the powers and disc sums finite for
/// absurd HDR inputs.
const LINEAR_GUARD: f32 = 1.0e30;

/// Summed coverage at or below this is treated as "no coverage":
/// the pixel falls back to its own (floored) colour.
const COVERAGE_EPSILON: f32 = 1.0e-12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Power-mean exponent (the prototype's 3; -2 for the ink look).
    pub exponent: f32,
    /// Disc radius in pixels (the prototype's 9).
    pub radius: f32,
    /// Blend with the input, as a fraction (1 = the full effect).
    pub mix: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            exponent: 3.0,
            radius: 9.0,
            mix: 1.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to the
    /// defaults.
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        Self {
            exponent: sanitize(self.exponent, MIN_EXPONENT, MAX_EXPONENT, d.exponent),
            radius: sanitize(self.radius, MIN_RADIUS, MAX_RADIUS, d.radius),
            mix: sanitize(self.mix, 0.0, 1.0, d.mix),
        }
    }
}

/// The exponent the pipeline actually uses: `p` clamped away from
/// the singularity at 0 (see the module documentation).
pub fn effective_exponent(p: f32) -> f32 {
    if p.abs() >= MIN_ABS_EXPONENT {
        p
    } else if p < 0.0 {
        -MIN_ABS_EXPONENT
    } else {
        MIN_ABS_EXPONENT
    }
}

// ---------------------------------------------------------------------------
// Transfer curves, a row at a time (ae_detmath, no libm). The kit's sRGB
// pair; every result is limited to LINEAR_GUARD.

/// The linear values of finite sRGB values, floored for negative exponents
/// and clamped at 0 otherwise. This is also the no-coverage fallback (the
/// power mean of a single sample is that sample).
fn prepare_slice(v: &mut [f32], negative: bool) {
    let floor = if negative { NEGATIVE_FLOOR } else { 0.0 };
    srgb_to_linear_slice(v);
    v.iter_mut()
        .for_each(|v| *v = v.max(floor).min(LINEAR_GUARD));
}

/// `v = v^y` for `v >= 0`, limited to the linear range. `wide` is scratch.
fn pow_slice(v: &mut [f32], y: f32, wide: &mut Vec<f64>) {
    // `pow(x, 1)` returns `x` exactly.
    if y != 1.0 {
        wide.clear();
        wide.extend(v.iter().map(|&v| v as f64));
        ae_detmath::x4::pow_slice(wide, y as f64);
        for (v, p) in v.iter_mut().zip(wide.iter()) {
            *v = p.min(LINEAR_GUARD as f64) as f32;
        }
    } else {
        v.iter_mut().for_each(|v| *v = v.min(LINEAR_GUARD));
    }
}

// ---------------------------------------------------------------------------
// Disc kernel

/// The disc's tap offsets in a fixed order (row by row). A tap is
/// inside when `dx^2 + dy^2 <= r^2 + r / 2` — the prototype's disc,
/// whose half-pixel slack softens the rasterized edge. At the
/// default radius 9 this is 277 taps.
pub(crate) fn disc_offsets(radius: f32) -> Vec<(i32, i32)> {
    let r = radius as f64;
    let limit = r * r + r * 0.5;
    let extent = radius.ceil() as i32;
    let mut offsets = Vec::new();
    for dy in -extent..=extent {
        for dx in -extent..=extent {
            if (dx * dx + dy * dy) as f64 <= limit {
                offsets.push((dx, dy));
            }
        }
    }
    offsets
}

/// True when the render is the identity (a disc of the centre tap alone).
pub(crate) fn is_identity(s: Settings) -> bool {
    disc_spans(s.radius) == [(0, 0)]
}

/// The disc as row spans `(dy, half width)`, top to bottom: row `dy`
/// of [`disc_offsets`] covers `dx` in `-half..=half`.
pub(crate) fn disc_spans(radius: f32) -> Vec<(i32, i32)> {
    let mut spans: Vec<(i32, i32)> = Vec::new();
    for &(dx, dy) in &disc_offsets(radius) {
        match spans.last_mut() {
            Some(span) if span.0 == dy => span.1 = span.1.max(dx.abs()),
            _ => spans.push((dy, dx.abs())),
        }
    }
    spans
}

// ---------------------------------------------------------------------------
// Disc sums (block sums)
//
// Every packed row is cut into blocks (4 to 32 pixels wide, chosen
// from the radius by [`Grid`]), aligned to the layer's
// x coordinate (the block grid is the same in a tile as in the whole
// layer, so partial renders add in the same order), and three tables
// are built per row, with plain forward additions only:
// `pre[x]` = sum from the block start to x, `suf[x]` = sum from x to
// the block end, `tot[k]` = block k's sum. A disc row span `a..=b`
// (clamped to the row) is then `suf[a] + tot[..] + pre[b]` when it
// crosses a block boundary, and the plain sum of its pixels when it
// stays inside one block; the part of the span beyond the row edge is
// the edge pixel times the number of missing pixels (edge clamping).
// No sum is ever subtracted, so a hot HDR pixel cannot cancel the
// precision of its neighbours (a global prefix difference would).
// This is the GPU's composite (`gpu.rs`), operation for operation.

/// The row tables' block grid: block width `bs` and phase `off`, so
/// buffer x belongs to block `(x + off) / bs`.
///
/// The width is the largest power of two (4..=32) not above the disc's
/// diameter: most spans then cross a block boundary and cost a few
/// table reads, where a span inside one block is added pixel by pixel.
/// The phase aligns the grid to the layer's x coordinate (the input's
/// first pixel is at layer x `x_origin`), so a tile adds in the same
/// order as the whole layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Grid {
    pub bs: usize,
    pub off: usize,
}

impl Grid {
    pub(crate) fn new(radius: f32, x_origin: i32) -> Self {
        let diameter = 2 * (radius.max(0.0).ceil() as usize) + 1;
        // the largest power of two <= the diameter, at least 4; capped at
        // 32 up to radius 32 and at half that power beyond, so a span
        // always covers a few blocks
        let p2 = 1usize << (usize::BITS - 1 - diameter.leading_zeros());
        let bs = p2.clamp(4, (p2 / 2).max(32));
        Grid {
            bs,
            off: x_origin.rem_euclid(bs as i32) as usize,
        }
    }

    /// Number of blocks of a `w`-pixel row.
    pub(crate) fn count(self, w: usize) -> usize {
        (w + self.off).div_ceil(self.bs)
    }

    #[inline(always)]
    fn block(self, x: usize) -> usize {
        (x + self.off) / self.bs
    }
}

/// Per-call worker cap (the kit shares the machine's threads between
/// concurrent renders, see `ae_plugin_kit::parallel::workers_for`).
const MAX_WORKERS: usize = 32;

/// Below this disc extent (px) the spans are short enough that adding
/// their pixels directly beats building the row tables (measured at
/// 1080p: r <= 9 is faster direct, r >= 16 with tables). The direct
/// sum adds each clamped span left to right, independent of any block
/// grid, so partial renders stay bit-identical either way.
const DIRECT_BELOW: usize = 12;

/// True when the disc of `radius` is summed directly (no row tables).
pub(crate) fn direct_sums(radius: f32) -> bool {
    (radius.max(0.0).ceil() as usize) < DIRECT_BELOW
}

// The sums run 64 neighbouring output pixels at a time, one channel after
// the other: each pixel still adds its own terms in the order above, but the
// loads are contiguous because neighbours read neighbouring table entries.
// To treat every pixel alike, the planar rows continue past both edges with
// values that reproduce the clamping:
//   values  0 (a missing pixel of a direct sum adds +0, which changes no sum
//           that started at +0),
//   suf     `suf[0]` on the left, pre: `pre[w - 1]` on the right,
//   tot[x]  the sum of x's block, but 0 in the first and last block and
//           beyond (those are never between a span's two ends).
// Designed in blood/effects/28_powerblur/powerblur.blood.

/// Output pixels per kernel step.
const STEP: usize = 64;

/// Where the planar rows keep pixel 0, and their stride, for a `w`-pixel
/// row and the disc extent `ext`.
#[derive(Clone, Copy)]
struct Rows {
    w: usize,
    pad: usize,
    stride: usize,
}

impl Rows {
    fn new(w: usize, ext: usize) -> Self {
        let pad = ext + STEP;
        Rows {
            w,
            pad,
            stride: (pad + w + pad).next_multiple_of(16),
        }
    }

    /// The pixels of a padded row; the padding becomes `left` / `right`.
    fn body<'a>(&self, row: &'a mut [f32], left: f32, right: f32) -> &'a mut [f32] {
        row[..self.pad].fill(left);
        row[self.pad + self.w..].fill(right);
        &mut row[self.pad..self.pad + self.w]
    }
}

/// Tables per value row: `suf`, `pre`, `tot`.
const TABLES: usize = 3;

/// Fills the three tables (one after the other in `out`) of the pixels
/// `from..to` of one channel's padded value row, extended to whole blocks.
/// Returns the pixel of the tables' first element.
fn build_tables(
    values: &[f32],
    out: &mut [f32],
    g: Grid,
    rows: Rows,
    (from, to): (isize, isize),
) -> isize {
    let w = rows.w;
    let v = &values[rows.pad..rows.pad + w];
    let bs = g.bs as isize;
    let off = g.off as isize;
    let base = (from + off).div_euclid(bs) * bs - off;
    let len = ((to + off + bs - 1).div_euclid(bs) * bs - off - base) as usize;
    let (suf, rest) = out.split_at_mut(out.len() / TABLES);
    let (pre, tot) = rest.split_at_mut(rest.len() / 2);
    let (suf, pre, tot) = (&mut suf[..len], &mut pre[..len], &mut tot[..len]);
    let blocks = g.count(w);
    // The part inside the row, block by block.
    let x0 = base.clamp(0, w as isize) as usize;
    let x1 = (base + len as isize).clamp(0, w as isize) as usize;
    let mut x = x0;
    while x < x1 {
        let k = g.block(x);
        let end = |k: usize| ((k + 1) * g.bs - g.off).min(w);
        let inner = |k: usize| k > 0 && k + 1 < blocks;
        let at = (x as isize - base) as usize;
        let (n, e) = (end(k) - x, end(k));
        // Two whole blocks side by side: their sums wait for each other's
        // additions no more than for their own.
        if n == g.bs && e + n <= x1 {
            let (a, b) = v[x..x + 2 * n].split_at(n);
            let (pre_a, pre_b) = pre[at..at + 2 * n].split_at_mut(n);
            let (suf_a, suf_b) = suf[at..at + 2 * n].split_at_mut(n);
            let mut s = [0.0f32; 4];
            for i in 0..n {
                s[0] += a[i];
                s[1] += b[i];
                s[2] += a[n - 1 - i];
                s[3] += b[n - 1 - i];
                pre_a[i] = s[0];
                pre_b[i] = s[1];
                suf_a[n - 1 - i] = s[2];
                suf_b[n - 1 - i] = s[3];
            }
            tot[at..at + n].fill(if inner(k) { s[0] } else { 0.0 });
            tot[at + n..at + 2 * n].fill(if inner(k + 1) { s[1] } else { 0.0 });
            x += 2 * n;
            continue;
        }
        let (mut up, mut down) = (0.0f32, 0.0f32);
        for i in 0..n {
            up += v[x + i];
            pre[at + i] = up;
            down += v[e - 1 - i];
            suf[at + n - 1 - i] = down;
        }
        tot[at..at + n].fill(if inner(k) { up } else { 0.0 });
        x = e;
    }
    // Beyond the edges.
    let left = ((-base).max(0) as usize).min(len);
    if left > 0 {
        suf[..left].fill(
            v[..(g.bs - g.off).min(w)]
                .iter()
                .rev()
                .fold(0.0, |a, b| a + b),
        );
        pre[..left].fill(0.0);
        tot[..left].fill(0.0);
    }
    let right = ((w as isize - base).max(0) as usize).min(len);
    if right < len {
        let start = ((blocks - 1) * g.bs).max(g.off) - g.off;
        pre[right..].fill(v[start..].iter().fold(0.0, |a, b| a + b));
        suf[right..].fill(0.0);
        tot[right..].fill(0.0);
    }
    base
}

/// Each pixel's block number (of the pixel clamped to the row), padded.
fn block_numbers(g: Grid, rows: Rows) -> Vec<f32> {
    let last = rows.w as isize - 1;
    (0..rows.stride as isize)
        .map(|i| g.block((i - rows.pad as isize).clamp(0, last) as usize) as f32)
        .collect()
}

/// Eight f32 lanes, so that the kernel is written once for AVX2 and once
/// more for the compiler to vectorise as it can.
trait Lanes: Copy {
    /// # Safety
    /// Eight readable values at `p` (and the CPU has the instructions, here
    /// and below).
    unsafe fn load(p: *const f32) -> Self;
    /// # Safety
    /// Eight writable values at `p`.
    unsafe fn store(self, p: *mut f32);
    unsafe fn splat(v: f32) -> Self;
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    /// max(self, 0).
    unsafe fn positive(self) -> Self;
    /// All bits set where `self < o`.
    unsafe fn less(self, o: Self) -> Self;
    unsafe fn and(self, mask: Self) -> Self;
    unsafe fn any(self) -> bool;
}

/// Eight lanes in plain Rust.
#[derive(Clone, Copy)]
struct Plain([f32; 8]);

impl Plain {
    #[inline(always)]
    fn zip(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        let mut v = self.0;
        for i in 0..8 {
            v[i] = f(v[i], o.0[i]);
        }
        Plain(v)
    }
}

impl Lanes for Plain {
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        // SAFETY: the caller's promise.
        Plain(unsafe { p.cast::<[f32; 8]>().read_unaligned() })
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        // SAFETY: the caller's promise.
        unsafe { p.cast::<[f32; 8]>().write_unaligned(self.0) }
    }
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Plain([v; 8])
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        self.zip(o, |a, b| a + b)
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        self.zip(o, |a, b| a - b)
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        self.zip(o, |a, b| a * b)
    }
    #[inline(always)]
    unsafe fn positive(self) -> Self {
        self.zip(self, |a, _| if a > 0.0 { a } else { 0.0 })
    }
    #[inline(always)]
    unsafe fn less(self, o: Self) -> Self {
        self.zip(o, |a, b| f32::from_bits(if a < b { !0 } else { 0 }))
    }
    #[inline(always)]
    unsafe fn and(self, mask: Self) -> Self {
        self.zip(mask, |a, m| f32::from_bits(a.to_bits() & m.to_bits()))
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        self.0.iter().any(|m| m.to_bits() != 0)
    }
}

#[cfg(target_arch = "x86_64")]
impl Lanes for std::arch::x86_64::__m256 {
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        // SAFETY: the caller's promises; so for all of these.
        unsafe { std::arch::x86_64::_mm256_loadu_ps(p) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { std::arch::x86_64::_mm256_storeu_ps(p, self) }
    }
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        unsafe { std::arch::x86_64::_mm256_set1_ps(v) }
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_add_ps(self, o) }
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_sub_ps(self, o) }
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_mul_ps(self, o) }
    }
    #[inline(always)]
    unsafe fn positive(self) -> Self {
        unsafe { std::arch::x86_64::_mm256_max_ps(self, Self::splat(0.0)) }
    }
    #[inline(always)]
    unsafe fn less(self, o: Self) -> Self {
        use std::arch::x86_64::{_mm256_cmp_ps, _CMP_LT_OQ};
        unsafe { _mm256_cmp_ps::<_CMP_LT_OQ>(self, o) }
    }
    #[inline(always)]
    unsafe fn and(self, mask: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_and_ps(self, mask) }
    }
    #[inline(always)]
    unsafe fn any(self) -> bool {
        unsafe { std::arch::x86_64::_mm256_movemask_ps(self) != 0 }
    }
}

/// One output row of one channel, summed directly.
struct Disc<'a> {
    rows: Rows,
    /// The channel's value rows.
    values: &'a [f32],
    /// Half width and start of the padded value row, top to bottom.
    spans: &'a [(usize, usize)],
}

/// Lanes per step.
const VECS: usize = STEP / 8;

/// The first and the last pixel of `row` times the number of pixels a span
/// misses beyond them, for the eight outputs from `x` on.
#[inline(always)]
unsafe fn edges<L: Lanes>(row: *const f32, w: usize, x: usize, half: usize) -> (L, L) {
    // SAFETY: the caller's: `row` has `w` pixels.
    unsafe {
        let steps = L::load([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0].as_ptr());
        let (first, last) = (L::splat(*row), L::splat(*row.add(w - 1)));
        let at = |k: isize| L::splat((k + x as isize) as f32).add(steps);
        let left = L::splat(0.0).sub(at(-(half as isize))).positive();
        let right = at(half as isize - (w as isize - 1)).positive();
        (left.mul(first), right.mul(last))
    }
}

/// The direct disc sums of the outputs `x..x + STEP`.
#[inline(always)]
unsafe fn sum_step<L: Lanes>(d: &Disc, x: usize, out: *mut f32) {
    let w = d.rows.w;
    // SAFETY: `sum_row` checked that every span's rows are inside the
    // slices; x + STEP + half <= stride - pad.
    unsafe {
        let mut acc = [L::splat(0.0); VECS];
        for &(half, value_row) in d.spans {
            let row = d.values.as_ptr().add(value_row + d.rows.pad);
            let a = row.add(x).wrapping_sub(half);
            for k in 0..=2 * half {
                for (v, acc) in acc.iter_mut().enumerate() {
                    *acc = acc.add(L::load(a.add(k + 8 * v)));
                }
            }
            if x < half || x + STEP + half > w {
                for (v, acc) in acc.iter_mut().enumerate() {
                    let (left, right) = edges(row, w, x + 8 * v, half);
                    *acc = acc.add(left).add(right);
                }
            }
        }
        for (v, acc) in acc.iter().enumerate() {
            acc.store(out.add(8 * v));
        }
    }
}

/// The direct disc sums of the outputs `from..to` (`from` a multiple of
/// [`STEP`]). `out` starts at pixel 0 and has room for whole steps.
fn sum_row(d: &Disc, from: usize, to: usize, out: &mut [f32]) {
    let rows = d.rows;
    let end = to.min(rows.w).next_multiple_of(STEP);
    assert!(from % STEP == 0 && end <= out.len() && end + rows.pad <= rows.stride);
    for &(half, value_row) in d.spans {
        assert!(half + STEP <= rows.pad && value_row + rows.stride <= d.values.len());
    }
    #[inline(always)]
    unsafe fn all<L: Lanes>(d: &Disc, from: usize, end: usize, out: &mut [f32]) {
        for x in (from..end).step_by(STEP) {
            // SAFETY: checked above.
            unsafe { sum_step::<L>(d, x, out.as_mut_ptr().add(x)) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn all_avx2(d: &Disc, from: usize, end: usize, out: &mut [f32]) {
            unsafe { all::<std::arch::x86_64::__m256>(d, from, end, out) }
        }
        if ae_detmath::x4::available() {
            // SAFETY: AVX2 is present; the ranges are checked above.
            return unsafe { all_avx2(d, from, end, out) };
        }
    }
    // SAFETY: the ranges are checked above.
    unsafe { all::<Plain>(d, from, end, out) }
}

/// Output rows that share their input rows' tables.
const TABLE_BLOCK: usize = 64;

/// A half width of the disc: its rows `dy` and its runs.
struct Half {
    half: usize,
    dys: Vec<i32>,
    runs: Vec<Run>,
}

/// The disc's distinct half widths.
fn disc_halves(spans: &[(i32, i32)], tables: BlockTables) -> Vec<Half> {
    let mut halves: Vec<Half> = Vec::new();
    for &(dy, half) in spans {
        let half = half as usize;
        match halves.iter_mut().find(|h| h.half == half) {
            Some(h) => h.dys.push(dy),
            None => halves.push(Half {
                half,
                dys: vec![dy],
                runs: tables.runs(half),
            }),
        }
    }
    halves
}

/// Outputs of neighbouring blocks that are summed together: vectors of eight
/// blocks.
const TILE_VECS: usize = 2;
const TILE: usize = 8 * TILE_VECS;

/// Output rows summed at a time; their sums stay in the L1 cache.
const SUM_ROWS: usize = 32;

/// The outputs at the same place of their blocks (`first..first + len`) need
/// the same terms at every block, so whole vectors hold the same places of
/// eight neighbouring blocks: no lane ever waits for a longer span.
struct Run {
    first: usize,
    len: usize,
    /// Where the terms of place `first` are in the block tables, in the order
    /// they are added. The first and the last one move on with the place...
    terms: Vec<usize>,
    /// ...and those between them only when they are single pixels: whole
    /// blocks do not.
    pixels: bool,
}

/// A row's tables by place in the block, then block: values, `suf`, `pre`
/// (whose last place is `tot`), `bs * width` each.
#[derive(Clone, Copy)]
struct BlockTables {
    bs: usize,
    /// Blocks before the tile's first one, and in all (a multiple of 8).
    pad: usize,
    width: usize,
}

impl BlockTables {
    fn new(g: Grid, ext: usize) -> Self {
        let pad = ext.div_ceil(g.bs);
        BlockTables {
            bs: g.bs,
            pad,
            width: (TILE + 2 * pad).next_multiple_of(8),
        }
    }

    /// The runs of the half width `half`.
    fn runs(&self, half: usize) -> Vec<Run> {
        let bs = self.bs as isize;
        let half = half as isize;
        let mut runs: Vec<Run> = Vec::new();
        for place in 0..bs {
            let (a, b) = (place - half, place + half);
            let (ka, kb) = (a.div_euclid(bs), b.div_euclid(bs));
            let at = |table: isize, place: isize, block: isize| {
                ((table * bs + place) * self.width as isize + self.pad as isize + block) as usize
            };
            let pixels = ka == kb;
            let terms: Vec<usize> = if pixels {
                (a..=b).map(|i| at(0, i.rem_euclid(bs), ka)).collect()
            } else {
                let whole = (ka + 1..kb).map(|k| at(2, bs - 1, k));
                std::iter::once(at(1, a.rem_euclid(bs), ka))
                    .chain(whole)
                    .chain([at(2, b.rem_euclid(bs), kb)])
                    .collect()
            };
            if let Some(run) = runs.last_mut() {
                let step = run.len * self.width;
                let ends = |t: &[usize]| (t[0], t[t.len() - 1]);
                let (first, last) = ends(&run.terms);
                if run.pixels == pixels
                    && run.terms.len() == terms.len()
                    && ends(&terms) == (first + step, last + step)
                {
                    run.len += 1;
                    continue;
                }
            }
            runs.push(Run {
                first: place as usize,
                len: 1,
                terms,
                pixels,
            });
        }
        for run in &runs {
            let moved = (run.len - 1) * self.width;
            let end = 3 * self.bs * self.width;
            let (first, last) = (run.terms[0], run.terms[run.terms.len() - 1]);
            assert!(first.max(last) + moved + TILE <= end);
            let stay = if run.pixels { moved } else { 0 };
            assert!(run.terms.iter().all(|t| t + stay + TILE <= end));
        }
        runs
    }

    /// The tables of the values already in place.
    #[inline(always)]
    unsafe fn build<L: Lanes>(&self, values: &[f32], out: &mut [f32]) {
        let len = self.bs * self.width;
        assert!(values.len() >= len && out.len() >= 3 * len);
        for b in (0..self.width).step_by(8) {
            // SAFETY: b + 8 <= width.
            unsafe {
                let v = values.as_ptr().add(b);
                let out = out.as_mut_ptr().add(b);
                let (mut up, mut down) = (L::splat(0.0), L::splat(0.0));
                for i in 0..self.bs {
                    let (first, last) = (i * self.width, (self.bs - 1 - i) * self.width);
                    let value = L::load(v.add(first));
                    value.store(out.add(first));
                    up = up.add(value);
                    up.store(out.add(2 * len + first));
                    down = down.add(L::load(v.add(last)));
                    down.store(out.add(len + last));
                }
            }
        }
    }
}

const ONLY: usize = usize::MAX - 1;

/// Adds a run's terms to the sums at `targets`, up to four at a time.
/// Sums are ordered by place, then block.
#[inline(always)]
unsafe fn add_run<L: Lanes>(
    run: &Run,
    tables: &[f32],
    width: usize,
    targets: &[usize],
    acc: &mut [Eight],
) {
    /// `M`: number of terms between the first and the last, if it is known;
    /// ONLY: the first term is the last one.
    #[inline(always)]
    unsafe fn some<L: Lanes, const N: usize, const M: usize>(
        run: &Run,
        tables: &[f32],
        width: usize,
        targets: &[usize],
        acc: &mut [Eight],
    ) {
        let mut at = [std::ptr::null_mut::<f32>(); N];
        for (at, &t) in at.iter_mut().zip(targets) {
            *at = acc[t + run.first * TILE_VECS..][..run.len * TILE_VECS]
                .as_mut_ptr()
                .cast();
        }
        let ends = 1..run.terms.len().max(2) - 1;
        let (mut first, mut last) = (run.terms[0], run.terms[run.terms.len() - 1]);
        let mut between = &run.terms[ends];
        if M < ONLY {
            between = &between[..M];
        }
        let step = if run.pixels { width } else { 0 };
        let mut moved = 0;
        // SAFETY: `BlockTables::runs` keeps the terms inside the tables, whose
        // size `add_row` checks.
        unsafe {
            let tables = tables.as_ptr();
            for place in 0..run.len {
                for v in 0..TILE_VECS {
                    let mut sums = [L::splat(0.0); N];
                    for (s, at) in sums.iter_mut().zip(at) {
                        *s = L::load(at.add((place * TILE_VECS + v) * 8));
                    }
                    if M != ONLY {
                        let term = L::load(tables.add(first + 8 * v));
                        for s in &mut sums {
                            *s = s.add(term);
                        }
                    }
                    for t in between {
                        let term = L::load(tables.add(t + moved + 8 * v));
                        for s in &mut sums {
                            *s = s.add(term);
                        }
                    }
                    let term = L::load(tables.add(last + 8 * v));
                    for (s, at) in sums.iter_mut().zip(at) {
                        s.add(term).store(at.add((place * TILE_VECS + v) * 8));
                    }
                }
                first += width;
                last += width;
                moved += step;
            }
        }
    }
    #[inline(always)]
    unsafe fn all<L: Lanes, const N: usize>(
        run: &Run,
        tables: &[f32],
        width: usize,
        targets: &[usize],
        acc: &mut [Eight],
    ) {
        // SAFETY: the caller's.
        unsafe {
            match run.terms.len() {
                1 => some::<L, N, ONLY>(run, tables, width, targets, acc),
                2 => some::<L, N, 0>(run, tables, width, targets, acc),
                3 => some::<L, N, 1>(run, tables, width, targets, acc),
                4 => some::<L, N, 2>(run, tables, width, targets, acc),
                _ => some::<L, N, { usize::MAX }>(run, tables, width, targets, acc),
            }
        }
    }
    for targets in targets.chunks(4) {
        // SAFETY: the caller's.
        unsafe {
            match targets.len() {
                1 => all::<L, 1>(run, tables, width, targets, acc),
                2 => all::<L, 2>(run, tables, width, targets, acc),
                3 => all::<L, 3>(run, tables, width, targets, acc),
                _ => all::<L, 4>(run, tables, width, targets, acc),
            }
        }
    }
}

/// `to[y * columns + x] = from[x * rows + y]`; both multiples of eight.
fn transpose(from: &[f32], to: &mut [f32], rows: usize, columns: usize) {
    assert!(rows % 8 == 0 && columns % 8 == 0);
    assert!(from.len() >= rows * columns && to.len() >= rows * columns);
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(from: &[f32], to: &mut [f32], rows: usize, columns: usize) {
            for y in (0..rows).step_by(8) {
                for x in (0..columns).step_by(8) {
                    // SAFETY: the 8x8 block at (x, y) is inside.
                    unsafe {
                        let from = from.as_ptr().add(x * rows + y);
                        let to = to.as_mut_ptr().add(y * columns + x);
                        let mut a = [_mm256_setzero_ps(); 8];
                        for (i, a) in a.iter_mut().enumerate() {
                            *a = _mm256_loadu_ps(from.add(i * rows));
                        }
                        let mut b = a;
                        for i in 0..4 {
                            b[2 * i] = _mm256_unpacklo_ps(a[2 * i], a[2 * i + 1]);
                            b[2 * i + 1] = _mm256_unpackhi_ps(a[2 * i], a[2 * i + 1]);
                        }
                        for i in [0, 4] {
                            a[i] = _mm256_shuffle_ps::<0x44>(b[i], b[i + 2]);
                            a[i + 1] = _mm256_shuffle_ps::<0xee>(b[i], b[i + 2]);
                            a[i + 2] = _mm256_shuffle_ps::<0x44>(b[i + 1], b[i + 3]);
                            a[i + 3] = _mm256_shuffle_ps::<0xee>(b[i + 1], b[i + 3]);
                        }
                        for i in 0..4 {
                            let low = _mm256_permute2f128_ps::<0x20>(a[i], a[i + 4]);
                            let high = _mm256_permute2f128_ps::<0x31>(a[i], a[i + 4]);
                            _mm256_storeu_ps(to.add(i * columns), low);
                            _mm256_storeu_ps(to.add((i + 4) * columns), high);
                        }
                    }
                }
            }
        }
        if ae_detmath::x4::available() {
            // SAFETY: AVX2 is present, the lengths are checked.
            return unsafe { avx2(from, to, rows, columns) };
        }
    }
    for (y, to) in to[..rows * columns].chunks_exact_mut(columns).enumerate() {
        for (x, to) in to.iter_mut().enumerate() {
            *to = from[x * rows + y];
        }
    }
}

/// The disc sums through the row tables.
///
/// The loops run by input row: a pixel's spans still arrive from top to
/// bottom, but one row's tables are read once for all the output rows they
/// belong to. Output rows at which the disc is equally wide add exactly the
/// same terms, so the terms are looked up once and added to each of them.
struct TableSums<'a> {
    rows: Rows,
    grid: Grid,
    channels: usize,
    h: usize,
    /// The channels' padded value rows, row by row.
    values: &'a [f32],
    blocks: Vec<f32>,
    halves: Vec<Half>,
    by_block: BlockTables,
    ext: usize,
}

/// Eight aligned lanes in memory.
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Eight([f32; 8]);

/// The tables of one row: `suf` at pixel 0 (possibly out of bounds, only
/// offset), and the distance to `pre` and from there to `tot`.
#[derive(Clone, Copy)]
struct Tables {
    suf: *const f32,
    stride: usize,
}

impl TableSums<'_> {
    /// The sums of channel `c` for the output rows from `y0` on, `out.len() /
    /// len` rows of `len` (w in whole steps). `skip` marks the steps nobody
    /// needs, row by row.
    fn sum(&self, c: usize, y0: usize, skip: &[bool], out: &mut [f32]) {
        let w = self.rows.w;
        let len = w.next_multiple_of(STEP);
        let count = out.len() / len;
        assert!(self.values.len() >= self.h * self.channels * self.rows.stride);
        assert!(skip.len() >= count * len / STEP);
        // The blocks no span reaches beyond the row from.
        let Grid { bs, off } = self.grid;
        let b0 = (self.ext + off).div_ceil(bs);
        let b1 = (w + off).saturating_sub(self.ext) / bs;
        if b1 < b0 + 8 {
            return self.sum_edges(c, y0, skip, 0..w, out);
        }
        self.sum_edges(c, y0, skip, 0..b0 * bs - off, out);
        self.sum_edges(c, y0, skip, (b1 * bs - off) / STEP * STEP..w, out);
        self.sum_blocks(c, y0, skip, b0..b1, out);
    }

    /// The row of channel `c` that stands for row `y`, clamped to the frame.
    fn row(&self, y: i32) -> usize {
        y.clamp(0, self.h as i32 - 1) as usize
    }

    /// [`Self::sum`] of the outputs in `blocks`.
    fn sum_blocks(
        &self,
        c: usize,
        y0: usize,
        skip: &[bool],
        blocks: std::ops::Range<usize>,
        out: &mut [f32],
    ) {
        let Grid { bs, off } = self.grid;
        let (w, rows, t) = (self.rows.w, self.rows, self.by_block);
        let len = w.next_multiple_of(STEP);
        let count = out.len() / len;
        let ext = self.ext as i32;
        let (first, last) = (y0 as i32 - ext, (y0 + count) as i32 + ext);
        let (r0, r1) = (self.row(first), self.row(last - 1) + 1);
        let size = bs * t.width;
        let mut values = vec![0.0f32; (r1 - r0) * size];
        let mut whole = vec![0.0f32; size];
        let mut tables = vec![0.0f32; 3 * size];
        let sums = bs * TILE_VECS;
        let mut acc = vec![Eight([0.0; 8]); SUM_ROWS * sums];
        let mut sorted = vec![0.0f32; bs * TILE];
        let mut targets = Vec::with_capacity(SUM_ROWS);
        for b in blocks.clone().step_by(TILE) {
            // The rows' pixels by place; beyond the row they are 0.
            let x0 = ((b - t.pad) * bs) as isize - off as isize + rows.pad as isize;
            for (r, values) in (r0..r1).zip(values.chunks_exact_mut(size)) {
                let row = &self.values[(r * self.channels + c) * rows.stride..][..rows.stride];
                let from = if x0 >= 0 && x0 as usize + size <= row.len() {
                    &row[x0 as usize..][..size]
                } else {
                    let start = x0.max(0) as usize;
                    let end = (x0 + size as isize).min(row.len() as isize) as usize;
                    whole.fill(0.0);
                    whole[(start as isize - x0) as usize..][..end - start]
                        .copy_from_slice(&row[start..end]);
                    &whole
                };
                transpose(from, values, bs, t.width);
            }
            let x0 = b * bs - off;
            let x1 = (b + TILE).min(blocks.end) * bs - off;
            let skipped = |i: usize| {
                skip[i * len / STEP..][x0 / STEP..x1.div_ceil(STEP)]
                    .iter()
                    .all(|s| *s)
            };
            for i0 in (0..count).step_by(SUM_ROWS) {
                let i1 = (i0 + SUM_ROWS).min(count);
                let used: [bool; SUM_ROWS] =
                    std::array::from_fn(|i| i0 + i < i1 && !skipped(i0 + i));
                if !used.contains(&true) {
                    continue;
                }
                acc.fill(Eight([0.0; 8]));
                let top = (y0 + i0) as i32;
                for y in top - ext..(y0 + i1) as i32 + ext {
                    let values = &values[(self.row(y) - r0) * size..][..size];
                    self.add_row(y - top, values, &used, &mut tables, &mut targets, &mut acc);
                }
                for i in (i0..i1).filter(|i| used[i - i0]) {
                    let acc = &acc[(i - i0) * sums..][..sums];
                    // SAFETY: eight floats each.
                    let acc = unsafe { std::slice::from_raw_parts(acc.as_ptr().cast(), 8 * sums) };
                    transpose(acc, &mut sorted, TILE, bs);
                    out[i * len + x0..i * len + x1].copy_from_slice(&sorted[..x1 - x0]);
                }
            }
        }
    }

    /// Adds an input row (`y` rows below the first output row) to the sums of
    /// the `used` output rows it belongs to.
    fn add_row(
        &self,
        y: i32,
        values: &[f32],
        used: &[bool; SUM_ROWS],
        tables: &mut [f32],
        targets: &mut Vec<usize>,
        acc: &mut [Eight],
    ) {
        #[inline(always)]
        unsafe fn add<L: Lanes>(
            s: &TableSums,
            y: i32,
            values: &[f32],
            used: &[bool; SUM_ROWS],
            tables: &mut [f32],
            targets: &mut Vec<usize>,
            acc: &mut [Eight],
        ) {
            assert!(tables.len() >= 3 * s.by_block.bs * s.by_block.width);
            // SAFETY: the caller's: the CPU has the instructions.
            unsafe {
                s.by_block.build::<L>(values, tables);
                for half in &s.halves {
                    targets.clear();
                    for dy in &half.dys {
                        let i = y - dy;
                        if (0..SUM_ROWS as i32).contains(&i) && used[i as usize] {
                            targets.push(i as usize * s.grid.bs * TILE_VECS);
                        }
                    }
                    for run in &half.runs {
                        add_run::<L>(run, tables, s.by_block.width, targets, acc);
                    }
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2")]
            unsafe fn avx2(
                s: &TableSums,
                y: i32,
                values: &[f32],
                used: &[bool; SUM_ROWS],
                tables: &mut [f32],
                targets: &mut Vec<usize>,
                acc: &mut [Eight],
            ) {
                type L = std::arch::x86_64::__m256;
                unsafe { add::<L>(s, y, values, used, tables, targets, acc) }
            }
            if ae_detmath::x4::available() {
                // SAFETY: AVX2 is present.
                return unsafe { avx2(self, y, values, used, tables, targets, acc) };
            }
        }
        // SAFETY: nothing needed.
        unsafe { add::<Plain>(self, y, values, used, tables, targets, acc) }
    }

    /// [`Self::sum`] of the outputs `range` (from a whole step on), whose
    /// spans may reach beyond the row.
    fn sum_edges(
        &self,
        c: usize,
        y0: usize,
        skip: &[bool],
        range: std::ops::Range<usize>,
        out: &mut [f32],
    ) {
        let (w, rows) = (self.rows.w, self.rows);
        let len = w.next_multiple_of(STEP);
        let count = out.len() / len;
        assert!(self.blocks.len() >= rows.stride && self.ext + STEP <= rows.pad);
        assert!(self.halves.iter().all(|h| h.half <= self.ext));
        assert!(range.start % STEP == 0 && range.end <= w);
        let first = y0 as i32 - self.ext as i32;
        let last = (y0 + count + self.ext) as i32;
        let (r0, r1) = (self.row(first), self.row(last - 1) + 1);
        // Tiles whose tables stay in the cache.
        let reach = self.ext + 8;
        let tile = ((1usize << 16) / (r1 - r0)).clamp(2 * STEP, 1 << 16) / STEP * STEP;
        let tile = tile.min(range.len().next_multiple_of(STEP));
        let stride = tile + 2 * reach + 2 * self.grid.bs;
        let mut tables = vec![0.0f32; (r1 - r0) * TABLES * stride];
        let mut terms = vec![Eight([0.0; 8]); VECS * (self.grid.bs + self.ext / 2 + 8)];
        let mut acc = vec![Eight([0.0; 8]); count * VECS];
        let mut targets = Vec::with_capacity(count);
        for x0 in range.clone().step_by(tile.max(STEP)) {
            let reached = (x0 as isize - reach as isize, (x0 + tile + reach) as isize);
            let mut base = 0;
            for (r, out) in (r0..r1).zip(tables.chunks_exact_mut(TABLES * stride)) {
                let values = &self.values[(r * self.channels + c) * rows.stride..][..rows.stride];
                base = build_tables(values, out, self.grid, rows, reached);
            }
            for x in (x0..(x0 + tile).min(range.end)).step_by(STEP) {
                let skipped = |i: usize| skip[(i * len + x) / STEP];
                if (0..count).all(skipped) {
                    continue;
                }
                acc.fill(Eight([0.0; 8]));
                for y in first..last {
                    let r = self.row(y);
                    let at = (r - r0) * TABLES * stride;
                    let tables = Tables {
                        suf: tables[at..].as_ptr().wrapping_offset(-base),
                        stride,
                    };
                    let row = (r * self.channels + c) * rows.stride + rows.pad;
                    let row = self.values[row..].as_ptr();
                    for h in &self.halves {
                        targets.clear();
                        targets.extend(h.dys.iter().filter_map(|dy| {
                            let i = y - dy - y0 as i32;
                            let ok = (0..count as i32).contains(&i) && !skipped(i as usize);
                            ok.then_some(i as usize * VECS)
                        }));
                        if targets.is_empty() {
                            continue;
                        }
                        // SAFETY: the tables cover the tile and the disc's
                        // extent, the value rows and block numbers the row
                        // and their padding; `acc` has VECS elements at every
                        // target.
                        unsafe {
                            self.add_spans(tables, row, x, h.half, &mut terms, &targets, &mut acc)
                        };
                    }
                }
                for (i, acc) in acc.chunks_exact(VECS).enumerate() {
                    for (out, v) in out[i * len + x..][..STEP].chunks_exact_mut(8).zip(acc) {
                        out.copy_from_slice(&v.0);
                    }
                }
            }
        }
    }

    /// Adds the spans of half width `half` around the outputs `x..x + STEP`
    /// of one row to the sums at `targets`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn add_spans(
        &self,
        tables: Tables,
        row: *const f32,
        x: usize,
        half: usize,
        terms: &mut [Eight],
        targets: &[usize],
        acc: &mut [Eight],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn avx2(
                s: &TableSums,
                tables: Tables,
                row: *const f32,
                x: usize,
                half: usize,
                terms: &mut [Eight],
                targets: &[usize],
                acc: &mut [Eight],
            ) {
                unsafe {
                    type L = std::arch::x86_64::__m256;
                    let ends = s.terms::<L>(tables, row, x, half, terms);
                    add_terms::<L>(terms, ends, targets, acc);
                }
            }
            if ae_detmath::x4::available() {
                // SAFETY: AVX2 is present; the rest is the caller's.
                return unsafe { avx2(self, tables, row, x, half, terms, targets, acc) };
            }
        }
        // SAFETY: the caller's.
        unsafe {
            let ends = self.terms::<Plain>(tables, row, x, half, terms);
            add_terms::<Plain>(terms, ends, targets, acc);
        }
    }

    /// The terms of the eight spans of every vector in the order they are
    /// added, vector after vector; returns where each vector's terms end. A
    /// lane with fewer terms than its neighbours gets +0 in between, which
    /// changes no sum that started at +0.
    #[inline(always)]
    unsafe fn terms<L: Lanes>(
        &self,
        tables: Tables,
        row: *const f32,
        x: usize,
        half: usize,
        terms: &mut [Eight],
    ) -> [usize; VECS] {
        let w = self.rows.w;
        let bs = self.grid.bs;
        // Blocks between the ends: `inner`, and one more where the span's
        // phase makes it touch another block.
        let inner = 2 * half / bs;
        let edge = x < half || x + STEP + half > w;
        let mut n = 0;
        let mut ends = [0; VECS];
        // SAFETY: the caller's; at most max(2 half + 1, inner + 2) terms and
        // two edges per vector, and 2 half + 1 > bs only when the span
        // crosses blocks.
        unsafe {
            // Not closures: those would not be inlined into the AVX2 copy.
            macro_rules! push {
                ($v:expr) => {
                    L::store($v, terms[n].0.as_mut_ptr());
                    n += 1;
                };
            }
            for (v, end) in ends.iter_mut().enumerate() {
                let at = x + 8 * v;
                let suf = tables.suf.wrapping_add(at).wrapping_sub(half);
                let pre = suf.wrapping_add(tables.stride + 2 * half);
                let tot = suf.wrapping_add(2 * tables.stride);
                let block = self.blocks.as_ptr().add(self.rows.pad + at - half);
                let first = L::load(block);
                let last = L::load(block.add(2 * half));
                let crossing = first.less(last);
                let within = last.less(first.add(L::splat(1.0)));
                let across = crossing.any();
                if within.any() {
                    // Pixels no lane reads inside the row are 0.
                    let from = half.saturating_sub(at + 7);
                    let to = (2 * half).min((w + half).saturating_sub(at + 1));
                    let a = row.wrapping_add(at).wrapping_sub(half);
                    if !across {
                        for k in from..=to {
                            push!(L::load(a.add(k)));
                        }
                    } else if inner == 0 && from < to {
                        // Lanes inside one block add their pixels, the others
                        // two sums: those can share the first and last term.
                        let start = L::load(a.add(from)).and(within);
                        push!(start.add(L::load(suf).and(crossing)));
                        for k in from + 1..to {
                            push!(L::load(a.add(k)).and(within));
                        }
                        let stop = L::load(a.add(to)).and(within);
                        push!(stop.add(L::load(pre).and(crossing)));
                    } else {
                        for k in from..=to {
                            push!(L::load(a.add(k)).and(within));
                        }
                        push!(L::load(suf).and(crossing));
                        for t in 1..=inner {
                            let between = L::load(block.add(t * bs)).less(last);
                            push!(L::load(tot.wrapping_add(t * bs)).and(between));
                        }
                        push!(L::load(pre).and(crossing));
                    }
                } else {
                    push!(L::load(suf));
                    for t in 1..=inner {
                        let v = L::load(tot.wrapping_add(t * bs));
                        if t < inner && !edge {
                            push!(v);
                            continue;
                        }
                        let between = L::load(block.add(t * bs)).less(last);
                        if between.any() {
                            push!(v.and(between));
                        }
                    }
                    push!(L::load(pre));
                }
                if edge {
                    let (left, right) = edges::<L>(row, w, at, half);
                    push!(left);
                    push!(right);
                }
                *end = n;
            }
        }
        ends
    }
}

/// Adds every vector's terms to its sums at each target, up to four targets
/// at a time.
#[inline(always)]
unsafe fn add_terms<L: Lanes>(
    terms: &[Eight],
    ends: [usize; VECS],
    targets: &[usize],
    acc: &mut [Eight],
) {
    #[inline(always)]
    unsafe fn some<L: Lanes, const N: usize>(
        terms: &[Eight],
        ends: [usize; VECS],
        targets: &[usize],
        acc: &mut [Eight],
    ) {
        let targets: [usize; N] = std::array::from_fn(|i| targets[i]);
        let mut start = 0;
        for (v, end) in ends.into_iter().enumerate() {
            // SAFETY: eight lanes each.
            unsafe {
                let mut sums = [L::splat(0.0); N];
                for (s, t) in sums.iter_mut().zip(targets) {
                    *s = L::load(acc[t + v].0.as_ptr());
                }
                for term in &terms[start..end] {
                    let term = L::load(term.0.as_ptr());
                    for s in &mut sums {
                        *s = s.add(term);
                    }
                }
                for (t, s) in targets.into_iter().zip(sums) {
                    s.store(acc[t + v].0.as_mut_ptr());
                }
            }
            start = end;
        }
    }
    for targets in targets.chunks(4) {
        // SAFETY: the caller's.
        unsafe {
            match targets.len() {
                1 => some::<L, 1>(terms, ends, targets, acc),
                2 => some::<L, 2>(terms, ends, targets, acc),
                3 => some::<L, 3>(terms, ends, targets, acc),
                _ => some::<L, 4>(terms, ends, targets, acc),
            }
        }
    }
}

/// Output rows per band. The tables are built per band (its rows plus
/// the disc extent above and below), which bounds their memory, and
/// the render checks for cancellation and re-reads the worker count
/// between bands.
fn band_rows(h: usize, ext: usize) -> usize {
    h.div_ceil(8).max(64).max(2 * ext).min(h.max(1))
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    run_image(settings, input, 0, None, &mut || false).expect("an uncancelled render completes")
}

/// Like [`render`] for an input whose first pixel is at layer x
/// `x_origin`, but `cancel` is polled (on the calling thread) between
/// stages and bands; once it returns true the render stops and returns
/// `None`. The worker count is re-read between bands.
#[allow(dead_code)] // the preview and FFI render uncancellably
pub fn render_cancellable(
    settings: Settings,
    input: &Image,
    x_origin: i32,
    cancel: &mut dyn FnMut() -> bool,
) -> Option<Image> {
    run_image(settings, input, x_origin, None, cancel)
}

/// `region` of the result. The whole input is rendered and cropped:
/// equal to the same pixels of [`render`].
#[allow(dead_code)] // the plug-in renders through gpu::render_region
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render_region_at(settings, input, region, 0)
}

/// [`render_region`] for an input whose first pixel is at layer x
/// `x_origin`. With the input grown by [`margin`] around the region
/// (clipped to the layer), the result equals the same pixels of the
/// whole-layer render, bit for bit.
#[allow(dead_code)] // the plug-in renders through gpu::render_region
pub fn render_region_at(settings: Settings, input: &Image, region: Region, x_origin: i32) -> Image {
    let full = run_image(settings, input, x_origin, None, &mut || false)
        .expect("an uncancelled render completes");
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

/// The input margin (rendered pixels, both axes) a partial render
/// needs: the disc's extent. A region rendered from the region grown
/// by this margin (clipped to the layer) equals the same pixels of
/// the whole-layer render.
pub fn margin(settings: Settings) -> i32 {
    settings.sanitized().radius.ceil() as i32
}

/// [`render`] with a fixed worker count (tests; the output does not
/// depend on it).
#[allow(dead_code)]
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    run_image(settings, input, 0, Some(workers.max(1)), &mut || false)
        .expect("an uncancelled render completes")
}

/// Where the input's pixels are.
#[derive(Clone, Copy)]
enum Source<'a> {
    Image(&'a Image),
    /// Premultiplied BGRA8 rows, `stride` bytes apart.
    Bgra8(&'a [u8], usize),
}

impl Source<'_> {
    /// Row `y`, straight: finite values (NaN is 0), alpha clipped to 0..1,
    /// colour kept.
    fn read(&self, y: usize, row: &mut [[f32; 4]]) {
        let w = row.len();
        match *self {
            Source::Image(image) => {
                for (o, p) in row.iter_mut().zip(&image.pixels[y * w..]) {
                    *o = [
                        finite_or_zero(p[0]),
                        finite_or_zero(p[1]),
                        finite_or_zero(p[2]),
                        sanitize(p[3], 0.0, 1.0, 0.0),
                    ];
                }
            }
            Source::Bgra8(data, stride) => decode_row_bgra8(&data[y * stride..][..w * 4], row),
        }
    }

    /// Whether every alpha is 1 (sanitized).
    fn opaque(&self, w: usize, h: usize) -> bool {
        match *self {
            Source::Image(image) => image.pixels.iter().all(|p| p[3] >= 1.0 && p[3].is_finite()),
            Source::Bgra8(data, stride) => is_opaque(data, stride, w, h),
        }
    }
}

/// Rows handed to a worker at once: neighbouring rows share the cached
/// value rows and tables.
const BLOCK: usize = 16;

/// The disc sums of a few output rows.
struct Sums<'a> {
    /// The three colour planes and, unless the frame is opaque, the
    /// coverage, `stride` values per row and channel, channel by channel.
    planes: [&'a [f32]; 4],
    /// The coverage sum of every pixel of an opaque frame.
    count: Option<f32>,
}

/// The pixels of `source` through the disc sums: `finish(y, source row, sums,
/// output row)` for every row of `out` (`stride` elements apart). `None` when
/// `cancel` returned true.
#[allow(clippy::too_many_arguments)]
fn run<T: Send>(
    s: Settings,
    source: Source,
    (w, h): (usize, usize),
    x_origin: i32,
    fixed_workers: Option<usize>,
    cancel: &mut dyn FnMut() -> bool,
    out: &mut [T],
    stride: usize,
    finish: impl Fn(usize, &Sums, &mut [T]) + Sync,
) -> Option<()> {
    let workers =
        || fixed_workers.unwrap_or_else(|| workers_for(w * h, DEFAULT_MIN_ELEMENTS, MAX_WORKERS));
    if cancel() {
        return None;
    }
    let p = effective_exponent(s.exponent);
    let negative = p < 0.0;
    let ext = s.radius.ceil() as usize;
    let rows = Rows::new(w, ext);
    let opaque = source.opaque(w, h);
    let channels = if opaque { 3 } else { 4 };
    // Prepare + power stage: the prepared value raised to p, premultiplied
    // by the coverage, so the disc sums are coverage weighted; planar rows
    // (r, g, b and the coverage of a row one after the other).
    let row_len = channels * rows.stride;
    let mut by_byte = [0.0f32; 256];
    if opaque && matches!(source, Source::Bgra8(..)) {
        by_byte = std::array::from_fn(|i| i as f32 / 255.0);
        prepare_slice(&mut by_byte, negative);
        pow_slice(&mut by_byte, p, &mut Vec::new());
    }
    let prepare = |y0: usize, chunk: &mut [f32]| {
        let mut line = vec![[0.0f32; 4]; w];
        let mut wide = Vec::with_capacity(w);
        for (dy, planes) in chunk.chunks_exact_mut(row_len).enumerate() {
            let y = y0 + dy;
            if let (true, Source::Bgra8(data, stride)) = (opaque, source) {
                let src = &data[y * stride..][..w * 4];
                for (c, plane) in planes.chunks_exact_mut(rows.stride).enumerate() {
                    let plane = rows.body(plane, 0.0, 0.0);
                    for (v, px) in plane.iter_mut().zip(src.chunks_exact(4)) {
                        *v = by_byte[px[2 - c] as usize];
                    }
                }
                continue;
            }
            source.read(y, &mut line);
            for (c, plane) in planes.chunks_exact_mut(rows.stride).enumerate() {
                let plane = rows.body(plane, 0.0, 0.0);
                for (v, px) in plane.iter_mut().zip(&line) {
                    *v = px[c];
                }
                if c < 3 {
                    prepare_slice(plane, negative);
                    pow_slice(plane, p, &mut wide);
                    for (v, px) in plane.iter_mut().zip(&line) {
                        *v *= px[3];
                    }
                }
            }
        }
    };
    // SAFETY: every row is written, the padding too, and nothing is read.
    let values = unsafe { new_rows(h * row_len, row_len, BLOCK, workers(), prepare) };

    let spans = disc_spans(s.radius);
    let taps: i32 = spans.iter().map(|&(_, half)| 2 * half + 1).sum();
    let grid = Grid::new(s.radius, x_origin);
    let direct = direct_sums(s.radius);
    let table = (!direct).then(|| TableSums {
        rows,
        grid,
        channels,
        h,
        values: &values,
        blocks: block_numbers(grid, rows),
        halves: disc_halves(&spans, BlockTables::new(grid, ext)),
        by_block: BlockTables::new(grid, ext),
        ext,
    });
    let block = if direct { BLOCK } else { TABLE_BLOCK };
    let band = band_rows(h, ext).next_multiple_of(block);
    // Columns summed before moving on to the next output row, so that the
    // rows of a disc stay in the cache.
    let reach = (2 * ext + BLOCK) * 4;
    let columns = ((1usize << 20) / reach).clamp(2 * STEP, 1 << 16) / STEP * STEP;
    for y0 in (0..h).step_by(band) {
        if cancel() {
            return None;
        }
        let n = workers();
        let y1 = (y0 + band).min(h);
        let end = out.len().min(y1 * stride);
        par_rows(&mut out[y0 * stride..end], stride, block, n, |r0, chunk| {
            let count = chunk.len().div_ceil(stride);
            let len = w.next_multiple_of(STEP);
            let mut sums = vec![0.0f32; channels * count * len];
            let mut line = vec![[0.0f32; 4]; if opaque { 0 } else { w }];
            // Transparent centers keep their colour; skip their sums.
            let mut skip = vec![false; count * len / STEP];
            if !opaque {
                for i in 0..count {
                    source.read(y0 + r0 + i, &mut line);
                    for (k, px) in line.chunks(STEP).enumerate() {
                        skip[i * len / STEP + k] = px.iter().all(|p| p[3] <= 0.0);
                    }
                }
            }
            let mut at = Vec::with_capacity(spans.len());
            for (c, plane) in sums.chunks_exact_mut(count * len).enumerate() {
                if let Some(table) = &table {
                    table.sum(c, y0 + r0, &skip, plane);
                    continue;
                }
                for x0 in (0..w).step_by(columns) {
                    for (i, acc) in plane.chunks_exact_mut(len).enumerate() {
                        let y = (y0 + r0 + i) as i32;
                        at.clear();
                        at.extend(spans.iter().map(|&(dy, half)| {
                            let sy = (y + dy).clamp(0, h as i32 - 1) as usize;
                            (half as usize, (sy * channels + c) * rows.stride)
                        }));
                        let disc = Disc {
                            rows,
                            values: &values,
                            spans: &at,
                        };
                        let x1 = (x0 + columns).min(w);
                        let skip = &skip[i * len / STEP..];
                        let mut from = x0;
                        while from < x1 {
                            let mut to = from;
                            while to < x1 && !skip[to / STEP] {
                                to += STEP;
                            }
                            if to > from {
                                sum_row(&disc, from, to.min(x1), acc);
                            }
                            from = to + STEP;
                        }
                    }
                }
            }
            for (i, row) in chunk.chunks_mut(stride).enumerate() {
                let plane = |c: usize| {
                    let first = (c * count + i) * len;
                    sums.get(first..first + w).unwrap_or(&[])
                };
                let sums = Sums {
                    planes: std::array::from_fn(plane),
                    count: opaque.then_some(taps as f32),
                };
                finish(y0 + r0 + i, &sums, row);
            }
        });
    }
    Some(())
}

/// One finished row, straight RGBA: the mean raised to `1 / p`, encoded and
/// blended with the input (`src`, sanitized).
fn finish_row(s: Settings, src: &[[f32; 4]], sums: &Sums, out: &mut [[f32; 4]]) {
    let p = effective_exponent(s.exponent);
    let m = s.mix;
    let w = src.len();
    let mut mean = vec![0.0f32; w];
    let mut wide = Vec::with_capacity(w);
    out.copy_from_slice(src);
    for c in 0..3 {
        match sums.count {
            Some(count) => {
                for (v, sum) in mean.iter_mut().zip(sums.planes[c]) {
                    *v = (sum / count).max(0.0);
                }
            }
            None => {
                for (v, (sum, a)) in mean
                    .iter_mut()
                    .zip(sums.planes[c].iter().zip(sums.planes[3]))
                {
                    *v = (sum / a).max(0.0);
                }
            }
        }
        pow_slice(&mut mean, 1.0 / p, &mut wide);
        linear_to_srgb_slice(&mut mean);
        for (x, (o, v)) in out.iter_mut().zip(&mean).enumerate() {
            // Preserve unobservable straight RGB under fully transparent
            // pixels (track 18's rule).
            if o[3] <= 0.0 {
                continue;
            }
            let mut v = *v;
            if sums.count.is_none() && sums.planes[3][x] <= COVERAGE_EPSILON {
                let mut own = [src[x][c]];
                prepare_slice(&mut own, p < 0.0);
                linear_to_srgb_slice(&mut own);
                v = own[0];
            }
            o[c] = o[c] * (1.0 - m) + v * m;
        }
    }
}

/// [`run`] into an image. Mix at zero, or a disc of the centre tap alone, is
/// the identity.
fn run_image(
    settings: Settings,
    input: &Image,
    x_origin: i32,
    fixed_workers: Option<usize>,
    cancel: &mut dyn FnMut() -> bool,
) -> Option<Image> {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return Some(input.clone());
    }
    let source = Source::Image(input);
    let mut pixels: Vec<[f32; 4]> = Vec::with_capacity(w * h);
    let out = &mut pixels.spare_capacity_mut()[..w * h];
    if s.mix == 0.0 || is_identity(s) {
        let n = workers_for(w * h, DEFAULT_MIN_ELEMENTS, MAX_WORKERS);
        par_rows(out, w, BLOCK, fixed_workers.unwrap_or(n), |y0, rows| {
            for (i, row) in rows.chunks_exact_mut(w).enumerate() {
                source.read(y0 + i, written(row));
            }
        });
    } else {
        let finish = |y: usize, sums: &Sums, row: &mut [MaybeUninit<[f32; 4]>]| {
            let mut src = vec![[0.0f32; 4]; w];
            source.read(y, &mut src);
            finish_row(s, &src, sums, written(row));
        };
        run(
            s,
            source,
            (w, h),
            x_origin,
            fixed_workers,
            cancel,
            out,
            w,
            finish,
        )?;
    }
    // SAFETY: every row was written.
    unsafe { pixels.set_len(w * h) };
    Some(Image::new(w, h, pixels))
}

/// Rows that the caller only writes.
fn written(row: &mut [MaybeUninit<[f32; 4]>]) -> &mut [[f32; 4]] {
    // SAFETY: the same layout; any bits are valid floats, and the callers
    // write every pixel before anything reads it.
    unsafe { &mut *(row as *mut [MaybeUninit<[f32; 4]>] as *mut [[f32; 4]]) }
}

// ---------------------------------------------------------------------------
// 8-bit frames without an image in between

/// The encoded means: a table of straight lines, for the bytes that do not
/// need more.
///
/// The lines are within [`Curve::margin`] of the curve (power and sRGB
/// encoding), so they settle every byte except next to the step between two
/// bytes: there the curve itself is computed.
struct Curve {
    inv_p: f32,
    /// Bits of the first interval's first float.
    first: u32,
    last: u32,
    /// Means with smaller bits have no line.
    below: u32,
    /// An interval has 2^`shift` consecutive floats.
    shift: u32,
    /// Value at the start of each interval and rise per float.
    lines: Vec<[f32; 2]>,
    margin: f32,
}

impl Curve {
    /// Most intervals; an image uses a few hundred of them.
    const LEN: u32 = 8192;

    fn new(inv_p: f32) -> Self {
        // The means of a value that rounds to nothing and of one a little
        // above 1, which no mean of bytes reaches.
        let mean = |linear: f64| {
            let mean = ae_detmath::pow(linear, 1.0 / inv_p as f64);
            (mean as f32).clamp(0.0, f32::MAX).to_bits()
        };
        let (dark, white) = (mean(3.0e-7), mean(1.02));
        // Subnormal means are too coarse for lines.
        let below = if dark < f32::MIN_POSITIVE.to_bits() {
            f32::MIN_POSITIVE.to_bits()
        } else {
            0
        };
        let (first, last) = (dark.max(below).min(white), dark.max(white));
        let shift = (0..32u32)
            .find(|s| (last - first) >> s < Self::LEN)
            .unwrap_or(0);
        // Whole intervals, so that none lies across a power of two.
        let first = first >> shift << shift;
        let range = last - first;
        const PARTS: usize = 4;
        let n = (range >> shift) as usize + 1;
        let mut points: Vec<f32> = (0..=(n * PARTS) as u32)
            .map(|i| first + (((i as u64) << shift) / PARTS as u64) as u32)
            .map(|bits| f32::from_bits(bits.min(f32::MAX.to_bits())))
            .collect();
        encode_means(&mut points, inv_p);
        let mut margin = 0.0f32;
        let lines = points[..n * PARTS + 1]
            .windows(PARTS + 1)
            .step_by(PARTS)
            .map(|v| {
                let rise = v[PARTS] - v[0];
                for (i, v1) in v.iter().enumerate() {
                    margin = margin.max((v[0] + rise * (i as f32 / PARTS as f32) - v1).abs());
                }
                [v[0], rise / (1u64 << shift) as f32]
            })
            .collect();
        Curve {
            inv_p,
            first,
            last,
            below,
            shift,
            lines,
            // Between the points checked the distance is hardly larger; the
            // rest covers the roundings and the values below `dark`.
            margin: 2.0 * margin + 8.0e-6,
        }
    }

    /// The table for `inv_p`, kept for the next frame.
    fn get(inv_p: f32) -> Arc<Self> {
        static LAST: Mutex<Option<Arc<Curve>>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match &*last {
            Some(c) if c.inv_p == inv_p => c.clone(),
            _ => last.insert(Arc::new(Self::new(inv_p))).clone(),
        }
    }
}

/// `means` through the curve.
fn encode_means(means: &mut [f32], inv_p: f32) {
    pow_slice(means, inv_p, &mut Vec::new());
    linear_to_srgb_slice(means);
}

/// Finishes opaque BGRA8 rows from the colour sums.
struct Bytes {
    curve: Arc<Curve>,
    /// Number of taps.
    count: f32,
    mix: f32,
    /// What the blend keeps of every source byte.
    kept: [f32; 256],
}

impl Bytes {
    fn new(s: Settings, count: f32) -> Self {
        Bytes {
            curve: Curve::get(1.0 / effective_exponent(s.exponent)),
            count,
            mix: s.mix,
            kept: std::array::from_fn(|i| i as f32 / 255.0 * (1.0 - s.mix)),
        }
    }

    /// How far a level from the lines may be off the exact one: by the
    /// curve's margin and the roundings.
    fn guard(&self) -> f32 {
        self.curve.margin * 255.0 * self.mix + 3.0e-4
    }

    /// The byte of `mean` over the source byte `src`, unless it is too close
    /// to a step.
    #[inline(always)]
    fn byte(&self, mean: f32, src: u8) -> Option<u8> {
        let c = &self.curve;
        let bits = mean.to_bits();
        if bits < c.below {
            return None;
        }
        let into = bits.clamp(c.first, c.last) - c.first;
        let [start, rise] = c.lines[(into >> c.shift) as usize];
        let v = start + rise * (into & ((1 << c.shift) - 1)) as f32;
        let level = (self.kept[src as usize] + v * self.mix) * 255.0 + 0.5;
        let level = level.min(255.5);
        let (a, b) = ((level - self.guard()) as u8, (level + self.guard()) as u8);
        (a == b).then_some(a)
    }

    fn write_row(&self, src: &[u8], planes: [&[f32]; 3], out: &mut [u8]) {
        let w = out.len() / 4;
        let planes = [planes[2], planes[1], planes[0]].map(|p| &p[..w]);
        let src = &src[..4 * w];
        // Byte positions and means still to compute.
        let mut exact: (Vec<u32>, Vec<f32>) = Default::default();
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if ae_detmath::x4::available() {
            // SAFETY: AVX2 is present.
            start = unsafe { self.write_row_avx2(src, planes, out, &mut exact) };
        }
        for x in start..w {
            for (c, plane) in planes.iter().enumerate() {
                let mean = plane[x] / self.count;
                let byte = self.byte(mean, src[4 * x + c]);
                if byte.is_none() {
                    exact.0.push((4 * x + c) as u32);
                    exact.1.push(mean);
                }
                out[4 * x + c] = byte.unwrap_or(0);
            }
            out[4 * x + 3] = 255;
        }
        encode_means(&mut exact.1, self.curve.inv_p);
        for (&at, &v) in exact.0.iter().zip(&exact.1) {
            let at = at as usize;
            let v = self.kept[src[at] as usize] + v * self.mix;
            out[at] = ae_plugin_kit::host_pixels::to_u8(v);
        }
    }

    /// Eight pixels per step; returns the number of pixels done.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn write_row_avx2(
        &self,
        src: &[u8],
        planes: [&[f32]; 3],
        out: &mut [u8],
        exact: &mut (Vec<u32>, Vec<f32>),
    ) -> usize {
        use std::arch::x86_64::*;
        let n = out.len() / 32 * 8;
        let planes = planes.map(|p| &p[..n]);
        let src = &src[..4 * n];
        let c = &self.curve;
        assert!(((c.last - c.first) >> c.shift) < c.lines.len() as u32);
        let lines: *const f32 = c.lines.as_ptr().cast();
        let first = _mm256_set1_epi32(c.first as i32);
        let last = _mm256_set1_epi32(c.last as i32);
        let below = _mm256_set1_epi32(c.below as i32);
        let shift = _mm_cvtsi32_si128(c.shift as i32);
        let low = _mm256_set1_epi32((1i32 << c.shift) - 1);
        let count = _mm256_set1_ps(self.count);
        let mixed = _mm256_set1_ps(self.mix * 255.0);
        let kept = _mm256_set1_ps(1.0 - self.mix);
        let guard = _mm256_set1_ps(self.guard());
        for x in (0..n).step_by(8) {
            let mut px = _mm256_set1_epi32(0xff00_0000u32 as i32);
            // SAFETY: eight pixels at x.
            let from = unsafe { _mm256_loadu_si256(src.as_ptr().add(4 * x).cast()) };
            for (k, plane) in planes.iter().enumerate() {
                let up = _mm_cvtsi32_si128(8 * k as i32);
                // SAFETY: eight values at x.
                let sum = unsafe { _mm256_loadu_ps(plane.as_ptr().add(x)) };
                let mean = _mm256_div_ps(sum, count);
                let bits = _mm256_castps_si256(mean);
                let bare = _mm256_castsi256_ps(_mm256_cmpgt_epi32(below, bits));
                let bits = _mm256_min_epi32(_mm256_max_epi32(bits, first), last);
                let into = _mm256_sub_epi32(bits, first);
                let i = _mm256_srl_epi32(into, shift);
                // SAFETY: the index is within the table.
                let (start, rise) = unsafe {
                    (
                        _mm256_i32gather_ps::<8>(lines, i),
                        _mm256_i32gather_ps::<8>(lines.add(1), i),
                    )
                };
                let into = _mm256_cvtepi32_ps(_mm256_and_si256(into, low));
                let v = _mm256_add_ps(start, _mm256_mul_ps(rise, into));
                let old = _mm256_and_si256(_mm256_srl_epi32(from, up), _mm256_set1_epi32(255));
                let old = _mm256_mul_ps(_mm256_cvtepi32_ps(old), kept);
                let half = _mm256_set1_ps(0.5);
                let level = _mm256_add_ps(_mm256_add_ps(old, _mm256_mul_ps(v, mixed)), half);
                let level = _mm256_min_ps(level, _mm256_set1_ps(255.5));
                let a = _mm256_cvttps_epi32(_mm256_sub_ps(level, guard));
                let b = _mm256_cvttps_epi32(_mm256_add_ps(level, guard));
                let same = _mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b));
                let same = _mm256_andnot_ps(bare, same);
                let mut todo = !_mm256_movemask_ps(same) as u32 & 0xff;
                if todo != 0 {
                    let mut means = [0.0f32; 8];
                    // SAFETY: eight values.
                    unsafe { _mm256_storeu_ps(means.as_mut_ptr(), mean) };
                    while todo != 0 {
                        let lane = todo.trailing_zeros() as usize;
                        exact.0.push((4 * (x + lane) + k) as u32);
                        exact.1.push(means[lane]);
                        todo &= todo - 1;
                    }
                }
                px = _mm256_or_si256(px, _mm256_sll_epi32(a, up));
            }
            // SAFETY: eight pixels at x.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(4 * x).cast(), px) };
        }
        n
    }
}

/// [`render`] of a premultiplied BGRA8 frame into another (`stride`s in
/// bytes; the last output row may end after its pixels): the bytes of
/// decoding, rendering and encoding it.
#[allow(dead_code)] // the FFI's entry
pub fn render_bgra8(
    settings: Settings,
    input: &[u8],
    in_stride: usize,
    output: &mut [u8],
    out_stride: usize,
    (w, h): (usize, usize),
) {
    let s = settings.sanitized();
    let source = Source::Bgra8(input, in_stride);
    if s.mix == 0.0 || is_identity(s) {
        let n = workers_for(w * h, DEFAULT_MIN_ELEMENTS, MAX_WORKERS);
        let opaque = source.opaque(w, h);
        par_rows(output, out_stride, BLOCK, n, |y0, rows| {
            if opaque {
                // Bytes survive decoding and encoding.
                for (i, row) in rows.chunks_mut(out_stride).enumerate() {
                    let src = &input[(y0 + i) * in_stride..];
                    row[..4 * w].copy_from_slice(&src[..4 * w]);
                }
                return;
            }
            let mut line = vec![[0.0f32; 4]; w];
            for (i, row) in rows.chunks_mut(out_stride).enumerate() {
                source.read(y0 + i, &mut line);
                encode_row_bgra8(&line, &mut row[..w * 4]);
            }
        });
        return;
    }
    let taps: i32 = disc_spans(s.radius).iter().map(|s| 2 * s.1 + 1).sum();
    let bytes = Bytes::new(s, taps as f32);
    let finish = |y: usize, sums: &Sums, row: &mut [u8]| {
        let row = &mut row[..w * 4];
        if sums.count.is_some() {
            let [r, g, b, _] = sums.planes;
            return bytes.write_row(&input[y * in_stride..][..w * 4], [r, g, b], row);
        }
        let mut src = vec![[0.0f32; 4]; w];
        let mut line = src.clone();
        source.read(y, &mut src);
        finish_row(s, &src, sums, &mut line);
        encode_row_bgra8(&line, row);
    };
    let never = &mut || false;
    run(
        s,
        source,
        (w, h),
        0,
        None,
        never,
        output,
        out_stride,
        finish,
    )
    .expect("an uncancelled render completes");
}

#[cfg(test)]
mod tests {
    use super::*;

    // The sums pixel by pixel: what the kernels must reproduce exactly.
    #[inline(always)]
    fn add4(acc: &mut [f32; 4], v: [f32; 4]) {
        acc[0] += v[0];
        acc[1] += v[1];
        acc[2] += v[2];
        acc[3] += v[3];
    }

    #[inline(always)]
    fn add4_scaled(acc: &mut [f32; 4], k: f32, v: [f32; 4]) {
        acc[0] += k * v[0];
        acc[1] += k * v[1];
        acc[2] += k * v[2];
        acc[3] += k * v[3];
    }

    /// Fills one row's tables: `out` is `[pre (w) | suf (w) | tot (nb)]`.
    fn build_row_tables(row: &[[f32; 4]], out: &mut [[f32; 4]], g: Grid) {
        let w = row.len();
        let (pre, rest) = out.split_at_mut(w);
        let (suf, tot) = rest.split_at_mut(w);
        for k in 0..g.count(w) {
            let x0 = (k * g.bs).max(g.off) - g.off;
            let x1 = ((k + 1) * g.bs).min(w + g.off) - g.off;
            let block = &row[x0..x1];
            let mut acc = [0.0f32; 4];
            for (i, &v) in block.iter().enumerate() {
                add4(&mut acc, v);
                pre[x0 + i] = acc;
            }
            tot[k] = acc;
            let mut acc = [0.0f32; 4];
            for (i, &v) in block.iter().enumerate().rev() {
                add4(&mut acc, v);
                suf[x0 + i] = acc;
            }
        }
    }

    /// [`add_span`] without tables: the clamped span's pixels in order,
    /// plus the same edge terms.
    fn add_span_direct(acc: &mut [[f32; 4]], active: &[bool], row: &[[f32; 4]], half: i32) {
        let w = row.len();
        let wm = w as isize - 1;
        let half = half as isize;
        for x in 0..w {
            if !active[x] {
                continue;
            }
            let acc = &mut acc[x];
            let x0 = x as isize - half;
            let x1 = x as isize + half;
            for &v in &row[x0.max(0) as usize..=x1.min(wm) as usize] {
                add4(acc, v);
            }
            if x0 < 0 {
                add4_scaled(acc, (-x0) as f32, row[0]);
            }
            if x1 > wm {
                add4_scaled(acc, (x1 - wm) as f32, row[w - 1]);
            }
        }
    }

    /// Adds one disc row span (`half` px either side of each active
    /// output pixel) to `acc`, reading packed row `row` and its tables.
    fn add_span(
        acc: &mut [[f32; 4]],
        active: &[bool],
        row: &[[f32; 4]],
        tables: &[[f32; 4]],
        half: i32,
        g: Grid,
    ) {
        let w = row.len();
        let wm = w as isize - 1;
        let (pre, rest) = tables.split_at(w);
        let (suf, tot) = rest.split_at(w);
        let half = half as isize;
        for x in 0..w {
            if !active[x] {
                continue;
            }
            let acc = &mut acc[x];
            let x0 = x as isize - half;
            let x1 = x as isize + half;
            let a = x0.max(0) as usize;
            let b = x1.min(wm) as usize;
            let (ka, kb) = (g.block(a), g.block(b));
            if ka == kb {
                for &v in &row[a..=b] {
                    add4(acc, v);
                }
            } else {
                add4(acc, suf[a]);
                for &t in &tot[ka + 1..kb] {
                    add4(acc, t);
                }
                add4(acc, pre[b]);
            }
            if x0 < 0 {
                add4_scaled(acc, (-x0) as f32, row[0]);
            }
            if x1 > wm {
                add4_scaled(acc, (x1 - wm) as f32, row[w - 1]);
            }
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

    fn settings(exponent: f32) -> Settings {
        Settings {
            exponent,
            ..Settings::default()
        }
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.exponent, 3.0);
        assert_eq!(d.radius, 9.0);
        assert_eq!(d.mix, 1.0);
        assert_eq!(NEGATIVE_FLOOR, 0.01);
        assert_eq!(MIN_ABS_EXPONENT, 0.05);
        // The prototype's disc at r = 9 (`dx^2 + dy^2 <= 81 + 4.5`).
        let offsets = disc_offsets(9.0);
        assert_eq!(offsets.len(), 277);
        assert!(offsets.contains(&(0, 0)));
        assert!(offsets.contains(&(9, 0)));
        assert!(offsets.contains(&(6, 6)));
        assert!(!offsets.contains(&(9, 3)));
        assert!(!offsets.contains(&(7, 7)));
    }

    #[test]
    fn radius_zero_is_the_identity() {
        let img = Image::new(
            3,
            2,
            vec![
                [0.2, 0.5, 0.9, 1.0],
                [0.1, 0.0, 1.0, 0.5],
                [0.7, 0.3, 0.4, 0.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 0.6, 0.2, 0.25],
                [0.5, 0.5, 0.5, 1.0],
            ],
        );
        for r in [0.0, 0.5] {
            let s = Settings {
                exponent: 3.0,
                radius: r,
                mix: 1.0,
            };
            assert!(is_identity(s));
            assert_eq!(render(s, &img).pixels, img.pixels);
        }
        assert!(!is_identity(Settings {
            radius: 1.0,
            ..Settings::default()
        }));
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            exponent: 99.0,
            radius: 9999.0,
            mix: 2.0,
        }
        .sanitized();
        assert_eq!(s.exponent, MAX_EXPONENT);
        assert_eq!(s.radius, MAX_RADIUS);
        assert_eq!(s.mix, 1.0);
        let s = Settings {
            exponent: f32::NAN,
            radius: 0.0,
            mix: f32::INFINITY,
        }
        .sanitized();
        assert_eq!(s.exponent, Settings::default().exponent);
        assert_eq!(s.radius, MIN_RADIUS);
        assert_eq!(s.mix, Settings::default().mix);
    }

    #[test]
    fn exponent_snaps_away_from_zero() {
        assert_eq!(effective_exponent(3.0), 3.0);
        assert_eq!(effective_exponent(-2.0), -2.0);
        assert_eq!(effective_exponent(0.05), 0.05);
        assert_eq!(effective_exponent(-0.05), -0.05);
        assert_eq!(effective_exponent(0.02), 0.05);
        assert_eq!(effective_exponent(-0.02), -0.05);
        assert_eq!(effective_exponent(0.0), 0.05);
        // The snap is observable behaviour: exponent 0 renders
        // exactly like exponent 0.05, and -0.01 like -0.05.
        let img = image(17, 13, |x, y| [x as f32 / 16.0, y as f32 / 12.0, 0.4, 1.0]);
        assert_eq!(render(settings(0.0), &img), render(settings(0.05), &img));
        assert_eq!(render(settings(-0.01), &img), render(settings(-0.05), &img));
        assert_ne!(render(settings(0.0), &img), render(settings(-0.05), &img));
    }

    #[test]
    fn mix_zero_is_the_identity() {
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
                mix: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn constant_images_are_invariant() {
        // A power mean of a constant is the constant, at any radius
        // and any coverage, for every exponent sign. (The sweep
        // values stay above the negative-exponent floor in linear
        // light — sRGB 0.15 is ~0.02 linear; the floor's own
        // behaviour is pinned by the next test.)
        for &v in &[0.15f32, 0.25, 0.5, 0.8, 1.0, 1.7] {
            for &p in &[3.0f32, -2.0, 1.0, 0.5, -0.5, 4.0, -4.0, 0.05, -0.05] {
                let img = image(21, 15, |_, _| [v, v, v, 1.0]);
                let out = render(
                    Settings {
                        exponent: p,
                        radius: 13.0,
                        mix: 1.0,
                    },
                    &img,
                );
                for (px, q) in out.pixels.iter().zip(&img.pixels) {
                    for c in 0..3 {
                        assert!((px[c] - q[c]).abs() < 1e-4, "v {v} p {p}: {px:?} vs {q:?}");
                    }
                    assert_eq!(px[3], 1.0);
                }
            }
        }
        // A coloured constant (every channel above the floor in
        // linear light) is invariant too.
        let img = image(17, 11, |_, _| [0.9, 0.5, 0.2, 1.0]);
        for &p in &[3.0f32, -2.0, -4.0] {
            let out = render(settings(p), &img);
            for (px, q) in out.pixels.iter().zip(&img.pixels) {
                for c in 0..3 {
                    assert!((px[c] - q[c]).abs() < 1e-4, "p {p}: {px:?} vs {q:?}");
                }
            }
        }
        // Zero is invariant for non-negative exponents.
        let img = image(9, 9, |_, _| [0.0, 0.0, 0.0, 1.0]);
        for &p in &[3.0f32, 1.0, 0.5] {
            assert_eq!(render(settings(p), &img), img, "p {p}");
        }
    }

    #[test]
    fn negative_exponent_floors_black() {
        // The prototype's floor: at p < 0 a black field is computed
        // as if it were linear 0.01, so it renders at that level
        // instead of dividing by zero.
        let img = image(9, 9, |_, _| [0.0, 0.0, 0.0, 1.0]);
        let out = render(settings(-2.0), &img);
        let expected = ae_plugin_kit::imaging::linear_to_srgb(NEGATIVE_FLOOR);
        assert!(expected > 0.09 && expected < 0.11, "{expected}");
        for px in &out.pixels {
            for c in 0..3 {
                assert!((px[c] - expected).abs() < 1e-4, "{px:?}");
            }
        }
    }

    #[test]
    fn p1_equals_plain_disc_blur() {
        // Independent f64 reference: coverage-weighted disc mean of
        // the linear values (the p = 1 power mean), standard sRGB
        // formulas, same disc rule.
        fn reference(img: &Image, radius: f32) -> Vec<[f64; 3]> {
            let (w, h) = (img.width, img.height);
            let to_lin = |v: f32| -> f64 {
                let v = v as f64;
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            let to_srgb = |v: f64| -> f64 {
                if v <= 0.0031308 {
                    v * 12.92
                } else {
                    1.055 * v.powf(1.0 / 2.4) - 0.055
                }
            };
            let r = radius as f64;
            let limit = r * r + r * 0.5;
            let extent = radius.ceil() as i32;
            let mut offsets = Vec::new();
            for dy in -extent..=extent {
                for dx in -extent..=extent {
                    if (dx * dx + dy * dy) as f64 <= limit {
                        offsets.push((dx, dy));
                    }
                }
            }
            let mut out = Vec::with_capacity(w * h);
            for y in 0..h {
                for x in 0..w {
                    let mut acc = [0.0f64; 3];
                    let mut cov = 0.0f64;
                    for &(dx, dy) in &offsets {
                        let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let tap = img.pixels[sy * w + sx];
                        let a = tap[3] as f64;
                        cov += a;
                        for c in 0..3 {
                            acc[c] += a * to_lin(tap[c]).max(0.0);
                        }
                    }
                    let src = img.pixels[y * w + x];
                    out.push([
                        to_srgb(acc[0] / cov),
                        to_srgb(acc[1] / cov),
                        to_srgb(acc[2] / cov),
                    ]);
                    let _ = src;
                }
            }
            out
        }
        let img = image(31, 24, |x, y| {
            let v = if (x / 8 + y / 6) % 2 == 0 {
                0.15 + (x % 8) as f32 * 0.1
            } else {
                0.85 - (y % 6) as f32 * 0.1
            };
            [v, 1.0 - v, (x * y % 13) as f32 / 12.0, 1.0]
        });
        let out = render(
            Settings {
                exponent: 1.0,
                radius: 5.0,
                mix: 1.0,
            },
            &img,
        );
        let want = reference(&img, 5.0);
        for (px, w3) in out.pixels.iter().zip(&want) {
            for c in 0..3 {
                assert!((px[c] as f64 - w3[c]).abs() < 2e-4, "{px:?} vs {w3:?}");
            }
        }
    }

    #[test]
    fn exponent_sign_picks_what_bleeds() {
        // A wide bright block in a dark field, radius 9. A pixel 3 px
        // outside the block has ~1/3 of its disc taps on the block:
        // at p = 3 the bright minority dominates ((1/3)^(1/3) ~ 0.69
        // linear, ~0.85 sRGB) — highlights bleed. At p = -2 the dark
        // majority dominates and the pixel stays near the field.
        let (w, h) = (61, 21);
        let img = image(w, h, |x, _| {
            let v = if (20..41).contains(&x) { 1.0 } else { 0.1 };
            [v, v, v, 1.0]
        });
        let mid = 10 * w;
        let hi = render(settings(3.0), &img);
        let lo = render(settings(-2.0), &img);
        let outside = mid + 17; // 3 px left of the block, inside the radius
        let inside = mid + 30; // centre of the block, disc fully inside
        assert!(
            hi.pixels[outside][0] > 0.6,
            "p3 outside {:?}",
            hi.pixels[outside]
        );
        assert!(
            lo.pixels[outside][0] < 0.2,
            "p-2 outside {:?}",
            lo.pixels[outside]
        );
        assert!(
            hi.pixels[inside][0] > 0.95,
            "p3 inside {:?}",
            hi.pixels[inside]
        );
        assert!(
            lo.pixels[inside][0] > 0.95,
            "p-2 inside {:?}",
            lo.pixels[inside]
        );
        // A narrow dark block in a bright field: at p = -2 the dark
        // minority (~1/3 of the centre pixel's taps, floored at
        // 0.01) drags the centre down to ~0.13 sRGB — shadows bleed.
        // At p = 3 the bright majority keeps it near the field.
        let img = image(41, 21, |x, _| {
            let v = if (18..23).contains(&x) { 0.1 } else { 1.0 };
            [v, v, v, 1.0]
        });
        let centre = 10 * 41 + 20;
        let hi = render(settings(3.0), &img);
        let lo = render(settings(-2.0), &img);
        assert!(
            lo.pixels[centre][0] < 0.3,
            "p-2 centre {:?}",
            lo.pixels[centre]
        );
        assert!(
            hi.pixels[centre][0] > 0.85,
            "p3 centre {:?}",
            hi.pixels[centre]
        );
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = if (x * y) % 7 == 0 { 1.0 } else { 0.2 };
            [v, v, v, ((x + y) % 5) as f32 * 0.25]
        });
        for &p in &[3.0f32, -2.0] {
            let out = render(settings(p), &img);
            for (px, q) in out.pixels.iter().zip(&img.pixels) {
                assert_eq!(px[3], q[3], "p {p}");
            }
        }
    }

    #[test]
    fn hidden_colour_cannot_leak() {
        // Left half opaque white, right half transparent with hidden
        // red. Coverage weighting keeps the white pure right up to
        // the boundary, and the transparent pixels keep their hidden
        // colour exactly.
        let (w, h) = (48, 16);
        let img = image(w, h, |x, _| {
            if x < w / 2 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [1.0, 0.0, 0.0, 0.0]
            }
        });
        for &p in &[3.0f32, -2.0, 1.0] {
            let out = render(settings(p), &img);
            for y in 0..h {
                let edge = out.pixels[y * w + w / 2 - 1];
                assert!(
                    edge[0] > 0.98 && edge[1] > 0.98 && edge[2] > 0.98,
                    "p {p}: {edge:?}"
                );
                assert_eq!(out.pixels[y * w + w / 2], [1.0, 0.0, 0.0, 0.0], "p {p}");
                assert_eq!(out.pixels[y * w + w - 1], [1.0, 0.0, 0.0, 0.0], "p {p}");
            }
        }
    }

    #[test]
    fn uniform_coverage_normalizes_out() {
        // A constant colour under constant partial coverage renders
        // exactly like the opaque version: the coverage divides out.
        let colour = [0.7f32, 0.3, 0.5];
        let opaque = image(19, 13, |_, _| [colour[0], colour[1], colour[2], 1.0]);
        let half = image(19, 13, |_, _| [colour[0], colour[1], colour[2], 0.5]);
        for &p in &[3.0f32, -2.0] {
            let a = render(settings(p), &opaque);
            let b = render(settings(p), &half);
            for (pa, pb) in a.pixels.iter().zip(&b.pixels) {
                for c in 0..3 {
                    assert!((pa[c] - pb[c]).abs() < 1e-4, "p {p}: {pa:?} vs {pb:?}");
                }
                assert_eq!(pb[3], 0.5);
            }
        }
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
        for s in [
            settings(-2.0),
            Settings {
                radius: 70.0,
                ..settings(2.0)
            },
        ] {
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
    }

    #[test]
    fn same_for_every_worker_count() {
        let img = image(61, 43, |x, y| {
            let v = ((x as f32 * 0.37).sin() * 0.5 + 0.5) * (y as f32 / 42.0);
            [v, 1.0 - v, 0.5, 1.0]
        });
        for &p in &[3.0f32, -2.0] {
            let s = settings(p);
            let one = render_with_workers(s, &img, 1);
            for workers in [2, 3, 8] {
                assert_eq!(
                    render_with_workers(s, &img, workers),
                    one,
                    "p {p} workers {workers}"
                );
            }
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
        for &p in &[3.0f32, -2.0, 4.0, -4.0] {
            let out = render(settings(p), &img);
            for px in &out.pixels {
                assert!(px.iter().all(|v| v.is_finite()), "p {p}: {px:?}");
                assert!((0.0..=1.0).contains(&px[3]), "p {p}: {px:?}");
            }
        }
        // An HDR field keeps its magnitude: a flat 8.0 stays ~8.0,
        // it is not clipped to 1.
        let hot = render(
            settings(3.0),
            &Image::new(9, 9, vec![[8.0, 8.0, 8.0, 1.0]; 81]),
        );
        for px in &hot.pixels {
            assert!(px[0] > 7.9, "{px:?}");
        }
    }

    /// The tap-by-tap disc sum (the pre-block-sum reference), for one
    /// pixel of a packed plane, edge clamped.
    fn tap_sum(packed: &[[f32; 4]], w: usize, h: usize, x: usize, y: usize, r: f32) -> [f64; 4] {
        let mut sums = [0.0f64; 4];
        for &(dx, dy) in &disc_offsets(r) {
            let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
            let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
            for c in 0..4 {
                sums[c] += packed[sy * w + sx][c] as f64;
            }
        }
        sums
    }

    #[test]
    fn grid_width_follows_the_radius() {
        assert_eq!(Grid::new(1.0, 0).bs, 4);
        assert_eq!(Grid::new(4.0, 0).bs, 8);
        assert_eq!(Grid::new(9.0, 0).bs, 16);
        assert_eq!(Grid::new(16.0, 0).bs, 32);
        assert_eq!(Grid::new(32.0, 0).bs, 32);
        assert_eq!(Grid::new(33.0, 0).bs, 32);
        assert_eq!(Grid::new(64.0, 0).bs, 64);
        assert_eq!(Grid::new(256.0, 0).bs, 256);
        assert_eq!(Grid::new(9.0, -3), Grid { bs: 16, off: 13 });
        assert_eq!(Grid::new(9.0, 35), Grid { bs: 16, off: 3 });
    }

    #[test]
    fn spans_cover_the_disc() {
        for r in [1.0f32, 2.5, 9.0, 32.0] {
            let taps: usize = disc_spans(r).iter().map(|&(_, h)| 2 * h as usize + 1).sum();
            assert_eq!(taps, disc_offsets(r).len(), "r {r}");
        }
    }

    #[test]
    fn block_sums_equal_tap_sums() {
        // Rows wider than several blocks; spans inside one block, across
        // one boundary, across several, and past both edges; one hot
        // HDR pixel that a subtracting prefix sum would smear.
        let (w, h) = (101usize, 7usize);
        let mut packed: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                let v = ((i * 37 % 101) as f32) / 100.0;
                [v, 1.0 - v, v * v, 1.0]
            })
            .collect();
        // the large discs revisit the clamped edge rows hundreds of times,
        // so their f32 sums cannot carry the hot pixel to 1e-5; they run
        // on the plain rows (a missing or doubled block still shows)
        let plain = packed.clone();
        packed[3 * w + 40] = [1.0e8, 1.0e8, 1.0e8, 1.0];
        for (r, origin) in [
            (1.0f32, 0i32),
            (3.0, 5),
            (9.0, 0),
            (9.0, -31),
            (32.0, 17),
            (32.0, 1),
            (40.0, 3),
            (64.0, -7),
            (256.0, 50),
        ] {
            let packed = if r > 32.0 { &plain } else { &packed };
            let grid = Grid::new(r, origin);
            let nb = grid.count(w);
            let mut tables = vec![[0.0f32; 4]; h * (2 * w + nb)];
            for y in 0..h {
                build_row_tables(
                    &packed[y * w..(y + 1) * w],
                    &mut tables[y * (2 * w + nb)..(y + 1) * (2 * w + nb)],
                    grid,
                );
            }
            let y = 3;
            let mut acc = vec![[0.0f32; 4]; w];
            for &(dy, half) in &disc_spans(r) {
                let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                let ts = 2 * w + nb;
                add_span(
                    &mut acc,
                    &vec![true; w],
                    &packed[sy * w..(sy + 1) * w],
                    &tables[sy * ts..(sy + 1) * ts],
                    half,
                    grid,
                );
            }
            for x in 0..w {
                let want = tap_sum(&packed, w, h, x, y, r);
                for c in 0..4 {
                    let got = acc[x][c] as f64;
                    // f32 accumulation over the disc rows grows with their count
                    let rows = (disc_spans(r).len() as f64 / 65.0).max(1.0);
                    let tol = 1e-5 * rows * want[c].abs().max(1.0);
                    assert!(
                        (got - want[c]).abs() <= tol,
                        "r {r} {grid:?} x {x} c {c}: {got} vs {}",
                        want[c]
                    );
                }
            }
        }
    }

    #[test]
    fn kernels_equal_the_pixel_by_pixel_sums() {
        for (w, h) in [(1usize, 1usize), (7, 5), (130, 9), (641, 40)] {
            let packed: Vec<[f32; 4]> = (0..w * h)
                .map(|i| {
                    let v = ((i * 37 % 101) as f32) / 97.0;
                    [v, v * v * 1.0e3, 1.0 / (v + 0.01), (i % 5) as f32 / 4.0]
                })
                .collect();
            for (r, origin) in [
                (1.0f32, 0i32),
                (9.0, 5),
                (12.0, 0),
                (12.77, 1),
                (20.0, 17),
                (32.0, -9),
                (70.0, 3),
            ] {
                let grid = Grid::new(r, origin);
                let ext = r.ceil() as usize;
                let rows = Rows::new(w, ext);
                let direct = direct_sums(r);
                let spans = disc_spans(r);
                let ts = 2 * w + grid.count(w);
                let mut old = vec![[0.0f32; 4]; h * ts];
                for y in 0..h {
                    build_row_tables(&packed[y * w..][..w], &mut old[y * ts..][..ts], grid);
                }
                let mut want = vec![[0.0f32; 4]; h * w];
                for (y, want) in want.chunks_exact_mut(w).enumerate() {
                    for &(dy, half) in &spans {
                        let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let (row, all) = (&packed[sy * w..][..w], vec![true; w]);
                        if direct {
                            add_span_direct(want, &all, row, half);
                        } else {
                            add_span(want, &all, row, &old[sy * ts..][..ts], half, grid);
                        }
                    }
                }
                let mut values = vec![9.0f32; 4 * h * rows.stride];
                for (i, row) in values.chunks_exact_mut(rows.stride).enumerate() {
                    for (v, px) in rows
                        .body(row, 0.0, 0.0)
                        .iter_mut()
                        .zip(&packed[i / 4 * w..])
                    {
                        *v = px[i % 4];
                    }
                }
                let table = (!direct).then(|| {
                    let by_block = BlockTables::new(grid, ext);
                    TableSums {
                        rows,
                        grid,
                        channels: 4,
                        h,
                        values: &values,
                        blocks: block_numbers(grid, rows),
                        halves: disc_halves(&spans, by_block),
                        by_block,
                        ext,
                    }
                });
                let len = w.next_multiple_of(STEP);
                for c in 0..4 {
                    let mut got = vec![0.0f32; h * len];
                    match &table {
                        Some(t) => t.sum(c, 0, &vec![false; h * len / STEP], &mut got),
                        None => {
                            for (y, out) in got.chunks_exact_mut(len).enumerate() {
                                let at = |&(dy, half): &(i32, i32)| {
                                    let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                                    (half as usize, (4 * sy + c) * rows.stride)
                                };
                                let disc = Disc {
                                    rows,
                                    values: &values,
                                    spans: &spans.iter().map(at).collect::<Vec<_>>(),
                                };
                                sum_row(&disc, 0, w, out);
                                let mut plain = vec![0.0f32; STEP];
                                // SAFETY: `sum_row` checked the same ranges.
                                unsafe { sum_step::<Plain>(&disc, 0, plain.as_mut_ptr()) };
                                assert_eq!(plain, out[..STEP]);
                            }
                        }
                    }
                    for (i, want) in want.iter().enumerate() {
                        let (x, y) = (i % w, i / w);
                        let got = got[y * len + x];
                        let same = got.to_bits() == want[c].to_bits();
                        assert!(same, "{w}x{h} r {r} at {x},{y} c {c}: {got} {}", want[c]);
                    }
                }
            }
        }
    }

    #[test]
    fn bytes_equal_the_curve() {
        for exponent in [3.0f32, 1.0, -2.0, 0.05, -0.05, 20.0, -20.0, 0.7] {
            let p = effective_exponent(exponent);
            // Means of values up to 1, and a few beyond.
            let w = 200_000;
            let mut means: Vec<f32> = (0..w).map(|i| i as f32 / (w - 200) as f32).collect();
            prepare_slice(&mut means, p < 0.0);
            pow_slice(&mut means, p, &mut Vec::new());
            let src: Vec<u8> = (0..4 * w).map(|i| (i * 31 >> 3) as u8).collect();
            let mut encoded = means.clone();
            encode_means(&mut encoded, 1.0 / p);
            for mix in [1.0f32, 0.5, 0.013] {
                let s = Settings {
                    exponent,
                    mix,
                    ..Settings::default()
                };
                let bytes = Bytes::new(s, 1.0);
                let mut got = vec![0u8; 4 * w];
                bytes.write_row(&src, [&means; 3], &mut got);
                let mut exact = 0;
                for (x, v) in encoded.iter().enumerate() {
                    for c in 0..3 {
                        let o = src[4 * x + c] as f32 / 255.0 * (1.0 - mix) + v * mix;
                        let want = ae_plugin_kit::host_pixels::to_u8(o);
                        assert_eq!(got[4 * x + c], want, "{exponent} {mix} {:e}", means[x]);
                        let fast = bytes.byte(means[x], src[4 * x + c]);
                        assert!(fast.is_none_or(|v| v == want));
                        exact += fast.is_none() as usize;
                    }
                }
                // Dark means of large exponents are 0 or subnormal.
                assert!(
                    exact < w / 10 || exponent == 20.0,
                    "{exponent} {mix}: {exact}"
                );
            }
        }
    }

    #[test]
    fn hot_pixel_does_not_disturb_distant_pixels() {
        // Far from a 1e8 pixel (beyond the disc), the result must equal
        // the render without it: no cancellation along the row.
        let base = image(200, 3, |x, _| [x as f32 / 400.0, 0.3, 0.6, 1.0]);
        let mut hot = base.clone();
        hot.pixels[200 + 10] = [1.0e8, 1.0e8, 1.0e8, 1.0];
        let s = Settings {
            exponent: 2.0,
            radius: 4.0,
            mix: 1.0,
        };
        let (a, b) = (render(s, &base), render(s, &hot));
        for y in 0..3 {
            for x in 40..200 {
                assert_eq!(a.pixels[y * 200 + x], b.pixels[y * 200 + x], "x {x} y {y}");
            }
        }
    }

    #[test]
    fn margin_render_equals_full_render() {
        // What the plug-in does: render the region grown by the margin
        // (clipped to the layer) and crop the region out of it.
        let img = image(150, 90, |x, y| {
            let v = ((x as f32 * 0.21).sin() * (y as f32 * 0.13).cos()) * 0.5 + 0.5;
            let a = if (x / 23 + y / 17) % 4 == 0 { 0.0 } else { 1.0 };
            [v, 1.0 - v, (x * y % 7) as f32 / 6.0, a]
        });
        for s in [
            settings(3.0),
            settings(-2.0),
            Settings {
                exponent: 1.5,
                radius: 32.0,
                mix: 0.7,
            },
        ] {
            let full = render(s, &img);
            let m = margin(s) as usize;
            for (x, y, rw, rh) in [
                (0usize, 0usize, 150usize, 90usize),
                (37, 21, 40, 30),
                (120, 70, 30, 20),
                (5, 60, 1, 1),
            ] {
                let (gx0, gy0) = (x.saturating_sub(m), y.saturating_sub(m));
                let (gx1, gy1) = ((x + rw + m).min(150), (y + rh + m).min(90));
                let grown = img.crop(Region {
                    x: gx0,
                    y: gy0,
                    width: gx1 - gx0,
                    height: gy1 - gy0,
                });
                let region = Region {
                    x: x - gx0,
                    y: y - gy0,
                    width: rw,
                    height: rh,
                };
                let part = render_region_at(s, &grown, region, gx0 as i32);
                assert_eq!(
                    part,
                    full.crop(Region {
                        x,
                        y,
                        width: rw,
                        height: rh
                    }),
                    "{s:?} {x},{y}"
                );
            }
        }
    }

    #[test]
    fn cancel_stops_the_render() {
        let img = image(64, 300, |x, y| {
            [x as f32 / 63.0, y as f32 / 299.0, 0.5, 1.0]
        });
        let s = settings(3.0);
        assert!(render_cancellable(s, &img, 0, &mut || true).is_none());
        // Cancelled after a few polls (mid-band) still stops.
        let mut polls = 0;
        assert!(render_cancellable(s, &img, 0, &mut || {
            polls += 1;
            polls > 3
        })
        .is_none());
        // Never cancelled: the plain render.
        assert_eq!(
            render_cancellable(s, &img, 0, &mut || false),
            Some(render(s, &img))
        );
    }
}
