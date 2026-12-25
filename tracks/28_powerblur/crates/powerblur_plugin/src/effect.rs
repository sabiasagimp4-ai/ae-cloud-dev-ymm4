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

/// Tables per value row: `suf`, `pre`, `tot`, a padded row each.
const TABLES: usize = 3;

/// Fills the three tables of one channel's padded value row.
fn build_tables(values: &[f32], out: &mut [f32], g: Grid, rows: Rows) {
    let w = rows.w;
    let v = &values[rows.pad..rows.pad + w];
    let (suf_row, rest) = out.split_at_mut(rows.stride);
    let (pre_row, tot_row) = rest.split_at_mut(rows.stride);
    let suf = &mut suf_row[rows.pad..rows.pad + w];
    let pre = &mut pre_row[rows.pad..rows.pad + w];
    let tot = rows.body(tot_row, 0.0, 0.0);
    let blocks = g.count(w);
    for k in 0..blocks {
        let x0 = (k * g.bs).max(g.off) - g.off;
        let x1 = ((k + 1) * g.bs).min(w + g.off) - g.off;
        let (v, pre, suf) = (&v[x0..x1], &mut pre[x0..x1], &mut suf[x0..x1]);
        let n = v.len();
        let (mut up, mut down) = (0.0f32, 0.0f32);
        for i in 0..n {
            up += v[i];
            pre[i] = up;
            down += v[n - 1 - i];
            suf[n - 1 - i] = down;
        }
        let inner = k > 0 && k + 1 < blocks;
        tot[x0..x1].fill(if inner { up } else { 0.0 });
    }
    let (first, last) = (suf[0], pre[w - 1]);
    rows.body(suf_row, first, 0.0);
    rows.body(pre_row, 0.0, last);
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

/// One output row of one channel: where the disc's rows are.
struct Disc<'a> {
    rows: Rows,
    /// The channel's value rows and tables (`tables` empty for direct sums).
    values: &'a [f32],
    tables: &'a [f32],
    /// Half width, start of the padded value row and of the padded tables,
    /// top to bottom.
    spans: &'a [(usize, usize, usize)],
    blocks: &'a [f32],
    bs: usize,
}

/// Lanes per step.
const VECS: usize = STEP / 8;

/// Adds the edge terms of a span: the first and the last pixel times the
/// number of missing pixels, for the outputs from `x` on.
#[inline(always)]
unsafe fn add_edges<L: Lanes>(
    acc: &mut [L; VECS],
    row: *const f32,
    w: usize,
    x: usize,
    half: usize,
) {
    // SAFETY: the caller's: `row` has `w` pixels.
    unsafe {
        let steps = L::load([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0].as_ptr());
        let (first, last) = (L::splat(*row), L::splat(*row.add(w - 1)));
        for v in 0..VECS {
            let at = |k: isize| L::splat((k + (x + 8 * v) as isize) as f32).add(steps);
            let left = L::splat(0.0).sub(at(-(half as isize))).positive();
            let right = at(half as isize - (w as isize - 1)).positive();
            acc[v] = acc[v].add(left.mul(first)).add(right.mul(last));
        }
    }
}

/// The disc sums of the outputs `x..x + STEP`.
#[inline(always)]
unsafe fn sum_step<L: Lanes>(d: &Disc, x: usize, out: *mut f32) {
    let w = d.rows.w;
    // SAFETY: `sum_row` checked that every span's rows are inside the
    // slices; x + STEP + half <= stride - pad.
    unsafe {
        let mut acc = [L::splat(0.0); VECS];
        for &(half, value_row, table_row) in d.spans {
            let row = d.values.as_ptr().add(value_row + d.rows.pad);
            let a = row.add(x).wrapping_sub(half);
            let edge = x < half || x + STEP + half > w;
            if d.tables.is_empty() {
                for k in 0..=2 * half {
                    for (v, acc) in acc.iter_mut().enumerate() {
                        *acc = acc.add(L::load(a.add(k + 8 * v)));
                    }
                }
            } else {
                let suf = d.tables.as_ptr().add(table_row + d.rows.pad + x - half);
                let pre = suf.add(d.rows.stride + 2 * half);
                let tot = suf.add(2 * d.rows.stride);
                let block = d.blocks.as_ptr().add(d.rows.pad + x - half);
                // Blocks between the ends: `inner`, and one more where the
                // span's phase makes it touch another block.
                let inner = 2 * half / d.bs;
                if inner == 0 || edge {
                    for (v, acc) in acc.iter_mut().enumerate() {
                        let first = L::load(block.add(8 * v));
                        let last = L::load(block.add(8 * v + 2 * half));
                        let crossing = first.less(last);
                        let one = L::splat(1.0);
                        let within = last.less(first.add(one));
                        if within.any() {
                            // Pixels no lane reads inside the row are 0.
                            let at = x + 8 * v;
                            let from = half.saturating_sub(at + 7);
                            let to = (2 * half).min((w + half).saturating_sub(at + 1));
                            for k in from..=to {
                                *acc = acc.add(L::load(a.add(8 * v + k)).and(within));
                            }
                        }
                        if crossing.any() {
                            *acc = acc.add(L::load(suf.add(8 * v)).and(crossing));
                            for t in 1..=inner {
                                let at = 8 * v + t * d.bs;
                                let between = L::load(block.add(at)).less(last);
                                *acc = acc.add(L::load(tot.add(at)).and(between));
                            }
                            *acc = acc.add(L::load(pre.add(8 * v)).and(crossing));
                        }
                    }
                } else {
                    for (v, acc) in acc.iter_mut().enumerate() {
                        let mut s = acc.add(L::load(suf.add(8 * v)));
                        for t in 1..inner {
                            s = s.add(L::load(tot.add(8 * v + t * d.bs)));
                        }
                        let at = 8 * v + inner * d.bs;
                        let last = L::load(block.add(8 * v + 2 * half));
                        let between = L::load(block.add(at)).less(last);
                        s = s.add(L::load(tot.add(at)).and(between));
                        *acc = s.add(L::load(pre.add(8 * v)));
                    }
                }
            }
            if edge {
                add_edges(&mut acc, row, w, x, half);
            }
        }
        for (v, acc) in acc.iter().enumerate() {
            acc.store(out.add(8 * v));
        }
    }
}

/// The disc sums of the outputs `from..to` (`from` a multiple of [`STEP`]).
/// `out` starts at pixel 0 and has room for whole steps.
fn sum_row(d: &Disc, from: usize, to: usize, out: &mut [f32]) {
    let rows = d.rows;
    let end = to.min(rows.w).next_multiple_of(STEP);
    assert!(from % STEP == 0 && end <= out.len() && end + rows.pad <= rows.stride);
    assert!(d.blocks.len() >= rows.stride || d.tables.is_empty());
    for &(half, value_row, table_row) in d.spans {
        assert!(half + STEP <= rows.pad && value_row + rows.stride <= d.values.len());
        assert!(d.tables.is_empty() || table_row + TABLES * rows.stride <= d.tables.len());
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
    let blocks = if direct {
        Vec::new()
    } else {
        block_numbers(grid, rows)
    };
    let table_len = TABLES * row_len;
    let band = band_rows(h, ext).next_multiple_of(BLOCK);
    // Columns summed before moving on to the next output row, so that the
    // rows and tables of a disc stay in the cache.
    let reach = (2 * ext + BLOCK) * if direct { 4 } else { 16 };
    let columns = ((1usize << 20) / reach).clamp(2 * STEP, 1 << 16) / STEP * STEP;
    for y0 in (0..h).step_by(band) {
        if cancel() {
            return None;
        }
        let n = workers();
        let y1 = (y0 + band).min(h);
        let t0 = y0.saturating_sub(ext);
        let t1 = (y1 + ext).min(h);
        let tables = if direct {
            Vec::new()
        } else {
            let build = |r0: usize, chunk: &mut [f32]| {
                for (i, out) in chunk.chunks_exact_mut(TABLES * rows.stride).enumerate() {
                    let row = (t0 + r0) * channels + i;
                    build_tables(&values[row * rows.stride..][..rows.stride], out, grid, rows);
                }
            };
            // SAFETY: every row is written completely before it is read.
            unsafe { new_rows((t1 - t0) * table_len, table_len, 4, n, build) }
        };
        let block_len = stride * BLOCK;
        let end = out.len().min(y1 * stride);
        par_rows(&mut out[y0 * stride..end], stride, BLOCK, n, |r0, chunk| {
            let count = chunk.len().div_ceil(stride);
            debug_assert!(chunk.len() <= block_len);
            let len = w.next_multiple_of(STEP);
            let mut sums = vec![0.0f32; channels * BLOCK * len];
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
            for (c, plane) in sums.chunks_exact_mut(BLOCK * len).enumerate() {
                for x0 in (0..w).step_by(columns) {
                    for (i, acc) in plane.chunks_exact_mut(len).take(count).enumerate() {
                        let y = (y0 + r0 + i) as i32;
                        at.clear();
                        at.extend(spans.iter().map(|&(dy, half)| {
                            let sy = (y + dy).clamp(0, h as i32 - 1) as usize;
                            let table = if direct { 0 } else { (sy - t0) * channels + c };
                            (
                                half as usize,
                                (sy * channels + c) * rows.stride,
                                table * TABLES * rows.stride,
                            )
                        }));
                        let disc = Disc {
                            rows,
                            values: &values,
                            tables: &tables,
                            spans: &at,
                            blocks: &blocks,
                            bs: grid.bs,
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
                    let first = (c * BLOCK + i) * len;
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

/// The final byte of a mean, by the leading bits of the mean.
///
/// The curve (power, sRGB encoding, rounding to 8 bits) is monotone and its
/// computed values are within 1e-5 of the exact ones, so an interval of means
/// whose two ends give the same byte, with a much larger margin than that,
/// has one byte. The other intervals (about one mean in 30 for p = 3) are
/// marked [`Bytes::EXACT`] and computed.
struct Bytes {
    inv_p: f32,
    table: Vec<u16>,
}

impl Bytes {
    const EXACT: u16 = 0x100;
    /// An interval has 2^SHIFT consecutive floats.
    const SHIFT: u32 = 13;
    /// The table covers 2^-64..2^64; all smaller means are its first
    /// interval, all larger ones its last.
    const FIRST: u32 = (127 - 64) << (23 - Self::SHIFT);
    const LEN: usize = 128 << (23 - Self::SHIFT);
    const MARGIN: f32 = 1.0 / 256.0;

    fn new(inv_p: f32) -> Self {
        let mut ends: Vec<f32> = (0..=Self::LEN as u32)
            .map(|i| f32::from_bits((Self::FIRST + i) << Self::SHIFT))
            .collect();
        ends[0] = 0.0;
        ends[Self::LEN] = f32::MAX;
        Self::encode(&mut ends, inv_p);
        let mut table: Vec<u16> = ends
            .windows(2)
            .map(|e| {
                let level = |v: f32| v.clamp(0.0, 1.0) * 255.0 + 0.5;
                let lo = level(e[0].min(e[1])) - Self::MARGIN;
                let hi = level(e[0].max(e[1])) + Self::MARGIN;
                if lo.floor() == hi.floor() || (hi >= 255.0 && lo >= 255.0) {
                    (lo as u16).min(255)
                } else {
                    Self::EXACT
                }
            })
            .collect();
        // The gather reads 32 bits per entry.
        table.push(0);
        Bytes { inv_p, table }
    }

    /// The table for `inv_p`, kept for the next frame.
    fn get(inv_p: f32) -> Arc<Self> {
        static LAST: Mutex<Option<Arc<Bytes>>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match &*last {
            Some(b) if b.inv_p == inv_p => b.clone(),
            _ => last.insert(Arc::new(Self::new(inv_p))).clone(),
        }
    }

    fn encode(means: &mut [f32], inv_p: f32) {
        pow_slice(means, inv_p, &mut Vec::new());
        linear_to_srgb_slice(means);
    }

    #[inline(always)]
    fn index(mean: f32) -> usize {
        let bits = mean.to_bits() >> Self::SHIFT;
        bits.clamp(Self::FIRST, Self::FIRST + Self::LEN as u32 - 1) as usize - Self::FIRST as usize
    }

    /// An opaque BGRA8 row from the colour sums.
    fn write_row(&self, sums: &Sums, count: f32, out: &mut [u8]) {
        let w = out.len() / 4;
        let planes = [2, 1, 0].map(|c| &sums.planes[c][..w]);
        // Byte positions and means still to compute.
        let mut exact: (Vec<u32>, Vec<f32>) = Default::default();
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if ae_detmath::x4::available() {
            // SAFETY: AVX2 is present.
            start = unsafe { self.write_row_avx2(planes, count, out, &mut exact) };
        }
        for x in start..w {
            for (c, plane) in planes.iter().enumerate() {
                let mean = plane[x] / count;
                let byte = self.table[Self::index(mean)];
                if byte == Self::EXACT {
                    exact.0.push((4 * x + c) as u32);
                    exact.1.push(mean);
                }
                out[4 * x + c] = byte as u8;
            }
            out[4 * x + 3] = 255;
        }
        Self::encode(&mut exact.1, self.inv_p);
        for (&at, &v) in exact.0.iter().zip(&exact.1) {
            out[at as usize] = ae_plugin_kit::host_pixels::to_u8(v);
        }
    }

    /// Eight pixels per step; returns the number of pixels done.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn write_row_avx2(
        &self,
        planes: [&[f32]; 3],
        count: f32,
        out: &mut [u8],
        exact: &mut (Vec<u32>, Vec<f32>),
    ) -> usize {
        use std::arch::x86_64::*;
        assert!(self.table.len() > Self::LEN);
        let n = out.len() / 32 * 8;
        let planes = planes.map(|p| &p[..n]);
        let first = _mm256_set1_epi32(Self::FIRST as i32);
        let last = _mm256_set1_epi32(Self::LEN as i32 - 1);
        for x in (0..n).step_by(8) {
            let mut px = _mm256_set1_epi32(0xff00_0000u32 as i32);
            for (c, plane) in planes.iter().enumerate() {
                // SAFETY: eight values at x; the index is within the table.
                let (mean, byte) = unsafe {
                    let sum = _mm256_loadu_ps(plane.as_ptr().add(x));
                    let mean = _mm256_div_ps(sum, _mm256_set1_ps(count));
                    let i = _mm256_srli_epi32::<{ Self::SHIFT as i32 }>(_mm256_castps_si256(mean));
                    let i = _mm256_max_epi32(_mm256_sub_epi32(i, first), _mm256_setzero_si256());
                    let i = _mm256_min_epi32(i, last);
                    (
                        mean,
                        _mm256_i32gather_epi32::<2>(self.table.as_ptr().cast(), i),
                    )
                };
                // EXACT's bit as the sign.
                let flag = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(byte));
                let mut todo = _mm256_movemask_ps(flag) as u32;
                if todo != 0 {
                    let mut means = [0.0f32; 8];
                    // SAFETY: eight values.
                    unsafe { _mm256_storeu_ps(means.as_mut_ptr(), mean) };
                    while todo != 0 {
                        let lane = todo.trailing_zeros() as usize;
                        exact.0.push((4 * (x + lane) + c) as u32);
                        exact.1.push(means[lane]);
                        todo &= todo - 1;
                    }
                }
                let byte = _mm256_and_si256(byte, _mm256_set1_epi32(0xff));
                px = _mm256_or_si256(px, _mm256_sll_epi32(byte, _mm_cvtsi32_si128(8 * c as i32)));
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
        par_rows(output, out_stride, BLOCK, n, |y0, rows| {
            let mut line = vec![[0.0f32; 4]; w];
            for (i, row) in rows.chunks_mut(out_stride).enumerate() {
                source.read(y0 + i, &mut line);
                encode_row_bgra8(&line, &mut row[..w * 4]);
            }
        });
        return;
    }
    let bytes = (s.mix == 1.0).then(|| Bytes::get(1.0 / effective_exponent(s.exponent)));
    let finish = |y: usize, sums: &Sums, row: &mut [u8]| {
        let row = &mut row[..w * 4];
        if let (Some(bytes), Some(count)) = (&bytes, sums.count) {
            return bytes.write_row(sums, count, row);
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
        for (w, h) in [(1usize, 1usize), (7, 5), (130, 9), (301, 4)] {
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
                (20.0, 17),
                (32.0, -9),
                (70.0, 3),
            ] {
                let grid = Grid::new(r, origin);
                let rows = Rows::new(w, r.ceil() as usize);
                let direct = direct_sums(r);
                let blocks = block_numbers(grid, rows);
                let ts = 2 * w + grid.count(w);
                let mut old = vec![[0.0f32; 4]; h * ts];
                for y in 0..h {
                    build_row_tables(&packed[y * w..][..w], &mut old[y * ts..][..ts], grid);
                }
                for c in 0..4 {
                    let mut values = vec![9.0f32; h * rows.stride];
                    let mut tables = vec![9.0f32; TABLES * h * rows.stride];
                    for y in 0..h {
                        let row = &mut values[y * rows.stride..][..rows.stride];
                        for (v, px) in rows.body(row, 0.0, 0.0).iter_mut().zip(&packed[y * w..]) {
                            *v = px[c];
                        }
                        let out = &mut tables[TABLES * y * rows.stride..][..TABLES * rows.stride];
                        build_tables(row, out, grid, rows);
                    }
                    let y = h / 2;
                    let mut want = vec![[0.0f32; 4]; w];
                    let mut spans = Vec::new();
                    for (dy, half) in disc_spans(r) {
                        let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let (row, all) = (&packed[sy * w..][..w], vec![true; w]);
                        if direct {
                            add_span_direct(&mut want, &all, row, half);
                        } else {
                            add_span(&mut want, &all, row, &old[sy * ts..][..ts], half, grid);
                        }
                        let at = sy * rows.stride;
                        spans.push((half as usize, at, TABLES * at));
                    }
                    let disc = Disc {
                        rows,
                        values: &values,
                        tables: if direct { &[] } else { &tables },
                        spans: &spans,
                        blocks: &blocks,
                        bs: grid.bs,
                    };
                    let mut best = vec![0.0f32; w.next_multiple_of(STEP)];
                    let mut plain = best.clone();
                    sum_row(&disc, 0, w, &mut best);
                    for x in (0..w).step_by(STEP) {
                        // SAFETY: `sum_row` checked the same ranges.
                        unsafe { sum_step::<Plain>(&disc, x, plain.as_mut_ptr().add(x)) };
                    }
                    for x in 0..w {
                        let bits = want[x][c].to_bits();
                        assert_eq!(best[x].to_bits(), bits, "{w}x{h} r {r} x {x} c {c}");
                        assert_eq!(plain[x].to_bits(), bits, "{w}x{h} r {r} x {x} c {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn byte_table_equals_the_curve() {
        for inv_p in [1.0f32 / 3.0, 1.0, -0.5, 20.0] {
            let bytes = Bytes::new(inv_p);
            let w = 200_000;
            let means: Vec<f32> = (0..w as u32)
                .map(|i| f32::from_bits(i.wrapping_mul(10_007) % 0x7f00_0000))
                .collect();
            let sums = Sums {
                planes: [&means; 4],
                count: Some(1.0),
            };
            let mut got = vec![0u8; 4 * w];
            bytes.write_row(&sums, 1.0, &mut got);
            let mut want = means.clone();
            Bytes::encode(&mut want, inv_p);
            for (x, v) in want.iter().enumerate() {
                let v = ae_plugin_kit::host_pixels::to_u8(*v);
                assert_eq!(
                    got[4 * x..4 * x + 4],
                    [v, v, v, 255],
                    "{inv_p} {:e}",
                    means[x]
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
