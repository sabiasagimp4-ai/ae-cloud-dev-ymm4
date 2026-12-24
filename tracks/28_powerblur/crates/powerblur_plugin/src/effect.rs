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
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{for_each_row_chunk, workers_for, DEFAULT_MIN_ELEMENTS};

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
// Deterministic transcendentals and transfer curves (ae_detmath, no libm;
// the guarded pair follows track 18's copies)

fn finite_guard(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else if v.is_infinite() {
        v.signum() * LINEAR_GUARD
    } else {
        v.clamp(-LINEAR_GUARD, LINEAR_GUARD)
    }
}

fn cast_guard(v: f64) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-(LINEAR_GUARD as f64), LINEAR_GUARD as f64) as f32
    }
}

/// `x^y` for `x >= 0` via `ae_detmath::pow`, guarded to the linear
/// range. `pow(x, 1)` returns `x` exactly.
fn pow_det(x: f32, y: f32) -> f32 {
    cast_guard(ae_detmath::pow(x as f64, y as f64))
}

/// sRGB encoded to linear, with deterministic powers and a guard for
/// unusually large finite inputs that overflow the transfer curve.
fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        finite_guard(v / 12.92)
    } else {
        cast_guard(ae_detmath::pow((v as f64 + 0.055) / 1.055, 2.4))
    }
}

/// Linear to sRGB. Negative light is clipped to 0 first; there is no
/// top clip, so HDR values encode to above 1.
fn linear_to_srgb(v: f32) -> f32 {
    let v = finite_guard(v).max(0.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        cast_guard(1.055 * ae_detmath::pow(v as f64, 1.0 / 2.4) - 0.055)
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

/// The prepared linear value of one channel: floored for negative
/// exponents, clamped at 0 otherwise. It is also the no-coverage
/// fallback (the power mean of a single sample is that sample).
#[inline]
fn prepared(v: f32, negative: bool) -> f32 {
    let lin = srgb_to_linear(v);
    if negative {
        lin.max(NEGATIVE_FLOOR)
    } else {
        lin.max(0.0)
    }
}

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
    run(settings, input, 0, None, &mut || false).expect("an uncancelled render completes")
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
    run(settings, input, x_origin, None, cancel)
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
    let full = run(settings, input, x_origin, None, &mut || false)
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
    run(settings, input, 0, Some(workers.max(1)), &mut || false)
        .expect("an uncancelled render completes")
}

fn run(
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
    let workers =
        || fixed_workers.unwrap_or_else(|| workers_for(w * h, DEFAULT_MIN_ELEMENTS, MAX_WORKERS));
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let mut clean_px = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut clean_px, w, workers(), |y0, chunk| {
        for (o, p) in chunk.iter_mut().zip(&input.pixels[y0 * w..]) {
            *o = [
                finite_or_zero(p[0]),
                finite_or_zero(p[1]),
                finite_or_zero(p[2]),
                sanitize(p[3], 0.0, 1.0, 0.0),
            ];
        }
    });
    let clean = Image::new(w, h, clean_px);
    // Mix at zero, or a disc of the centre tap alone, is the identity.
    if s.mix == 0.0 || is_identity(s) {
        return Some(clean);
    }
    if cancel() {
        return None;
    }
    let p = effective_exponent(s.exponent);
    let inv_p = 1.0 / p;
    let negative = p < 0.0;
    // Prepare + power stage: the prepared value raised to p,
    // premultiplied by the coverage, so the disc sums are coverage
    // weighted.
    let mut packed = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut packed, w, workers(), |y0, chunk| {
        for (dst, src) in chunk.iter_mut().zip(&clean.pixels[y0 * w..]) {
            let a = src[3];
            for c in 0..3 {
                dst[c] = finite_guard(a * pow_det(prepared(src[c], negative), p));
            }
            dst[3] = a;
        }
    });
    if cancel() {
        return None;
    }
    let spans = disc_spans(s.radius);
    let ext = s.radius.ceil() as usize;
    let grid = Grid::new(s.radius, x_origin);
    let direct = direct_sums(s.radius);
    let nb = grid.count(w);
    let ts = if direct { 0 } else { 2 * w + nb };
    let band = band_rows(h, ext);
    let m = s.mix;
    let mut pixels = vec![[0.0f32; 4]; w * h];
    let mut tables: Vec<[f32; 4]> = Vec::new();
    for y0 in (0..h).step_by(band) {
        if cancel() {
            return None;
        }
        let n = workers();
        let y1 = (y0 + band).min(h);
        let t0 = y0.saturating_sub(ext);
        let t1 = (y1 + ext).min(h);
        if !direct {
            tables.resize((t1 - t0) * ts, [0.0; 4]);
            for_each_row_chunk(&mut tables, ts, n, |r0, chunk| {
                for (i, out) in chunk.chunks_mut(ts).enumerate() {
                    let y = t0 + r0 + i;
                    build_row_tables(&packed[y * w..(y + 1) * w], out, grid);
                }
            });
        }
        let tables = &tables;
        for_each_row_chunk(&mut pixels[y0 * w..y1 * w], w, n, |r0, chunk| {
            // One row of sums and its active mask, reused per row.
            let mut acc = vec![[0.0f32; 4]; w];
            let mut active = vec![false; w];
            for (i, row) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + r0 + i;
                let base = y * w;
                let src_row = &clean.pixels[base..base + w];
                acc.fill([0.0; 4]);
                // Transparent centers keep their colour; skip their sums.
                for (on, src) in active.iter_mut().zip(src_row) {
                    *on = src[3] > 0.0;
                }
                for &(dy, half) in &spans {
                    let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    let src = &packed[sy * w..(sy + 1) * w];
                    if direct {
                        add_span_direct(&mut acc, &active, src, half);
                    } else {
                        let tr = sy - t0;
                        add_span(
                            &mut acc,
                            &active,
                            src,
                            &tables[tr * ts..(tr + 1) * ts],
                            half,
                            grid,
                        );
                    }
                }
                for (x, dst) in row.iter_mut().enumerate() {
                    let src = src_row[x];
                    if src[3] <= 0.0 {
                        // Preserve unobservable straight RGB under fully
                        // transparent pixels (track 18's rule).
                        *dst = src;
                        continue;
                    }
                    let mut out = [0.0f32; 4];
                    for c in 0..3 {
                        let lin = if acc[x][3] > COVERAGE_EPSILON {
                            pow_det((acc[x][c] / acc[x][3]).max(0.0), inv_p)
                        } else {
                            prepared(src[c], negative)
                        };
                        out[c] = src[c] * (1.0 - m) + linear_to_srgb(lin) * m;
                    }
                    out[3] = src[3];
                    *dst = out;
                }
            }
        });
    }
    Some(Image::new(w, h, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let expected = linear_to_srgb(NEGATIVE_FLOOR);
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
