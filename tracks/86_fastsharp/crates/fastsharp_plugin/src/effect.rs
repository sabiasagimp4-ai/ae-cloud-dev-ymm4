//! FastSharp: an ultra-fast unsharp mask. The output is
//! `src + Amount * (src - blurred(src))`, with an optional
//! Photoshop-style threshold gate and a luminance-only mode.
//!
//! The blur approximates a Gaussian of sigma = Radius / 2 with
//! **three cascaded separable box blurs** whose widths come from
//! the standard 3-box decomposition (the same formulas as the
//! director's verified Python prototype, `gaussish_blur`). Each
//! box blur is a sliding-window running sum, so the per-pixel
//! cost is O(1) at any radius: Radius 50 costs the same as
//! Radius 2. That flat cost curve is the point of the effect.
//!
//! Semantics (from the prototype, `unsharp`):
//!
//! - Edge handling is clamp (replicate edge pixels) on both axes.
//! - The gate is hard: where `|delta| <= Threshold` the pixel is
//!   unchanged; the delta applies only where `|delta| > Threshold`
//!   (Threshold is stored as a fraction, AE levels / 255).
//! - Luminance Only (default): the delta is the Rec.709 luma
//!   difference `Y(src) - Y(blur)` (0.2126 / 0.7152 / 0.0722),
//!   gated on `|delta Y|` and applied equally to R, G, B.
//!   Off: per-channel deltas, each gated on its own `|delta|`.
//! - Alpha passes through unchanged. The blur runs on the
//!   straight RGB only (the repo's alpha contract,
//!   docs/alpha-contract.md): the same straight colour sharpens
//!   to the same result at every alpha.
//! - Radius <= 0.05 or Amount == 0 is a passthrough.
//! - Nothing is clamped: HDR and negative values flow through
//!   the formulas, as the alpha contract requires. Input values
//!   are made finite first (NaN is 0).
//!
//! Differences from the Python prototype, all at float-rounding
//! level: the prototype accumulates box sums with `cumsum` in
//! f64 and applies the vertical box before the horizontal one;
//! this port uses f32 sliding-window running sums (mandated:
//! mathematically the same result up to float rounding) and
//! applies horizontal then vertical (separable blurs commute).
//! The box-width decomposition itself is computed in f64 with
//! the prototype's round-half-to-even, so the widths — the only
//! part that changes the look discretely — match it exactly.
//!
//! Worker invariance: the kit contract is bit-identical output
//! for any worker count. Horizontal running sums restart at the
//! left edge of every row, and rows are never split across
//! workers. Vertical running sums would depend on where a
//! worker's row chunk starts, so the vertical pass works in
//! row blocks of exactly [`RESTART`] rows (the kit's `par_rows`
//! hands blocks to workers one at a time): every block starts
//! on a multiple of `RESTART` with a direct window sum and
//! slides within the block, which makes the sum for any row a
//! pure function of the input — a block boundary can never
//! change it. As a side effect the restarts also bound f32
//! running-sum drift (at most `RESTART` slide steps on the
//! vertical axis, [`RESTART_H`] on the horizontal).
//!
//! The last box of the cascade writes the finished pixels
//! through the unsharp combine (see `render_with_workers`), so
//! the blurred frame is never materialized.
//!
//! A partial render is a crop of the whole result: the AE glue
//! asks for the input grown by [`margin`] (the total box reach),
//! and every output pixel then reads the same neighbourhood it
//! would in a full render. (The vertical restart lattice is
//! buffer-relative, so an AE partial render whose input buffer
//! starts at a different frame row can differ from the full
//! render by float rounding in the vertical sums, ~1e-6; the
//! region tests here use one input buffer, where the crop is
//! exact.)

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Amount, as a factor (the AE slider's 0 %).
pub const MIN_AMOUNT: f32 = 0.0;
/// Largest Amount, as a factor (the AE slider's 400 %).
pub const MAX_AMOUNT: f32 = 4.0;
/// Smallest Radius in pixels.
pub const MIN_RADIUS: f32 = 0.0;
/// Largest Radius in pixels.
pub const MAX_RADIUS: f32 = 50.0;
/// Smallest Threshold, as a fraction (the AE slider's 0 levels).
pub const MIN_THRESHOLD: f32 = 0.0;
/// Largest Threshold, as a fraction (the AE slider's 255 levels).
pub const MAX_THRESHOLD: f32 = 1.0;

/// At or below this Radius the prototype returns the input
/// unchanged (and the box widths would all be 1 anyway).
pub const PASSTHROUGH_RADIUS: f32 = 0.05;

/// Row blocks for the vertical pass: every block starts on a
/// multiple of `RESTART` (see the module docs on worker
/// invariance).
pub(crate) const RESTART: usize = 256;

/// Horizontal restarts only bound f32 drift (rows are never
/// split across workers, so invariance does not need them);
/// a longer interval is fine there.
pub(crate) const RESTART_H: usize = 512;

/// Rec.709 luma weights (the prototype's, on the stored values).
pub(crate) const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Sharpening strength as a factor (AE slider percent / 100).
    pub amount: f32,
    /// Blur radius in pixels; the Gaussian sigma is radius / 2.
    pub radius: f32,
    /// Gate width as a fraction (AE slider levels / 255).
    pub threshold: f32,
    /// True: one luma delta for all channels. False: per-channel.
    pub luma_only: bool,
}

impl Default for Settings {
    /// Amount 100 %, Radius 2 px, Threshold 0, Luminance Only on.
    fn default() -> Self {
        Self {
            amount: 1.0,
            radius: 2.0,
            threshold: 0.0,
            luma_only: true,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to
    /// the defaults.
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        Self {
            amount: sanitize(self.amount, MIN_AMOUNT, MAX_AMOUNT, d.amount),
            radius: sanitize(self.radius, MIN_RADIUS, MAX_RADIUS, d.radius),
            threshold: sanitize(self.threshold, MIN_THRESHOLD, MAX_THRESHOLD, d.threshold),
            luma_only: self.luma_only,
        }
    }
}

// ---------------------------------------------------------------------------
// Box-width decomposition (the prototype's `gaussish_blur`, in f64)

/// Round half to even, like Python's `round()` on a float (the
/// prototype's `m` uses it; at an exact .5 the two roundings can
/// pick different box widths, so match it exactly).
fn round_half_even(x: f64) -> i64 {
    let f = x.floor();
    let diff = x - f;
    if diff < 0.5 {
        f as i64
    } else if diff > 0.5 {
        f as i64 + 1
    } else if (f as i64) % 2 == 0 {
        f as i64
    } else {
        f as i64 + 1
    }
}

/// The three box widths for `radius` (odd, ascending runs of the
/// lower width then the upper width), from the standard 3-box
/// Gaussian decomposition with sigma = radius / 2:
///
/// ```text
/// w_ideal = sqrt(12 sigma^2 / 3 + 1)
/// wl = floor(w_ideal) made odd, wu = wl + 2
/// m  = round((12 sigma^2 - 3 wl^2 - 12 wl - 9) / (-4 wl - 4))
/// widths = [wl; m] ++ [wu; 3 - m]
/// ```
///
/// Cross-checked against the Python prototype (see the tests):
/// radius 2 -> [1, 1, 3], 8 -> [7, 7, 9], 50 -> [49, 49, 51].
pub fn box_widths(radius: f32) -> [usize; 3] {
    let sigma = radius as f64 / 2.0;
    if !(sigma > 0.0) {
        return [1, 1, 1];
    }
    let n = 3.0f64;
    let w_ideal = (12.0 * sigma * sigma / n + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i64;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m = round_half_even(
        (12.0 * sigma * sigma - n * (wl as f64) * (wl as f64) - 4.0 * n * (wl as f64) - 3.0 * n)
            / (-4.0 * (wl as f64) - 4.0),
    )
    .clamp(0, 3);
    core::array::from_fn(|i| {
        if (i as i64) < m {
            wl as usize
        } else {
            wu as usize
        }
    })
}

/// Total one-sided reach of the cascaded boxes, in pixels: the
/// input margin a partial render needs (same on both axes).
pub fn blur_reach(radius: f32) -> usize {
    box_widths(radius).iter().map(|w| (w - 1) / 2).sum()
}

/// Input margin (x, y) for SmartPreRender at these settings.
pub fn margin(settings: &Settings) -> (i32, i32) {
    let reach = blur_reach(settings.sanitized().radius) as i32;
    (reach, reach)
}

// ---------------------------------------------------------------------------
// Sliding-window box blur (RGB only, straight, f32)

/// A frame buffer of `n` pixels, uninitialized. Every caller
/// overwrites every element before any read, so the serial
/// zero-fill of tens of megabytes per render is pure waste —
/// and with fresh OS pages the first-touch cost lands on the
/// parallel workers instead of the allocating thread.
///
/// SAFETY (at the call sites): the element types are plain
/// f32 arrays — every bit pattern is a valid value — and each
/// pass in this module writes the whole buffer before reading
/// any of it (dropping f32 arrays reads nothing).
fn uninit_pixels<T: Copy>(n: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(n);
    // SAFETY: see the function docs.
    unsafe { v.set_len(n) }
    v
}

/// The input's RGB as packed triples, made finite (alpha is not
/// blurred; it passes through at the end).
fn extract_rgb(input: &Image) -> Vec<[f32; 3]> {
    input
        .pixels
        .iter()
        .map(|p| {
            [
                finite_or_zero(p[0]),
                finite_or_zero(p[1]),
                finite_or_zero(p[2]),
            ]
        })
        .collect()
}

/// One row of the horizontal box blur: `dst[x]` is the mean of
/// `src[clamp(x - r) ..= clamp(x + r)]` (edge clamp). The running
/// sum restarts with a direct sum every [`RESTART_H`] columns,
/// anchored at column 0, so the arithmetic is the same no
/// matter who computes the row.
fn box_row(src: &[[f32; 3]], dst: &mut [[f32; 3]], r: usize, inv: f32) {
    let w = src.len();
    let box_w = 2 * r + 1;
    // Direct window sum at column x, offsets ascending.
    let direct = |x: usize, sum: &mut [f32; 3]| {
        *sum = [0.0; 3];
        for k in 0..box_w {
            let xi = (x + k).saturating_sub(r).min(w - 1);
            sum[0] += src[xi][0];
            sum[1] += src[xi][1];
            sum[2] += src[xi][2];
        }
    };
    for (block, cells) in dst.chunks_mut(RESTART_H).enumerate() {
        let start = block * RESTART_H;
        let mut sum = [0.; 3];
        direct(start, &mut sum);
        cells[0] = sum.map(|v| v * inv);
        let mut slide = |cell: &mut [f32; 3], add: [f32; 3], sub: [f32; 3]| {
            for c in 0..3 {
                sum[c] += add[c] - sub[c];
                cell[c] = sum[c] * inv;
            }
        };
        // Keep edge clamps out of the interior without changing restart points.
        let end = start + cells.len();
        let lo = (start + 1).max(r + 1).min(end);
        let hi = w.saturating_sub(r).min(end).max(lo);
        for x in start + 1..lo {
            slide(&mut cells[x - start], src[(x + r).min(w - 1)], src[0]);
        }
        if lo < hi {
            for ((cell, &a), &b) in cells[lo - start..hi - start]
                .iter_mut()
                .zip(&src[lo + r..hi + r])
                .zip(&src[lo - 1 - r..hi - 1 - r])
            {
                slide(cell, a, b);
            }
        }
        for x in hi..end {
            slide(&mut cells[x - start], src[w - 1], src[x - 1 - r]);
        }
    }
}

/// Horizontal box blur of width `box_w` (odd), rows in parallel.
fn box_h(src: &[[f32; 3]], dst: &mut [[f32; 3]], width: usize, box_w: usize, workers: usize) {
    if box_w <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let r = (box_w - 1) / 2;
    let inv = 1.0 / box_w as f32;
    for_each_row_chunk(dst, width, workers, |y0, chunk| {
        for (dy, drow) in chunk.chunks_mut(width).enumerate() {
            let srow = &src[(y0 + dy) * width..(y0 + dy + 1) * width];
            box_row(srow, drow, r, inv);
        }
    });
}

/// The first horizontal pass, reading the `Image` directly (the
/// RGB extraction is fused into it, saving a full pass over the
/// frame).
fn box_h_image(input: &Image, dst: &mut [[f32; 3]], box_w: usize, workers: usize) {
    let width = input.width;
    let r = (box_w - 1) / 2;
    let inv = 1.0 / box_w as f32;
    for_each_row_chunk(dst, width, workers, |y0, chunk| {
        let mut srow = vec![[0.0f32; 3]; width];
        for (dy, drow) in chunk.chunks_mut(width).enumerate() {
            let src = &input.pixels[(y0 + dy) * width..(y0 + dy + 1) * width];
            for (s, p) in srow.iter_mut().zip(src) {
                *s = [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                ];
            }
            box_row(&srow, drow, r, inv);
        }
    });
}

/// Direct vertical window sums at row `y` into `sums` (one per
/// column): `sums[x] = sum of src[clamp(y - r) ..= clamp(y + r)][x]`,
/// rows ascending.
fn direct_col_sums(
    src: &[[f32; 3]],
    width: usize,
    height: usize,
    r: usize,
    y: usize,
    sums: &mut [[f32; 3]],
) {
    for s in sums.iter_mut() {
        *s = [0.0; 3];
    }
    let box_w = 2 * r + 1;
    for k in 0..box_w {
        let yi = (y + k).saturating_sub(r).min(height - 1);
        let srow = &src[yi * width..(yi + 1) * width];
        for (s, v) in sums.iter_mut().zip(srow) {
            s[0] += v[0];
            s[1] += v[1];
            s[2] += v[2];
        }
    }
}

/// Slide vertical window sums from row `y - 1` to row `y`:
/// drop `clamp(y - 1 - r)`, add `clamp(y + r)`.
fn slide_col_sums(
    src: &[[f32; 3]],
    width: usize,
    height: usize,
    r: usize,
    y: usize,
    sums: &mut [[f32; 3]],
) {
    let add = &src[(y + r).min(height - 1) * width..((y + r).min(height - 1) + 1) * width];
    let sub = &src[(y - 1).saturating_sub(r) * width..(y - 1).saturating_sub(r) * width + width];
    for ((s, a), b) in sums.iter_mut().zip(add).zip(sub) {
        s[0] += a[0] - b[0];
        s[1] += a[1] - b[1];
        s[2] += a[2] - b[2];
    }
}

/// Vertical box blur of width `box_w` (odd), writing each
/// blurred pixel through `write(y, x, blurred)` — the identity
/// for intermediate stages; the last stage of the cascade
/// writes the finished output pixel (see
/// `render_with_workers`), which saves the blurred buffer's
/// write/read round trip. The destination is processed in row
/// blocks of [`RESTART`] rows (the kit's `par_rows` hands
/// blocks to workers one at a time). Every block starts on a
/// restart row, so it begins with the canonical direct window
/// sum and slides within the block — no block ever replays
/// another block's history, and the output is bit-identical
/// for any worker count.
fn box_v<T, W>(
    src: &[[f32; 3]],
    dst: &mut [T],
    width: usize,
    height: usize,
    box_w: usize,
    workers: usize,
    write: &W,
) where
    T: Send,
    W: Fn(usize, usize, [f32; 3]) -> T + Sync,
{
    debug_assert!(box_w > 1);
    let r = (box_w - 1) / 2;
    let inv = 1.0 / box_w as f32;
    par_rows(dst, width, RESTART, workers, |y0, chunk| {
        let rows = chunk.len() / width;
        let mut sums = vec![[0.0f32; 3]; width];
        direct_col_sums(src, width, height, r, y0, &mut sums);
        for dy in 0..rows {
            let y = y0 + dy;
            if dy > 0 {
                slide_col_sums(src, width, height, r, y, &mut sums);
            }
            let drow = &mut chunk[dy * width..(dy + 1) * width];
            for (x, (cell, s)) in drow.iter_mut().zip(&sums).enumerate() {
                *cell = write(y, x, [s[0] * inv, s[1] * inv, s[2] * inv]);
            }
        }
    });
}

/// The 3-box Gaussian approximation of the input's RGB, as
/// packed triples (the prototype's `gaussish_blur`).
fn gaussish_blur(input: &Image, widths: [usize; 3], workers: usize) -> Vec<[f32; 3]> {
    let (w, h) = (input.width, input.height);
    let mut cur = uninit_pixels(w * h);
    let mut tmp = uninit_pixels(w * h);
    let mut have_cur = false;
    for &bw in &widths {
        if bw <= 1 {
            continue;
        }
        if have_cur {
            box_h(&cur, &mut tmp, w, bw, workers);
        } else {
            box_h_image(input, &mut tmp, bw, workers);
            have_cur = true;
        }
        box_v(&tmp, &mut cur, w, h, bw, workers, &|_, _, b| b);
    }
    if !have_cur {
        // Every width was 1: the blur is the identity.
        cur = extract_rgb(input);
    }
    cur
}

// ---------------------------------------------------------------------------
// Render

/// The input with every component made finite (the passthrough
/// result, and the repo's input convention).
fn sanitized_copy(input: &Image) -> Image {
    Image::new(
        input.width,
        input.height,
        input
            .pixels
            .iter()
            .map(|p| {
                [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    finite_or_zero(p[3]),
                ]
            })
            .collect(),
    )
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

/// `region` of the result: the same pixels as [`render`],
/// cropped (the AE glue hands over an input that already
/// contains the region plus the blur margin).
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
    if s.amount == 0.0 || s.radius <= PASSTHROUGH_RADIUS {
        return sanitized_copy(input);
    }
    let widths = box_widths(s.radius);
    let active = widths.iter().filter(|&&bw| bw > 1).count();
    // The unsharp combine for one pixel, given its blurred RGB.
    let combine = |p: &[f32; 4], b: [f32; 3]| -> [f32; 4] {
        let sr = finite_or_zero(p[0]);
        let sg = finite_or_zero(p[1]);
        let sb = finite_or_zero(p[2]);
        let (dr, dg, db) = if s.luma_only {
            let dy = (LUMA[0] * sr + LUMA[1] * sg + LUMA[2] * sb)
                - (LUMA[0] * b[0] + LUMA[1] * b[1] + LUMA[2] * b[2]);
            let d = if dy.abs() > s.threshold { dy } else { 0.0 };
            (d, d, d)
        } else {
            let gate = |d: f32| if d.abs() > s.threshold { d } else { 0.0 };
            (gate(sr - b[0]), gate(sg - b[1]), gate(sb - b[2]))
        };
        [
            sr + s.amount * dr,
            sg + s.amount * dg,
            sb + s.amount * db,
            finite_or_zero(p[3]),
        ]
    };
    if active == 0 {
        // The blur is the identity (all widths 1): combine the
        // input with itself, which yields the input, sanitized.
        let mut out = uninit_pixels(w * h);
        for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
            for (dy, row) in chunk.chunks_mut(w).enumerate() {
                let src = &input.pixels[(y0 + dy) * w..(y0 + dy + 1) * w];
                for (cell, p) in row.iter_mut().zip(src) {
                    *cell = combine(
                        p,
                        [
                            finite_or_zero(p[0]),
                            finite_or_zero(p[1]),
                            finite_or_zero(p[2]),
                        ],
                    );
                }
            }
        });
        return Image::new(w, h, out);
    }
    // Run the cascade. Earlier boxes ping-pong through the
    // triple buffers (horizontal into `tmp`, vertical into
    // `cur`); the last active box's vertical pass writes the
    // finished pixels through `combine` (its `write` map in
    // `box_v`), so the blurred frame is never materialized.
    let mut out = uninit_pixels(w * h);
    let mut cur = uninit_pixels(w * h);
    let mut tmp = uninit_pixels(w * h);
    let mut have_cur = false;
    let mut seen = 0usize;
    for &bw in &widths {
        if bw <= 1 {
            continue;
        }
        seen += 1;
        if have_cur {
            box_h(&cur, &mut tmp, w, bw, workers);
        } else {
            box_h_image(input, &mut tmp, bw, workers);
            have_cur = true;
        }
        if seen == active {
            let write = |y: usize, x: usize, b: [f32; 3]| combine(&input.pixels[y * w + x], b);
            box_v(&tmp, &mut out, w, h, bw, workers, &write);
        } else {
            box_v(&tmp, &mut cur, w, h, bw, workers, &|_, _, b| b);
        }
    }
    Image::new(w, h, out)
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

    /// Deterministic pseudo-random image (finite, some HDR).
    fn noisy(w: usize, h: usize) -> Image {
        let mut state: u32 = 0x2545_0001;
        let mut next = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1 << 24) as f32) * 1.6 - 0.2
        };
        let mut px = Vec::with_capacity(w * h);
        for _ in 0..w * h {
            px.push([next(), next(), next(), 1.0]);
        }
        Image::new(w, h, px)
    }

    #[test]
    fn defaults_match_the_brief() {
        let d = Settings::default();
        assert_eq!(d.amount, 1.0);
        assert_eq!(d.radius, 2.0);
        assert_eq!(d.threshold, 0.0);
        assert!(d.luma_only);
    }

    #[test]
    fn box_widths_match_the_python_prototype() {
        // Computed with the prototype's own formulas in Python
        // (numpy float64, round-half-to-even).
        let cases: [(f32, [usize; 3], usize); 8] = [
            (0.5, [1, 1, 1], 0),
            (1.0, [1, 1, 1], 0),
            (2.0, [1, 1, 3], 1),
            (4.0, [3, 3, 5], 4),
            (8.0, [7, 7, 9], 10),
            (12.0, [11, 11, 13], 16),
            (25.0, [25, 25, 25], 36),
            (50.0, [49, 49, 51], 73),
        ];
        for (radius, widths, reach) in cases {
            assert_eq!(box_widths(radius), widths, "radius {radius}");
            assert_eq!(blur_reach(radius), reach, "radius {radius}");
        }
        // Widths are always odd, m in range: sweep the slider.
        let mut r = 0.0f32;
        while r <= 50.0 {
            let ws = box_widths(r);
            assert!(
                ws.iter().all(|w| w % 2 == 1 && *w >= 1),
                "radius {r}: {ws:?}"
            );
            r += 0.05;
        }
    }

    /// Reference blur in the prototype's own style: f64 cumsum
    /// box blurs, vertical axis first. Independent of the
    /// sliding-window code, so index bugs cannot hide.
    fn reference_blur(input: &Image, radius: f32) -> Vec<[f64; 3]> {
        let (w, h) = (input.width, input.height);
        let mut cur: Vec<[f64; 3]> = input
            .pixels
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
            .collect();
        fn box_axis(
            cur: &[[f64; 3]],
            w: usize,
            h: usize,
            bw: usize,
            vertical: bool,
        ) -> Vec<[f64; 3]> {
            if bw <= 1 {
                return cur.to_vec();
            }
            let r = (bw - 1) / 2;
            let (lines, line_len) = if vertical { (w, h) } else { (h, w) };
            let at = |cur: &[[f64; 3]], line: usize, i: isize| -> [f64; 3] {
                let i = i.clamp(0, line_len as isize - 1) as usize;
                if vertical {
                    cur[i * w + line]
                } else {
                    cur[line * w + i]
                }
            };
            let mut out = vec![[0.0f64; 3]; w * h];
            for line in 0..lines {
                // cumsum over the edge-padded line, as in numpy.
                let mut csum = vec![[0.0f64; 3]; line_len + 2 * r + 1];
                for i in 0..line_len + 2 * r {
                    let v = at(cur, line, i as isize - r as isize);
                    for c in 0..3 {
                        csum[i + 1][c] = csum[i][c] + v[c];
                    }
                }
                for i in 0..line_len {
                    let mut px = [0.0f64; 3];
                    for c in 0..3 {
                        px[c] = (csum[i + bw][c] - csum[i][c]) / bw as f64;
                    }
                    if vertical {
                        out[i * w + line] = px;
                    } else {
                        out[line * w + i] = px;
                    }
                }
            }
            out
        }
        for &bw in &box_widths(radius) {
            cur = box_axis(&cur, w, h, bw, true);
            cur = box_axis(&cur, w, h, bw, false);
        }
        cur
    }

    #[test]
    fn sliding_window_blur_matches_cumsum_reference() {
        let img = noisy(37, 23);
        for radius in [0.5f32, 2.0, 4.0, 8.0, 25.0, 50.0] {
            let got = gaussish_blur(&img, box_widths(radius), 1);
            let want = reference_blur(&img, radius);
            let mut worst = 0.0f64;
            for (g, wv) in got.iter().zip(&want) {
                for c in 0..3 {
                    worst = worst.max((g[c] as f64 - wv[c]).abs());
                }
            }
            assert!(worst < 2e-4, "radius {radius}: worst blur diff {worst}");
        }
    }

    #[test]
    fn passthrough_at_amount_zero_and_tiny_radius() {
        let img = noisy(31, 17);
        let out = render(
            Settings {
                amount: 0.0,
                radius: 8.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
        let out = render(
            Settings {
                amount: 4.0,
                radius: 0.05,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
        // Radius just above the passthrough line, with widths
        // still all 1 (radius 1 -> [1, 1, 1]): blur is the
        // identity, so the output is still the input.
        let out = render(
            Settings {
                amount: 4.0,
                radius: 1.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn blur_of_constant_image_is_constant() {
        let img = image(53, 41, |_, _| [0.3, 0.55, 0.8, 0.7]);
        for radius in [2.0f32, 8.0, 50.0] {
            let blurred = gaussish_blur(&img, box_widths(radius), 2);
            for px in &blurred {
                for c in 0..3 {
                    assert!(
                        (px[c] - img.pixels[0][c]).abs() < 1e-5,
                        "radius {radius}: {px:?}"
                    );
                }
            }
            // And so sharpening a constant image changes nothing.
            let out = render(
                Settings {
                    amount: 4.0,
                    radius,
                    ..Settings::default()
                },
                &img,
            );
            for (o, i) in out.pixels.iter().zip(&img.pixels) {
                for c in 0..4 {
                    assert!(
                        (o[c] - i[c]).abs() < 1e-5,
                        "radius {radius}: {o:?} vs {i:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn impulse_spreads_gaussian_and_sharpening_overshoots() {
        let (w, h) = (65, 65);
        let img = image(w, h, |x, y| {
            if x == 32 && y == 32 {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let blurred = gaussish_blur(&img, box_widths(4.0), 1);
        let at = |x: usize, y: usize| blurred[y * w + x][0];
        // The impulse spreads: centre diluted, neighbours lit,
        // roughly radially symmetric, total energy preserved
        // (the impulse is far from every edge).
        assert!(
            at(32, 32) > 0.0 && at(32, 32) < 0.2,
            "centre {}",
            at(32, 32)
        );
        assert!(at(34, 32) > 0.01, "near {}", at(34, 32));
        assert!(at(32, 34) > 0.01);
        assert!((at(34, 32) - at(32, 34)).abs() < 0.01);
        assert!(at(40, 32) < at(34, 32));
        let total: f32 = blurred.iter().map(|p| p[0]).sum();
        assert!((total - 1.0).abs() < 1e-3, "energy {total}");
        // Sharpening overshoots on both sides of the edge.
        let out = render(
            Settings {
                amount: 1.0,
                radius: 4.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(
            out.pixels[32 * w + 32][0] > 1.0,
            "halo up: {:?}",
            out.pixels[32 * w + 32]
        );
        assert!(
            out.pixels[32 * w + 34][0] < 0.0,
            "halo down: {:?}",
            out.pixels[32 * w + 34]
        );
        assert_eq!(out.pixels[0][3], 1.0, "alpha passes through");
    }

    #[test]
    fn threshold_gate_leaves_low_contrast_pixels_untouched() {
        // A gentle 0.5 / 0.52 checkerboard-ish step: deltas after
        // blurring are ~0.01, far below a 25-level gate.
        let img = image(40, 40, |x, _| {
            let v = if x % 2 == 0 { 0.5 } else { 0.52 };
            [v, v, v, 1.0]
        });
        let gated = render(
            Settings {
                amount: 4.0,
                radius: 2.0,
                threshold: 25.0 / 255.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(gated, img, "gate must leave every pixel untouched");
        let ungated = render(
            Settings {
                amount: 4.0,
                radius: 2.0,
                threshold: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_ne!(ungated, img, "without the gate the step sharpens");

        // The luma gate tests |delta Y|, the per-channel gate
        // tests each |delta|: a pure red edge has delta R ~ 0.5
        // but delta Y ~ 0.1, so a 0.2 gate blocks luma mode only.
        let edge = image(40, 20, |x, _| {
            if x < 20 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let boundary = 10 * 40 + 20; // first black pixel past the edge, row 10
        let luma = render(
            Settings {
                amount: 1.0,
                radius: 2.0,
                threshold: 0.2,
                luma_only: true,
            },
            &edge,
        );
        assert_eq!(
            luma.pixels[boundary],
            [0.0, 0.0, 0.0, 1.0],
            "luma gate blocks"
        );
        let per_channel = render(
            Settings {
                amount: 1.0,
                radius: 2.0,
                threshold: 0.2,
                luma_only: false,
            },
            &edge,
        );
        assert!(
            per_channel.pixels[boundary][0] < 0.0,
            "per-channel gate lets the R delta through: {:?}",
            per_channel.pixels[boundary]
        );
    }

    #[test]
    fn worker_invariance() {
        // Radius 50 on a small frame: box widths exceed the frame.
        // A tall frame crosses RESTART rows inside chunks.
        for (w, h, radius) in [(97usize, 61usize, 12.0f32), (64, 600, 8.0), (97, 61, 50.0)] {
            let img = noisy(w, h);
            let s = Settings {
                amount: 2.5,
                radius,
                threshold: 0.01,
                luma_only: false,
            };
            let one = render_with_workers(s, &img, 1);
            let many = render_with_workers(s, &img, 8);
            assert_eq!(one, many, "{w}x{h} radius {radius}");
        }
    }

    #[test]
    fn region_crop_equals_full_render_crop() {
        let img = noisy(120, 90);
        for radius in [0.5f32, 2.0, 8.0, 25.0, 50.0] {
            let s = Settings {
                amount: 2.0,
                radius,
                ..Settings::default()
            };
            let full = render(s, &img);
            for region in [
                Region {
                    x: 30,
                    y: 20,
                    width: 50,
                    height: 40,
                }, // interior
                Region {
                    x: 0,
                    y: 0,
                    width: 40,
                    height: 30,
                }, // corner
                Region {
                    x: 100,
                    y: 70,
                    width: 20,
                    height: 20,
                }, // far corner
            ] {
                let cropped = render_region(s, &img, region);
                assert_eq!(
                    cropped,
                    full.crop(region),
                    "radius {radius} region {region:?}"
                );
            }
        }
    }

    #[test]
    fn nonfinite_inputs_stay_finite() {
        let img = image(8, 4, |x, _| match x {
            0 => [f32::NAN, 0.5, 0.5, 1.0],
            1 => [f32::INFINITY, 0.0, 0.0, 1.0],
            2 => [2.0, -1.0, 0.5, f32::NAN],
            _ => [0.1, 0.2, 0.3, 0.5],
        });
        for luma_only in [true, false] {
            let out = render(
                Settings {
                    amount: 4.0,
                    radius: 8.0,
                    luma_only,
                    ..Settings::default()
                },
                &img,
            );
            for p in &out.pixels {
                assert!(p.iter().all(|v| v.is_finite()), "luma {luma_only}: {p:?}");
            }
            assert_eq!(out.pixels[2][3], 0.0, "NaN alpha is 0");
            assert_eq!(out.pixels[3][3], 0.5, "alpha passes through");
        }
    }

    #[test]
    fn alpha_passes_through_unchanged() {
        let img = image(30, 20, |x, y| {
            [
                ((x * 7 + y * 3) % 13) as f32 / 12.0,
                x as f32 / 29.0,
                y as f32 / 19.0,
                ((x + y) % 5) as f32 * 0.25,
            ]
        });
        let out = render(
            Settings {
                amount: 4.0,
                radius: 25.0,
                ..Settings::default()
            },
            &img,
        );
        for (o, i) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(o[3], i[3]);
        }
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            amount: 7.0,
            radius: f32::NAN,
            threshold: -1.0,
            luma_only: false,
        }
        .sanitized();
        assert_eq!(s.amount, MAX_AMOUNT);
        assert_eq!(s.radius, 2.0);
        assert_eq!(s.threshold, MIN_THRESHOLD);
        assert!(!s.luma_only);
        assert_eq!(margin(&Settings::default()), (1, 1));
        assert_eq!(
            margin(&Settings {
                radius: 50.0,
                ..Settings::default()
            }),
            (73, 73)
        );
    }
}
