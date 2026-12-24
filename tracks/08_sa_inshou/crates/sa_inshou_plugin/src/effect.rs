//! Sa_inshou: broken colour. The picture is repainted with short, separate
//! brush strokes whose colours are NOT mixed on the canvas: each stroke takes
//! the local colour and pushes it one way or the other (a pair of strokes gets
//! c + d and c - d), so the colours only mix in the viewer's eye. Host
//! independent (straight, normalized RGBA).
//!
//! How a frame is painted (all positions in full-resolution layer pixels):
//!
//! 1. **Underpainting**: the input box-blurred (radius ~ half a stroke). It
//!    only shows in gaps between strokes.
//! 2. **Base strokes**: a grid of cells of `0.62 x size`, anchored to the
//!    layer's (0, 0). Every cell holds one complementary *pair* of strokes at
//!    hashed positions inside the cell; `Density` is the share of cells kept.
//! 3. **Detail strokes**: a grid twice as fine with strokes half the size, only
//!    where the image has structure (the local gradient energy; `Detail`
//!    lowers the threshold). Painted over the base strokes.
//!
//! Within a layer the strokes are stacked in the order of a hash of
//! (seed, layer, cell, stroke), a total order, so every pixel sees the same
//! sequence of strokes whatever the tile, region or thread count.
//!
//! Direction: the structure tensor (gradient outer products averaged around
//! the stroke) gives the edge tangent and its coherence; the tangent and the
//! fixed `Angle` are blended by `Follow Edges x coherence` (in the double-angle
//! space, so opposite directions are the same), then jittered.
//!
//! Colour source: the colour under the stroke's centre, blended by
//! `flatten` with a Kuwahara colour of its surroundings (four quadrants,
//! weighted towards the most uniform), so strokes take the colour of the flat
//! area they sit in. `texture` adds bristle streaks, a wobbly edge and a taper.
//!
//! Colour: in the plane perpendicular to grey (so the mean lightness stays),
//! d is the stroke colour's own chroma direction turned by a hashed angle, plus
//! a lightness part along grey. The pair gets c + t d and c - t d, where
//! t <= 1 is the largest factor that keeps both inside the value range: the
//! pair's mean is exactly c. The chroma change fades out in the shadows.
//!
//! Determinism: the stroke set is a pure function of (settings, seed, cell
//! index) and of input pixels near each stroke; float work is done in layer
//! coordinates (integers are only added at the end), only +, -, *, /, sqrt,
//! floor (and ae_detmath's sin/cos polynomial) are used, and each pixel's strokes
//! are applied in the sorted order. Results are bit-identical across thread
//! counts, tiles and the preview / .aex.
//!
//! Downsampling: the grid, sizes and hashes live in full-resolution
//! coordinates; a 1/2 render paints the same strokes at half the size.
//!
//! Alpha contract: colours are sampled premultiplied; a stroke carries the
//! sampled alpha and replaces what is under it (`out += k (paint - out)`), so
//! a flat colour stays exactly that colour. Divided once at the end.

// Channel loops index several arrays at once.
// `!(x > y)` is deliberate (NaN goes to the safe branch).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use ae_detmath::{mix64, sin_cos, to_radians, unit, Lattice1};
use ae_kuwahara::kuwahara::blend;
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
pub use ae_plugin_kit::geometry::{Downsample, Region};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{for_each_row_chunk, par_map, workers_for};
use ae_plugin_kit::pixels::Rgba;

pub const MIN_SIZE: f32 = 2.0;
pub const MAX_SIZE: f32 = 200.0;
pub const DEFAULT_SIZE: f32 = 10.0;
pub const MIN_LENGTH: f32 = 1.0;
pub const MAX_LENGTH: f32 = 6.0;
pub const DEFAULT_LENGTH: f32 = 2.5;
pub const DEFAULT_DENSITY: f32 = 100.0;
pub const DEFAULT_DETAIL: f32 = 50.0;
pub const DEFAULT_FOLLOW: f32 = 80.0;
pub const DEFAULT_ANGLE: f32 = 30.0;
pub const MAX_JITTER: f32 = 90.0;
pub const DEFAULT_JITTER: f32 = 15.0;
pub const DEFAULT_SPLIT: f32 = 35.0;
pub const DEFAULT_LIGHTNESS: f32 = 10.0;
pub const DEFAULT_FLATTEN: f32 = 80.0;
pub const DEFAULT_TEXTURE: f32 = 50.0;
pub const DEFAULT_SEED: i32 = 1;
pub const MAX_SEED: i32 = 100_000;
pub const MAX_HOLD: i32 = 1000;

/// Parameter names shown in AE (UTF-8, at most 31 bytes each). The preview's
/// `--set` and aexlo use the same names.
pub mod names {
    pub const SIZE: &str = "筆の大きさ";
    pub const LENGTH: &str = "筆の長さ";
    pub const DENSITY: &str = "密度";
    pub const DETAIL: &str = "細部";
    pub const FOLLOW: &str = "輪郭に沿う";
    pub const ANGLE: &str = "角度";
    pub const JITTER: &str = "角度のばらつき";
    pub const SPLIT: &str = "色の分割";
    pub const LIGHTNESS: &str = "明るさのばらつき";
    pub const SEED: &str = "シード";
    pub const ANIMATE: &str = "時間でシードを変える";
    pub const HOLD: &str = "保持フレーム数";
    pub const MIX: &str = "ミックス";
    pub const FLATTEN: &str = "色の平坦化";
    pub const TEXTURE: &str = "筆の質感";
    #[allow(dead_code)] // used by the tests
    pub const ALL: [&str; 15] = [
        SIZE, LENGTH, DENSITY, DETAIL, FOLLOW, ANGLE, JITTER, SPLIT, LIGHTNESS, SEED, ANIMATE,
        HOLD, MIX, FLATTEN, TEXTURE,
    ];
}

/// Base cell size / stroke size. Strokes are `size` wide and `length x size`
/// long, so neighbouring strokes overlap and cover the canvas.
pub const CELL_PER_SIZE: f64 = 0.62;
/// Strokes per cell (one complementary pair).
pub const STROKES_PER_CELL: usize = 2;
/// Detail strokes are this much smaller, on a grid this much finer.
const DETAIL_SCALE: f64 = 0.5;
/// Per-stroke size variation: x (1 - v .. 1 + v).
const SIZE_VARIATION: f64 = 0.2;
/// Largest outward wobble of a stroke's edge, as a share of its radius.
const EDGE_WOBBLE: f64 = 0.15;

/// The settings, percentages as fractions (0..1), angles in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Stroke width in full-resolution pixels.
    pub size: f32,
    /// Stroke length as a multiple of the width.
    pub length: f32,
    /// Share of base cells that get their pair of strokes.
    pub density: f32,
    /// How readily detail strokes appear (0 = never).
    pub detail: f32,
    /// How much strokes follow edges instead of `angle`.
    pub follow: f32,
    /// Fixed direction in degrees like AE's angle dial: 0 = vertical,
    /// 90 = horizontal, clockwise.
    pub angle: f32,
    /// Random turn of each stroke, +- degrees.
    pub jitter: f32,
    /// Strength of the colour split.
    pub split: f32,
    /// Strength of the lightness split.
    pub lightness: f32,
    pub seed: i32,
    /// A new seed every `hold` frames.
    pub animate: bool,
    pub hold: i32,
    pub mix: f32,
    /// How much a stroke takes the flattened (Kuwahara) colour of its
    /// surroundings instead of the colour right under it.
    pub flatten: f32,
    /// Strength of the paint texture (bristle streaks, ragged edges, taper).
    pub texture: f32,
    /// Current frame (time / frame duration); used only with `animate`.
    pub frame: i64,
    pub downsample: Downsample,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            size: DEFAULT_SIZE,
            length: DEFAULT_LENGTH,
            density: DEFAULT_DENSITY / 100.0,
            detail: DEFAULT_DETAIL / 100.0,
            follow: DEFAULT_FOLLOW / 100.0,
            angle: DEFAULT_ANGLE,
            jitter: DEFAULT_JITTER,
            split: DEFAULT_SPLIT / 100.0,
            lightness: DEFAULT_LIGHTNESS / 100.0,
            seed: DEFAULT_SEED,
            animate: false,
            hold: 1,
            mix: 1.0,
            flatten: DEFAULT_FLATTEN / 100.0,
            texture: DEFAULT_TEXTURE / 100.0,
            frame: 0,
            downsample: Downsample::default(),
        }
    }
}

/// Settings checked and turned into what the painter uses (f64, radians,
/// derived sizes). Everything here depends only on the settings.
#[derive(Clone, Copy, Debug)]
struct Plan {
    sx: f64,
    sy: f64,
    /// 1 rendered pixel in full-resolution pixels (for anti-aliasing).
    aa: f64,
    size: f64,
    length: f64,
    density: f64,
    detail: f64,
    follow: f64,
    /// Fixed direction as a double-angle unit vector (image axes, y down).
    fixed2: (f64, f64),
    jitter: f64,
    split: f64,
    lightness: f64,
    seed: u64,
    mix: f32,
    flatten: f64,
    texture: f64,
}

impl Plan {
    fn new(s: &Settings) -> Self {
        let ds = s.downsample.sanitized();
        let pct = |v: f32, d: f32| sanitize(v, 0.0, 1.0, d / 100.0) as f64;
        let angle = sanitize(s.angle, -1.0e6, 1.0e6, DEFAULT_ANGLE) as f64;
        // AE's dial (0 = up, clockwise) points along (sin a, -cos a) in image
        // axes (y down), whose angle is a - 90 degrees; doubled: 2a - 180.
        let (sin2, cos2) = sin_cos(2.0 * to_radians(angle));
        let (sin2, cos2) = (-sin2, -cos2);
        let hold = s.hold.clamp(1, MAX_HOLD) as i64;
        let seed = s.seed.clamp(-MAX_SEED, MAX_SEED) as i64 as u64;
        let seed = if s.animate {
            mix64(seed ^ mix64(s.frame.div_euclid(hold) as u64 ^ 0x5eed_7135_a11c_e5ed))
        } else {
            mix64(seed)
        };
        Self {
            sx: ds.x,
            sy: ds.y,
            aa: 1.0 / ds.x.min(ds.y),
            size: sanitize(s.size, MIN_SIZE, MAX_SIZE, DEFAULT_SIZE) as f64,
            length: sanitize(s.length, MIN_LENGTH, MAX_LENGTH, DEFAULT_LENGTH) as f64,
            density: pct(s.density, DEFAULT_DENSITY),
            detail: pct(s.detail, DEFAULT_DETAIL),
            follow: pct(s.follow, DEFAULT_FOLLOW),
            fixed2: (cos2, sin2),
            jitter: to_radians(sanitize(s.jitter, 0.0, MAX_JITTER, DEFAULT_JITTER) as f64),
            split: pct(s.split, DEFAULT_SPLIT),
            lightness: pct(s.lightness, DEFAULT_LIGHTNESS),
            seed,
            mix: sanitize(s.mix, 0.0, 1.0, 1.0),
            flatten: pct(s.flatten, DEFAULT_FLATTEN),
            texture: pct(s.texture, DEFAULT_TEXTURE),
        }
    }

    fn layers(&self) -> usize {
        if self.detail > 0.0 {
            2
        } else {
            1
        }
    }

    /// Stroke width of a layer (full-resolution pixels).
    fn width(&self, layer: usize) -> f64 {
        if layer == 0 {
            self.size
        } else {
            self.size * DETAIL_SCALE
        }
    }

    fn cell(&self, layer: usize) -> f64 {
        self.width(layer) * CELL_PER_SIZE
    }

    /// Furthest a stroke reaches from its centre (full-resolution pixels).
    fn reach(&self) -> f64 {
        let w = self.size * (1.0 + SIZE_VARIATION);
        0.5 * w * self.length + 0.5 * w * EDGE_WOBBLE + self.aa
    }

    /// Structure tensor window radius of a layer.
    fn tensor_radius(&self, layer: usize) -> f64 {
        (0.75 * self.width(layer)).max(1.5)
    }

    /// Colour sampling window radius of a layer (the Kuwahara quadrants'
    /// size).
    fn color_radius(&self, layer: usize) -> f64 {
        (0.9 * self.width(layer)).max(1.0)
    }

    /// Radius of the surround window of the attention estimate.
    fn attention_radius(&self) -> f64 {
        ATTN_SURROUND[1]
    }
}

/// Input margin (rendered pixels, x and y) a partial render needs so that
/// every stroke touching the output, and every pixel those strokes sample,
/// is inside the input.
pub fn margin(settings: &Settings) -> (i32, i32) {
    let p = Plan::new(settings);
    // Stroke reach + the sampling windows around the stroke's centre +
    // gradient neighbours, and the attention windows around a cell, rounded up.
    let f = (p.reach() + p.tensor_radius(0).max(p.color_radius(0)))
        .max(p.reach() + p.cell(0) + p.attention_radius())
        + 2.0;
    let m = |s: f64| ((f * s).ceil() as i64 + 2) as i32;
    (m(p.sx), m(p.sy))
}

// ---------------------------------------------------------------- hashing
// mix64, unit, sin_cos and the grain noise (Lattice1) are in ae_detmath.

/// Hash of a cell of a layer.
#[inline]
fn cell_hash(seed: u64, layer: usize, i: i64, j: i64) -> u64 {
    mix64(seed ^ mix64((layer as u64) << 56 ^ mix64(i as u64 ^ mix64(j as u64))))
}

// ------------------------------------------------------------- strokes

/// One brush stroke (positions in full-resolution layer pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stroke {
    /// Stacking key: layer, then a hash; the cell and index break ties.
    pub layer: u8,
    pub order: u32,
    pub cell: (i64, i64),
    pub index: u8,
    pub cx: f64,
    pub cy: f64,
    /// Unit direction along the stroke (image axes, y down).
    pub dir: (f64, f64),
    /// Half the length of the straight part, and the radius of the round ends.
    pub half: f64,
    pub radius: f64,
    /// Premultiplied paint colour.
    pub paint: Rgba,
    /// Premultiplied colour sampled for the stroke (before the split): where
    /// the picture under the stroke is far from it, the stroke stops.
    pub sampled: Rgba,
    /// Texture seed (bristle streaks and edge wobble).
    pub grain: u64,
}

impl Stroke {
    fn key(&self) -> (u8, u32, i64, i64, u8) {
        (self.layer, self.order, self.cell.1, self.cell.0, self.index)
    }
}

/// The input as the painter sees it: premultiplied pixels, luma gradients,
/// and where the buffer sits in layer coordinates (rendered pixels).
/// Fixed-point unit of the summed-area table.
const SAT_ONE: f64 = 65536.0;
/// Fixed-point units of the gradient products (gradients clamped to
/// +-`GRAD_CLAMP` per rendered pixel) and of the squared luma.
const SAT_SQ: f64 = 4_294_967_296.0;
const GRAD_CLAMP: f32 = 2.0;
const SAT_L2: f64 = 16_777_216.0;

struct Canvas<'a> {
    w: usize,
    h: usize,
    ox: i64,
    oy: i64,
    pre: &'a [Rgba],
    /// Second table of the structure tensor's gradient products
    /// (gx gx, gx gy, gy gy, at `SAT_SQ`) and the squared luma (at
    /// `SAT_L2`), for the stroke direction and the Kuwahara colour.
    sat2: Vec<[i64; 4]>,
    /// Summed-area table ((w + 1) x (h + 1)) of the premultiplied colour and
    /// the gradient magnitude, in fixed point: integer sums are exact, so a
    /// window's sum does not depend on where the buffer starts.
    sat: Vec<[i64; 5]>,
}

impl<'a> Canvas<'a> {
    fn new(w: usize, h: usize, origin: (i32, i32), pre: &'a [Rgba], workers: usize) -> Self {
        let mut luma = vec![0.0f32; w * h];
        for_each_row_chunk(&mut luma, w.max(1), workers, |y0, chunk| {
            let src = &pre[y0 * w..y0 * w + chunk.len()];
            for (l, p) in chunk.iter_mut().zip(src) {
                *l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            }
        });
        let mut g = vec![(0.0f32, 0.0f32); w * h];
        for_each_row_chunk(&mut g, w.max(1), workers, |y0, chunk| {
            for (r, row) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + r;
                let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
                for x in 0..w {
                    let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
                    let gx = (luma[y * w + xr] - luma[y * w + xl]) * 0.5;
                    let gy = (luma[yd * w + x] - luma[yu * w + x]) * 0.5;
                    row[x] = (gx, gy);
                }
            }
        });
        let sat = build_sat(w, h, workers, |i| {
            let q = pre[i];
            let (gx, gy) = g[i];
            [
                fix(q[0]),
                fix(q[1]),
                fix(q[2]),
                fix((gx * gx + gy * gy).sqrt()),
                fix(q[3]),
            ]
        });
        let fix_at = |v: f64, unit: f64| -> i64 {
            if v.is_finite() {
                (v * unit).round() as i64
            } else {
                0
            }
        };
        let sat2 = build_sat(w, h, workers, |i| {
            let (gx, gy) = g[i];
            let gx = if gx.is_finite() {
                gx.clamp(-GRAD_CLAMP, GRAD_CLAMP)
            } else {
                0.0
            } as f64;
            let gy = if gy.is_finite() {
                gy.clamp(-GRAD_CLAMP, GRAD_CLAMP)
            } else {
                0.0
            } as f64;
            let l = if luma[i].is_finite() {
                luma[i].clamp(-64.0, 64.0)
            } else {
                0.0
            } as f64;
            [
                fix_at(gx * gx, SAT_SQ),
                fix_at(gx * gy, SAT_SQ),
                fix_at(gy * gy, SAT_SQ),
                fix_at(l * l, SAT_L2),
            ]
        });
        Self {
            w,
            h,
            ox: origin.0 as i64,
            oy: origin.1 as i64,
            pre,
            sat,
            sat2,
        }
    }

    /// Mean of the summed features over the layer pixels within (rx, ry) of
    /// (lx, ly), cut to the buffer (only at the layer's real edges).
    fn box_mean(&self, lx: i64, ly: i64, rx: i64, ry: i64) -> [f64; 5] {
        let x0 = (lx - rx - self.ox).clamp(0, self.w as i64) as usize;
        let x1 = (lx + rx + 1 - self.ox).clamp(0, self.w as i64) as usize;
        let y0 = (ly - ry - self.oy).clamp(0, self.h as i64) as usize;
        let y1 = (ly + ry + 1 - self.oy).clamp(0, self.h as i64) as usize;
        let n = ((x1 - x0) * (y1 - y0)) as f64;
        if n == 0.0 {
            return [0.0; 5];
        }
        let t = rect_sum(&self.sat, self.w + 1, (x0, x1), (y0, y1));
        std::array::from_fn(|k| t[k] as f64 / (SAT_ONE * n))
    }

    /// The layer pixel (lx, ly) moved into the buffer (which only happens at
    /// the layer's real edges).
    fn clamp_px(&self, lx: i64, ly: i64) -> (i64, i64) {
        (
            lx.clamp(self.ox, self.ox + self.w as i64 - 1),
            ly.clamp(self.oy, self.oy + self.h as i64 - 1),
        )
    }

    /// Sums of both tables over the layer pixels `[x0, x1] x [y0, y1]`
    /// (inclusive) cut to the buffer, and their pixel count.
    fn rect(&self, (x0, x1): (i64, i64), (y0, y1): (i64, i64)) -> ([i64; 5], [i64; 4], f64) {
        let cx = |v: i64| (v - self.ox).clamp(0, self.w as i64) as usize;
        let cy = |v: i64| (v - self.oy).clamp(0, self.h as i64) as usize;
        let (a0, a1, b0, b1) = (cx(x0), cx(x1 + 1), cy(y0), cy(y1 + 1));
        let n = ((a1 - a0) * (b1 - b0)) as f64;
        (
            rect_sum(&self.sat, self.w + 1, (a0, a1), (b0, b1)),
            rect_sum(&self.sat2, self.w + 1, (a0, a1), (b0, b1)),
            n,
        )
    }

    /// Buffer index of the layer pixel `(lx, ly)` (rendered pixels), clamped
    /// to the buffer (which only happens at the layer's real edges).
    #[inline]
    fn index(&self, lx: i64, ly: i64) -> usize {
        let x = (lx - self.ox).clamp(0, self.w as i64 - 1) as usize;
        let y = (ly - self.oy).clamp(0, self.h as i64 - 1) as usize;
        y * self.w + x
    }
}

/// A value in the first table's fixed point.
#[inline]
fn fix(v: f32) -> i64 {
    if v.is_finite() {
        (v.clamp(-64.0, 64.0) as f64 * SAT_ONE).round() as i64
    } else {
        0
    }
}

/// Sum of a summed-area table (row length `stride`) over the buffer pixels
/// `[x0, x1) x [y0, y1)`. Wrapping arithmetic: the window's sum is exact
/// even if the table's running totals overflow.
#[inline]
fn rect_sum<const N: usize>(
    sat: &[[i64; N]],
    stride: usize,
    (x0, x1): (usize, usize),
    (y0, y1): (usize, usize),
) -> [i64; N] {
    let s = |x: usize, y: usize| sat[y * stride + x];
    let (a, b, c, d) = (s(x1, y1), s(x0, y1), s(x1, y0), s(x0, y0));
    std::array::from_fn(|k| {
        a[k].wrapping_sub(b[k])
            .wrapping_sub(c[k])
            .wrapping_add(d[k])
    })
}

/// Summed-area table ((w + 1) x (h + 1)) of `f(pixel index)` over a w x h
/// buffer, built by up to `workers` threads: row prefix sums and column sums
/// within bands of rows, then each band's carry from the bands above. The
/// sums are integers, so the table is the same for every split.
fn build_sat<const N: usize>(
    w: usize,
    h: usize,
    workers: usize,
    f: impl Fn(usize) -> [i64; N] + Sync,
) -> Vec<[i64; N]> {
    let stride = w + 1;
    let mut sat = vec![[0i64; N]; stride * (h + 1)];
    if w == 0 || h == 0 {
        return sat;
    }
    let bands = workers.clamp(1, h);
    let per = h.div_ceil(bands);
    let body = &mut sat[stride..];
    let f = &f;
    ae_plugin_kit::scoped::scope(|scope| {
        for (b, band) in body.chunks_mut(per * stride).enumerate() {
            scope.spawn(move || {
                for r in 0..band.len() / stride {
                    let y = b * per + r;
                    let (above, cur) = band.split_at_mut(r * stride);
                    let row = &mut cur[..stride];
                    let mut acc = [0i64; N];
                    for x in 0..w {
                        let v = f(y * w + x);
                        for k in 0..N {
                            acc[k] = acc[k].wrapping_add(v[k]);
                        }
                        row[x + 1] = acc;
                    }
                    if r > 0 {
                        let up = &above[(r - 1) * stride..];
                        for x in 1..stride {
                            for k in 0..N {
                                row[x][k] = row[x][k].wrapping_add(up[x][k]);
                            }
                        }
                    }
                }
            });
        }
    });
    // Carry of each band: the sum of the last rows of the bands above.
    let nb = h.div_ceil(per);
    let mut carry = vec![vec![[0i64; N]; stride]; nb];
    for b in 1..nb {
        let last = (b * per).min(h); // last row of band b - 1 (1-based)
        let (prev, cur) = carry.split_at_mut(b);
        for x in 0..stride {
            for k in 0..N {
                cur[0][x][k] = prev[b - 1][x][k].wrapping_add(sat[last * stride + x][k]);
            }
        }
    }
    let body = &mut sat[stride..];
    let carry = &carry;
    ae_plugin_kit::scoped::scope(|scope| {
        for (b, band) in body.chunks_mut(per * stride).enumerate().skip(1) {
            scope.spawn(move || {
                for row in band.chunks_mut(stride) {
                    for x in 1..stride {
                        for k in 0..N {
                            row[x][k] = row[x][k].wrapping_add(carry[b][x][k]);
                        }
                    }
                }
            });
        }
    });
    sat
}

/// Rendered layer pixel containing the full-resolution point `(fx, fy)`.
#[inline]
fn pixel_of(p: &Plan, fx: f64, fy: f64) -> (i64, i64) {
    ((fx * p.sx).floor() as i64, (fy * p.sy).floor() as i64)
}

/// Window half-size (rendered pixels) for a full-resolution radius.
fn window(radius: f64, s: f64) -> i64 {
    (radius * s).ceil().max(0.0) as i64
}

/// Structure tensor around a point: the mean (Jxx, Jxy, Jyy) over the
/// window, in full-resolution gradient units.
fn tensor(c: &Canvas, p: &Plan, layer: usize, fx: f64, fy: f64) -> (f64, f64, f64) {
    let (px, py) = pixel_of(p, fx, fy);
    let (px, py) = c.clamp_px(px, py);
    let rt = p.tensor_radius(layer);
    let (rx, ry) = (window(rt, p.sx), window(rt, p.sy));
    let (_, t, n) = c.rect((px - rx, px + rx), (py - ry, py + ry));
    let m = |v: i64| v as f64 / (SAT_SQ * n);
    (
        m(t[0]) * p.sx * p.sx,
        m(t[1]) * p.sx * p.sy,
        m(t[2]) * p.sy * p.sy,
    )
}

/// Colour of a stroke: the premultiplied colour under its centre, blended
/// by `flatten` with a Kuwahara colour of its surroundings (the four
/// quadrants around the centre, weighted towards the most uniform one), so
/// strokes take the colour of the flat area they sit in and thin lines melt.
fn sample_color(c: &Canvas, p: &Plan, layer: usize, fx: f64, fy: f64) -> Rgba {
    let (px, py) = pixel_of(p, fx, fy);
    let centre = c.pre[c.index(px, py)];
    if p.flatten == 0.0 {
        return centre;
    }
    let (px, py) = c.clamp_px(px, py);
    let rc = p.color_radius(layer);
    let (rx, ry) = (window(rc, p.sx), window(rc, p.sy));
    // Quadrant q: x on the left (q & 1 == 0) or right, y above (q < 2) or
    // below; the centre row and column count for both sides.
    let mut means = [[0.0f64; 4]; 4];
    let mut vars = [0.0f64; 4];
    for k in 0..4 {
        let xs = if k & 1 == 0 {
            (px - rx, px)
        } else {
            (px, px + rx)
        };
        let ys = if k < 2 { (py - ry, py) } else { (py, py + ry) };
        let (t, t2, n) = c.rect(xs, ys);
        // The mean as the centre plus the integer difference of the sums
        // from n centres: a flat area gives exactly the centre colour.
        let ni = n as i64;
        let sums = [t[0], t[1], t[2], t[4]];
        let m: [f64; 4] = std::array::from_fn(|ch| {
            let d = sums[ch].wrapping_sub(ni.wrapping_mul(fix(centre[ch])));
            centre[ch] as f64 + d as f64 / (SAT_ONE * n)
        });
        let l = 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2];
        let v = (t2[3] as f64 / (SAT_L2 * n) - l * l).max(0.0);
        means[k] = m;
        vars[k] = if v.is_finite() { v } else { 0.0 };
    }
    let flat = blend(&means, &vars, 4);
    let f = p.flatten;
    std::array::from_fn(|ch| (centre[ch] as f64 + f * (flat[ch] - centre[ch] as f64)) as f32)
}

/// Gradient energy below which a region counts as flat (value units per
/// full-resolution pixel).
const FLAT_ENERGY: f64 = 0.004;

/// Stroke direction from the tensor, the fixed angle and the jitter.
fn direction(p: &Plan, t: (f64, f64, f64), jitter: f64) -> (f64, f64) {
    let (xx, xy, yy) = t;
    let a = xx - yy;
    let b = 2.0 * xy;
    let r = (a * a + b * b).sqrt();
    let tr = xx + yy;
    // Coherence in 0..1, faded out where the image is flat (noise).
    let e2 = FLAT_ENERGY * FLAT_ENERGY;
    let coh = if tr > 0.0 {
        r / tr * (tr / (tr + e2))
    } else {
        0.0
    };
    let w = p.follow * coh;
    // The edge tangent is perpendicular to the gradient: its double angle is
    // the gradient's turned by 180 degrees.
    let (t2x, t2y) = if r > 0.0 {
        (-a / r, -b / r)
    } else {
        (0.0, 0.0)
    };
    let mut vx = w * t2x + (1.0 - w) * p.fixed2.0;
    let mut vy = w * t2y + (1.0 - w) * p.fixed2.1;
    let n = (vx * vx + vy * vy).sqrt();
    if !(n > 1e-9) {
        vx = p.fixed2.0;
        vy = p.fixed2.1;
    } else {
        vx /= n;
        vy /= n;
    }
    // Half angle.
    let cx = ((1.0 + vx) * 0.5).max(0.0).sqrt();
    let sy = ((1.0 - vx) * 0.5).max(0.0).sqrt();
    let sy = if vy < 0.0 { -sy } else { sy };
    let (sj, cj) = sin_cos(jitter);
    (cx * cj - sy * sj, cx * sj + sy * cj)
}

/// Orthonormal basis of the plane perpendicular to grey.
const U1: [f32; 3] = [0.816_496_6, -0.408_248_3, -0.408_248_3];
const U2: [f32; 3] = [0.0, 0.707_106_77, -0.707_106_77];

/// The split vector d (straight RGB) for a colour, from the pair's random
/// numbers: the colour's chroma direction turned by `turn` (radians), scaled
/// by `split` and the local `amount` (capped at `HUE_KEEP` of the chroma),
/// plus `light` along grey.
fn split_vector(p: &Plan, s: [f32; 3], turn: f64, light: f64, amount: f64) -> [f64; 3] {
    let q1 = (s[0] * U1[0] + s[1] * U1[1] + s[2] * U1[2]) as f64;
    let q2 = (s[1] * U2[1] + s[2] * U2[2]) as f64;
    let rho = (q1 * q1 + q2 * q2).sqrt();
    let (c1, c2) = if rho > 1e-6 {
        (q1 / rho, q2 / rho)
    } else {
        (1.0, 0.0)
    };
    let (st, ct) = sin_cos(turn);
    let (d1, d2) = (c1 * ct - c2 * st, c1 * st + c2 * ct);
    // Grey and white get almost none (flecks on white paper look like dirt),
    // saturated colours more, up to a cap.
    // In the shadows the chroma change fades out (a coloured fleck in a dark
    // area stands out far more than in a light one).
    let m = ((s[0] + s[1] + s[2]) / 3.0) as f64;
    let mag = p.split
        * (GREY_SPLIT + rho).min(MAX_CHROMA_SPLIT)
        * shadow_fade(luma(s))
        * highlight_fade(luma(s))
        * amount;
    // Never more than a share of the colour's own chroma: then c - d keeps
    // the hue of c (a pale cyan does not swing to violet through grey), and
    // a pale colour gets a pale split.
    let mag = mag.min(HUE_KEEP * rho);
    let l = p.lightness * light * m.abs().max(0.08) * 0.6;
    let mut d = [0.0f64; 3];
    for k in 0..3 {
        d[k] = mag * (d1 * U1[k] as f64 + d2 * U2[k] as f64) + l;
    }
    d
}

/// Turn of the split away from the colour's own chroma direction (radians):
/// a neighbouring hue, not a far one.
const TURN_MIN: f64 = 0.12;
const TURN_MAX: f64 = 0.5;
/// Split of a grey (as a share of `split`), and the cap for saturated ones.
const GREY_SPLIT: f64 = 0.03;
const MAX_CHROMA_SPLIT: f64 = 0.6;
/// Largest chroma split as a share of the colour's own chroma.
const HUE_KEEP: f64 = 0.5;

/// BT.709 luma of a straight colour.
fn luma(s: [f32; 3]) -> f64 {
    (0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2]) as f64
}

/// Luma below which the colour split starts to fade out.
pub const SHADOW_START: f64 = 0.65;
/// Share of the colour split left at black.
pub const SHADOW_FLOOR: f64 = 0.04;

/// Scale of the colour split for a luma: 1 from `SHADOW_START` up, down to
/// `SHADOW_FLOOR` at black along a smoothstep.
pub fn shadow_fade(y: f64) -> f64 {
    let t = if y.is_finite() {
        (y / SHADOW_START).clamp(0.0, 1.0)
    } else {
        1.0
    };
    // Squared smoothstep: mid-dark tones (a facade in shade) already get
    // little colour change, not only the near-blacks.
    let sm = t * t * (3.0 - 2.0 * t);
    SHADOW_FLOOR + (1.0 - SHADOW_FLOOR) * sm * sm
}

/// Luma above which the colour split starts to fade out, and the share left
/// at white: a pale sky or a blown-out highlight gets no foreign hues.
pub const HIGHLIGHT_START: f64 = 0.7;
pub const HIGHLIGHT_FLOOR: f64 = 0.12;

/// Scale of the colour split for a luma: 1 up to `HIGHLIGHT_START`, down to
/// `HIGHLIGHT_FLOOR` at white (and above) along a smoothstep.
pub fn highlight_fade(y: f64) -> f64 {
    let t = if y.is_finite() {
        ((y - HIGHLIGHT_START) / (1.0 - HIGHLIGHT_START)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    1.0 - (1.0 - HIGHLIGHT_FLOOR) * (t * t * (3.0 - 2.0 * t))
}

/// Largest t in [0, 1] keeping both s + t d and s - t d inside [lo, hi].
fn symmetric_limit(s: [f32; 3], d: [f64; 3]) -> f64 {
    let hi = s.iter().fold(1.0f32, |m, &v| m.max(v)) as f64;
    let lo = s.iter().fold(0.0f32, |m, &v| m.min(v)) as f64;
    let mut t = 1.0f64;
    for k in 0..3 {
        let a = d[k].abs();
        if a > 0.0 {
            let v = s[k] as f64;
            t = t.min((hi - v) / a).min((v - lo) / a);
        }
    }
    t.max(0.0)
}

/// Paint of one stroke of a pair: its sampled colour plus or minus the split.
fn paint(p: &Plan, sampled: Rgba, sign: f64, turn: f64, light: f64, amount: f64) -> Rgba {
    let a = sampled[3];
    if !(a > TRANSPARENT_EPSILON) || (p.split == 0.0 && p.lightness == 0.0) {
        return sampled;
    }
    let s = [sampled[0] / a, sampled[1] / a, sampled[2] / a];
    let d = split_vector(p, s, turn, light, amount);
    let t = symmetric_limit(s, d) * sign;
    // The limit already keeps both inside [lo, hi]; clamping only removes
    // rounding residue (1e-17) so the paint never leaves the range.
    let hi = s.iter().fold(1.0f32, |m, &v| m.max(v)) as f64;
    let lo = s.iter().fold(0.0f32, |m, &v| m.min(v)) as f64;
    let mut out = [0.0f32; 4];
    for k in 0..3 {
        out[k] = ((s[k] as f64 + t * d[k]).clamp(lo, hi) * a as f64) as f32;
    }
    out[3] = a;
    out
}

/// Spatial scale of the split patches, in stroke widths.
const PATCH_SCALE: f64 = 9.0;
/// Largest drift of the stroke angle across the picture (radians, about
/// 40 degrees) and its spatial scale in stroke widths: wide flat areas such
/// as a sky get patches of differently angled strokes, not one hatching.
const DRIFT: f64 = 0.7;
const DRIFT_SCALE: f64 = 7.0;
/// Colour distance (premultiplied RGBA) between a pixel and a stroke's
/// sampled colour where the stroke starts to fade, and where it is gone: a
/// stroke paints only its own colour area (island), never across its
/// boundary, so the islands' shapes and the lines between them stay put.
const BOUND_LO: f64 = 0.06;
const BOUND_HI: f64 = 0.14;
/// Line keeping: half-size of the window (full-resolution pixels) a pixel is
/// compared with, and how much darker than it the pixel must be to start /
/// to fully count as a line.
const LINE_RADIUS: f64 = 2.5;
const LINE_LO: f64 = 0.05;
const LINE_HI: f64 = 0.16;
/// Share of the original line put back over the strokes.
const LINE_KEEP: f32 = 0.9;
/// Split left on strong lines (share of the value elsewhere).
const EDGE_FLOOR: f64 = 0.45;
/// Gradient magnitude (value per full-resolution pixel) at which the split
/// is halfway down to `EDGE_FLOOR`.
const EDGE_ENERGY: f64 = 0.03;
/// Attention windows (full-resolution pixels; fixed, so the brush size does
/// not move what draws the eye): centre, two surrounds, two detail boxes.
/// Two boxes averaged weigh the near part more (a tent rather than a box),
/// which keeps the halo around figures narrow.
const ATTN_CENTRE: f64 = 8.0;
const ATTN_SURROUND: [f64; 2] = [40.0, 100.0];
const ATTN_DETAIL: [f64; 2] = [6.0, 20.0];
/// Colour contrast (RGB distance of centre and surround means) and mean
/// gradient magnitude (per full-resolution pixel) that each count as one
/// unit of attention.
const ATTN_COLOUR: f64 = 0.10;
const ATTN_EDGES: f64 = 0.015;
/// Split multiplier where nothing draws the eye, and where it is strongest.
pub const ATTN_MIN: f64 = 0.06;
pub const ATTN_MAX: f64 = 1.7;

/// Smooth value noise in [0, 1] (bilinear over hashed lattice points with a
/// smoothstep), anchored to layer coordinates.
fn value_noise(seed: u64, x: f64, y: f64) -> f64 {
    if !(x.is_finite() && y.is_finite()) {
        return 0.5;
    }
    let (fx, fy) = (x.floor(), y.floor());
    let (i, j) = (fx as i64, fy as i64);
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (u, v) = (s(x - fx), s(y - fy));
    let n = |a: i64, b: i64| unit(cell_hash(seed, 7, a, b), 0);
    let top = n(i, j) + u * (n(i + 1, j) - n(i, j));
    let bot = n(i, j + 1) + u * (n(i + 1, j + 1) - n(i, j + 1));
    top + v * (bot - top)
}

/// How much a spot draws the eye, in [0, 1]: its colour against the
/// surround (centre-surround contrast) plus how much detail is around it.
/// Only pixels within `attention_radius` are read, so it stays local and a
/// partial render gets the same value.
fn attention(c: &Canvas, p: &Plan, x: f64, y: f64) -> f64 {
    let (px, py) = pixel_of(p, x, y);
    let mean = |r: f64| {
        let rx = (r * p.sx).round().max(1.0) as i64;
        let ry = (r * p.sy).round().max(1.0) as i64;
        c.box_mean(px, py, rx, ry)
    };
    // Straight colour of a window (premultiplied sums / alpha), so the edge
    // of a cut-out does not count as a colour change.
    let straight = |m: [f64; 5]| -> [f64; 3] {
        if m[4] > 1e-4 {
            [m[0] / m[4], m[1] / m[4], m[2] / m[4]]
        } else {
            [0.0; 3]
        }
    };
    let centre = straight(mean(ATTN_CENTRE));
    let (s0, s1) = (
        straight(mean(ATTN_SURROUND[0])),
        straight(mean(ATTN_SURROUND[1])),
    );
    let dc = (0..3)
        .map(|k| {
            let d = centre[k] - 0.5 * (s0[k] + s1[k]);
            d * d
        })
        .sum::<f64>()
        .sqrt();
    // Gradients are per rendered pixel; per full-resolution pixel they are
    // smaller by the scale.
    let g = 0.5 * (mean(ATTN_DETAIL[0])[3] + mean(ATTN_DETAIL[1])[3]);
    let de = g * p.sx.min(p.sy);
    let a = dc / ATTN_COLOUR + de / ATTN_EDGES;
    if !a.is_finite() {
        return 0.0;
    }
    // a^2 / (1 + a^2): plain areas stay near 0, a face or a coloured object
    // against its background near 1.
    let a2 = a * a;
    a2 / (1.0 + a2)
}

/// Multiplier of the split for a pair at (x, y) (layer coordinates) whose
/// strokes see the mean squared gradient `energy`: from `ATTN_MIN` where
/// nothing draws the eye up to `ATTN_MAX`, varied a little by patches of
/// noise, and less on the lines themselves.
fn split_amount(c: &Canvas, p: &Plan, x: f64, y: f64, energy: f64) -> f64 {
    let size = p.width(0) * PATCH_SCALE;
    let n = 0.65 * value_noise(p.seed, x / size, y / size)
        + 0.35 * value_noise(p.seed ^ 0x5bd1_e995, x / size * 2.7, y / size * 2.7);
    let patch = 0.75 + 0.5 * n;
    let base = ATTN_MIN + (ATTN_MAX - ATTN_MIN) * attention(c, p, x, y);
    let r = energy.max(0.0) / (EDGE_ENERGY * EDGE_ENERGY);
    let edge = EDGE_FLOOR + (1.0 - EDGE_FLOOR) / (1.0 + r);
    (base * patch * edge).clamp(0.0, 2.0)
}

/// Probability that a detail cell is painted, from its gradient energy.
fn detail_probability(p: &Plan, t: (f64, f64, f64)) -> f64 {
    let e = (t.0 + t.2).max(0.0).sqrt();
    // Detail 100 %: almost any structure; 1 %: only the strongest edges.
    let t0 = 0.006 + (1.0 - p.detail) * 0.12;
    ((e - t0) / (0.5 * t0 + 0.004)).clamp(0.0, 1.0)
}

/// The strokes of the cells `i0..i1` x `j0..j1` of a layer (in cell order).
fn cell_strokes(
    c: &Canvas,
    p: &Plan,
    layer: usize,
    (i0, i1): (i64, i64),
    j: i64,
    out: &mut Vec<Stroke>,
) {
    let g = p.cell(layer);
    let w = p.width(layer);
    for i in i0..i1 {
        let h = cell_hash(p.seed, layer, i, j);
        let keep = unit(h, 0);
        if layer == 0 {
            if !(keep < p.density) {
                continue;
            }
        } else {
            if !(keep < p.density) {
                continue;
            }
            let t = tensor(c, p, layer, (i as f64 + 0.5) * g, (j as f64 + 0.5) * g);
            if !(unit(h, 1) < detail_probability(p, t)) {
                continue;
            }
        }
        // Shared by the pair: the colour turn (a neighbouring hue on one side,
        // its opposite on the other) and the lightness push.
        let turn_sign = if unit(h, 2) < 0.5 { -1.0 } else { 1.0 };
        let turn = turn_sign * (TURN_MIN + (TURN_MAX - TURN_MIN) * unit(h, 3));
        let light = 2.0 * unit(h, 4) - 1.0;
        let first = if unit(h, 5) < 0.5 { 1.0 } else { -1.0 };
        let mut geo = [(0.0, 0.0, 1.0, 0.0, (0.0, 0.0, 0.0)); STROKES_PER_CELL];
        for (k, gk) in geo.iter_mut().enumerate() {
            let base = 8 + 8 * k as u64;
            let cx = (i as f64 + unit(h, base)) * g;
            let cy = (j as f64 + unit(h, base + 1)) * g;
            let scale = 1.0 + SIZE_VARIATION * (2.0 * unit(h, base + 2) - 1.0);
            // A slow drift of the angle across the picture, so flat areas
            // are not hatched in one direction everywhere.
            let ds = p.width(0) * DRIFT_SCALE;
            // It scales with the jitter (0 keeps the angle exact).
            let drift_amp = DRIFT * (p.jitter / to_radians(DEFAULT_JITTER as f64)).min(1.0);
            let drift =
                drift_amp * (2.0 * value_noise(p.seed ^ 0x2545_f491, cx / ds, cy / ds) - 1.0);
            let jitter = p.jitter * (2.0 * unit(h, base + 3) - 1.0) + drift;
            *gk = (cx, cy, scale, jitter, tensor(c, p, layer, cx, cy));
        }
        // How strongly this pair is split: patches of stronger and weaker
        // split across the picture, and less along lines and fine structure.
        let energy =
            geo.iter().map(|q| (q.4 .0 + q.4 .2).max(0.0)).sum::<f64>() / STROKES_PER_CELL as f64;
        let amount = split_amount(c, p, (i as f64 + 0.5) * g, (j as f64 + 0.5) * g, energy);
        for (k, &(cx, cy, scale, jitter, t)) in geo.iter().enumerate() {
            let base = 8 + 8 * k as u64;
            let dir = direction(p, t, jitter);
            let radius = 0.5 * w * scale;
            let half = (0.5 * w * scale * p.length - radius).max(0.0);
            let sign = if k == 0 { first } else { -first };
            let sampled = sample_color(c, p, layer, cx, cy);
            out.push(Stroke {
                layer: layer as u8,
                order: (mix64(h ^ (base + 4)) >> 32) as u32,
                cell: (i, j),
                index: k as u8,
                cx,
                cy,
                dir,
                half,
                radius,
                paint: paint(p, sampled, sign, turn, light * amount, amount),
                sampled,
                grain: mix64(h ^ (base + 5)),
            });
        }
    }
}

/// Every stroke that can touch the full-resolution rectangle
/// `[x0, x1) x [y0, y1)`, sorted in stacking order.
fn strokes_for(
    c: &Canvas,
    p: &Plan,
    (x0, x1): (f64, f64),
    (y0, y1): (f64, f64),
    workers: usize,
) -> Vec<Stroke> {
    let reach = p.reach();
    let mut all = Vec::new();
    for layer in 0..p.layers() {
        let g = p.cell(layer);
        let i0 = ((x0 - reach) / g).floor() as i64;
        let i1 = ((x1 + reach) / g).floor() as i64 + 1;
        let j0 = ((y0 - reach) / g).floor() as i64;
        let j1 = ((y1 + reach) / g).floor() as i64 + 1;
        let rows = (j1 - j0).max(0) as usize;
        let parts = par_map(rows, workers, |r| {
            let mut v = Vec::new();
            cell_strokes(c, p, layer, (i0, i1), j0 + r as i64, &mut v);
            v
        });
        all.extend(parts.into_iter().flatten());
    }
    // Sort (key, index) pairs, not the strokes themselves (keys are unique).
    let mut keys: Vec<_> = all
        .iter()
        .enumerate()
        .map(|(i, s)| (s.key(), i as u32))
        .collect();
    keys.sort_unstable();
    keys.into_iter().map(|(_, i)| all[i as usize]).collect()
}

// ------------------------------------------------------------- render

/// Paints the whole image (layer origin at the image's top-left pixel).
pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

/// Paints `region` of `input`, where `input`'s top-left pixel is the layer
/// pixel (0, 0).
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render_region_at(settings, input, region, (0, 0))
}

/// Paints `region` of `input`, whose top-left pixel is the layer pixel
/// `origin` (rendered pixels). Equal to the same pixels of a full render as
/// long as `input` extends `margin()` beyond the region (or to the layer's
/// edge).
pub fn render_region_at(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
) -> Image {
    let r = region.clipped(input.width, input.height);
    let workers = workers_for(input.width * input.height, 65_536, MAX_WORKERS);
    render_with_workers(settings, input, r, origin, workers)
}

/// Most worker threads one render uses. Above the kit's default (8): the
/// painting is split into many small tiles, so big machines keep busy.
const MAX_WORKERS: usize = 32;

/// [`render_region_at`] with a fixed number of worker threads.
pub fn render_with_workers(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
    workers: usize,
) -> Image {
    let r = region.clipped(input.width, input.height);
    if r.is_empty() {
        return Image::transparent(r.width, r.height);
    }
    let p = Plan::new(&settings);
    let (w, h) = (input.width, input.height);
    let mut pre: Vec<Rgba> = vec![[0.0; 4]; w * h];
    for_each_row_chunk(&mut pre, w, workers, |y0, chunk| {
        let src = &input.pixels[y0 * w..y0 * w + chunk.len()];
        for (o, q) in chunk.iter_mut().zip(src) {
            let a = finite_or_zero(q[3]).clamp(0.0, 1.0);
            *o = [
                finite_or_zero(q[0]) * a,
                finite_or_zero(q[1]) * a,
                finite_or_zero(q[2]) * a,
                a,
            ];
        }
    });
    let canvas = Canvas::new(w, h, origin, &pre, workers);
    // Ground: the input itself. Strokes rebuild each flat colour area
    // ("island") inside its own boundary, so what they leave uncovered (the
    // boundaries, line art, anti-aliased edges) stays exactly as drawn.
    let mut out: Vec<Rgba> = vec![[0.0; 4]; r.width * r.height];
    for_each_row_chunk(&mut out, r.width, workers, |y0, chunk| {
        for (row, line) in chunk.chunks_mut(r.width).enumerate() {
            let start = r.input_index(w, 0, y0 + row);
            line.copy_from_slice(&pre[start..start + r.width]);
        }
    });
    // The region in layer coordinates (rendered, then full-resolution).
    let lx0 = origin.0 as i64 + r.x as i64;
    let ly0 = origin.1 as i64 + r.y as i64;
    let strokes = strokes_for(
        &canvas,
        &p,
        (lx0 as f64 / p.sx, (lx0 + r.width as i64) as f64 / p.sx),
        (ly0 as f64 / p.sy, (ly0 + r.height as i64) as f64 / p.sy),
        workers,
    );
    paint_strokes(&p, &canvas, &strokes, &mut out, r, (lx0, ly0), workers);
    keep_lines(&p, &canvas, &mut out, r, (lx0, ly0), workers);
    // Mix (premultiplied) and divide.
    let mix = p.mix;
    let mut pixels = vec![[0.0f32; 4]; r.width * r.height];
    for_each_row_chunk(&mut pixels, r.width, workers, |y0, chunk| {
        for (row, line) in chunk.chunks_mut(r.width).enumerate() {
            let y = y0 + row;
            for x in 0..r.width {
                let src = pre[r.input_index(w, x, y)];
                let o = out[y * r.width + x];
                let mut m = [0.0f32; 4];
                for k in 0..4 {
                    m[k] = src[k] + mix * (o[k] - src[k]);
                }
                line[x] = unpremultiply(m);
            }
        }
    });
    Image::new(r.width, r.height, pixels)
}

/// Smoothstep from 0 at `lo` to 1 at `hi`.
fn smoothstep(lo: f64, hi: f64, v: f64) -> f64 {
    let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    if t.is_finite() {
        t * t * (3.0 - 2.0 * t)
    } else {
        0.0
    }
}

/// Puts the input's thin dark lines back over the strokes: a pixel clearly
/// darker than the mean of the small window around it is part of a line
/// (line art, lashes, hair strands), which strokes would break up.
fn keep_lines(
    p: &Plan,
    canvas: &Canvas,
    out: &mut [Rgba],
    r: Region,
    origin: (i64, i64),
    workers: usize,
) {
    let rx = (LINE_RADIUS * p.sx).round().max(1.0) as i64;
    let ry = (LINE_RADIUS * p.sy).round().max(1.0) as i64;
    let l = |q: [f64; 3]| 0.2126 * q[0] + 0.7152 * q[1] + 0.0722 * q[2];
    for_each_row_chunk(out, r.width, workers, |y0, chunk| {
        for (row, line) in chunk.chunks_mut(r.width).enumerate() {
            let ly = origin.1 + (y0 + row) as i64;
            for (x, o) in line.iter_mut().enumerate() {
                let lx = origin.0 + x as i64;
                let q = canvas.pre[canvas.index(lx, ly)];
                if !(q[3] > TRANSPARENT_EPSILON) {
                    continue;
                }
                let m = canvas.box_mean(lx, ly, rx, ry);
                // Compare straight lumas (alpha only weighs the window).
                let around = if m[4] > 1e-4 {
                    l([m[0] / m[4], m[1] / m[4], m[2] / m[4]])
                } else {
                    continue;
                };
                let here = l([q[0] as f64, q[1] as f64, q[2] as f64]) / q[3] as f64;
                let k = smoothstep(LINE_LO, LINE_HI, around - here) as f32 * LINE_KEEP;
                if k > 0.0 {
                    for c in 0..4 {
                        o[c] += k * (q[c] - o[c]);
                    }
                }
            }
        }
    });
}

fn unpremultiply(p: Rgba) -> Rgba {
    let a = p[3].clamp(0.0, 1.0);
    if !(a > TRANSPARENT_EPSILON) {
        return [0.0; 4];
    }
    let f = |v: f32| finite_or_zero(v / a);
    [f(p[0]), f(p[1]), f(p[2]), a]
}

/// Squared colour distances safely inside `BOUND_LO` and outside
/// `BOUND_HI`: there the boundary factor is exactly 1 or 0 without a sqrt.
const BOUND_LO2: f64 = 0.0035;
const BOUND_HI2: f64 = 0.0197;
const _: () = assert!(BOUND_LO2 < BOUND_LO * BOUND_LO && BOUND_HI2 > BOUND_HI * BOUND_HI);

/// Side of the square tiles the painting is split into (rendered pixels).
const TILE: usize = 128;

/// Columns `[a, b]` (rendered, inclusive) of row offset `fy` (full-resolution,
/// from the stroke's centre) that can lie within `|across| <= rr` and
/// `|along| <= ll` of a stroke with direction `dir`, widened by a pixel.
fn row_span(p: &Plan, s: &Stroke, fy: f64, rr: f64, ll: f64, (bx0, bx1): (i64, i64)) -> (i64, i64) {
    // a * fx in [lo, hi] -> fx interval.
    let solve = |a: f64, lo: f64, hi: f64| -> Option<(f64, f64)> {
        if a.abs() < 1e-9 {
            // |a fx| < 1e-6 over any stroke's box.
            if lo <= 1e-6 && -1e-6 <= hi {
                Some((f64::NEG_INFINITY, f64::INFINITY))
            } else {
                None
            }
        } else {
            let (u, v) = (lo / a, hi / a);
            Some((u.min(v), u.max(v)))
        }
    };
    let (d0, d1) = s.dir;
    // across = fy d0 - fx d1; along = fx d0 + fy d1.
    let Some(c1) = solve(d1, fy * d0 - rr, fy * d0 + rr) else {
        return (1, 0);
    };
    let Some(c2) = solve(d0, -ll - fy * d1, ll - fy * d1) else {
        return (1, 0);
    };
    let (lo, hi) = (c1.0.max(c2.0), c1.1.min(c2.1));
    if !(lo <= hi) {
        return if lo.is_nan() || hi.is_nan() {
            (bx0, bx1)
        } else {
            (1, 0)
        };
    }
    // fx = (lx + 0.5) / sx - cx  ->  lx = (fx + cx) sx - 0.5.
    let to_px = |fx: f64| (fx + s.cx) * p.sx - 0.5;
    let a = to_px(lo);
    let b = to_px(hi);
    let a = if a.is_finite() {
        (a.floor() as i64 - 1).max(bx0)
    } else {
        bx0
    };
    let b = if b.is_finite() {
        (b.ceil() as i64 + 1).min(bx1)
    } else {
        bx1
    };
    (a, b)
}

/// Paints the sorted strokes into `out` (the region, premultiplied), whose
/// top-left pixel is the layer pixel `origin` (rendered pixels). The region
/// is split into tiles painted in parallel; every pixel applies its strokes
/// in list order, so the result does not depend on the split.
fn paint_strokes(
    p: &Plan,
    canvas: &Canvas,
    strokes: &[Stroke],
    out: &mut [Rgba],
    r: Region,
    origin: (i64, i64),
    workers: usize,
) {
    // Bounding boxes in rendered layer pixels (inclusive).
    let boxes: Vec<(i64, i64, i64, i64)> = strokes
        .iter()
        .map(|s| {
            let e = s.half + s.radius * (1.0 + EDGE_WOBBLE) + p.aa;
            (
                ((s.cx - e) * p.sx).floor() as i64,
                ((s.cy - e) * p.sy).floor() as i64,
                ((s.cx + e) * p.sx).floor() as i64,
                ((s.cy + e) * p.sy).floor() as i64,
            )
        })
        .collect();
    // Strokes of each tile, in list order.
    let (tw, th) = (r.width.div_ceil(TILE), r.height.div_ceil(TILE));
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); tw * th];
    let (rx1, ry1) = (
        origin.0 + r.width as i64 - 1,
        origin.1 + r.height as i64 - 1,
    );
    for (i, b) in boxes.iter().enumerate() {
        if b.2 < origin.0 || b.0 > rx1 || b.3 < origin.1 || b.1 > ry1 {
            continue;
        }
        let t = |v: i64, o: i64, n: usize| ((v - o).max(0) as usize / TILE).min(n - 1);
        for ty in t(b.1, origin.1, th)..=t(b.3, origin.1, th) {
            for tx in t(b.0, origin.0, tw)..=t(b.2, origin.0, tw) {
                bins[ty * tw + tx].push(i as u32);
            }
        }
    }
    let src: &[Rgba] = out;
    let tiles = par_map(tw * th, workers, |ti| {
        let (tx, ty) = (ti % tw, ti / tw);
        let (x0, y0) = (tx * TILE, ty * TILE);
        let (wt, ht) = (TILE.min(r.width - x0), TILE.min(r.height - y0));
        let mut buf = Vec::with_capacity(wt * ht);
        for y in 0..ht {
            let row = (y0 + y) * r.width + x0;
            buf.extend_from_slice(&src[row..row + wt]);
        }
        let rect = (
            origin.0 + x0 as i64,
            origin.1 + y0 as i64,
            origin.0 + (x0 + wt) as i64 - 1,
            origin.1 + (y0 + ht) as i64 - 1,
        );
        for &i in &bins[ti] {
            paint_one(
                p,
                canvas,
                &strokes[i as usize],
                boxes[i as usize],
                &mut buf,
                wt,
                rect,
            );
        }
        buf
    });
    for (ti, buf) in tiles.into_iter().enumerate() {
        let (tx, ty) = (ti % tw, ti / tw);
        let (x0, y0) = (tx * TILE, ty * TILE);
        let wt = TILE.min(r.width - x0);
        for (y, line) in buf.chunks(wt).enumerate() {
            let row = (y0 + y) * r.width + x0;
            out[row..row + wt].copy_from_slice(line);
        }
    }
}

/// Paints one stroke into the tile `buf` (`wt` pixels wide) covering the
/// layer pixels `rect` = (x0, y0, x1, y1) (inclusive).
fn paint_one(
    p: &Plan,
    canvas: &Canvas,
    s: &Stroke,
    b: (i64, i64, i64, i64),
    buf: &mut [Rgba],
    wt: usize,
    rect: (i64, i64, i64, i64),
) {
    let (inv_x, inv_y) = (1.0 / p.sx, 1.0 / p.sy);
    // Rendered pixels per full-resolution pixel.
    let aa_px = 1.0 / p.aa;
    // Bristle shading only darkens or lightens the paint by a factor, which
    // on white reads as grey scratches: fade it out in the highlights like
    // the colour split.
    let pa = s.paint[3];
    let tex = if pa > TRANSPARENT_EPSILON {
        let y = (0.2126 * s.paint[0] + 0.7152 * s.paint[1] + 0.0722 * s.paint[2]) / pa;
        p.texture * highlight_fade(y as f64)
    } else {
        p.texture
    };
    let (ya, yb) = (b.1.max(rect.1), b.3.min(rect.3));
    let (xa, xb) = (b.0.max(rect.0), b.2.min(rect.2));
    if ya > yb || xa > xb {
        return;
    }
    // The widest the edge can get: the taper is largest at the smallest
    // `u` the box reaches, the wobble at most 1 + tex EDGE_WOBBLE. A pixel
    // further than that (plus the anti-aliasing) gets k = 0.
    let len = s.half + s.radius;
    let e = s.half + s.radius * (1.0 + EDGE_WOBBLE) + p.aa;
    // |along| <= sqrt(2) (e + aa / 2) anywhere in the box.
    let u_min = -1.5 * (e + p.aa) / len;
    let taper_max = 1.0 + tex * 0.125 * (-u_min - 1.0).max(0.0);
    let wob_max = 1.0 + tex * EDGE_WOBBLE;
    let rr = s.radius * taper_max * wob_max + p.aa;
    let ll = s.half + rr;
    let (lat_w, lat_s) = if tex > 0.0 {
        (
            Lattice1::new(s.grain, 0, -ll / len * 3.0, ll / len * 3.0),
            Lattice1::new(
                s.grain,
                1,
                -rr / s.radius * 3.5 + 4.0,
                rr / s.radius * 3.5 + 4.0,
            ),
        )
    } else {
        (Lattice1::new(0, 0, 1.0, 0.0), Lattice1::new(0, 0, 1.0, 0.0))
    };
    for ly in ya..=yb {
        let fy = (ly as f64 + 0.5) * inv_y - s.cy;
        let (sa, sb) = row_span(p, s, fy, rr, ll, (xa, xb));
        let row = ((ly - rect.1) as usize) * wt;
        for lx in sa..=sb {
            let fx = (lx as f64 + 0.5) * inv_x - s.cx;
            let along = fx * s.dir.0 + fy * s.dir.1;
            let across = fy * s.dir.0 - fx * s.dir.1;
            let t = along.clamp(-s.half, s.half);
            let da = along - t;
            let dist = (da * da + across * across).sqrt();
            // Position along the stroke in -1..1 (round ends included).
            let u = along / (s.half + s.radius);
            let taper = if tex > 0.0 {
                1.0 - tex * 0.25 * (u + 1.0) * 0.5
            } else {
                1.0
            };
            // radius <= s.radius taper+ wob_max, so beyond this k is 0.
            if !(dist <= s.radius * taper.max(0.0) * wob_max + p.aa) {
                continue;
            }
            // Island boundary: a stroke stops where the picture is far from
            // its sampled colour.
            let q = canvas.pre[canvas.index(lx, ly)];
            let d2: f32 = (0..4).map(|c| (q[c] - s.sampled[c]).powi(2)).sum();
            let d2f = d2 as f64;
            let bound = if d2f < BOUND_LO2 {
                1.0f32
            } else if d2f > BOUND_HI2 {
                continue;
            } else {
                1.0 - smoothstep(BOUND_LO, BOUND_HI, d2.sqrt() as f64) as f32
            };
            let (radius, shade) = if tex > 0.0 {
                // Taper towards the end, a wobbly edge, bristle streaks.
                let wobble = 1.0 + tex * 2.0 * EDGE_WOBBLE * (lat_w.value(u * 3.0) - 0.5);
                let streak = lat_s.value(across / s.radius * 3.5 + 4.0);
                (s.radius * taper * wobble, 1.0 + tex * 0.35 * (streak - 0.5))
            } else {
                (s.radius, 1.0)
            };
            let mut k = ((radius - dist) * aa_px + 0.5).clamp(0.0, 1.0) as f32;
            if k > 0.0 {
                k *= bound;
            }
            if k > 0.0 {
                let o = &mut buf[row + (lx - rect.0) as usize];
                let sh = shade as f32;
                for c in 0..3 {
                    o[c] += k * (s.paint[c] * sh - o[c]);
                }
                o[3] += k * (s.paint[3] - o[3]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: usize, h: usize, c: Rgba) -> Image {
        Image::new(w, h, vec![c; w * h])
    }

    /// A deterministic test picture: gradients, a disc, stripes, partial alpha.
    fn picture(w: usize, h: usize) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
                let dx = fx - 0.6;
                let dy = fy - 0.45;
                let disc = if dx * dx + dy * dy < 0.04 { 1.0 } else { 0.0 };
                let stripe = if (x / 7 + y / 11) % 2 == 0 { 0.2 } else { 0.0 };
                px.push([
                    0.2 + 0.6 * fx + 0.2 * disc,
                    0.3 + 0.5 * fy * (1.0 - disc),
                    0.6 - 0.4 * fx + stripe,
                    if x < w / 10 { 0.5 } else { 1.0 },
                ]);
            }
        }
        Image::new(w, h, px)
    }

    fn plan_canvas(s: &Settings, img: &Image) -> (Plan, Vec<Rgba>) {
        let pre: Vec<Rgba> = img
            .pixels
            .iter()
            .map(|q| [q[0] * q[3], q[1] * q[3], q[2] * q[3], q[3]])
            .collect();
        (Plan::new(s), pre)
    }

    #[test]
    fn parameter_names_fit_ae() {
        // PF_ParamDef::name is 32 bytes including the terminating NUL.
        for n in names::ALL {
            assert!(n.len() <= 31, "{n}: {} bytes", n.len());
        }
        let mut sorted = names::ALL.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names::ALL.len());
    }

    #[test]
    fn flat_colour_stays_the_same_without_split() {
        let c = [0.3, 0.55, 0.8, 1.0];
        let img = flat(96, 64, c);
        let s = Settings {
            split: 0.0,
            lightness: 0.0,
            texture: 0.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        for p in &out.pixels {
            assert_eq!(*p, c);
        }
        // Partial alpha too.
        let c = [0.9, 0.1, 0.4, 0.5];
        let out = render(s, &flat(64, 48, c));
        for p in &out.pixels {
            for k in 0..4 {
                assert!((p[k] - c[k]).abs() < 1e-6, "{p:?}");
            }
        }
    }

    #[test]
    fn pairs_average_to_the_original_colour() {
        // Every pair's two paints sum to exactly twice the flat colour (up to
        // f32 rounding of the two stores), and the split is not zero.
        for c in [
            [0.3f32, 0.55, 0.8, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [0.95, 0.9, 0.05, 1.0],
        ] {
            let img = flat(80, 60, c);
            let s = Settings::default();
            let (p, pre) = plan_canvas(&s, &img);
            let canvas = Canvas::new(80, 60, (0, 0), &pre, 1);
            let strokes = strokes_for(&canvas, &p, (0.0, 80.0), (0.0, 60.0), 1);
            let mut pairs = std::collections::HashMap::new();
            for st in &strokes {
                pairs
                    .entry((st.layer, st.cell))
                    .or_insert_with(Vec::new)
                    .push(st.paint);
            }
            let mut spread = 0.0f32;
            for v in pairs.values() {
                assert_eq!(v.len(), 2);
                for k in 0..4 {
                    let m = 0.5 * (v[0][k] + v[1][k]);
                    assert!((m - c[k]).abs() < 2e-7, "{v:?} vs {c:?}");
                    spread = spread.max((v[0][k] - v[1][k]).abs());
                }
                for q in v {
                    for k in 0..3 {
                        assert!((0.0..=1.0).contains(&q[k]), "{q:?}");
                    }
                }
            }
            assert!(spread > 0.05, "the split does nothing: {spread}");
        }
    }

    #[test]
    fn split_keeps_the_hue_on_both_sides() {
        // Strongest split, lightness off: for any colour, both strokes of the
        // pair keep chroma pointing the same way as the colour's (positive
        // dot product in the plane perpendicular to grey), at most half its
        // length away.
        let p = Plan::new(&Settings {
            split: 1.0,
            lightness: 0.0,
            ..Settings::default()
        });
        let chroma = |c: [f64; 3]| {
            let q1 = c[0] * U1[0] as f64 + c[1] * U1[1] as f64 + c[2] * U1[2] as f64;
            let q2 = c[1] * U2[1] as f64 + c[2] * U2[2] as f64;
            (q1, q2)
        };
        let mut h = 12345u64;
        for _ in 0..2000 {
            h = mix64(h);
            let s = [unit(h, 0) as f32, unit(h, 1) as f32, unit(h, 2) as f32];
            let (c1, c2) = chroma(s.map(|v| v as f64));
            let rho = (c1 * c1 + c2 * c2).sqrt();
            if rho < 1e-3 {
                continue;
            }
            for turn in [-0.5, 0.12, 0.5] {
                let d = split_vector(&p, s, turn, 0.0, ATTN_MAX * 1.2);
                let (d1, d2) = chroma(d);
                assert!((d1 * d1 + d2 * d2).sqrt() <= HUE_KEEP * rho * (1.0 + 1e-5) + 1e-9);
                for sign in [-1.0, 1.0] {
                    let (e1, e2) = (c1 + sign * d1, c2 + sign * d2);
                    assert!(e1 * c1 + e2 * c2 > 0.0, "{s:?} turn {turn}");
                }
            }
        }
    }

    #[test]
    fn dark_colours_get_little_chroma_change() {
        let p = Plan::new(&Settings {
            lightness: 0.0,
            ..Settings::default()
        });
        // Chroma part of the split (lightness off): its length.
        let len = |s: [f32; 3]| {
            let d = split_vector(&p, s, 0.7, 0.0, 1.0);
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        };
        // The same hue at two lightnesses: chroma scaled with the colour, so
        // without the fade the dark one would get a split of the same order.
        let bright = [0.8f32, 0.5, 0.3];
        let dark = bright.map(|v| v * 0.12);
        let (lb, ld) = (len(bright), len(dark));
        assert!(ld < 0.12 * lb, "dark {ld} vs bright {lb}");
        // The fade: 1 from SHADOW_START up, SHADOW_FLOOR at black, monotonic.
        // Highlights: 1 up to HIGHLIGHT_START, HIGHLIGHT_FLOOR at white.
        assert_eq!(highlight_fade(HIGHLIGHT_START), 1.0);
        assert_eq!(highlight_fade(0.0), 1.0);
        assert_eq!(highlight_fade(1.0), HIGHLIGHT_FLOOR);
        assert_eq!(highlight_fade(5.0), HIGHLIGHT_FLOOR);
        for i in 0..100 {
            let (a, b) = (i as f64 / 100.0, (i + 1) as f64 / 100.0);
            assert!(highlight_fade(b) <= highlight_fade(a));
        }
        assert_eq!(shadow_fade(SHADOW_START), 1.0);
        assert_eq!(shadow_fade(2.0), 1.0);
        assert_eq!(shadow_fade(0.0), SHADOW_FLOOR);
        assert_eq!(shadow_fade(-1.0), SHADOW_FLOOR);
        let mut prev = 0.0;
        for i in 0..=100 {
            let f = shadow_fade(i as f64 / 100.0);
            assert!(f >= prev);
            prev = f;
        }
        // Rendered: a dark flat colour keeps its chroma close to the input's.
        let c = [0.10f32, 0.06, 0.04, 1.0];
        let out = render(Settings::default(), &flat(120, 90, c));
        let chroma = |q: &Rgba| {
            let m = (q[0] + q[1] + q[2]) / 3.0;
            [q[0] - m, q[1] - m, q[2] - m]
        };
        let c0 = chroma(&c);
        for q in &out.pixels {
            let cq = chroma(q);
            let d = (0..3).map(|k| (cq[k] - c0[k]).abs()).fold(0.0f32, f32::max);
            assert!(d < 0.02, "{q:?}");
        }
    }

    #[test]
    fn flat_colour_mean_is_kept_with_split() {
        // The pixel mean over the interior stays close to the colour: each
        // pixel shows c + d or c - d with equal chance; ~N/100 independent
        // strokes give a standard error of about |d| / sqrt(N/100).
        let c = [0.25f32, 0.6, 0.35, 1.0];
        let (w, h) = (400, 300);
        let out = render(Settings::default(), &flat(w, h, c));
        let mut sum = [0.0f64; 3];
        let mut n = 0.0;
        for y in 20..h - 20 {
            for x in 20..w - 20 {
                let p = out.pixels[y * w + x];
                for k in 0..3 {
                    sum[k] += p[k] as f64;
                }
                n += 1.0;
            }
        }
        let mut var = 0.0f64;
        for k in 0..3 {
            let m = sum[k] / n;
            assert!(
                (m - c[k] as f64).abs() < 0.02,
                "channel {k}: {m} vs {}",
                c[k]
            );
        }
        for p in &out.pixels {
            var += (p[1] - c[1]).abs() as f64;
        }
        assert!(var / (w * h) as f64 > 0.01, "no visible split");
    }

    #[test]
    fn stroke_count_follows_density() {
        let img = flat(120, 90, [0.4, 0.4, 0.4, 1.0]);
        let cells_in = |p: &Plan, strokes: &[Stroke]| {
            // Count strokes of base cells fully inside 0..120 x 0..90.
            let g = p.cell(0);
            let (ni, nj) = ((120.0 / g).floor() as i64, (90.0 / g).floor() as i64);
            let n = strokes
                .iter()
                .filter(|s| {
                    s.layer == 0 && (0..ni).contains(&s.cell.0) && (0..nj).contains(&s.cell.1)
                })
                .count();
            (n, (ni * nj) as usize)
        };
        for (density, exact) in [(1.0, true), (0.0, true), (0.3, false), (0.7, false)] {
            let s = Settings {
                density,
                detail: 0.0,
                ..Settings::default()
            };
            let (p, pre) = plan_canvas(&s, &img);
            let canvas = Canvas::new(120, 90, (0, 0), &pre, 1);
            let strokes = strokes_for(&canvas, &p, (0.0, 120.0), (0.0, 90.0), 1);
            assert!(strokes.iter().all(|s| s.layer == 0), "detail 0: base only");
            let (n, cells) = cells_in(&p, &strokes);
            assert_eq!(n % STROKES_PER_CELL, 0);
            let pairs = n / STROKES_PER_CELL;
            if exact {
                assert_eq!(pairs, (density as f64 * cells as f64) as usize);
            } else {
                // Binomial(cells, density): within 5 standard deviations.
                let mean = density as f64 * cells as f64;
                let sd = (cells as f64 * density as f64 * (1.0 - density as f64)).sqrt();
                assert!(
                    ((pairs as f64) - mean).abs() < 5.0 * sd,
                    "{pairs} vs {mean}"
                );
            }
            // Every stroke lies in its own cell.
            let g = p.cell(0);
            for st in &strokes {
                assert!(st.cx >= st.cell.0 as f64 * g && st.cx < (st.cell.0 + 1) as f64 * g);
                assert!(st.cy >= st.cell.1 as f64 * g && st.cy < (st.cell.1 + 1) as f64 * g);
            }
        }
        // Strokes per area: 2 / cell^2 at density 100 %.
        let s = Settings::default();
        let p = Plan::new(&s);
        assert_eq!(p.cell(0), DEFAULT_SIZE as f64 * CELL_PER_SIZE);
    }

    #[test]
    fn detail_strokes_only_where_there_is_structure() {
        let s = Settings {
            detail: 1.0,
            ..Settings::default()
        };
        // Flat: none.
        let img = flat(100, 80, [0.2, 0.7, 0.3, 1.0]);
        let (p, pre) = plan_canvas(&s, &img);
        let canvas = Canvas::new(100, 80, (0, 0), &pre, 1);
        let strokes = strokes_for(&canvas, &p, (0.0, 100.0), (0.0, 80.0), 1);
        assert!(strokes.iter().all(|s| s.layer == 0));
        // A hard vertical edge at x = 50: detail strokes, all near the edge.
        let mut px = vec![[0.1f32, 0.1, 0.1, 1.0]; 100 * 80];
        for y in 0..80 {
            for x in 50..100 {
                px[y * 100 + x] = [0.9, 0.9, 0.9, 1.0];
            }
        }
        let img = Image::new(100, 80, px);
        let (p, pre) = plan_canvas(&s, &img);
        let canvas = Canvas::new(100, 80, (0, 0), &pre, 1);
        let strokes = strokes_for(&canvas, &p, (0.0, 100.0), (0.0, 80.0), 1);
        let detail: Vec<_> = strokes.iter().filter(|s| s.layer == 1).collect();
        assert!(detail.len() > 20, "{}", detail.len());
        let g = p.cell(1);
        let reach = p.tensor_radius(1) + g + 1.0;
        for st in detail {
            let cell_cx = (st.cell.0 as f64 + 0.5) * g;
            assert!(
                (cell_cx - 50.0).abs() < reach,
                "detail cell far from the edge"
            );
        }
        // Detail strokes stack above all base strokes.
        let first_detail = strokes.iter().position(|s| s.layer == 1).unwrap();
        assert!(strokes[first_detail..].iter().all(|s| s.layer == 1));
    }

    #[test]
    fn strokes_follow_edges_or_the_fixed_angle() {
        // Horizontal stripes (the edges run horizontally).
        let (w, h) = (120, 120);
        let mut px = Vec::new();
        for y in 0..h {
            for _ in 0..w {
                let v = if (y / 10) % 2 == 0 { 0.2 } else { 0.8 };
                px.push([v, v, v, 1.0]);
            }
        }
        let img = Image::new(w, h, px);
        let mean_abs_dy = |s: Settings| {
            let (p, pre) = plan_canvas(&s, &img);
            let canvas = Canvas::new(w, h, (0, 0), &pre, 1);
            let strokes = strokes_for(&canvas, &p, (20.0, 100.0), (20.0, 100.0), 1);
            let v: Vec<f64> = strokes
                .iter()
                .filter(|s| s.layer == 0)
                .map(|s| s.dir.1.abs())
                .collect();
            v.iter().sum::<f64>() / v.len() as f64
        };
        let along = mean_abs_dy(Settings {
            follow: 1.0,
            jitter: 0.0,
            angle: 0.0,
            ..Settings::default()
        });
        let fixed = mean_abs_dy(Settings {
            follow: 0.0,
            jitter: 0.0,
            angle: 0.0,
            ..Settings::default()
        });
        assert!(
            along < 0.35,
            "follow: strokes should be mostly horizontal ({along})"
        );
        assert!(
            fixed > 0.999,
            "fixed 0 degrees (AE dial up): vertical ({fixed})"
        );
        // Fixed 90 degrees with no jitter is exactly horizontal.
        let s = Settings {
            follow: 0.0,
            jitter: 0.0,
            angle: 90.0,
            ..Settings::default()
        };
        let p = Plan::new(&s);
        let d = direction(&p, (0.0, 0.0, 0.0), 0.0);
        assert!((d.0.abs() - 1.0).abs() < 1e-12 && d.1.abs() < 1e-12);
        // Directions are unit vectors.
        let d = direction(&p, (0.3, 0.1, 0.05), 0.4);
        assert!((d.0 * d.0 + d.1 * d.1 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn partial_render_equals_full_render() {
        let img = picture(160, 120);
        for s in [
            Settings::default(),
            Settings {
                size: 13.0,
                length: 4.0,
                detail: 1.0,
                ..Settings::default()
            },
            Settings {
                downsample: Downsample::uniform(0.5),
                ..Settings::default()
            },
        ] {
            let full = render(s, &img);
            let (mx, my) = margin(&s);
            for (rx, ry, rw, rh) in [
                (0, 0, 50, 40),
                (37, 23, 61, 45),
                (100, 70, 60, 50),
                (5, 90, 150, 30),
            ] {
                // The host's input: the region grown by the margin, clipped.
                let ix0 = (rx as i32 - mx).max(0) as usize;
                let iy0 = (ry as i32 - my).max(0) as usize;
                let ix1 = ((rx + rw) as i32 + mx).min(160) as usize;
                let iy1 = ((ry + rh) as i32 + my).min(120) as usize;
                let crop = img.crop(Region {
                    x: ix0,
                    y: iy0,
                    width: ix1 - ix0,
                    height: iy1 - iy0,
                });
                let region = Region {
                    x: rx - ix0,
                    y: ry - iy0,
                    width: rw,
                    height: rh,
                };
                let part = render_region_at(s, &crop, region, (ix0 as i32, iy0 as i32));
                let want = full.crop(Region {
                    x: rx,
                    y: ry,
                    width: rw,
                    height: rh,
                });
                assert_eq!(part.width, want.width);
                assert!(
                    part.pixels == want.pixels,
                    "region {rx},{ry} {rw}x{rh} {s:?}"
                );
            }
        }
    }

    #[test]
    fn same_result_for_every_thread_count() {
        let img = picture(150, 110);
        let s = Settings {
            detail: 0.8,
            ..Settings::default()
        };
        let r = Region::full(150, 110);
        let one = render_with_workers(s, &img, r, (0, 0), 1);
        for workers in [2, 3, 4, 7, 16] {
            let other = render_with_workers(s, &img, r, (0, 0), workers);
            assert!(one.pixels == other.pixels, "workers {workers}");
        }
    }

    #[test]
    fn tiles_and_bands_do_not_change_the_result() {
        // Bigger than one paint tile, so strokes cross tile seams; partial
        // renders put the seams elsewhere, worker counts change the bands
        // of the summed-area table.
        let (w, h) = (2 * TILE + 45, TILE + 70);
        let img = picture(w, h);
        let s = Settings::default();
        let full = render_with_workers(s, &img, Region::full(w, h), (0, 0), 1);
        for workers in [2, 5, 13] {
            let other = render_with_workers(s, &img, Region::full(w, h), (0, 0), workers);
            assert!(full.pixels == other.pixels, "workers {workers}");
        }
        let (mx, my) = margin(&s);
        let (rx, ry, rw, rh) = (TILE - 9, 31, TILE + 20, TILE + 5);
        let ix0 = (rx as i32 - mx).max(0) as usize;
        let iy0 = (ry as i32 - my).max(0) as usize;
        let ix1 = ((rx + rw) as i32 + mx).min(w as i32) as usize;
        let iy1 = ((ry + rh) as i32 + my).min(h as i32) as usize;
        let crop = img.crop(Region {
            x: ix0,
            y: iy0,
            width: ix1 - ix0,
            height: iy1 - iy0,
        });
        let region = Region {
            x: rx - ix0,
            y: ry - iy0,
            width: rw,
            height: rh,
        };
        for workers in [1, 3] {
            let part = render_with_workers(s, &crop, region, (ix0 as i32, iy0 as i32), workers);
            let want = full.crop(Region {
                x: rx,
                y: ry,
                width: rw,
                height: rh,
            });
            assert!(part.pixels == want.pixels, "workers {workers}");
        }
    }

    #[test]
    fn summed_area_table_is_the_same_for_every_split() {
        let (w, h) = (37, 23);
        let f = |i: usize| [(i as i64 * 7919) % 1000 - 500, i as i64];
        let one = build_sat(w, h, 1, f);
        for workers in [2, 3, 4, 7, 23, 40] {
            assert!(one == build_sat(w, h, workers, f), "workers {workers}");
        }
        // Serial reference.
        let mut want = vec![[0i64; 2]; (w + 1) * (h + 1)];
        for y in 0..h {
            for x in 0..w {
                for k in 0..2 {
                    want[(y + 1) * (w + 1) + x + 1][k] = f(y * w + x)[k]
                        + want[y * (w + 1) + x + 1][k]
                        + want[(y + 1) * (w + 1) + x][k]
                        - want[y * (w + 1) + x][k];
                }
            }
        }
        assert!(one == want);
    }

    #[test]
    fn seed_and_time() {
        let img = picture(80, 60);
        let base = Settings::default();
        let a = render(base, &img);
        assert_eq!(a, render(base, &img), "deterministic");
        let b = render(Settings { seed: 2, ..base }, &img);
        assert_ne!(a, b, "another seed, other strokes");
        // Without Animate the frame does not matter.
        assert_eq!(a, render(Settings { frame: 17, ..base }, &img));
        // With Animate and Hold 2: frames 0 and 1 match, 2 differs.
        let anim = |frame| {
            render(
                Settings {
                    animate: true,
                    hold: 2,
                    frame,
                    ..base
                },
                &img,
            )
        };
        assert_eq!(anim(0), anim(1));
        assert_ne!(anim(1), anim(2));
        assert_eq!(anim(2), anim(3));
        assert_eq!(anim(-1), anim(-2), "negative frames floor too");
    }

    #[test]
    fn downsampled_render_looks_the_same() {
        // A 1/2 render of the half-size input is close to the half-size full
        // render (the same strokes at half the size), and much closer than a
        // render with another seed.
        let img = picture(240, 180);
        let s = Settings {
            size: 10.0,
            ..Settings::default()
        };
        let full_small = render(s, &img).downsampled(2);
        let half = render(
            Settings {
                downsample: Downsample::uniform(0.5),
                ..s
            },
            &img.downsampled(2),
        );
        let other = render(
            Settings {
                downsample: Downsample::uniform(0.5),
                seed: 99,
                ..s
            },
            &img.downsampled(2),
        );
        let diff = |a: &Image, b: &Image| {
            a.pixels
                .iter()
                .zip(&b.pixels)
                .map(|(p, q)| (0..3).map(|k| (p[k] - q[k]).abs() as f64).sum::<f64>())
                .sum::<f64>()
                / a.pixels.len() as f64
        };
        let same = diff(&full_small, &half);
        let seed = diff(&full_small, &other);
        assert!(same < 0.6 * seed, "1/2 {same} vs other seed {seed}");
        // Strokes stop at colour boundaries by a per-pixel threshold, which
        // box-averaging the input moves a little (edge pixels change).
        assert!(same < 0.07, "{same}");
    }

    #[test]
    fn mix_zero_returns_the_input() {
        let img = picture(64, 48);
        let out = render(
            Settings {
                mix: 0.0,
                ..Settings::default()
            },
            &img,
        );
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            for k in 0..4 {
                assert!((p[k] - q[k]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn transparent_pixels_stay_transparent_far_from_shapes() {
        let (w, h) = (100, 80);
        let mut px = vec![[0.0f32; 4]; w * h];
        for y in 30..50 {
            for x in 40..60 {
                px[y * w + x] = [1.0, 0.0, 0.0, 1.0];
            }
        }
        let out = render(Settings::default(), &Image::new(w, h, px));
        for y in 0..h {
            for x in 0..w {
                if !(15..65).contains(&y) && !(25..75).contains(&x) {
                    assert_eq!(out.pixels[y * w + x], [0.0; 4]);
                }
            }
        }
        // The hidden colour of transparent pixels does not leak in.
        let mut px = vec![[0.0f32, 1.0, 0.0, 0.0]; w * h];
        for y in 30..50 {
            for x in 40..60 {
                px[y * w + x] = [1.0, 0.0, 0.0, 1.0];
            }
        }
        let out = render(Settings::default(), &Image::new(w, h, px));
        for p in &out.pixels {
            if p[3] > 0.0 {
                assert!(p[1] < 0.5, "hidden green leaked: {p:?}");
            }
        }
    }

    #[test]
    fn extreme_inputs_give_finite_values() {
        let s = Settings::default();
        for img in [
            flat(1, 1, [0.5, 0.5, 0.5, 1.0]),
            flat(1, 7, [0.1, 0.9, 0.2, 0.3]),
            flat(9, 1, [0.1, 0.9, 0.2, 1.0]),
            flat(20, 20, [40.0, -3.0, 1e30, 1.0]),
            flat(
                20,
                20,
                [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
            ),
            flat(20, 20, [0.0; 4]),
            picture(33, 17),
        ] {
            for settings in [
                s,
                Settings {
                    size: f32::NAN,
                    length: f32::INFINITY,
                    density: -1.0,
                    detail: 5.0,
                    angle: f32::NAN,
                    jitter: 1e9,
                    split: f32::NAN,
                    seed: i32::MIN,
                    hold: 0,
                    mix: f32::NAN,
                    downsample: Downsample {
                        x: 0.0,
                        y: f64::NAN,
                    },
                    ..s
                },
                Settings {
                    size: MAX_SIZE,
                    length: MAX_LENGTH,
                    detail: 1.0,
                    ..s
                },
            ] {
                let out = render(settings, &img);
                assert_eq!((out.width, out.height), (img.width, img.height));
                for p in &out.pixels {
                    assert!(p.iter().all(|v| v.is_finite()), "{p:?} {settings:?}");
                    assert!((0.0..=1.0).contains(&p[3]));
                }
            }
        }
        // HDR colours keep their range (the split is clamped symmetrically).
        let out = render(
            Settings { texture: 0.0, ..s },
            &flat(30, 30, [4.0, 2.0, 0.5, 1.0]),
        );
        for p in &out.pixels {
            assert!(p[0] <= 4.0 + 1e-5 && p[2] >= -1e-6, "{p:?}");
        }
    }

    #[test]
    fn margin_grows_with_size_and_shrinks_with_downsampling() {
        let s = Settings::default();
        let (m, _) = margin(&s);
        let (big, _) = margin(&Settings { size: 40.0, ..s });
        let (half, _) = margin(&Settings {
            downsample: Downsample::uniform(0.5),
            ..s
        });
        assert!(big > m && half < m);
        // At least the stroke reach plus the sampling window.
        let p = Plan::new(&s);
        assert!(m as f64 >= p.reach() + p.tensor_radius(0));
    }
}
