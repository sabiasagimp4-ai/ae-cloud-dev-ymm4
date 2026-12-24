//! Sketch Lines: the DrawingBotV3 "Sketch Lines" Path Finding
//! Module (PFM) as a raster effect — an image turned into
//! hand-drawn-looking squiggle lines, black ink on white paper.
//! Host independent (straight, normalized RGBA) so it can be unit
//! tested and previewed without After Effects.
//!
//! The pipeline is the Python prototype's (`drawingbot_prototypes.py`,
//! `sketch_lines`, itself following the DrawingBotV3 documentation's
//! description of the Sketch PFMs), computed on a residual darkness
//! field at half resolution:
//! - the frame's Rec. 601 luminance becomes darkness `1 - lum`,
//!   blurred with a Gaussian of sigma 1.0 and clipped to 0..1 (all
//!   at full resolution), then decimated by 2 per axis;
//! - the working residual is that field blurred once more (sigma
//!   0.8); a structure tensor of the unblurred field (sigma 2.0)
//!   gives, per pixel, the local contour direction (the
//!   lowest-variance axis) and its coherence;
//! - repeat until the residual's maximum drops below 0.30 or the
//!   line budget runs out: seed a line at the darkest remaining
//!   pixel, pick the first step from a full 24-direction fan, then
//!   grow step by step (3 field px per step) — at each step a fan
//!   of 13 headings around the current one is probed at three
//!   distances ahead, the heading covering the most residual
//!   darkness wins, biased toward the contour direction (weighted
//!   by coherence) and toward going straight; every drawn segment
//!   erases the residual under it (a radius-2 stamp, strength
//!   0.50), so later lines go where the darkness is still
//!   unexplained;
//! - a seed that cannot grow (an isolated speck whose best first
//!   step scores under 0.10, or a border seed whose first step
//!   leaves the field) still gets its stamp erased — otherwise the
//!   argmax would return it forever (a real bug in the prototype's
//!   first version, fixed there and kept fixed here);
//! - the polylines, scaled back to full resolution, are rasterized
//!   as capsules of value 0.85 ink; the output is `1 - ink` per
//!   channel (covered pixels are 0.15 grey), blended with the
//!   source by `Mix`.
//!
//! Scale rule: the working field is the frame decimated by 2 per
//! axis, so its long side is about half the frame's (rounded up);
//! an axis shorter than 4 px is worked at full resolution instead,
//! so the growth margin (one field pixel inside the border) still
//! exists. All distances (step 3, probes, stamp) are in field
//! pixels, exactly the prototype's constants.
//!
//! Parameter mapping: `Density` scales the prototype's line budget
//! (2400 lines), `Max Length` scales its per-line step budget (60
//! steps), `Pen Width` is the rasterized pen width in full-res
//! pixels (the prototype's 2), `Directionality` scales the
//! structure-tensor bias (100% is the prototype's coefficients,
//! 0% probes residual darkness only), `Mix` is the effect strength
//! in percent (100 is the pure sketch, 0 the identity — note track
//! 26's Mix runs the other way; here the default must be the
//! sketch).
//!
//! Determinism: the greedy loop is sequential; every argmax scans
//! in row-major order and keeps the first maximum (strict `>`),
//! exactly the prototype's tie behaviour; the transcendentals are
//! `ae_detmath`'s (no libm), the rest is f64 arithmetic in a fixed
//! order. The render does not depend on the worker count.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN
//! is 0; alpha clipped to 0..1).

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};

/// Step length of one growth step, in field pixels (the
/// prototype's `step`).
const STEP: f64 = 3.0;

/// Line budget at Density 1 (the prototype's `max_lines`).
const BASE_MAX_LINES: u32 = 2400;

/// Per-line step budget at Max Length 1 (the prototype's
/// `max_steps`).
const BASE_MAX_STEPS: u32 = 60;

/// Lines stop being seeded once the darkest residual falls below
/// this (the prototype's `start_thresh`).
const START_THRESH: f64 = 0.30;

/// A heading (or a first step) must score above this to be taken
/// (the prototype's `min_score`).
const MIN_SCORE: f64 = 0.10;

/// Residual erased per stamp application (the prototype's
/// `erase`).
const ERASE: f64 = 0.50;

/// Ink value of a drawn line (the prototype's `draw_polylines`
/// value for this mode).
const INK_VALUE: f64 = 0.85;

/// Sigma of the full-res darkness blur (the prototype's
/// `darkness_field(..., blur=1.0)`).
const DARK_BLUR_SIGMA: f64 = 1.0;

/// Sigma of the residual blur at field resolution (the prototype's
/// `gaussian_filter(dark, 0.8)`).
const RESID_BLUR_SIGMA: f64 = 0.8;

/// Sigma of the structure tensor's smoothing (the prototype's
/// `_structure_tensor(..., sigma=2.0)`).
const TENSOR_SIGMA: f64 = 2.0;

/// Probe distances ahead, in multiples of the step (the
/// prototype's `probe_t`), and their weights (`probe_w`).
const PROBE_T: [f64; 3] = [0.7, 1.4, 2.1];
const PROBE_W: [f64; 3] = [0.45, 0.33, 0.22];

/// Largest Density.
pub const MAX_DENSITY: f32 = 10.0;

/// The slider's range end for Density (larger values can be typed in).
pub const SLIDER_MAX_DENSITY: f32 = 3.0;

/// Smallest Density.
pub const MIN_DENSITY: f32 = 0.0;

/// Largest Max Length scale.
pub const MAX_LENGTH_SCALE: f32 = 10.0;

/// The slider's range end for Length Scale (larger values can be typed in).
pub const SLIDER_MAX_LENGTH_SCALE: f32 = 4.0;

/// Smallest Max Length scale.
pub const MIN_LENGTH_SCALE: f32 = 0.0;

/// Pen width range in full-res pixels.
pub const MIN_PEN_WIDTH: f32 = 0.0;

/// Pen width range in full-res pixels.
pub const MAX_PEN_WIDTH: f32 = 20.0;

/// The slider's range end for Pen Width (larger values can be typed in).
pub const SLIDER_MAX_PEN_WIDTH: f32 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Line budget scale (1 = the prototype's 2400 lines).
    pub density: f32,
    /// Per-line length scale (1 = the prototype's 60 steps).
    pub max_length: f32,
    /// Pen width in full-res pixels.
    pub pen_width: f32,
    /// Structure-tensor bias, percent (100 = the prototype's).
    pub directionality: f32,
    /// Effect strength, percent: 100 is the pure sketch (the
    /// prototype's look), 0 is the identity.
    pub mix: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            density: 1.0,
            max_length: 1.0,
            pen_width: 2.0,
            directionality: 100.0,
            mix: 100.0,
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
            density: keep(self.density, MIN_DENSITY, MAX_DENSITY, d.density),
            max_length: keep(
                self.max_length,
                MIN_LENGTH_SCALE,
                MAX_LENGTH_SCALE,
                d.max_length,
            ),
            pen_width: keep(self.pen_width, MIN_PEN_WIDTH, MAX_PEN_WIDTH, d.pen_width),
            directionality: keep(self.directionality, 0.0, 100.0, d.directionality),
            mix: keep(self.mix, 0.0, 100.0, d.mix),
        }
    }
}

// ---------------------------------------------------------------------------
// Small deterministic helpers

/// Round to the nearest integer, halves to even (numpy's `round`,
/// which the prototype applies to its erase positions).
fn round_half_even(x: f64) -> i64 {
    let f = x.floor();
    let d = x - f;
    if d < 0.5 {
        f as i64
    } else if d > 0.5 {
        f as i64 + 1
    } else if (f as i64) % 2 == 0 {
        f as i64
    } else {
        f as i64 + 1
    }
}

/// scipy.ndimage's `reflect` boundary: index -1 is pixel 0, -2 is
/// pixel 1, index n is pixel n-1 (reflection about the edge pixel).
fn reflect_index(i: i64, n: i64) -> usize {
    let period = 2 * n;
    let mut m = i % period;
    if m < 0 {
        m += period;
    }
    if m >= n {
        m = period - 1 - m;
    }
    m as usize
}

/// scipy's 1-D Gaussian kernel: radius `int(4 * sigma + 0.5)`,
/// weights `exp(-0.5 * (d / sigma)^2)`, normalized.
fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as i64;
    let mut k: Vec<f64> = (0..=2 * radius)
        .map(|i| {
            let d = (i - radius) as f64;
            ae_detmath::exp(-0.5 * d * d / (sigma * sigma))
        })
        .collect();
    let sum: f64 = k.iter().sum();
    for v in &mut k {
        *v /= sum;
    }
    k
}

/// Separable Gaussian blur of an `w` x `h` f64 field, scipy
/// `gaussian_filter` semantics (reflect boundary, fixed order).
fn gaussian_blur(field: &[f64], w: usize, h: usize, sigma: f64) -> Vec<f64> {
    let kernel = gaussian_kernel(sigma);
    let radius = (kernel.len() / 2) as i64;
    let (nw, nh) = (w as i64, h as i64);
    let mut tmp = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f64;
            for (i, &k) in kernel.iter().enumerate() {
                let sx = reflect_index(x as i64 + i as i64 - radius, nw);
                acc += k * field[y * w + sx];
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f64;
            for (i, &k) in kernel.iter().enumerate() {
                let sy = reflect_index(y as i64 + i as i64 - radius, nh);
                acc += k * tmp[sy * w + x];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Bilinear sample of an `w` x `h` field at `(y, x)` in pixel-index
/// coordinates (scipy `map_coordinates` order 1, mode 'nearest':
/// coordinates clamp to the border).
fn sample_bilinear(field: &[f64], w: usize, h: usize, y: f64, x: f64) -> f64 {
    let cy = y.clamp(0.0, (h - 1) as f64);
    let cx = x.clamp(0.0, (w - 1) as f64);
    let y0 = cy.floor() as usize;
    let x0 = cx.floor() as usize;
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let ty = cy - y0 as f64;
    let tx = cx - x0 as f64;
    let top = field[y0 * w + x0] * (1.0 - tx) + field[y0 * w + x1] * tx;
    let bot = field[y1 * w + x0] * (1.0 - tx) + field[y1 * w + x1] * tx;
    top * (1.0 - ty) + bot * ty
}

// ---------------------------------------------------------------------------
// Field construction

/// Per-axis decimation factor: 2, or 1 on an axis shorter than 4
/// px (see the module docs' scale rule).
fn axis_ds(n: usize) -> usize {
    if n >= 4 {
        2
    } else {
        1
    }
}

/// The working fields at field resolution: the residual darkness,
/// the structure tensor's contour axis (radians, modulo pi) and
/// coherence, plus the per-axis decimation factors.
struct Fields {
    resid: Vec<f64>,
    axis: Vec<f64>,
    coh: Vec<f64>,
    fw: usize,
    fh: usize,
    ds_x: usize,
    ds_y: usize,
}

fn build_fields(clean: &Image) -> Fields {
    let (w, h) = (clean.width, clean.height);
    // Full-res darkness: 1 - Rec.601 luminance, blurred, clipped
    // (the prototype's darkness_field with blur = 1.0).
    let lum: Vec<f64> = clean
        .pixels
        .iter()
        .map(|p| 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64)
        .collect();
    let dark_full: Vec<f64> = gaussian_blur(
        &lum.iter().map(|l| 1.0 - l).collect::<Vec<_>>(),
        w,
        h,
        DARK_BLUR_SIGMA,
    )
    .iter()
    .map(|v| v.clamp(0.0, 1.0))
    .collect();
    // Decimate per axis.
    let ds_x = axis_ds(w);
    let ds_y = axis_ds(h);
    let fw = (w + ds_x - 1) / ds_x;
    let fh = (h + ds_y - 1) / ds_y;
    let mut dark = vec![0.0f64; fw * fh];
    for y in 0..fh {
        for x in 0..fw {
            dark[y * fw + x] = dark_full[(y * ds_y) * w + x * ds_x];
        }
    }
    let resid = gaussian_blur(&dark, fw, fh, RESID_BLUR_SIGMA);
    // Structure tensor of the (unblurred) field, numpy-gradient
    // semantics: central differences inside, one-sided at borders.
    let grad = |vertical: bool| -> Vec<f64> {
        let mut g = vec![0.0f64; fw * fh];
        for y in 0..fh {
            for x in 0..fw {
                g[y * fw + x] = if vertical {
                    if fh == 1 {
                        0.0
                    } else if y == 0 {
                        dark[fw + x] - dark[x]
                    } else if y == fh - 1 {
                        dark[y * fw + x] - dark[(y - 1) * fw + x]
                    } else {
                        (dark[(y + 1) * fw + x] - dark[(y - 1) * fw + x]) / 2.0
                    }
                } else if fw == 1 {
                    0.0
                } else if x == 0 {
                    dark[y * fw + 1] - dark[y * fw]
                } else if x == fw - 1 {
                    dark[y * fw + x] - dark[y * fw + x - 1]
                } else {
                    (dark[y * fw + x + 1] - dark[y * fw + x - 1]) / 2.0
                };
            }
        }
        g
    };
    let gy = grad(true);
    let gx = grad(false);
    let jxx = gaussian_blur(
        &gx.iter().zip(&gx).map(|(a, b)| a * b).collect::<Vec<_>>(),
        fw,
        fh,
        TENSOR_SIGMA,
    );
    let jxy = gaussian_blur(
        &gx.iter().zip(&gy).map(|(a, b)| a * b).collect::<Vec<_>>(),
        fw,
        fh,
        TENSOR_SIGMA,
    );
    let jyy = gaussian_blur(
        &gy.iter().zip(&gy).map(|(a, b)| a * b).collect::<Vec<_>>(),
        fw,
        fh,
        TENSOR_SIGMA,
    );
    let mut axis = vec![0.0f64; fw * fh];
    let mut coh = vec![0.0f64; fw * fh];
    for i in 0..fw * fh {
        let theta = 0.5 * ae_detmath::atan2(2.0 * jxy[i], jxx[i] - jyy[i]);
        axis[i] = theta + std::f64::consts::FRAC_PI_2;
        let trace = jxx[i] + jyy[i];
        let tmp = ((jxx[i] - jyy[i]).powi(2) + 4.0 * jxy[i] * jxy[i])
            .max(0.0)
            .sqrt();
        coh[i] = if trace > 1e-12 {
            (tmp / (trace + 1e-12)).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    Fields {
        resid,
        axis,
        coh,
        fw,
        fh,
        ds_x,
        ds_y,
    }
}

// ---------------------------------------------------------------------------
// The greedy line growth

/// The erase stamp: offsets with `dx^2 + dy^2 <= 5` and weights
/// `exp(-r^2 / 3)` (the prototype's stamp).
fn erase_stamp() -> Vec<(i64, i64, f64)> {
    let mut v = Vec::with_capacity(21);
    for dy in -2i64..=2 {
        for dx in -2i64..=2 {
            let r2 = dx * dx + dy * dy;
            if r2 <= 5 {
                v.push((dy, dx, ae_detmath::exp(-(r2 as f64) / 3.0)));
            }
        }
    }
    v
}

/// Erase one stamp centred at field pixel `(y, x)`, clamping the
/// result at 0 immediately (the prototype's speck / failed-seed
/// path, `np.maximum(resid - erase * w, 0)`).
fn stamp_erase(resid: &mut [f64], fw: usize, fh: usize, y: i64, x: i64, stamp: &[(i64, i64, f64)]) {
    for &(dy, dx, wgt) in stamp {
        let yy = (y + dy).clamp(0, fh as i64 - 1) as usize;
        let xx = (x + dx).clamp(0, fw as i64 - 1) as usize;
        let idx = yy * fw + xx;
        resid[idx] = (resid[idx] - ERASE * wgt).max(0.0);
    }
}

/// Erase along the segment `pos -> new` (the prototype's
/// `subtract.at` over 4 sample points, clipped at 0 once the whole
/// segment is applied).
fn segment_erase(
    resid: &mut [f64],
    fw: usize,
    fh: usize,
    pos: (f64, f64),
    new: (f64, f64),
    stamp: &[(i64, i64, f64)],
    touched: &mut Vec<usize>,
) {
    touched.clear();
    for k in 0..4 {
        let t = k as f64 / 3.0;
        let sy = pos.0 + t * (new.0 - pos.0);
        let sx = pos.1 + t * (new.1 - pos.1);
        let by = round_half_even(sy);
        let bx = round_half_even(sx);
        for &(dy, dx, wgt) in stamp {
            let yy = (by + dy).clamp(0, fh as i64 - 1) as usize;
            let xx = (bx + dx).clamp(0, fw as i64 - 1) as usize;
            let idx = yy * fw + xx;
            resid[idx] -= ERASE * wgt;
            touched.push(idx);
        }
    }
    for &idx in touched.iter() {
        if resid[idx] < 0.0 {
            resid[idx] = 0.0;
        }
    }
}

const SEED_TILE_SIZE: usize = 16;

#[derive(Clone, Copy)]
struct SeedTileMax {
    index: usize,
    value: f64,
    dirty: bool,
}

/// Lazily maintained maxima for residual tiles. Ties are resolved by
/// the global row-major index, matching the original full scan.
struct SeedMaxCache {
    tiles: Vec<SeedTileMax>,
    tiles_w: usize,
    fw: usize,
    fh: usize,
}

impl SeedMaxCache {
    fn new(resid: &[f64], fw: usize, fh: usize) -> Self {
        let tiles_w = fw.div_ceil(SEED_TILE_SIZE);
        let tiles_h = fh.div_ceil(SEED_TILE_SIZE);
        let mut cache = Self {
            tiles: vec![
                SeedTileMax {
                    index: 0,
                    value: f64::NEG_INFINITY,
                    dirty: true,
                };
                tiles_w * tiles_h
            ],
            tiles_w,
            fw,
            fh,
        };
        for tile in 0..cache.tiles.len() {
            cache.recompute_tile(resid, tile);
        }
        cache
    }

    fn tile_for_index(&self, index: usize) -> usize {
        let y = index / self.fw;
        let x = index % self.fw;
        (y / SEED_TILE_SIZE) * self.tiles_w + x / SEED_TILE_SIZE
    }

    fn mark_dirty(&mut self, index: usize) {
        let tile = self.tile_for_index(index);
        self.tiles[tile].dirty = true;
    }

    fn recompute_tile(&mut self, resid: &[f64], tile: usize) {
        let tile_y = tile / self.tiles_w;
        let tile_x = tile % self.tiles_w;
        let y0 = tile_y * SEED_TILE_SIZE;
        let x0 = tile_x * SEED_TILE_SIZE;
        let y1 = (y0 + SEED_TILE_SIZE).min(self.fh);
        let x1 = (x0 + SEED_TILE_SIZE).min(self.fw);
        let mut best_index = y0 * self.fw + x0;
        let mut best_value = f64::NEG_INFINITY;
        for y in y0..y1 {
            for x in x0..x1 {
                let index = y * self.fw + x;
                let value = resid[index];
                if value > best_value {
                    best_value = value;
                    best_index = index;
                }
            }
        }
        self.tiles[tile] = SeedTileMax {
            index: best_index,
            value: best_value,
            dirty: false,
        };
    }

    fn find_max(&mut self, resid: &[f64]) -> (usize, f64) {
        for tile in 0..self.tiles.len() {
            if self.tiles[tile].dirty {
                self.recompute_tile(resid, tile);
            }
        }
        let (mut best_index, mut best_value) = (0, f64::NEG_INFINITY);
        for tile in &self.tiles {
            if tile.value > best_value || (tile.value == best_value && tile.index < best_index) {
                best_index = tile.index;
                best_value = tile.value;
            }
        }
        (best_index, best_value)
    }
}

/// Probe score of heading `a` from `pos`: the weighted residual
/// sampled at the three probe distances ahead.
fn probe_score(resid: &[f64], fw: usize, fh: usize, pos: (f64, f64), sin: f64, cos: f64) -> f64 {
    let mut s = 0.0f64;
    for k in 0..3 {
        let t = PROBE_T[k] * STEP;
        s += PROBE_W[k] * sample_bilinear(resid, fw, fh, pos.0 + t * sin, pos.1 + t * cos);
    }
    s
}

/// Grow all lines on the fields; returns polylines in full-res
/// `(x, y)` coordinates.
fn grow_lines(f: &mut Fields, s: &Settings) -> Vec<Vec<(f64, f64)>> {
    let (fw, fh) = (f.fw, f.fh);
    let dir = s.directionality as f64 / 100.0;
    let max_lines = (BASE_MAX_LINES as f64 * s.density as f64).round() as usize;
    let max_steps = ((BASE_MAX_STEPS as f64 * s.max_length as f64).round() as usize).max(1);
    let stamp = erase_stamp();
    // Continuation fan: linspace(-65, 65, 13) degrees, and the
    // first-step fan: 0, 15, ..., 345 degrees.
    let fan: Vec<f64> = (0..13)
        .map(|i| (-65.0 + (130.0 / 12.0) * i as f64) * std::f64::consts::PI / 180.0)
        .collect();
    let fan_max = 65.0 * std::f64::consts::PI / 180.0;
    let fan0: Vec<f64> = (0..24)
        .map(|i| (15.0 * i as f64) * std::f64::consts::PI / 180.0)
        .collect();
    let mut polylines: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut touched: Vec<usize> = Vec::with_capacity(4 * 21);
    let mut seed_max = SeedMaxCache::new(&f.resid, fw, fh);

    for _ in 0..max_lines {
        // Seed: the darkest remaining pixel (first maximum in
        // row-major order, as np.argmax).
        let (seed, seed_v) = seed_max.find_max(&f.resid);
        if seed_v < START_THRESH {
            break;
        }
        let (y0, x0) = ((seed / fw) as i64, (seed % fw) as i64);
        let mut pos = (y0 as f64, x0 as f64);
        let mut pts: Vec<(f64, f64)> = vec![pos];

        // First step: full fan, strong tensor bias.
        let ax = sample_bilinear(&f.axis, fw, fh, pos.0, pos.1);
        let co = sample_bilinear(&f.coh, fw, fh, pos.0, pos.1);
        let (sin_ax, cos_ax) = ae_detmath::sin_cos(ax);
        let (mut best_s, mut best_a) = (-1.0e9f64, 0.0f64);
        for &a in &fan0 {
            let (sin, cos) = ae_detmath::sin_cos(a);
            let mut sc = probe_score(&f.resid, fw, fh, pos, sin, cos);
            let align = cos * cos_ax + sin * sin_ax;
            sc *= 0.55 + 0.9 * dir * co * align * align;
            if sc > best_s {
                best_s = sc;
                best_a = a;
            }
        }
        if best_s < MIN_SCORE {
            // Isolated dark speck: erase a stamp so it is not
            // reseeded forever.
            stamp_erase(&mut f.resid, fw, fh, y0, x0, &stamp);
            for &(dy, dx, _) in &stamp {
                let yy = (y0 + dy).clamp(0, fh as i64 - 1) as usize;
                let xx = (x0 + dx).clamp(0, fw as i64 - 1) as usize;
                seed_max.mark_dirty(yy * fw + xx);
            }
            continue;
        }
        let mut heading = best_a;

        for _step in 0..max_steps {
            let (sin, cos) = ae_detmath::sin_cos(heading);
            let new = (pos.0 + STEP * sin, pos.1 + STEP * cos);
            if !(1.0 <= new.0 && new.0 < (fh - 1) as f64 && 1.0 <= new.1 && new.1 < (fw - 1) as f64)
            {
                break;
            }
            segment_erase(&mut f.resid, fw, fh, pos, new, &stamp, &mut touched);
            for &index in &touched {
                seed_max.mark_dirty(index);
            }
            pos = new;
            pts.push(pos);

            // Next heading: continuation fan around the current one.
            let ax = sample_bilinear(&f.axis, fw, fh, pos.0, pos.1);
            let co = sample_bilinear(&f.coh, fw, fh, pos.0, pos.1);
            let (sin_ax, cos_ax) = ae_detmath::sin_cos(ax);
            let (mut bs, mut ba) = (-1.0e9f64, heading);
            for &fa in &fan {
                let a = heading + fa;
                let (sin, cos) = ae_detmath::sin_cos(a);
                let mut sc = probe_score(&f.resid, fw, fh, pos, sin, cos);
                let align = cos * cos_ax + sin * sin_ax;
                sc *= 0.6 + 0.8 * dir * co * align * align;
                sc -= 0.10 * fa.abs() / fan_max;
                if sc > bs {
                    bs = sc;
                    ba = a;
                }
            }
            if bs < MIN_SCORE {
                break;
            }
            heading = ba;
        }

        if pts.len() >= 2 {
            polylines.push(
                pts.iter()
                    .map(|&(py, px)| (px * f.ds_x as f64, py * f.ds_y as f64))
                    .collect(),
            );
        } else {
            // The seed could not grow even one step (e.g. it sits at
            // the border and its best heading points outward) and
            // nothing was erased along a segment: erase a stamp at
            // the seed itself, otherwise it would be reseeded
            // forever.
            stamp_erase(&mut f.resid, fw, fh, y0, x0, &stamp);
            for &(dy, dx, _) in &stamp {
                let yy = (y0 + dy).clamp(0, fh as i64 - 1) as usize;
                let xx = (x0 + dx).clamp(0, fw as i64 - 1) as usize;
                seed_max.mark_dirty(yy * fw + xx);
            }
        }
    }
    polylines
}

// ---------------------------------------------------------------------------
// Rasterization

/// Distance from point `p` to the segment `a -> b`.
fn point_segment_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (ex, ey) = (a.0 + t * dx - p.0, a.1 + t * dy - p.1);
    (ex * ex + ey * ey).sqrt()
}

/// Rasterize the polylines into an ink field (0.85 where a line
/// covers the pixel centre, 0 elsewhere). Each segment is drawn as
/// a capsule of radius `pen_width / 2`; a 1-px spine is always
/// stamped along the segment so a sub-pixel pen still leaves a
/// connected line (at the prototype's width 2 the spine is inside
/// the capsule anyway).
fn rasterize(polylines: &[Vec<(f64, f64)>], w: usize, h: usize, pen_width: f64) -> Vec<f32> {
    let mut ink = vec![0.0f32; w * h];
    // PIL's wide line covers a little less than the full capsule of
    // radius width / 2 (its polygon fill drops the outermost
    // half-covered centres); 0.93 of the radius matches the
    // prototype's ink coverage on the test images.
    let radius = pen_width / 2.0 * 0.93;
    let ink_v = INK_VALUE as f32;
    for line in polylines {
        for seg in line.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            let x_lo = ((a.0.min(b.0) - radius).floor() as i64).max(0);
            let x_hi = ((a.0.max(b.0) + radius).ceil() as i64).min(w as i64 - 1);
            let y_lo = ((a.1.min(b.1) - radius).floor() as i64).max(0);
            let y_hi = ((a.1.max(b.1) + radius).ceil() as i64).min(h as i64 - 1);
            for py in y_lo..=y_hi {
                for px in x_lo..=x_hi {
                    let d = point_segment_distance((px as f64, py as f64), a, b);
                    if d <= radius {
                        let idx = py as usize * w + px as usize;
                        if ink[idx] < ink_v {
                            ink[idx] = ink_v;
                        }
                    }
                }
            }
            // Spine: sample the segment densely and stamp the
            // nearest pixel.
            let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
            let n = (len / 0.5).ceil() as usize;
            for i in 0..=n {
                let t = if n == 0 { 0.0 } else { i as f64 / n as f64 };
                let px = round_half_even(a.0 + t * (b.0 - a.0));
                let py = round_half_even(a.1 + t * (b.1 - a.1));
                if (0..w as i64).contains(&px) && (0..h as i64).contains(&py) {
                    let idx = py as usize * w + px as usize;
                    if ink[idx] < ink_v {
                        ink[idx] = ink_v;
                    }
                }
            }
        }
    }
    ink
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    render_with_workers(settings, input, 1)
}

/// `region` of the result. The line layout depends on the whole
/// frame, so the whole input is rendered and cropped: equal to the
/// same pixels of [`render`].
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

/// The greedy growth is sequential, so the worker count changes
/// nothing; the parameter exists for symmetry with the other tracks
/// (and their worker-independence test).
pub fn render_with_workers(settings: Settings, input: &Image, _workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    // Finite values first (NaN is 0); alpha clipped to 0..1, colour kept.
    let clean = Image::new(
        w,
        h,
        input
            .pixels
            .iter()
            .map(|p| {
                [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    sanitize(p[3], 0.0, 1.0, 0.0),
                ]
            })
            .collect(),
    );
    // Mix at 0% is the identity, exactly.
    if s.mix <= 0.0 {
        return clean;
    }
    let mut fields = build_fields(&clean);
    let polylines = grow_lines(&mut fields, &s);
    let ink = rasterize(&polylines, w, h, s.pen_width as f64);
    let m = s.mix as f64 / 100.0;
    let mut pixels = clean.pixels.clone();
    for (i, p) in pixels.iter_mut().enumerate() {
        let g = (1.0 - ink[i] as f64) as f32;
        for c in 0..3 {
            p[c] = (p[c] as f64 * (1.0 - m) + g as f64 * m) as f32;
        }
    }
    Image::new(w, h, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_scan_max(resid: &[f64]) -> (usize, f64) {
        let (mut best_index, mut best_value) = (0, f64::NEG_INFINITY);
        for (index, &value) in resid.iter().enumerate() {
            if value > best_value {
                best_index = index;
                best_value = value;
            }
        }
        (best_index, best_value)
    }

    #[test]
    fn seed_tile_max_matches_row_major_scan_after_dirty_updates() {
        for (fw, fh) in [(35, 19), (7, 3), (16, 33)] {
            let mut resid = vec![f64::NAN; fw * fh];
            let mut cache = SeedMaxCache::new(&resid, fw, fh);
            assert_eq!(cache.find_max(&resid), full_scan_max(&resid));

            // Equal maxima straddle tile boundaries; lowest global
            // row-major index must win, including on partial tiles.
            let first = 15.min(fh - 1) * fw + 15.min(fw - 1);
            let second = 16.min(fh - 1) * fw;
            for index in [second, first] {
                resid[index] = 0.75;
                cache.mark_dirty(index);
                assert_eq!(cache.find_max(&resid), full_scan_max(&resid));
            }

            // Repeated dirty marks model border-clamped stamp writes.
            resid[first] = 0.25;
            for _ in 0..3 {
                cache.mark_dirty(first);
            }
            assert_eq!(cache.find_max(&resid), full_scan_max(&resid));

            // Clearing the maxima restores all-NaN behavior: index 0
            // and negative infinity, as in the original strict-`>` scan.
            resid[first] = f64::NAN;
            resid[second] = f64::NAN;
            cache.mark_dirty(first);
            cache.mark_dirty(second);
            assert_eq!(cache.find_max(&resid), full_scan_max(&resid));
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

    #[test]
    fn range_ends_render_finite() {
        let img = image(48, 32, |x, y| {
            [
                ((x * 7 + y * 3) % 11) as f32 / 10.0,
                x as f32 / 47.0,
                y as f32 / 31.0,
                1.0,
            ]
        });
        // no lines: blank paper
        let blank = render(
            Settings {
                density: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(blank
            .pixels
            .iter()
            .all(|p| p[0] == 1.0 && p[1] == 1.0 && p[2] == 1.0));
        for s in [
            Settings {
                max_length: 0.0,
                pen_width: 0.0,
                ..Settings::default()
            },
            Settings {
                density: MAX_DENSITY,
                max_length: MAX_LENGTH_SCALE,
                pen_width: MAX_PEN_WIDTH,
                ..Settings::default()
            },
        ] {
            assert!(render(s, &img)
                .pixels
                .iter()
                .flatten()
                .all(|v| v.is_finite()));
        }
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = image(1920, 1080, |x, y| {
            [
                ((x ^ y) % 256) as f32 / 255.0,
                x as f32 / 1919.0,
                y as f32 / 1079.0,
                1.0,
            ]
        });
        for s in [
            Settings::default(),
            Settings {
                density: MAX_DENSITY,
                max_length: MAX_LENGTH_SCALE,
                pen_width: MAX_PEN_WIDTH,
                ..Settings::default()
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!("ZZ {s:?} {:.0}ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.density, 1.0);
        assert_eq!(d.max_length, 1.0);
        assert_eq!(d.pen_width, 2.0);
        assert_eq!(d.directionality, 100.0);
        assert_eq!(d.mix, 100.0);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            density: 99.0,
            max_length: -1.0,
            pen_width: 99.0,
            directionality: -4.0,
            mix: 250.0,
        }
        .sanitized();
        assert_eq!(s.density, MAX_DENSITY);
        assert_eq!(s.max_length, MIN_LENGTH_SCALE);
        assert_eq!(s.pen_width, MAX_PEN_WIDTH);
        assert_eq!(s.directionality, 0.0);
        assert_eq!(s.mix, 100.0);
        let s = Settings {
            density: f32::NAN,
            max_length: f32::INFINITY,
            pen_width: f32::NAN,
            directionality: f32::NEG_INFINITY,
            mix: f32::NAN,
        }
        .sanitized();
        assert_eq!(s, Settings::default());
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
    fn white_image_stays_white() {
        // No darkness anywhere: the residual maximum starts below
        // the seeding threshold, so no line is ever drawn and the
        // paper stays white.
        let img = Image::new(64, 48, vec![[1.0, 1.0, 1.0, 1.0]; 64 * 48]);
        let out = render(Settings::default(), &img);
        assert_eq!(out, img);
    }

    #[test]
    fn black_image_is_dense_with_lines() {
        // An all-black frame: lines must be laid across the whole
        // picture, so most pixels end up covered by ink (0.15) and
        // the mean is far below the white paper value.
        let img = Image::new(96, 64, vec![[0.0, 0.0, 0.0, 1.0]; 96 * 64]);
        let out = render(Settings::default(), &img);
        let covered = out
            .pixels
            .iter()
            .filter(|p| (p[0] - 0.15).abs() < 0.01)
            .count();
        // The erase stamp's footprint is much wider than the pen,
        // so seeding stops (residual < 0.30) long before the paper
        // is fully inked: about a fifth of an all-black frame this
        // size ends up covered (the Python prototype: ~23%).
        assert!(
            covered as f64 > 0.15 * (96 * 64) as f64,
            "covered {covered} of {}",
            96 * 64
        );
        for p in &out.pixels {
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
            assert_eq!(p[3], 1.0);
        }
    }

    #[test]
    fn density_scales_the_line_count() {
        // A mid-dark image: higher Density must not produce fewer
        // covered pixels than lower Density.
        let img = image(80, 56, |x, y| {
            let v = if (x / 8 + y / 8) % 2 == 0 { 0.25 } else { 0.6 };
            [v, v, v, 1.0]
        });
        let covered = |s: Settings| render(s, &img).pixels.iter().filter(|p| p[0] < 0.5).count();
        let lo = covered(Settings {
            density: 0.2,
            ..Settings::default()
        });
        let hi = covered(Settings {
            density: 3.0,
            ..Settings::default()
        });
        assert!(hi >= lo, "lo {lo} hi {hi}");
        assert!(lo > 0);
    }

    #[test]
    fn deterministic_and_worker_independent() {
        let img = image(80, 56, |x, y| {
            let v = ((x * 7 + y * 13) % 11) as f32 / 10.0;
            [v, 1.0 - v, 0.5, 1.0]
        });
        let s = Settings::default();
        let one = render_with_workers(s, &img, 1);
        assert_eq!(render_with_workers(s, &img, 4), one);
        assert_eq!(render(s, &img), one);
    }

    #[test]
    fn alpha_is_never_touched() {
        let img = image(31, 21, |x, y| {
            let v = if (x * y) % 7 == 0 { 1.0 } else { 0.2 };
            [v, v, v, ((x + y) % 5) as f32 * 0.25]
        });
        let out = render(Settings::default(), &img);
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(p[3], q[3]);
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
    fn stamp_has_the_prototype_shape() {
        let stamp = erase_stamp();
        assert_eq!(stamp.len(), 21);
        // Centre weight 1, axis neighbours exp(-1/3), the r^2 = 5
        // ring exp(-5/3).
        let w = |dy: i64, dx: i64| {
            stamp
                .iter()
                .find(|&&(y, x, _)| y == dy && x == dx)
                .map(|&(_, _, v)| v)
        };
        assert_eq!(w(0, 0), Some(1.0));
        assert!(w(2, 2).is_none());
        let e1 = ae_detmath::exp(-1.0 / 3.0);
        assert_eq!(w(0, 1), Some(e1));
        let e5 = ae_detmath::exp(-5.0 / 3.0);
        assert_eq!(w(1, 2), Some(e5));
    }
}
