//! Stippling: weighted Voronoi stippling, the look of DrawingBotV3's
//! stippling Path Finding Modules, after Adrian Secord, "Weighted
//! Voronoi Stippling" (NPAR 2002). Dots are distributed with density
//! proportional to the image's darkness and relaxed by Lloyd's
//! algorithm (each dot moves to the darkness-weighted centroid of its
//! Voronoi cell); a dot's radius grows with the local darkness, so
//! dark masses are built from big dots and bright areas keep only a
//! whisper of small ones. A second, smaller set of dots is seeded
//! along strong luminance edges so outlines and facial features stay
//! crisp. Host independent (straight, normalized RGBA) so it can be
//! unit tested and previewed without After Effects.
//!
//! The pipeline is the approved Python prototype's
//! (`drawingbot_prototypes.py`, `stippling2`), computed on an
//! internal buffer that keeps the frame's aspect ratio at a long
//! side of [`BUFFER_LONG_SIDE`] (the Full Frame convention of track
//! 26), then drawn into the full-resolution output:
//! - the frame's luminance (Rec. 601, the prototype's weights) is
//!   resampled to the buffer (PIL-style triangle resampling) and
//!   turned into darkness `1 - luminance`, blurred with a Gaussian
//!   of sigma 1.0 at the prototype's reference size;
//! - `Points` dots are rejection-sampled with density
//!   `0.02 + 0.98 * darkness^1.15` (normalized by its maximum) from a
//!   fixed-seed `ae_detmath` SplitMix64 stream, then relaxed by 12
//!   Lloyd iterations: every buffer pixel is assigned to its exact
//!   nearest dot (uniform-grid bucket search, ties to the lowest dot
//!   index) and each dot moves to the centroid of its pixels weighted
//!   by `darkness + 0.02`;
//! - `Edge Points` dots are rejection-sampled against the Sobel
//!   magnitude of the buffer luminance (normalized, to the power
//!   1.5) and kept fixed;
//! - each main dot is drawn as a hard-edged disc of radius
//!   `(0.6 + 3.1 * darkness^Contrast)` prototype pixels, each edge
//!   dot `(0.75 + 0.8 * darkness)`, both scaled by `Dot Size` and by
//!   the frame's long side over the reference 1170, in ink of
//!   strength 0.88 on white paper.
//!
//! Differences from the prototype: it samples with numpy's PCG64
//! (here a SplitMix64 stream — same distributions, different exact
//! dot positions), and it assigns Lloyd pixels on a half-resolution
//! grid (here every buffer pixel, the finer quadrature). Its PIL
//! ellipses are reproduced by a pixel-centre disc test at radius
//! `r + 0.5`: PIL's bounding box is inclusive, so a PIL "disc of
//! radius r" covers about the area of an exact disc of radius
//! r + 0.5 (measured: 3.8x the exact area at r = 0.6, 1.3x at
//! r = 3.7) — without the half-pixel the render comes out about a
//! quarter short on ink. Overlaps still do not accumulate (the same
//! union of same-valued discs).
//!
//! Determinism: the RNG stream, the sampling order, the bucket
//! search (lexicographic `(distance^2, index)` comparison) and every
//! accumulation run in a fixed order, and the powers go through
//! `ae_detmath` (no libm). The render does not depend on the worker
//! count.
//!
//! Alpha (docs/alpha-contract.md): the colour is processed straight
//! and the alpha is passed through (values made finite first, NaN is
//! 0; alpha clipped to 0..1).

#![allow(clippy::needless_range_loop)]

use ae_detmath::SplitMix64;
pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};

/// Long side of the internal buffer. The buffer keeps the frame's
/// aspect ratio, so a 16:9 frame works at 640 x 360.
pub const BUFFER_LONG_SIDE: usize = 640;

/// Long side of the images the prototype's constants were tuned on
/// (the anime test stills, 1170 x 656). Disc radii are defined in
/// pixels at this size and scaled by the frame's long side over it,
/// which keeps the aggregate ink coverage — dot count is fixed,
/// dot area grows with the frame — roughly resolution independent.
const REF_LONG_SIDE: f64 = 1170.0;

/// Fixed seed of the sampling stream (the prototype's `seed=1`).
const FIXED_SEED: u64 = 1;

/// Density floor of the sampling density (the prototype's
/// `0.02 + 0.98 * dark^1.15`): even white keeps a 2% acceptance, so
/// bright areas still receive a sparse whisper of dots.
const DENSITY_FLOOR: f64 = 0.02;

/// Exponent of the sampling density.
const DENSITY_EXPONENT: f64 = 1.15;

/// Lloyd iterations (the prototype's 12).
const LLOYD_ITERATIONS: usize = 12;

/// Weight floor of the Lloyd centroids (the prototype's
/// `weights = dark + 0.02`).
const LLOYD_WEIGHT_FLOOR: f64 = 0.02;

/// Sigma of the darkness blur, in pixels at [`REF_LONG_SIDE`] (the
/// prototype's `gaussian_filter(dark, 1.0)`).
const DARKNESS_BLUR_SIGMA_REF: f64 = 1.0;

/// Radius of a main dot in the darkest area's complement: the
/// radius is `(RADIUS_BASE + RADIUS_SPAN * darkness^Contrast)`
/// pixels at [`REF_LONG_SIDE`] (the prototype's `0.60 + 3.1 * d^1.1`
/// at the default Contrast).
const RADIUS_BASE: f64 = 0.6;

/// See [`RADIUS_BASE`].
const RADIUS_SPAN: f64 = 3.1;

/// Radius of an edge dot: `(EDGE_RADIUS_BASE + EDGE_RADIUS_SPAN *
/// darkness)` pixels at [`REF_LONG_SIDE`] (the prototype's
/// `0.75 + 0.8 * d`).
const EDGE_RADIUS_BASE: f64 = 0.75;

/// See [`EDGE_RADIUS_BASE`].
const EDGE_RADIUS_SPAN: f64 = 0.8;

/// Exponent of the normalized Sobel magnitude the edge dots are
/// sampled against (the prototype's `mag^1.5`).
const EDGE_EXPONENT: f64 = 1.5;

/// Ink strength of one disc: paper grey is `1 - INK` inside a disc
/// (the prototype fills its ink canvas with 0.88).
const INK: f64 = 0.88;

/// Half-pixel added to every disc radius (in prototype pixels)
/// before scaling: PIL's ellipse bounding box is inclusive, so its
/// discs cover the area of an exact disc of radius `r + 0.5` (see
/// the module docs).
const DISC_INFLATION: f64 = 0.5;

/// Smallest Points (0 with no Edge Points leaves blank paper).
pub const MIN_POINTS: u32 = 0;

/// Largest Points.
pub const MAX_POINTS: u32 = 100_000;

/// The Points slider's range end (larger values can be typed in).
pub const SLIDER_MAX_POINTS: u32 = 40_000;

/// Largest Edge Points.
pub const MAX_EDGE_POINTS: u32 = 40_000;

/// The Edge Points slider's range end.
pub const SLIDER_MAX_EDGE_POINTS: u32 = 10_000;

/// Smallest Dot Size (0 draws no dots).
pub const MIN_DOT_SIZE: f32 = 0.0;

/// Largest Dot Size.
pub const MAX_DOT_SIZE: f32 = 10.0;

/// The Dot Size slider's range end.
pub const SLIDER_MAX_DOT_SIZE: f32 = 5.0;

/// Smallest Contrast (0: every dot has the base radius).
pub const MIN_CONTRAST: f32 = 0.0;

/// Largest Contrast.
pub const MAX_CONTRAST: f32 = 8.0;

/// The Contrast slider's range end.
pub const SLIDER_MAX_CONTRAST: f32 = 4.0;

/// Cap on the intermediate grid's long side in pixels (the frame is
/// resampled to the internal resolution anyway; beyond this the
/// intermediate only costs memory).
const MAX_GRID_LONG_SIDE: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Relaxed dots sampled ∝ darkness (the prototype's
    /// `n_points`).
    pub points: u32,
    /// Fixed dots seeded along strong edges (the prototype's
    /// `n_edge`).
    pub edge_points: u32,
    /// Disc radius scale.
    pub dot_size: f32,
    /// Exponent of the local darkness in the main dots' radius
    /// (the prototype's 1.1).
    pub contrast: f32,
    /// Blend toward the stippled image, percent: 0 is the identity,
    /// 100 is the pure stippling (the prototype's look).
    pub mix: f32,
}

impl Default for Settings {
    /// The plug-in's parameter defaults: the prototype's constants.
    fn default() -> Self {
        Self {
            points: 13_000,
            edge_points: 3_000,
            dot_size: 1.0,
            contrast: 1.1,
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
            points: self.points.clamp(MIN_POINTS, MAX_POINTS),
            edge_points: self.edge_points.min(MAX_EDGE_POINTS),
            dot_size: keep(self.dot_size, MIN_DOT_SIZE, MAX_DOT_SIZE, d.dot_size),
            contrast: keep(self.contrast, MIN_CONTRAST, MAX_CONTRAST, d.contrast),
            mix: keep(self.mix, 0.0, 100.0, d.mix),
        }
    }
}

// ---------------------------------------------------------------------------
// Small deterministic helpers (the house copies, as in track 26)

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

/// Rec. 601 luminance (the prototype's weights), f64.
fn luminance(p: [f64; 3]) -> f64 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

/// Bilinear sample of the frame at continuous position `(px, py)`,
/// where pixel `(x, y)` covers `[x, x+1) x [y, y+1)`; positions
/// outside the frame clamp to the edge.
fn sample_frame(pixels: &[[f32; 4]], w: usize, h: usize, px: f64, py: f64) -> [f64; 3] {
    let fx = px - 0.5;
    let fy = py - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let clamp_i = |v: f64, n: usize| (v as i64).clamp(0, n as i64 - 1) as usize;
    let (xa, xb) = (clamp_i(x0, w), clamp_i(x0 + 1.0, w));
    let (ya, yb) = (clamp_i(y0, h), clamp_i(y0 + 1.0, h));
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        let top = pixels[ya * w + xa][c] as f64 * (1.0 - tx) + pixels[ya * w + xb][c] as f64 * tx;
        let bot = pixels[yb * w + xa][c] as f64 * (1.0 - tx) + pixels[yb * w + xb][c] as f64 * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
    }
    out
}

/// Bilinear sample of a single-channel `iw` x `ih` image (same
/// convention as [`sample_frame`]).
fn sample_gray_rect(img: &[f64], iw: usize, ih: usize, px: f64, py: f64) -> f64 {
    let fx = px - 0.5;
    let fy = py - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let clamp_x = |v: f64| (v as i64).clamp(0, iw as i64 - 1) as usize;
    let clamp_y = |v: f64| (v as i64).clamp(0, ih as i64 - 1) as usize;
    let (xa, xb) = (clamp_x(x0), clamp_x(x0 + 1.0));
    let (ya, yb) = (clamp_y(y0), clamp_y(y0 + 1.0));
    let top = img[ya * iw + xa] * (1.0 - tx) + img[ya * iw + xb] * tx;
    let bot = img[yb * iw + xa] * (1.0 - tx) + img[yb * iw + xb] * tx;
    top * (1.0 - ty) + bot * ty
}

// ---------------------------------------------------------------------------
// PIL-style triangle resampling (Image.resize with BILINEAR)

/// Per-output-pixel `(input index, weight)` lists for one axis,
/// weights normalized to sum to 1 over the clipped window.
fn axis_weights(in_n: usize, out_n: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = in_n as f64 / out_n as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale;
    (0..out_n)
        .map(|o| {
            let center = (o as f64 + 0.5) * scale;
            let lo = (center - support - 0.5).ceil() as i64;
            let hi = (center + support - 0.5).floor() as i64;
            let mut v: Vec<(usize, f64)> = Vec::new();
            let mut sum = 0.0f64;
            for i in lo..=hi {
                if i < 0 || i >= in_n as i64 {
                    continue;
                }
                let wgt = 1.0 - ((i as f64 + 0.5 - center) / filter_scale).abs();
                if wgt > 0.0 {
                    v.push((i as usize, wgt));
                    sum += wgt;
                }
            }
            if sum > 0.0 {
                for e in &mut v {
                    e.1 /= sum;
                }
            }
            v
        })
        .collect()
}

/// Resample a single-channel `in_w` x `in_h` image to `out_w` x
/// `out_h` (horizontal pass, then vertical, as PIL does; on an axis
/// whose size does not change the weights collapse to one identity
/// tap).
fn resample_rect(src: &[f64], in_w: usize, in_h: usize, out_w: usize, out_h: usize) -> Vec<f64> {
    let wx = axis_weights(in_w, out_w);
    let mut tmp = vec![0.0f64; out_w * in_h];
    for y in 0..in_h {
        for (x, taps) in wx.iter().enumerate() {
            let mut acc = 0.0f64;
            for &(i, wgt) in taps {
                acc += wgt * src[y * in_w + i];
            }
            tmp[y * out_w + x] = acc;
        }
    }
    let wy = axis_weights(in_h, out_h);
    let mut out = vec![0.0f64; out_w * out_h];
    for (y, taps) in wy.iter().enumerate() {
        for &(i, wgt) in taps {
            for x in 0..out_w {
                out[y * out_w + x] += wgt * tmp[i * out_w + x];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The stippling core (internal resolution)

/// Internal buffer size: the frame's aspect ratio at
/// [`BUFFER_LONG_SIDE`] on the long side.
fn buffer_size(w: usize, h: usize) -> (usize, usize) {
    let scale = BUFFER_LONG_SIDE as f64 / w.max(h) as f64;
    let iw = ((w as f64 * scale).round() as usize).max(2);
    let ih = ((h as f64 * scale).round() as usize).max(2);
    (iw, ih)
}

/// Separable Gaussian blur of a single-channel image, scipy's
/// kernel (radius `4 * sigma`, rounded) and `reflect` boundary.
fn gaussian_blur(src: &[f64], iw: usize, ih: usize, sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 {
        return src.to_vec();
    }
    let radius = (4.0 * sigma + 0.5) as usize;
    let kernel: Vec<f64> = {
        let mut k: Vec<f64> = (0..=2 * radius)
            .map(|i| {
                let d = i as f64 - radius as f64;
                ae_detmath::exp(-0.5 * d * d / (sigma * sigma))
            })
            .collect();
        let sum: f64 = k.iter().sum();
        for v in &mut k {
            *v /= sum;
        }
        k
    };
    let (field, w, h) = (src, iw, ih);
    ae_plugin_kit::imaging::blur_reflected_f64(field, w, h, &kernel)
}

/// Sobel magnitude of the buffer luminance, normalized to a maximum
/// of 1 and raised to [`EDGE_EXPONENT`] (the prototype's edge field
/// for sampling). An all-flat luminance gives an all-zero field: a
/// maximum at the resampling's numerical-noise level (relative to
/// the luminance scale) counts as flat, so normalization never
/// amplifies rounding noise into fake edges.
fn edge_field(lum: &[f64], iw: usize, ih: usize) -> Vec<f64> {
    let (nw, nh) = (iw as i64, ih as i64);
    let at = |x: i64, y: i64| lum[reflect_index(y, nh) * iw + reflect_index(x, nw)];
    let mut mag = vec![0.0f64; iw * ih];
    let mut max = 0.0f64;
    for y in 0..ih {
        for x in 0..iw {
            let (x, y) = (x as i64, y as i64);
            let gx = -at(x - 1, y - 1) + at(x + 1, y - 1) - 2.0 * at(x - 1, y) + 2.0 * at(x + 1, y)
                - at(x - 1, y + 1)
                + at(x + 1, y + 1);
            let gy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                + at(x - 1, y + 1)
                + 2.0 * at(x, y + 1)
                + at(x + 1, y + 1);
            let m = (gx * gx + gy * gy).sqrt();
            mag[(y as usize) * iw + x as usize] = m;
            if m > max {
                max = m;
            }
        }
    }
    let lum_scale = lum.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
    if max > 1e-9 * (1.0 + lum_scale) {
        for v in &mut mag {
            *v = ae_detmath::pow((*v / max).clamp(0.0, 1.0), EDGE_EXPONENT);
        }
    } else {
        mag.iter_mut().for_each(|v| *v = 0.0);
    }
    mag
}

/// Rejection-sample `n` points (buffer "cover" coordinates: pixel
/// `(x, y)` covers `[x, x+1) x [y, y+1)`) with acceptance
/// probability `field` at the candidate's pixel. `field` must be in
/// 0..1 with a maximum of 1 for the sampling to terminate quickly;
/// after an unreachable-in-practice candidate cap the remaining
/// points fall back to plain uniform samples, so the count is
/// always honoured.
fn rejection_sample(
    rng: &mut SplitMix64,
    n: usize,
    field: &[f64],
    iw: usize,
    ih: usize,
) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(n);
    let cap = n.saturating_mul(4096).saturating_add(1024);
    let mut drawn = 0usize;
    while pts.len() < n && drawn < cap {
        drawn += 1;
        let x = rng.next_f64() * iw as f64;
        let y = rng.next_f64() * ih as f64;
        let a = rng.next_f64();
        let px = (x as usize).min(iw - 1);
        let py = (y as usize).min(ih - 1);
        if a < field[py * iw + px] {
            pts.push([x, y]);
        }
    }
    while pts.len() < n {
        pts.push([rng.next_f64() * iw as f64, rng.next_f64() * ih as f64]);
    }
    pts
}

/// Exact nearest dot of `(qx, qy)` among `points`, bucketed into a
/// uniform grid of square `cell` buckets (`bw` x `bh`). Rings of
/// buckets expand outward until every unsearched bucket is provably
/// farther than the best distance found; comparisons are
/// lexicographic in `(distance^2, index)`, so the result does not
/// depend on the scan order.
fn nearest_point(
    buckets: &[Vec<u32>],
    bw: usize,
    bh: usize,
    cell: f64,
    points: &[[f64; 2]],
    qx: f64,
    qy: f64,
) -> usize {
    let bx = ((qx / cell) as usize).min(bw - 1) as i64;
    let by = ((qy / cell) as usize).min(bh - 1) as i64;
    let mut best_d2 = f64::INFINITY;
    let mut best_i = usize::MAX;
    let max_ring = bw.max(bh) as i64;
    let mut ring = 0i64;
    loop {
        for byy in (by - ring)..=(by + ring) {
            for bxx in (bx - ring)..=(bx + ring) {
                if (bxx - bx).abs() != ring && (byy - by).abs() != ring {
                    continue; // interior of the ring square: searched
                }
                if bxx < 0 || byy < 0 || bxx >= bw as i64 || byy >= bh as i64 {
                    continue;
                }
                for &pi in &buckets[byy as usize * bw + bxx as usize] {
                    let dx = points[pi as usize][0] - qx;
                    let dy = points[pi as usize][1] - qy;
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 || (d2 == best_d2 && (pi as usize) < best_i) {
                        best_d2 = d2;
                        best_i = pi as usize;
                    }
                }
            }
        }
        // Every unsearched bucket is at Chebyshev ring > ring, so
        // its points are more than `ring * cell` away from the query
        // (the query sits inside its own bucket). Once that bound
        // exceeds the best distance, the search is exact.
        if best_i != usize::MAX && ring as f64 * cell > best_d2.sqrt() {
            break;
        }
        ring += 1;
        if ring > max_ring {
            break;
        }
    }
    best_i
}

/// Lloyd relaxation: `iterations` rounds of assigning every buffer
/// pixel to its exact nearest dot and moving each dot to the
/// centroid of its pixels, weighted by `weights`. Dots whose cell
/// is empty keep their position (the prototype's rule).
fn lloyd_relax(
    points: &mut [[f64; 2]],
    weights: &[f64],
    iw: usize,
    ih: usize,
    iterations: usize,
    workers: usize,
) {
    let n = points.len();
    if n == 0 {
        return;
    }
    let cell = ((iw * ih) as f64 / n as f64).sqrt().clamp(2.0, 64.0);
    let bw = (iw as f64 / cell).ceil() as usize;
    let bh = (ih as f64 / cell).ceil() as usize;
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); bw * bh];
    let mut owner = vec![0usize; iw * ih];
    let mut mass = vec![0.0f64; n];
    let mut sx = vec![0.0f64; n];
    let mut sy = vec![0.0f64; n];
    for _ in 0..iterations {
        for b in &mut buckets {
            b.clear();
        }
        for (i, p) in points.iter().enumerate() {
            let bx = ((p[0] / cell) as usize).min(bw - 1);
            let by = ((p[1] / cell) as usize).min(bh - 1);
            buckets[by * bw + bx].push(i as u32);
        }
        mass.iter_mut().for_each(|v| *v = 0.0);
        sx.iter_mut().for_each(|v| *v = 0.0);
        sy.iter_mut().for_each(|v| *v = 0.0);
        // Assign independently but reduce moments in the original raster order.
        ae_plugin_kit::parallel::for_each_row_chunk(&mut owner, iw, workers, |first, rows| {
            for (dy, row) in rows.chunks_exact_mut(iw).enumerate() {
                for (x, id) in row.iter_mut().enumerate() {
                    *id = nearest_point(
                        &buckets,
                        bw,
                        bh,
                        cell,
                        points,
                        x as f64 + 0.5,
                        (first + dy) as f64 + 0.5,
                    );
                }
            }
        });
        for (y, row) in owner.chunks_exact(iw).enumerate() {
            for (x, &idx) in row.iter().enumerate() {
                let wgt = weights[y * iw + x];
                mass[idx] += wgt;
                sx[idx] += wgt * (x as f64 + 0.5);
                sy[idx] += wgt * (y as f64 + 0.5);
            }
        }
        for i in 0..n {
            if mass[i] > 1e-9 {
                points[i][0] = (sx[i] / mass[i]).clamp(0.5, iw as f64 - 0.5);
                points[i][1] = (sy[i] / mass[i]).clamp(0.5, ih as f64 - 0.5);
            }
        }
    }
}

/// The whole point computation: relaxed main dots and fixed edge
/// dots, in buffer coordinates. `dark` is the blurred darkness
/// field, `lum` the buffer luminance.
fn stipple_points(
    workers: usize,
    s: &Settings,
    dark: &[f64],
    lum: &[f64],
    iw: usize,
    ih: usize,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let mut rng = SplitMix64::new(FIXED_SEED);
    // Sampling density, normalized by its maximum (the prototype's
    // `dens /= dens.max()`).
    let mut dens: Vec<f64> = dark
        .iter()
        .map(|&d| {
            DENSITY_FLOOR
                + (1.0 - DENSITY_FLOOR) * ae_detmath::pow(d.clamp(0.0, 1.0), DENSITY_EXPONENT)
        })
        .collect();
    let dmax = dens.iter().fold(0.0f64, |a, &b| a.max(b));
    if dmax > 0.0 {
        for v in &mut dens {
            *v /= dmax;
        }
    }
    let mut main = rejection_sample(&mut rng, s.points as usize, &dens, iw, ih);
    let weights: Vec<f64> = dark.iter().map(|&d| d + LLOYD_WEIGHT_FLOOR).collect();
    lloyd_relax(&mut main, &weights, iw, ih, LLOYD_ITERATIONS, workers);
    // Edge dots, after relaxation (the prototype's order). A flat
    // image has no edges: the field is all zero and no dots are
    // invented.
    let mut edge = Vec::new();
    if s.edge_points > 0 {
        let field = edge_field(lum, iw, ih);
        if field.iter().any(|&v| v > 0.0) {
            edge = rejection_sample(&mut rng, s.edge_points as usize, &field, iw, ih);
        }
    }
    (main, edge)
}

/// The internal buffer's blurred darkness field and dimensions,
/// passed around together.
struct Buffer<'a> {
    dark: &'a [f64],
    iw: usize,
    ih: usize,
}

/// Draw the dots into a full-resolution grey image (1 is white
/// paper, `1 - INK` inside a disc). Disc centres map buffer cover
/// coordinates onto frame cover coordinates; radii are the
/// prototype's at [`REF_LONG_SIDE`], scaled by `Dot Size` and the
/// frame's long side over the reference.
fn draw_dots(
    s: &Settings,
    buf: &Buffer,
    main: &[[f64; 2]],
    edge: &[[f64; 2]],
    w: usize,
    h: usize,
) -> Vec<f64> {
    let (dark, iw, ih) = (buf.dark, buf.iw, buf.ih);
    let mut grey = vec![1.0f64; w * h];
    let scale_r = w.max(h) as f64 / REF_LONG_SIDE * s.dot_size as f64;
    let stamp = |grey: &mut [f64], cx: f64, cy: f64, r: f64| {
        if r <= 0.0 {
            return;
        }
        let x0 = ((cx - r - 0.5).ceil() as i64).max(0);
        let x1 = ((cx + r - 0.5).floor() as i64).min(w as i64 - 1);
        let y0 = ((cy - r - 0.5).ceil() as i64).max(0);
        let y1 = ((cy + r - 0.5).floor() as i64).min(h as i64 - 1);
        let r2 = r * r;
        for y in y0..=y1 {
            let dy = y as f64 + 0.5 - cy;
            for x in x0..=x1 {
                let dx = x as f64 + 0.5 - cx;
                if dx * dx + dy * dy <= r2 {
                    grey[y as usize * w + x as usize] = 1.0 - INK;
                }
            }
        }
    };
    for p in main {
        let d = sample_gray_rect(dark, iw, ih, p[0], p[1]).clamp(0.0, 1.0);
        let r =
            (RADIUS_BASE + RADIUS_SPAN * ae_detmath::pow(d, s.contrast as f64) + DISC_INFLATION)
                * scale_r;
        stamp(
            &mut grey,
            p[0] / iw as f64 * w as f64,
            p[1] / ih as f64 * h as f64,
            r,
        );
    }
    for p in edge {
        let d = sample_gray_rect(dark, iw, ih, p[0], p[1]).clamp(0.0, 1.0);
        let r = (EDGE_RADIUS_BASE + EDGE_RADIUS_SPAN * d + DISC_INFLATION) * scale_r;
        stamp(
            &mut grey,
            p[0] / iw as f64 * w as f64,
            p[1] / ih as f64 * h as f64,
            r,
        );
    }
    grey
}

// ---------------------------------------------------------------------------
// Render

/// The settings applied to `input` (whole frame).
pub fn render(settings: Settings, input: &Image) -> Image {
    use ae_plugin_kit::parallel::{workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};
    render_with_workers(
        settings,
        input,
        workers_for(
            input.pixels.len(),
            DEFAULT_MIN_ELEMENTS,
            DEFAULT_MAX_WORKERS,
        ),
    )
}

/// `region` of the result. The dot layout depends on the whole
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

/// Sampling and centroid reductions keep their original order.
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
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
    let (iw, ih) = buffer_size(w, h);
    // The frame's luminance on an intermediate grid (long side
    // capped), then resampled to the internal resolution with the
    // triangle kernel (the prototype's path: resize, then darkness
    // from the resized luminance).
    let cap = if w.max(h) > MAX_GRID_LONG_SIDE {
        MAX_GRID_LONG_SIDE as f64 / w.max(h) as f64
    } else {
        1.0
    };
    let mw = ((w as f64 * cap).round() as usize).max(1);
    let mh = ((h as f64 * cap).round() as usize).max(1);
    let mut lum_grid = vec![0.0f64; mw * mh];
    for j in 0..mh {
        for i in 0..mw {
            let px = (i as f64 + 0.5) * w as f64 / mw as f64;
            let py = (j as f64 + 0.5) * h as f64 / mh as f64;
            lum_grid[j * mw + i] = luminance(sample_frame(&clean.pixels, w, h, px, py));
        }
    }
    let lum_in = resample_rect(&lum_grid, mw, mh, iw, ih);
    // Darkness, blurred at the prototype's sigma (scaled from the
    // reference size to the buffer's long side).
    let dark_raw: Vec<f64> = lum_in.iter().map(|&l| (1.0 - l).clamp(0.0, 1.0)).collect();
    let sigma = DARKNESS_BLUR_SIGMA_REF * BUFFER_LONG_SIDE as f64 / REF_LONG_SIDE;
    let dark = gaussian_blur(&dark_raw, iw, ih, sigma);
    let (main, edge) = stipple_points(workers, &s, &dark, &lum_in, iw, ih);
    let grey = draw_dots(
        &s,
        &Buffer {
            dark: &dark,
            iw,
            ih,
        },
        &main,
        &edge,
        w,
        h,
    );
    // Composite over the whole frame: the stippled grey, blended
    // from the original by Mix.
    let m = s.mix / 100.0;
    let mut pixels = clean.pixels.clone();
    for (i, p) in pixels.iter_mut().enumerate() {
        let gv = grey[i] as f32;
        for c in 0..3 {
            p[c] = gv * m + p[c] * (1.0 - m);
        }
    }
    Image::new(w, h, pixels)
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

    /// Small settings: the buffer cost dominates and is
    /// size-independent, so keep the dot counts low where the test
    /// is not about the counts.
    fn small() -> Settings {
        Settings {
            points: 3_000,
            edge_points: 500,
            ..Settings::default()
        }
    }

    #[test]
    fn defaults_are_the_prototype_constants() {
        let d = Settings::default();
        assert_eq!(d.points, 13_000);
        assert_eq!(d.edge_points, 3_000);
        assert_eq!(d.dot_size, 1.0);
        assert_eq!(d.contrast, 1.1);
        assert_eq!(d.mix, 100.0);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            points: 999_999,
            edge_points: 999_999,
            dot_size: 99.0,
            contrast: -1.0,
            mix: -5.0,
        }
        .sanitized();
        assert_eq!(s.points, MAX_POINTS);
        assert_eq!(s.edge_points, MAX_EDGE_POINTS);
        assert_eq!(s.dot_size, MAX_DOT_SIZE);
        assert_eq!(s.contrast, MIN_CONTRAST);
        assert_eq!(s.mix, 0.0);
        let s = Settings {
            points: 0,
            edge_points: 0,
            dot_size: f32::NAN,
            contrast: f32::INFINITY,
            mix: f32::NAN,
        }
        .sanitized();
        assert_eq!(s.points, MIN_POINTS);
        assert_eq!(s.edge_points, 0);
        assert_eq!(s.dot_size, Settings::default().dot_size);
        assert_eq!(s.contrast, Settings::default().contrast);
        assert_eq!(s.mix, Settings::default().mix);
    }

    #[test]
    fn range_ends_render_finite() {
        let img = image(48, 32, |x, y| [x as f32 / 47.0, y as f32 / 31.0, 0.5, 1.0]);
        // nothing to draw: blank paper, alpha kept
        let blank = render(
            Settings {
                points: 0,
                edge_points: 0,
                ..Settings::default()
            },
            &img,
        );
        assert!(blank
            .pixels
            .iter()
            .zip(&img.pixels)
            .all(|(p, q)| p[0] == p[1] && p[1] == p[2] && p[0] > 0.9 && p[3] == q[3]));
        let none = render(
            Settings {
                dot_size: 0.0,
                ..small()
            },
            &img,
        );
        assert_eq!(none.pixels, blank.pixels);
        for s in [
            Settings {
                contrast: 0.0,
                ..small()
            },
            Settings {
                points: MAX_POINTS,
                edge_points: MAX_EDGE_POINTS,
                dot_size: MAX_DOT_SIZE,
                contrast: MAX_CONTRAST,
                mix: 100.0,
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
                points: MAX_POINTS,
                edge_points: MAX_EDGE_POINTS,
                dot_size: MAX_DOT_SIZE,
                contrast: MAX_CONTRAST,
                mix: 100.0,
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!("ZZ {s:?} {:.0}ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    #[test]
    fn buffer_keeps_aspect() {
        assert_eq!(buffer_size(1280, 720), (640, 360));
        assert_eq!(buffer_size(720, 1280), (360, 640));
        assert_eq!(buffer_size(100, 100), (640, 640));
        assert_eq!(buffer_size(1170, 656), (640, 359));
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
    fn nearest_point_matches_brute_force() {
        // One Lloyd round on a tiny field: every pixel's assignment
        // must be the brute-force nearest dot (ties to the lowest
        // index).
        let mut rng = SplitMix64::new(42);
        let pts: Vec<[f64; 2]> = (0..37)
            .map(|_| [rng.next_f64() * 24.0, rng.next_f64() * 18.0])
            .collect();
        let (iw, ih) = (24usize, 18usize);
        let cell = ((iw * ih) as f64 / pts.len() as f64)
            .sqrt()
            .clamp(2.0, 64.0);
        let bw = (iw as f64 / cell).ceil() as usize;
        let bh = (ih as f64 / cell).ceil() as usize;
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); bw * bh];
        for (i, p) in pts.iter().enumerate() {
            let bx = ((p[0] / cell) as usize).min(bw - 1);
            let by = ((p[1] / cell) as usize).min(bh - 1);
            buckets[by * bw + bx].push(i as u32);
        }
        for y in 0..ih {
            for x in 0..iw {
                let (qx, qy) = (x as f64 + 0.5, y as f64 + 0.5);
                let got = nearest_point(&buckets, bw, bh, cell, &pts, qx, qy);
                let mut want = 0usize;
                let mut want_d2 = f64::INFINITY;
                for (i, p) in pts.iter().enumerate() {
                    let d2 = (p[0] - qx).powi(2) + (p[1] - qy).powi(2);
                    if d2 < want_d2 {
                        want_d2 = d2;
                        want = i;
                    }
                }
                assert_eq!(got, want, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn white_image_stays_nearly_white() {
        // The prototype's floors (2% sampling density, 0.6 px base
        // radius, PIL's generous discs) leave a sparse, uniform
        // whisper of micro-dots on pure white — the prototype itself
        // inks ~7% of a white frame this way — and nothing else: no
        // edge dots (no edges) and no dark patches.
        let img = Image::new(320, 180, vec![[1.0, 1.0, 1.0, 1.0]; 320 * 180]);
        let out = render(Settings::default(), &img);
        let mut sum = 0.0f64;
        let mut dark_px = 0usize;
        for p in &out.pixels {
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
            sum += p[0] as f64;
            if p[0] < 0.5 {
                dark_px += 1;
            }
        }
        let mean = sum / out.pixels.len() as f64;
        assert!(mean > 0.90 && mean < 0.99, "mean {mean}");
        assert!(
            dark_px < out.pixels.len() / 10,
            "dark pixels {dark_px} of {}",
            out.pixels.len()
        );
        // Uniformly sparse: no 40x45 block may average dark.
        for by in 0..4 {
            for bx in 0..8 {
                let mut bsum = 0.0f64;
                for y in by * 45..(by + 1) * 45 {
                    for x in bx * 40..(bx + 1) * 40 {
                        bsum += out.pixels[y * 320 + x][0] as f64;
                    }
                }
                let bmean = bsum / (40 * 45) as f64;
                assert!(bmean > 0.85, "block ({bx}, {by}) mean {bmean}");
            }
        }
    }

    #[test]
    fn black_image_gets_even_coverage() {
        let img = Image::new(320, 180, vec![[0.0, 0.0, 0.0, 1.0]; 320 * 180]);
        let out = render(Settings::default(), &img);
        // Mean pulled well below white, and every quadrant covered.
        let mut sums = [0.0f64; 4];
        let mut counts = [0usize; 4];
        for y in 0..180 {
            for x in 0..320 {
                let q = (y >= 90) as usize * 2 + (x >= 160) as usize;
                sums[q] += out.pixels[y * 320 + x][0] as f64;
                counts[q] += 1;
            }
        }
        for q in 0..4 {
            let mean = sums[q] / counts[q] as f64;
            assert!(mean < 0.8, "quadrant {q} mean {mean}");
            assert!(mean > 0.05, "quadrant {q} mean {mean}");
        }
    }

    #[test]
    fn edge_dots_are_not_invented_on_a_flat_image() {
        // A flat mid-grey has no Sobel edges: Edge Points must
        // change nothing at all.
        let img = Image::new(64, 48, vec![[0.5, 0.5, 0.5, 1.0]; 64 * 48]);
        let with = render(
            Settings {
                edge_points: 3_000,
                ..small()
            },
            &img,
        );
        let without = render(
            Settings {
                edge_points: 0,
                ..small()
            },
            &img,
        );
        assert_eq!(with, without);
    }

    #[test]
    fn deterministic_and_worker_independent() {
        let img = image(40, 30, |x, y| {
            let v = ((x * 7 + y * 13) % 11) as f32 / 10.0;
            [v, 1.0 - v, 0.5, 1.0]
        });
        let s = small();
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
        let out = render(small(), &img);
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
        let s = small();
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
        let out = render(small(), &img);
        for p in &out.pixels {
            assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
            assert!((0.0..=1.0).contains(&p[3]), "{p:?}");
        }
    }

    #[test]
    fn default_render_changes_a_photo_like_image() {
        // A gradient with a dark blob: the output is greyscale,
        // differs from the input, and is darker over the blob than
        // over the bright corner.
        let img = image(120, 90, |x, y| {
            let dx = (x as f32 - 30.0) / 18.0;
            let dy = (y as f32 - 45.0) / 18.0;
            let blob = (-dx * dx - dy * dy).exp();
            let v = 0.95 - 0.8 * blob;
            [v, v, v, 1.0]
        });
        let out = render(Settings::default(), &img);
        assert_ne!(out, img);
        for p in &out.pixels {
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
        }
        let blob_px = out.pixels[45 * 120 + 30][0];
        let corner_px = out.pixels[2 * 120 + 117][0];
        assert!(blob_px < corner_px, "blob {blob_px} corner {corner_px}");
    }
}
