//! Vector Warp: the picture is posterized, every region is traced into a
//! closed vector path, the paths are warped like Illustrator's Pucker & Bloat
//! and simplified like Blender's Decimate, and drawn back with anti-aliasing.
//! Host independent (straight, normalized RGBA) so it can be unit tested and
//! previewed without After Effects.
//!
//! Stages (one file each):
//! - `quantize`: colour reduction (median cut + k-means, integers only);
//! - `regions`: 4-connected regions; those smaller than Min Region merge into
//!   the neighbour they share the longest border with;
//! - `trace`: region boundaries become chains shared by the two neighbours;
//!   each chain is simplified (Douglas-Peucker importance ranking: Smoothness
//!   is the tolerance, Decimate drops the least important anchors) and given
//!   Bezier handles once, so tracing and decimating never open a gap;
//! - `warp`: Pucker & Bloat per region, about the region's own centre, and
//!   Centroid Scale: a uniform resize of each region about its centroid;
//! - `raster`: regions stacked largest to smallest, resolved on a 4x4
//!   sub-sample grid.
//!
//! Alpha: binary. Pixels with alpha >= 0.5 are opaque, the rest transparent;
//! the transparent area is a region of its own (it is stacked like the others,
//! so a hole stays a hole). Output alpha is 0 or 1 except for the
//! anti-aliased edges. RGB is clamped to 0..1 (HDR is not kept).
//!
//! Whole-image: the regions depend on the whole picture, so the plug-in asks
//! AE for the whole layer and crops the requested area afterwards.
//!
//! Deterministic: no randomness, no hash-order dependence, no float
//! reductions across threads (rows are independent), no FMA.

// `x % 2 == 0` is kept: `is_multiple_of` is newer than the CI toolchain.
#![allow(
    unknown_lints,
    clippy::manual_is_multiple_of,
    clippy::needless_range_loop
)]

// Explicit paths: this file is also compiled by the preview crate through
// `#[path]`, and both must find the same neighbours.
#[path = "denoise.rs"]
mod denoise;
#[path = "kernels.rs"]
mod kernels;
#[path = "prepare.rs"]
mod prepare;
#[path = "quantize.rs"]
mod quantize;
#[path = "raster.rs"]
mod raster;
#[path = "regions.rs"]
mod regions;
#[path = "shape_ops.rs"]
mod shape_ops;
#[cfg(test)]
#[path = "shape_tests.rs"]
mod shape_tests;
#[path = "strokes.rs"]
mod strokes;
#[cfg(test)]
#[path = "tests.rs"]
mod tests;
#[path = "trace.rs"]
mod trace;
#[path = "turbulence.rs"]
mod turbulence;
#[path = "warp.rs"]
mod warp;

pub use ae_plugin_kit::geometry::{Downsample, Region};
pub use ae_plugin_kit::image::Image;
pub use shape_ops::{
    Composite, Gap, Join, MergeMode, Points, ShapeOps, TrimMode, MAX_COPIES, MAX_POLAR_ANGLE,
    MAX_RIDGES, MAX_TURB_COMPLEXITY, MAX_WIGGLE_DETAIL,
};

use ae_plugin_kit::image::finite_or;
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::parallel::{new_rows, par_map};
use ae_plugin_kit::pixels::Rgba;
use quantize::{quantize, CLEAR, MAX_COLORS};
use raster::{flatten, rasterize_merged, Poly};
use trace::{contour_path, contours, fit, trace, Anchor, FitParams, Pt};

pub const MAX_COLORS_PARAM: i32 = MAX_COLORS as i32;
pub const MAX_SMOOTHNESS: f64 = 100.0;
pub const MAX_MIN_REGION: f64 = 1000.0;
pub const MAX_OUTLINE: f64 = 100.0;
pub const MAX_MIN_WIDTH: f64 = 20.0;
pub const MAX_DENOISE: f64 = 8.0;
pub const MAX_KEEP_LINES: f64 = 100.0;
pub const MAX_EDGE_SMOOTH: f64 = 3.0;
pub const MAX_EDGE_SNAP: f64 = 3.0;
/// A region gets a colour plane only if it has this many pixels and the plane
/// explains at least `GRAD_MIN_R2` of its colour variance.
const GRAD_MIN_PIXELS: usize = 100;
const GRAD_MIN_R2: f64 = 0.25;

/// Popup values are 1-based. Append only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PathType {
    Smooth = 1,
    Polygon = 2,
}

impl PathType {
    pub const LABELS: [&'static str; 2] = ["Smooth", "Polygon"];
    pub const DEFAULT: PathType = PathType::Smooth;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::Polygon,
            _ => Self::Smooth,
        }
    }
}

/// Popup values are 1-based. Append only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum View {
    Result = 1,
    Paths = 2,
    Overlay = 3,
}

impl View {
    pub const LABELS: [&'static str; 3] = ["Result", "Paths", "Overlay"];
    pub const DEFAULT: View = View::Result;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::Paths,
            3 => Self::Overlay,
            _ => Self::Result,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Number of colours after the reduction.
    pub colors: u32,
    /// Path tolerance in full-resolution pixels: larger = smoother, fewer anchors.
    pub smoothness: f32,
    /// Regions with an area below `min_region`^2 pixels are merged away.
    pub min_region: f32,
    /// Regions thinner than this (no square of this side fits in them) are
    /// merged away, full-resolution pixels.
    pub min_width: f32,
    /// Radius of the edge-preserving smoothing applied before the colours
    /// are reduced, full-resolution pixels (0 = none).
    pub denoise: f32,
    /// Lines thinner than Min Width whose colour differs from their
    /// surroundings by at least this much (percent of the largest RGB
    /// distance) are kept as strokes instead of being merged away (0 = off).
    pub keep_lines: f32,
    /// Sigma, in pixels, of the vote that smooths the borders between colour
    /// regions before they are traced (0 = off).
    pub edge_smooth: f32,
    /// Strength (0..100 %) of the linear colour gradient fitted inside each
    /// region (0 = flat colours).
    pub gradient: f32,
    /// How far (pixels) the traced outline may move onto the strongest edge
    /// of the picture nearby (0 = stay on the smoothed pixel-grid path).
    pub edge_snap: f32,
    /// On a layer smaller than 1920x1080, shrink the size settings (Denoise,
    /// Min Region, Min Width, Edge Smoothing, Smoothness, Edge Snap) by
    /// [`size_factor`], so small pictures keep their small details.
    pub scale_to_size: bool,
    /// Pucker & Bloat in percent: -100 (pucker) .. 100 (bloat).
    pub pucker_bloat: f32,
    /// Centroid Scale in percent: 100 = unchanged, 130 expands each
    /// region 30% about its own centroid, 70 shrinks it (Issue #1, the
    /// simplified Pucker). Unlike Pucker & Bloat it only resizes the shape.
    pub centroid_scale: f32,
    /// Percent of the anchors to drop (0 = keep all).
    pub decimate: f32,
    pub path_type: PathType,
    /// Outline width in full-resolution pixels (0 = none).
    pub outline_width: f32,
    pub outline_color: [f32; 3],
    pub view: View,
    /// Conversion level in percent. 0 returns the input unchanged; above 0 the
    /// settings above fade in (more colours, smaller tolerance and weaker
    /// warps at low levels); 100 uses them as set.
    pub level: f32,
    /// The shape-layer path operators (all off by default).
    pub shape: ShapeOps,
    /// The host's downsampling (not a parameter).
    pub downsample: Downsample,
}

impl Default for Settings {
    /// The plug-in's parameter defaults.
    fn default() -> Self {
        Self {
            colors: 8,
            smoothness: 1.5,
            min_region: 4.0,
            min_width: 3.0,
            denoise: 4.0,
            keep_lines: 15.0,
            edge_smooth: 1.5,
            gradient: 100.0,
            edge_snap: 0.0,
            scale_to_size: true,
            pucker_bloat: 0.0,
            centroid_scale: 100.0,
            decimate: 0.0,
            path_type: PathType::DEFAULT,
            outline_width: 0.0,
            outline_color: [0.0, 0.0, 0.0],
            view: View::DEFAULT,
            level: 100.0,
            shape: ShapeOps::default(),
            downsample: Downsample::default(),
        }
    }
}

/// One region's warped outer contour.
#[derive(Clone, Debug)]
pub struct RegionPath {
    /// Stacking rank (1 = bottom).
    pub rank: u32,
    pub path: Vec<Anchor>,
    /// Offset Paths can turn parts of a path inside out; such a path is
    /// filled by the sign of the winding number instead of its parity.
    pub positive: bool,
}

/// The vectorized picture.
pub struct Scene {
    pub width: usize,
    pub height: usize,
    pub regions: Vec<RegionPath>,
    /// Straight RGBA by rank (index 0 is unused); alpha 0 = transparent region.
    pub colors: Vec<[f32; 4]>,
    /// Rank of the region at each pixel before the warp; fills gaps the warp
    /// opens between regions.
    pub backing: Vec<u32>,
    /// Merge Paths group by rank (index 0 unused): the region's colour.
    pub groups: Vec<u32>,
    /// Colour plane by rank (index 0 unused).
    pub grads: Vec<raster::Grad>,
    /// Level 0: nothing was traced and `draw` returns the input itself.
    pub passthrough: bool,
}

impl Scene {
    /// Used by the preview and the tests.
    #[allow(dead_code)]
    pub fn anchor_count(&self) -> usize {
        self.regions.iter().map(|r| r.path.len()).sum()
    }
}

/// Popup labels of Size Scaling (1 = scale to the layer size). Append only.
pub const SIZE_SCALING_LABELS: [&str; 2] = ["Scale to Layer Size", "Fixed Pixels"];

/// The picture size the size settings are meant for.
pub const REFERENCE_SIZE: (f64, f64) = (1920.0, 1080.0);

/// Factor for the size settings of a `w` x `h` (full-resolution) picture: 1 at
/// 1920x1080 and above, otherwise the fourth root of the area ratio (the
/// square root of the linear one). Scaling fully with the size would trace
/// every pixel step of a thumbnail; not scaling at all smears its text and
/// thin lines into blobs. 320x180 gives 0.41.
pub fn size_factor(w: f64, h: f64) -> f32 {
    let r = (w * h / (REFERENCE_SIZE.0 * REFERENCE_SIZE.1)).sqrt();
    if r.is_finite() && r > 0.0 && r < 1.0 {
        r.sqrt() as f32
    } else {
        1.0
    }
}

fn level_fraction(s: &Settings) -> f32 {
    (finite_or(s.level, 100.0) / 100.0).clamp(0.0, 1.0)
}

/// The settings the level fades in: from "nearly the input" (most colours,
/// no simplification, no warp) at 0+ to the set values at 100.
fn faded(s: &Settings) -> Settings {
    let t = level_fraction(s);
    let colors = s.colors.clamp(1, MAX_COLORS as u32) as f32;
    let top = MAX_COLORS as f32;
    Settings {
        colors: (top + (colors - top) * t).round().max(1.0) as u32,
        smoothness: finite_or(s.smoothness, 1.5) * t,
        min_region: finite_or(s.min_region, 0.0) * t,
        min_width: finite_or(s.min_width, 0.0) * t,
        denoise: finite_or(s.denoise, 0.0) * t,
        keep_lines: finite_or(s.keep_lines, 0.0).clamp(0.0, MAX_KEEP_LINES as f32),
        edge_smooth: finite_or(s.edge_smooth, 0.0).clamp(0.0, MAX_EDGE_SMOOTH as f32) * t,
        pucker_bloat: finite_or(s.pucker_bloat, 0.0) * t,
        centroid_scale: 100.0 + (finite_or(s.centroid_scale, 100.0) - 100.0) * t,
        decimate: finite_or(s.decimate, 0.0) * t,
        ..*s
    }
}

/// Posterize, trace, simplify and warp.
/// Give every (colour label, guide id) pair its own label (numbered in sorted
/// order of the pairs). Leaves the labels alone if there would be too many.
fn split_by_guide(labels: &mut [u16], guide: &[u32]) {
    let mut keys: Vec<u64> = labels
        .iter()
        .zip(guide)
        .filter(|(l, _)| **l != CLEAR)
        .map(|(&l, &g)| ((l as u64) << 32) | g as u64)
        .collect();
    keys.sort_unstable();
    keys.dedup();
    if keys.len() >= CLEAR as usize {
        return;
    }
    for (l, &g) in labels.iter_mut().zip(guide) {
        if *l != CLEAR {
            let key = ((*l as u64) << 32) | g as u64;
            *l = keys.binary_search(&key).unwrap_or(0) as u16;
        }
    }
}

pub fn vectorize(s: &Settings, input: &Image) -> Scene {
    vectorize_guided(s, input, None)
}

/// Like [`vectorize`], with an optional `guide`: one id per pixel (for example
/// the segments of a learned segmentation model). Regions never cross a change
/// of the guide id, so its boundaries are kept next to those of the colours.
/// Ignored if its length is wrong or it has too many distinct ids.
pub fn vectorize_guided(s: &Settings, input: &Image, guide: Option<&[u32]>) -> Scene {
    let faded_settings = faded(s);
    let s = &faded_settings;
    let (w, h) = (input.width, input.height);
    let ds = s.downsample.sanitized();
    let mut scene = Scene {
        width: w,
        height: h,
        regions: Vec::new(),
        colors: vec![[0.0; 4]],
        backing: Vec::new(),
        groups: vec![0],
        grads: vec![raster::Grad::default()],
        passthrough: level_fraction(&faded_settings) <= 0.0,
    };
    if w == 0 || h == 0 || scene.passthrough {
        return scene;
    }
    let px_full = (ds.x + ds.y) as f32 * 0.5;
    // The size settings (Denoise .. Edge Snap) below, on a layer smaller than
    // 1920x1080: scaled from the full-resolution size, so a downsampled
    // preview matches the full render. Shape operators keep `px_full`.
    let size_k = if s.scale_to_size {
        size_factor(w as f64 / ds.x, h as f64 / ds.y)
    } else {
        1.0
    };
    let px = px_full * size_k;
    let radius = (finite_or(s.denoise, 0.0).clamp(0.0, MAX_DENOISE as f32) * px).round() as usize;
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    let colors = s.colors.clamp(1, MAX_COLORS as u32) as usize;
    let min_width = (finite_or(s.min_width, 0.0).max(0.0) * px).round() as usize;
    let keep = finite_or(s.keep_lines, 0.0).clamp(0.0, MAX_KEEP_LINES as f32) / 100.0;
    let with_lines = keep > 0.0 && min_width > 1;
    let snap = (finite_or(s.edge_snap, 0.0).clamp(0.0, MAX_EDGE_SNAP as f32) * px) as f64;
    let radius = radius.min(12);
    let prep = prepare::prepare(input, radius, with_lines, snap > 0.0 && radius > 0, workers);
    let mut q = quantize(&prep, input, colors, workers);
    if let Some(g) = guide.filter(|g| g.len() == q.labels.len()) {
        split_by_guide(&mut q.labels, g);
    }
    let min_side = finite_or(s.min_region, 0.0).max(0.0);
    let min_area =
        ((min_side * size_k * ds.x as f32) * (min_side * size_k * ds.y as f32)).round() as usize;
    // Thin dark and bright lines are found on the picture itself (not on the
    // posterized colours, which break them up), drawn as strokes, and taken out
    // of the partition: their pixels take the label of the nearest other pixel.
    // Dark line pixels are all taken out, also of pieces too short to draw;
    // bright ones only where they are drawn, so small highlights stay regions.
    let smooth = s.path_type == PathType::Smooth;
    let mut lines: Vec<(Vec<Anchor>, [f32; 3], u16)> = Vec::new();
    let mut labels0 = q.labels.clone();
    if with_lines {
        let tones = strokes::line_bits(&prep.luma, w, h, min_width / 2 + 1, keep, workers);
        let mc = regions::mask_components(
            (&tones.dark, strokes::DARK),
            (&tones.bright, strokes::BRIGHT),
            w.div_ceil(64),
            w,
            h,
            workers,
        );
        let min_line = (3 * min_width).max(6);
        let picked: Vec<usize> = (0..mc.count).filter(|&c| mc.area(c) >= min_line).collect();
        let mut taken: Vec<bool> = mc.label.iter().map(|&t| t == strokes::DARK).collect();
        // Every line on its own, in parallel; kept in order.
        let outlined = par_map(picked.len(), workers, |i| {
            let c = picked[i];
            let mut sum = [0.0f64; 3];
            for p in mc.pixels(c) {
                let v = input.pixels[p as usize];
                for k in 0..3 {
                    sum[k] += v[k] as f64;
                }
            }
            let n = mc.area(c) as f64;
            let colour = [0, 1, 2].map(|k| ((sum[k] / n) as f32).clamp(0.0, 1.0));
            if !colour.iter().all(|v| v.is_finite()) {
                return None;
            }
            // The label the line sits on, for Merge Paths: that of its first pixel.
            let first = mc.pixels(c).next().unwrap_or(0) as usize;
            Some((
                strokes::stroke_outlines(mc.pixels(c), w, smooth),
                colour,
                q.labels[first],
            ))
        });
        for (&c, out) in picked.iter().zip(outlined) {
            let Some((paths, colour, label)) = out else {
                continue;
            };
            for path in paths {
                lines.push((path, colour, label));
            }
            taken[c] = true;
        }
        // Region colours must not be tinted by the lines: `labels0` keeps the
        // line pixels under their own (dark) label.
        labels0 = q.labels.clone();
        let runs: Vec<regions::Run> = mc
            .in_raster_order()
            .filter(|&(_, c)| taken[c])
            .map(|(run, _)| run)
            .collect();
        regions::fill_runs(&mut q.labels, &runs, w, h);
    }
    let sigma = finite_or(s.edge_smooth, 0.0).clamp(0.0, MAX_EDGE_SMOOTH as f32) as f64 * px as f64;
    regions::smooth_labels(&mut q.labels, w, h, sigma, CLEAR, workers);
    let comps = regions::merge_small(&mut q.labels, w, h, min_area, min_width, workers);
    let mut chains = trace(&comps.id, w, h, workers);
    let eps = (finite_or(s.smoothness, 1.5).max(0.0) * px) as f64;
    trace::collapse_clusters(&mut chains, 2.0 * eps, (w, h));
    let field =
        (snap > 0.0).then(|| trace::EdgeField::new(prep.smoothed.as_ref().unwrap_or(input)));
    let params = FitParams {
        edges: field.as_ref(),
        snap,
        eps,
        keep: 1.0 - (finite_or(s.decimate, 0.0).clamp(0.0, 100.0) / 100.0) as f64,
        smooth: s.path_type == PathType::Smooth,
        size: (w as i32, h as i32),
    };
    let fitted = raster::in_blocks(chains.len(), workers, |i| fit(&chains[i], &params));
    for (c, anchors) in chains.iter_mut().zip(fitted) {
        c.anchors = anchors;
    }
    let mut conts = contours(&chains);
    // Largest at the bottom; equal areas by region id.
    conts.sort_by(|a, b| b.area.total_cmp(&a.area).then(a.comp.cmp(&b.comp)));
    let amount = (finite_or(s.pucker_bloat, 0.0) / 100.0).clamp(-1.0, 1.0) as f64;
    let centroid_scale = (finite_or(s.centroid_scale, 100.0) / 100.0).clamp(0.0, 3.0) as f64;
    let (wf, hf) = (w as f64, h as f64);
    let pinned = |p: Pt| p[0] == 0.0 || p[0] == wf || p[1] == 0.0 || p[1] == hf;
    let mut rank_of = vec![1u32; comps.label.len()];
    for (i, c) in conts.iter().enumerate() {
        rank_of[c.comp as usize] = i as u32 + 1;
    }
    let ops = s.shape;
    scene.backing = if ops.gap == Gap::Transparent {
        vec![0; comps.id.len()]
    } else {
        let rows = h.div_ceil(ae_plugin_kit::pool::pieces(workers));
        // SAFETY: every element is written, none is read.
        unsafe {
            new_rows(w * h, w, rows, workers, |first, chunk| {
                for (r, &id) in chunk.iter_mut().zip(&comps.id[first * w..]) {
                    *r = rank_of[id as usize];
                }
            })
        }
    };
    let pxf = px_full as f64;
    let turbulence = shape_ops::Turbulence::new(&ops, pxf, (w, h));
    // Advection scales with path length and subdivision, even at the
    // quarter-resolution sizes where pixel-only work is intentionally serial.
    let shape_workers = if turbulence.is_some() {
        workers_for(w * h, 16 * 1024, DEFAULT_MAX_WORKERS)
    } else {
        workers
    };
    let grad_k = finite_or(s.gradient, 0.0).clamp(0.0, 100.0) / 100.0;
    let mut paths: Vec<(u32, Vec<Anchor>, bool)> = Vec::new();
    // Every region (and stroke) on its own, in parallel; kept in order.
    let shaped = par_map(conts.len(), shape_workers, |i| {
        let c = &conts[i];
        let label = comps.label[c.comp as usize];
        let own = OwnPixels {
            runs: comps.runs(c.comp as usize),
            labels: &labels0,
            label,
            pixels: &input.pixels,
            w,
            unit: prep.unit,
        };
        let mut grad = raster::Grad::default();
        let colour = if label == CLEAR {
            [0.0; 4]
        } else {
            // The region's own colour: the mean of the original pixels in it
            // that were this colour before small regions were merged in (so a
            // merged-away line does not tint it).
            let mut sum = own.sums(true);
            if sum.count == 0 {
                sum = own.sums(false);
            } else if grad_k > 0.0 {
                grad = own.plane(grad_k, &sum);
            }
            let n = sum.count.max(1) as f64;
            let m = |v: f64| ((v / n) as f32).clamp(0.0, 1.0);
            [m(sum.rgb[0]), m(sum.rgb[1]), m(sum.rgb[2]), 1.0]
        };
        let mut path = shape_ops::before_pucker(
            contour_path(&chains, c),
            &ops,
            pxf,
            (w, h),
            turbulence.as_ref(),
        );
        warp::pucker_bloat(&mut path, amount, pinned);
        // Regions only: strokes are thin lines, not regions to resize.
        warp::centroid_scale(&mut path, centroid_scale, pinned);
        (
            colour,
            grad,
            label as u32 + 1,
            shape_ops::after_pucker(path, &ops, pxf),
        )
    });
    for (i, (colour, grad, group, path)) in shaped.into_iter().enumerate() {
        scene.colors.push(colour);
        scene.grads.push(grad);
        scene.groups.push(group);
        if let Some(path) = path {
            paths.push((i as u32 + 1, path, false));
        }
    }
    // Strokes lie above every region.
    let stroked = par_map(lines.len(), shape_workers, |j| {
        let mut path =
            shape_ops::before_pucker(lines[j].0.clone(), &ops, pxf, (w, h), turbulence.as_ref());
        warp::pucker_bloat(&mut path, amount, pinned);
        shape_ops::after_pucker(path, &ops, pxf)
    });
    for (j, ((_, colour, label), path)) in lines.into_iter().zip(stroked).enumerate() {
        let rank = (conts.len() + j + 1) as u32;
        scene.colors.push([colour[0], colour[1], colour[2], 1.0]);
        scene.grads.push(raster::Grad::default());
        scene.groups.push(label as u32 + 1);
        if let Some(path) = path {
            paths.push((rank, path, true));
        }
    }
    let positive = finite_or(ops.offset_amount, 0.0) != 0.0;
    let (t0, t1) = (
        finite_or(ops.trim_start, 0.0).clamp(0.0, 100.0) as f64 / 100.0,
        finite_or(ops.trim_end, 100.0).clamp(0.0, 100.0) as f64 / 100.0,
    );
    if t0.min(t1) <= 0.0 && t0.max(t1) >= 1.0 {
        scene.regions = paths
            .into_iter()
            .map(|(rank, path, stroke)| RegionPath {
                rank,
                path,
                positive: positive || stroke,
            })
            .collect();
    } else {
        let list: Vec<Vec<Anchor>> = paths.iter().map(|(_, p, _)| p.clone()).collect();
        let offset = finite_or(ops.trim_offset, 0.0) as f64 / 360.0;
        let pieces = shape_ops::trim(&list, t0, t1, offset, ops.trim_mode);
        for ((rank, _, stroke), parts) in paths.iter().zip(pieces) {
            for path in parts {
                scene.regions.push(RegionPath {
                    rank: *rank,
                    path,
                    positive: positive || *stroke,
                });
            }
        }
    }
    scene
}

/// The pixels of a region that had its label from the start.
struct OwnPixels<'a> {
    runs: &'a [regions::Run],
    labels: &'a [u16],
    label: u16,
    pixels: &'a [Rgba],
    w: usize,
    /// Every opaque pixel's colour is within 0..1.
    unit: bool,
}

/// Sums over pixels in raster order.
struct Sums {
    rgb: [f64; 3],
    count: usize,
    /// Of the pixel centres.
    x: f64,
    y: f64,
}

impl OwnPixels<'_> {
    /// The runs with their first pixel, column and row (of the centre).
    fn runs(&self) -> impl Iterator<Item = (std::ops::Range<usize>, f64, f64)> + '_ {
        self.runs.iter().map(|&(s, l)| {
            let (s, l) = (s as usize, l as usize);
            let (x, y) = ((s % self.w) as f64 + 0.5, (s / self.w) as f64 + 0.5);
            (s..s + l, x, y)
        })
    }

    /// Over the region's pixels with a finite colour; `only_own`: only those
    /// that had its label.
    fn sums(&self, only_own: bool) -> Sums {
        let (mut acc, mut count, mut my) = ([0.0f64; 4], 0usize, 0.0f64);
        for (at, x, y) in self.runs() {
            let (px, labels) = (&self.pixels[at.clone()], &self.labels[at]);
            let n = if only_own && self.unit {
                kernels::sum_run(px, labels, self.label, x, &mut acc)
            } else {
                let mut n = 0;
                for (i, (v, &l)) in px.iter().zip(labels).enumerate() {
                    if (only_own && l != self.label) || !v[..3].iter().all(|x| x.is_finite()) {
                        continue;
                    }
                    let v = [v[0] as f64, v[1] as f64, v[2] as f64, x + i as f64];
                    acc = std::array::from_fn(|c| acc[c] + v[c]);
                    n += 1;
                }
                n
            };
            // Sums of whole halves: exact.
            my += n as f64 * y;
            count += n;
        }
        Sums {
            rgb: [acc[0], acc[1], acc[2]],
            count,
            x: acc[3],
            y: my,
        }
    }

    /// Least-squares colour plane over the region's own pixels (centred
    /// coordinates, serial f64 sums: deterministic). The plane keeps the
    /// region's mean colour at its centroid; `k` scales the slope.
    /// `own`: what `sums(true)` gives.
    fn plane(&self, k: f32, own: &Sums) -> raster::Grad {
        let n = own.count;
        if n < GRAD_MIN_PIXELS {
            return raster::Grad::default();
        }
        let nf = n as f64;
        let (cx, cy) = (own.x / nf, own.y / nf);
        // Rows of sums over the colour and one more value: the colour and dx;
        // that times dx; that times dy; the squares of the colour and dy.
        let mut acc = [[0.0f64; 4]; 4];
        for (at, x, y) in self.runs() {
            let (px, labels) = (&self.pixels[at.clone()], &self.labels[at]);
            if self.unit {
                kernels::plane_run(px, labels, self.label, [x, cx, y - cy], &mut acc);
            } else {
                kernels::plain::plane_run(px, labels, self.label, [x, cx, y - cy], &mut acc);
            }
        }
        let [sc, sx, sy, sq] = acc;
        let (sxx, sxy, syy) = (sx[3], sy[3], sq[3]);
        let det = sxx * syy - sxy * sxy;
        if det <= 1e-9 * (sxx + syy).max(1.0) * (sxx + syy).max(1.0) {
            return raster::Grad::default();
        }
        let (mut gx, mut gy) = ([0.0f32; 3], [0.0f32; 3]);
        let (mut explained, mut total) = (0.0f64, 0.0f64);
        for c in 0..3 {
            let a = (sx[c] * syy - sy[c] * sxy) / det;
            let b = (sy[c] * sxx - sx[c] * sxy) / det;
            explained += a * sx[c] + b * sy[c];
            total += sq[c] - sc[c] * sc[c] / nf;
            gx[c] = a as f32 * k;
            gy[c] = b as f32 * k;
        }
        if total <= 1e-12 || explained / total < GRAD_MIN_R2 {
            return raster::Grad::default();
        }
        raster::Grad {
            on: true,
            centre: [cx, cy],
            gx,
            gy,
        }
    }
}

fn over(dst: Rgba, rgb: [f32; 3], a: f32) -> Rgba {
    if a <= 0.0 {
        return dst;
    }
    let k = dst[3] * (1.0 - a);
    let ao = a + k;
    if ao <= 0.0 {
        return [0.0; 4];
    }
    [
        (rgb[0] * a + dst[0] * k) / ao,
        (rgb[1] * a + dst[1] * k) / ao,
        (rgb[2] * a + dst[2] * k) / ao,
        ao,
    ]
}

/// Composite in the original order, with copy zero's distinct gap fill.
fn composite_coincident(base: Rgba, src: Rgba, opacity: &[f32], above: bool) -> Rgba {
    let rgb = [src[0], src[1], src[2]];
    let base_rgb = [base[0], base[1], base[2]];
    let rest = &opacity[1..];
    let first = |p: Rgba, rgb: [f32; 3], a: f32| {
        if a == 1.0 {
            p
        } else {
            over([0.0; 4], rgb, p[3] * a)
        }
    };
    let (mut dst, n) = if above {
        (first(base, base_rgb, opacity[0]), rest.len())
    } else {
        (first(src, rgb, rest[rest.len() - 1]), rest.len() - 1)
    };
    let last_opacity = if above { rest[rest.len() - 1] } else { rest[0] };
    for i in 0..n {
        let a = if above { rest[i] } else { rest[n - 1 - i] };
        let next = over(dst, rgb, src[3] * a);
        if a == last_opacity && next.map(f32::to_bits) == dst.map(f32::to_bits) {
            // Opacity is monotone, so all remaining copies have this opacity.
            // A bitwise fixed point stays identical for every one of them.
            break;
        }
        dst = next;
    }
    if above {
        dst
    } else {
        over(dst, base_rgb, base[3] * opacity[0])
    }
}

/// Stroke coverage of the polygons' edges, as the union (max) of their
/// strokes. Edges along the image border are skipped.
fn stroke_coverage(w: usize, h: usize, polys: &[Poly], half_width: f64) -> Vec<f32> {
    let mut cov = vec![0.0f32; w * h];
    let (wf, hf) = (w as f64, h as f64);
    let r = half_width + 1.0;
    // A thick stroke visits heavily overlapping spans. A word tracks which
    // of its pixels can still change, so covered runs cost one check per word.
    const WORD_BITS: usize = u64::BITS as usize;
    let stride = w.div_ceil(WORD_BITS);
    let mut open = if half_width >= 4.0 {
        vec![u64::MAX; stride * h]
    } else {
        Vec::new()
    };
    for poly in polys {
        let n = poly.pts.len();
        for i in 0..n {
            let (p, q) = (poly.pts[i], poly.pts[(i + 1) % n]);
            let on_border = (p[0] == 0.0 && q[0] == 0.0)
                || (p[0] == wf && q[0] == wf)
                || (p[1] == 0.0 && q[1] == 0.0)
                || (p[1] == hf && q[1] == hf);
            if on_border {
                continue;
            }
            let y_lo = (p[1].min(q[1]) - r).floor().max(0.0) as usize;
            let y_hi = ((p[1].max(q[1]) + r).ceil().max(0.0) as usize).min(h - 1);
            for y in y_lo..=y_hi {
                let yc = y as f64 + 0.5;
                let (t0, t1) = if p[1] == q[1] {
                    (0.0, 1.0)
                } else {
                    let a = (yc - r - p[1]) / (q[1] - p[1]);
                    let b = (yc + r - p[1]) / (q[1] - p[1]);
                    (a.min(b).clamp(0.0, 1.0), a.max(b).clamp(0.0, 1.0))
                };
                if t0 > t1 {
                    continue;
                }
                let xa = p[0] + t0 * (q[0] - p[0]);
                let xb = p[0] + t1 * (q[0] - p[0]);
                let x_lo = (xa.min(xb) - r).floor().max(0.0) as usize;
                let x_hi = ((xa.max(xb) + r).ceil().max(0.0) as usize).min(w - 1);
                if x_lo > x_hi {
                    continue;
                }
                let row = &mut cov[y * w..(y + 1) * w];
                let coverage = |x: usize| {
                    let d = trace::seg_dist([x as f64 + 0.5, yc], p, q);
                    (half_width + 0.5 - d).clamp(0.0, 1.0) as f32
                };
                if open.is_empty() {
                    for (x, cell) in (x_lo..=x_hi).zip(&mut row[x_lo..=x_hi]) {
                        if *cell < 1.0 {
                            *cell = cell.max(coverage(x));
                        }
                    }
                } else {
                    let words = &mut open[y * stride..(y + 1) * stride];
                    let first = x_lo / WORD_BITS;
                    let last = x_hi / WORD_BITS;
                    for (i, word) in words.iter_mut().enumerate().take(last + 1).skip(first) {
                        let start = i * WORD_BITS;
                        let low = x_lo.saturating_sub(start);
                        let high = (x_hi - start).min(WORD_BITS - 1);
                        let mut pending =
                            *word & (u64::MAX << low) & (u64::MAX >> (WORD_BITS - 1 - high));
                        while pending != 0 {
                            let x = pending.trailing_zeros() as usize;
                            let bit = 1u64 << x;
                            pending &= !bit;
                            let c = coverage(start + x);
                            let cell = &mut row[start + x];
                            *cell = cell.max(c);
                            if c == 1.0 {
                                *word &= !bit;
                            }
                        }
                    }
                }
            }
        }
    }
    cov
}

const PATH_COLOR: [f32; 3] = [1.0, 0.1, 0.6];
const ANCHOR_COLOR: [f32; 3] = [0.1, 0.8, 1.0];

/// Draw the scene according to the view.
pub fn draw(s: &Settings, input: &Image, scene: &Scene) -> Image {
    let (w, h) = (scene.width, scene.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    if scene.passthrough {
        // Level 0: the picture itself (a Paths view has no paths to show).
        return match s.view {
            View::Paths => Image::new(w, h, vec![[0.0; 4]; w * h]),
            _ => input.clone(),
        };
    }
    let ds = s.downsample.sanitized();
    let px = (ds.x + ds.y) as f32 * 0.5;
    let ops = s.shape;
    let copies = ops.copies.clamp(1, MAX_COPIES);
    let center = [
        w as f64 * finite_or(ops.rep_center[0], 50.0) as f64 / 100.0,
        h as f64 * finite_or(ops.rep_center[1], 50.0) as f64 / 100.0,
    ];
    let opacities: Vec<_> = (0..copies)
        .map(|i| shape_ops::copy_opacity(&ops, i, copies))
        .collect();
    if s.view == View::Result && opacities.iter().all(|&a| a == 0.0) {
        return Image::new(w, h, vec![[0.0; 4]; w * h]);
    }
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    let mut flat: Vec<(u32, bool, Vec<Pt>)> =
        raster::in_blocks(scene.regions.len(), workers, |i| {
            let r = &scene.regions[i];
            let drawn = r.path.len() >= 2;
            let pts = if drawn { flatten(&r.path) } else { Vec::new() };
            (r.rank, r.positive, pts)
        });
    flat.retain(|(_, _, pts)| !pts.is_empty());
    // The polygons of repeater copy `i` (copy 0 is the picture itself).
    let map_of = |i| shape_ops::CopyMap::new(&ops, center, px as f64, i);
    let polys_of = |map: &shape_ops::CopyMap| -> Vec<Poly> {
        raster::in_blocks(flat.len(), workers, |i| {
            let (rank, positive, pts) = &flat[i];
            let group = scene.groups[*rank as usize];
            let poly = if map.is_identity() {
                Poly::new(*rank, &pts[..])
            } else {
                Poly::new(*rank, pts.iter().map(|&p| map.apply(p)).collect::<Vec<_>>())
            };
            let poly = poly.in_group(group);
            if *positive {
                poly.positive_winding()
            } else {
                poly
            }
        })
    };
    let maps: Vec<_> = (0..copies).map(map_of).collect();
    let coincident = maps.iter().all(shape_ops::CopyMap::is_identity);
    let polys = polys_of(&maps[0]);
    let width = finite_or(s.outline_width, 0.0).clamp(0.0, MAX_OUTLINE as f32) * px;
    let pixels = match s.view {
        View::Result => {
            let draw_copy = |polys: &[Poly], map: &shape_ops::CopyMap, back: &[u32]| {
                let shading = raster::Shading {
                    grads: &scene.grads,
                    map,
                };
                let mut img = rasterize_merged(
                    w,
                    h,
                    polys,
                    &scene.colors,
                    back,
                    ops.merge,
                    Some(&shading),
                    workers,
                );
                if width > 0.0 {
                    let cov = stroke_coverage(w, h, polys, width as f64 * 0.5);
                    for (p, c) in img.iter_mut().zip(&cov) {
                        *p = over(*p, s.outline_color, *c);
                    }
                }
                img
            };
            let above = ops.rep_composite == Composite::Above;
            if copies == 1 && opacities[0] == 1.0 {
                draw_copy(&polys, &maps[0], &scene.backing)
            } else if copies > 1 && coincident {
                // Only copy zero has pre-warp gap fill. The other copies all
                // share the same samples, including fractional edge coverage.
                let repeated = draw_copy(&polys, &maps[1], &[]);
                let mut base = if scene.backing.iter().any(|&r| r != 0) {
                    draw_copy(&polys, &maps[0], &scene.backing)
                } else {
                    repeated.clone()
                };
                for_each_row_chunk(&mut base, w, workers, |row, chunk| {
                    for (p, &src) in chunk.iter_mut().zip(&repeated[row * w..]) {
                        *p = composite_coincident(*p, src, &opacities, above);
                    }
                });
                base
            } else {
                let mut order: Vec<usize> = (0..copies as usize).collect();
                if !above {
                    order.reverse();
                }
                let mut acc: Option<Vec<Rgba>> = None;
                for i in order {
                    let opacity = opacities[i];
                    if opacity == 0.0 {
                        acc.get_or_insert_with(|| vec![[0.0; 4]; w * h]);
                        continue;
                    }
                    let own;
                    let (polys, back) = if i == 0 {
                        (&polys[..], &scene.backing[..])
                    } else {
                        own = polys_of(&maps[i]);
                        (&own[..], &[][..])
                    };
                    let img = draw_copy(polys, &maps[i], back);
                    acc = Some(match acc {
                        None if opacity == 1.0 => img,
                        prev => {
                            let mut dst = prev.unwrap_or_else(|| vec![[0.0; 4]; w * h]);
                            for_each_row_chunk(&mut dst, w, workers, |row, chunk| {
                                for (d, &p) in chunk.iter_mut().zip(&img[row * w..]) {
                                    *d = over(*d, [p[0], p[1], p[2]], p[3] * opacity);
                                }
                            });
                            dst
                        }
                    });
                }
                acc.unwrap_or_else(|| vec![[0.0; 4]; w * h])
            }
        }
        View::Paths | View::Overlay => {
            let mut img = if s.view == View::Overlay {
                input.pixels.clone()
            } else {
                vec![[0.0; 4]; w * h]
            };
            let hw = (width.max(px) * 0.5).max(0.5) as f64;
            let mut all = polys;
            if !coincident {
                for map in &maps[1..] {
                    all.extend(polys_of(map));
                }
            }
            let cov = stroke_coverage(w, h, &all, hw);
            for (p, c) in img.iter_mut().zip(&cov) {
                *p = over(*p, PATH_COLOR, *c);
            }
            for r in &scene.regions {
                for a in &r.path {
                    let (cx, cy) = (a.p[0].floor() as i64, a.p[1].floor() as i64);
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (x, y) = (cx + dx, cy + dy);
                            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                                let p = &mut img[y as usize * w + x as usize];
                                *p = over(*p, ANCHOR_COLOR, 1.0);
                            }
                        }
                    }
                }
            }
            for_each_row_chunk(&mut img, w, workers, |_, chunk| {
                for p in chunk {
                    if p[3] <= 0.0 {
                        *p = [0.0; 4];
                    }
                }
            });
            img
        }
    };
    Image::new(w, h, pixels)
}

/// Render the whole image.
pub fn render(s: Settings, input: &Image) -> Image {
    let scene = vectorize(&s, input);
    draw(&s, input, &scene)
}

/// Render the whole image and keep `region` (the part AE asked for).
pub fn render_region(s: Settings, input: &Image, region: Region) -> Image {
    render(s, input).crop(region)
}
