//! Voronize — a Voronoi mosaic with image-adaptive cell density.
//!
//! A port of the author's own Sa_voronize (After Effects, C++,
//! v1.1.0). The maths is a close transcription of the original's
//! self-contained `Sa_voronizeMath.h` (plus the shared scalar helpers
//! of its `SaMath.h`), and the renderer follows `Sa_voronize.cpp`'s
//! two paths — the scalar ("legacy") path used when Cell Width and
//! Cell Height are not independent, and the normalized "metric" path
//! used when they are. Behavioural notes that matter:
//!
//! * Sites are a jittered grid (jitter capped at half a cell, which
//!   keeps the bounded neighbourhood searches exact), hashed from
//!   their cell index — no state, identical on every thread and
//!   frame.
//! * Density modes beyond Uniform place seeds by a bounded scatter:
//!   every analysis block (4x the cell size) is subdivided into 4x4
//!   candidate subcells, each surviving with a probability driven by
//!   the block's analysis value (luminance / saturation / hue / edge
//!   strength, auto-stretched to the frame's observed range, then
//!   user Levels, then optional inversion). A block whose subcells
//!   all fail keeps its highest-probability one, so no block is ever
//!   empty and the search reach stays bounded.
//! * The outline uses the *true* distance to the nearest cell edge
//!   (perpendicular-bisector construction, after Inigo Quilez), not
//!   the cheaper second-nearest-minus-nearest distance, which thins
//!   to a false point at sharp cell corners.
//! * The density map may come from a second, reference layer (the
//!   Map Layer parameter). It is read in layer coordinates with
//!   edge-clamped samples — never stretched to fit. With no layer
//!   chosen (or an empty one) the effect's own layer is the map.
//! * Corner Smooth is a whole-frame second pass (see
//!   [`corner_smooth`]); the kit always renders the whole layer and
//!   crops, so it always sees a complete frame — the original's
//!   PreRender full-frame check is unnecessary here.
//! * The original's Map Histogram custom UI is omitted (the kit has
//!   no arbitrary-draw parameter UI); the Levels controls it
//!   visualised are all present and behave identically.
//! * Working space is premultiplied, like the original: the input
//!   (straight at the kit boundary) is premultiplied on entry and
//!   the finished frame unpremultiplied on exit.
//! * The two `powf` calls of the original (density shaping, Levels
//!   gamma) go through `ae_detmath` so the preview and the .aex
//!   agree bit for bit on every platform; everything else is
//!   fixed-order f32 arithmetic. Against the C++ original the
//!   standard is the reference implementation + property tests +
//!   look, not bit-exactness (the original uses platform libm).
//!
//! Corner Smooth is a scoped port of loilo-inc/smooth (Apache-2.0),
//! <https://github.com/loilo-inc/smooth> — its "up corner" and "down
//! corner" cases — carried over from the original plug-in, whose
//! LICENSE file records the same attribution.

use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::image::{finite_or_zero, sanitize, Image};
use ae_plugin_kit::parallel::{workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};

// Explicit paths: this file is also compiled by other crates through
// `#[path]`, and all must find the same neighbours.
#[path = "corners.rs"]
mod corners;
#[path = "field.rs"]
mod field;
#[path = "lanes.rs"]
mod lanes;
#[path = "render.rs"]
mod render;

use corners::corner_smooth;
use render::render_frame;

// ---------------------------------------------------------------------
// Parameters (the original's registered ranges and defaults)
// ---------------------------------------------------------------------

pub const MIN_CELL_SIZE: f32 = 1.0;
pub const MAX_CELL_SIZE: f32 = 2000.0;
pub const MIN_JITTER: f32 = 0.0; // percent
pub const MAX_JITTER: f32 = 100.0; // percent
pub const MIN_SEED: i32 = 0;
pub const MAX_SEED: i32 = 10000;
pub const MIN_GAMMA: f32 = 0.10;
pub const MAX_GAMMA: f32 = 9.99;
pub const MIN_DETAIL_GAIN: f32 = 0.0;
pub const MAX_DETAIL_GAIN: f32 = 200.0;

/// The slider's range end for Detail Gain (larger values can be typed in).
pub const SLIDER_MAX_DETAIL_GAIN: f32 = 40.0;
pub const MAX_EDGE_WIDTH: f32 = 400.0;

/// Half a cell: past this the bounded searches stop being exact.
const JITTER_MAX: f32 = 0.5;
/// Hard cap on the density-adaptive cell-size multiplier (fixed, so
/// the analysis reach is a known worst case).
const DENSITY_BLOCK_MULT: f32 = 4.0;
/// Candidate subcells per side of an analysis block.
const SCATTER_SUBDIV: i32 = 4;
/// Upper bound on scatter candidates gathered for one query: a 5x5
/// block neighbourhood, `SCATTER_SUBDIV^2` candidates per block.
const SCATTER_MAXC: usize = 25 * 16;
/// Side of the scatter spatial index: 5 blocks * `SCATTER_SUBDIV`.
const SCATTER_GRID_SIDE: i32 = 5 * SCATTER_SUBDIV;
const SCATTER_GRID_BINS: usize = (SCATTER_GRID_SIDE * SCATTER_GRID_SIDE) as usize;
/// Sites in the fixed 5x5 Uniform neighbourhood.
const UNIFORM_TILE_SITES: usize = 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensityMode {
    Uniform = 1,
    Luminance = 2,
    Saturation = 3,
    Hue = 4,
    Edge = 5,
}

impl DensityMode {
    pub const LABELS: [&str; 5] = ["Uniform", "Luminance", "Saturation", "Hue", "Edge Detect"];
    pub const DEFAULT: Self = Self::Uniform;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::Luminance,
            3 => Self::Saturation,
            4 => Self::Hue,
            5 => Self::Edge,
            _ => Self::Uniform,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleMode {
    Center = 1,
    ApproxAverage = 2,
}

impl SampleMode {
    pub const LABELS: [&str; 2] = ["Center", "Approx Average"];
    pub const DEFAULT: Self = Self::Center;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::ApproxAverage,
            _ => Self::Center,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    Image = 1,
    Borders = 2,
    Distance = 3,
    Seeds = 4,
}

impl OutputMode {
    pub const LABELS: [&str; 4] = ["Image", "Borders", "Distance", "Seeds"];
    pub const DEFAULT: Self = Self::Image;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::Borders,
            3 => Self::Distance,
            4 => Self::Seeds,
            _ => Self::Image,
        }
    }
}

/// Effect settings, in the units the parameter registrations use
/// (percentages as fractions, sizes in full-resolution pixels);
/// [`Settings::resolved`] applies the host downsampling and the
/// original's clamps to produce the render context.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub cell_size: f32,
    pub independent_size: bool,
    pub cell_width: f32,
    pub cell_height: f32,
    /// Jitter as a fraction (the UI shows percent); the internal
    /// jitter is this times [`JITTER_MAX`], as in the original.
    pub jitter: f32,
    pub seed: i32,
    pub sample_mode: SampleMode,
    pub density_mode: DensityMode,
    pub invert_map: bool,
    /// Map Levels black point, 0..1.
    pub levels_black: f32,
    /// Map Levels white point, 0..1.
    pub levels_white: f32,
    pub levels_gamma: f32,
    /// Density Strength, 0..1.
    pub density_strength: f32,
    /// Min Density, 0..1.
    pub min_density: f32,
    /// Edge Detect Gain.
    pub edge_detect_gain: f32,
    pub edge_on: bool,
    pub edge_width: f32,
    pub edge_color: [f32; 3],
    /// Edge Opacity, 0..1.
    pub edge_opacity: f32,
    pub hard_edge: bool,
    pub output_mode: OutputMode,
    /// Amount (blend with the source), 0..1.
    pub amount: f32,
    /// Corner Smooth strength, 0..1.
    pub corner_smooth: f32,
    pub crop_to_source_bounds: bool,
    /// Host downsampling as the original computes it:
    /// `0.5 * (downsample_x + downsample_y)`, 1 at full resolution.
    pub downsample: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            cell_size: 24.0,
            independent_size: false,
            cell_width: 24.0,
            cell_height: 24.0,
            jitter: 1.0,
            seed: 1,
            sample_mode: SampleMode::DEFAULT,
            density_mode: DensityMode::DEFAULT,
            invert_map: false,
            levels_black: 0.0,
            levels_white: 1.0,
            levels_gamma: 1.0,
            density_strength: 1.0,
            min_density: 0.10,
            edge_detect_gain: 10.0,
            edge_on: true,
            edge_width: 0.0,
            edge_color: [0.0, 0.0, 0.0],
            edge_opacity: 1.0,
            hard_edge: false,
            output_mode: OutputMode::DEFAULT,
            amount: 1.0,
            corner_smooth: 0.5,
            crop_to_source_bounds: false,
            downsample: 1.0,
        }
    }
}

// ---------------------------------------------------------------------
// Scalar helpers (SaMath.h) and the deterministic hash
// ---------------------------------------------------------------------

fn clampf(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn clamp01(v: f32) -> f32 {
    clampf(v, 0.0, 1.0)
}

fn clampi(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn lerpf(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Smoothstep with the edges pre-ordered by the caller (e0 < e1).
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let d = e1 - e0;
    if d == 0.0 {
        return if x < e0 { 0.0 } else { 1.0 };
    }
    let t = clamp01((x - e0) / d);
    t * t * (3.0 - 2.0 * t)
}

/// GLSL-style mod: the result carries the sign of `m`.
fn modf(x: f32, m: f32) -> f32 {
    if m == 0.0 {
        return 0.0;
    }
    let r = x % m;
    if (r < 0.0) != (m < 0.0) && r != 0.0 {
        r + m
    } else {
        r
    }
}

/// Rec. 709 luma.
fn luminance(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Undo premultiplication in place (the original's `sa_unpremul`):
/// alpha 1 is exact, alpha at or below 1e-6 has no recoverable
/// colour and becomes zero.
fn unpremul(px: &mut [f32; 4]) {
    let a = px[3];
    if a == 1.0 {
        return;
    }
    if a <= 1e-6 {
        px[0] = 0.0;
        px[1] = 0.0;
        px[2] = 0.0;
        return;
    }
    let k = 1.0 / a;
    px[0] *= k;
    px[1] *= k;
    px[2] *= k;
}

/// 32-bit integer avalanche (Wang hash), deterministic across runs
/// and machines.
fn hash_u32(mut x: u32) -> u32 {
    x = (x ^ 61) ^ (x >> 16);
    x = x.wrapping_add(x << 3);
    x = x ^ (x >> 4);
    x = x.wrapping_mul(0x27d4eb2d);
    x = x ^ (x >> 15);
    x
}

fn hash2(x: i32, y: i32) -> u32 {
    hash_u32((x as u32).wrapping_mul(0x9e3779b9) ^ hash_u32(y as u32))
}

/// Uniform float in [0, 1) from an integer lattice point and a
/// channel seed.
fn rand3(x: i32, y: i32, z: i32) -> f32 {
    (hash_u32(hash2(x, y) ^ hash_u32((z as u32).wrapping_mul(0x85ebca6b))) >> 8) as f32
        * (1.0 / 16777216.0)
}

/// The original's two `powf` calls, through ae_detmath so every
/// platform agrees bit for bit.
fn det_powf(x: f32, y: f32) -> f32 {
    ae_detmath::pow(x as f64, y as f64) as f32
}

// ---------------------------------------------------------------------
// Grids and tiles (Sa_voronizeMath.h)
// ---------------------------------------------------------------------

fn safe_axis(value: f32) -> f32 {
    if !(value >= MIN_CELL_SIZE) || !(value <= f32::MAX) {
        MIN_CELL_SIZE
    } else {
        value
    }
}

fn clamp_render_axis(value: f32, maximum: f32) -> f32 {
    let value = safe_axis(value);
    let maximum = safe_axis(maximum);
    if value > maximum {
        maximum
    } else {
        value
    }
}

fn resolve_cell_size(size: f32, independent_size: bool, width: f32, height: f32) -> (f32, f32) {
    (
        safe_axis(if independent_size { width } else { size }),
        safe_axis(if independent_size { height } else { size }),
    )
}

/// Independent Width/Height switches the renderer to the metric
/// path, whatever the two sizes are.
fn use_metric_path(independent_size: bool) -> bool {
    independent_size
}

/// The scalar grid (equal cell width and height).
#[derive(Clone, Copy)]
struct Voronize {
    size: f32,
    inv_size: f32,
    jitter: f32,
    seed: i32,
}

impl Voronize {
    fn new(size: f32, jitter: f32, seed: i32) -> Self {
        let size = if !(size >= MIN_CELL_SIZE) {
            MIN_CELL_SIZE
        } else {
            size
        };
        Self {
            size,
            inv_size: 1.0 / size,
            jitter: clampf(jitter, 0.0, JITTER_MAX),
            seed,
        }
    }

    /// Position of the site owned by grid cell (ix, iy), in pixels.
    /// Hashed, not stored: identical on every thread and frame.
    fn site(&self, ix: i32, iy: i32) -> (f32, f32) {
        let jx = rand3(ix, iy, self.seed) - 0.5;
        let jy = rand3(ix, iy, self.seed + 977) - 0.5;
        (
            (ix as f32 + 0.5 + jx * (self.jitter * 2.0)) * self.size,
            (iy as f32 + 0.5 + jy * (self.jitter * 2.0)) * self.size,
        )
    }
}

/// The independent-size grid: nearest sites are evaluated in
/// normalized grid space; physical coordinates are kept only for
/// sampling and distances.
#[derive(Clone, Copy)]
#[allow(dead_code)] // inv_size_* mirror the original struct; the searches divide directly
struct Metric {
    size_x: f32,
    size_y: f32,
    inv_size_x: f32,
    inv_size_y: f32,
    jitter: f32,
    seed: i32,
}

impl Metric {
    fn new(size_x: f32, size_y: f32, jitter: f32, seed: i32) -> Self {
        let size_x = safe_axis(size_x);
        let size_y = safe_axis(size_y);
        Self {
            size_x,
            size_y,
            inv_size_x: 1.0 / size_x,
            inv_size_y: 1.0 / size_y,
            jitter: clampf(jitter, 0.0, JITTER_MAX),
            seed,
        }
    }

    /// The site of grid cell (ix, iy), in cells and in pixels.
    fn site(&self, ix: i32, iy: i32) -> ([f32; 2], [f32; 2]) {
        let jx = (rand3(ix, iy, self.seed) - 0.5) * 2.0 * self.jitter;
        let jy = (rand3(ix, iy, self.seed + 977) - 0.5) * 2.0 * self.jitter;
        let u = [ix as f32 + 0.5 + jx, iy as f32 + 0.5 + jy];
        (u, [u[0] * self.size_x, u[1] * self.size_y])
    }
}

/// The fixed 5x5 site neighbourhood for one Uniform query cell.
/// Site order is row-major; the searches break exact-distance ties
/// toward the first site in the array.
#[derive(Clone)]
struct UniformTile {
    sx: [f32; UNIFORM_TILE_SITES],
    sy: [f32; UNIFORM_TILE_SITES],
    origin_x: i32,
    origin_y: i32,
    cell: f32,
}

impl UniformTile {
    fn new(v: &Voronize, query_x: i32, query_y: i32) -> Self {
        let mut tile = Self {
            sx: [0.0; UNIFORM_TILE_SITES],
            sy: [0.0; UNIFORM_TILE_SITES],
            origin_x: query_x - 2,
            origin_y: query_y - 2,
            cell: v.size,
        };
        let mut k = 0;
        for j in 0..5 {
            for i in 0..5 {
                let (sx, sy) = v.site(tile.origin_x + i, tile.origin_y + j);
                tile.sx[k] = sx;
                tile.sy[k] = sy;
                k += 1;
            }
        }
        tile
    }
}

#[derive(Clone)]
struct MetricUniformTile {
    ux: [f32; UNIFORM_TILE_SITES],
    uy: [f32; UNIFORM_TILE_SITES],
    px: [f32; UNIFORM_TILE_SITES],
    py: [f32; UNIFORM_TILE_SITES],
    origin_x: i32,
    origin_y: i32,
}

impl MetricUniformTile {
    fn new(v: &Metric, query_x: i32, query_y: i32) -> Self {
        let mut tile = Self {
            ux: [0.0; UNIFORM_TILE_SITES],
            uy: [0.0; UNIFORM_TILE_SITES],
            px: [0.0; UNIFORM_TILE_SITES],
            py: [0.0; UNIFORM_TILE_SITES],
            origin_x: query_x - 2,
            origin_y: query_y - 2,
        };
        let mut k = 0;
        for j in 0..5 {
            for i in 0..5 {
                let ix = tile.origin_x + i;
                let iy = tile.origin_y + j;
                ([tile.ux[k], tile.uy[k]], [tile.px[k], tile.py[k]]) = v.site(ix, iy);
                k += 1;
            }
        }
        tile
    }
}

/// Accepted scatter candidates for one query block's 5x5 block
/// neighbourhood, with a fixed spatial index: each of the 20x20
/// subcell bins holds at most one candidate.
#[derive(Clone)]
struct ScatterTile {
    sx: [f32; SCATTER_MAXC],
    sy: [f32; SCATTER_MAXC],
    bin_to_candidate: [i32; SCATTER_GRID_BINS],
    count: usize,
    origin_gx: i32,
    origin_gy: i32,
    cell: f32,
}

impl ScatterTile {
    fn new(query_bx: i32, query_by: i32, cell: f32) -> Self {
        Self {
            sx: [0.0; SCATTER_MAXC],
            sy: [0.0; SCATTER_MAXC],
            bin_to_candidate: [-1; SCATTER_GRID_BINS],
            count: 0,
            origin_gx: (query_bx - 2) * SCATTER_SUBDIV,
            origin_gy: (query_by - 2) * SCATTER_SUBDIV,
            cell,
        }
    }

    fn add(&mut self, gx: i32, gy: i32, sx: f32, sy: f32) {
        let local_x = gx - self.origin_gx;
        let local_y = gy - self.origin_gy;
        if local_x < 0
            || local_x >= SCATTER_GRID_SIDE
            || local_y < 0
            || local_y >= SCATTER_GRID_SIDE
            || self.count >= SCATTER_MAXC
        {
            return;
        }
        let k = self.count;
        self.count += 1;
        self.sx[k] = sx;
        self.sy[k] = sy;
        self.bin_to_candidate[(local_y * SCATTER_GRID_SIDE + local_x) as usize] = k as i32;
    }
}

/// The metric scatter tile: normalized coordinates choose cells,
/// physical coordinates feed sampling and pixel distances.
#[derive(Clone)]
struct MetricScatterTile {
    ux: [f32; SCATTER_MAXC],
    uy: [f32; SCATTER_MAXC],
    px: [f32; SCATTER_MAXC],
    py: [f32; SCATTER_MAXC],
    bin_to_candidate: [i32; SCATTER_GRID_BINS],
    count: usize,
    origin_gx: i32,
    origin_gy: i32,
    cell_x: f32,
    cell_y: f32,
}

impl MetricScatterTile {
    fn new(query_bx: i32, query_by: i32, cell_x: f32, cell_y: f32) -> Self {
        Self {
            ux: [0.0; SCATTER_MAXC],
            uy: [0.0; SCATTER_MAXC],
            px: [0.0; SCATTER_MAXC],
            py: [0.0; SCATTER_MAXC],
            bin_to_candidate: [-1; SCATTER_GRID_BINS],
            count: 0,
            origin_gx: (query_bx - 2) * SCATTER_SUBDIV,
            origin_gy: (query_by - 2) * SCATTER_SUBDIV,
            cell_x: safe_axis(cell_x),
            cell_y: safe_axis(cell_y),
        }
    }

    /// `ux`/`uy` are candidate positions in scatter-subcell units.
    /// The add order remains the caller's row-major order.
    fn add(&mut self, gx: i32, gy: i32, ux: f32, uy: f32) {
        let local_x = gx - self.origin_gx;
        let local_y = gy - self.origin_gy;
        if local_x < 0
            || local_x >= SCATTER_GRID_SIDE
            || local_y < 0
            || local_y >= SCATTER_GRID_SIDE
            || self.count >= SCATTER_MAXC
        {
            return;
        }
        let k = self.count;
        self.count += 1;
        self.ux[k] = ux;
        self.uy[k] = uy;
        self.px[k] = ux * self.cell_x;
        self.py[k] = uy * self.cell_y;
        self.bin_to_candidate[(local_y * SCATTER_GRID_SIDE + local_x) as usize] = k as i32;
    }
}

/// What a nearest/border search returns: the winning site's
/// position, the true distance to the nearest cell edge, the site
/// on the far side of that edge, and the array indices of both
/// (the renderer reuses colours sampled once per site).
#[derive(Clone, Copy, Default)]
#[allow(dead_code)] // site/neighbour indices are asserted by the oracle tests
struct EdgeGeom {
    d1: f32,
    border: f32,
    nx: f32,
    ny: f32,
    sx: f32,
    sy: f32,
    site_index: i32,
    neighbour_index: i32,
}

/// Nearest and second-nearest site to (px, py) over the 3x3
/// neighbourhood — exact under the jitter cap. Part of the
/// ported math surface (the renderers use the tile searches).
#[allow(dead_code)]
fn nearest(v: &Voronize, px: f32, py: f32) -> (i32, i32, f32, f32, f32, f32) {
    let cx = (px * v.inv_size).floor() as i32;
    let cy = (py * v.inv_size).floor() as i32;
    let mut best = 1e30f32;
    let mut second = 1e30f32;
    let (mut bx, mut by) = (cx, cy);
    let (mut bsx, mut bsy) = (px, py);
    for j in -1..=1 {
        for i in -1..=1 {
            let (gx, gy) = (cx + i, cy + j);
            let (qx, qy) = v.site(gx, gy);
            let dx = qx - px;
            let dy = qy - py;
            let d = dx * dx + dy * dy;
            if d < best {
                second = best;
                best = d;
                bx = gx;
                by = gy;
                bsx = qx;
                bsy = qy;
            } else if d < second {
                second = d;
            }
        }
    }
    (bx, by, bsx, bsy, best.sqrt(), second.sqrt())
}

/// True distance from (px, py) to the nearest edge of its own
/// Voronoi cell, over a caller-supplied candidate list: the
/// minimum, over every other site, of the perpendicular distance
/// to the bisector plane between the nearest site and that site
/// (Inigo Quilez's construction). Correct along the entire edge,
/// including right up to a vertex — unlike d2-d1.
fn edge_from_sites(sxs: &[f32], sys: &[f32], px: f32, py: f32) -> EdgeGeom {
    let n = sxs.len();
    let mut bi = 0usize;
    let mut best = 1e30f32;
    for k in 0..n {
        let dx = sxs[k] - px;
        let dy = sys[k] - py;
        let d = dx * dx + dy * dy;
        if d < best {
            best = d;
            bi = k;
        }
    }
    let mrx = sxs[bi] - px;
    let mry = sys[bi] - py;
    let mut bo = bi;
    let mut min_border = 1e30f32;
    for k in 0..n {
        if k == bi {
            continue;
        }
        let rx = sxs[k] - px;
        let ry = sys[k] - py;
        let ex = rx - mrx;
        let ey = ry - mry;
        let elen2 = ex * ex + ey * ey;
        if elen2 < 1e-8 {
            continue; // two sites landed on the same point
        }
        let elen = elen2.sqrt();
        let d = ((mrx + rx) * 0.5 * ex + (mry + ry) * 0.5 * ey) / elen;
        if d < min_border {
            min_border = d;
            bo = k;
        }
    }
    EdgeGeom {
        d1: best.sqrt(),
        border: if min_border < 1e30 { min_border } else { 0.0 },
        nx: sxs[bo],
        ny: sys[bo],
        sx: sxs[bi],
        sy: sys[bi],
        site_index: bi as i32,
        neighbour_index: bo as i32,
    }
}

/// [`edge_from_sites`] over the 5x5 hash lattice around the query
/// point's own cell.
#[allow(dead_code)]
fn edge(v: &Voronize, px: f32, py: f32) -> EdgeGeom {
    let cx = (px * v.inv_size).floor() as i32;
    let cy = (py * v.inv_size).floor() as i32;
    let mut sxs = [0.0f32; UNIFORM_TILE_SITES];
    let mut sys = [0.0f32; UNIFORM_TILE_SITES];
    let mut idx = 0;
    for j in -2..=2 {
        for i in -2..=2 {
            let (sx, sy) = v.site(cx + i, cy + j);
            sxs[idx] = sx;
            sys[idx] = sy;
            idx += 1;
        }
    }
    edge_from_sites(&sxs, &sys, px, py)
}

/// Visit the Uniform tile indices of one ring (radius 0..=2)
/// around the centre index.
fn uniform_visit_ring(radius: i32, visit: &mut impl FnMut(i32)) {
    let x0 = 2 - radius;
    let x1 = 2 + radius;
    let y0 = 2 - radius;
    let y1 = 2 + radius;
    if radius == 0 {
        visit(2 * 5 + 2);
        return;
    }
    for x in x0..=x1 {
        visit(y0 * 5 + x);
        visit(y1 * 5 + x);
    }
    for y in (y0 + 1)..y1 {
        visit(y * 5 + x0);
        visit(y * 5 + x1);
    }
}

/// Lower bound on the distance from the query point to any site
/// in an unvisited Uniform cell. Jitter never moves a site outside
/// its own cell, so the nearest unvisited cell boundary is a
/// conservative site-distance bound.
fn uniform_outside_lower(tile: &UniformTile, radius: i32, px: f32, py: f32, pad: f32) -> f32 {
    if radius >= 2 {
        return 1e30;
    }
    let x0 = 2 - radius;
    let x1 = 2 + radius;
    let y0 = 2 - radius;
    let y1 = 2 + radius;
    let left = px - (tile.origin_x + x0) as f32 * tile.cell - pad;
    let right = (tile.origin_x + x1 + 1) as f32 * tile.cell - px - pad;
    let top = py - (tile.origin_y + y0) as f32 * tile.cell - pad;
    let bottom = (tile.origin_y + y1 + 1) as f32 * tile.cell - py - pad;
    let lr = left.min(right);
    let tb = top.min(bottom);
    let lower = lr.min(tb);
    if lower > 0.0 {
        lower
    } else {
        0.0
    }
}

/// Exact-result spatial search for a Uniform 5x5 tile: ring by
/// ring, with the original's conservative early-outs. Index ties
/// reproduce [`edge_from_sites`]' first-in-array rule.
fn edge_from_uniform_tile(tile: &UniformTile, px: f32, py: f32) -> EdgeGeom {
    let bound_pad =
        32.0 * f32::EPSILON * (px.abs() + py.abs() + tile.cell + 1.0) + tile.cell * 1.0e-6;
    let mut bi: i32 = -1;
    let mut best = 1e30f32;
    for radius in 0..=2 {
        uniform_visit_ring(radius, &mut |k| {
            let k = k as usize;
            let dx = tile.sx[k] - px;
            let dy = tile.sy[k] - py;
            let d = dx * dx + dy * dy;
            if d < best || (d == best && (bi < 0 || (k as i32) < bi)) {
                best = d;
                bi = k as i32;
            }
        });
        let lower = uniform_outside_lower(tile, radius, px, py, bound_pad);
        if lower >= 1e30 || lower * lower > best {
            break;
        }
    }

    let biu = bi as usize;
    let mrx = tile.sx[biu] - px;
    let mry = tile.sy[biu] - py;
    let nearest = best.sqrt();
    let mut bo = bi;
    let mut min_border = 1e30f32;
    for radius in 0..=2 {
        uniform_visit_ring(radius, &mut |k| {
            if k == bi {
                return;
            }
            let k = k as usize;
            let rx = tile.sx[k] - px;
            let ry = tile.sy[k] - py;
            let ex = rx - mrx;
            let ey = ry - mry;
            let elen2 = ex * ex + ey * ey;
            if elen2 < 1e-8 {
                return;
            }
            let elen = elen2.sqrt();
            let d = ((mrx + rx) * 0.5 * ex + (mry + ry) * 0.5 * ey) / elen;
            if d < min_border || (d == min_border && (k as i32) < bo) {
                min_border = d;
                bo = k as i32;
            }
        });
        let lower = uniform_outside_lower(tile, radius, px, py, bound_pad);
        if lower >= 1e30 {
            break;
        }
        let conservative = (lower - nearest) * 0.5 - bound_pad;
        if conservative > min_border {
            break;
        }
    }

    EdgeGeom {
        d1: nearest,
        border: if min_border < 1e30 { min_border } else { 0.0 },
        nx: tile.sx[bo as usize],
        ny: tile.sy[bo as usize],
        sx: tile.sx[biu],
        sy: tile.sy[biu],
        site_index: bi,
        neighbour_index: bo,
    }
}

/// Exhaustive metric-space nearest and border search over the
/// Uniform metric tile (no ring early-outs: the normalized winner
/// and its physical border metric are the contract).
fn edge_from_metric_uniform_tile(
    v: &Metric,
    tile: &MetricUniformTile,
    px: f32,
    py: f32,
) -> EdgeGeom {
    let ux = px / v.size_x;
    let uy = py / v.size_y;
    let mut bi = 0usize;
    let mut best = 1e30f32;
    for k in 0..UNIFORM_TILE_SITES {
        let dx = tile.ux[k] - ux;
        let dy = tile.uy[k] - uy;
        let d = dx * dx + dy * dy;
        if d < best {
            best = d;
            bi = k;
        }
    }
    let mut bo = bi;
    let mut min_border = 1e30f32;
    for k in 0..UNIFORM_TILE_SITES {
        if k == bi {
            continue;
        }
        let vx = tile.ux[k] - tile.ux[bi];
        let vy = tile.uy[k] - tile.uy[bi];
        let numerator = (vx * (ux - 0.5 * (tile.ux[bi] + tile.ux[k]))
            + vy * (uy - 0.5 * (tile.uy[bi] + tile.uy[k])))
            .abs();
        let denominator =
            ((vx / v.size_x) * (vx / v.size_x) + (vy / v.size_y) * (vy / v.size_y)).sqrt();
        if denominator == 0.0 {
            continue;
        }
        let border = numerator / denominator;
        if border < min_border {
            min_border = border;
            bo = k;
        }
    }
    let dx = tile.px[bi] - px;
    let dy = tile.py[bi] - py;
    EdgeGeom {
        d1: (dx * dx + dy * dy).sqrt(),
        border: if min_border < 1e30 { min_border } else { 0.0 },
        nx: tile.px[bo],
        ny: tile.py[bo],
        sx: tile.px[bi],
        sy: tile.py[bi],
        site_index: bi as i32,
        neighbour_index: bo as i32,
    }
}

/// Visit the scatter bins of one ring around (qx, qy) in the
/// 20x20 index.
fn scatter_visit_ring(
    bins: &[i32; SCATTER_GRID_BINS],
    qx: i32,
    qy: i32,
    radius: i32,
    visit: &mut impl FnMut(i32),
) {
    let side = SCATTER_GRID_SIDE;
    let mut x0 = qx - radius;
    let mut x1 = qx + radius;
    let mut y0 = qy - radius;
    let mut y1 = qy + radius;
    if x0 < 0 {
        x0 = 0;
    }
    if y0 < 0 {
        y0 = 0;
    }
    if x1 >= side {
        x1 = side - 1;
    }
    if y1 >= side {
        y1 = side - 1;
    }
    if radius == 0 {
        let k = bins[(qy * side + qx) as usize];
        if k >= 0 {
            visit(k);
        }
        return;
    }
    for x in x0..=x1 {
        let k = bins[(y0 * side + x) as usize];
        if k >= 0 {
            visit(k);
        }
        if y1 != y0 {
            let k = bins[(y1 * side + x) as usize];
            if k >= 0 {
                visit(k);
            }
        }
    }
    for y in (y0 + 1)..y1 {
        let k = bins[(y * side + x0) as usize];
        if k >= 0 {
            visit(k);
        }
        if x1 != x0 {
            let k = bins[(y * side + x1) as usize];
            if k >= 0 {
                visit(k);
            }
        }
    }
}

/// Conservative lower bound on the distance from the query to any
/// subcell outside the square of rings already visited (scalar
/// scatter version). `pad` expands the unvisited region toward
/// the query to cover float boundary rounding.
fn scatter_outside_lower(
    origin_gx: i32,
    origin_gy: i32,
    cell: f32,
    qx: i32,
    qy: i32,
    radius: i32,
    px: f32,
    py: f32,
    pad: f32,
) -> f32 {
    let side = SCATTER_GRID_SIDE;
    let mut x0 = qx - radius;
    let mut x1 = qx + radius;
    let mut y0 = qy - radius;
    let mut y1 = qy + radius;
    if x0 < 0 {
        x0 = 0;
    }
    if y0 < 0 {
        y0 = 0;
    }
    if x1 >= side {
        x1 = side - 1;
    }
    if y1 >= side {
        y1 = side - 1;
    }
    let mut lower = 1e30f32;
    if x0 > 0 {
        let boundary = (origin_gx + x0) as f32 * cell;
        let d = px - boundary - pad;
        let d = if d > 0.0 { d } else { 0.0 };
        if d < lower {
            lower = d;
        }
    }
    if x1 + 1 < side {
        let boundary = (origin_gx + x1 + 1) as f32 * cell;
        let d = boundary - px - pad;
        let d = if d > 0.0 { d } else { 0.0 };
        if d < lower {
            lower = d;
        }
    }
    if y0 > 0 {
        let boundary = (origin_gy + y0) as f32 * cell;
        let d = py - boundary - pad;
        let d = if d > 0.0 { d } else { 0.0 };
        if d < lower {
            lower = d;
        }
    }
    if y1 + 1 < side {
        let boundary = (origin_gy + y1 + 1) as f32 * cell;
        let d = boundary - py - pad;
        let d = if d > 0.0 { d } else { 0.0 };
        if d < lower {
            lower = d;
        }
    }
    lower
}

/// Exact-result spatial search for an adaptive scatter tile. The
/// nearest pass stops only when every unvisited subcell is
/// farther than the best exact squared distance already seen;
/// after the nearest site is fixed, a candidate at query distance
/// R and nearest distance r cannot put their bisector closer than
/// (R-r)/2, which bounds the border pass. Comparisons use the
/// original candidate index as a tie break, reproducing
/// [`edge_from_sites`]' first-in-array result even though
/// candidates are visited in spatial order.
fn edge_from_scatter_tile(
    tile: &ScatterTile,
    query_gx: i32,
    query_gy: i32,
    px: f32,
    py: f32,
) -> EdgeGeom {
    let side = SCATTER_GRID_SIDE;
    let mut qx = query_gx - tile.origin_gx;
    let mut qy = query_gy - tile.origin_gy;
    if qx < 0 {
        qx = 0;
    }
    if qy < 0 {
        qy = 0;
    }
    if qx >= side {
        qx = side - 1;
    }
    if qy >= side {
        qy = side - 1;
    }
    let rx = if qx > side - 1 - qx {
        qx
    } else {
        side - 1 - qx
    };
    let ry = if qy > side - 1 - qy {
        qy
    } else {
        side - 1 - qy
    };
    let max_radius = rx.max(ry);
    let bound_pad =
        32.0 * f32::EPSILON * (px.abs() + py.abs() + tile.cell + 1.0) + tile.cell * 1.0e-6;

    let mut bi: i32 = -1;
    let mut best = 1e30f32;
    for radius in 0..=max_radius {
        scatter_visit_ring(&tile.bin_to_candidate, qx, qy, radius, &mut |k| {
            let ku = k as usize;
            let dx = tile.sx[ku] - px;
            let dy = tile.sy[ku] - py;
            let d = dx * dx + dy * dy;
            if d < best || (d == best && (bi < 0 || k < bi)) {
                best = d;
                bi = k;
            }
        });
        if bi >= 0 {
            let lower = scatter_outside_lower(
                tile.origin_gx,
                tile.origin_gy,
                tile.cell,
                qx,
                qy,
                radius,
                px,
                py,
                bound_pad,
            );
            if lower >= 1e30 || lower * lower > best {
                break;
            }
        }
    }

    // Every one of the 25 gathered blocks contributes at least a
    // fallback, so bi is always valid for renderer-built tiles.
    let biu = bi as usize;
    let mrx = tile.sx[biu] - px;
    let mry = tile.sy[biu] - py;
    let nearest = best.sqrt();
    let mut bo = bi;
    let mut min_border = 1e30f32;
    for radius in 0..=max_radius {
        scatter_visit_ring(&tile.bin_to_candidate, qx, qy, radius, &mut |k| {
            if k == bi {
                return;
            }
            let ku = k as usize;
            let rx0 = tile.sx[ku] - px;
            let ry0 = tile.sy[ku] - py;
            let ex = rx0 - mrx;
            let ey = ry0 - mry;
            let elen2 = ex * ex + ey * ey;
            if elen2 < 1e-8 {
                return;
            }
            let elen = elen2.sqrt();
            let d = ((mrx + rx0) * 0.5 * ex + (mry + ry0) * 0.5 * ey) / elen;
            if d < min_border || (d == min_border && k < bo) {
                min_border = d;
                bo = k;
            }
        });
        if min_border < 1e30 {
            let lower_r = scatter_outside_lower(
                tile.origin_gx,
                tile.origin_gy,
                tile.cell,
                qx,
                qy,
                radius,
                px,
                py,
                bound_pad,
            );
            if lower_r >= 1e30 {
                break;
            }
            let conservative = (lower_r - nearest) * 0.5 - bound_pad;
            if conservative > min_border {
                break;
            }
        }
    }

    EdgeGeom {
        d1: nearest,
        border: if min_border < 1e30 { min_border } else { 0.0 },
        nx: tile.sx[bo as usize],
        ny: tile.sy[bo as usize],
        sx: tile.sx[biu],
        sy: tile.sy[biu],
        site_index: bi,
        neighbour_index: bo,
    }
}

/// Lower bound in normalized scatter-subcell units (metric
/// version). The unvisited boundary is physical, then each axis
/// is divided by its own pitch before the minimum is taken;
/// mixing physical Euclidean distance here would choose wrong
/// rings for anisotropic cells.
fn scatter_outside_lower_metric(
    tile: &MetricScatterTile,
    qx: i32,
    qy: i32,
    radius: i32,
    px: f32,
    py: f32,
) -> f32 {
    let side = SCATTER_GRID_SIDE;
    let mut x0 = qx - radius;
    let mut x1 = qx + radius;
    let mut y0 = qy - radius;
    let mut y1 = qy + radius;
    if x0 < 0 {
        x0 = 0;
    }
    if y0 < 0 {
        y0 = 0;
    }
    if x1 >= side {
        x1 = side - 1;
    }
    if y1 >= side {
        y1 = side - 1;
    }
    let mut lower = 1e30f32;
    if x0 > 0 {
        let boundary = (tile.origin_gx + x0) as f32 * tile.cell_x;
        let d = (px - boundary) / tile.cell_x;
        let d = if d > 0.0 { d } else { 0.0 };
        if d < lower {
            lower = d;
        }
    }
    if x1 + 1 < side {
        let boundary = (tile.origin_gx + x1 + 1) as f32 * tile.cell_x;
        let d = (boundary - px) / tile.cell_x;
        let d = if d > 0.0 { d } else { 0.0 };
        if d < lower {
            lower = d;
        }
    }
    if y0 > 0 {
        let boundary = (tile.origin_gy + y0) as f32 * tile.cell_y;
        let d = (py - boundary) / tile.cell_y;
        let d = if d > 0.0 { d } else { 0.0 };
        if d < lower {
            lower = d;
        }
    }
    if y1 + 1 < side {
        let boundary = (tile.origin_gy + y1 + 1) as f32 * tile.cell_y;
        let d = (boundary - py) / tile.cell_y;
        let d = if d > 0.0 { d } else { 0.0 };
        if d < lower {
            lower = d;
        }
    }
    lower
}

/// Exact normalized nearest-site selection and physical-pixel
/// border distance for the 5x5 metric scatter gather.
fn edge_from_metric_scatter_tile(
    tile: &MetricScatterTile,
    query_gx: i32,
    query_gy: i32,
    px: f32,
    py: f32,
) -> EdgeGeom {
    let side = SCATTER_GRID_SIDE;
    let query_ux = px / tile.cell_x;
    let query_uy = py / tile.cell_y;
    let epsilon = 32.0 * f32::EPSILON * (query_ux.abs() + query_uy.abs() + 1.0) + 1.0e-6;
    let mut qx = query_gx - tile.origin_gx;
    let mut qy = query_gy - tile.origin_gy;
    if qx < 0 {
        qx = 0;
    }
    if qy < 0 {
        qy = 0;
    }
    if qx >= side {
        qx = side - 1;
    }
    if qy >= side {
        qy = side - 1;
    }
    let rx = if qx > side - 1 - qx {
        qx
    } else {
        side - 1 - qx
    };
    let ry = if qy > side - 1 - qy {
        qy
    } else {
        side - 1 - qy
    };
    let max_radius = rx.max(ry);

    let mut bi: i32 = -1;
    let mut best = 1e30f32;
    for radius in 0..=max_radius {
        scatter_visit_ring(&tile.bin_to_candidate, qx, qy, radius, &mut |k| {
            let ku = k as usize;
            let dx = tile.ux[ku] - query_ux;
            let dy = tile.uy[ku] - query_uy;
            let d = dx * dx + dy * dy;
            if d < best || (d == best && (bi < 0 || k < bi)) {
                best = d;
                bi = k;
            }
        });
        if bi >= 0 {
            let outside_r = scatter_outside_lower_metric(tile, qx, qy, radius, px, py);
            if outside_r >= 1e30 || outside_r > best.sqrt() + epsilon {
                break;
            }
        }
    }

    if bi < 0 {
        return EdgeGeom::default();
    }

    let biu = bi as usize;
    let nearest_r = best.sqrt();
    let min_cell = tile.cell_x.min(tile.cell_y);
    let mut bo = bi;
    let mut min_border = 1e30f32;
    for radius in 0..=max_radius {
        scatter_visit_ring(&tile.bin_to_candidate, qx, qy, radius, &mut |k| {
            if k == bi {
                return;
            }
            let ku = k as usize;
            let vx = tile.ux[ku] - tile.ux[biu];
            let vy = tile.uy[ku] - tile.uy[biu];
            let numerator = (vx * (query_ux - 0.5 * (tile.ux[biu] + tile.ux[ku]))
                + vy * (query_uy - 0.5 * (tile.uy[biu] + tile.uy[ku])))
                .abs();
            let denominator = ((vx / tile.cell_x) * (vx / tile.cell_x)
                + (vy / tile.cell_y) * (vy / tile.cell_y))
                .sqrt();
            if denominator == 0.0 {
                return;
            }
            let border = numerator / denominator;
            if border < min_border || (border == min_border && k < bo) {
                min_border = border;
                bo = k;
            }
        });
        if min_border < 1e30 {
            let outside_r = scatter_outside_lower_metric(tile, qx, qy, radius, px, py);
            if outside_r >= 1e30 {
                break;
            }
            let lower_border_px = min_cell * (0.5 * (outside_r - nearest_r) - epsilon);
            if lower_border_px > min_border {
                break;
            }
        }
    }

    let dx = tile.px[biu] - px;
    let dy = tile.py[biu] - py;
    EdgeGeom {
        d1: (dx * dx + dy * dy).sqrt(),
        border: if min_border < 1e30 { min_border } else { 0.0 },
        nx: tile.px[bo as usize],
        ny: tile.py[bo as usize],
        sx: tile.px[biu],
        sy: tile.py[biu],
        site_index: bi,
        neighbour_index: bo,
    }
}

// ---------------------------------------------------------------------
// Density, Levels, band, scatter candidates
// ---------------------------------------------------------------------

/// Coverage of the band [0, width) around a boundary distance.
/// `hard` off antialiases with a smoothstep spanning the whole
/// band; `hard` on thresholds to 0/1 (or, with `smooth` > 0, ramps
/// across the narrow band centred on `width`). The renderer
/// always passes smooth = 0, as the current original does.
fn band(dist: f32, width: f32, hard: bool, smooth: f32) -> f32 {
    if width <= 0.0 {
        return 0.0;
    }
    if hard {
        if smooth <= 0.0 {
            return if dist < width { 1.0 } else { 0.0 };
        }
        let lo = if width > smooth { width - smooth } else { 0.0 };
        let hi = width + smooth;
        return 1.0 - smoothstep(lo, hi, dist);
    }
    1.0 - smoothstep(0.0, width, dist)
}

/// How likely a scatter candidate survives in a region whose
/// analysis value is `a` (0..1). strength = 0 ignores the analysis
/// (probability stays 1); min_density is the floor at a = 0,
/// strength = 1.
fn density_probability(a: f32, strength: f32, min_density: f32) -> f32 {
    let a = clamp01(a);
    let strength = clamp01(strength);
    let min_density = clamp01(min_density);
    let shaped = det_powf(a, 0.65);
    let floor_p = lerpf(min_density, 1.0, shaped);
    lerpf(1.0, floor_p, strength)
}

/// Effective cell-size multiplier for a survival probability `p`
/// (Poisson spacing scales as 1/sqrt(density)), clamped to
/// `max_mult`. Part of the ported math surface; the renderer's
/// reach bound uses the fixed [`DENSITY_BLOCK_MULT`] instead.
#[allow(dead_code)]
fn density_mult(p: f32, max_mult: f32) -> f32 {
    let max_mult = if max_mult < 1.0 { 1.0 } else { max_mult };
    let p = if p < 1e-4 { 1e-4 } else { p };
    if p >= 1.0 {
        return 1.0;
    }
    clampf(1.0 / p.sqrt(), 1.0, max_mult)
}

fn feature_scale(feature_x: f32, feature_y: f32) -> f32 {
    let feature_x = safe_axis(feature_x);
    let feature_y = safe_axis(feature_y);
    (feature_x * feature_y).sqrt()
}

/// The Approx Average tap offsets of the metric path.
fn average_offsets(feature_x: f32, feature_y: f32) -> (i32, i32) {
    let mut ox = (safe_axis(feature_x) * 0.18) as i32;
    let mut oy = (safe_axis(feature_y) * 0.18) as i32;
    if ox < 1 {
        ox = 1;
    }
    if oy < 1 {
        oy = 1;
    }
    (ox, oy)
}

/// The checkout margin the original's PreRender requests. The kit
/// port checks out the whole layer instead (Corner Smooth needs
/// the complete frame, and a partial render is a crop of the whole
/// result), so this is kept — and unit-tested — as part of the
/// ported math surface, and quoted in the track README.
#[allow(dead_code)]
fn prerender_margin(size_x: f32, size_y: f32, density_uniform: bool) -> i32 {
    let axis_x = safe_axis(size_x);
    let axis_y = safe_axis(size_y);
    let max_axis = axis_x.max(axis_y);
    if density_uniform {
        (max_axis * 1.5).ceil() as i32 + 2
    } else {
        (max_axis * DENSITY_BLOCK_MULT * 3.5).ceil() as i32 + 3
    }
}

/// Photoshop-style input Levels for the density value, applied
/// after the automatic min/max stretch: clip/remap [black, white]
/// to [0, 1], then a gamma curve. black=0, white=1, gamma=1 is an
/// exact no-op.
fn apply_levels(a: f32, black: f32, white: f32, gamma: f32) -> f32 {
    let black = clamp01(black);
    let mut white = clamp01(white);
    if white < black + 1e-4 {
        white = black + 1e-4; // degenerate range guard
    }
    let mut t = clamp01((a - black) / (white - black));
    if gamma > 1e-3 && gamma != 1.0 {
        t = det_powf(t, 1.0 / gamma);
    }
    t
}

/// Bilinear density value at a grid-frame point (wx, wy) over
/// one query block's 7x7 block-analysis cache. The cache nodes
/// sit at block CENTRES, hence the half-block offset; the node
/// indices clamp to the cache's inner 6x6 so the +1 taps stay in
/// bounds (candidates inside the 5x5 gather never actually
/// clamp).
fn analysis_at_cached(
    cache: &[[f32; 7]; 7],
    cache_bx: i32,
    cache_by: i32,
    wx: f32,
    wy: f32,
    pitch_x: f32,
    pitch_y: f32,
) -> f32 {
    let fx_full = wx / pitch_x - 0.5;
    let fy_full = wy / pitch_y - 0.5;
    let bx0 = fx_full.floor() as i32;
    let by0 = fy_full.floor() as i32;
    let fx = fx_full - bx0 as f32;
    let fy = fy_full - by0 as f32;
    let i0 = clampi(bx0 - cache_bx, 0, 5) as usize;
    let j0 = clampi(by0 - cache_by, 0, 5) as usize;
    let a00 = cache[j0][i0];
    let a10 = cache[j0][i0 + 1];
    let a01 = cache[j0 + 1][i0];
    let a11 = cache[j0 + 1][i0 + 1];
    lerpf(lerpf(a00, a10, fx), lerpf(a01, a11, fx), fy)
}

/// [`analysis_at_cached`] over the nodes of the whole frame; `bx`, `by`: the
/// block of the first node. Subcells lie between nodes that are there.
fn analysis_between(
    nodes: &[Vec<f32>],
    bx: i32,
    by: i32,
    wx: f32,
    wy: f32,
    pitch_x: f32,
    pitch_y: f32,
) -> f32 {
    let fx_full = wx / pitch_x - 0.5;
    let fy_full = wy / pitch_y - 0.5;
    let bx0 = fx_full.floor() as i32;
    let by0 = fy_full.floor() as i32;
    let fx = fx_full - bx0 as f32;
    let fy = fy_full - by0 as f32;
    let (i, j) = ((bx0 - bx) as usize, (by0 - by) as usize);
    let (up, down) = (&nodes[j], &nodes[j + 1]);
    lerpf(
        lerpf(up[i], up[i + 1], fx),
        lerpf(down[i], down[i + 1], fx),
        fy,
    )
}

/// Deterministic accept test + jittered position for one scatter
/// candidate. (gx, gy) is the subcell's absolute index; `prob` is
/// its survival probability. Returns (accepted, sx, sy) — the
/// position is filled either way, since callers need it as the
/// fallback candidate when a whole block's subcells all fail.
fn scatter_candidate(
    cell: f32,
    jitter: f32,
    seed: i32,
    gx: i32,
    gy: i32,
    prob: f32,
) -> (bool, f32, f32) {
    let u = rand3(gx, gy, seed + 2003);
    let jx = rand3(gx, gy, seed + 3001) - 0.5;
    let jy = rand3(gx, gy, seed + 4001) - 0.5;
    let sx = (gx as f32 + 0.5 + jx * (jitter * 2.0)) * cell;
    let sy = (gy as f32 + 0.5 + jy * (jitter * 2.0)) * cell;
    (u < prob, sx, sy)
}

// ---------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------

/// An input pixel cleaned and premultiplied.
fn premultiplied(p: &[f32; 4]) -> [f32; 4] {
    let a = sanitize(p[3], 0.0, 1.0, 0.0);
    [
        finite_or_zero(p[0]) * a,
        finite_or_zero(p[1]) * a,
        finite_or_zero(p[2]) * a,
        a,
    ]
}

/// Premultiplied sample of `buf`, (0, 0, 0, 0) outside.
fn sample_zero(
    buf: &[[f32; 4]],
    buf_w: usize,
    buf_h: usize,
    origin_x: i32,
    origin_y: i32,
    x: i32,
    y: i32,
) -> [f32; 4] {
    let ix = x - origin_x;
    let iy = y - origin_y;
    if ix < 0 || iy < 0 || ix as usize >= buf_w || iy as usize >= buf_h {
        return [0.0; 4];
    }
    premultiplied(&buf[iy as usize * buf_w + ix as usize])
}

/// Premultiplied sample of `buf` with edge clamp.
fn sample_clamp(
    buf: &[[f32; 4]],
    buf_w: usize,
    buf_h: usize,
    origin_x: i32,
    origin_y: i32,
    x: i32,
    y: i32,
) -> [f32; 4] {
    if buf_w == 0 || buf_h == 0 {
        return [0.0; 4];
    }
    let mut ix = x - origin_x;
    let mut iy = y - origin_y;
    ix = clampi(ix, 0, buf_w as i32 - 1);
    iy = clampi(iy, 0, buf_h as i32 - 1);
    premultiplied(&buf[iy as usize * buf_w + ix as usize])
}

/// Resolve the UI settings into render units: downsample scaling
/// and the original's clamps. Everything downstream of this works
/// in render-resolution pixels.
#[derive(Clone, Copy)]
struct Resolved {
    cell_x: f32,
    cell_y: f32,
    strength: f32,
    min_density: f32,
    edge_width: f32,
    amount: f32,
    corner_smooth: f32,
}

impl Resolved {
    fn from(s: &Settings) -> Self {
        let ds = if s.downsample.is_finite() && s.downsample > 0.0 {
            s.downsample
        } else {
            1.0
        };
        let maximum = MAX_CELL_SIZE * ds;
        let (cell_x, cell_y) = resolve_cell_size(
            s.cell_size * ds,
            s.independent_size,
            s.cell_width * ds,
            s.cell_height * ds,
        );
        Self {
            cell_x: clamp_render_axis(cell_x, maximum),
            cell_y: clamp_render_axis(cell_y, maximum),
            strength: clamp01(s.density_strength),
            min_density: clamp01(s.min_density),
            edge_width: s.edge_width * ds,
            amount: clamp01(s.amount),
            corner_smooth: clamp01(s.corner_smooth),
        }
    }
}

/// Where the input buffer sits in layer coordinates, and where
/// the density-map buffer sits.
#[derive(Clone, Copy)]
pub struct FrameSetup {
    /// Input buffer origin in layer coordinates — (0, 0) when the
    /// whole layer is checked out (the plugin's normal case).
    pub origin: (i32, i32),
    /// Map buffer origin in layer coordinates.
    pub map_origin: (i32, i32),
    /// Layer extent; the grid is anchored at its centre.
    pub layer_size: (usize, usize),
}

impl FrameSetup {
    pub fn new(layer_size: (usize, usize)) -> Self {
        Self {
            origin: (0, 0),
            map_origin: (0, 0),
            layer_size,
        }
    }
}

/// The render context: source and map (samples are cleaned and
/// premultiplied as they are read) plus
/// the resolved geometry the row renderers share.
struct Ctx<'a> {
    s: Settings,
    r: Resolved,
    src: &'a [[f32; 4]],
    src_w: usize,
    src_h: usize,
    origin_x: i32,
    origin_y: i32,
    map: &'a [[f32; 4]],
    map_w: usize,
    map_h: usize,
    map_origin_x: i32,
    map_origin_y: i32,
    cx: f32,
    cy: f32,
    density_min: f32,
    density_max: f32,
}

impl<'a> Ctx<'a> {
    fn new(s: Settings, input: &'a Image, map: Option<&'a Image>, setup: FrameSetup) -> Self {
        let r = Resolved::from(&s);
        let (map, map_origin) = match map {
            Some(m) => (m, setup.map_origin),
            None => (input, setup.origin),
        };
        let mut ctx = Self {
            s,
            r,
            src: &input.pixels,
            src_w: input.width,
            src_h: input.height,
            origin_x: setup.origin.0,
            origin_y: setup.origin.1,
            map: &map.pixels,
            map_w: map.width,
            map_h: map.height,
            map_origin_x: map_origin.0,
            map_origin_y: map_origin.1,
            cx: setup.layer_size.0 as f32 * 0.5,
            cy: setup.layer_size.1 as f32 * 0.5,
            density_min: 0.0,
            density_max: 1.0,
        };
        ctx.scan_density_range();
        ctx
    }

    fn map_sample_clamp(&self, x: i32, y: i32) -> [f32; 4] {
        sample_clamp(
            self.map,
            self.map_w,
            self.map_h,
            self.map_origin_x,
            self.map_origin_y,
            x,
            y,
        )
    }

    fn src_sample_zero(&self, x: i32, y: i32) -> [f32; 4] {
        sample_zero(
            self.src,
            self.src_w,
            self.src_h,
            self.origin_x,
            self.origin_y,
            x,
            y,
        )
    }

    fn src_sample_clamp(&self, x: i32, y: i32) -> [f32; 4] {
        sample_clamp(
            self.src,
            self.src_w,
            self.src_h,
            self.origin_x,
            self.origin_y,
            x,
            y,
        )
    }

    /// Raw (pre-Levels) density value of the map at pixel-centre
    /// layer coords, per the Density Mode. Edge Detect takes the
    /// max gradient magnitude of luminance over the 4 neighbours
    /// times the gain. Every branch clamps to [0, 1].
    /// Raw (pre-stretch, pre-Levels) density value of ONE
    /// analysis block: a single sample at the block centre
    /// ((b + 0.5) * block_pitch, grid frame), per the Density
    /// Mode. Edge Detect takes the luminance gradient between
    /// the pixels either side of the centre. Only Edge clamps
    /// to [0, 1] — the frame stretch in [`Ctx::block_analysis`]
    /// handles the rest, exactly as in the original.
    fn raw_density_block(&self, bix: i32, biy: i32, block_pitch: f32) -> f32 {
        let sx0 = ((bix as f32 + 0.5) * block_pitch + self.cx).floor() as i32;
        let sy0 = ((biy as f32 + 0.5) * block_pitch + self.cy).floor() as i32;
        match self.s.density_mode {
            DensityMode::Uniform => 1.0,
            DensityMode::Edge => {
                let lum = |x: i32, y: i32| {
                    let mut p = self.map_sample_clamp(x, y);
                    unpremul(&mut p);
                    luminance(p[0], p[1], p[2])
                };
                let gx = lum(sx0 + 1, sy0) - lum(sx0 - 1, sy0);
                let gy = lum(sx0, sy0 + 1) - lum(sx0, sy0 - 1);
                clamp01((gx * gx + gy * gy).sqrt() * self.s.edge_detect_gain)
            }
            DensityMode::Saturation | DensityMode::Hue | DensityMode::Luminance => {
                let mut p = self.map_sample_clamp(sx0, sy0);
                unpremul(&mut p);
                match self.s.density_mode {
                    DensityMode::Saturation => {
                        let mx = p[0].max(p[1]).max(p[2]);
                        let mn = p[0].min(p[1]).min(p[2]);
                        if mx > 1e-6 {
                            (mx - mn) / mx
                        } else {
                            0.0
                        }
                    }
                    DensityMode::Hue => {
                        let mx = p[0].max(p[1]).max(p[2]);
                        let mn = p[0].min(p[1]).min(p[2]);
                        let chroma = mx - mn;
                        let h = if chroma < 1e-6 {
                            0.0
                        } else if mx == p[0] {
                            modf((p[1] - p[2]) / chroma, 6.0)
                        } else if mx == p[1] {
                            (p[2] - p[0]) / chroma + 2.0
                        } else {
                            (p[0] - p[1]) / chroma + 4.0
                        };
                        h * (1.0 / 6.0)
                    }
                    _ => luminance(p[0], p[1], p[2]),
                }
            }
        }
    }

    /// The metric twin of [`Ctx::raw_density_block`]: per-axis
    /// block pitches, and the hue branch wraps a negative red
    /// hue by +6 instead of the legacy `modf`.
    fn raw_density_block_metric(&self, bix: i32, biy: i32, pitch_x: f32, pitch_y: f32) -> f32 {
        let sx0 = ((bix as f32 + 0.5) * pitch_x + self.cx).floor() as i32;
        let sy0 = ((biy as f32 + 0.5) * pitch_y + self.cy).floor() as i32;
        match self.s.density_mode {
            DensityMode::Uniform => 1.0,
            DensityMode::Edge => {
                let lum = |x: i32, y: i32| {
                    let mut p = self.map_sample_clamp(x, y);
                    unpremul(&mut p);
                    luminance(p[0], p[1], p[2])
                };
                let gx = lum(sx0 + 1, sy0) - lum(sx0 - 1, sy0);
                let gy = lum(sx0, sy0 + 1) - lum(sx0, sy0 - 1);
                clamp01((gx * gx + gy * gy).sqrt() * self.s.edge_detect_gain)
            }
            DensityMode::Saturation | DensityMode::Hue | DensityMode::Luminance => {
                let mut p = self.map_sample_clamp(sx0, sy0);
                unpremul(&mut p);
                match self.s.density_mode {
                    DensityMode::Saturation => {
                        let mx = p[0].max(p[1]).max(p[2]);
                        let mn = p[0].min(p[1]).min(p[2]);
                        if mx > 1e-6 {
                            (mx - mn) / mx
                        } else {
                            0.0
                        }
                    }
                    DensityMode::Hue => {
                        let mx = p[0].max(p[1]).max(p[2]);
                        let mn = p[0].min(p[1]).min(p[2]);
                        let chroma = mx - mn;
                        if chroma <= 1e-6 {
                            return 0.0;
                        }
                        let mut h = if mx == p[0] {
                            (p[1] - p[2]) / chroma
                        } else if mx == p[1] {
                            (p[2] - p[0]) / chroma + 2.0
                        } else {
                            (p[0] - p[1]) / chroma + 4.0
                        };
                        if mx == p[0] && h < 0.0 {
                            h += 6.0;
                        }
                        h * (1.0 / 6.0)
                    }
                    _ => luminance(p[0], p[1], p[2]),
                }
            }
        }
    }

    /// Estimate the frame's density range for the auto stretch:
    /// min/max of the raw block density over every analysis
    /// block whose centre can land in the source buffer. Only a
    /// range wider than 1e-4 is published; a flat frame keeps
    /// the 0..1 defaults. The metric path never publishes (its
    /// geometry must not depend on the checked-out region).
    fn scan_density_range(&mut self) {
        self.density_min = 0.0;
        self.density_max = 1.0;
        if self.s.density_mode == DensityMode::Uniform || use_metric_path(self.s.independent_size) {
            return;
        }
        let block_pitch = self.r.cell_x * DENSITY_BLOCK_MULT;
        let lx_min = self.origin_x as f32 - self.cx;
        let lx_max = lx_min + self.src_w as f32;
        let ly_min = self.origin_y as f32 - self.cy;
        let ly_max = ly_min + self.src_h as f32;
        let bx0 = (lx_min / block_pitch).floor() as i32 - 1;
        let bx1 = (lx_max / block_pitch).floor() as i32 + 1;
        let by0 = (ly_min / block_pitch).floor() as i32 - 1;
        let by1 = (ly_max / block_pitch).floor() as i32 + 1;
        let mut mn = 1.0f32;
        let mut mx = 0.0f32;
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                let a = self.raw_density_block(bx, by, block_pitch);
                if a < mn {
                    mn = a;
                }
                if a > mx {
                    mx = a;
                }
            }
        }
        if mx - mn > 1e-4 {
            self.density_min = mn;
            self.density_max = mx;
        }
    }

    /// One block's analysis value: the block-centre raw density
    /// stretched to the frame range (a range of 1e-4 or less
    /// reads as the 0.5 midpoint), through Levels, optionally
    /// inverted.
    fn block_analysis(&self, bx: i32, by: i32, block_pitch: f32) -> f32 {
        let raw = self.raw_density_block(bx, by, block_pitch);
        let range = self.density_max - self.density_min;
        let stretched = if range > 1e-4 {
            clamp01((raw - self.density_min) / range)
        } else {
            0.5
        };
        let a = apply_levels(
            stretched,
            self.s.levels_black,
            self.s.levels_white,
            self.s.levels_gamma,
        );
        if self.s.invert_map {
            1.0 - a
        } else {
            a
        }
    }

    fn block_analysis_metric(&self, bx: i32, by: i32, pitch_x: f32, pitch_y: f32) -> f32 {
        let raw = self.raw_density_block_metric(bx, by, pitch_x, pitch_y);
        let range = self.density_max - self.density_min;
        let stretched = if range > 1e-4 {
            clamp01((raw - self.density_min) / range)
        } else {
            0.5
        };
        let a = apply_levels(
            stretched,
            self.s.levels_black,
            self.s.levels_white,
            self.s.levels_gamma,
        );
        if self.s.invert_map {
            1.0 - a
        } else {
            a
        }
    }

    fn sample_at(&self, sx: f32, sy: f32, feat_size: f32) -> [f32; 4] {
        let ix = (sx + self.cx).floor() as i32;
        let iy = (sy + self.cy).floor() as i32;
        let site = self.src_sample_zero(ix, iy);
        if self.s.sample_mode != SampleMode::ApproxAverage {
            return site;
        }
        let mut oi = (feat_size * 0.18 + 0.5) as i32;
        if oi < 1 {
            oi = 1;
        }
        if site[3] <= 0.0 {
            return [0.0; 4];
        }
        let mut sum = [0.0f32; 4];
        for j in -1..=1 {
            for i in -1..=1 {
                let w = if i == 0 && j == 0 { 4.0 } else { 1.0 };
                let t = self.src_sample_clamp(ix + i * oi, iy + j * oi);
                for c in 0..4 {
                    sum[c] += w * t[c];
                }
            }
        }
        let inv_a = 1.0 / if sum[3] > 1e-4 { sum[3] } else { 1e-4 };
        [
            sum[0] * inv_a * site[3],
            sum[1] * inv_a * site[3],
            sum[2] * inv_a * site[3],
            site[3],
        ]
    }

    fn sample_at_metric(&self, sx: f32, sy: f32, feat_x: f32, feat_y: f32) -> [f32; 4] {
        let ix = (sx + self.cx).floor() as i32;
        let iy = (sy + self.cy).floor() as i32;
        let site = self.src_sample_zero(ix, iy);
        if self.s.sample_mode != SampleMode::ApproxAverage {
            return site;
        }
        let (oi_x, oi_y) = average_offsets(feat_x, feat_y);
        if site[3] <= 0.0 {
            return [0.0; 4];
        }
        let mut sum = [0.0f32; 4];
        for j in -1..=1 {
            for i in -1..=1 {
                let w = if i == 0 && j == 0 { 4.0 } else { 1.0 };
                let t = self.src_sample_clamp(ix + i * oi_x, iy + j * oi_y);
                for c in 0..4 {
                    sum[c] += w * t[c];
                }
            }
        }
        let inv_a = 1.0 / if sum[3] > 1e-4 { sum[3] } else { 1e-4 };
        [
            sum[0] * inv_a * site[3],
            sum[1] * inv_a * site[3],
            sum[2] * inv_a * site[3],
            site[3],
        ]
    }

    /// Build the scatter tile covering the 5x5 blocks around
    /// block (bx, by), scalar version. The 7x7 block-analysis
    /// cache is built once for the query block; each candidate
    /// subcell's survival probability reads the bilinear
    /// interpolation of the cache at its own centre. A block
    /// whose subcells all fail contributes its single
    /// highest-probability subcell as a fallback.
    fn scatter_tile(&self, bx: i32, by: i32, cell: f32, jitter: f32, subcell: f32) -> ScatterTile {
        let block_pitch = cell * DENSITY_BLOCK_MULT;
        let mut cache = [[0.0f32; 7]; 7];
        for j in 0..7 {
            for i in 0..7 {
                cache[j][i] =
                    self.block_analysis(bx - 3 + i as i32, by - 3 + j as i32, block_pitch);
            }
        }
        let mut tile = ScatterTile::new(bx, by, subcell);
        for db_y in -2..=2 {
            for db_x in -2..=2 {
                let bbx = bx + db_x;
                let bby = by + db_y;
                let mut fb_x = 0i32;
                let mut fb_y = 0i32;
                let mut fb_prob = -1.0f32;
                let mut fb_sx = 0.0f32;
                let mut fb_sy = 0.0f32;
                let mut any = false;
                for sy in 0..SCATTER_SUBDIV {
                    for sx in 0..SCATTER_SUBDIV {
                        let gx = bbx * SCATTER_SUBDIV + sx;
                        let gy = bby * SCATTER_SUBDIV + sy;
                        let wx = (gx as f32 + 0.5) * subcell;
                        let wy = (gy as f32 + 0.5) * subcell;
                        let a = analysis_at_cached(
                            &cache,
                            bx - 3,
                            by - 3,
                            wx,
                            wy,
                            block_pitch,
                            block_pitch,
                        );
                        let prob = density_probability(a, self.r.strength, self.r.min_density);
                        let (accepted, px, py) =
                            scatter_candidate(subcell, jitter, self.s.seed, gx, gy, prob);
                        if prob > fb_prob {
                            fb_prob = prob;
                            fb_x = gx;
                            fb_y = gy;
                            fb_sx = px;
                            fb_sy = py;
                        }
                        if accepted {
                            tile.add(gx, gy, px, py);
                            any = true;
                        }
                    }
                }
                if !any {
                    tile.add(fb_x, fb_y, fb_sx, fb_sy);
                }
            }
        }
        tile
    }

    fn metric_scatter_tile(
        &self,
        bx: i32,
        by: i32,
        cell_x: f32,
        cell_y: f32,
        jitter: f32,
        sub_x: f32,
        sub_y: f32,
    ) -> MetricScatterTile {
        let block_pitch_x = cell_x * DENSITY_BLOCK_MULT;
        let block_pitch_y = cell_y * DENSITY_BLOCK_MULT;
        let mut cache = [[0.0f32; 7]; 7];
        for j in 0..7 {
            for i in 0..7 {
                cache[j][i] = self.block_analysis_metric(
                    bx - 3 + i as i32,
                    by - 3 + j as i32,
                    block_pitch_x,
                    block_pitch_y,
                );
            }
        }
        let mut tile = MetricScatterTile::new(bx, by, sub_x, sub_y);
        for db_y in -2..=2 {
            for db_x in -2..=2 {
                let bbx = bx + db_x;
                let bby = by + db_y;
                let mut fb_x = 0i32;
                let mut fb_y = 0i32;
                let mut fb_prob = -1.0f32;
                let mut fb_ux = 0.0f32;
                let mut fb_uy = 0.0f32;
                let mut any = false;
                for sy in 0..SCATTER_SUBDIV {
                    for sx in 0..SCATTER_SUBDIV {
                        let gx = bbx * SCATTER_SUBDIV + sx;
                        let gy = bby * SCATTER_SUBDIV + sy;
                        let wx = (gx as f32 + 0.5) * sub_x;
                        let wy = (gy as f32 + 0.5) * sub_y;
                        let a = analysis_at_cached(
                            &cache,
                            bx - 3,
                            by - 3,
                            wx,
                            wy,
                            block_pitch_x,
                            block_pitch_y,
                        );
                        let prob = density_probability(a, self.r.strength, self.r.min_density);
                        let u = rand3(gx, gy, self.s.seed + 2003);
                        let jx = rand3(gx, gy, self.s.seed + 3001) - 0.5;
                        let jy = rand3(gx, gy, self.s.seed + 4001) - 0.5;
                        let ux = gx as f32 + 0.5 + jx * (jitter * 2.0);
                        let uy = gy as f32 + 0.5 + jy * (jitter * 2.0);
                        if prob > fb_prob {
                            fb_prob = prob;
                            fb_x = gx;
                            fb_y = gy;
                            fb_ux = ux;
                            fb_uy = uy;
                        }
                        if u < prob {
                            tile.add(gx, gy, ux, uy);
                            any = true;
                        }
                    }
                }
                if !any {
                    tile.add(fb_x, fb_y, fb_ux, fb_uy);
                }
            }
        }
        tile
    }

    fn finish_pixel(
        &self,
        own: [f32; 4],
        nbr: [f32; 4],
        border: f32,
        d1: f32,
        feat_size: f32,
    ) -> [f32; 4] {
        match self.s.output_mode {
            OutputMode::Borders => {
                let v = band(border, self.border_width(), self.s.hard_edge, 0.0);
                [v, v, v, 1.0]
            }
            OutputMode::Distance => {
                let v = clamp01(border / self.distance_scale(feat_size));
                [v, v, v, 1.0]
            }
            OutputMode::Seeds => {
                let s = 1.0 - smoothstep(1.5, 3.5, d1);
                [s, s, s, 1.0]
            }
            OutputMode::Image => {
                let mut out = own;
                if self.s.edge_on && self.r.edge_width > 0.0 {
                    let e = band(border, self.r.edge_width, self.s.hard_edge, 0.0)
                        * clamp01(self.s.edge_opacity);
                    if e > 0.0 {
                        // Outline islands: a cell whose site is
                        // outside the frame, or fully transparent,
                        // must not draw an outline that floats over
                        // nothing.
                        let island = own[3].max(nbr[3]);
                        let k = e * island;
                        if k > 0.0 {
                            let edge = self.s.edge_color;
                            out[0] = lerpf(out[0], edge[0], k);
                            out[1] = lerpf(out[1], edge[1], k);
                            out[2] = lerpf(out[2], edge[2], k);
                            out[3] = lerpf(out[3], 1.0, k);
                        }
                    }
                }
                out
            }
        }
    }

    /// The width of the lines of the Borders view.
    fn border_width(&self) -> f32 {
        if self.r.edge_width > 0.0 {
            self.r.edge_width
        } else {
            1.5
        }
    }

    /// The distance that is white in the Distance view.
    fn distance_scale(&self, feat_size: f32) -> f32 {
        if feat_size * 0.45 > 1.0 {
            feat_size * 0.45
        } else {
            1.0
        }
    }

    /// From a finished premultiplied pixel to the output: blended with the
    /// source by Amount, then straight.
    #[inline(always)]
    fn leave(&self, mut px: [f32; 4], x: usize, y: usize) -> [f32; 4] {
        if self.r.amount < 1.0 {
            let from = premultiplied(&self.src[y * self.src_w + x]);
            px = std::array::from_fn(|c| lerpf(from[c], px[c], self.r.amount));
        }
        unpremul(&mut px);
        px
    }

    /// One pixel on its own, with the searches of the original: what every
    /// pixel is defined to be.
    fn pixel(&self, x: usize, y: usize, feat_size: f32) -> [f32; 4] {
        let (cell_x, cell_y) = (self.r.cell_x, self.r.cell_y);
        let jitter = clampf(self.s.jitter * JITTER_MAX, 0.0, JITTER_MAX);
        let lx = x as f32 + 0.5 - self.cx;
        let ly = y as f32 + 0.5 - self.cy;
        let cell = |l: f32, size: f32| (l / size).floor() as i32;
        let uniform = self.s.density_mode == DensityMode::Uniform;
        let (g, own, nbr) = if use_metric_path(self.s.independent_size) {
            let g = if uniform {
                let v = Metric::new(cell_x, cell_y, jitter, self.s.seed);
                let tile = MetricUniformTile::new(&v, cell(lx, cell_x), cell(ly, cell_y));
                edge_from_metric_uniform_tile(&v, &tile, lx, ly)
            } else {
                let block = (cell_x * DENSITY_BLOCK_MULT, cell_y * DENSITY_BLOCK_MULT);
                let sub = SCATTER_SUBDIV as f32;
                let (sub_x, sub_y) = (block.0 / sub, block.1 / sub);
                let (bx, by) = (cell(lx, block.0), cell(ly, block.1));
                let tile = self.metric_scatter_tile(bx, by, cell_x, cell_y, jitter, sub_x, sub_y);
                edge_from_metric_scatter_tile(&tile, cell(lx, sub_x), cell(ly, sub_y), lx, ly)
            };
            (
                g,
                self.sample_at_metric(g.sx, g.sy, cell_x, cell_y),
                self.sample_at_metric(g.nx, g.ny, cell_x, cell_y),
            )
        } else {
            let g = if uniform {
                let v = Voronize::new(cell_x, jitter, self.s.seed);
                let tile = UniformTile::new(&v, cell(lx, cell_x), cell(ly, cell_x));
                edge_from_uniform_tile(&tile, lx, ly)
            } else {
                let block = cell_x * DENSITY_BLOCK_MULT;
                let sub = block / SCATTER_SUBDIV as f32;
                let tile = self.scatter_tile(cell(lx, block), cell(ly, block), cell_x, jitter, sub);
                edge_from_scatter_tile(&tile, cell(lx, sub), cell(ly, sub), lx, ly)
            };
            (
                g,
                self.sample_at(g.sx, g.sy, cell_x),
                self.sample_at(g.nx, g.ny, cell_x),
            )
        };
        let px = self.finish_pixel(own, nbr, g.border, g.d1, feat_size);
        self.leave(px, x, y)
    }

    /// The scatter's sites in rows of subcells, `x0` + column and `y0` + row
    /// (whole blocks): what the tiles hold, each subcell worked out once.
    fn scatter(
        &self,
        (x0, nx): (i32, usize),
        (y0, ny): (i32, usize),
        (cell_x, cell_y): (f32, f32),
        jitter: f32,
        metric: bool,
        workers: usize,
    ) -> Vec<Vec<Option<([f32; 2], [f32; 2])>>> {
        let sub = SCATTER_SUBDIV as usize;
        let (bx0, by0) = (x0 / SCATTER_SUBDIV, y0 / SCATTER_SUBDIV);
        let (pitch_x, pitch_y) = (cell_x * DENSITY_BLOCK_MULT, cell_y * DENSITY_BLOCK_MULT);
        let (sub_x, sub_y) = (
            pitch_x / SCATTER_SUBDIV as f32,
            pitch_y / SCATTER_SUBDIV as f32,
        );
        // The analysis at the block centres, one block more on every side.
        let (nodes_x, nodes_y) = (nx / sub + 2, ny / sub + 2);
        let nodes: Vec<Vec<f32>> = render::by_blocks(nodes_y, workers, |j| {
            let by = by0 - 1 + j as i32;
            let node = |i: usize| {
                let bx = bx0 - 1 + i as i32;
                if metric {
                    self.block_analysis_metric(bx, by, pitch_x, pitch_y)
                } else {
                    self.block_analysis(bx, by, pitch_x)
                }
            };
            (0..nodes_x).map(node).collect()
        });
        // Per subcell of a block row: its probability and its site.
        let per_block = render::by_blocks(ny / sub, workers, |j| {
            let mut rows = vec![vec![None; nx]; sub];
            for i in 0..nx / sub {
                let mut fallback = (-1.0f32, 0, 0, None);
                let mut any = false;
                for sy in 0..sub {
                    for sx in 0..sub {
                        let (c, r) = (i * sub + sx, j * sub + sy);
                        let (gx, gy) = (x0 + c as i32, y0 + r as i32);
                        let wx = (gx as f32 + 0.5) * sub_x;
                        let wy = (gy as f32 + 0.5) * sub_y;
                        let a =
                            analysis_between(&nodes, bx0 - 1, by0 - 1, wx, wy, pitch_x, pitch_y);
                        let prob = density_probability(a, self.r.strength, self.r.min_density);
                        let seed = self.s.seed;
                        let (accepted, site) = if metric {
                            let u = rand3(gx, gy, seed + 2003);
                            let jx = rand3(gx, gy, seed + 3001) - 0.5;
                            let jy = rand3(gx, gy, seed + 4001) - 0.5;
                            let ux = gx as f32 + 0.5 + jx * (jitter * 2.0);
                            let uy = gy as f32 + 0.5 + jy * (jitter * 2.0);
                            (u < prob, ([ux, uy], [ux * sub_x, uy * sub_y]))
                        } else {
                            let (accepted, x, y) =
                                scatter_candidate(sub_x, jitter, seed, gx, gy, prob);
                            (accepted, ([x, y], [x, y]))
                        };
                        if prob > fallback.0 {
                            fallback = (prob, c, sy, Some(site));
                        }
                        if accepted {
                            rows[sy][c] = Some(site);
                            any = true;
                        }
                    }
                }
                if !any {
                    rows[fallback.2][fallback.1] = fallback.3;
                }
            }
            rows
        });
        per_block.into_iter().flatten().collect()
    }
}

// ---------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------

/// Render the whole input (the map defaults to the input itself).
pub fn render(s: &Settings, input: &Image) -> Image {
    render_with_map(s, input, None, FrameSetup::new((input.width, input.height)))
}

/// Render with an explicit density map (the Map Layer). `None`
/// maps the layer onto itself, exactly like an unset layer
/// parameter in the original.
pub fn render_with_map(
    s: &Settings,
    input: &Image,
    map: Option<&Image>,
    setup: FrameSetup,
) -> Image {
    render_with_workers(
        s,
        input,
        map,
        setup,
        workers_for(
            input.pixels.len(),
            DEFAULT_MIN_ELEMENTS,
            DEFAULT_MAX_WORKERS,
        ),
    )
}

/// [`render_with_map`] with an explicit worker count (tests use
/// it to prove worker invariance).
pub fn render_with_workers(
    s: &Settings,
    input: &Image,
    map: Option<&Image>,
    setup: FrameSetup,
    workers: usize,
) -> Image {
    render_frame(s, input, map, setup, workers.max(1))
}

/// Render only `region` of the layer. The plugin checks out the
/// whole layer (Corner Smooth needs the complete frame), so this
/// renders the full frame and crops — the region result is
/// bit-identical to the same rectangle of [`render_with_map`].
pub fn render_region(
    s: &Settings,
    input: &Image,
    region: Region,
    map: Option<&Image>,
    setup: FrameSetup,
) -> Image {
    let full = render_with_map(s, input, map, setup);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient_image(w: usize, h: usize) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push([
                    x as f32 / w as f32,
                    y as f32 / h as f32,
                    ((x + y) % 7) as f32 / 7.0,
                    1.0,
                ]);
            }
        }
        Image::new(w, h, pixels)
    }

    #[test]
    fn widened_range_ends_render_finite() {
        let img = gradient_image(64, 48);
        for s in [
            Settings {
                density_mode: DensityMode::Edge,
                edge_detect_gain: 0.0,
                ..Settings::default()
            },
            Settings {
                density_mode: DensityMode::Edge,
                edge_detect_gain: MAX_DETAIL_GAIN,
                ..Settings::default()
            },
            Settings {
                cell_size: MAX_CELL_SIZE,
                edge_on: true,
                edge_width: MAX_EDGE_WIDTH,
                ..Settings::default()
            },
        ] {
            assert!(render(&s, &img)
                .pixels
                .iter()
                .flatten()
                .all(|v| v.is_finite()));
        }
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let img = gradient_image(1920, 1080);
        for s in [
            Settings::default(),
            Settings {
                cell_size: MAX_CELL_SIZE,
                edge_on: true,
                edge_width: MAX_EDGE_WIDTH,
                ..Settings::default()
            },
            Settings {
                cell_size: 24.0,
                edge_on: true,
                edge_width: MAX_EDGE_WIDTH,
                ..Settings::default()
            },
            Settings {
                density_mode: DensityMode::Edge,
                edge_detect_gain: MAX_DETAIL_GAIN,
                ..Settings::default()
            },
        ] {
            let t = std::time::Instant::now();
            let _ = render(&s, &img);
            eprintln!(
                "ZZ cell {} edge {} gain {} {:.0}ms",
                s.cell_size,
                s.edge_width,
                s.edge_detect_gain,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    }

    fn bits(img: &Image) -> Vec<u32> {
        img.pixels
            .iter()
            .flat_map(|p| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            .collect()
    }

    // ---- hash / determinism primitives ----

    #[test]
    fn hash_known_values() {
        assert_eq!(hash_u32(0), 3_232_319_850);
        assert_eq!(hash_u32(1), 663_891_101);
        assert_eq!(hash_u32(12345), 232_713_235);
        assert_eq!(hash2(3, 4), 4_275_271_656);
        assert!((rand3(0, 0, 1) - 0.972_488_94).abs() < 1e-6);
        assert!((rand3(5, -3, 42) - 0.013_371_11).abs() < 1e-6);
        assert!((rand3(-7, 11, 978) - 0.631_827_35).abs() < 1e-6);
        for x in -50..50 {
            for y in -50..50 {
                let r = rand3(x, y, 7);
                assert!((0.0..1.0).contains(&r), "rand3 out of range at {x},{y}");
            }
        }
    }

    #[test]
    fn site_stays_inside_its_cell() {
        // Jitter displaces a site by at most jitter*size from the
        // cell centre, so it never leaves its own cell — the
        // invariant every fixed-neighbourhood search relies on.
        let v = Voronize::new(24.0, JITTER_MAX, 3);
        for iy in -20..20 {
            for ix in -20..20 {
                let (sx, sy) = v.site(ix, iy);
                assert!(sx >= ix as f32 * 24.0 && sx < (ix + 1) as f32 * 24.0);
                assert!(sy >= iy as f32 * 24.0 && sy < (iy + 1) as f32 * 24.0);
            }
        }
    }

    // ---- tile searches vs the exhaustive oracle ----

    #[test]
    fn uniform_tile_matches_oracle() {
        let v = Voronize::new(24.0, 0.5, 1);
        let mut rng = 12345u32;
        let mut next = move || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as f32 / 16_777_216.0
        };
        for _ in 0..400 {
            let px = (next() - 0.5) * 400.0;
            let py = (next() - 0.5) * 400.0;
            let tile = UniformTile::new(&v, (px / 24.0).floor() as i32, (py / 24.0).floor() as i32);
            let fast = edge_from_uniform_tile(&tile, px, py);
            let slow = edge_from_sites(&tile.sx, &tile.sy, px, py);
            assert_eq!(fast.d1.to_bits(), slow.d1.to_bits(), "d1 at {px},{py}");
            assert_eq!(
                fast.border.to_bits(),
                slow.border.to_bits(),
                "border at {px},{py}"
            );
            assert_eq!(fast.sx.to_bits(), slow.sx.to_bits());
            assert_eq!(fast.sy.to_bits(), slow.sy.to_bits());
        }
    }

    #[test]
    fn scatter_tile_matches_oracle() {
        // Build a tile the way the renderer does (candidates +
        // per-block fallback), then compare against the exhaustive
        // search over the same candidate arrays.
        let img = gradient_image(96, 96);
        let mut s = Settings::default();
        s.density_mode = DensityMode::Luminance;
        s.cell_size = 12.0;
        let ctx = Ctx::new(s, &img, None, FrameSetup::new((96, 96)));
        let cell = ctx.r.cell_x;
        let block_pitch = cell * DENSITY_BLOCK_MULT;
        let subcell = block_pitch / SCATTER_SUBDIV as f32;
        let tile = ctx.scatter_tile(0, 0, cell, 0.5, subcell);
        assert!(
            tile.count > 25,
            "expected candidates + fallbacks, got {}",
            tile.count
        );
        let mut rng = 999u32;
        let mut next = move || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as f32 / 16_777_216.0
        };
        for _ in 0..200 {
            let lx = (next() - 0.5) * 96.0;
            let ly = (next() - 0.5) * 96.0;
            let qgx = (lx / subcell).floor() as i32;
            let qgy = (ly / subcell).floor() as i32;
            let fast = edge_from_scatter_tile(&tile, qgx, qgy, lx, ly);
            let slow = edge_from_sites(&tile.sx[..tile.count], &tile.sy[..tile.count], lx, ly);
            assert_eq!(fast.d1.to_bits(), slow.d1.to_bits(), "d1 at {lx},{ly}");
            assert_eq!(
                fast.border.to_bits(),
                slow.border.to_bits(),
                "border at {lx},{ly}"
            );
        }
    }

    #[test]
    fn metric_uniform_tile_matches_oracle() {
        let mv = Metric::new(30.0, 14.0, 0.5, 2);
        let mut rng = 4242u32;
        let mut next = move || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as f32 / 16_777_216.0
        };
        for _ in 0..200 {
            let px = (next() - 0.5) * 300.0;
            let py = (next() - 0.5) * 300.0;
            let tile =
                MetricUniformTile::new(&mv, (px / 30.0).floor() as i32, (py / 14.0).floor() as i32);
            let fast = edge_from_metric_uniform_tile(&mv, &tile, px, py);
            // Oracle: exhaustive normalized nearest + physical
            // border over the same tile arrays.
            let ux = px / 30.0;
            let uy = py / 14.0;
            let mut bi = 0usize;
            let mut best = 1e30f32;
            for k in 0..UNIFORM_TILE_SITES {
                let dx = tile.ux[k] - ux;
                let dy = tile.uy[k] - uy;
                let d = dx * dx + dy * dy;
                if d < best {
                    best = d;
                    bi = k;
                }
            }
            let mut bo = bi;
            let mut min_border = 1e30f32;
            for k in 0..UNIFORM_TILE_SITES {
                if k == bi {
                    continue;
                }
                let vx = tile.ux[k] - tile.ux[bi];
                let vy = tile.uy[k] - tile.uy[bi];
                let numerator = (vx * (ux - 0.5 * (tile.ux[bi] + tile.ux[k]))
                    + vy * (uy - 0.5 * (tile.uy[bi] + tile.uy[k])))
                    .abs();
                let denominator = ((vx / 30.0) * (vx / 30.0) + (vy / 14.0) * (vy / 14.0)).sqrt();
                if denominator == 0.0 {
                    continue;
                }
                let b = numerator / denominator;
                if b < min_border {
                    min_border = b;
                    bo = k;
                }
            }
            assert_eq!(fast.site_index, bi as i32);
            assert_eq!(fast.neighbour_index, bo as i32);
            assert!((fast.border - min_border).abs() < 1e-4);
        }
    }

    #[test]
    fn metric_scatter_tile_matches_oracle() {
        let img = gradient_image(96, 96);
        let mut s = Settings::default();
        s.density_mode = DensityMode::Luminance;
        s.independent_size = true;
        s.cell_width = 30.0;
        s.cell_height = 14.0;
        let ctx = Ctx::new(s, &img, None, FrameSetup::new((96, 96)));
        let (cx, cy) = (ctx.r.cell_x, ctx.r.cell_y);
        let sub_x = cx * DENSITY_BLOCK_MULT / SCATTER_SUBDIV as f32;
        let sub_y = cy * DENSITY_BLOCK_MULT / SCATTER_SUBDIV as f32;
        let tile = ctx.metric_scatter_tile(0, 0, cx, cy, 0.5, sub_x, sub_y);
        assert!(tile.count > 25);
        let mut rng = 777u32;
        let mut next = move || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as f32 / 16_777_216.0
        };
        for _ in 0..200 {
            let lx = (next() - 0.5) * 96.0;
            let ly = (next() - 0.5) * 96.0;
            let qgx = (lx / sub_x).floor() as i32;
            let qgy = (ly / sub_y).floor() as i32;
            let fast = edge_from_metric_scatter_tile(&tile, qgx, qgy, lx, ly);
            // Oracle: exhaustive over the tile arrays.
            let ux = lx / tile.cell_x;
            let uy = ly / tile.cell_y;
            let mut bi = 0usize;
            let mut best = 1e30f32;
            for k in 0..tile.count {
                let dx = tile.ux[k] - ux;
                let dy = tile.uy[k] - uy;
                let d = dx * dx + dy * dy;
                if d < best {
                    best = d;
                    bi = k;
                }
            }
            let mut bo = bi;
            let mut min_border = 1e30f32;
            for k in 0..tile.count {
                if k == bi {
                    continue;
                }
                let vx = tile.ux[k] - tile.ux[bi];
                let vy = tile.uy[k] - tile.uy[bi];
                let numerator = (vx * (ux - 0.5 * (tile.ux[bi] + tile.ux[k]))
                    + vy * (uy - 0.5 * (tile.uy[bi] + tile.uy[k])))
                    .abs();
                let denominator = ((vx / tile.cell_x) * (vx / tile.cell_x)
                    + (vy / tile.cell_y) * (vy / tile.cell_y))
                    .sqrt();
                if denominator == 0.0 {
                    continue;
                }
                let b = numerator / denominator;
                if b < min_border {
                    min_border = b;
                    bo = k;
                }
            }
            assert_eq!(fast.site_index, bi as i32, "winner at {lx},{ly}");
            assert_eq!(fast.neighbour_index, bo as i32, "neighbour at {lx},{ly}");
            assert!(
                (fast.border - min_border).abs() < 1e-3,
                "border at {lx},{ly}"
            );
        }
    }

    // ---- scatter candidates ----

    #[test]
    fn scatter_candidate_rules() {
        // probability 0 never accepts, probability 1 always does.
        for gx in -10..10 {
            for gy in -10..10 {
                let (no, _, _) = scatter_candidate(6.0, 0.5, 1, gx, gy, 0.0);
                assert!(!no);
                let (yes, sx, sy) = scatter_candidate(6.0, 0.5, 1, gx, gy, 1.0);
                assert!(yes);
                // Position stays inside its subcell.
                assert!(sx >= gx as f32 * 6.0 && sx < (gx + 1) as f32 * 6.0);
                assert!(sy >= gy as f32 * 6.0 && sy < (gy + 1) as f32 * 6.0);
                // Deterministic.
                let again = scatter_candidate(6.0, 0.5, 1, gx, gy, 1.0);
                assert_eq!(
                    (sx.to_bits(), sy.to_bits()),
                    (again.1.to_bits(), again.2.to_bits())
                );
            }
        }
    }

    // ---- small math ----

    #[test]
    fn levels_cases() {
        for i in 0..=100 {
            let a = i as f32 / 100.0;
            assert_eq!(apply_levels(a, 0.0, 1.0, 1.0).to_bits(), a.to_bits());
        }
        assert_eq!(apply_levels(0.5, 0.25, 0.75, 1.0), 0.5);
        assert_eq!(apply_levels(0.1, 0.25, 0.75, 1.0), 0.0);
        assert_eq!(apply_levels(0.9, 0.25, 0.75, 1.0), 1.0);
        assert!((apply_levels(0.25, 0.0, 1.0, 2.0) - 0.5).abs() < 1e-6);
        // Degenerate range does not divide by zero.
        assert!(apply_levels(0.5, 0.5, 0.5, 1.0).is_finite());
    }

    #[test]
    fn band_cases() {
        assert_eq!(band(0.5, 0.0, false, 0.0), 0.0);
        assert_eq!(band(0.0, 2.0, false, 0.0), 1.0);
        assert_eq!(band(2.0, 2.0, false, 0.0), 0.0);
        assert!((band(1.0, 2.0, false, 0.0) - 0.5).abs() < 1e-6);
        assert_eq!(band(1.0, 2.0, true, 0.0), 1.0);
        assert_eq!(band(2.0, 2.0, true, 0.0), 0.0);
        assert!((band(2.0, 2.0, true, 0.5) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn density_probability_endpoints() {
        assert_eq!(density_probability(1.0, 1.0, 0.1), 1.0);
        assert!((density_probability(0.0, 1.0, 0.1) - 0.1).abs() < 1e-6);
        assert_eq!(density_probability(0.0, 0.0, 0.1), 1.0);
        assert_eq!(density_probability(0.37, 0.0, 0.9), 1.0);
        let mid = density_probability(0.5, 1.0, 0.1);
        assert!(mid > 0.1 && mid < 1.0);
    }

    #[test]
    fn density_mult_and_margin() {
        assert_eq!(density_mult(1.0, 4.0), 1.0);
        assert!((density_mult(0.25, 4.0) - 2.0).abs() < 1e-6);
        assert_eq!(density_mult(0.01, 4.0), 4.0);
        assert_eq!(prerender_margin(24.0, 24.0, true), 38);
        assert_eq!(prerender_margin(24.0, 24.0, false), 339);
    }

    // ---- whole-render behaviour ----

    #[test]
    fn amount_zero_is_identity() {
        let img = gradient_image(64, 48);
        let mut s = Settings::default();
        s.amount = 0.0;
        let out = render(&s, &img);
        assert_eq!(bits(&out), bits(&img));
    }

    #[test]
    fn flat_image_is_unchanged() {
        // Jitter 0, cell 32: the centre-anchored cells tile the
        // 64x64 layer and every site sits at an in-layer cell
        // centre, so a flat layer renders as itself.
        let img = Image::new(64, 64, vec![[0.3, 0.5, 0.7, 1.0]; 64 * 64]);
        let mut s = Settings::default();
        s.cell_size = 32.0;
        s.jitter = 0.0;
        let out = render(&s, &img);
        for p in &out.pixels {
            assert_eq!(*p, [0.3, 0.5, 0.7, 1.0]);
        }
        // At the default cell 24 the centre-anchored grid
        // overhangs the layer, and a winning site outside the
        // layer samples transparent black — the original's
        // zero-outside site rule, reproduced on purpose.
        let out = render(&Settings::default(), &img);
        assert!(out.pixels.iter().any(|p| *p == [0.0, 0.0, 0.0, 0.0]));
        assert!(out.pixels.iter().any(|p| *p == [0.3, 0.5, 0.7, 1.0]));
    }

    #[test]
    fn worker_invariance_and_determinism() {
        let img = gradient_image(96, 80);
        let mut s = Settings::default();
        s.density_mode = DensityMode::Luminance;
        let one = render_with_workers(&s, &img, None, FrameSetup::new((96, 80)), 1);
        let many = render_with_workers(&s, &img, None, FrameSetup::new((96, 80)), 8);
        let again = render(&s, &img);
        assert_eq!(bits(&one), bits(&many));
        assert_eq!(bits(&one), bits(&again));
    }

    #[test]
    fn metric_equal_sizes_tracks_legacy() {
        // Independent on with W == H: same physical sites, same
        // winners; only the border arithmetic's float path
        // differs, so compare loosely.
        let img = gradient_image(72, 72);
        let legacy = render(&Settings::default(), &img);
        let mut s = Settings::default();
        s.independent_size = true;
        s.cell_width = 24.0;
        s.cell_height = 24.0;
        let metric = render(&s, &img);
        let mut max_diff = 0.0f32;
        for (a, b) in legacy.pixels.iter().zip(metric.pixels.iter()) {
            for c in 0..4 {
                max_diff = max_diff.max((a[c] - b[c]).abs());
            }
        }
        assert!(max_diff < 1e-4, "max diff {max_diff}");
    }

    #[test]
    fn layer_map_behaviour() {
        let img = gradient_image(96, 96);
        let mut s = Settings::default();
        s.density_mode = DensityMode::Luminance;
        // Missing map == the layer mapped onto itself, bit-exact.
        let none = render_with_map(&s, &img, None, FrameSetup::new((96, 96)));
        let self_map = render_with_map(&s, &img, Some(&img), FrameSetup::new((96, 96)));
        assert_eq!(bits(&none), bits(&self_map));
        // A different map (inverted gradient) moves the cells.
        let mut inv_pixels = img.pixels.clone();
        for p in &mut inv_pixels {
            p[0] = 1.0 - p[0];
            p[1] = 1.0 - p[1];
        }
        let inv = Image::new(96, 96, inv_pixels);
        let other = render_with_map(&s, &img, Some(&inv), FrameSetup::new((96, 96)));
        assert_ne!(bits(&none), bits(&other));
        // A flat map still renders (auto-stretch midpoint path).
        let flat = Image::new(96, 96, vec![[0.5, 0.5, 0.5, 1.0]; 96 * 96]);
        let flat_out = render_with_map(&s, &img, Some(&flat), FrameSetup::new((96, 96)));
        assert!(flat_out
            .pixels
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn alpha_conventions() {
        // Fully transparent source: the diagnostic views are
        // opaque by construction; Image mode stays transparent
        // and draws no floating outline.
        let img = Image::new(48, 48, vec![[0.0; 4]; 48 * 48]);
        let mut s = Settings::default();
        s.output_mode = OutputMode::Borders;
        let out = render(&s, &img);
        assert!(out.pixels.iter().all(|p| p[3] == 1.0));
        let mut s2 = Settings::default();
        s2.edge_on = true;
        s2.edge_width = 3.0;
        let out2 = render(&s2, &img);
        assert!(out2.pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let mut pixels = vec![[0.5, 0.25, 0.75, 1.0]; 32 * 32];
        pixels[0] = [f32::NAN, f32::INFINITY, -5.0, 2.0];
        pixels[100] = [1e30, 1e30, 1e30, 1.0];
        pixels[500] = [0.0, 0.0, 0.0, f32::NAN];
        let img = Image::new(32, 32, pixels);
        let out = render(&Settings::default(), &img);
        assert!(out
            .pixels
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&p[3])));
    }

    #[test]
    fn corner_smooth_cases() {
        // Strength 0 and tiny images are exact copies.
        let img: Vec<[f32; 4]> = (0..64).map(|i| [i as f32 / 64.0, 0.2, 0.4, 1.0]).collect();
        let mut out = vec![[0.0; 4]; 64];
        out.copy_from_slice(&img);
        corner_smooth(&mut out, 8, 8, 0.0, 1, |_| {});
        assert_eq!(img, out);
        // A staircase corner gets blended somewhere.
        let (w, h) = (16, 16);
        let mut px = vec![[1.0, 1.0, 1.0, 1.0]; w * h];
        for y in 0..h {
            let split = if y < 8 { 8 } else { 9 };
            for x in 0..split {
                px[y * w + x] = [0.0, 0.0, 0.0, 1.0];
            }
        }
        let mut smoothed = px.clone();
        corner_smooth(&mut smoothed, w, h, 0.5, 1, |_| {});
        assert_ne!(px, smoothed, "the step corner should be smoothed");
        // A straight vertical edge has no corners: unchanged.
        let mut px2 = vec![[1.0, 1.0, 1.0, 1.0]; w * h];
        for y in 0..h {
            for x in 0..8 {
                px2[y * w + x] = [0.0, 0.0, 0.0, 1.0];
            }
        }
        let mut smoothed2 = px2.clone();
        corner_smooth(&mut smoothed2, w, h, 0.5, 1, |_| {});
        assert_eq!(px2, smoothed2);
    }

    /// The frame drawn by boxes is what `Ctx::pixel` gives for each pixel.
    #[test]
    fn boxes_match_single_pixels() {
        let mut n = 0;
        for (w, h) in [(61usize, 43usize), (5, 9), (1, 1)] {
            let img = gradient_image(w, h);
            for density in [DensityMode::Uniform, DensityMode::Luminance] {
                for (size, metric) in [(1.0, false), (3.0, false), (11.5, false), (7.0, true)] {
                    for (jitter, edge_width) in [(1.0, 1.0), (0.0, 2.5), (0.6, 30.0)] {
                        for output in 1..=4 {
                            n += 1;
                            let s = Settings {
                                density_mode: density,
                                cell_size: size,
                                independent_size: metric,
                                cell_width: size,
                                cell_height: size * 2.3,
                                jitter,
                                seed: n,
                                edge_on: true,
                                edge_width,
                                hard_edge: n % 5 == 0,
                                output_mode: OutputMode::from_popup(output),
                                amount: if n % 3 == 0 { 0.4 } else { 1.0 },
                                corner_smooth: 0.0,
                                ..Settings::default()
                            };
                            let setup = FrameSetup::new((w, h));
                            let ctx = Ctx::new(s, &img, None, setup);
                            let feat = if metric {
                                feature_scale(ctx.r.cell_x, ctx.r.cell_y)
                            } else {
                                ctx.r.cell_x
                            };
                            let all =
                                render_with_workers(&s, &img, None, setup, 1 + n as usize % 3);
                            for (i, p) in all.pixels.iter().enumerate() {
                                let one = ctx.pixel(i % w, i / w, feat);
                                assert_eq!(p.map(f32::to_bits), one.map(f32::to_bits), "{i} {s:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}
