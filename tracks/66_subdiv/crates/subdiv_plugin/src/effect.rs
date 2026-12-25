//! Sa_subdiv: recursive quadtree subdivision driven by the
//! picture. A faithful Rust port of the author's own
//! `Sa_subdiv` (After Effects C++, `Sabia_effects` pack;
//! core in `Sa_subdivMath.h`, render passes in
//! `Sa_subdiv.cpp`).
//!
//! A square is split into four if the picture inside it
//! varies enough, and each quarter is asked the same
//! question, down to a limit. Detail therefore buys
//! resolution: a face or a line of text ends up finely
//! divided, an empty sky stays one large square. Drawn
//! flat it is a mosaic that knows where the picture is;
//! drawn as outlines it is a plan of where the
//! information is.
//!
//! The compromise, stated plainly (the original header
//! states it too): a textbook quadtree has ONE root
//! covering the whole image, and the first split is
//! decided by the variance of the entire frame. That
//! cannot be done in a tiled host. So the root is not
//! the frame. It is a fixed grid of root squares, of
//! side Min Cell times 2^Depth, anchored to LAYER
//! coordinates, and each root is subdivided
//! independently. The hierarchy inside a root is exactly
//! the textbook one; what is lost is the level above it.
//! What is gained is that the picture is identical
//! whichever rectangle the host asks for. The cost that
//! IS real is the halo: a pixel needs its own root's
//! statistics, so the effect asks the host for Root Size
//! pixels on every side, and Root Size grows as 2^Depth.
//! That is the superlinear knob in this effect.
//!
//! Statistics are a pyramid, built over WHOLE ROOTS
//! only: level 0 holds one entry per Min Cell (the mean
//! colour of PREMULTIPLIED pixels, plus the first two
//! moments of the detail channel, which is read from
//! STRAIGHT colour so a soft matte edge does not look
//! like a hard luminance edge); each level above
//! averages its four children, so the variance at any
//! node is one subtraction. A partially covered root
//! would produce different numbers from a complete one,
//! so the pyramid is always sized in whole roots — that
//! is not an optimisation, it is what makes a tile agree
//! with the frame.
//!
//! Precision: the original computes in f32. This port
//! runs in f64; the only transcendental is `sqrt`
//! (IEEE-exact), so the native preview and the Windows
//! .aex agree bit for bit. Against the f32 original the
//! difference is confined to moment sums a few 1e-7
//! apart, which can flip a split decision only for a
//! node whose standard deviation sits within that
//! distance of the Threshold — measured by the reference
//! cross-check in the track README.

pub use ae_plugin_kit::geometry::Rect;
use ae_plugin_kit::host_pixels;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
#[cfg(target_arch = "x86_64")]
use ae_plugin_kit::parallel::for_each_row_range;
use ae_plugin_kit::parallel::{
    for_each_row_chunk, new_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::simd::with_avx2;

/// Min Cell valid minimum at full resolution
/// (SA_SD_CELL_MIN). The preview-resolution scaling in
/// the host conversions may take the buffer value below
/// this, down to [`CELL_FLOOR`].
pub const CELL_MIN: i32 = 1;
/// Min Cell valid maximum (SA_SD_CELL_MAX).
pub const CELL_MAX: i32 = 512;
/// The floor the downsample-scaled cell size may reach
/// (SA_SD_CELL_FLOOR): a quarter-resolution preview of a
/// six-pixel grid must use a one-and-a-half pixel grid,
/// or it would draw a coarser mosaic than the render.
pub const CELL_FLOOR: i32 = 1;
/// Depth valid range (SA_SD_DEPTH_MIN / MAX). Depth is
/// the exponent in the halo: the root is Min Cell times
/// two to this.
pub const DEPTH_MIN: i32 = 0;
/// See [`DEPTH_MIN`].
pub const DEPTH_MAX: i32 = 8;

/// The slider's range end for H Max (larger values can be typed in).
pub const SLIDER_DEPTH_MAX: i32 = 6;
/// The largest root allowed, whatever Min Cell and
/// Depth are set to (SA_SD_ROOT_MAX). When the two
/// together would exceed it, DEPTH is reduced — never
/// Min Cell, because Min Cell is what the user sees as
/// the fineness of the result. The reduction is a
/// function of the two parameters and of nothing else:
/// deriving it from the layer size or the rect being
/// rendered would let two tiles subdivide to different
/// depths and meet along a seam.
pub const ROOT_MAX: i32 = 512;
/// Threshold default, as the internal standard
/// deviation it means (SA_SD_THRESHOLD_DFLT). The UI
/// shows a percentage; the host conversions scale it by
/// [`THRESH_SCALE`].
pub const THRESHOLD_DEFAULT: f64 = 0.08;
/// Display-to-internal scale of Threshold
/// (SA_SD_THRESH_SCALE): the useful range of a standard
/// deviation is the bottom half of the percentage — a
/// spread of 0.5 is a square that is half black and
/// half white.
pub const THRESH_SCALE: f64 = 0.5;
/// Border Width valid maximum in px (SA_SD_BORDER_MAX);
/// the slider travels to 4.
pub const BORDER_MAX: f64 = 32.0;
/// Gap valid maximum in px (SA_SD_GAP_MAX); the slider
/// travels to 8.
pub const GAP_MAX: f64 = 64.0;
/// Half-width of the anti-aliasing ramp on the gap and
/// border coverage (SA_SD_AA).
pub const AA: f64 = 0.7;
/// Backstop on the checkout margin (SA_SD_MAX_MARGIN).
/// The margin is one root plus a pixel, and the root
/// can never exceed [`ROOT_MAX`], so this cannot bite.
pub const MAX_MARGIN: i32 = 600;

/// What counts as detail (the Detail From popup). The
/// order is the popup's order and is persisted in saved
/// projects: append only, never reorder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailFrom {
    Luminance,
    Saturation,
    Alpha,
}

impl DetailFrom {
    pub const LABELS: [&str; 3] = ["Luminance", "Saturation", "Alpha"];
    pub const DEFAULT: DetailFrom = DetailFrom::Luminance;

    /// Popup values are 1-based, as in the original's enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => DetailFrom::Saturation,
            3 => DetailFrom::Alpha,
            _ => DetailFrom::Luminance,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            DetailFrom::Luminance => 1,
            DetailFrom::Saturation => 2,
            DetailFrom::Alpha => 3,
        }
    }
}

/// How a leaf is drawn (the Output popup). Persisted
/// order, as above.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    /// Each leaf one flat colour.
    Flat,
    /// Flat, with the leaf borders drawn.
    Outlined,
    /// The borders alone, over transparency.
    Wireframe,
    /// The picture with the borders over it.
    SourceWithGrid,
}

impl OutputMode {
    pub const LABELS: [&str; 4] = ["Flat", "Outlined", "Wireframe", "Source With Grid"];
    pub const DEFAULT: OutputMode = OutputMode::Outlined;

    /// Popup values are 1-based, as in the original's enum.
    pub fn from_popup(value: i32) -> Self {
        match value {
            1 => OutputMode::Flat,
            3 => OutputMode::Wireframe,
            4 => OutputMode::SourceWithGrid,
            _ => OutputMode::Outlined,
        }
    }

    pub fn popup(self) -> i32 {
        match self {
            OutputMode::Flat => 1,
            OutputMode::Outlined => 2,
            OutputMode::Wireframe => 3,
            OutputMode::SourceWithGrid => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The detail channel the subdivision listens to.
    pub from: DetailFrom,
    /// The standard deviation of the detail channel that
    /// forces a split — the INTERNAL value (the UI
    /// percentage already scaled by [`THRESH_SCALE`] in
    /// the host conversions).
    pub threshold: f64,
    /// The smallest square the picture can be divided
    /// into, in BUFFER pixels (downsample-scaled by the
    /// host conversions; may go below [`CELL_MIN`] down
    /// to [`CELL_FLOOR`]).
    pub min_cell: i32,
    /// Splits allowed, BEFORE the root cap
    /// ([`effective_depth`] applies it).
    pub depth: i32,
    /// How leaves are drawn.
    pub output: OutputMode,
    /// Border band width in BUFFER px (downsample-scaled).
    pub border: f64,
    /// Border colour, straight RGB 0..1.
    pub border_rgb: [f64; 3],
    /// Gap eaten into every leaf, in BUFFER px
    /// (downsample-scaled).
    pub gap: f64,
    /// Blend with the original, 0..1.
    pub amount: f64,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        Self {
            from: DetailFrom::DEFAULT,
            threshold: THRESHOLD_DEFAULT,
            min_cell: 6,
            depth: 4,
            output: OutputMode::DEFAULT,
            border: 1.0,
            border_rgb: [0.0, 0.0, 0.0],
            gap: 0.0,
            amount: 1.0,
        }
    }
}

impl Settings {
    /// The original's `sa_sd_fill` clamps, applied to
    /// host-converted values; non-finite values fall back
    /// to the defaults (the kit's convention — the
    /// original's clamps would pass a NaN through).
    pub fn sanitized(self) -> Self {
        let d = Settings::default();
        let keep = |v: f64, lo: f64, hi: f64, fallback: f64| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        Self {
            from: self.from,
            threshold: keep(self.threshold, 0.0, 1.0, d.threshold),
            min_cell: self.min_cell.clamp(CELL_FLOOR, CELL_MAX),
            depth: self.depth.clamp(DEPTH_MIN, DEPTH_MAX),
            output: self.output,
            border: keep(self.border, 0.0, BORDER_MAX, d.border),
            border_rgb: [
                if self.border_rgb[0].is_finite() {
                    self.border_rgb[0]
                } else {
                    d.border_rgb[0]
                },
                if self.border_rgb[1].is_finite() {
                    self.border_rgb[1]
                } else {
                    d.border_rgb[1]
                },
                if self.border_rgb[2].is_finite() {
                    self.border_rgb[2]
                } else {
                    d.border_rgb[2]
                },
            ],
            gap: keep(self.gap, 0.0, GAP_MAX, d.gap),
            amount: keep(self.amount, 0.0, 1.0, d.amount),
        }
    }

    /// Everything the effect touches, in BUFFER px: the
    /// original PreRender's margin,
    /// `ceil(clamp(root + 2, 0, MAX_MARGIN)) + 1`, used as
    /// BOTH the input expansion and the output expansion
    /// (a root whose content sits just inside the input
    /// paints its flat colour up to a root beyond it, and
    /// that part is legitimately painted — the mean
    /// colour and mean alpha of a partly covered leaf are
    /// both real). Computed from the same sanitized
    /// parameters the render pass uses, so the halo asked
    /// of the host and the reach of the render cannot
    /// disagree.
    pub fn checkout_margin(&self) -> i32 {
        let s = self.sanitized();
        let m = root_size(s.min_cell, s.depth) as f64 + 2.0;
        m.clamp(0.0, MAX_MARGIN as f64).ceil() as i32 + 1
    }
}

// ---------------------------------------------------------------------------
// Scalar helpers (the original's SaMath.h, in f64)

#[inline(always)]
fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

#[inline(always)]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Smoothstep with the edges pre-ordered by the caller
/// (e0 < e1); a zero-width edge is a step at e0.
#[inline(always)]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let d = e1 - e0;
    if d == 0.0 {
        return if x < e0 { 0.0 } else { 1.0 };
    }
    let t = clamp01((x - e0) / d);
    t * t * (3.0 - 2.0 * t)
}

/// Floor division for layer anchoring (the original's
/// `sa_floordiv`): the load-bearing operation that puts
/// the root lattice in the same place in a tile and in
/// the whole frame.
fn floordiv(a: i32, b: i32) -> i32 {
    a.div_euclid(b)
}

// ---------------------------------------------------------------------------
// The root, and the depth that fits in it (Sa_subdivMath.h)

/// The effective depth: reduced until the root fits
/// [`ROOT_MAX`]. A pure function of its two arguments,
/// which is the whole point — every tile computes the
/// same answer without consulting anything about the
/// frame.
pub fn effective_depth(min_cell: i32, depth: i32) -> i32 {
    let mut d = depth.clamp(DEPTH_MIN, DEPTH_MAX);
    /* Guarded against zero rather than against CELL_MIN:
    a preview at a low resolution scales the cell size
    below the slider's minimum, and clamping up to it
    here would compute the budget for a root the render
    is not actually using. */
    let cell = min_cell.max(1);
    while d > 0 && (cell << d) > ROOT_MAX {
        d -= 1;
    }
    d
}

/// The root side in pixels: Min Cell times 2^effective
/// depth.
pub fn root_size(min_cell: i32, depth: i32) -> i32 {
    min_cell.max(1) << effective_depth(min_cell, depth)
}

// ---------------------------------------------------------------------------
// The detail channel

/// The detail value of one pixel. `rgba` must already
/// be STRAIGHT (un-premultiplied), except for Alpha.
/// Read from premultiplied colour, every soft matte edge
/// would look like a hard luminance edge and the
/// subdivision would chase the matte instead of the
/// picture.
pub fn detail_value(rgba: [f64; 4], from: DetailFrom) -> f64 {
    match from {
        DetailFrom::Saturation => {
            let mx = rgba[0].max(rgba[1]).max(rgba[2]);
            let mn = rgba[0].min(rgba[1]).min(rgba[2]);
            if mx <= 1e-6 {
                0.0
            } else {
                clamp01((mx - mn) / mx)
            }
        }
        DetailFrom::Alpha => clamp01(rgba[3]),
        DetailFrom::Luminance => clamp01(0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]),
    }
}

// ---------------------------------------------------------------------------
// The pyramid

/// One pyramid entry. The colour means are of
/// PREMULTIPLIED pixels, which is the only form in which
/// averaging is correct: a straight-colour mean would
/// let a fully transparent pixel's meaningless colour
/// drag the result around. `q` and `q2` are the first
/// two moments of the detail channel, which is all that
/// is needed for a variance and all that can be combined
/// upward by averaging — keeping the variance itself
/// instead would not work, because variances of children
/// do not average into the variance of the parent.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Node {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
    pub q: f64,
    pub q2: f64,
}

impl Node {
    /// The spread of the detail channel inside this node.
    /// Clamped at zero because E[q^2] - E[q]^2 is
    /// non-negative in exact arithmetic but can come out
    /// as a very small negative number in floating point
    /// once it has been averaged through six levels, and
    /// a negative under a square root is a NaN that would
    /// propagate into the comparison and split every node
    /// forever.
    pub fn stddev(&self) -> f64 {
        let v = self.q2 - self.q * self.q;
        if v <= 0.0 {
            0.0
        } else {
            v.sqrt()
        }
    }
}

/// Combine four children into their parent. Plain means,
/// because the four are the same size; and the two
/// moments average for the same reason, which is what
/// lets the variance be recovered at any level without
/// rescanning.
fn reduce(a: &Node, b: &Node, c: &Node, d: &Node) -> Node {
    Node {
        r: 0.25 * (a.r + b.r + c.r + d.r),
        g: 0.25 * (a.g + b.g + c.g + d.g),
        b: 0.25 * (a.b + b.b + c.b + d.b),
        a: 0.25 * (a.a + b.a + c.a + d.a),
        q: 0.25 * (a.q + b.q + c.q + d.q),
        q2: 0.25 * (a.q2 + b.q2 + c.q2 + d.q2),
    }
}

/// The pyramid over whole roots. Level 0 is the finest,
/// one entry per Min Cell; level L has half the entries
/// of level L-1 on each axis — exact, because level 0 is
/// sized in whole roots and a root is 2^depth cells on a
/// side. Entry (i, j) of level 0 is the Min Cell square
/// at layer cell (cx0 + i, cy0 + j); cx0 and cy0 are
/// multiples of 2^depth, which the descent's
/// shift-by-level indexing requires.
pub struct Pyramid {
    pub nodes: Vec<Node>,
    pub cw0: usize,
    pub ch0: usize,
    pub cx0: i32,
    pub cy0: i32,
    /// The effective depth (after the root cap).
    pub depth: i32,
}

impl Pyramid {
    /// Entries on one axis of level `l`.
    pub fn level_w(&self, l: i32) -> usize {
        self.cw0 >> l
    }
    /// See [`Pyramid::level_w`]. (Used by the moment
    /// tests; the render itself only needs widths.)
    #[allow(dead_code)]
    pub fn level_h(&self, l: i32) -> usize {
        self.ch0 >> l
    }
    /// Where level `l` starts in the flat allocation.
    pub fn level_offset(&self, l: i32) -> usize {
        level_offset(self.cw0, self.ch0, l)
    }
    fn node(&self, l: i32, i: usize, j: usize) -> Node {
        self.nodes[self.level_offset(l) + j * self.level_w(l) + i]
    }

    /// Find the leaf covering a layer point, and describe
    /// it: the leaf's node, the level it stopped at, and
    /// the leaf's square in layer coordinates. `None` if
    /// the point is outside the grid, which the caller
    /// sizes so it cannot happen for a pixel it actually
    /// writes.
    pub fn leaf(&self, s: &Settings, lx: f64, ly: f64) -> Option<(Node, i32, f64, f64, f64)> {
        let cell = s.min_cell;
        let depth = self.depth;

        let ci = (lx / cell as f64).floor() as i64 - self.cx0 as i64;
        let cj = (ly / cell as f64).floor() as i64 - self.cy0 as i64;
        if ci < 0 || cj < 0 || ci >= self.cw0 as i64 || cj >= self.ch0 as i64 {
            return None;
        }
        let (ci, cj) = (ci as usize, cj as usize);

        let mut l = depth;
        loop {
            let n = self.node(l, ci >> l, cj >> l);
            /* Stop at the finest level, or as soon as the
            square is uniform enough. The comparison is
            against a standard deviation rather than a
            variance so that Threshold reads in the same
            units as the picture — doubling it means "twice
            as much contrast before I split". */
            if l == 0 || n.stddev() <= s.threshold {
                let size = (cell << l) as f64;
                let x0 = ((self.cx0 + ((ci >> l) << l) as i32) * cell) as f64;
                let y0 = ((self.cy0 + ((cj >> l) << l) as i32) * cell) as f64;
                return Some((n, l, x0, y0, size));
            }
            l -= 1;
        }
    }
}

/// Where level `l` starts in a flat allocation of a
/// level-0 grid `cw0` by `ch0`.
pub fn level_offset(cw0: usize, ch0: usize, l: i32) -> usize {
    let mut off = 0usize;
    for lv in 0..l {
        off += (cw0 >> lv) * (ch0 >> lv);
    }
    off
}

/// Total entries of a pyramid of the given depth.
pub fn pyramid_total(cw0: usize, ch0: usize, depth: i32) -> usize {
    level_offset(cw0, ch0, depth + 1)
}

/// Build the pyramid for the output rect `out_layer`
/// (layer coordinates, [left, top, right, bottom)) from
/// the decoded input. The origin is a root
/// boundary and the extent is a whole number of roots,
/// which is what the descent's shift-by-level indexing
/// requires and what makes a tile build the same tree as
/// the frame. Pixels outside the input buffer are empty:
/// they contribute nothing to a cell's sums, exactly as
/// the original's level-0 pass skips samples outside the
/// checked-out source.
#[allow(clippy::too_many_arguments)]
fn build_pyramid(
    straight: impl Fn(usize) -> [f64; 4] + Sync,
    iw: i32,
    ih: i32,
    input_origin: (i32, i32),
    out_layer: Rect,
    s: &Settings,
    workers: usize,
) -> Pyramid {
    let cell = s.min_cell;
    let d = effective_depth(cell, s.depth);
    let root = cell << d;

    let rx0 = floordiv(out_layer.left, root);
    let ry0 = floordiv(out_layer.top, root);
    let rx1 = floordiv(out_layer.right - 1, root);
    let ry1 = floordiv(out_layer.bottom - 1, root);

    let cx0 = rx0 << d;
    let cy0 = ry0 << d;
    let cw0 = ((rx1 - rx0 + 1) << d) as usize;
    let ch0 = ((ry1 - ry0 + 1) << d) as usize;

    let total = pyramid_total(cw0, ch0, d);
    let mut nodes = vec![Node::default(); total];

    /* Pass 1 — level 0: one entry per Min Cell square,
    averaged from the source. The colour sums are of
    premultiplied pixels; the detail channel is read
    from straight colour. The divisor is the FULL cell
    area even where the source does not cover the cell:
    outside is empty, and a partly covered cell's mean
    colour and mean alpha are both genuinely lower. */
    let inv = 1.0 / (cell * cell) as f64;
    let (iox, ioy) = (input_origin.0 as i64, input_origin.1 as i64);
    let (level0, _) = nodes.split_at_mut(cw0 * ch0);
    for_each_row_chunk(level0, cw0, workers, |j0, chunk| {
        for (dj, row) in chunk.chunks_mut(cw0).enumerate() {
            let j = j0 + dj;
            for (i, n) in row.iter_mut().enumerate() {
                let lx0 = (cx0 + i as i32) * cell;
                let ly0 = (cy0 + j as i32) * cell;
                let (mut r, mut g, mut b, mut a, mut q, mut q2) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for py in 0..cell {
                    let by = ly0 as i64 + py as i64 - ioy;
                    if by < 0 || by >= ih as i64 {
                        continue; /* outside is empty */
                    }
                    let srow = by as usize * iw as usize;
                    for px in 0..cell {
                        let bx = lx0 as i64 + px as i64 - iox;
                        if bx < 0 || bx >= iw as i64 {
                            continue;
                        }
                        let idx = srow + bx as usize;
                        let c = straight(idx);
                        let p = premultiplied(c);
                        r += p[0];
                        g += p[1];
                        b += p[2];
                        a += p[3];
                        let v = detail_value(c, s.from);
                        q += v;
                        q2 += v * v;
                    }
                }
                *n = Node {
                    r: r * inv,
                    g: g * inv,
                    b: b * inv,
                    a: a * inv,
                    q: q * inv,
                    q2: q2 * inv,
                };
            }
        }
    });

    /* Pass 2 — one reduction per level above, each
    combining four children of the level below. */
    for l in 1..=d {
        let w = cw0 >> l;
        let h = ch0 >> l;
        let cw = cw0 >> (l - 1);
        let po = level_offset(cw0, ch0, l);
        let co = level_offset(cw0, ch0, l - 1);
        let (below, above) = nodes.split_at_mut(po);
        let src = &below[co..];
        let dst = &mut above[..w * h];
        for j in 0..h {
            for x in 0..w {
                let a = src[(2 * j) * cw + 2 * x];
                let b = src[(2 * j) * cw + 2 * x + 1];
                let c = src[(2 * j + 1) * cw + 2 * x];
                let e = src[(2 * j + 1) * cw + 2 * x + 1];
                dst[j * w + x] = reduce(&a, &b, &c, &e);
            }
        }
    }

    Pyramid {
        nodes,
        cw0,
        ch0,
        cx0,
        cy0,
        depth: d,
    }
}

// ---------------------------------------------------------------------------
// Drawing a leaf

/// How far a point is from the nearest edge of its
/// square, in pixels. Used for both the gap and the
/// border, so the two are always concentric.
pub fn edge_dist(lx: f64, ly: f64, x0: f64, y0: f64, size: f64) -> f64 {
    let dl = lx - x0;
    let dr = (x0 + size) - lx;
    let dt = ly - y0;
    let db = (y0 + size) - ly;
    dl.min(dr).min(dt).min(db)
}

/// Coverage of the square itself, once the gap has eaten
/// into it.
pub fn shape_cover(d: f64, s: &Settings) -> f64 {
    if s.gap <= 0.0 {
        return 1.0;
    }
    smoothstep(s.gap - AA, s.gap + AA, d)
}

/// Coverage of the border band, just inside the gap.
pub fn border_cover(d: f64, s: &Settings) -> f64 {
    if s.border <= 0.0 {
        return 0.0;
    }
    1.0 - smoothstep(s.gap + s.border - AA, s.gap + s.border + AA, d)
}

// ---------------------------------------------------------------------------
// Decode / encode (the original works on AE's
// premultiplied worlds; the kit's images are straight)

/// Finite values first (NaN is 0); alpha clipped to
/// 0..1, colour kept raw (HDR survives, as in the
/// original).
#[inline(always)]
fn clean(p: [f32; 4]) -> [f32; 4] {
    [
        finite_or_zero(p[0]),
        finite_or_zero(p[1]),
        finite_or_zero(p[2]),
        sanitize(p[3], 0.0, 1.0, 0.0),
    ]
}

/// One input pixel as the pyramid's colour sums see it:
/// PREMULTIPLIED, in f64. Multiplying by the (sanitized)
/// alpha is exact in f64 for f32 inputs, so the Amount
/// blend at 0 returns the pixel bit for bit through
/// [`encode`].
#[inline(always)]
fn decode_premul(p: [f32; 4]) -> [f64; 4] {
    premultiplied(decode_straight(p))
}

#[inline(always)]
fn premultiplied(c: [f64; 4]) -> [f64; 4] {
    [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
}

/// One input pixel as the detail channel sees it:
/// STRAIGHT colour, in f64 — the original un-premultiplies
/// before reading the detail value, so a soft matte edge
/// does not look like a hard luminance edge.
#[inline(always)]
fn decode_straight(p: [f32; 4]) -> [f64; 4] {
    let c = clean(p);
    [c[0] as f64, c[1] as f64, c[2] as f64, c[3] as f64]
}

/// Undo premultiplication, the original's `sa_unpremul`:
/// at alpha 1 the pixel passes through untouched; at
/// (near-)zero alpha the colour is unrecoverable and
/// reads as zero — nothing downstream can see it,
/// because it is multiplied by the alpha again on the
/// way out.
#[inline(always)]
fn unpremul(rgba: &mut [f64; 4]) {
    let a = rgba[3];
    if a == 1.0 {
        return;
    }
    if a <= 1e-6 {
        rgba[0] = 0.0;
        rgba[1] = 0.0;
        rgba[2] = 0.0;
        return;
    }
    let k = 1.0 / a;
    rgba[0] *= k;
    rgba[1] *= k;
    rgba[2] *= k;
}

/// Encode one composited (premultiplied) pixel back to
/// the kit's straight form. At alpha 0 the colour is
/// zero by construction (every contribution was
/// premultiplied), so the pixel is transparent black.
#[inline(always)]
fn encode(p: [f64; 4]) -> [f32; 4] {
    if p[3] > 0.0 {
        [
            (p[0] / p[3]) as f32,
            (p[1] / p[3]) as f32,
            (p[2] / p[3]) as f32,
            p[3] as f32,
        ]
    } else {
        [0.0, 0.0, 0.0, p[3] as f32]
    }
}

// ---------------------------------------------------------------------------
// Render entry points

/// The settings applied to `input` (whole frame, layer
/// origin (0, 0)).
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_rect_inner(
        settings,
        input,
        (0, 0),
        (0, 0),
        input.width,
        input.height,
        workers,
    )
}

#[cfg(test)]
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    render_rect_inner(
        settings,
        input,
        (0, 0),
        (0, 0),
        input.width,
        input.height,
        workers,
    )
}

/// Render an `out_w` x `out_h` output whose top-left
/// pixel sits at `output_origin` in layer coordinates,
/// reading `input` whose top-left pixel sits at
/// `input_origin`. The root lattice is anchored to the
/// layer, so a partial render with the correspondingly
/// grown input equals the crop of the full render bit
/// for bit.
pub fn render_rect(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    out_w: usize,
    out_h: usize,
) -> Image {
    let workers = workers_for(out_w * out_h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    render_rect_inner(
        settings,
        input,
        input_origin,
        output_origin,
        out_w,
        out_h,
        workers,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_rect_inner(
    settings: Settings,
    input: &Image,
    input_origin: (i32, i32),
    output_origin: (i32, i32),
    out_w: usize,
    out_h: usize,
    workers: usize,
) -> Image {
    let s = settings.sanitized();
    if out_w == 0 || out_h == 0 {
        return Image::new(out_w, out_h, vec![[0.0; 4]; out_w * out_h]);
    }
    let (iw, ih) = (input.width as i32, input.height as i32);

    let out_layer = Rect::new(
        output_origin.0,
        output_origin.1,
        output_origin.0 + out_w as i32,
        output_origin.1 + out_h as i32,
    );
    let pyr = build_pyramid(
        |i| decode_straight(input.pixels[i]),
        iw,
        ih,
        input_origin,
        out_layer,
        &s,
        workers,
    );

    let (iox, ioy) = (input_origin.0 as i64, input_origin.1 as i64);
    let border_rgb = s.border_rgb;
    let amount = s.amount;

    // SAFETY: every pixel of every row is written.
    let out = unsafe {
        new_rows(out_w * out_h, out_w, 16, workers, |y0, chunk| {
            with_avx2(|| {
                for (dy, row) in chunk.chunks_mut(out_w).enumerate() {
                    let y = y0 + dy;
                    let ly = output_origin.1 as f64 + y as f64 + 0.5;
                    let by = output_origin.1 as i64 + y as i64 - ioy;
                    for (dx, cell_out) in row.iter_mut().enumerate() {
                        let x = dx;
                        let lx = output_origin.0 as f64 + x as f64 + 0.5;
                        let bx = output_origin.0 as i64 + x as i64 - iox;

                        /* The original pixel, premultiplied; empty
                        outside the checked-out input. */
                        let orig = if bx >= 0 && by >= 0 && bx < iw as i64 && by < ih as i64 {
                            decode_premul(input.pixels[by as usize * iw as usize + bx as usize])
                        } else {
                            [0.0; 4]
                        };

                        let res = match pyr.leaf(&s, lx, ly) {
                            None => orig,
                            Some((node, _level, nx, ny, nsz)) => {
                                let d = edge_dist(lx, ly, nx, ny, nsz);
                                let shape = shape_cover(d, &s);
                                let bcov = border_cover(d, &s);

                                /* Composited on STRAIGHT colour and
                                premultiplied again on the way out:
                                mixing a straight border colour into a
                                premultiplied fill would darken the
                                border wherever the leaf is
                                semi-transparent. */
                                let mut fill = [node.r, node.g, node.b, node.a];
                                unpremul(&mut fill);

                                let (rgb, outa) = match s.output {
                                    OutputMode::Outlined => (
                                        [
                                            lerp(fill[0], border_rgb[0], bcov),
                                            lerp(fill[1], border_rgb[1], bcov),
                                            lerp(fill[2], border_rgb[2], bcov),
                                        ],
                                        fill[3] * shape,
                                    ),
                                    OutputMode::Wireframe => (border_rgb, bcov * fill[3] * shape),
                                    OutputMode::SourceWithGrid => {
                                        /* The picture itself with the
                                        grid drawn over it: the leaf's
                                        colour is not used, only its
                                        shape. */
                                        let mut base = orig;
                                        unpremul(&mut base);
                                        (
                                            [
                                                lerp(base[0], border_rgb[0], bcov),
                                                lerp(base[1], border_rgb[1], bcov),
                                                lerp(base[2], border_rgb[2], bcov),
                                            ],
                                            base[3] * shape,
                                        )
                                    }
                                    OutputMode::Flat => {
                                        ([fill[0], fill[1], fill[2]], fill[3] * shape)
                                    }
                                };

                                [rgb[0] * outa, rgb[1] * outa, rgb[2] * outa, outa]
                            }
                        };

                        /* Both sides of this blend are premultiplied,
                        which is the only form a straight lerp of two
                        RGBA pixels is correct in. */
                        *cell_out = encode([
                            lerp(orig[0], res[0], amount),
                            lerp(orig[1], res[1], amount),
                            lerp(orig[2], res[2], amount),
                            lerp(orig[3], res[3], amount),
                        ]);
                    }
                }
            })
        })
    };
    Image::new(out_w, out_h, out)
}

// ---------------------------------------------------------------------------
// 8-bit frames

/// [`render`] from a premultiplied BGRA8 frame straight into another one, the
/// bytes that decoding, rendering and encoding give. (Only for hosts with such
/// frames; the After Effects build has none.)
///
/// The roots are independent, so each is a job of its own: its pyramid is
/// small enough to stay in the cache, and its leaves are drawn as squares
/// instead of being looked up by every pixel.
#[allow(dead_code)]
pub fn render_bgra8(
    settings: Settings,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    (w, h): (usize, usize),
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let job = Job::new(settings.sanitized(), w, h);
        assert!(src.len() >= src_stride * (h - 1) + w * 4 && src_stride >= w * 4);
        assert!(dst.len() >= dst_stride * (h - 1) + w * 4 && dst_stride >= w * 4);
        let out = Out(dst.as_mut_ptr());
        let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
        let across = w.div_ceil(job.root);
        let roots = across * h.div_ceil(job.root);
        for_each_row_range(roots, workers, |range| {
            let out = &out;
            let mut tile = Tile::new(&job);
            for k in range {
                let at = (k % across * job.root, k / across * job.root);
                // SAFETY: AVX2 is present, both frames are w x h (checked
                // above) and no two roots share a pixel.
                unsafe { avx2::root(&job, &mut tile, src, src_stride, out.0, dst_stride, at) };
            }
        });
        return;
    }
    let img = host_pixels::decode_bgra8(src, src_stride, w, h);
    host_pixels::encode_bgra8(&render(settings, &img), dst, dst_stride);
}

/// The output frame, whose roots are written by different threads.
#[cfg(target_arch = "x86_64")]
struct Out(*mut u8);
// SAFETY: every pixel is written by one thread only.
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for Out {}

/// What all roots of a frame share.
#[cfg(target_arch = "x86_64")]
struct Job {
    s: Settings,
    w: usize,
    h: usize,
    cell: usize,
    depth: usize,
    /// Root side in pixels.
    root: usize,
    /// Square and border coverage of the pixels that are 0, 1, .. pixels away
    /// from the edge of their leaf; all further ones are like the last.
    rings: Vec<(f64, f64)>,
    /// Source With Grid over an opaque original: a colour byte of the result
    /// only depends on that byte of the original and on the ring. Per ring
    /// blue, green and red, in place in the pixel.
    grid: Vec<[[u32; 256]; 3]>,
}

/// More than there can be rings (Gap and Border Width at their maxima).
#[cfg(target_arch = "x86_64")]
const MAX_RINGS: usize = 100;

#[cfg(target_arch = "x86_64")]
impl Job {
    fn new(s: Settings, w: usize, h: usize) -> Self {
        let depth = effective_depth(s.min_cell, s.depth);
        let mut rings = Vec::new();
        for k in 0..MAX_RINGS {
            // The distance of a pixel centre from the edge.
            let d = k as f64 + 0.5;
            let ring = (shape_cover(d, &s), border_cover(d, &s));
            rings.push(ring);
            if ring == (1.0, 0.0) {
                break;
            }
        }
        let mut job = Self {
            s,
            w,
            h,
            cell: s.min_cell as usize,
            depth: depth as usize,
            root: (s.min_cell as usize) << depth,
            rings,
            grid: Vec::new(),
        };
        if s.output == OutputMode::SourceWithGrid && s.amount > 0.0 {
            job.grid = job.rings.iter().map(|r| job.grid_table(*r)).collect();
        }
        job
    }

    /// The per-pixel formula of [`render_rect_inner`] for every byte.
    fn grid_table(&self, (shape, cover): (f64, f64)) -> [[u32; 256]; 3] {
        let border = self.s.border_rgb;
        let mut table = [[0; 256]; 3];
        for k in 0..=255u8 {
            let orig = decode_premul(host_pixels::from_bgra8([k, k, k, 255]));
            let rgb: [f64; 3] = std::array::from_fn(|c| lerp(orig[c], border[c], cover));
            let a = orig[3] * shape;
            let res = [rgb[0] * a, rgb[1] * a, rgb[2] * a, a];
            let px = std::array::from_fn(|c| lerp(orig[c], res[c], self.s.amount));
            let px = host_pixels::to_bgra8(encode(px));
            for c in 0..3 {
                // Alpha is the same everywhere; it goes with blue.
                let a = if c == 0 { px[3] } else { 0 };
                table[c][k as usize] = (px[c] as u32) << (8 * c) | (a as u32) << 24;
            }
        }
        table
    }
}

/// The pyramid of one root, finest level first.
#[cfg(target_arch = "x86_64")]
struct Tile {
    /// Mean premultiplied colour, in memory order (BGRA).
    colour: Vec<std::arch::x86_64::__m256d>,
    /// The two moments of the detail channel.
    moments: Vec<std::arch::x86_64::__m128d>,
    /// Where each level starts.
    levels: Vec<usize>,
    /// Blue, green and red summed down the columns of a row of cells.
    columns: [Vec<f64>; 3],
    /// Detail value and its square for one row of pixels.
    line: Vec<f64>,
}

#[cfg(target_arch = "x86_64")]
impl Tile {
    fn new(job: &Job) -> Self {
        use std::arch::x86_64::{_mm256_setzero_pd, _mm_setzero_pd};
        let n = 1usize << job.depth;
        let levels: Vec<usize> = (0..=job.depth as i32 + 1)
            .map(|l| level_offset(n, n, l))
            .collect();
        let total = levels[job.depth + 1];
        // SAFETY: only made on CPUs with AVX2.
        let (colour, moments) = unsafe { (_mm256_setzero_pd(), _mm_setzero_pd()) };
        Self {
            colour: vec![colour; total],
            moments: vec![moments; total],
            levels,
            columns: [(); 3].map(|_| vec![0.0; job.root + 8]),
            line: vec![0.0; 2 * job.root + 16],
        }
    }
}

/// The byte pixel that `res` gives at Amount 1 over every possible original, if
/// there is one.
///
/// The blend `orig + (res - orig)` is `res` up to two roundings, which depend
/// on the original. Every step from there to the byte is monotonic, so when
/// both ends of the interval give the same byte, so does everything between.
#[cfg(any(test, target_arch = "x86_64"))]
#[inline(always)]
fn solid(res: [f64; 4]) -> Option<[u8; 4]> {
    if res == [0.0; 4] {
        // orig + (0 - orig) is exactly 0.
        return Some([0; 4]);
    }
    // The original is within 0..=1: |error| <= (2 |res| + 1) * 2^-53 and a bit,
    // no more than half of this.
    let slack = |v: f64| (v.abs() + 1.0) * (1.0 / (1u64 << 51) as f64);
    let (a0, a1) = (res[3] - slack(res[3]), res[3] + slack(res[3]));
    if a0 <= 0.0 {
        return None;
    }
    let (f0, f1) = (a0 as f32, a1 as f32);
    let mut out = [0; 4];
    out[3] = host_pixels::to_u8(f0);
    let mut same = out[3] == host_pixels::to_u8(f1);
    for c in 0..3 {
        let (lo, hi) = (res[c] - slack(res[c]), res[c] + slack(res[c]));
        // A negative value is lowest at the smallest divisor and the largest
        // factor.
        let lo = (lo / if lo < 0.0 { a0 } else { a1 }) as f32;
        let hi = (hi / if hi < 0.0 { a1 } else { a0 }) as f32;
        out[c] = host_pixels::to_u8(lo * if lo < 0.0 { f1 } else { f0 });
        same &= out[c] == host_pixels::to_u8(hi * if hi < 0.0 { f0 } else { f1 });
    }
    same.then_some(out)
}

/// `c / 255 == c * UNIT[0] + c * UNIT[1]` in f32 for every byte `c`: the first
/// product is exact, so there is one rounding, as in the division.
#[cfg(any(test, target_arch = "x86_64"))]
const UNIT: [f32; 2] = [0.003_921_509, 5.983839e-8];

/// One root, designed in `blood/effects/66_subdiv/subdiv.blood`; the arithmetic
/// per value is that of [`build_pyramid`] and [`render_rect_inner`].
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{DetailFrom, Job, Node, OutputMode, Tile, MAX_RINGS, UNIT};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn halves(v: __m256) -> [__m256d; 2] {
        [
            _mm256_cvtps_pd(_mm256_castps256_ps128(v)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)),
        ]
    }

    const ALPHA: u64 = 0xff00_0000_ff00_0000;

    /// Two BGRA8 pixels as straight and as premultiplied f64.
    #[inline(always)]
    unsafe fn two(px: u64) -> [(__m256d, __m256d); 2] {
        let c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(px as i64)));
        let c = _mm256_add_ps(
            _mm256_mul_ps(c, _mm256_set1_ps(UNIT[0])),
            _mm256_mul_ps(c, _mm256_set1_ps(UNIT[1])),
        );
        if px & ALPHA == ALPHA {
            return halves(c).map(|p| (p, p));
        }
        let a = _mm256_permute_ps::<0xff>(c);
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
        let s = _mm256_and_ps(_mm256_div_ps(c, a), some);
        let (s, a) = (halves(_mm256_blend_ps::<0x88>(s, c)), halves(a));
        let premul = |i: usize| _mm256_blend_pd::<8>(_mm256_mul_pd(s[i], a[i]), s[i]);
        [(s[0], premul(0)), (s[1], premul(1))]
    }

    #[inline(always)]
    unsafe fn pixel(at: *const u8) -> (__m256d, __m256d) {
        let px = at.cast::<u32>().read_unaligned() as u64;
        // An opaque neighbour, so that this pixel decides the branch.
        two(px | 0xff00_0000 << 32)[0]
    }

    /// [`super::detail_value`] of a straight pixel, with its square.
    #[inline(always)]
    unsafe fn detail<const FROM: u8>(p: __m256d) -> __m128d {
        let one = _mm_set_sd(1.0);
        let (bg, ra) = (_mm256_castpd256_pd128(p), _mm256_extractf128_pd::<1>(p));
        let v = match FROM {
            0 => {
                let bg = _mm_mul_pd(bg, _mm_setr_pd(0.0722, 0.7152));
                let r = _mm_mul_sd(ra, _mm_set_sd(0.2126));
                let v = _mm_add_sd(_mm_add_sd(r, _mm_unpackhi_pd(bg, bg)), bg);
                _mm_min_sd(v, one)
            }
            1 => {
                let g = _mm_unpackhi_pd(bg, bg);
                let max = _mm_max_sd(_mm_max_sd(ra, g), bg);
                let min = _mm_min_sd(_mm_min_sd(ra, g), bg);
                let v = _mm_min_sd(_mm_div_sd(_mm_sub_sd(max, min), max), one);
                _mm_and_pd(v, _mm_cmpgt_sd(max, _mm_set_sd(1e-6)))
            }
            _ => _mm_unpackhi_pd(ra, ra),
        };
        _mm_unpacklo_pd(v, _mm_mul_sd(v, v))
    }

    /// # Safety
    /// AVX2; `src` and `dst` are frames of `job.w` x `job.h` pixels and nobody
    /// else uses the root at `at` in `dst`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn root(
        job: &Job,
        tile: &mut Tile,
        src: &[u8],
        src_stride: usize,
        dst: *mut u8,
        dst_stride: usize,
        at: (usize, usize),
    ) {
        let f = Frames {
            src: src.as_ptr(),
            src_stride,
            dst,
            dst_stride,
        };
        if job.s.amount == 0.0 {
            // Only the original is left, and that survives the round trip.
            let n = job.root.min(job.w - at.0);
            for y in at.1..(at.1 + job.root).min(job.h) {
                let (from, to) = f.at(at.0, y);
                original(from, to, n);
            }
            return;
        }
        match job.s.from {
            DetailFrom::Luminance => cells::<0>(job, tile, &f, at),
            DetailFrom::Saturation => cells::<1>(job, tile, &f, at),
            DetailFrom::Alpha => cells::<2>(job, tile, &f, at),
        }
        let quarter = _mm256_set1_pd(0.25);
        for l in 1..=job.depth {
            let n = 1usize << (job.depth - l);
            let (below, above) = tile.colour.split_at_mut(tile.levels[l]);
            let below = &below[tile.levels[l - 1]..][..4 * n * n];
            let (below2, above2) = tile.moments.split_at_mut(tile.levels[l]);
            let below2 = &below2[tile.levels[l - 1]..][..4 * n * n];
            for j in 0..n {
                for i in 0..n {
                    let k = 4 * j * n + 2 * i;
                    let k = [k, k + 1, k + 2 * n, k + 2 * n + 1];
                    let c = k.map(|k| below[k]);
                    let c = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(c[0], c[1]), c[2]), c[3]);
                    above[j * n + i] = _mm256_mul_pd(quarter, c);
                    let m = k.map(|k| below2[k]);
                    let m = _mm_add_pd(_mm_add_pd(_mm_add_pd(m[0], m[1]), m[2]), m[3]);
                    above2[j * n + i] = _mm_mul_pd(_mm256_castpd256_pd128(quarter), m);
                }
            }
        }
        split(job, tile, &f, at, job.depth, 0, 0);
    }

    /// The finest level: sums in reading order over the part of each cell that
    /// lies on the frame, divided by the whole area.
    #[target_feature(enable = "avx2")]
    unsafe fn cells<const FROM: u8>(job: &Job, tile: &mut Tile, f: &Frames, at: (usize, usize)) {
        let n = 1usize << job.depth;
        let cell = job.cell;
        let inv = _mm256_set1_pd(1.0 / (cell * cell) as f64);
        for j in 0..n {
            let colour = &mut tile.colour[j * n..][..n];
            let moments = &mut tile.moments[j * n..][..n];
            let y0 = at.1 + j * cell;
            let rows = y0..(y0 + cell).min(job.h);
            let w = (n * cell).min(job.w - at.0);
            if rows.is_empty() {
                colour.fill(_mm256_setzero_pd());
                moments.fill(_mm_setzero_pd());
                continue;
            }
            let ys = rows.clone();
            if w >= 8 && ys.into_iter().all(|y| opaque(f.at(at.0, y).0, w)) {
                let lanes = (&mut tile.columns, &mut tile.line[..]);
                cells_opaque::<FROM>(cell, lanes, f, (at.0, rows), w, colour, moments);
            } else {
                colour.fill(_mm256_setzero_pd());
                moments.fill(_mm_setzero_pd());
                for y in rows {
                    let row = f.src.add(y * f.src_stride);
                    for (i, (c, m)) in colour.iter_mut().zip(&mut *moments).enumerate() {
                        let mut x = at.0 + i * cell;
                        let end = (x + cell).min(job.w);
                        let (mut sum, mut both) = (*c, *m);
                        while x + 2 <= end {
                            for (s, p) in two(row.add(x * 4).cast::<u64>().read_unaligned()) {
                                sum = _mm256_add_pd(sum, p);
                                both = _mm_add_pd(both, detail::<FROM>(s));
                            }
                            x += 2;
                        }
                        if x < end {
                            let (s, p) = pixel(row.add(x * 4));
                            sum = _mm256_add_pd(sum, p);
                            both = _mm_add_pd(both, detail::<FROM>(s));
                        }
                        (*c, *m) = (sum, both);
                    }
                }
            }
            for (c, m) in colour.iter_mut().zip(moments) {
                *c = _mm256_mul_pd(*c, inv);
                *m = _mm_mul_pd(*m, _mm256_castpd256_pd128(inv));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn opaque(row: *const u8, n: usize) -> bool {
        std::slice::from_raw_parts(row, n * 4)
            .chunks_exact(4)
            .fold(255, |m, p| m & p[3])
            == 255
    }

    /// A row of cells over opaque pixels. The colours are multiples of 2^-31 up
    /// to 1 and a cell has at most 2^18 of them, so their sums are exact in f64
    /// and may be added in any order: down the columns first. The detail
    /// values are added in reading order.
    #[target_feature(enable = "avx2")]
    unsafe fn cells_opaque<const FROM: u8>(
        cell: usize,
        (columns, line): (&mut [Vec<f64>; 3], &mut [f64]),
        f: &Frames,
        (x0, rows): (usize, std::ops::Range<usize>),
        w: usize,
        colour: &mut [__m256d],
        moments: &mut [__m128d],
    ) {
        for c in columns.iter_mut() {
            c.fill(0.0);
        }
        assert!(line.len() >= 2 * w + 16 && columns.iter().all(|c| c.len() >= w + 8));
        moments.fill(_mm_setzero_pd());
        for y in rows.clone() {
            let row = f.at(x0, y).0;
            let mut x = 0;
            while x < w {
                // The last step overlaps the one before in the detail line; in the
                // column sums the pixels that were added already are masked out.
                let from = x.min(w - 8);
                let new = _mm256_cmpgt_epi32(
                    _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    _mm256_set1_epi32(x as i32 - from as i32 - 1),
                );
                let px = _mm256_loadu_si256(row.add(from * 4).cast());
                let bgr = [px, _mm256_srli_epi32::<8>(px), _mm256_srli_epi32::<16>(px)].map(|c| {
                    let c = _mm256_and_si256(c, _mm256_set1_epi32(255));
                    let c = _mm256_cvtepi32_ps(c);
                    let c = _mm256_add_ps(
                        _mm256_mul_ps(c, _mm256_set1_ps(UNIT[0])),
                        _mm256_mul_ps(c, _mm256_set1_ps(UNIT[1])),
                    );
                    (
                        halves(c),
                        halves(_mm256_and_ps(c, _mm256_castsi256_ps(new))),
                    )
                });
                if cell == 1 {
                    // Every pixel is a node.
                    for k in 0..2 {
                        let [b, g, r] = [0, 1, 2].map(|c| bgr[c].0[k]);
                        let one = _mm256_set1_pd(1.0);
                        let (bg0, bg1) = (_mm256_unpacklo_pd(b, g), _mm256_unpackhi_pd(b, g));
                        let (ra0, ra1) = (_mm256_unpacklo_pd(r, one), _mm256_unpackhi_pd(r, one));
                        let to = &mut colour[from + 4 * k..][..4];
                        to[0] = _mm256_permute2f128_pd::<0x20>(bg0, ra0);
                        to[1] = _mm256_permute2f128_pd::<0x20>(bg1, ra1);
                        to[2] = _mm256_permute2f128_pd::<0x31>(bg0, ra0);
                        to[3] = _mm256_permute2f128_pd::<0x31>(bg1, ra1);
                        let to = &mut moments[from + 4 * k..][..4];
                        let v = match FROM {
                            2 => one,
                            _ => detail4::<FROM>(b, g, r),
                        };
                        let v2 = _mm256_mul_pd(v, v);
                        let (lo, hi) = (_mm256_unpacklo_pd(v, v2), _mm256_unpackhi_pd(v, v2));
                        to[0] = _mm256_castpd256_pd128(lo);
                        to[1] = _mm256_castpd256_pd128(hi);
                        to[2] = _mm256_extractf128_pd::<1>(lo);
                        to[3] = _mm256_extractf128_pd::<1>(hi);
                    }
                    x = from + 8;
                    continue;
                }
                for (sums, (_, c)) in columns.iter_mut().zip(&bgr) {
                    for (k, c) in c.iter().enumerate() {
                        let at = sums.as_mut_ptr().add(from + 4 * k);
                        _mm256_storeu_pd(at, _mm256_add_pd(_mm256_loadu_pd(at), *c));
                    }
                }
                if FROM != 2 {
                    for k in 0..2 {
                        let v = detail4::<FROM>(bgr[0].0[k], bgr[1].0[k], bgr[2].0[k]);
                        let v2 = _mm256_mul_pd(v, v);
                        let (a, b) = (_mm256_unpacklo_pd(v, v2), _mm256_unpackhi_pd(v, v2));
                        let at = line.as_mut_ptr().add(2 * (from + 4 * k));
                        _mm256_storeu_pd(at, _mm256_permute2f128_pd::<0x20>(a, b));
                        _mm256_storeu_pd(at.add(4), _mm256_permute2f128_pd::<0x31>(a, b));
                    }
                }
                x = from + 8;
            }
            if cell == 1 {
                colour[w..].fill(_mm256_setzero_pd());
                return;
            }
            if FROM != 2 {
                for (i, m) in moments.iter_mut().enumerate() {
                    let mut sum = *m;
                    for x in i * cell..((i + 1) * cell).min(w) {
                        sum = _mm_add_pd(sum, _mm_loadu_pd(line.as_ptr().add(2 * x)));
                    }
                    *m = sum;
                }
            }
        }
        let height = rows.len();
        for (i, (c, m)) in colour.iter_mut().zip(moments).enumerate() {
            let x = (i * cell).min(w)..((i + 1) * cell).min(w);
            let count = (x.len() * height) as f64;
            let sum = [0, 1, 2].map(|c| {
                let part = columns[c].get_unchecked(x.clone());
                part.iter().fold(0.0, |a, b| a + b)
            });
            *c = _mm256_setr_pd(sum[0], sum[1], sum[2], count);
            if FROM == 2 {
                *m = _mm_set1_pd(count);
            }
        }
    }

    /// [`super::detail_value`] of four opaque pixels.
    #[inline(always)]
    unsafe fn detail4<const FROM: u8>(b: __m256d, g: __m256d, r: __m256d) -> __m256d {
        let one = _mm256_set1_pd(1.0);
        if FROM == 0 {
            let r = _mm256_mul_pd(r, _mm256_set1_pd(0.2126));
            let g = _mm256_mul_pd(g, _mm256_set1_pd(0.7152));
            let b = _mm256_mul_pd(b, _mm256_set1_pd(0.0722));
            _mm256_min_pd(_mm256_add_pd(_mm256_add_pd(r, g), b), one)
        } else {
            let max = _mm256_max_pd(_mm256_max_pd(r, g), b);
            let min = _mm256_min_pd(_mm256_min_pd(r, g), b);
            let v = _mm256_min_pd(_mm256_div_pd(_mm256_sub_pd(max, min), max), one);
            _mm256_and_pd(v, _mm256_cmp_pd::<_CMP_GT_OQ>(max, _mm256_set1_pd(1e-6)))
        }
    }

    struct Frames {
        src: *const u8,
        src_stride: usize,
        dst: *mut u8,
        dst_stride: usize,
    }

    impl Frames {
        /// The pixel (x, y) in both frames.
        #[inline(always)]
        unsafe fn at(&self, x: usize, y: usize) -> (*const u8, *mut u8) {
            (
                self.src.add(y * self.src_stride + x * 4),
                self.dst.add(y * self.dst_stride + x * 4),
            )
        }
    }

    /// Node (i, j) of level `l`: drawn if it is uniform enough, else its quarters.
    #[target_feature(enable = "avx2")]
    unsafe fn split(
        job: &Job,
        tile: &Tile,
        f: &Frames,
        root: (usize, usize),
        l: usize,
        i: usize,
        j: usize,
    ) {
        let size = job.cell << l;
        let at = (root.0 + i * size, root.1 + j * size);
        if at.0 >= job.w || at.1 >= job.h {
            return;
        }
        let k = tile.levels[l] + (j << (job.depth - l)) + i;
        if l > 0 {
            let mut q = [0.0; 2];
            _mm_storeu_pd(q.as_mut_ptr(), tile.moments[k]);
            let node = Node {
                q: q[0],
                q2: q[1],
                ..Node::default()
            };
            if node.stddev() > job.s.threshold {
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    split(job, tile, f, root, l - 1, 2 * i + di, 2 * j + dj);
                }
                return;
            }
        }
        leaf(job, f, tile.colour[k], at, size);
    }

    /// The colours of a leaf, straight and without its coverage.
    struct Paint<'a> {
        job: &'a Job,
        fill: __m256d,
        border: __m256d,
    }

    impl Paint<'_> {
        /// The premultiplied result of a pixel in ring `ring` whose original
        /// is `orig` (which only one mode looks at).
        #[inline(always)]
        unsafe fn result(&self, ring: usize, orig: __m256d) -> __m256d {
            let (shape, border) = self.job.rings[ring];
            let output = self.job.s.output;
            let base = if output == OutputMode::SourceWithGrid {
                unpremul(orig)
            } else {
                self.fill
            };
            let border = _mm256_set1_pd(border);
            let a = _mm256_permute4x64_pd::<0xff>(base);
            let (rgb, a) = match output {
                OutputMode::Flat => (base, a),
                OutputMode::Wireframe => (self.border, _mm256_mul_pd(border, a)),
                _ => (mix(base, self.border, border), a),
            };
            let a = _mm256_mul_pd(a, _mm256_set1_pd(shape));
            _mm256_blend_pd::<8>(_mm256_mul_pd(rgb, a), a)
        }

        /// The pixels `xs` of a row, all in one ring.
        #[inline(always)]
        unsafe fn run(
            &self,
            ring: usize,
            from: *const u8,
            to: *mut u8,
            xs: std::ops::Range<usize>,
        ) {
            let amount = _mm256_set1_pd(self.job.s.amount);
            if let Some(table) = self.job.grid.get(ring) {
                // Far from the border the picture stays: all blends have weight 0.
                let same = self.job.rings[ring] == (1.0, 0.0);
                for x in xs {
                    let (from, to) = (from.add(x * 4), to.add(x * 4));
                    let px = from.cast::<u32>().read_unaligned();
                    let [b, g, r, a] = px.to_le_bytes();
                    if a != 255 {
                        let (_, orig) = pixel(from);
                        put(mix(orig, self.result(ring, orig), amount), to);
                        continue;
                    }
                    let v = if same {
                        px
                    } else {
                        table[0][b as usize] | table[1][g as usize] | table[2][r as usize]
                    };
                    to.cast::<u32>().write_unaligned(v);
                }
                return;
            }
            let res = self.result(ring, self.fill);
            let mut x = xs.start;
            while x + 2 <= xs.end {
                let px = from.add(x * 4).cast::<u64>().read_unaligned();
                for (k, (_, orig)) in two(px).into_iter().enumerate() {
                    put(mix(orig, res, amount), to.add((x + k) * 4));
                }
                x += 2;
            }
            if x < xs.end {
                let (_, orig) = pixel(from.add(x * 4));
                put(mix(orig, res, amount), to.add(x * 4));
            }
        }
    }

    #[inline(always)]
    unsafe fn mix(a: __m256d, b: __m256d, t: __m256d) -> __m256d {
        _mm256_add_pd(a, _mm256_mul_pd(_mm256_sub_pd(b, a), t))
    }

    /// See [`super::unpremul`].
    #[inline(always)]
    unsafe fn unpremul(p: __m256d) -> __m256d {
        if is_opaque(p) {
            return p;
        }
        let a = _mm256_permute4x64_pd::<0xff>(p);
        let some = _mm256_cmp_pd::<_CMP_GT_OQ>(a, _mm256_set1_pd(1e-6));
        let k = _mm256_div_pd(_mm256_set1_pd(1.0), a);
        _mm256_blend_pd::<8>(_mm256_and_pd(_mm256_mul_pd(p, k), some), p)
    }

    /// Whether the alpha of a pixel is exactly 1 (the usual case, in which
    /// divisions by it can be left out).
    #[inline(always)]
    unsafe fn is_opaque(p: __m256d) -> bool {
        _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(p, _mm256_set1_pd(1.0))) & 8 != 0
    }

    /// The pixel as straight f32 and premultiplied again.
    #[inline(always)]
    unsafe fn round_trip(p: __m256d) -> __m128 {
        if is_opaque(p) {
            return _mm256_cvtpd_ps(p);
        }
        let a = _mm256_permute4x64_pd::<0xff>(p);
        let some = _mm256_cmp_pd::<_CMP_GT_OQ>(a, _mm256_setzero_pd());
        let v = _mm256_and_pd(_mm256_div_pd(p, a), some);
        let v = _mm256_cvtpd_ps(_mm256_blend_pd::<8>(v, p));
        let a = _mm_permute_ps::<0xff>(v);
        _mm_mul_ps(v, _mm_blend_ps::<8>(a, _mm_set1_ps(1.0)))
    }

    /// Values as 8-bit pixels, see `host_pixels::to_u8`.
    #[inline(always)]
    unsafe fn bytes(v: __m128) -> u32 {
        let v = _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), _mm_set1_ps(1.0));
        let v = _mm_add_ps(_mm_mul_ps(v, _mm_set1_ps(255.0)), _mm_set1_ps(0.5));
        let v = _mm_cvttps_epi32(v);
        let v = _mm_packs_epi32(v, v);
        _mm_cvtsi128_si32(_mm_packus_epi16(v, v)) as u32
    }

    #[inline(always)]
    unsafe fn put(p: __m256d, to: *mut u8) {
        to.cast::<u32>().write_unaligned(bytes(round_trip(p)));
    }

    /// [`super::solid`], quickly for the opaque pixels: there alpha is exact
    /// (1 - alpha and the sum are), which leaves the colours' interval.
    #[inline(always)]
    unsafe fn solid(res: __m256d) -> Option<u32> {
        let one = _mm256_set1_pd(1.0);
        if is_opaque(res) {
            let size = _mm256_andnot_pd(_mm256_set1_pd(-0.0), res);
            let k = _mm256_set1_pd(1.0 / (1u64 << 51) as f64);
            let slack = _mm256_mul_pd(_mm256_add_pd(size, one), k);
            let slack = _mm256_blend_pd::<8>(slack, _mm256_setzero_pd());
            let lo = bytes(_mm256_cvtpd_ps(_mm256_sub_pd(res, slack)));
            let hi = bytes(_mm256_cvtpd_ps(_mm256_add_pd(res, slack)));
            return (lo == hi).then_some(lo);
        }
        let mut v = [0.0; 4];
        _mm256_storeu_pd(v.as_mut_ptr(), res);
        super::solid(v).map(u32::from_ne_bytes)
    }

    /// `n` equal pixels.
    #[inline(always)]
    unsafe fn fill(to: *mut u8, n: usize, v: u32) {
        let to = to.cast::<u32>();
        if n >= 8 {
            let v = _mm256_set1_epi32(v as i32);
            for x in (0..n - 7).step_by(8) {
                _mm256_storeu_si256(to.add(x).cast(), v);
            }
            _mm256_storeu_si256(to.add(n - 8).cast(), v);
        } else if n >= 4 {
            let v = _mm_set1_epi32(v as i32);
            _mm_storeu_si128(to.cast(), v);
            _mm_storeu_si128(to.add(n - 4).cast(), v);
        } else {
            for x in 0..n {
                to.add(x).write_unaligned(v);
            }
        }
    }

    /// Copies pixels; a transparent one has no colour.
    #[inline(always)]
    unsafe fn original(from: *const u8, to: *mut u8, n: usize) {
        for x in 0..n {
            let p = from.add(x * 4).cast::<u32>().read_unaligned();
            let p = if u32::from_le(p) >> 24 == 0 { 0 } else { p };
            to.add(x * 4).cast::<u32>().write_unaligned(p);
        }
    }

    /// Draws the square: rings around a middle in which all pixels are alike.
    #[target_feature(enable = "avx2")]
    unsafe fn leaf(job: &Job, f: &Frames, node: __m256d, (x0, y0): (usize, usize), size: usize) {
        let [r, g, b] = job.s.border_rgb;
        let paint = Paint {
            job,
            fill: unpremul(node),
            border: _mm256_setr_pd(b, g, r, 0.0),
        };
        let (w, h) = (size.min(job.w - x0), size.min(job.h - y0));
        let last = job.rings.len() - 1;
        // Rings count up from the edge to `inner`, which is the rest of a row.
        let inner = |y: usize| y.min(size - 1 - y).min(last);
        let grid = !job.grid.is_empty();
        // The pixels of the rings, if they do not depend on the original.
        // Tiny squares are cheaper pixel by pixel.
        if job.s.amount == 1.0 && !grid && w * h >= 4 {
            let mut known = [0u32; MAX_RINGS];
            let known = &mut known[..=inner(size / 2)];
            let mut all = true;
            for (ring, k) in known.iter_mut().enumerate() {
                match solid(paint.result(ring, node)) {
                    Some(v) => *k = v,
                    None => all = false,
                }
            }
            if all {
                for y in 0..h {
                    let (_, to) = f.at(x0, y0 + y);
                    let inner = inner(y);
                    fill(to, w, known[inner]);
                    for (x, &v) in known[..inner].iter().enumerate() {
                        for x in [x, size - 1 - x] {
                            if x < w {
                                to.add(x * 4).cast::<u32>().write_unaligned(v);
                            }
                        }
                    }
                }
                return;
            }
        }
        for y in 0..h {
            let (from, to) = f.at(x0, y0 + y);
            let inner = inner(y);
            for x in 0..inner.min(w) {
                paint.run(x, from, to, x..x + 1);
            }
            let end = (size - inner).min(w);
            if inner < end {
                paint.run(inner, from, to, inner..end);
            }
            for x in size - inner..w {
                paint.run(size - 1 - x, from, to, x..x + 1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests: the original's test/test_math.cpp, ported, plus
// render-level checks. Section numbers match the
// original file's.

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::geometry::Region;

    #[test]
    fn unit_is_the_division_for_every_byte() {
        for c in 0..=255u8 {
            let c = c as f32;
            assert_eq!(c * UNIT[0] + c * UNIT[1], c / 255.0);
        }
    }

    /// Whatever the original is, a solid pixel is the one its blend gives.
    #[test]
    fn solid_pixels_do_not_depend_on_the_original() {
        let (mut solids, n) = (0, 20_000);
        for i in 0..n {
            let v = |k| rand2(i, k);
            let a = [1.0, v(0), v(0) * 1e-3, 0.0][i as usize % 4];
            let res = [v(1) * 1.2 - 0.1, v(2), (v(3) * 255.0).round() / 255.0].map(|c| c * a);
            let res = [res[0], res[1], res[2], a];
            let Some(px) = solid(res) else { continue };
            solids += 1;
            for k in 0..20 {
                let byte = |c| (rand2(i * 20 + k, c) * 256.0) as u8;
                let alpha = if k % 2 == 0 { 255 } else { byte(4) };
                let orig = host_pixels::from_bgra8([byte(5), byte(6), byte(7), alpha]);
                let orig = decode_premul(orig);
                let mix = std::array::from_fn(|c| lerp(orig[c], res[c], 1.0));
                let [b, g, r, a] = host_pixels::to_bgra8(encode(mix));
                assert_eq!([r, g, b, a], px, "{res:?} over {orig:?}");
            }
        }
        assert!(solids > n / 2);
    }

    /// The 8-bit path writes what decoding, rendering and encoding write.
    #[test]
    fn bgra8_frames_equal_the_float_path() {
        for (w, h) in [(1, 1), (7, 5), (3, 40), (131, 77)] {
            for opaque in [true, false] {
                let stride = w * 4 + 12;
                let src: Vec<u8> = (0..stride * h)
                    .map(|i| match (i % stride % 4, opaque) {
                        (3, true) => 255,
                        (3, false) if i % 7 < 2 => 0,
                        (c, _) => {
                            // Flat areas and detailed ones.
                            let (x, y) = ((i % stride / 4) as i32, (i / stride) as i32);
                            let rough = rand2(i as i32, 1) * ((x / 20 + y / 20) % 3) as f64;
                            (60.0 * c as f64 + 40.0 * rough) as u8
                        }
                    })
                    .collect();
                let img = host_pixels::decode_bgra8(&src, stride, w, h);
                for k in 0..72 {
                    let s = Settings {
                        output: OutputMode::from_popup(k % 4 + 1),
                        from: DetailFrom::from_popup(k / 4 % 3 + 1),
                        min_cell: [1, 2, 7][k as usize % 3],
                        depth: k / 12,
                        threshold: [0.0, 0.05][k as usize / 3 % 2],
                        amount: [1.0, 1.0, 0.3, 0.0][k as usize / 5 % 4],
                        ..Settings::default()
                    };
                    let mut want = vec![7u8; src.len()];
                    host_pixels::encode_bgra8(&render(s, &img), &mut want, stride);
                    let mut got = vec![7u8; src.len()];
                    render_bgra8(s, &src, stride, &mut got, stride, (w, h));
                    assert!(got == want, "{w}x{h} opaque {opaque} {s:?}");
                }
            }
        }
    }

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /* The original's deterministic hash (SaMath.h's
    sa_rand2, Wang hash), so the sampled points are the
    same family the C++ tests used. */
    fn hash_u32(mut x: u32) -> u32 {
        x = (x ^ 61) ^ (x >> 16);
        x = x.wrapping_add(x << 3);
        x = x ^ (x >> 4);
        x = x.wrapping_mul(0x27d4eb2d);
        x = x ^ (x >> 15);
        x
    }

    fn rand2(x: i32, y: i32) -> f64 {
        (hash_u32((x as u32).wrapping_mul(0x9e3779b9) ^ hash_u32(y as u32)) >> 8) as f64
            * (1.0 / 16777216.0)
    }

    /// The original test's synthetic picture, in LAYER
    /// coordinates: flat on the left, increasingly busy on
    /// the right.
    fn pic_at(lx: f64, ly: f64) -> [f64; 4] {
        let busy = clamp01((lx + 400.0) / 800.0);
        let fine = (lx * 0.9).sin() * (ly * 0.8).cos();
        let base = 0.5 + 0.2 * (lx * 0.01 + ly * 0.013).sin();
        let v = clamp01(base + 0.45 * busy * fine);
        [v, clamp01(v * 0.7 + 0.2), clamp01(1.0 - v), 1.0]
    }

    /// Build a pyramid over the synthetic picture exactly
    /// as the render does: the picture sampled at pixel
    /// centres into a decoded plane (opaque, so premul ==
    /// straight), then [`build_pyramid`] over the region's
    /// own rect. (cx0, cy0, cw0, ch0) are in CELLS and must
    /// cover whole roots, as in the original test.
    fn pic_pyramid(
        cx0: i32,
        cy0: i32,
        cw0: usize,
        ch0: usize,
        cell: i32,
        depth: i32,
        from: DetailFrom,
    ) -> Pyramid {
        let iw = (cw0 * cell as usize) as i32;
        let ih = (ch0 * cell as usize) as i32;
        let origin = (cx0 * cell, cy0 * cell);
        let mut pixels = vec![[0.0f64; 4]; (iw * ih) as usize];
        for by in 0..ih {
            for bx in 0..iw {
                pixels[(by * iw + bx) as usize] = pic_at(
                    origin.0 as f64 + bx as f64 + 0.5,
                    origin.1 as f64 + by as f64 + 0.5,
                );
            }
        }
        let s = Settings {
            from,
            min_cell: cell,
            depth,
            ..Settings::default()
        };
        build_pyramid(
            |i| pixels[i],
            iw,
            ih,
            origin,
            Rect::new(origin.0, origin.1, origin.0 + iw, origin.1 + ih),
            &s,
            1,
        )
    }

    /* -- 1. the detail channel --------------------------- */
    #[test]
    fn detail_channel_is_bounded_and_honest() {
        for k in 0..4000 {
            let rgba = [rand2(k, 11), rand2(k, 12), rand2(k, 13), rand2(k, 14)];
            for from in [
                DetailFrom::Luminance,
                DetailFrom::Saturation,
                DetailFrom::Alpha,
            ] {
                let v = detail_value(rgba, from);
                assert!((0.0..=1.0).contains(&v), "detail channel is in 0..1");
                assert!(v.is_finite(), "detail channel is finite");
            }
            assert!(
                near(detail_value(rgba, DetailFrom::Alpha), rgba[3], 1e-6),
                "Alpha reads alpha"
            );
        }
    }

    /* -- 2. the depth budget ----------------------------- */
    #[test]
    fn depth_budget_depends_only_on_the_parameters() {
        let mut worst_root = 0;
        let mut reduced = 0;
        /* From one, not from CELL_MIN: a low-resolution
        preview scales the cell size below the slider's own
        minimum, so the budget has to be right down there
        too. */
        for cell in 1..=CELL_MAX {
            for d in DEPTH_MIN..=DEPTH_MAX {
                let ed = effective_depth(cell, d);
                let rt = root_size(cell, d);
                assert!(ed >= 0 && ed <= d, "the budget only ever reduces the depth");
                assert_eq!(
                    rt,
                    cell << ed,
                    "the root is the cell times two to the depth"
                );
                assert!(rt <= ROOT_MAX, "the root fits its cap");
                assert!(rt >= cell, "the root is at least one cell");
                assert_eq!(effective_depth(cell, d), ed, "the budget is deterministic");
                assert_eq!(effective_depth(cell, ed), ed, "the budget is idempotent");
                if (cell << d) <= ROOT_MAX {
                    assert_eq!(ed, d, "a depth that fits is kept");
                } else {
                    reduced += 1;
                }
                worst_root = worst_root.max(rt);
            }
        }
        assert!(reduced > 0, "some settings really do need reducing");
        assert_eq!(worst_root, ROOT_MAX);
    }

    /* -- 3. the pyramid layout --------------------------- */
    #[test]
    fn pyramid_levels_tile_the_allocation() {
        for d in 0..=DEPTH_MAX {
            for roots in 1..=6i32 {
                let cw0 = (roots << d) as usize;
                let ch0 = ((roots + 1) << d) as usize;
                let mut expect = 0usize;
                for l in 0..=d {
                    assert_eq!(
                        level_offset(cw0, ch0, l),
                        expect,
                        "each level starts where the last ended"
                    );
                    let sz = (cw0 >> l) * (ch0 >> l);
                    assert!(sz > 0, "no level is empty");
                    expect += sz;
                }
                assert_eq!(pyramid_total(cw0, ch0, d), expect, "the total is the sum");
                assert_eq!(
                    cw0 >> d,
                    roots as usize,
                    "the top level is one entry per root"
                );
                for l in 1..=d {
                    assert_eq!(
                        (cw0 >> l) * 2,
                        cw0 >> (l - 1),
                        "each level is exactly half the one below"
                    );
                }
            }
        }
    }

    /* -- 4. the moments really do average ---------------- */
    #[test]
    fn variance_survives_the_trip_up_the_pyramid() {
        let (cell, depth) = (4, 3);
        let cw0 = 2usize << depth;
        let ch0 = 2usize << depth;
        let (cx0, cy0) = (-(1 << depth), 0);
        let pyr = pic_pyramid(cx0, cy0, cw0, ch0, cell, depth, DetailFrom::Luminance);

        let mut worst_q = 0.0f64;
        let mut worst_s = 0.0f64;
        for l in 0..=depth {
            let (w, h) = (pyr.level_w(l), pyr.level_h(l));
            for j in 0..h {
                for i in 0..w {
                    let n = pyr.node(l, i, j);
                    /* The same statistics, straight from the
                    pixels. */
                    let side = cell << l;
                    let px0 = (cx0 + ((i as i32) << l)) * cell;
                    let py0 = (cy0 + ((j as i32) << l)) * cell;
                    let (mut sq, mut sq2) = (0.0f64, 0.0f64);
                    for y in 0..side {
                        for x in 0..side {
                            let rgba =
                                pic_at(px0 as f64 + x as f64 + 0.5, py0 as f64 + y as f64 + 0.5);
                            let q = detail_value(rgba, DetailFrom::Luminance);
                            sq += q;
                            sq2 += q * q;
                        }
                    }
                    let inv = 1.0 / (side * side) as f64;
                    let mq = sq * inv;
                    let mq2 = sq2 * inv;
                    let sd = (mq2 - mq * mq).max(0.0).sqrt();
                    assert!(near(n.q, mq, 2e-4), "the mean survived (L={l})");
                    assert!(near(n.stddev(), sd, 2e-3), "the spread survived (L={l})");
                    worst_q = worst_q.max((n.q - mq).abs());
                    worst_s = worst_s.max((n.stddev() - sd).abs());
                    assert!(n.stddev() >= 0.0, "the spread is not negative");
                    assert!(!n.stddev().is_nan(), "the spread is not a NaN");
                }
            }
        }
        /* f64 moments: far inside the original's f32
        tolerances. */
        assert!(
            worst_q < 1e-9 && worst_s < 1e-9,
            "worst {worst_q} / {worst_s}"
        );
    }

    /* -- 5. what a leaf is ------------------------------- */
    #[test]
    fn a_leaf_is_a_square_of_the_lattice() {
        let mut leaves = 0usize;
        let mut split = 0usize;
        for k in 0..24 {
            let mut p = Settings {
                min_cell: 2 + (rand2(k, 21) * 10.0) as i32,
                depth: DEPTH_MIN + (rand2(k, 22) * (DEPTH_MAX - DEPTH_MIN + 1) as f64) as i32,
                threshold: 0.01 + rand2(k, 23) * 0.2,
                border: 1.0,
                gap: 0.0,
                ..Settings::default()
            };
            if p.depth > DEPTH_MAX {
                p.depth = DEPTH_MAX;
            }
            let d = effective_depth(p.min_cell, p.depth);
            let cw0 = 3usize << d;
            let ch0 = 3usize << d;
            let (cx0, cy0) = (-(1 << d), -(1 << d));
            let pyr = pic_pyramid(cx0, cy0, cw0, ch0, p.min_cell, d, DetailFrom::Luminance);

            for sidx in 0..3000 {
                let lx = cx0 as f64 * p.min_cell as f64
                    + rand2(k * 3001 + sidx, 24) * (cw0 * p.min_cell as usize) as f64;
                let ly = cy0 as f64 * p.min_cell as f64
                    + rand2(k * 3001 + sidx, 25) * (ch0 * p.min_cell as usize) as f64;
                let Some((n, l, x0, y0, sz)) = pyr.leaf(&p, lx, ly) else {
                    continue;
                };
                leaves += 1;
                if l < d {
                    split += 1;
                }
                assert!((0..=d).contains(&l), "the level is inside the hierarchy");
                assert!(
                    near(sz, (p.min_cell << l) as f64, 1e-4),
                    "the square is the cell size doubled up the levels"
                );
                assert!(
                    lx >= x0 - 1e-3 && lx < x0 + sz + 1e-3,
                    "the point is in its square"
                );
                assert!(
                    ly >= y0 - 1e-3 && ly < y0 + sz + 1e-3,
                    "the point is in its square"
                );
                let qx = (x0 / p.min_cell as f64).floor() as i32;
                let qy = (y0 / p.min_cell as f64).floor() as i32;
                assert_eq!((qx - cx0) & ((1 << l) - 1), 0, "the square is aligned");
                assert_eq!((qy - cy0) & ((1 << l) - 1), 0, "the square is aligned");
                /* Every point in a leaf gets the same leaf. */
                let (n2, l2, x2, y2, s2) = pyr
                    .leaf(&p, x0 + sz * 0.5, y0 + sz * 0.5)
                    .expect("the centre is in the grid");
                assert!(
                    l2 == l && x2 == x0 && y2 == y0 && s2 == sz,
                    "the whole square agrees on being one leaf"
                );
                assert!(n2.r == n.r && n2.q == n.q, "and on its colour");
            }
        }
        assert!(
            split > leaves / 20,
            "the picture actually caused some subdivision"
        );
    }

    /* -- 6. a window agrees with the whole --------------- */
    #[test]
    fn a_window_matches_the_whole_frame() {
        let mut compared = 0usize;
        let mut deep = 0usize;
        let mut shallow = 0usize;
        for k in 0..30 {
            let mut p = Settings {
                min_cell: 3 + (rand2(k, 31) * 8.0) as i32,
                depth: 2 + (rand2(k, 32) * 4.0) as i32,
                threshold: 0.02 + rand2(k, 33) * 0.12,
                border: 1.0,
                gap: 0.0,
                ..Settings::default()
            };
            if p.depth > DEPTH_MAX {
                p.depth = DEPTH_MAX;
            }
            let d = effective_depth(p.min_cell, p.depth);

            /* Both grids start on a ROOT boundary and cover
            whole roots — the contract the render guarantees
            by deriving its origin from the layer position
            with floor division. */
            let (bx0, by0) = (-(2 << d), -(2 << d));
            let (bcw, bch) = (6usize << d, 6usize << d);
            let big = pic_pyramid(bx0, by0, bcw, bch, p.min_cell, d, DetailFrom::Luminance);

            let wx0 = bx0 + ((1 + (k % 3)) << d);
            let wy0 = by0 + ((1 + (k % 2)) << d);
            let (wcw, wch) = (2usize << d, 2usize << d);
            let win = pic_pyramid(wx0, wy0, wcw, wch, p.min_cell, d, DetailFrom::Luminance);

            for sidx in 0..4000 {
                let lx = wx0 as f64 * p.min_cell as f64
                    + rand2(k * 4001 + sidx, 34) * (wcw * p.min_cell as usize) as f64;
                let ly = wy0 as f64 * p.min_cell as f64
                    + rand2(k * 4001 + sidx, 35) * (wch * p.min_cell as usize) as f64;
                let (Some((nb, lb, xb, yb, sb)), Some((nw, lw, xw, yw, sw))) =
                    (big.leaf(&p, lx, ly), win.leaf(&p, lx, ly))
                else {
                    continue;
                };
                assert_eq!(lb, lw, "the same level");
                assert!(xb == xw && yb == yw && sb == sw, "the same square");
                assert!(
                    nb.r == nw.r && nb.g == nw.g && nb.b == nw.b && nb.a == nw.a,
                    "the same colour"
                );
                compared += 1;
                if lb == 0 {
                    deep += 1;
                }
                if lb == d {
                    shallow += 1;
                }
            }
        }
        assert!(compared > 0, "there was something to compare");
        assert!(
            deep > compared / 100,
            "some points reached the finest level"
        );
        assert!(shallow > compared / 100, "and some stopped at the root");
    }

    /* -- 7. gap and border ------------------------------- */
    #[test]
    fn gap_and_border_are_concentric_and_bounded() {
        for k in 0..400 {
            let p = Settings {
                min_cell: 8,
                depth: 3,
                threshold: 0.1,
                gap: rand2(k, 41) * GAP_MAX,
                border: rand2(k, 42) * BORDER_MAX,
                ..Settings::default()
            };
            let size = 64.0f64;
            let (x0, y0) = (100.0f64, -40.0f64);
            assert!(
                near(edge_dist(x0, y0 + size * 0.5, x0, y0, size), 0.0, 1e-4),
                "zero on the left edge"
            );
            assert!(
                near(
                    edge_dist(x0 + size, y0 + size * 0.5, x0, y0, size),
                    0.0,
                    1e-4
                ),
                "zero on the right edge"
            );
            assert!(
                near(
                    edge_dist(x0 + size * 0.5, y0 + size * 0.5, x0, y0, size),
                    size * 0.5,
                    1e-4
                ),
                "half the side at the centre"
            );
            let (mut prev_shape, mut prev_border) = (-1.0f64, 2.0f64);
            for sidx in 0..=640 {
                let d = sidx as f64 * 0.05;
                let sc = shape_cover(d, &p);
                let bc = border_cover(d, &p);
                assert!((0.0..=1.0).contains(&sc), "shape coverage is in 0..1");
                assert!((0.0..=1.0).contains(&bc), "border coverage is in 0..1");
                assert!(
                    sc >= prev_shape - 1e-6,
                    "the square fills in as you move inward"
                );
                assert!(
                    bc <= prev_border + 1e-6,
                    "the border fades out as you move inward"
                );
                prev_shape = sc;
                prev_border = bc;
            }
            assert!(
                near(shape_cover(1000.0, &p), 1.0, 1e-6),
                "the middle is solid"
            );
            assert!(
                near(border_cover(1000.0, &p), 0.0, 1e-6),
                "the middle is not border"
            );
        }
    }

    // -----------------------------------------------------------------
    // Render level

    /// A small image with an alpha variety (premultiplied-
    /// legal: alpha 0 only where rgb is 0).
    fn test_image() -> Image {
        let px = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0],
            [0.25, 0.5, 0.75, 0.25],
            [2.0, 1.0, 0.5, 0.5],
            [0.1, 0.2, 0.3, 1.0],
        ];
        Image::new(3, 2, px)
    }

    #[test]
    fn amount_zero_is_a_verbatim_copy() {
        let img = test_image();
        let s = Settings {
            amount: 0.0,
            ..Settings::default()
        };
        assert_eq!(render(s, &img).pixels, img.pixels);
    }

    #[test]
    fn wireframe_without_a_border_is_transparent() {
        let img = test_image();
        let s = Settings {
            output: OutputMode::Wireframe,
            border: 0.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert!(out.pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
    }

    #[test]
    fn flat_over_a_solid_colour_is_the_colour() {
        /* Exactly one root (96x96 at the defaults), so no
        cell straddles the layer edge — a straddling cell's
        mean is diluted by the empty outside, by design. */
        let img = Image::new(96, 96, vec![[0.2, 0.4, 0.6, 1.0]; 96 * 96]);
        let s = Settings {
            output: OutputMode::Flat,
            ..Settings::default()
        };
        assert_eq!(render(s, &img).pixels, img.pixels);
    }

    #[test]
    fn grid_without_a_border_is_the_picture() {
        /* Source With Grid with no border band draws the
        picture itself, untouched. */
        let img = test_image();
        let s = Settings {
            output: OutputMode::SourceWithGrid,
            border: 0.0,
            ..Settings::default()
        };
        assert_eq!(render(s, &img).pixels, img.pixels);
    }

    #[test]
    fn rect_render_equals_crop_and_origin_shifts() {
        /* A busy 150x110 picture with an alpha variety. */
        let (w, h) = (150usize, 110usize);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let a = if (x * 7 + y * 13) % 11 == 0 { 0.5 } else { 1.0 };
                px.push([
                    rand2(x as i32, y as i32) as f32 * a,
                    ((x + y) as f32 / (w + h) as f32) * a,
                    rand2(y as i32, x as i32) as f32 * a,
                    a,
                ]);
            }
        }
        let img = Image::new(w, h, px);
        let s = Settings {
            gap: 2.0,
            border: 1.5,
            ..Settings::default()
        };

        /* The picture placed at layer (13, 9) on a bigger
        transparent canvas; the full render of the canvas
        is the reference. */
        let (cw, ch) = (190usize, 140usize);
        let (ox, oy) = (13usize, 9usize);
        let mut canvas = Image::transparent(cw, ch);
        for y in 0..h {
            for x in 0..w {
                canvas.pixels[(y + oy) * cw + (x + ox)] = img.pixels[y * w + x];
            }
        }
        let full = render(s, &canvas);
        let region = Region {
            x: ox,
            y: oy,
            width: w,
            height: h,
        };
        let want = full.crop(region);

        /* The same output rect rendered directly. */
        let part = render_rect(s, &canvas, (0, 0), (ox as i32, oy as i32), w, h);
        assert_eq!(part.pixels, want.pixels);

        /* The same layer picture delivered in a buffer
        whose top-left sits at layer (-5, -7): the content
        shifts by (+5, +7) inside the buffer and the render
        must not move. */
        let mut shifted = Image::transparent(cw + 5, ch + 7);
        for y in 0..ch {
            for x in 0..cw {
                shifted.pixels[(y + 7) * shifted.width + (x + 5)] = canvas.pixels[y * cw + x];
            }
        }
        let part2 = render_rect(s, &shifted, (-5, -7), (ox as i32, oy as i32), w, h);
        assert_eq!(part2.pixels, want.pixels);
    }

    #[test]
    fn worker_count_does_not_change_the_picture() {
        let img = test_image();
        let s = Settings::default();
        assert_eq!(
            render_with_workers(s, &img, 1).pixels,
            render_with_workers(s, &img, 4).pixels
        );
    }

    #[test]
    fn checkout_margin_is_the_originals_formula() {
        /* Defaults: root 6 * 2^4 = 96 -> (96 + 2) + 1. */
        assert_eq!(Settings::default().checkout_margin(), 99);
        /* The root cap bites: 64 at depth 6 reduces to
        depth 3, root 512 -> 515. */
        let capped = Settings {
            min_cell: 64,
            depth: 6,
            ..Settings::default()
        };
        assert_eq!(capped.checkout_margin(), 515);
        /* The smallest tree: 4 at depth 1 -> root 8 -> 11. */
        let small = Settings {
            min_cell: 4,
            depth: 1,
            ..Settings::default()
        };
        assert_eq!(small.checkout_margin(), 11);
    }

    #[test]
    fn sanitized_clamps_and_defaults() {
        let s = Settings {
            threshold: f64::NAN,
            min_cell: 0,
            depth: 99,
            border: -3.0,
            gap: 100.0,
            amount: 2.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.threshold, THRESHOLD_DEFAULT);
        assert_eq!(s.min_cell, CELL_FLOOR);
        assert_eq!(s.depth, DEPTH_MAX);
        assert_eq!(s.border, 0.0);
        assert_eq!(s.gap, GAP_MAX);
        assert_eq!(s.amount, 1.0);
    }
    #[test]
    #[ignore]
    fn zz_range_bench() {
        let w = 1920usize;
        let h = 1080usize;
        let mut img = Image::new(w, h, vec![[0.0; 4]; w * h]);
        for y in 0..h {
            for x in 0..w {
                let v = ((x as f32 * 0.05).sin() * (y as f32 * 0.03).cos() * 0.5 + 0.5) as f32;
                img.pixels[y * w + x] = [v, 1.0 - v, v * 0.5, 1.0];
            }
        }
        let cases = [
            ("default", Settings::default()),
            (
                "cell1 depth8 thr0",
                Settings {
                    min_cell: 1,
                    depth: DEPTH_MAX,
                    threshold: 0.0,
                    ..Settings::default()
                },
            ),
            (
                "cell512 depth0",
                Settings {
                    min_cell: CELL_MAX,
                    depth: 0,
                    ..Settings::default()
                },
            ),
            (
                "gap64 border32",
                Settings {
                    gap: GAP_MAX,
                    border: BORDER_MAX,
                    ..Settings::default()
                },
            ),
        ];
        for (name, s) in cases {
            let t = std::time::Instant::now();
            let out = render(s, &img);
            assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
            eprintln!("BENCH {name}: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }
}
