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
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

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

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Smoothstep with the edges pre-ordered by the caller
/// (e0 < e1); a zero-width edge is a step at e0.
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
/// the decoded input planes. The origin is a root
/// boundary and the extent is a whole number of roots,
/// which is what the descent's shift-by-level indexing
/// requires and what makes a tile build the same tree as
/// the frame. Pixels outside the input buffer are empty:
/// they contribute nothing to a cell's sums, exactly as
/// the original's level-0 pass skips samples outside the
/// checked-out source.
#[allow(clippy::too_many_arguments)]
fn build_pyramid(
    premul: &[[f64; 4]],
    straight: &[[f64; 4]],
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
                        let p = premul[idx];
                        r += p[0];
                        g += p[1];
                        b += p[2];
                        a += p[3];
                        let v = detail_value(straight[idx], s.from);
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
fn decode_premul(p: [f32; 4]) -> [f64; 4] {
    let c = clean(p);
    let a = c[3] as f64;
    [c[0] as f64 * a, c[1] as f64 * a, c[2] as f64 * a, a]
}

/// One input pixel as the detail channel sees it:
/// STRAIGHT colour, in f64 — the original un-premultiplies
/// before reading the detail value, so a soft matte edge
/// does not look like a hard luminance edge.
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

    /* Decode the whole checkout (the halo included — the
    pyramid reads all of it): premultiplied for the colour
    sums, straight for the detail channel. */
    let mut premul = vec![[0.0f64; 4]; input.width * input.height];
    let mut straight = vec![[0.0f64; 4]; input.width * input.height];
    for (i, p) in input.pixels.iter().enumerate() {
        premul[i] = decode_premul(*p);
        straight[i] = decode_straight(*p);
    }

    let out_layer = Rect::new(
        output_origin.0,
        output_origin.1,
        output_origin.0 + out_w as i32,
        output_origin.1 + out_h as i32,
    );
    let pyr = build_pyramid(
        &premul,
        &straight,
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

    let mut out = vec![[0.0f32; 4]; out_w * out_h];
    for_each_row_chunk(&mut out, out_w, workers, |y0, chunk| {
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
                    premul[by as usize * iw as usize + bx as usize]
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
                            OutputMode::Flat => ([fill[0], fill[1], fill[2]], fill[3] * shape),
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
    });
    Image::new(out_w, out_h, out)
}

// ---------------------------------------------------------------------------
// Tests: the original's test/test_math.cpp, ported, plus
// render-level checks. Section numbers match the
// original file's.

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::geometry::Region;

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
    /// centres into decoded planes (opaque, so premul ==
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
        let mut premul = vec![[0.0f64; 4]; (iw * ih) as usize];
        for by in 0..ih {
            for bx in 0..iw {
                premul[(by * iw + bx) as usize] = pic_at(
                    origin.0 as f64 + bx as f64 + 0.5,
                    origin.1 as f64 + by as f64 + 0.5,
                );
            }
        }
        let straight = premul.clone();
        let s = Settings {
            from,
            min_cell: cell,
            depth,
            ..Settings::default()
        };
        build_pyramid(
            &premul,
            &straight,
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
