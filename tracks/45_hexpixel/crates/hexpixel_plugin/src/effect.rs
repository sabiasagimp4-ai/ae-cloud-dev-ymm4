//! Sa_hexpixel: polygonal mosaic. A faithful Rust port of the
//! author's own `Sa_hexpixel` (After Effects C++, `Sabia_effects`
//! pack; core in `Sa_hexpixelMath.h`, render loop in
//! `Sa_hexpixel.cpp`).
//!
//! Every pixel is assigned to a cell of the chosen tiling and
//! takes the source colour sampled at that cell's sampling
//! point, so each tile ends up one flat colour. Only three
//! regular polygons tile the plane, so `Sides` selects between:
//!
//! - 3: triangles — exact tiling on the triangular lattice;
//! - 4: squares — exact tiling;
//! - 6: hexagons — exact tiling on the hexagonal lattice;
//! - anything else: regular N-gons *stamped* on the hexagonal
//!   lattice. The stamps cannot cover the plane; the leftover
//!   gaps are assigned to the nearest hexagon *corner*, which
//!   gives each gap its own small cell and produces the
//!   truncated-tiling look. (Assigning a gap pixel to the
//!   nearest centre instead would be the hexagonal Voronoi
//!   partition — every N would render as plain hexagons.)
//!
//! Cell identity is exact: a gap sits between several hexagons
//! and can be reached from more than one of them, so every cell
//! is identified by INTEGER coordinates on the lattice
//! `ux = size/2`, `uy = size·√3/6`, and the sampling point is
//! only ever materialised as `(cix·ux, ciy·uy)`. Building it by
//! float arithmetic along different routes would disagree in
//! the last bits and visibly split the cell. Both hexagon
//! centres and hexagon corners land exactly on this lattice,
//! and (see the tests) corners never collide with centres.
//!
//! The sample fetch is nearest-neighbour on purpose: the tile
//! is meant to be one flat colour, and a bilinear fetch at the
//! centre would make adjacent tiles bleed into each other.
//! When Amount < 1 the result is cross-faded toward the
//! untouched original in premultiplied space, all four
//! channels, as in the original.
//!
//! Position: the grid is anchored to LAYER coordinates (the
//! original's `ox/oy + 0.5` sample positions), so tiles and
//! partial renders line up — see [`render_region_at`]. The
//! halo is one cell plus a pixel: the colour comes from a
//! sampling point up to about a cell away.
//!
//! Precision: the original computes in f32 (`floorf`, `cosf`).
//! This port runs the geometry in f64 and routes sin/cos
//! through `ae_detmath`, so the native preview and the Windows
//! .aex agree bit for bit. Against the f32 original the
//! difference is confined to razor-edge cell assignments,
//! measured by the reference cross-check in the track README.
//! `Cell Size` arrives here already scaled by the host
//! downsample factor (the original's PreRender scaling), i.e.
//! in buffer pixels.

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::simd::with_avx2;

/// Smallest Cell Size in pixels (the original's SA_SIZE_MIN).
pub const MIN_SIZE: f32 = 1.0;
/// Largest Cell Size (SA_SIZE_MAX; the AE slider stops at 80).
pub const MAX_SIZE: f32 = 1000.0;
/// Smallest Sides (SA_SIDES_MIN).
pub const MIN_SIDES: i32 = 3;
/// Largest Sides (SA_SIDES_MAX).
pub const MAX_SIDES: i32 = 32;

/// The slider's range end for Sides (larger values can be typed in).
pub const SLIDER_MAX_SIDES: i32 = 12;
/// Default Sides (SA_SIDES_DFLT).
pub const DEFAULT_SIDES: i32 = 6;

/// √3 (the original's SA_SQRT3, there a truncated f32).
pub const SQRT3: f64 = 1.7320508075688772;
/// √3/2 (SA_SQRT3_2).
pub const SQRT3_2: f64 = 0.8660254037844386;
/// 1/√3 (SA_INV_SQRT3).
pub const INV_SQRT3: f64 = 0.5773502691896258;
/// √3/6 (SA_SQRT3_6).
pub const SQRT3_6: f64 = 0.28867513459481287;

/// Neighbouring hexagon centres, in integer lattice units (the
/// original's SA_NIX / SA_NIY). A neighbour is one `size` away
/// horizontally — 2 ux — or (size/2, size·√3/2) diagonally,
/// which is (1 ux, 3 uy).
pub const NIX: [i32; 6] = [2, -2, 1, -1, 1, -1];
/// See [`NIX`].
pub const NIY: [i32; 6] = [0, 0, 3, 3, -3, -3];
/// The 6 corners of a hexagon, in integer lattice units (the
/// original's SA_KIX / SA_KIY). A corner is (size/2, size·√3/6)
/// = (1 ux, 1 uy) or (0, 2 uy) away.
pub const KIX: [i32; 6] = [1, 0, -1, -1, 0, 1];
/// See [`KIX`].
pub const KIY: [i32; 6] = [1, 2, 1, -1, -2, -1];

fn clampi(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Which lattice a `Sides` value selects (the original's
/// SA_GRID_* modes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Triangles, exact tiling.
    Tri,
    /// Squares, exact tiling.
    Square,
    /// Hexagons, exact tiling.
    Hex,
    /// Regular N-gons stamped on the hexagonal lattice.
    Ngon,
}

/// One prepared polygonal grid (the original's `SaPolyGrid`).
#[derive(Clone, Debug)]
pub struct PolyGrid {
    /// Lattice spacing in pixels (centre to centre).
    pub size: f64,
    /// 1 / size.
    pub inv_size: f64,
    /// Polygon side count, clamped to 3..=12.
    pub sides: i32,
    /// The lattice this side count selects.
    pub mode: Mode,
    /// N-gon stamp inradius = size/2, so N=6 reproduces the
    /// hexagon of the underlying lattice.
    pub r: f64,
    /// Circumradius², for a cheap early reject.
    pub rcirc2: f64,
    /// N-gon edge normals (only the first `sides` are used).
    pub nx: [f64; MAX_SIDES as usize],
    /// See [`PolyGrid::nx`].
    pub ny: [f64; MAX_SIDES as usize],
    /// Integer lattice unit in x = size/2.
    pub ux: f64,
    /// Integer lattice unit in y = size·√3/6.
    pub uy: f64,
    /// Triangle-mode row height = size·√3/2.
    pub tri_h: f64,
}

impl PolyGrid {
    /// The original's `sa_poly_grid_init`. A size below 1 (or
    /// NaN) is floored to 1; sides clamp to 3..=12.
    pub fn new(size: f64, sides: i32) -> Self {
        let size = if size >= 1.0 { size } else { 1.0 };
        let sides = clampi(sides, MIN_SIDES, MAX_SIDES);
        let mode = match sides {
            3 => Mode::Tri,
            4 => Mode::Square,
            6 => Mode::Hex,
            _ => Mode::Ngon,
        };

        // Inradius stays size/2 for every N so that the N=6
        // stamp is exactly the hexagon of the underlying
        // lattice; changing it would make Sides=6 render
        // differently from the hexagonal mode.
        let r = size * 0.5;

        let step = std::f64::consts::TAU / sides as f64;
        // First normal at pi/2 + pi/N puts a flat edge on top,
        // which is how the hexagonal lattice below is oriented.
        let rot = std::f64::consts::FRAC_PI_2 + std::f64::consts::PI / sides as f64;
        let mut nx = [0.0f64; MAX_SIDES as usize];
        let mut ny = [0.0f64; MAX_SIDES as usize];
        for k in 0..sides as usize {
            let a = rot + step * k as f64;
            let (sn, cs) = ae_detmath::sin_cos(a);
            nx[k] = cs;
            ny[k] = sn;
        }
        let (_, cos_half) = ae_detmath::sin_cos(std::f64::consts::PI / sides as f64);
        let rc = r / cos_half;

        Self {
            size,
            inv_size: 1.0 / size,
            sides,
            mode,
            r,
            rcirc2: rc * rc,
            nx,
            ny,
            ux: size * 0.5,
            uy: size * SQRT3_6,
            tri_h: size * SQRT3_2,
        }
    }

    /// Signed distance to the N-gon stamp: <= r means inside
    /// (the original's `sa_poly_dist`).
    #[inline]
    pub fn poly_dist(&self, dx: f64, dy: f64) -> f64 {
        let mut m = -1e30f64;
        for k in 0..self.sides as usize {
            let d = dx * self.nx[k] + dy * self.ny[k];
            if d > m {
                m = d;
            }
        }
        m
    }

    /// Inside the N-gon stamp (the original's `sa_poly_inside`).
    #[inline]
    pub fn poly_inside(&self, dx: f64, dy: f64) -> bool {
        let q = dx * dx + dy * dy;
        if q > self.rcirc2 {
            return false; // outside the circumcircle
        }
        if q <= self.r * self.r {
            return true; // inside the incircle
        }
        self.poly_dist(dx, dy) <= self.r // only now do the N products
    }

    /// Which hexagon owns this pixel, as INTEGER lattice
    /// indices, never as floats (the original's `sa_hex_cell`).
    /// Two interleaved rectangular lattices; the nearer
    /// candidate wins.
    #[inline]
    pub fn hex_cell(&self, px: f64, py: f64) -> (i32, i32) {
        let ux = px * self.inv_size;
        let uy = py * self.inv_size;

        let qa = (uy * INV_SQRT3).floor();
        let ay = uy - qa * SQRT3 - SQRT3_2;
        let fa = ux.floor();
        let ax = ux - fa - 0.5;

        let uy2 = uy - SQRT3_2;
        let qb = (uy2 * INV_SQRT3).floor();
        let by = uy2 - qb * SQRT3 - SQRT3_2;
        let ux2 = ux - 0.5;
        let fb = ux2.floor();
        let bx = ux2 - fb - 0.5;

        if ax * ax + ay * ay < bx * bx + by * by {
            (2 * fa as i32 + 1, 6 * qa as i32 + 3)
        } else {
            (2 * fb as i32 + 2, 6 * qb as i32 + 6)
        }
    }

    /// Pixel → its cell's sampling point (the original's
    /// `sa_poly_cell`).
    #[inline]
    pub fn cell(&self, px: f64, py: f64) -> (f64, f64) {
        match self.mode {
            Mode::Square => {
                let fx = (px * self.inv_size).floor();
                let fy = (py * self.inv_size).floor();
                ((fx + 0.5) * self.size, (fy + 0.5) * self.size)
            }
            Mode::Tri => {
                // Coordinates in the triangular lattice basis
                // e1=(size,0), e2=(size/2, size·√3/2). Each
                // rhombus splits along f+g=1 into an "up"
                // triangle (centroid at 1/3,1/3) and a "down"
                // one (2/3,2/3).
                let v = py / self.tri_h;
                let u = px * self.inv_size - v * 0.5;
                let i = u.floor();
                let j = v.floor();
                let f = u - i;
                let h = v - j;
                let t = if f + h < 1.0 { 1.0 / 3.0 } else { 2.0 / 3.0 };
                let uc = i + t;
                let vc = j + t;
                (uc * self.size + vc * self.size * 0.5, vc * self.tri_h)
            }
            Mode::Hex => {
                let (cix, ciy) = self.hex_cell(px, py);
                (cix as f64 * self.ux, ciy as f64 * self.uy)
            }
            Mode::Ngon => {
                let (cix, ciy) = self.hex_cell(px, py);
                let hx = cix as f64 * self.ux;
                let hy = ciy as f64 * self.uy;

                if self.poly_inside(px - hx, py - hy) {
                    return (hx, hy);
                }

                // Not in its own stamp. A neighbour's stamp may
                // still reach here — the stamps of adjacent
                // hexagons overlap for N > 6.
                for k in 0..6 {
                    let nx = cix + NIX[k];
                    let ny = ciy + NIY[k];
                    let px2 = px - nx as f64 * self.ux;
                    let py2 = py - ny as f64 * self.uy;
                    if self.poly_inside(px2, py2) {
                        return (nx as f64 * self.ux, ny as f64 * self.uy);
                    }
                }

                // Genuine gap: give it to the nearest hexagon
                // corner, so the gap becomes its own small cell
                // instead of collapsing back into the hexagon it
                // happens to sit next to.
                let mut best = 0usize;
                let mut bestd = 1e30f64;
                for k in 0..6 {
                    let kx = hx + KIX[k] as f64 * self.ux;
                    let ky = hy + KIY[k] as f64 * self.uy;
                    let dx = px - kx;
                    let dy = py - ky;
                    let d = dx * dx + dy * dy;
                    if d < bestd {
                        bestd = d;
                        best = k;
                    }
                }
                (
                    (cix + KIX[best]) as f64 * self.ux,
                    (ciy + KIY[best]) as f64 * self.uy,
                )
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Cell size in BUFFER pixels (already downsample-scaled).
    pub size: f32,
    /// Polygon side count, 3..=12.
    pub sides: i32,
    /// Amount as a fraction (1 == full effect).
    pub amount: f32,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        Self {
            size: 16.0,
            sides: DEFAULT_SIDES,
            amount: 1.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to
    /// the defaults (the grid init floors the size again, as
    /// the original's does).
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
            size: keep(self.size, MIN_SIZE, MAX_SIZE, d.size),
            sides: clampi(self.sides, MIN_SIDES, MAX_SIDES),
            amount: keep(self.amount, 0.0, 1.0, d.amount),
        }
    }

    /// The prepared grid.
    fn grid(&self) -> PolyGrid {
        PolyGrid::new(self.size as f64, self.sides)
    }
}

// ---------------------------------------------------------------------------
// Render

/// Finite values first (NaN is 0); alpha clipped to 0..1,
/// colour kept raw (HDR survives, as in the original).
fn clean(p: [f32; 4]) -> [f32; 4] {
    [
        finite_or_zero(p[0]),
        finite_or_zero(p[1]),
        finite_or_zero(p[2]),
        sanitize(p[3], 0.0, 1.0, 0.0),
    ]
}

/// One pixel, the original's inner loop. (`bx`, `by`) is the
/// pixel's buffer position; `origin` is the layer position of
/// the buffer's top-left pixel, so the pixel's centre in layer
/// coordinates is `origin + (bx, by) + 0.5`. All compositing is
/// premultiplied, as in the C++; the result is converted back
/// to the kit's straight alpha at the end (a fully transparent
/// pixel outputs rgb 0 — its premultiplied value is 0 anyway,
/// so nothing is lost). `fetch` gives the cleaned pixels of a
/// buffer of size `source`.
#[inline(always)]
fn render_pixel(
    s: &Settings,
    grid: &PolyGrid,
    source: (usize, usize),
    bx: usize,
    by: usize,
    origin: (i32, i32),
    fetch: impl Fn(usize, usize) -> [f32; 4],
) -> [f32; 4] {
    let lx = (origin.0 + bx as i32) as f64 + 0.5;
    let ly = (origin.1 + by as i32) as f64 + 0.5;

    let (cx, cy) = grid.cell(lx, ly);

    // Nearest-neighbour on purpose: the tile is meant to be one
    // flat colour. The sampling point is a layer position; the
    // buffer sits at `origin` within the layer; the fetch is
    // edge-clamped (the original's `sa_sample_clamp`).
    let clamp = |v: i64, n: usize| v.clamp(0, n as i64 - 1) as usize;
    let q = fetch(
        clamp(cx.floor() as i64 - origin.0 as i64, source.0),
        clamp(cy.floor() as i64 - origin.1 as i64, source.1),
    );
    // `q` is straight; the original loads premultiplied.
    let mut p = [
        q[0] as f64 * q[3] as f64,
        q[1] as f64 * q[3] as f64,
        q[2] as f64 * q[3] as f64,
        q[3] as f64,
    ];

    if s.amount < 1.0 {
        let o = fetch(bx, by);
        let op = [
            o[0] as f64 * o[3] as f64,
            o[1] as f64 * o[3] as f64,
            o[2] as f64 * o[3] as f64,
            o[3] as f64,
        ];
        for k in 0..4 {
            p[k] = lerp(op[k], p[k], s.amount as f64);
        }
    }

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

/// One of the two rectangular lattices of hexagon centres along one axis:
/// what it says about each column (or row) of a frame. See
/// [`PolyGrid::hex_cell`], which is the pixel-wise form.
struct Lattice {
    /// Squared distance to the nearest centre, in cells.
    near: Vec<f64>,
    /// That centre, in integer lattice units.
    index: Vec<f64>,
    /// Squared distance to it in pixels.
    dist: Vec<f64>,
    /// The source column (or row) under it.
    source: Vec<u32>,
}

impl Lattice {
    /// `cell(position)`: distance to the centre in cells and its index.
    fn new(n: usize, unit: f64, cell: impl Fn(f64) -> (f64, f64)) -> Self {
        let at = |k: usize| k as f64 + 0.5;
        let index = |k: usize| cell(at(k)).1;
        let square = |v: f64| v * v;
        Self {
            near: (0..n).map(|k| square(cell(at(k)).0)).collect(),
            index: (0..n).map(index).collect(),
            dist: (0..n).map(|k| square(at(k) - index(k) * unit)).collect(),
            source: (0..n).map(|k| source(index(k) * unit, n)).collect(),
        }
    }
}

/// The source column (or row) of a sampling point, edge-clamped.
fn source(at: f64, n: usize) -> u32 {
    (at.floor() as i64).clamp(0, n as i64 - 1) as u32
}

/// The grid over a whole frame, by axis.
enum Plan {
    /// Source columns and rows.
    Square(Vec<u32>, Vec<u32>),
    /// x / size per column.
    Tri(Vec<f64>),
    /// Both lattices in x and in y (hexagons and N-gons).
    Hex([Lattice; 2], [Lattice; 2]),
}

impl Plan {
    fn new(g: &PolyGrid, w: usize, h: usize) -> Self {
        let centre = |k: usize| k as f64 + 0.5;
        match g.mode {
            Mode::Square => {
                let line = |n: usize| {
                    (0..n)
                        .map(|k| source(((centre(k) * g.inv_size).floor() + 0.5) * g.size, n))
                        .collect()
                };
                Plan::Square(line(w), line(h))
            }
            Mode::Tri => Plan::Tri((0..w).map(|k| centre(k) * g.inv_size).collect()),
            Mode::Hex | Mode::Ngon => {
                let column = |u: f64, first: f64| {
                    let f = u.floor();
                    (u - f - 0.5, 2.0 * f + first)
                };
                let row = |u: f64, first: f64| {
                    let q = (u * INV_SQRT3).floor();
                    (u - q * SQRT3 - SQRT3_2, 6.0 * q + first)
                };
                let i = g.inv_size;
                Plan::Hex(
                    [
                        Lattice::new(w, g.ux, |p| column(p * i, 1.0)),
                        Lattice::new(w, g.ux, |p| column(p * i - 0.5, 2.0)),
                    ],
                    [
                        Lattice::new(h, g.uy, |p| row(p * i, 3.0)),
                        Lattice::new(h, g.uy, |p| row(p * i - SQRT3_2, 6.0)),
                    ],
                )
            }
        }
    }
}

/// [`render`] from a premultiplied BGRA8 frame straight into another one, the
/// bytes that decoding, rendering and encoding give. (Only for hosts with such
/// frames; the After Effects build has none.)
///
/// At full Amount a pixel is the source pixel it samples: the round trip
/// through straight f32 returns every (colour, alpha) pair unchanged, except
/// that alpha 0 has no colour (see the tests).
#[allow(dead_code)]
pub fn render_bgra8(
    settings: Settings,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    (w, h): (usize, usize),
) {
    let s = settings.sanitized();
    let grid = s.grid();
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    #[cfg(target_arch = "x86_64")]
    if w >= 4 && std::is_x86_feature_detected!("avx2") {
        let plan = Plan::new(&grid, w, h);
        let amount = s.amount as f64;
        par_rows(dst, dst_stride, 32, workers, |y0, rows| {
            // SAFETY: AVX2 is present, the frame is w x h.
            unsafe {
                avx2::rows(
                    &grid, &plan, amount, src, src_stride, y0, rows, dst_stride, w, h,
                )
            }
        });
        return;
    }
    par_rows(dst, dst_stride, 32, workers, |y0, rows| {
        for (y, row) in (y0..h).zip(rows.chunks_mut(dst_stride)) {
            for (x, d) in row[..w * 4].chunks_exact_mut(4).enumerate() {
                let p = render_pixel(&s, &grid, (w, h), x, y, (0, 0), |x, y| {
                    let at = y * src_stride + x * 4;
                    clean(host_pixels::from_bgra8([
                        src[at],
                        src[at + 1],
                        src[at + 2],
                        src[at + 3],
                    ]))
                });
                d.copy_from_slice(&host_pixels::to_bgra8(p));
            }
        }
    });
}

/// Whole rows of BGRA8 pixels, designed in
/// `blood/effects/45_hexpixel/hexpixel.blood`: everything a lattice says about a
/// pixel depends on x alone or on y alone, so a row is a choice between two
/// rows of candidates ("palettes"), one comparison per pixel.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{source, Lattice, Mode, Plan, PolyGrid, KIX, KIY, NIX, NIY};
    use std::arch::x86_64::*;

    /// Candidate pixels of a lattice for the output rows that share a source row.
    struct Palette {
        row: u32,
        px: Vec<u32>,
    }

    impl Palette {
        fn new(w: usize) -> Self {
            Self {
                row: u32::MAX,
                px: vec![0; w],
            }
        }

        #[inline(always)]
        fn load(&mut self, frame: &Frame, row: u32, columns: &[u32]) {
            if self.row != row {
                self.row = row;
                for (p, &x) in self.px.iter_mut().zip(columns) {
                    *p = frame.pixel(x, row);
                }
            }
        }
    }

    struct Frame<'a> {
        src: &'a [u8],
        stride: usize,
        w: usize,
        h: usize,
    }

    impl Frame<'_> {
        /// A source pixel; a transparent one has no colour.
        #[inline(always)]
        fn pixel(&self, x: u32, y: u32) -> u32 {
            debug_assert!((x as usize) < self.w && (y as usize) < self.h);
            let at = y as usize * self.stride + x as usize * 4;
            // SAFETY: every caller clamps x and y to the frame, whose size
            // `rows` checked.
            let p = unsafe { self.src.as_ptr().add(at).cast::<u32>().read_unaligned() };
            let p = u32::from_le(p);
            if p >> 24 == 0 {
                0
            } else {
                p
            }
        }
    }

    /// # Safety
    /// AVX2, and w >= 4.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rows(
        g: &PolyGrid,
        plan: &Plan,
        amount: f64,
        src: &[u8],
        stride: usize,
        y0: usize,
        dst: &mut [u8],
        dst_stride: usize,
        w: usize,
        h: usize,
    ) {
        assert!(src.len() >= stride * (h - 1) + w * 4);
        let frame = Frame { src, stride, w, h };
        let mut pal = [Palette::new(w), Palette::new(w)];
        let mut cells = vec![0u32; w];
        for (y, row) in (y0..h).zip(dst.chunks_mut(dst_stride)) {
            let row = &mut row[..w * 4];
            let own = &src[y * stride..][..w * 4];
            // At Amount 0 only the original is left.
            if amount == 0.0 {
                for (x, d) in row.chunks_exact_mut(4).enumerate() {
                    d.copy_from_slice(&frame.pixel(x as u32, y as u32).to_le_bytes());
                }
                continue;
            }
            match plan {
                Plan::Square(xs, ys) => {
                    pal[0].load(&frame, ys[y], xs);
                    cells.copy_from_slice(&pal[0].px);
                }
                Plan::Tri(xs) => tri(g, &frame, xs, y, &mut cells),
                Plan::Hex(x, l) => {
                    pal[0].load(&frame, l[0].source[y], &x[0].source);
                    pal[1].load(&frame, l[1].source[y], &x[1].source);
                    if g.mode == Mode::Hex {
                        hex(x, l, y, &pal, &mut cells);
                    } else {
                        ngon(g, &frame, x, l, y, &pal, &mut cells);
                    }
                }
            }
            if amount >= 1.0 {
                std::ptr::copy_nonoverlapping(cells.as_ptr().cast(), row.as_mut_ptr(), w * 4);
            } else {
                blend(own, &cells, amount, row);
            }
        }
    }

    #[inline(always)]
    unsafe fn load(t: &[f64], x: usize) -> __m256d {
        debug_assert!(x + 4 <= t.len());
        _mm256_loadu_pd(t.as_ptr().add(x))
    }

    /// Four 64-bit masks as four 32-bit ones.
    #[inline(always)]
    unsafe fn narrow(m: __m256d) -> __m128i {
        let m = _mm256_castpd_ps(m);
        _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(
            _mm256_castps256_ps128(m),
            _mm256_extractf128_ps::<1>(m),
        ))
    }

    /// Whether the centre of the first lattice is nearer (first positions in
    /// `x[0]`, distance of the row in `l[0]`), for four pixels.
    #[inline(always)]
    unsafe fn first(x: &[Lattice; 2], l: [__m256d; 2], at: usize) -> __m256d {
        _mm256_cmp_pd::<_CMP_LT_OQ>(
            _mm256_add_pd(load(&x[0].near, at), l[0]),
            _mm256_add_pd(load(&x[1].near, at), l[1]),
        )
    }

    #[inline(always)]
    unsafe fn choose(pal: &[Palette; 2], first: __m128i, at: usize) -> __m128i {
        let p = |i: usize| _mm_loadu_si128(pal[i].px.as_ptr().add(at).cast());
        _mm_blendv_epi8(p(1), p(0), first)
    }

    #[target_feature(enable = "avx2")]
    unsafe fn hex(
        x: &[Lattice; 2],
        l: &[Lattice; 2],
        y: usize,
        pal: &[Palette; 2],
        out: &mut [u32],
    ) {
        let w = out.len();
        let near = [_mm256_set1_pd(l[0].near[y]), _mm256_set1_pd(l[1].near[y])];
        let mut at = 0;
        while at < w {
            // The last step overlaps the one before.
            at = at.min(w - 4);
            let v = choose(pal, narrow(first(x, near, at)), at);
            _mm_storeu_si128(out.as_mut_ptr().add(at).cast(), v);
            at += 4;
        }
    }

    /// [`PolyGrid::poly_inside`] of four pixels.
    #[inline(always)]
    unsafe fn inside(g: &PolyGrid, dx: __m256d, dy: __m256d) -> __m256d {
        let q = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
        let near = _mm256_cmp_pd::<_CMP_LE_OQ>(q, _mm256_set1_pd(g.r * g.r));
        let far = _mm256_cmp_pd::<_CMP_GT_OQ>(q, _mm256_set1_pd(g.rcirc2));
        if _mm256_movemask_pd(_mm256_or_pd(near, far)) == 15 {
            return _mm256_andnot_pd(far, near);
        }
        let mut m = _mm256_set1_pd(-1e30);
        for (nx, ny) in g.nx.iter().zip(&g.ny).take(g.sides as usize) {
            let d = _mm256_add_pd(
                _mm256_mul_pd(dx, _mm256_set1_pd(*nx)),
                _mm256_mul_pd(dy, _mm256_set1_pd(*ny)),
            );
            m = _mm256_max_pd(d, m);
        }
        let hit = _mm256_cmp_pd::<_CMP_LE_OQ>(m, _mm256_set1_pd(g.r));
        _mm256_andnot_pd(far, _mm256_or_pd(near, hit))
    }

    /// Hexagons first; the pixels outside the circle that every stamp contains
    /// then look at their own stamp, the ones around it and the corners.
    #[target_feature(enable = "avx2")]
    unsafe fn ngon(
        g: &PolyGrid,
        frame: &Frame,
        x: &[Lattice; 2],
        l: &[Lattice; 2],
        y: usize,
        pal: &[Palette; 2],
        out: &mut [u32],
    ) {
        let w = out.len();
        let all = |v: f64| _mm256_set1_pd(v);
        let near = [all(l[0].near[y]), all(l[1].near[y])];
        let dist = [all(l[0].dist[y]), all(l[1].dist[y])];
        let (ux, uy, py) = (all(g.ux), all(g.uy), all(y as f64 + 0.5));
        let r2 = all(g.r * g.r);
        let mut at = 0;
        while at < w {
            at = at.min(w - 4);
            let a = first(x, near, at);
            let either = |p: __m256d, q: __m256d| _mm256_blendv_pd(q, p, a);
            let v = choose(pal, narrow(a), at);
            _mm_storeu_si128(out.as_mut_ptr().add(at).cast(), v);
            let q = either(
                _mm256_add_pd(load(&x[0].dist, at), dist[0]),
                _mm256_add_pd(load(&x[1].dist, at), dist[1]),
            );
            if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(q, r2)) != 15 {
                let ci = either(load(&x[0].index, at), load(&x[1].index, at));
                let cj = either(all(l[0].index[y]), all(l[1].index[y]));
                let px = _mm256_add_pd(all(at as f64), _mm256_setr_pd(0.5, 1.5, 2.5, 3.5));
                let (hx, hy) = (_mm256_mul_pd(ci, ux), _mm256_mul_pd(cj, uy));
                let own = inside(g, _mm256_sub_pd(px, hx), _mm256_sub_pd(py, hy));
                if _mm256_movemask_pd(own) != 15 {
                    let (i, j) = around(g, px, py, ci, cj, own);
                    let (mut sx, mut sy) = ([0.0; 4], [0.0; 4]);
                    _mm256_storeu_pd(sx.as_mut_ptr(), _mm256_mul_pd(i, ux));
                    _mm256_storeu_pd(sy.as_mut_ptr(), _mm256_mul_pd(j, uy));
                    let own = _mm256_movemask_pd(own);
                    for k in 0..4 {
                        if own >> k & 1 == 0 {
                            out[at + k] = frame.pixel(source(sx[k], w), source(sy[k], frame.h));
                        }
                    }
                }
            }
            at += 4;
        }
    }

    /// The cell of pixels outside their own stamp: the first stamp around that
    /// reaches them, else the nearest corner, which makes a gap its own cell.
    #[target_feature(enable = "avx2")]
    unsafe fn around(
        g: &PolyGrid,
        px: __m256d,
        py: __m256d,
        ci: __m256d,
        cj: __m256d,
        mut done: __m256d,
    ) -> (__m256d, __m256d) {
        let all = |v: f64| _mm256_set1_pd(v);
        let (ux, uy) = (all(g.ux), all(g.uy));
        let (mut i, mut j) = (ci, cj);
        for k in 0..6 {
            let ni = _mm256_add_pd(ci, all(NIX[k] as f64));
            let nj = _mm256_add_pd(cj, all(NIY[k] as f64));
            let dx = _mm256_sub_pd(px, _mm256_mul_pd(ni, ux));
            let dy = _mm256_sub_pd(py, _mm256_mul_pd(nj, uy));
            let hit = _mm256_andnot_pd(done, inside(g, dx, dy));
            i = _mm256_blendv_pd(i, ni, hit);
            j = _mm256_blendv_pd(j, nj, hit);
            done = _mm256_or_pd(done, hit);
            if _mm256_movemask_pd(done) == 15 {
                return (i, j);
            }
        }
        let (hx, hy) = (_mm256_mul_pd(ci, ux), _mm256_mul_pd(cj, uy));
        let mut best = all(1e30);
        for k in 0..6 {
            let kx = _mm256_add_pd(hx, all(KIX[k] as f64 * g.ux));
            let ky = _mm256_add_pd(hy, all(KIY[k] as f64 * g.uy));
            let (dx, dy) = (_mm256_sub_pd(px, kx), _mm256_sub_pd(py, ky));
            let d = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
            let less = _mm256_cmp_pd::<_CMP_LT_OQ>(d, best);
            best = _mm256_blendv_pd(best, d, less);
            let less = _mm256_andnot_pd(done, less);
            i = _mm256_blendv_pd(i, _mm256_add_pd(ci, all(KIX[k] as f64)), less);
            j = _mm256_blendv_pd(j, _mm256_add_pd(cj, all(KIY[k] as f64)), less);
        }
        (i, j)
    }

    /// Triangles, see [`PolyGrid::cell`]: the row decides the two source rows,
    /// the column which of them and where.
    #[target_feature(enable = "avx2")]
    unsafe fn tri(g: &PolyGrid, frame: &Frame, xs: &[f64], y: usize, out: &mut [u32]) {
        let w = out.len();
        let all = |v: f64| _mm256_set1_pd(v);
        let v = (y as f64 + 0.5) / g.tri_h;
        let j = v.floor();
        let h = v - j;
        let third = [1.0 / 3.0, 2.0 / 3.0];
        let vc = third.map(|t| j + t);
        let rows = vc.map(|vc| source(vc * g.tri_h, frame.h));
        let shift = vc.map(|vc| all(vc * g.size * 0.5));
        let last = _mm_set1_epi32(w as i32 - 1);
        let mut at = 0;
        while at < w {
            at = at.min(w - 4);
            let u = _mm256_sub_pd(load(xs, at), all(v * 0.5));
            let i = _mm256_floor_pd(u);
            let f = _mm256_sub_pd(u, i);
            let up = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_add_pd(f, all(h)), all(1.0));
            let uc = _mm256_add_pd(i, _mm256_blendv_pd(all(third[1]), all(third[0]), up));
            let shift = _mm256_blendv_pd(shift[1], shift[0], up);
            let cx = _mm256_floor_pd(_mm256_add_pd(_mm256_mul_pd(uc, all(g.size)), shift));
            let cx = _mm_max_epi32(_mm256_cvttpd_epi32(cx), _mm_setzero_si128());
            let cx = _mm_min_epi32(cx, last);
            let mut col = [0u32; 4];
            _mm_storeu_si128(col.as_mut_ptr().cast(), cx);
            let up = _mm256_movemask_pd(up);
            for k in 0..4 {
                let row = rows[(up >> k & 1 == 0) as usize];
                out[at + k] = frame.pixel(col[k], row);
            }
            at += 4;
        }
    }

    /// The Amount blend of a row with the original.
    #[target_feature(enable = "avx2")]
    unsafe fn blend(own: &[u8], cells: &[u32], amount: f64, to: &mut [u8]) {
        let t = _mm256_set1_pd(amount);
        let w = cells.len();
        let mut x = 0;
        while x < w {
            x = x.min(w - 4);
            let o = _mm_loadu_si128(own.as_ptr().add(x * 4).cast());
            let c = _mm_loadu_si128(cells.as_ptr().add(x).cast());
            let opaque = _mm_and_si128(_mm_and_si128(o, c), _mm_set1_epi32(0xff00_0000u32 as i32));
            let opaque = _mm_cmpeq_epi32(opaque, _mm_set1_epi32(0xff00_0000u32 as i32));
            let to = to.as_mut_ptr().add(x * 4);
            if _mm_movemask_epi8(opaque) == 0xffff {
                blend4::<true>(o, c, t, to);
            } else {
                blend4::<false>(o, c, t, to);
            }
            x += 4;
        }
    }

    #[inline(always)]
    unsafe fn blend4<const OPAQUE: bool>(o: __m128i, c: __m128i, t: __m256d, to: *mut u8) {
        let (o, mut p) = (four::<OPAQUE>(o), four::<OPAQUE>(c));
        for k in 0..4 {
            p[k] = mix(o[k], p[k], t);
        }
        store::<OPAQUE>(p, to);
    }

    /// Two pixels (eight bytes) as premultiplied f64, channels in memory order.
    /// `OPAQUE`: alpha is known to be 255.
    #[inline(always)]
    unsafe fn two<const OPAQUE: bool>(bytes: __m128i) -> [__m256d; 2] {
        let c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
        let c = _mm256_div_ps(c, _mm256_set1_ps(255.0));
        if OPAQUE {
            return halves(c);
        }
        let a = _mm256_permute_ps::<0xff>(c);
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
        let straight = _mm256_and_ps(_mm256_div_ps(c, a), some);
        let (s, a) = (
            halves(straight),
            halves(_mm256_blend_ps::<0x88>(a, _mm256_set1_ps(1.0))),
        );
        let c = halves(c);
        std::array::from_fn(|i| _mm256_blend_pd::<8>(_mm256_mul_pd(s[i], a[i]), c[i]))
    }

    #[inline(always)]
    unsafe fn halves(v: __m256) -> [__m256d; 2] {
        [
            _mm256_cvtps_pd(_mm256_castps256_ps128(v)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)),
        ]
    }

    #[inline(always)]
    unsafe fn four<const OPAQUE: bool>(v: __m128i) -> [__m256d; 4] {
        let ([a, b], [c, d]) = (two::<OPAQUE>(v), two::<OPAQUE>(_mm_unpackhi_epi64(v, v)));
        [a, b, c, d]
    }

    /// Back to straight f32, premultiplied again and as 8-bit integers.
    #[inline(always)]
    unsafe fn bytes<const OPAQUE: bool>(a: __m256d, b: __m256d) -> __m256i {
        let one = _mm256_set1_ps(1.0);
        let join = |a: __m256d, b: __m256d| {
            _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(_mm256_cvtpd_ps(a)),
                _mm256_cvtpd_ps(b),
            )
        };
        let v = if OPAQUE {
            join(a, b)
        } else {
            let part = |p: __m256d| {
                let a = _mm256_permute4x64_pd::<0xff>(p);
                let some = _mm256_cmp_pd::<_CMP_GT_OQ>(a, _mm256_setzero_pd());
                _mm256_blend_pd::<8>(_mm256_and_pd(_mm256_div_pd(p, a), some), p)
            };
            let v = join(part(a), part(b));
            _mm256_mul_ps(
                v,
                _mm256_blend_ps::<0x88>(_mm256_permute_ps::<0xff>(v), one),
            )
        };
        let v = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), one);
        let v = _mm256_mul_ps(v, _mm256_set1_ps(255.0));
        _mm256_cvttps_epi32(_mm256_add_ps(v, _mm256_set1_ps(0.5)))
    }

    #[inline(always)]
    unsafe fn store<const OPAQUE: bool>(p: [__m256d; 4], at: *mut u8) {
        let v = _mm256_packs_epi32(bytes::<OPAQUE>(p[0], p[1]), bytes::<OPAQUE>(p[2], p[3]));
        let v = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        // Pixels 0 2 1 3 to their order.
        _mm_storeu_si128(at.cast(), _mm_shuffle_epi32::<0b11_01_10_00>(v));
    }

    #[inline(always)]
    unsafe fn mix(a: __m256d, b: __m256d, t: __m256d) -> __m256d {
        _mm256_add_pd(a, _mm256_mul_pd(_mm256_sub_pd(b, a), t))
    }
}

/// The settings applied to `input` (whole frame), the grid
/// anchored at the layer origin.
pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width * input.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, workers)
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    render_inner(
        settings,
        input,
        Region::full(input.width, input.height),
        (0, 0),
        workers,
    )
}

/// `region` of the result, the grid anchored at the layer
/// origin: rendering the region's pixels with their absolute
/// positions equals the same pixels of [`render`], bit for bit.
/// (`input` must extend at least one cell plus a pixel past the
/// region — the AE checkout's margin — for the centre samples
/// near the region edge to see the same pixels as the full
/// render.)
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render_region_at(settings, input, region, (0, 0))
}

/// `region` of the result when `input`'s top-left pixel sits at
/// `origin` in layer coordinates (a partial checkout): the grid
/// stays locked to the layer, not to the buffer.
pub fn render_region_at(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
) -> Image {
    let workers = workers_for(
        region.width * region.height,
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_inner(settings, input, region, origin, workers)
}

fn render_inner(
    settings: Settings,
    input: &Image,
    region: Region,
    origin: (i32, i32),
    workers: usize,
) -> Image {
    let s = settings.sanitized();
    let (w, h) = (region.width, region.height);
    if w == 0 || h == 0 || input.width == 0 || input.height == 0 {
        return Image::new(w, h, vec![[0.0; 4]; w * h]);
    }
    let grid = s.grid();
    // SAFETY: every pixel of every row is written.
    let out = unsafe {
        new_rows(w * h, w, 32, workers, |y0, rows| {
            with_avx2(|| {
                for (dy, row) in rows.chunks_exact_mut(w).enumerate() {
                    let y = region.y + y0 + dy;
                    for (dx, cell) in row.iter_mut().enumerate() {
                        let size = (input.width, input.height);
                        *cell = render_pixel(&s, &grid, size, region.x + dx, y, origin, |x, y| {
                            clean(input.pixels[y * input.width + x])
                        });
                    }
                }
            })
        })
    };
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

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// Deterministic pseudo-random in [0, 1) (stands in for the
    /// original test's `sa_rand2`).
    fn rand2(i: usize, seed: u64) -> f64 {
        let mut z = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Non-negative integer modulo (the original test's
    /// `sa_modi`).
    fn modi(a: i32, m: i32) -> i32 {
        let r = a % m;
        if r < 0 {
            r + m
        } else {
            r
        }
    }

    /// Is this integer lattice index a hexagon CENTRE? Centres
    /// are (odd, 3 mod 6) or (even, 0 mod 6) — see the original
    /// test's section 3.
    fn is_centre(cix: i32, ciy: i32) -> bool {
        ((cix & 1) != 0 && modi(ciy, 6) == 3) || ((cix & 1) == 0 && modi(ciy, 6) == 0)
    }

    const SIZES: [f64; 5] = [2.0, 7.5, 16.0, 20.0, 63.3];

    // The original's test_math.cpp, sections 1-9, ported.

    /// What lets a tile be copied in 8 bits.
    #[test]
    fn eight_bit_pixels_survive_the_round_trip() {
        for a in 0..=255u8 {
            for c in 0..=255u8 {
                let px = [c, 255 - c, c / 2, a];
                let p = clean(host_pixels::from_bgra8(px));
                let back = std::array::from_fn(|k| {
                    if k == 3 || p[3] == 0.0 {
                        p[k] * p[3].ceil()
                    } else {
                        (p[k] as f64 * p[3] as f64 / p[3] as f64) as f32
                    }
                });
                let want = if a == 0 { [0; 4] } else { px };
                assert_eq!(host_pixels::to_bgra8(back), want);
            }
        }
    }

    /// The 8-bit path writes what decoding, rendering and encoding write, for
    /// opaque, transparent and not premultiplied pixels.
    #[test]
    fn bgra8_frames_equal_the_float_path() {
        for (w, h) in [(1, 1), (3, 9), (7, 5), (97, 61), (160, 90)] {
            for opaque in [true, false] {
                let stride = w * 4 + 12;
                let src: Vec<u8> = (0..stride * h)
                    .map(|i| match (i % stride % 4, opaque) {
                        (3, true) => 255,
                        (3, false) if i % 7 < 2 => 0,
                        _ => (i as u32).wrapping_mul(0x9E37_79B1).to_be_bytes()[0],
                    })
                    .collect();
                for sides in 3..=32 {
                    for (size, amount) in [(16.0, 1.0), (1.0, 1.0), (7.3, 0.4), (41.7, 0.0)] {
                        let s = Settings {
                            size,
                            sides,
                            amount,
                        };
                        let img = host_pixels::decode_bgra8(&src, stride, w, h);
                        let mut want = vec![7u8; src.len()];
                        host_pixels::encode_bgra8(&render(s, &img), &mut want, stride);
                        let mut got = vec![7u8; src.len()];
                        render_bgra8(s, &src, stride, &mut got, stride, (w, h));
                        assert_eq!(got, want, "{w}x{h} opaque {opaque} {s:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn init_clamping() {
        let g = PolyGrid::new(10.0, 99);
        assert_eq!(g.sides, MAX_SIDES, "sides clamped to max");
        let g = PolyGrid::new(10.0, -4);
        assert_eq!(g.sides, MIN_SIDES, "sides clamped to min");
        let g = PolyGrid::new(0.0, 6);
        assert!(g.size >= 1.0, "size floored to 1");
        let g = PolyGrid::new(f64::NAN, 6);
        assert!(g.size >= 1.0, "NaN size floored to 1");
        assert_eq!(PolyGrid::new(3.0, 3).mode, Mode::Tri, "3 -> triangles");
        assert_eq!(PolyGrid::new(3.0, 4).mode, Mode::Square, "4 -> squares");
        assert_eq!(PolyGrid::new(3.0, 6).mode, Mode::Hex, "6 -> hexagons");
        assert_eq!(PolyGrid::new(3.0, 5).mode, Mode::Ngon, "5 -> stamped N-gon");
        assert_eq!(
            PolyGrid::new(3.0, 12).mode,
            Mode::Ngon,
            "12 -> stamped N-gon"
        );
    }

    #[test]
    fn square_mode_snaps_to_cell_centres() {
        let g = PolyGrid::new(10.0, 4);
        let (cx, cy) = g.cell(3.0, 7.0);
        assert!(near(cx, 5.0, 1e-9) && near(cy, 5.0, 1e-9), "(3,7) -> (5,5)");
        let (cx, cy) = g.cell(19.9, 0.1);
        assert!(
            near(cx, 15.0, 1e-9) && near(cy, 5.0, 1e-9),
            "(19.9,0.1) -> (15,5)"
        );
        // Negative coordinates floor too (no double-width cell
        // straddling the origin).
        let (cx, cy) = g.cell(-3.0, -7.0);
        assert!(
            near(cx, -5.0, 1e-9) && near(cy, -5.0, 1e-9),
            "(-3,-7) -> (-5,-5)"
        );
    }

    #[test]
    fn hex_centre_maps_to_itself() {
        let g = PolyGrid::new(16.0, 6);
        // Centre (1, 3) in lattice units.
        let (cx, cy) = (1.0 * g.ux, 3.0 * g.uy);
        let (sx, sy) = g.cell(cx, cy);
        assert!(near(sx, cx, 1e-9) && near(sy, cy, 1e-9));
        assert_eq!(g.hex_cell(cx, cy), (1, 3));
        // Centre (2, 6).
        let (cx, cy) = (2.0 * g.ux, 6.0 * g.uy);
        assert_eq!(g.hex_cell(cx, cy), (2, 6));
    }

    #[test]
    fn corner_lattice_never_collides_with_centre_lattice() {
        // If a gap cell's corner index matched a centre index,
        // the gap would merge back into a hexagon and the
        // N-gon look would be lost.
        for f in -4..=4 {
            for q in -4..=4 {
                let centres = [(2 * f + 1, 6 * q + 3), (2 * f + 2, 6 * q + 6)];
                for c in centres {
                    for k in 0..6 {
                        let kx = c.0 + KIX[k];
                        let ky = c.1 + KIY[k];
                        assert!(!is_centre(kx, ky), "a corner is not a centre");
                    }
                }
            }
        }
    }

    #[test]
    fn neighbour_offsets_land_on_the_centre_lattice() {
        for k in 0..6 {
            let kx = 1 + NIX[k]; // from centre (1,3)
            let ky = 3 + NIY[k];
            assert!(is_centre(kx, ky), "neighbour is a centre");
        }
        // ...and they are all exactly `size` away in real units.
        let g = PolyGrid::new(16.0, 6);
        for k in 0..6 {
            let dx = NIX[k] as f64 * g.ux;
            let dy = NIY[k] as f64 * g.uy;
            assert!(
                near((dx * dx + dy * dy).sqrt(), g.size, 1e-9),
                "neighbour distance == size"
            );
        }
        // Corners sit at the circumradius, size/√3.
        for k in 0..6 {
            let dx = KIX[k] as f64 * g.ux;
            let dy = KIY[k] as f64 * g.uy;
            assert!(
                near((dx * dx + dy * dy).sqrt(), g.size * INV_SQRT3, 1e-9),
                "corner distance == circumradius"
            );
        }
    }

    #[test]
    fn idempotence() {
        for sides in MIN_SIDES..=MAX_SIDES {
            let mut total = 0usize;
            let mut bad = 0usize;
            for &size in &SIZES {
                let g = PolyGrid::new(size, sides);
                for i in 0..2400 {
                    let px = (rand2(i, sides as u64) - 0.5) * 1200.0;
                    let py = (rand2(i, sides as u64 + 91) - 0.5) * 1200.0;
                    let (cx, cy) = g.cell(px, py);
                    let (dx, dy) = g.cell(cx, cy);
                    total += 1;
                    if (dx - cx).abs() > 1e-3 || (dy - cy).abs() > 1e-3 {
                        bad += 1;
                    }
                }
            }
            if sides == 3 || sides == 4 || sides == 6 {
                // Exact tilings: a cell's own point must map to itself.
                assert_eq!(bad, 0, "sides={sides}: exact tiling is idempotent");
            } else {
                // Stamped N-gons: a gap cell sits on a hexagon
                // corner, and for small N that corner can fall
                // inside a neighbouring stamp, so a few points
                // legitimately move once. Bounded, not zero.
                assert!(
                    bad * 100 <= total * 5,
                    "sides={sides}: {bad}/{total} relocate (over 5%)"
                );
            }
        }
    }

    #[test]
    fn one_sampling_point_per_cell() {
        // Bucket the produced points by a coarse hash of their
        // position; any bucket holding two *distinct* points
        // means a cell split in two.
        for sides in MIN_SIDES..=MAX_SIDES {
            let g = PolyGrid::new(17.0, sides);
            const NB: usize = 8192;
            let mut bx = [0.0f64; NB];
            let mut by = [0.0f64; NB];
            let mut used = [false; NB];
            let mut split = 0usize;
            for y in 0..200 {
                for x in 0..200 {
                    let (cx, cy) = g.cell(x as f64 + 0.5, y as f64 + 0.5);
                    let kx = (cx * 8.0).round() as i64;
                    let ky = (cy * 8.0).round() as i64;
                    let b = ((kx * 92821 + ky * 68917).rem_euclid(NB as i64)) as usize;
                    if !used[b] {
                        used[b] = true;
                        bx[b] = cx;
                        by[b] = cy;
                    } else if (bx[b] * 8.0).round() as i64 == kx
                        && (by[b] * 8.0).round() as i64 == ky
                    {
                        if bx[b] != cx || by[b] != cy {
                            split += 1;
                        }
                    }
                }
            }
            assert_eq!(
                split, 0,
                "sides={sides}: a cell produced two sampling points"
            );
        }
    }

    #[test]
    fn sampling_point_stays_near_the_pixel() {
        for sides in MIN_SIDES..=MAX_SIDES {
            for &size in &SIZES {
                let g = PolyGrid::new(size, sides);
                let mut worst = 0.0f64;
                for i in 0..1500 {
                    let px = (rand2(i, (sides * 7) as u64) - 0.5) * 900.0;
                    let py = (rand2(i, (sides * 7 + 13) as u64) - 0.5) * 900.0;
                    let (cx, cy) = g.cell(px, py);
                    assert!(cx.is_finite() && cy.is_finite(), "finite");
                    let d = ((cx - px) * (cx - px) + (cy - py) * (cy - py)).sqrt();
                    if d > worst {
                        worst = d;
                    }
                }
                assert!(
                    worst <= 1.5 * size,
                    "sides={sides} size={size}: displacement {worst}"
                );
            }
        }
    }

    #[test]
    fn scan_runs_are_wide() {
        for sides in MIN_SIDES..=MAX_SIDES {
            let g = PolyGrid::new(20.0, sides);
            let mut runs = 0usize;
            let (mut px, mut py) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for x in 0..400 {
                let (cx, cy) = g.cell(x as f64 + 0.5, 100.5);
                if cx != px || cy != py {
                    runs += 1;
                    px = cx;
                    py = cy;
                }
            }
            // 400 px at size 20 is ~20 cells across; allow
            // generous slack for the gap cells of the stamped
            // modes, but nothing like 400.
            assert!(runs < 120, "sides={sides}: {runs} runs over 400 px");
        }
    }

    #[test]
    fn grid_is_deterministic() {
        for sides in MIN_SIDES..=MAX_SIDES {
            let a = PolyGrid::new(13.0, sides);
            let b = PolyGrid::new(13.0, sides);
            for i in 0..500 {
                let px = (rand2(i, 3) - 0.5) * 700.0;
                let py = (rand2(i, 5) - 0.5) * 700.0;
                assert_eq!(
                    a.cell(px, py),
                    b.cell(px, py),
                    "bit-identical across instances"
                );
            }
        }
    }

    #[test]
    fn ngon_gaps_get_their_own_corner_cells() {
        // The headline N-gon property: at Sides=5 some pixels
        // must sample from hexagon CORNERS (the gap cells), not
        // only from centres — otherwise the gaps collapsed into
        // the hexagonal Voronoi partition and the pentagons
        // would render as plain hexagons.
        let g = PolyGrid::new(17.0, 5);
        let (mut centres, mut corners) = (0usize, 0usize);
        for y in 0..200 {
            for x in 0..200 {
                let (cx, cy) = g.cell(x as f64 + 0.5, y as f64 + 0.5);
                let cix = (cx / g.ux).round() as i32;
                let ciy = (cy / g.uy).round() as i32;
                if is_centre(cix, ciy) {
                    centres += 1;
                } else {
                    corners += 1;
                }
            }
        }
        assert!(centres > 0, "stamp interiors sample their centres");
        assert!(corners > 0, "gap pixels sample corners ({corners})");
        // At Sides=6 every sample point is a centre.
        let g = PolyGrid::new(17.0, 6);
        for y in 0..50 {
            for x in 0..50 {
                let (cx, cy) = g.cell(x as f64 + 0.5, y as f64 + 0.5);
                let cix = (cx / g.ux).round() as i32;
                let ciy = (cy / g.uy).round() as i32;
                assert!(is_centre(cix, ciy), "hex mode samples centres only");
            }
        }
    }

    #[test]
    fn ngon_stamp_with_six_sides_matches_hex_mode() {
        // The N=6 stamp on the hexagonal lattice is exactly the
        // hexagon, so a grid built for the stamp path at 6
        // sides (forced here by calling the stamp logic through
        // a 12-sided grid's geometry is not possible — instead
        // assert the invariant the init relies on): the stamp
        // inradius equals size/2 and the hexagon's own points
        // are inside their stamps.
        let g = PolyGrid::new(16.0, 6);
        assert_eq!(g.r, g.size * 0.5);
        assert!(g.poly_inside(0.0, 0.0));
        // The hexagon's vertices are at the circumradius.
        assert!(near(g.rcirc2.sqrt(), g.size * INV_SQRT3, 1e-9));
    }

    // Render-level property tests.

    #[test]
    fn defaults_are_the_originals() {
        let d = Settings::default();
        assert_eq!(d.size, 16.0);
        assert_eq!(d.sides, 6);
        assert_eq!(d.amount, 1.0);
        assert_eq!(MIN_SIZE, 1.0);
        assert_eq!(MAX_SIZE, 1000.0);
        assert_eq!(MIN_SIDES, 3);
        assert_eq!(MAX_SIDES, 32);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            size: 0.0,
            sides: 99,
            amount: 7.0,
        }
        .sanitized();
        assert_eq!(s.size, MIN_SIZE);
        assert_eq!(s.sides, MAX_SIDES);
        assert_eq!(s.amount, 1.0);
        let s = Settings {
            size: f32::NAN,
            sides: -2,
            amount: f32::NAN,
        }
        .sanitized();
        assert_eq!(s.size, 16.0);
        assert_eq!(s.sides, MIN_SIDES);
        assert_eq!(s.amount, 1.0);
    }

    #[test]
    fn amount_zero_is_the_identity() {
        let img = image(31, 21, |x, y| {
            [
                ((x * 7 + y * 3) % 13) as f32 / 12.0,
                x as f32 / 30.0,
                y as f32 / 20.0,
                ((x + y) % 4) as f32 * 0.25 + 0.25,
            ]
        });
        for sides in [3, 5, 6] {
            let out = render(
                Settings {
                    sides,
                    amount: 0.0,
                    ..Settings::default()
                },
                &img,
            );
            // Amount cross-fades in premultiplied space, so the
            // identity is exact up to the float dust of the
            // premultiply round trip (the C++ has the same).
            for (p, q) in out.pixels.iter().zip(&img.pixels) {
                for c in 0..3 {
                    assert!((p[c] - q[c]).abs() <= 1e-6, "sides={sides}: {p:?} vs {q:?}");
                }
                assert_eq!(p[3], q[3]);
            }
        }
    }

    #[test]
    fn flat_colour_stays_flat() {
        let img = image(24, 18, |_, _| [0.3, 0.6, 0.9, 1.0]);
        for sides in MIN_SIDES..=MAX_SIDES {
            let out = render(
                Settings {
                    sides,
                    ..Settings::default()
                },
                &img,
            );
            assert!(
                out.pixels.iter().all(|p| *p == [0.3, 0.6, 0.9, 1.0]),
                "sides={sides}"
            );
        }
    }

    #[test]
    fn every_output_colour_is_an_input_colour() {
        // THE mosaic property at Amount=1: each output pixel is
        // a verbatim copy of the input pixel at its cell's
        // sampling point — no blending, no invented colours.
        let img = image(47, 35, |x, y| {
            [
                ((x * 13 + y * 7) % 23) as f32 / 22.0,
                ((x * 5 + y * 11) % 19) as f32 / 18.0,
                ((x + y * 3) % 17) as f32 / 16.0,
                1.0,
            ]
        });
        for sides in MIN_SIDES..=MAX_SIDES {
            let out = render(
                Settings {
                    sides,
                    size: 9.0,
                    ..Settings::default()
                },
                &img,
            );
            for p in &out.pixels {
                assert!(
                    img.pixels.iter().any(|q| q == p),
                    "sides={sides}: {p:?} is not an input colour"
                );
            }
        }
    }

    #[test]
    fn alpha_comes_from_the_sample_not_the_pixel() {
        // The output alpha is the SAMPLED pixel's alpha: a
        // transparent pixel inside an opaque cell comes out
        // opaque, and vice versa. (Amount=1, opaque colours so
        // the premultiply round trip is exact.)
        let img = image(32, 32, |x, _| {
            // Left half transparent, right half opaque; the
            // cell size 16 puts centres at x = 8 and x = 24.
            let a = if x < 16 { 0.0 } else { 1.0 };
            [0.25, 0.5, 0.75, a]
        });
        let out = render(
            Settings {
                sides: 4,
                size: 16.0,
                ..Settings::default()
            },
            &img,
        );
        for (i, p) in out.pixels.iter().enumerate() {
            let x = i % 32;
            if x < 16 {
                assert_eq!(p[3], 0.0, "x={x}");
                assert_eq!(&p[..3], &[0.0, 0.0, 0.0], "x={x}: transparent reads rgb 0");
            } else {
                assert_eq!(*p, [0.25, 0.5, 0.75, 1.0], "x={x}");
            }
        }
    }

    #[test]
    fn sides_change_the_picture() {
        let img = image(64, 64, |x, y| [x as f32 / 63.0, y as f32 / 63.0, 0.5, 1.0]);
        let hex = render(Settings::default(), &img);
        for sides in [3, 4, 5, 7, 12] {
            let out = render(
                Settings {
                    sides,
                    ..Settings::default()
                },
                &img,
            );
            assert_ne!(out, hex, "sides={sides} must differ from hexagons");
        }
    }

    #[test]
    fn worker_count_does_not_change_the_result() {
        let img = image(48, 32, |x, y| {
            [
                ((x * 5 + y * 7) % 11) as f32 / 10.0,
                ((x * 3 + y) % 7) as f32 / 6.0,
                0.42,
                ((x + y) % 4) as f32 * 0.25 + 0.25,
            ]
        });
        for s in [
            Settings::default(),
            Settings {
                sides: 5,
                size: 7.5,
                amount: 0.6,
                ..Settings::default()
            },
        ] {
            let one = render_with_workers(s, &img, 1);
            for workers in [2, 3, 8] {
                assert_eq!(render_with_workers(s, &img, workers), one, "{workers}");
            }
        }
    }

    #[test]
    fn region_render_equals_crop_of_full() {
        let img = image(40, 30, |x, y| {
            [
                x as f32 / 39.0,
                y as f32 / 29.0,
                ((x * y) % 7) as f32 / 6.0,
                1.0,
            ]
        });
        let s = Settings {
            sides: 5,
            size: 7.0,
            ..Settings::default()
        };
        let full = render(s, &img);
        let region = |x: usize, y: usize, width: usize, height: usize| Region {
            x,
            y,
            width,
            height,
        };
        for region in [
            region(0, 0, 40, 30),
            region(5, 4, 20, 12),
            region(39, 29, 1, 1),
            region(0, 15, 40, 1),
            region(13, 0, 1, 30),
        ] {
            assert_eq!(
                render_region(s, &img, region),
                full.crop(region),
                "{region:?}"
            );
        }
    }

    #[test]
    fn region_at_a_layer_origin_matches_the_full_render() {
        // A partial checkout whose buffer starts at (24, 12) in
        // layer coordinates, grown by one cell plus a pixel
        // past the output rect on every side, must produce
        // exactly the matching pixels of the full-layer render
        // — the grid is locked to the layer, not the buffer.
        let big = image(96, 72, |x, y| {
            [
                ((x * 3 + y * 5) % 17) as f32 / 16.0,
                x as f32 / 95.0,
                y as f32 / 71.0,
                1.0,
            ]
        });
        let s = Settings::default(); // size 16, margin 17 in the plug-in
        let full = render(s, &big);
        // The checkout covers layer rect (7, 0, 82, 66); the
        // output rect inside it is (24, 12, 48, 36) in layer
        // coordinates = (17, 12, 48, 36) in buffer coordinates.
        let checkout = Region {
            x: 7,
            y: 0,
            width: 82,
            height: 66,
        };
        let sub = big.crop(checkout);
        let inner = Region {
            x: 17,
            y: 12,
            width: 48,
            height: 36,
        };
        let out = render_region_at(s, &sub, inner, (7, 0));
        let want = Region {
            x: 24,
            y: 12,
            width: 48,
            height: 36,
        };
        assert_eq!(out, full.crop(want));
    }

    #[test]
    fn hdr_and_nan_inputs_stay_finite() {
        let img = image(16, 16, |x, y| {
            if (x + y) % 3 == 0 {
                [f32::NAN, f32::INFINITY, -2.0, f32::NAN]
            } else {
                [4.0, 0.5, -1.0, 0.75]
            }
        });
        for s in [
            Settings::default(),
            Settings {
                sides: 7,
                size: 400.0,
                amount: 0.5,
                ..Settings::default()
            },
            Settings {
                sides: 3,
                size: 1.0,
                ..Settings::default()
            },
        ] {
            let out = render(s, &img);
            assert!(out.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
    }
}
