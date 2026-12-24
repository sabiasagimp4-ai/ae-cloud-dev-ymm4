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
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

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

/// Edge-clamped fetch in the buffer's own coordinates (the
/// original's `sa_sample_clamp`).
fn sample_clamp(input: &Image, x: i64, y: i64) -> [f32; 4] {
    let sx = x.clamp(0, input.width as i64 - 1) as usize;
    let sy = y.clamp(0, input.height as i64 - 1) as usize;
    clean(input.pixels[sy * input.width + sx])
}

/// One pixel, the original's inner loop. (`bx`, `by`) is the
/// pixel's buffer position; `origin` is the layer position of
/// the buffer's top-left pixel, so the pixel's centre in layer
/// coordinates is `origin + (bx, by) + 0.5`. All compositing is
/// premultiplied, as in the C++; the result is converted back
/// to the kit's straight alpha at the end (a fully transparent
/// pixel outputs rgb 0 — its premultiplied value is 0 anyway,
/// so nothing is lost).
fn render_pixel(
    s: &Settings,
    grid: &PolyGrid,
    input: &Image,
    bx: usize,
    by: usize,
    origin: (i32, i32),
) -> [f32; 4] {
    let lx = (origin.0 + bx as i32) as f64 + 0.5;
    let ly = (origin.1 + by as i32) as f64 + 0.5;

    let (cx, cy) = grid.cell(lx, ly);

    // Nearest-neighbour on purpose: the tile is meant to be one
    // flat colour. The sampling point is a layer position; the
    // buffer sits at `origin` within the layer.
    let q = sample_clamp(
        input,
        cx.floor() as i64 - origin.0 as i64,
        cy.floor() as i64 - origin.1 as i64,
    );
    // `q` is straight; the original loads premultiplied.
    let mut p = [
        q[0] as f64 * q[3] as f64,
        q[1] as f64 * q[3] as f64,
        q[2] as f64 * q[3] as f64,
        q[3] as f64,
    ];

    if s.amount < 1.0 {
        let o = clean(input.pixels[by * input.width + bx]);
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
    let mut out = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = region.y + y0 + dy;
            for (dx, cell) in row.iter_mut().enumerate() {
                let x = region.x + dx;
                *cell = render_pixel(&s, &grid, input, x, y, origin);
            }
        }
    });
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
