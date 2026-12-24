//! Sa_stitch: cross-stitch embroidery. A faithful Rust port of
//! the author's own `Sa_stitch` (After Effects C++, `Sabia_effects`
//! pack; core in `Sa_stitchMath.h`, render loop in `Sa_stitch.cpp`).
//!
//! The image is reduced to a grid of stitches; each grid square
//! is drawn as an X of two diagonal threads, coloured by the
//! source sampled at the square's centre. Where no thread
//! covers, the fabric behind shows through.
//!
//! Geometry (cell-local coordinates u,v in [0,1)): the threads
//! lie on the lines u = v and u + v = 1, and the distances used
//! are the PERPENDICULAR distances |u−v|/√2 and |u+v−1|/√2.
//! Using |u−v| directly would make the thread √2 times wider
//! than the Thickness setting; the perpendicular form is what
//! makes the dialled-in coverage the coverage you get.
//!
//! Shading: real floss is round, so brightness across a stroke
//! follows sqrt(1 − t²) for t = distance / half width — bright
//! along the centreline, falling off at the edges — scaled by
//! Relief. The "/" strand is stitched last, so it lies on top
//! wherever both strands are present and gets the Top Strand
//! Lift as extra brightness, which keeps the crossing legible
//! as one thread over another rather than a blob.
//!
//! Compositing (premultiplied, as in the original): thread over
//! fabric. The thread's alpha is the SOURCE alpha at the cell
//! centre scaled by the coverage, so stitching a layer with a
//! hole in it leaves a hole rather than filling it with opaque
//! floss. The fabric has its own opacity, which is what lets
//! the effect be a full replacement (opaque fabric) or an
//! overlay (fabric at 0). Amount < 1 cross-fades toward the
//! untouched original in premultiplied space.
//!
//! Position: the grid is anchored to LAYER coordinates (the
//! original's `ox/oy + 0.5` sample positions), so tiles and
//! partial renders line up — see [`render_region_at`]. The
//! halo is one cell plus a pixel: a pixel's colour comes from
//! its cell's centre, which can be almost a cell away.
//!
//! Precision: the original computes in f32 (`fabsf`, `sqrtf`).
//! This port runs the geometry in f64. The only transcendental
//! is the square root, which is IEEE-exact (correctly rounded
//! on every platform), so — unlike halftone's `acos` — it needs
//! no `ae_detmath` routing for the native preview and the
//! Windows .aex to agree bit for bit. Against the f32 original
//! the difference is last-ulp noise, measured by the reference
//! cross-check in the track README. `Stitch Size` arrives here
//! already scaled by the host downsample factor (the original's
//! PreRender scaling), i.e. in buffer pixels.

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Stitch Size in pixels (the original's SA_STITCH_SIZE_MIN).
pub const MIN_SIZE: f32 = 3.0;
/// Largest Stitch Size (SA_SIZE_MAX; the AE slider stops at 60).
pub const MAX_SIZE: f32 = 1000.0;
/// Smallest Thread Thickness as a fraction of the cell
/// (SA_STITCH_THICK_MIN).
pub const MIN_THICKNESS: f32 = 0.0;
/// Largest Thread Thickness (SA_STITCH_THICK_MAX).
pub const MAX_THICKNESS: f32 = 1.0;

/// Default Fabric Color, straight RGB (the original's
/// PF_ADD_COLOR default 240, 234, 220).
pub const DEFAULT_FABRIC: [f32; 3] = [240.0 / 255.0, 234.0 / 255.0, 220.0 / 255.0];

fn clamp01(v: f64) -> f64 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

/// The original's `sa_clampf` (NaN passes through, as in C).
fn clampf(v: f64, lo: f64, hi: f64) -> f64 {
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

/// The original's `sa_smoothstep`: edges pre-ordered by the
/// caller; a zero-width edge is a hard step (`x < e0 ? 0 : 1`),
/// never a division by zero.
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let d = e1 - e0;
    if d == 0.0 {
        return if x < e0 { 0.0 } else { 1.0 };
    }
    let t = clamp01((x - e0) / d);
    t * t * (3.0 - 2.0 * t)
}

/// One prepared stitch grid (the original's `SaStitch`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stitch {
    /// Stitch pitch in pixels.
    pub size: f64,
    /// 1 / size.
    pub inv_size: f64,
    /// Half thread width, in cell units, perpendicular.
    pub half_w: f64,
    /// Antialias width, in cell units (one pixel).
    pub soft: f64,
    /// How round the thread looks, 0..1.
    pub relief: f64,
    /// Extra brightness on the upper strand, 0..1.
    pub toplift: f64,
}

impl Stitch {
    /// The original's `sa_stitch_init`. A size below the
    /// minimum (or NaN) is floored to it; thickness is clamped
    /// to its fraction range; relief / toplift to 0..1.
    pub fn new(size: f64, thickness: f64, relief: f64, toplift: f64) -> Self {
        let size = if size >= MIN_SIZE as f64 {
            size
        } else {
            MIN_SIZE as f64
        };
        let inv_size = 1.0 / size;
        Self {
            size,
            inv_size,
            half_w: clampf(thickness, MIN_THICKNESS as f64, MAX_THICKNESS as f64) * 0.5,
            // One pixel of antialiasing, expressed in cell units
            // so the edge keeps a constant screen weight however
            // big the stitches are.
            soft: inv_size,
            relief: clamp01(relief),
            toplift: clamp01(toplift),
        }
    }

    /// Thread coverage and shading at cell-local (u, v), both
    /// in [0, 1) (the original's `sa_stitch_thread`):
    /// - `cov`: 0 = bare fabric, 1 = solid thread
    /// - `shade`: brightness multiplier for the thread, 1 along
    ///   a centreline
    /// - `top`: true when the visible strand is the upper
    ///   ("/") one
    pub fn thread(&self, u: f64, v: f64) -> (f64, f64, bool) {
        // The "\" stroke and the "/" stroke, perpendicular distances.
        let d_back = (u - v).abs() * std::f64::consts::FRAC_1_SQRT_2;
        let d_slash = (u + v - 1.0).abs() * std::f64::consts::FRAC_1_SQRT_2;

        let hw = self.half_w;
        let lo = hw - self.soft;

        let c_back = 1.0 - smoothstep(lo, hw, d_back);
        let c_slash = 1.0 - smoothstep(lo, hw, d_slash);
        // Zero thickness is no thread at all (not an AA hairline).
        let cov = if hw <= 0.0 {
            0.0
        } else {
            clamp01(if c_back > c_slash { c_back } else { c_slash })
        };

        // The "/" strand is stitched last, so it is the one on
        // top wherever both strands are present.
        let is_top = d_slash <= d_back;

        let d = if is_top { d_slash } else { d_back };
        let t = if hw > 0.0 { clamp01(d / hw) } else { 0.0 };
        let round = (1.0 - t * t).sqrt(); // 1 at the centre
        let mut sh = lerp(1.0 - self.relief, 1.0, round);
        if is_top {
            sh += self.toplift * round;
        }
        (cov, clamp01(sh), is_top)
    }

    /// Pixel position → the stitch it belongs to: the cell
    /// centre (the sampling point, so one stitch takes one
    /// colour) and the local coordinates inside the cell (the
    /// original's `sa_stitch_cell`).
    pub fn cell(&self, px: f64, py: f64) -> (f64, f64, f64, f64) {
        let fx = (px * self.inv_size).floor();
        let fy = (py * self.inv_size).floor();
        (
            (fx + 0.5) * self.size,
            (fy + 0.5) * self.size,
            px * self.inv_size - fx,
            py * self.inv_size - fy,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Stitch pitch in BUFFER pixels (already downsample-scaled).
    pub size: f32,
    /// Thread thickness as a fraction of the cell.
    pub thickness: f32,
    /// How round the thread looks, 0..1.
    pub relief: f32,
    /// Extra brightness on the upper strand, 0..1.
    pub toplift: f32,
    /// Fabric colour, straight RGB.
    pub fabric: [f32; 3],
    /// Fabric opacity, 0..1.
    pub fabric_opacity: f32,
    /// Amount as a fraction (1 == full effect).
    pub amount: f32,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        Self {
            size: 12.0,
            thickness: 0.38,
            relief: 0.55,
            toplift: 0.12,
            fabric: DEFAULT_FABRIC,
            fabric_opacity: 1.0,
            amount: 1.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to
    /// the defaults.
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
            thickness: keep(self.thickness, MIN_THICKNESS, MAX_THICKNESS, d.thickness),
            relief: keep(self.relief, 0.0, 1.0, d.relief),
            toplift: keep(self.toplift, 0.0, 1.0, d.toplift),
            fabric: [
                finite_or_zero(self.fabric[0]),
                finite_or_zero(self.fabric[1]),
                finite_or_zero(self.fabric[2]),
            ],
            fabric_opacity: keep(self.fabric_opacity, 0.0, 1.0, d.fabric_opacity),
            amount: keep(self.amount, 0.0, 1.0, d.amount),
        }
    }

    /// The prepared grid.
    fn stitch(&self) -> Stitch {
        Stitch::new(
            self.size as f64,
            self.thickness as f64,
            self.relief as f64,
            self.toplift as f64,
        )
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
    st: &Stitch,
    input: &Image,
    bx: usize,
    by: usize,
    origin: (i32, i32),
) -> [f32; 4] {
    let lx = (origin.0 + bx as i32) as f64 + 0.5;
    let ly = (origin.1 + by as i32) as f64 + 0.5;

    let (cx, cy, u, v) = st.cell(lx, ly);
    let (cov, shade, _) = st.thread(u, v);

    // The fabric, premultiplied once (the original stores it so
    // in the context).
    let fa = clamp01(s.fabric_opacity as f64);
    let mut p = [
        s.fabric[0] as f64 * fa,
        s.fabric[1] as f64 * fa,
        s.fabric[2] as f64 * fa,
        fa,
    ];

    if cov > 0.0 {
        // The cell centre's colour, sampled in buffer
        // coordinates: the centre is a layer position, the
        // buffer sits at `origin` within the layer.
        let q = sample_clamp(
            input,
            cx.floor() as i64 - origin.0 as i64,
            cy.floor() as i64 - origin.1 as i64,
        );
        // `q` is straight; the original loads premultiplied.
        let sp = [
            q[0] as f64 * q[3] as f64,
            q[1] as f64 * q[3] as f64,
            q[2] as f64 * q[3] as f64,
            q[3] as f64,
        ];
        // Shade the thread, then composite it over the fabric.
        // Scaling all four channels by the coverage keeps the
        // sample premultiplied; `shade` touches colour only.
        let ta = sp[3] * cov;
        let ia = 1.0 - clamp01(ta);
        for k in 0..3 {
            p[k] = sp[k] * cov * shade + p[k] * ia;
        }
        p[3] = clamp01(ta + p[3] * ia);
    }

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
/// (`input` must extend at least one cell past the region —
/// the AE checkout's margin — for the centre samples near the
/// region edge to see the same pixels as the full render.)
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
    let st = s.stitch();
    let mut out = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = region.y + y0 + dy;
            for (dx, cell) in row.iter_mut().enumerate() {
                let x = region.x + dx;
                *cell = render_pixel(&s, &st, input, x, y, origin);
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

    /// Fraction of a cell covered by thread (the original
    /// test's `coverage`).
    fn coverage(st: &Stitch, n: usize) -> f64 {
        let mut sum = 0.0f64;
        for j in 0..n {
            for i in 0..n {
                let (c, _, _) = st.thread((i as f64 + 0.5) / n as f64, (j as f64 + 0.5) / n as f64);
                sum += c;
            }
        }
        sum / (n * n) as f64
    }

    // The original's test_math.cpp, sections 1-9, ported.

    #[test]
    fn zero_thickness_has_no_thread() {
        let s = Stitch::new(12.0, 0.0, 0.5, 0.1);
        for &(u, v) in &[(0.5, 0.5), (0.0, 0.0), (0.25, 0.75), (0.1, 0.9)] {
            assert_eq!(s.thread(u, v).0, 0.0, "at ({u}, {v})");
        }
    }

    #[test]
    fn init_clamping() {
        let s = Stitch::new(0.0, 0.4, 0.5, 0.1);
        assert!(s.size >= MIN_SIZE as f64, "size floored");
        let s = Stitch::new(12.0, 9.0, 0.5, 0.1);
        assert!(
            near(s.half_w, MAX_THICKNESS as f64 * 0.5, 1e-12),
            "thickness clamped high"
        );
        let s = Stitch::new(12.0, -1.0, 0.5, 0.1);
        assert!(
            near(s.half_w, MIN_THICKNESS as f64 * 0.5, 1e-12),
            "thickness clamped low"
        );
        let s = Stitch::new(12.0, 0.4, 5.0, 5.0);
        assert!(
            s.relief <= 1.0 && s.toplift <= 1.0,
            "relief and lift clamped"
        );
        // NaN size floors to the minimum (the C `!(size >= MIN)` test).
        assert_eq!(Stitch::new(f64::NAN, 0.4, 0.5, 0.1).size, MIN_SIZE as f64);
    }

    #[test]
    fn x_covers_the_diagonals() {
        let s = Stitch::new(16.0, 0.38, 0.5, 0.1);
        let (c, _, _) = s.thread(0.5, 0.5);
        assert!(c > 0.99, "the centre is solid thread");

        for (u, v) in [(0.02, 0.02), (0.98, 0.98), (0.02, 0.98), (0.98, 0.02)] {
            let (c, _, _) = s.thread(u, v);
            assert!(c > 0.9, "the arms reach the corners ({u}, {v})");
        }

        // The middle of each edge is between the arms and must
        // show fabric — the gap that makes the stitch read as
        // an X rather than a filled square.
        for (u, v) in [(0.5, 0.02), (0.5, 0.98), (0.02, 0.5), (0.98, 0.5)] {
            let (c, _, _) = s.thread(u, v);
            assert!(c < 0.01, "the edge midpoints are bare fabric ({u}, {v})");
        }
    }

    #[test]
    fn perpendicular_width_is_the_requested_width() {
        // Measuring |u-v| instead of the perpendicular distance
        // would make the thread sqrt(2) too wide. Walk across
        // the "\" stroke along its perpendicular from (0.25,
        // 0.25) — where the "/" stroke stays a constant 0.354
        // away — and find where it stops covering. Along this
        // walk the perpendicular distance is exactly t.
        let s = Stitch::new(400.0, 0.30, 0.0, 0.0); // huge cell -> tiny soft
        let mut last_covered = 0.0f64;
        for i in 0..=4000 {
            let t = i as f64 / 4000.0 * 0.30;
            let o = t * std::f64::consts::FRAC_1_SQRT_2;
            let (c, _, _) = s.thread(0.25 + o, 0.25 - o);
            if c > 0.5 {
                last_covered = t;
            }
        }
        assert!(
            near(last_covered, 0.15, 0.01),
            "half width {last_covered} == thickness/2"
        );
    }

    #[test]
    fn coverage_is_monotonic_in_thickness() {
        let mut prev = -1.0f64;
        for i in 1..=10 {
            let th = i as f64 / 10.0;
            let s = Stitch::new(64.0, th, 0.5, 0.1);
            let c = coverage(&s, 96);
            assert!(c >= prev - 1e-9, "thicker thread covers more");
            assert!((0.0..=1.0).contains(&c), "coverage in [0,1]");
            prev = c;
        }
        // The thinnest setting must still leave most of the
        // fabric visible.
        let thin = Stitch::new(64.0, MIN_THICKNESS as f64, 0.5, 0.1);
        assert!(
            coverage(&thin, 96) < 0.35,
            "the thinnest thread does not fill the cell"
        );
        // At the default the fabric must still read between the
        // stitches — if the X fills its cell the result is just
        // a mosaic, not embroidery.
        let dflt = Stitch::new(64.0, 0.38, 0.5, 0.1);
        let dc = coverage(&dflt, 96);
        assert!(
            dc > 0.4 && dc < 0.85,
            "the default leaves visible fabric: {dc}"
        );
    }

    #[test]
    fn coverage_is_symmetric() {
        let s = Stitch::new(20.0, 0.4, 0.5, 0.1);
        for j in 0..40 {
            for i in 0..40 {
                let u = (i as f64 + 0.5) / 40.0;
                let v = (j as f64 + 0.5) / 40.0;
                let (a, _, _) = s.thread(u, v);
                // 180 degree rotation about the cell centre.
                let (b, _, _) = s.thread(1.0 - u, 1.0 - v);
                assert!(near(a, b, 1e-12), "coverage is symmetric under a half turn");
                // Mirroring across u = v swaps the two strokes
                // but not the X.
                let (b, _, _) = s.thread(v, u);
                assert!(
                    near(a, b, 1e-12),
                    "coverage is symmetric across the diagonal"
                );
            }
        }
    }

    #[test]
    fn rounded_thread_shading() {
        let s = Stitch::new(200.0, 0.4, 0.6, 0.15);
        // Brightest along a centreline, dimmer towards the
        // thread edge.
        let (_, sh_centre, _) = s.thread(0.30, 0.30); // on "\"
        let (_, sh_edge, _) = s.thread(0.30, 0.30 + 0.19); // near its edge
        assert!(
            sh_centre > sh_edge,
            "centreline is brighter than the thread edge"
        );

        for j in 0..50 {
            for i in 0..50 {
                let (_, sh, _) = s.thread((i as f64 + 0.5) / 50.0, (j as f64 + 0.5) / 50.0);
                assert!((0.0..=1.0).contains(&sh), "shade in [0,1]");
                assert!(sh.is_finite(), "shade is finite");
            }
        }

        // Relief 0 (and no lift) means a flat thread.
        let flat = Stitch::new(200.0, 0.4, 0.0, 0.0);
        let (_, a, _) = flat.thread(0.30, 0.30);
        let (_, b, _) = flat.thread(0.30, 0.30 + 0.19);
        assert!(near(a, 1.0, 1e-12), "no relief -> flat thread");
        assert!(near(b, 1.0, 1e-12), "no relief -> flat thread");
    }

    #[test]
    fn the_upper_strand() {
        let s = Stitch::new(20.0, 0.4, 0.5, 0.15);
        // On the "/" line (u+v == 1) the slash must win.
        let (_, _, top) = s.thread(0.25, 0.75);
        assert!(top, "the / strand is on top along its own line");
        // On the "\" line the backslash is nearer, so it shows.
        let (_, _, top) = s.thread(0.25, 0.25);
        assert!(!top, "the \\ strand shows along its own line");
        // At the exact crossing the tie is broken in favour of
        // the top strand.
        let (_, _, top) = s.thread(0.5, 0.5);
        assert!(top, "the crossing belongs to the upper strand");
    }

    #[test]
    fn cell_mapping() {
        let s = Stitch::new(10.0, 0.4, 0.5, 0.1);
        let (cx, cy, u, v) = s.cell(3.0, 7.0);
        assert!(near(cx, 5.0, 1e-9), "cell centre x");
        assert!(near(cy, 5.0, 1e-9), "cell centre y");
        assert!(near(u, 0.3, 1e-9), "local u");
        assert!(near(v, 0.7, 1e-9), "local v");

        // One sampling point per cell, and local coords always
        // in [0,1) — including for negative positions.
        for k in 0..4000 {
            let px = (rand2(k, 1) - 0.5) * 900.0;
            let py = (rand2(k, 2) - 0.5) * 900.0;
            let (cx, cy, u, v) = s.cell(px, py);
            assert!((0.0..1.0).contains(&u), "u in [0,1)");
            assert!((0.0..1.0).contains(&v), "v in [0,1)");
            let (dx, dy, _, _) = s.cell(cx, cy);
            assert!(near(dx, cx, 1e-3), "cell centre is idempotent");
            assert!(near(dy, cy, 1e-3), "cell centre is idempotent");
        }
    }

    #[test]
    fn thread_is_deterministic() {
        let a = Stitch::new(14.0, 0.42, 0.6, 0.12);
        let b = Stitch::new(14.0, 0.42, 0.6, 0.12);
        for k in 0..2000 {
            let u = rand2(k, 11);
            let v = rand2(k, 12);
            assert_eq!(a.thread(u, v), b.thread(u, v), "bit-identical");
        }
    }

    // Render-level property tests.

    #[test]
    fn defaults_are_the_originals() {
        let d = Settings::default();
        assert_eq!(d.size, 12.0);
        assert_eq!(d.thickness, 0.38);
        assert_eq!(d.relief, 0.55);
        assert_eq!(d.toplift, 0.12);
        assert_eq!(d.fabric, [240.0 / 255.0, 234.0 / 255.0, 220.0 / 255.0]);
        assert_eq!(d.fabric_opacity, 1.0);
        assert_eq!(d.amount, 1.0);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            size: 0.0,
            thickness: 9.0,
            relief: -1.0,
            fabric_opacity: 7.0,
            amount: -2.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.size, MIN_SIZE);
        assert_eq!(s.thickness, MAX_THICKNESS);
        assert_eq!(s.relief, 0.0);
        assert_eq!(s.fabric_opacity, 1.0);
        assert_eq!(s.amount, 0.0);
        let s = Settings {
            size: f32::NAN,
            thickness: f32::INFINITY,
            relief: f32::NAN,
            toplift: f32::NAN,
            fabric: [f32::NAN, 0.0, 0.0],
            fabric_opacity: f32::NAN,
            amount: f32::NAN,
            ..Settings::default()
        }
        .sanitized();
        // Non-finite scalars fall back to the defaults; a NaN
        // colour channel becomes 0 (the repo's finite_or_zero
        // convention), not the default fabric colour.
        assert_eq!(
            s,
            Settings {
                fabric: [0.0, 0.0, 0.0],
                ..Settings::default()
            }
        );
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
        let out = render(
            Settings {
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
                assert!((p[c] - q[c]).abs() <= 1e-6, "{p:?} vs {q:?}");
            }
            assert_eq!(p[3], q[3]);
        }
    }

    #[test]
    fn fabric_shows_through_a_transparent_layer() {
        // A fully transparent source contributes no thread
        // anywhere (its centre samples have alpha 0), so the
        // opaque fabric is the whole picture.
        let img = image(26, 18, |_, _| [0.0, 0.0, 0.0, 0.0]);
        let out = render(Settings::default(), &img);
        let f = DEFAULT_FABRIC;
        assert!(out.pixels.iter().all(|p| *p == [f[0], f[1], f[2], 1.0]));
        // With the fabric at 0 the same layer stays transparent:
        // the overlay use of the effect.
        let out = render(
            Settings {
                fabric_opacity: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(out.pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
    }

    #[test]
    fn cell_centre_pixel_takes_the_sample_unshaded() {
        // Size 11 puts a cell centre exactly on pixel (5, 5)'s
        // centre. There coverage is 1 and the shade clamps to 1
        // (centreline + lift), so the pixel is exactly the
        // sampled colour — the stitch's one true colour.
        let colour = [0.3, 0.55, 0.8, 1.0];
        let img = image(23, 23, |_, _| colour);
        let out = render(
            Settings {
                size: 11.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out.pixels[5 * 23 + 5], colour);
    }

    #[test]
    fn a_hole_in_the_layer_stays_a_hole() {
        // Left half opaque black, right half transparent, fabric
        // at 0: on the right the thread alpha comes from the
        // (transparent) centre samples, so alpha stays 0 even
        // where thread covers; at a left-half cell centre the
        // stitch is solid.
        let img = image(44, 22, |x, _| {
            if x < 22 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 0.0]
            }
        });
        let out = render(
            Settings {
                size: 11.0,
                fabric_opacity: 0.0,
                ..Settings::default()
            },
            &img,
        );
        // Cell centres at x = 5 and x = 38 (layer coords 5.5, 38.5).
        assert_eq!(out.pixels[5 * 44 + 5], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(out.pixels[5 * 44 + 38], [0.0, 0.0, 0.0, 0.0]);
        // No pixel on the transparent half gains alpha from the
        // fabric (it is at 0) — only from samples, all clear.
        assert!(out
            .pixels
            .iter()
            .enumerate()
            .all(|(i, p)| i % 44 < 22 || p[3] == 0.0));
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
                size: 7.0,
                thickness: 0.9,
                fabric_opacity: 0.4,
                amount: 0.7,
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
        // The input extends one cell past the region on every
        // side (the AE checkout margin), so centre samples near
        // the region edge see the same pixels as the full render.
        let img = image(64, 48, |x, y| {
            [
                ((x * 3 + y * 5) % 17) as f32 / 16.0,
                x as f32 / 63.0,
                y as f32 / 47.0,
                ((x + y) % 3) as f32 * 0.5,
            ]
        });
        let s = Settings::default(); // size 12
        let full = render(s, &img);
        let region = |x: usize, y: usize, width: usize, height: usize| Region {
            x,
            y,
            width,
            height,
        };
        for region in [
            region(0, 0, 64, 48),
            region(12, 12, 40, 24),
            region(13, 7, 25, 31),
            region(63, 47, 1, 1),
            region(0, 24, 64, 1),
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
        // layer coordinates, grown by one cell (12) past the
        // output rect on every side, must produce exactly the
        // matching pixels of the full-layer render — the grid
        // is locked to the layer, not to the buffer.
        let big = image(96, 72, |x, y| {
            [
                ((x * 3 + y * 5) % 17) as f32 / 16.0,
                x as f32 / 95.0,
                y as f32 / 71.0,
                1.0,
            ]
        });
        let s = Settings::default(); // size 12, margin 13 in the plug-in
        let full = render(s, &big);
        // The checkout covers layer rect (12, 0, 72, 60); the
        // output rect inside it is (24, 12, 48, 36).
        let checkout = Region {
            x: 12,
            y: 0,
            width: 72,
            height: 60,
        };
        let sub = big.crop(checkout);
        let inner = Region {
            x: 12,
            y: 12,
            width: 48,
            height: 36,
        };
        let out = render_region_at(s, &sub, inner, (12, 0));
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
                size: 200.0,
                thickness: 1.0,
                fabric_opacity: 0.3,
                amount: 0.5,
                ..Settings::default()
            },
        ] {
            let out = render(s, &img);
            assert!(out.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
    }
}
