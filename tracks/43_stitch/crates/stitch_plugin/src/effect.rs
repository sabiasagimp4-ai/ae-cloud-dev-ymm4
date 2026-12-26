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
use ae_plugin_kit::host_pixels::{from_bgra8, to_bgra8};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
#[cfg(target_arch = "x86_64")]
use ae_plugin_kit::parallel::for_each_row_range;
use ae_plugin_kit::parallel::{par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};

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

/// The pixels of the input, which is an [`Image`] or a BGRA8 frame.
struct Source<G> {
    width: usize,
    height: usize,
    /// Layer position of the top-left pixel.
    origin: (i32, i32),
    /// The pixel at (x, y), straight.
    get: G,
}

impl<G: Fn(usize, usize) -> [f32; 4]> Source<G> {
    /// Edge-clamped position in the buffer (the original's
    /// `sa_sample_clamp`) of a layer position.
    fn column(&self, cx: f64) -> usize {
        (cx.floor() as i64 - self.origin.0 as i64).clamp(0, self.width as i64 - 1) as usize
    }

    fn line(&self, cy: f64) -> usize {
        (cy.floor() as i64 - self.origin.1 as i64).clamp(0, self.height as i64 - 1) as usize
    }

    /// Layer coordinates of a pixel's centre.
    fn layer_x(&self, bx: usize) -> f64 {
        (self.origin.0 + bx as i32) as f64 + 0.5
    }

    fn layer_y(&self, by: usize) -> f64 {
        (self.origin.1 + by as i32) as f64 + 0.5
    }
}

/// One pixel, the original's inner loop. (`bx`, `by`) is the
/// pixel's buffer position. All compositing is
/// premultiplied, as in the C++; the result is converted back
/// to the kit's straight alpha at the end (a fully transparent
/// pixel outputs rgb 0 — its premultiplied value is 0 anyway,
/// so nothing is lost).
fn render_pixel<G: Fn(usize, usize) -> [f32; 4]>(
    s: &Settings,
    st: &Stitch,
    input: &Source<G>,
    bx: usize,
    by: usize,
) -> [f32; 4] {
    let (cx, cy, u, v) = st.cell(input.layer_x(bx), input.layer_y(by));
    let (cov, shade, _) = st.thread(u, v);
    let mut q = [0.0; 4];
    if cov > 0.0 {
        // The cell centre's colour, sampled in buffer
        // coordinates: the centre is a layer position, the
        // buffer sits at `origin` within the layer.
        q = clean((input.get)(input.column(cx), input.line(cy)));
    }
    let mut o = [0.0; 4];
    if s.amount < 1.0 {
        o = clean((input.get)(bx, by));
    }
    composite(s, (cov, shade), q, o)
}

/// A thread of colour `q` with its coverage and shade over the fabric, faded
/// to the own pixel `o`.
fn composite(s: &Settings, (cov, shade): (f64, f64), q: [f32; 4], o: [f32; 4]) -> [f32; 4] {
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
    let (w, h) = (region.width, region.height);
    if w == 0 || h == 0 || input.width == 0 || input.height == 0 {
        return Image::new(w, h, vec![[0.0; 4]; w * h]);
    }
    let s = settings.sanitized();
    let source = Source {
        width: input.width,
        height: input.height,
        origin,
        get: |x, y| input.pixels[y * input.width + x],
    };
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let mut out: Vec<[f32; 4]> = Vec::with_capacity(w * h);
        let rows = Rows::new(out.as_mut_ptr(), w);
        weave(&s, &source, region, workers, |y, row| {
            let own = &input.pixels[(region.y + y) * input.width + region.x..][..w];
            // SAFETY: AVX2 is present. `out` has room for `h` rows, and
            // `weave` hands out each `y < h` once.
            unsafe { avx2::row(&s, row, own, rows.get(y, w)) }
        });
        // SAFETY: every row was written.
        unsafe { out.set_len(w * h) };
        return Image::new(w, h, out);
    }
    let st = s.stitch();
    let mut out = vec![[0.0f32; 4]; w * h];
    par_rows(&mut out, w, 16, workers, |y0, rows| {
        for (i, d) in rows.iter_mut().enumerate() {
            *d = render_pixel(&s, &st, &source, region.x + i % w, region.y + y0 + i / w);
        }
    });
    Image::new(w, h, out)
}

/// [`render`] of a premultiplied BGRA8 frame (`stride` bytes per row)
/// straight into another one: the bytes of decoding, rendering and
/// encoding it with `ae_plugin_kit::host_pixels`, without the images in
/// between.
pub fn render_bgra8(
    settings: Settings,
    (input, in_stride): (&[u8], usize),
    (out, out_stride): (&mut [u8], usize),
    width: usize,
    height: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    let s = settings.sanitized();
    let source = Source {
        width,
        height,
        origin: (0, 0),
        get: |x: usize, y: usize| {
            let p = &input[y * in_stride + 4 * x..][..4];
            from_bgra8([p[0], p[1], p[2], p[3]])
        },
    };
    let workers = workers_for(width * height, 65_536, DEFAULT_MAX_WORKERS);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        assert!(out.len() >= out_stride * (height - 1) + width * 4 && out_stride >= width * 4);
        let rows = Rows::new(out.as_mut_ptr(), out_stride);
        if s.fabric.iter().all(|c| (0.0..=1.0).contains(c)) {
            let quick = Quick::new(&s);
            let cells = Cells::new(&s, &source, Region::full(width, height));
            for_each_row_range(height, workers, |range| {
                // SAFETY: AVX2 is present. `out` has `height` rows (checked
                // above), and `cells` lists each of them once.
                unsafe {
                    avx2::weave_bgra8(&quick, &cells, range, (input, in_stride), |y| {
                        rows.get(y, width * 4)
                    })
                }
            });
            return;
        }
        weave(
            &s,
            &source,
            Region::full(width, height),
            workers,
            |y, row| {
                let own = &input[y * in_stride..][..width * 4];
                // SAFETY: AVX2 is present. `out` has `height` rows (checked
                // above), and `weave` hands out each `y < height` once.
                unsafe { avx2::row_bgra8(&s, row, own, rows.get(y, width * 4)) }
            },
        );
        return;
    }
    let st = s.stitch();
    par_rows(out, out_stride, 16, workers, |y0, rows| {
        for (y, row) in (y0..height).zip(rows.chunks_mut(out_stride)) {
            for (x, d) in row.chunks_exact_mut(4).take(width).enumerate() {
                d.copy_from_slice(&to_bgra8(render_pixel(&s, &st, &source, x, y)));
            }
        }
    });
}

/// Rows of a buffer that several threads write in no fixed order.
#[cfg(target_arch = "x86_64")]
struct Rows<T> {
    start: *mut T,
    stride: usize,
}

// SAFETY: `get` requires that no two threads take the same row.
#[cfg(target_arch = "x86_64")]
unsafe impl<T: Send> Sync for Rows<T> {}

#[cfg(target_arch = "x86_64")]
impl<T> Rows<T> {
    fn new(start: *mut T, stride: usize) -> Self {
        Self { start, stride }
    }

    /// The first `len` items of row `y`.
    ///
    /// # Safety
    /// The row is inside the buffer and nobody else holds it.
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self, y: usize, len: usize) -> &mut [T] {
        // SAFETY: the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(y * self.stride), len) }
    }
}

/// What a row of pixels needs besides itself, padded to whole groups of
/// eight pixels.
#[cfg(target_arch = "x86_64")]
struct Row {
    /// Coverage and shade of the threads.
    cov: Vec<f64>,
    shade: Vec<f64>,
    /// The stitch each pixel belongs to: R, G, B and A planes.
    colour: [Vec<f32>; 4],
}

#[cfg(target_arch = "x86_64")]
impl Row {
    fn new(n: usize) -> Self {
        Self {
            cov: vec![0.0; n],
            shade: vec![0.0; n],
            colour: std::array::from_fn(|_| vec![0.0; n]),
        }
    }
}

/// The cells of a region.
#[cfg(target_arch = "x86_64")]
struct Cells {
    stitch: Stitch,
    /// Each column's position in its cell, padded to whole groups of eight.
    u: Vec<f64>,
    /// Pixels coloured by the same column of the input: (end, column).
    runs: Vec<(usize, usize)>,
    /// The rows in the order of their height in the cell: its bits, the row
    /// and the input's row that colours it. The threads depend on the height
    /// alone, and with a whole number of pixels per stitch few exist (they
    /// repeat but for rounding), so that rows share the threads.
    rows: Vec<(u64, usize, usize)>,
}

#[cfg(target_arch = "x86_64")]
impl Cells {
    fn new<G: Fn(usize, usize) -> [f32; 4]>(
        s: &Settings,
        input: &Source<G>,
        region: Region,
    ) -> Self {
        let st = s.stitch();
        let n = region.width.next_multiple_of(8);
        let mut u = Vec::with_capacity(n);
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for x in 0..n {
            let (cx, _, ux, _) = st.cell(input.layer_x(region.x + x), 0.0);
            u.push(ux);
            let column = input.column(cx);
            match runs.last_mut() {
                Some(run) if run.1 == column => run.0 = x + 1,
                _ => runs.push((x + 1, column)),
            }
        }
        let mut rows: Vec<(u64, usize, usize)> = (0..region.height)
            .map(|y| {
                let (_, cy, _, v) = st.cell(0.0, input.layer_y(region.y + y));
                (v.to_bits(), y, input.line(cy))
            })
            .collect();
        rows.sort_unstable();
        Self {
            stitch: st,
            u,
            runs,
            rows,
        }
    }
}

/// Runs `f(y, row)` for every row of `region`.
#[cfg(target_arch = "x86_64")]
fn weave<G: Fn(usize, usize) -> [f32; 4] + Sync>(
    s: &Settings,
    input: &Source<G>,
    region: Region,
    workers: usize,
    f: impl Fn(usize, &Row) + Sync,
) {
    let cells = Cells::new(s, input, region);
    for_each_row_range(region.height, workers, |rows| {
        let mut row = Row::new(cells.u.len());
        let mut height = None;
        for &(v, y, line) in &cells.rows[rows] {
            if height != Some(v) {
                height = Some(v);
                // SAFETY: `weave` only runs with AVX2.
                unsafe { avx2::threads(&cells.stitch, &cells.u, f64::from_bits(v), &mut row) };
            }
            let mut x = 0;
            for &(end, column) in &cells.runs {
                let q = clean((input.get)(column, line));
                for (plane, q) in row.colour.iter_mut().zip(q) {
                    // Eight at a time, over the end: the next run follows.
                    for at in (x..end).step_by(8) {
                        match plane.get_mut(at..at + 8) {
                            Some(eight) => eight.copy_from_slice(&[q; 8]),
                            None => plane[at..].fill(q),
                        }
                    }
                }
                x = end;
            }
            f(y, &row);
        }
    });
}

/// Bytes from a linear f32 formula: each byte of a result is the nearest
/// whole number to `stitch * light + fabric * (1 - alpha * cover) + own *
/// (1 - amount)`, all in bytes and premultiplied. At most a dozen roundings of
/// values below 256, here and in the exact formula, keep the two less than
/// [`Quick::ERROR`] apart, so that only values closer than that to a boundary
/// between two bytes need the exact one.
#[cfg(target_arch = "x86_64")]
struct Quick {
    settings: Settings,
    /// Premultiplied.
    fabric: [f64; 4],
    /// The value of bare fabric is often exactly between two bytes. Moved by
    /// this it is clearly on the side to which the exact formula goes (0 if
    /// that depends on the own pixel).
    nudge: [f32; 4],
}

#[cfg(target_arch = "x86_64")]
impl Quick {
    const ERROR: f32 = 1.0 / 2048.0;

    fn new(s: &Settings) -> Self {
        let fa = clamp01(s.fabric_opacity as f64);
        let [r, g, b] = s.fabric.map(|c| c as f64 * fa);
        let fabric = [r, g, b, fa];
        // Exact bytes over every opaque own byte.
        let bare: Vec<[u8; 4]> = (0..256)
            .map(|own| {
                let o = own as f32 / 255.0;
                to_bgra8(composite(s, (0.0, 0.0), [0.0; 4], [o, o, o, 1.0]))
            })
            .collect();
        let nudge = std::array::from_fn(|k| {
            let clear = |d: &f32| {
                bare.iter().enumerate().all(|(own, exact)| {
                    let own = if k == 3 { 255 } else { own };
                    let v = (fabric[k] * 255.0 * s.amount as f64) as f32 + d;
                    let v = v + own as f32 * (1.0 - s.amount);
                    let byte = exact[[2, 1, 0, 3][k]] as f32;
                    (v - byte).abs() < 0.5 - 2.0 * Self::ERROR
                })
            };
            [4.0 * Self::ERROR, -4.0 * Self::ERROR]
                .into_iter()
                .find(clear)
                .unwrap_or(0.0)
        });
        Self {
            settings: *s,
            fabric,
            nudge,
        }
    }
}

/// Eight pixels per step, designed in `blood/effects/43_stitch/stitch.blood`;
/// the arithmetic per value is that of [`Stitch::thread`], [`render_pixel`],
/// `from_bgra8` and `to_bgra8`.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Cells, Quick, Row, Settings, Stitch};
    use std::arch::x86_64::*;

    /// R, G, B and A of eight pixels.
    type Px = [__m256; 4];

    /// Four of them in f64.
    type Half = [__m256d; 4];

    /// `c / 255` of bytes: rounding `c / 256 + c * (1 / 255 - 1 / 256)`,
    /// whose first term is exact, gives the quotient for every byte (tested).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn unit(c: __m256i) -> __m256 {
        let c = _mm256_cvtepi32_ps(c);
        _mm256_add_ps(
            _mm256_mul_ps(c, _mm256_set1_ps(1.0 / 256.0)),
            _mm256_mul_ps(c, _mm256_set1_ps((1.0f64 / 255.0 - 1.0 / 256.0) as f32)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn decode(px: __m256i, opaque: bool) -> Px {
        let byte = _mm256_set1_epi32(255);
        let rgb = [
            unit(_mm256_and_si256(_mm256_srli_epi32::<16>(px), byte)),
            unit(_mm256_and_si256(_mm256_srli_epi32::<8>(px), byte)),
            unit(_mm256_and_si256(px, byte)),
        ];
        if opaque {
            return [rgb[0], rgb[1], rgb[2], _mm256_set1_ps(1.0)];
        }
        let a = unit(_mm256_srli_epi32::<24>(px));
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
        let [r, g, b] = rgb.map(|c| _mm256_and_ps(_mm256_div_ps(c, a), some));
        [r, g, b, a]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn encode([r, g, b, a]: Px, opaque: bool) -> __m256i {
        let one = _mm256_set1_ps(1.0);
        let byte = |v: __m256| {
            // `max` gives its second operand for NaN: 0.
            let v = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), one);
            let v = _mm256_mul_ps(v, _mm256_set1_ps(255.0));
            _mm256_cvttps_epi32(_mm256_add_ps(v, _mm256_set1_ps(0.5)))
        };
        let [r, g, b] = [r, g, b].map(|c| byte(if opaque { c } else { _mm256_mul_ps(c, a) }));
        let bg = _mm256_or_si256(b, _mm256_slli_epi32::<8>(g));
        let ra = _mm256_or_si256(r, _mm256_slli_epi32::<8>(byte(a)));
        _mm256_or_si256(bg, _mm256_slli_epi32::<16>(ra))
    }

    /// Eight pixels, R G B A R G B A .. to planes, and back.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn planes(p: [__m256; 4]) -> Px {
        // Pixels 0 4 | 1 5 | 2 6 | 3 7 in registers of two.
        let (lo01, hi01) = (
            _mm256_unpacklo_ps(p[0], p[1]),
            _mm256_unpackhi_ps(p[0], p[1]),
        );
        let (lo23, hi23) = (
            _mm256_unpacklo_ps(p[2], p[3]),
            _mm256_unpackhi_ps(p[2], p[3]),
        );
        [
            _mm256_shuffle_ps::<0x44>(lo01, lo23),
            _mm256_shuffle_ps::<0xee>(lo01, lo23),
            _mm256_shuffle_ps::<0x44>(hi01, hi23),
            _mm256_shuffle_ps::<0xee>(hi01, hi23),
        ]
    }

    /// Finite values (NaN and infinities are 0) with alpha in 0..=1.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clean(p: Px) -> Px {
        let [r, g, b, a] = p.map(|v| {
            let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
            _mm256_and_ps(
                v,
                _mm256_cmp_ps::<_CMP_LT_OQ>(abs, _mm256_set1_ps(f32::INFINITY)),
            )
        });
        let a = _mm256_max_ps(_mm256_setzero_ps(), a);
        [r, g, b, _mm256_min_ps(_mm256_set1_ps(1.0), a)]
    }

    /// Runs `f(x, pixels at x..x + 8)` over a row; a short tail goes through
    /// a buffer.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn map_bgra8(src: &[u8], dst: &mut [u8], f: impl Fn(usize, __m256i) -> __m256i) {
        assert_eq!(src.len(), dst.len());
        let mut tail = [0u8; 32];
        for i in (0..src.len()).step_by(32) {
            let left = (src.len() - i).min(32);
            // SAFETY: `left` bytes are inside both slices, 32 in `tail`.
            unsafe {
                let mut from = src.as_ptr().add(i);
                if left < 32 {
                    tail[..left].copy_from_slice(&src[i..]);
                    from = tail.as_ptr();
                }
                let v = f(i / 4, _mm256_loadu_si256(from.cast()));
                if left == 32 {
                    _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), v);
                } else {
                    _mm256_storeu_si256(tail.as_mut_ptr().cast(), v);
                    dst[i..].copy_from_slice(&tail[..left]);
                }
            }
        }
    }

    /// [`map_bgra8`] for float pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn map_floats(src: &[[f32; 4]], dst: &mut [[f32; 4]], f: impl Fn(usize, Px) -> Px) {
        assert_eq!(src.len(), dst.len());
        let mut tail = [[0.0f32; 4]; 8];
        for x in (0..src.len()).step_by(8) {
            let left = (src.len() - x).min(8);
            // SAFETY: `left` pixels are inside both slices, eight in `tail`.
            unsafe {
                let (mut from, mut to) = (src.as_ptr().add(x), dst.as_mut_ptr().add(x));
                if left < 8 {
                    tail[..left].copy_from_slice(&src[x..]);
                    (from, to) = (tail.as_ptr(), tail.as_mut_ptr());
                }
                let two = |i: usize| _mm256_loadu2_m128(from.add(i + 4).cast(), from.add(i).cast());
                let [r, g, b, a] = f(x, planes([two(0), two(1), two(2), two(3)]));
                let (lrg, hrg) = (_mm256_unpacklo_ps(r, g), _mm256_unpackhi_ps(r, g));
                let (lba, hba) = (_mm256_unpacklo_ps(b, a), _mm256_unpackhi_ps(b, a));
                let out = [
                    _mm256_shuffle_ps::<0x44>(lrg, lba),
                    _mm256_shuffle_ps::<0xee>(lrg, lba),
                    _mm256_shuffle_ps::<0x44>(hrg, hba),
                    _mm256_shuffle_ps::<0xee>(hrg, hba),
                ];
                for (i, v) in out.into_iter().enumerate() {
                    _mm256_storeu2_m128(to.add(i + 4).cast(), to.add(i).cast(), v);
                }
                if left < 8 {
                    dst[x..].copy_from_slice(&tail[..left]);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn num(v: f64) -> __m256d {
        _mm256_set1_pd(v)
    }

    /// `clamp01`: `max(0, v)` and `min(1, v)` keep `v` when it is equal.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp01(v: __m256d) -> __m256d {
        _mm256_min_pd(num(1.0), _mm256_max_pd(_mm256_setzero_pd(), v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn gt(a: __m256d, b: __m256d) -> __m256d {
        _mm256_cmp_pd::<_CMP_GT_OQ>(a, b)
    }

    /// `Stitch::thread` at height `v` for every position in `u`.
    #[target_feature(enable = "avx2")]
    pub fn threads(st: &Stitch, u: &[f64], v: f64, row: &mut Row) {
        let abs = |v: __m256d| _mm256_andnot_pd(num(-0.0), v);
        let (hw, lo) = (st.half_w, st.half_w - st.soft);
        let (v, one) = (num(v), num(1.0));
        // 1 - smoothstep(lo, hw, x).
        let cover = |x: __m256d| {
            let d = num(hw - lo);
            let t = clamp01(_mm256_div_pd(_mm256_sub_pd(x, num(lo)), d));
            let curve = _mm256_sub_pd(num(3.0), _mm256_mul_pd(num(2.0), t));
            let soft = _mm256_mul_pd(_mm256_mul_pd(t, t), curve);
            let hard = _mm256_andnot_pd(gt(num(lo), x), one);
            let zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(d, _mm256_setzero_pd());
            _mm256_sub_pd(one, _mm256_blendv_pd(soft, hard, zero))
        };
        let steps = u.chunks_exact(4).zip(row.cov.chunks_exact_mut(4));
        for ((u, cov), shade) in steps.zip(row.shade.chunks_exact_mut(4)) {
            // SAFETY: four values.
            let u = unsafe { _mm256_loadu_pd(u.as_ptr()) };
            let half = num(std::f64::consts::FRAC_1_SQRT_2);
            let back = _mm256_mul_pd(abs(_mm256_sub_pd(u, v)), half);
            let slash = _mm256_mul_pd(abs(_mm256_sub_pd(_mm256_add_pd(u, v), one)), half);
            let mut c = clamp01(_mm256_max_pd(cover(back), cover(slash)));
            let top = _mm256_cmp_pd::<_CMP_LE_OQ>(slash, back);
            let mut t = clamp01(_mm256_div_pd(_mm256_blendv_pd(back, slash, top), num(hw)));
            if hw <= 0.0 {
                (c, t) = (_mm256_setzero_pd(), _mm256_setzero_pd());
            }
            let round = _mm256_sqrt_pd(_mm256_sub_pd(one, _mm256_mul_pd(t, t)));
            let dark = 1.0 - st.relief;
            let sh = _mm256_add_pd(num(dark), _mm256_mul_pd(num(1.0 - dark), round));
            let lift = _mm256_add_pd(sh, _mm256_mul_pd(num(st.toplift), round));
            let sh = clamp01(_mm256_blendv_pd(sh, lift, top));
            // SAFETY: four values each.
            unsafe {
                _mm256_storeu_pd(cov.as_mut_ptr(), c);
                _mm256_storeu_pd(shade.as_mut_ptr(), sh);
            }
        }
    }

    /// Fabric (premultiplied) and Amount.
    struct Look {
        fabric: [f64; 4],
        amount: f64,
    }

    impl Look {
        fn new(s: &Settings) -> Self {
            let fa = super::clamp01(s.fabric_opacity as f64);
            let [r, g, b] = s.fabric.map(|c| c as f64 * fa);
            Self {
                fabric: [r, g, b, fa],
                amount: s.amount as f64,
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn halves(p: Px) -> [Half; 2] {
        [
            p.map(|v| _mm256_cvtps_pd(_mm256_castps256_ps128(v))),
            p.map(|v| _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v))),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn joined(lo: __m256d, hi: __m256d) -> __m256 {
        _mm256_set_m128(_mm256_cvtpd_ps(hi), _mm256_cvtpd_ps(lo))
    }

    /// Thread over fabric, faded to the own pixel `o`; premultiplied.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn four(look: &Look, cov: __m256d, shade: __m256d, q: Half, o: Half) -> Half {
        let ta = _mm256_mul_pd(q[3], cov);
        let ia = _mm256_sub_pd(num(1.0), clamp01(ta));
        let thread = gt(cov, _mm256_setzero_pd());
        std::array::from_fn(|k| {
            let fabric = num(look.fabric[k]);
            let under = _mm256_mul_pd(fabric, ia);
            let (over, own) = if k < 3 {
                let c = _mm256_mul_pd(_mm256_mul_pd(q[k], q[3]), cov);
                let c = _mm256_add_pd(_mm256_mul_pd(c, shade), under);
                (c, _mm256_mul_pd(o[k], o[3]))
            } else {
                (clamp01(_mm256_add_pd(ta, under)), o[3])
            };
            let p = _mm256_blendv_pd(fabric, over, thread);
            if look.amount < 1.0 {
                let step = _mm256_mul_pd(_mm256_sub_pd(p, own), num(look.amount));
                _mm256_add_pd(own, step)
            } else {
                p
            }
        })
    }

    /// Pixels `x..x + 8` of a row, premultiplied.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn eight(look: &Look, row: &Row, x: usize, own: Px) -> [Half; 2] {
        let (cov, shade) = (&row.cov[x..x + 8], &row.shade[x..x + 8]);
        let colour: Px = std::array::from_fn(|k| {
            // SAFETY: eight values.
            unsafe { _mm256_loadu_ps(row.colour[k][x..x + 8].as_ptr()) }
        });
        let (q, o) = (halves(colour), halves(own));
        std::array::from_fn(|i| {
            // SAFETY: four of eight values.
            let at = |v: &[f64]| unsafe { _mm256_loadu_pd(v.as_ptr().add(4 * i)) };
            four(look, at(cov), at(shade), q[i], o[i])
        })
    }

    /// Back to straight colours.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn straight([lo, hi]: [Half; 2]) -> Px {
        let part = |p: &Half, k: usize| {
            if k == 3 {
                return p[3];
            }
            _mm256_and_pd(_mm256_div_pd(p[k], p[3]), gt(p[3], _mm256_setzero_pd()))
        };
        std::array::from_fn(|k| joined(part(&lo, k), part(&hi, k)))
    }

    #[target_feature(enable = "avx2")]
    pub fn row(s: &Settings, row: &Row, own: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        let look = Look::new(s);
        map_floats(own, dst, |x, o| straight(eight(&look, row, x, clean(o))));
    }

    #[target_feature(enable = "avx2")]
    pub fn row_bgra8(s: &Settings, row: &Row, own: &[u8], dst: &mut [u8]) {
        let look = Look::new(s);
        map_bgra8(own, dst, |x, v| {
            let o = if look.amount < 1.0 {
                decode(v, false)
            } else {
                [_mm256_setzero_ps(); 4]
            };
            let [lo, hi] = eight(&look, row, x, o);
            // Nothing to divide by where the result is opaque.
            let solid = |p: &Half| _mm256_cmp_pd::<_CMP_EQ_OQ>(p[3], num(1.0));
            if _mm256_movemask_pd(_mm256_and_pd(solid(&lo), solid(&hi))) == 15 {
                encode(std::array::from_fn(|k| joined(lo[k], hi[k])), true)
            } else {
                encode(straight([lo, hi]), false)
            }
        });
    }

    /// What the pixels of a row at one height in the cell need, in planes.
    struct Tables {
        n: usize,
        planes: Vec<f32>,
        /// Threads at the height, and a little above or below it.
        row: Row,
    }

    /// Planes, all but the last two times Amount: `cov * shade`.
    const LIGHT: usize = 0;
    /// Coverage per unit of an alpha byte, and as a share.
    const UNIT_COVER: usize = 1;
    const COVER: usize = 2;
    /// The fabric's R, G, B and A beside an opaque stitch, nudged in holes;
    /// the alpha with the stitch's and an opaque own pixel's.
    const FABRIC: usize = 3;
    /// All bits where no thread is.
    const HOLE: usize = 7;
    /// All bits where a thread surely covers and is lit fully.
    const FULL: usize = 8;

    impl Tables {
        fn new(n: usize) -> Self {
            Self {
                n,
                planes: vec![0.0; 9 * n],
                row: Row::new(n),
            }
        }

        #[target_feature(enable = "avx2")]
        fn fill(&mut self, quick: &Quick, cells: &Cells, v: f64) {
            let n = self.n;
            let amount = quick.settings.amount as f64;
            let mask = |on: bool| f32::from_bits(if on { !0 } else { 0 });
            self.planes[FULL * n..].fill(mask(quick.settings.amount < 1.0));
            // Heights that differ by rounding alone share the tables: for
            // `FULL` the pixel must be so on both sides.
            let near: &[f64] = if quick.settings.amount < 1.0 {
                &[-1e-9, 1e-9, 0.0]
            } else {
                &[0.0]
            };
            for dv in near {
                threads(&cells.stitch, &cells.u, v + dv, &mut self.row);
                let lit = self.row.cov.iter().zip(&self.row.shade);
                for (full, (cov, shade)) in self.planes[FULL * n..].iter_mut().zip(lit) {
                    if *cov != 1.0 || *shade != 1.0 {
                        *full = 0.0;
                    }
                }
            }
            for x in 0..n {
                let cov = self.row.cov[x];
                let c = cov * amount;
                let mut set = |plane: usize, v: f32| self.planes[plane * n + x] = v;
                set(LIGHT, (c * self.row.shade[x]) as f32);
                set(UNIT_COVER, (c / 255.0) as f32);
                set(COVER, c as f32);
                set(HOLE, mask(cov == 0.0));
                for k in 0..4 {
                    let mut v = quick.fabric[k] * 255.0 * (amount - c);
                    if k == 3 {
                        v += 255.0 * c + 255.0 * (1.0 - amount);
                    }
                    let nudge = if cov == 0.0 { quick.nudge[k] } else { 0.0 };
                    set(FABRIC + k, v as f32 + nudge);
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn get(&self, plane: usize, x: usize) -> __m256 {
            let v = &self.planes[plane * self.n + x..][..8];
            // SAFETY: eight values.
            unsafe { _mm256_loadu_ps(v.as_ptr()) }
        }
    }

    /// What is opaque: everything; all but the fabric; nothing for sure.
    const SOLID: i32 = 0;
    const SOLID_PIXELS: i32 = 1;
    const ANY: i32 = 2;

    /// The rows `range` of `cells`.
    #[target_feature(enable = "avx2")]
    pub fn weave_bgra8<'a>(
        quick: &Quick,
        cells: &Cells,
        range: std::ops::Range<usize>,
        (input, stride): (&[u8], usize),
        out: impl Fn(usize) -> &'a mut [u8],
    ) {
        let s = &quick.settings;
        let (n, v) = (cells.u.len(), _mm256_set1_epi32(0xff00_0000u32 as i32));
        let mut tables = Tables::new(n);
        // Each pixel's stitch colour, with room to write over the end.
        let mut colours = vec![0u32; n + 8];
        let mut redo: Vec<usize> = Vec::with_capacity(n / 8);
        let mut group = Row::new(8);
        let mut height = None;
        for &(bits, y, line) in &cells.rows[range] {
            let v_cell = f64::from_bits(bits);
            // Equal but for rounding (which is below 1e-12).
            let near = (v_cell * (1u64 << 36) as f64).round();
            if height != Some(near) {
                height = Some(near);
                tables.fill(quick, cells, v_cell);
            }
            let dst = out(y);
            let own = &input[y * stride..][..dst.len()];
            let from = &input[line * stride..][..dst.len()];
            let (mut x, mut alpha) = (0, 255);
            for &(end, column) in &cells.runs {
                let p = &from[4 * column..][..4];
                alpha &= p[3];
                let p = [u32::from_le_bytes([p[0], p[1], p[2], p[3]]); 8];
                for at in (x..end).step_by(8) {
                    colours[at..at + 8].copy_from_slice(&p);
                }
                x = end;
            }
            let mixed = s.amount < 1.0;
            let solid = alpha == 255 && (!mixed || all_opaque(own, v));
            redo.clear();
            let args = (quick, &tables, &colours[..n], own, &mut *dst, &mut redo);
            match (solid, s.fabric_opacity >= 1.0, mixed) {
                (true, true, false) => linear::<SOLID, false>(args),
                (true, true, true) => linear::<SOLID, true>(args),
                (true, false, false) => linear::<SOLID_PIXELS, false>(args),
                (true, false, true) => linear::<SOLID_PIXELS, true>(args),
                (false, _, false) => linear::<ANY, false>(args),
                (false, _, true) => linear::<ANY, true>(args),
            }
            for &x in &redo {
                threads(&cells.stitch, &cells.u[x..x + 8], v_cell, &mut group);
                let q = &colours[x..x + 8];
                // SAFETY: eight values each.
                unsafe {
                    let q = decode(_mm256_loadu_si256(q.as_ptr().cast()), false);
                    for (plane, q) in group.colour.iter_mut().zip(q) {
                        _mm256_storeu_ps(plane[..8].as_mut_ptr(), q);
                    }
                }
                let end = dst.len().min(4 * x + 32);
                row_bgra8(s, &group, &own[4 * x..end], &mut dst[4 * x..end]);
            }
        }
    }

    /// Whether every pixel's alpha is 255.
    #[target_feature(enable = "avx2")]
    fn all_opaque(row: &[u8], alpha: __m256i) -> bool {
        let groups = row.chunks_exact(32);
        let rest = groups.remainder();
        let and = groups.fold(alpha, |and, px| {
            // SAFETY: 32 bytes.
            _mm256_and_si256(and, unsafe { _mm256_loadu_si256(px.as_ptr().cast()) })
        });
        _mm256_testc_si256(and, alpha) == 1 && rest.chunks_exact(4).all(|p| p[3] == 255)
    }

    /// A row by the formula of [`Quick`]; the groups in which it does not
    /// decide every byte are listed in `redo`.
    #[target_feature(enable = "avx2")]
    fn linear<const KIND: i32, const MIXED: bool>(
        (quick, tables, colours, own, dst, redo): (
            &Quick,
            &Tables,
            &[u32],
            &[u8],
            &mut [u8],
            &mut Vec<usize>,
        ),
    ) {
        let amount = quick.settings.amount;
        let rest = _mm256_set1_ps(1.0 - amount);
        let limit = _mm256_set1_ps(0.5 - Quick::ERROR);
        let byte = _mm256_set1_epi32(255);
        let fabric = quick.fabric.map(|c| _mm256_set1_ps((c * 255.0) as f32));
        let redo = std::cell::RefCell::new(redo);
        map_bgra8(own, dst, |x, mut own| {
            // SAFETY: eight values.
            let mut q = unsafe { _mm256_loadu_si256(colours[x..x + 8].as_ptr().cast()) };
            if KIND == ANY {
                // A colour without alpha counts as 0.
                let seen = |px: __m256i| {
                    let none =
                        _mm256_cmpeq_epi32(_mm256_srli_epi32::<24>(px), _mm256_setzero_si256());
                    _mm256_andnot_si256(none, px)
                };
                (q, own) = (seen(q), seen(own));
            }
            let channel = |px: __m256i, k: usize| match k {
                0 => _mm256_and_si256(_mm256_srli_epi32::<16>(px), byte),
                1 => _mm256_and_si256(_mm256_srli_epi32::<8>(px), byte),
                2 => _mm256_and_si256(px, byte),
                _ => _mm256_srli_epi32::<24>(px),
            };
            let value = |px: __m256i, k: usize| _mm256_cvtepi32_ps(channel(px, k));
            let light = tables.get(LIGHT, x);
            let hole = tables.get(HOLE, x);
            let mut miss = _mm256_setzero_ps();
            let mut whole = |v: __m256| {
                let near = _mm256_cvtps_epi32(v);
                let off = _mm256_sub_ps(v, _mm256_cvtepi32_ps(near));
                miss = _mm256_max_ps(miss, _mm256_andnot_ps(_mm256_set1_ps(-0.0), off));
                near
            };
            let packed = |[r, g, b, a]: [__m256i; 4]| {
                let bg = _mm256_or_si256(b, _mm256_slli_epi32::<8>(g));
                let ra = _mm256_or_si256(r, _mm256_slli_epi32::<8>(a));
                _mm256_or_si256(bg, _mm256_slli_epi32::<16>(ra))
            };
            let out = if KIND == ANY {
                let cover = _mm256_mul_ps(value(q, 3), tables.get(UNIT_COVER, x));
                let bare = _mm256_sub_ps(_mm256_set1_ps(amount), cover);
                std::array::from_fn(|k| {
                    let share = if k == 3 { tables.get(COVER, x) } else { light };
                    let v = _mm256_mul_ps(value(q, k), share);
                    let v = _mm256_add_ps(v, _mm256_mul_ps(fabric[k], bare));
                    let v = if MIXED {
                        _mm256_add_ps(v, _mm256_mul_ps(value(own, k), rest))
                    } else {
                        _mm256_add_ps(v, _mm256_and_ps(hole, _mm256_set1_ps(quick.nudge[k])))
                    };
                    whole(_mm256_min_ps(v, _mm256_set1_ps(255.0)))
                })
            } else {
                std::array::from_fn(|k| {
                    if k == 3 {
                        return if KIND == SOLID {
                            byte
                        } else {
                            whole(tables.get(FABRIC + 3, x))
                        };
                    }
                    let v = _mm256_mul_ps(value(q, k), light);
                    let mut v = _mm256_add_ps(v, tables.get(FABRIC + k, x));
                    if MIXED {
                        v = _mm256_add_ps(v, _mm256_mul_ps(value(own, k), rest));
                    }
                    whole(v)
                })
            };
            let out = packed(out);
            let unsure = _mm256_cmp_ps::<_CMP_GT_OQ>(miss, limit);
            if _mm256_testz_ps(unsure, unsure) == 1 {
                return out;
            }
            // Exactly between two bytes is frequent where the own pixel mixes
            // with bare fabric or a fully lit thread. The exact formula is
            // short there: a fade of opaque colours.
            let flat = _mm256_or_ps(hole, tables.get(FULL, x));
            if KIND == SOLID && MIXED && _mm256_testc_ps(flat, unsure) == 1 {
                let amount = num(amount as f64);
                let exact = |k: usize| {
                    let half = |q: __m128, o: __m128, hole: __m128i| {
                        let hole = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(hole));
                        let to = _mm256_blendv_pd(_mm256_cvtps_pd(q), num(quick.fabric[k]), hole);
                        let o = _mm256_cvtps_pd(o);
                        _mm256_add_pd(o, _mm256_mul_pd(_mm256_sub_pd(to, o), amount))
                    };
                    let (q, o) = (unit(channel(q, k)), unit(channel(own, k)));
                    let hole = _mm256_castps_si256(hole);
                    joined(
                        half(
                            _mm256_castps256_ps128(q),
                            _mm256_castps256_ps128(o),
                            _mm256_castsi256_si128(hole),
                        ),
                        half(
                            _mm256_extractf128_ps::<1>(q),
                            _mm256_extractf128_ps::<1>(o),
                            _mm256_extracti128_si256::<1>(hole),
                        ),
                    )
                };
                let exact = encode([exact(0), exact(1), exact(2), _mm256_set1_ps(1.0)], true);
                return _mm256_blendv_epi8(out, exact, _mm256_castps_si256(flat));
            }
            redo.borrow_mut().push(x);
            out
        });
    }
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

    #[test]
    fn fast_frames_equal_the_pixel_formula_for_any_value() {
        let odd = [
            f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
            -0.0,
            0.0,
            1e-7,
            3e30,
            -2.0,
            1.0,
        ];
        let src: Vec<[f32; 4]> = (0..1003usize)
            .map(|i| {
                std::array::from_fn(|c| match (i * 7 + c * 3) % 13 {
                    k @ 0..=8 if i % 3 == 0 => odd[k],
                    _ => (i * 13 + c * 101) as f32 % 1021.0 / 900.0,
                })
            })
            .collect();
        // Groups without, with some and with full alpha.
        let bytes: Vec<u8> = (0..4012usize)
            .map(|i| match (i / 32 % 4, i % 4) {
                (0..=1, 3) => 255,
                (2, 3) => 0,
                _ => (i * 31 + i / 251) as u8,
            })
            .collect();
        let (w, h) = (59, 17);
        let img = Image::new(w, h, src);
        for (size, thickness, relief) in [(3.0, 0.38, 0.55), (12.5, 0.0, 0.5), (7.0, 1.0, 1.0)] {
            for (fabric_opacity, amount) in [(1.0, 1.0), (0.0, 1.0), (0.4, 0.3), (1.0, 0.0)] {
                let s = Settings {
                    size,
                    thickness,
                    relief,
                    fabric_opacity,
                    amount,
                    ..Default::default()
                };
                let st = s.stitch();
                let get = |x: usize, y: usize| img.pixels[y * w + x];
                let source = Source {
                    width: w,
                    height: h,
                    origin: (-7, 5),
                    get,
                };
                let region = Region {
                    x: 2,
                    y: 1,
                    width: w - 3,
                    height: h - 1,
                };
                let out = render_inner(s, &img, region, (-7, 5), 3);
                for (i, p) in out.pixels.iter().enumerate() {
                    let (x, y) = (2 + i % region.width, 1 + i / region.width);
                    let want = render_pixel(&s, &st, &source, x, y);
                    assert_eq!(p.map(f32::to_bits), want.map(f32::to_bits), "{s:?} {x} {y}");
                }
                let get = |x: usize, y: usize| {
                    let p = &bytes[4 * (y * w + x)..][..4];
                    from_bgra8([p[0], p[1], p[2], p[3]])
                };
                let source = Source {
                    width: w,
                    height: h,
                    origin: (0, 0),
                    get,
                };
                let mut out = vec![9; 4 * w * h];
                render_bgra8(s, (&bytes, 4 * w), (&mut out, 4 * w), w, h);
                for (i, p) in out.chunks_exact(4).enumerate() {
                    let want = to_bgra8(render_pixel(&s, &st, &source, i % w, i / w));
                    assert_eq!(p, want, "{s:?} {i}");
                }
            }
        }
    }

    /// The quick formula on frames of every kind of alpha, with settings
    /// that put many values exactly between two bytes.
    #[test]
    fn quick_bytes_equal_the_pixel_formula() {
        let (w, h) = (131, 40);
        let noise = |i: usize| ((i as u32).wrapping_mul(0x9e37_79b9) >> 13) as u8;
        let opaque: Vec<u8> = (0..4 * w * h)
            .map(|i| if i % 4 == 3 { 255 } else { noise(i) })
            .collect();
        let any: Vec<u8> = (0..4 * w * h)
            .map(|i| match (i / 4 / 24 % 3, i % 4) {
                (0, 3) => 255,
                (1, 3) => 0,
                _ => noise(i),
            })
            .collect();
        for (input, size) in [&opaque, &any]
            .iter()
            .flat_map(|i| [12.0, 60.0, 5.3].map(|s| (*i, s)))
        {
            for fabric in [[240.0 / 255.0, 0.5, 0.0], [1.0, 1.0 / 3.0, 77.0 / 255.0]] {
                for fabric_opacity in [1.0, 0.5, 0.0] {
                    for amount in [1.0, 0.5, 0.25, 0.3, 0.0] {
                        let s = Settings {
                            size,
                            fabric,
                            fabric_opacity,
                            amount,
                            ..Default::default()
                        };
                        let get = |x: usize, y: usize| {
                            let p = &input[4 * (y * w + x)..][..4];
                            from_bgra8([p[0], p[1], p[2], p[3]])
                        };
                        let source = Source {
                            width: w,
                            height: h,
                            origin: (0, 0),
                            get,
                        };
                        let st = s.sanitized().stitch();
                        let mut out = vec![9; 4 * w * h];
                        render_bgra8(s, (input, 4 * w), (&mut out, 4 * w), w, h);
                        for (i, p) in out.chunks_exact(4).enumerate() {
                            let want = render_pixel(&s.sanitized(), &st, &source, i % w, i / w);
                            assert_eq!(p, to_bgra8(want), "{s:?} {} {}", i % w, i / w);
                        }
                    }
                }
            }
        }
    }
}
