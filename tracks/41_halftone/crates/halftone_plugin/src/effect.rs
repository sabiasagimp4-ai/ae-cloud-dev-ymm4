//! Sa_halftone: print-style halftone screen (dot / line / cross /
//! square). A faithful Rust port of the author's own `Sa_halftone`
//! (After Effects C++, `Sabia_effects` pack; core in
//! `Sa_halftoneMath.h`, render loop in `Sa_halftone.cpp`).
//!
//! The screen is *tonally exact*: each shape's size is derived
//! from the required ink area `a = 1 - value`, so the average of
//! a screened cell equals the tone it replaced (line: `t = a/2`,
//! square: `s = sqrt(a)/2`, cross: `t = (1 - sqrt(1-a))/2`, all
//! closed form; the dot's disc is clipped by the cell corners, so
//! its radius is solved once per frame by bisection into a
//! 65-entry table and interpolated). The pixel is rotated by
//! -angle and folded into a unit cell; the screen function
//! returns the ink-free fraction (1 = paper, 0 = solid ink).
//!
//! Two modes, as in the original:
//! - Luminance: one screen driven by the Rec.709 luma of the
//!   unpremultiplied colour; the result inks between the Ink and
//!   Paper colours.
//! - RGB: each channel screened on its own angle (parameter
//!   angle + 0°/30°/60°, the standard separation that keeps the
//!   channels from beating into a moiré); Ink/Paper unused.
//!
//! The result is then premultiplied again and, when Amount < 1,
//! cross-faded toward the untouched premultiplied original.
//! Alpha is never changed.
//!
//! Position: the screen is anchored to LAYER coordinates (the
//! original's `ox/oy + 0.5` sample positions), so tiles and
//! partial renders line up — see [`render_region_at`]. The halo
//! is zero: a pixel's output depends only on the pixel itself
//! and its absolute position.
//!
//! Precision: the original computes in f32 (`cosf`, `acosf`,
//! `sqrtf`). This port runs the screen geometry in f64 and
//! routes every transcendental through `ae_detmath` (sin/cos;
//! `acos` as `atan2(sqrt(1-x²), x)` — sqrt is IEEE-exact), so
//! the native preview and the Windows .aex agree bit for bit;
//! against the f32 original the difference is last-ulp noise,
//! measured by the reference cross-check in the track README.
//! `Cell Size` and `Edge Softness` arrive here already scaled
//! by the host downsample factor (the original's PreRender
//! scaling), i.e. in buffer pixels.

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::{from_bgra8, to_bgra8};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Cell Size in pixels (the original's SA_CELL_MIN).
pub const MIN_CELL: f32 = 1.0;
/// Largest Cell Size (SA_CELL_MAX; the AE slider stops at 40).
pub const MAX_CELL: f32 = 1000.0;
/// Smallest Edge Softness in pixels (SA_SOFT_MIN; 0 is a hard,
/// deliberately aliased edge).
pub const MIN_SOFT: f32 = 0.0;
/// Largest Edge Softness (SA_SOFT_MAX; the AE slider stops at 4).
pub const MAX_SOFT: f32 = 50.0;
/// Smallest Amount as a fraction.
pub const MIN_AMOUNT: f32 = 0.0;
/// Largest Amount.
pub const MAX_AMOUNT: f32 = 1.0;

/// At or below this alpha the colour is unrecoverable and reads
/// as black. The original's `sa_unpremul` threshold.
pub const ALPHA_EPSILON: f32 = 1e-6;

/// Rec. 709 luma weights (the original's `sa_luminance`).
pub const LUMA_WEIGHTS: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Radius-table entries minus one (the original's SA_HT_LUT).
pub const LUT: usize = 64;

/// Half diagonal of a unit cell (the original's SA_HT_R_MAX).
pub const R_MAX: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Per-channel screen angle offsets in RGB mode, degrees (the
/// original's SA_RGB_ANGLE_R/G/B).
pub const RGB_ANGLE_OFFSETS: [f32; 3] = [0.0, 30.0, 60.0];

fn clamp01(v: f64) -> f64 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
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

/// Screen dot shape. Discriminants are the 1-based AE popup
/// values (the original's SA_HT_* enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Dot = 1,
    Line = 2,
    Cross = 3,
    Square = 4,
}

impl Shape {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 4] = ["Dot", "Line", "Cross", "Square"];

    /// The default popup value.
    pub const DEFAULT: Self = Shape::Dot;

    /// From a 1-based AE popup value; anything else is Dot (the
    /// original's `default:` arm in the screen switch).
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Shape::Line,
            3 => Shape::Cross,
            4 => Shape::Square,
            _ => Shape::Dot,
        }
    }
}

/// Which channels are screened. Discriminants are the 1-based
/// AE popup values (the original's SA_HT_CHAN_* enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Luminance = 1,
    Rgb = 2,
}

impl Channel {
    /// Popup labels in AE order (popup values are 1-based).
    pub const LABELS: [&'static str; 2] = ["Luminance", "RGB"];

    /// The default popup value.
    pub const DEFAULT: Self = Channel::Luminance;

    /// From a 1-based AE popup value; anything else is Luminance
    /// (the original tests `channel == SA_HT_CHAN_RGB` and treats
    /// every other value as the luma path).
    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Channel::Rgb,
            _ => Channel::Luminance,
        }
    }
}

/// Area of a disc of radius `r` centred in a unit square,
/// clipped to it (the original's `sa_disc_area_in_cell`).
/// `acos` is evaluated as `atan2(sqrt(1-x²), x)` through
/// `ae_detmath`, so the table built from this is identical on
/// every platform.
pub fn disc_area_in_cell(r: f64) -> f64 {
    if r <= 0.0 {
        return 0.0;
    }
    if r >= R_MAX {
        return 1.0;
    }
    let a = std::f64::consts::PI * r * r;
    if r <= 0.5 {
        return a;
    }
    // Four identical circular segments hang outside the edges.
    let x = 0.5 / r;
    let acos = ae_detmath::atan2((1.0 - x * x).sqrt(), x);
    let seg = r * r * acos - 0.5 * (r * r - 0.25).sqrt();
    a - 4.0 * seg
}

/// Radius whose clipped area equals `area` (the original's
/// `sa_disc_radius_for_area`): bisection on the strictly
/// increasing area function, 40 steps, run once per frame.
pub fn disc_radius_for_area(area: f64) -> f64 {
    let area = clamp01(area);
    if area <= 0.0 {
        return 0.0;
    }
    if area >= 1.0 {
        return R_MAX;
    }
    let (mut lo, mut hi) = (0.0f64, R_MAX);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if disc_area_in_cell(mid) < area {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// One prepared screen (the original's `SaHalftone`): rotation,
/// softness in cell units, and the dot radius table.
#[derive(Clone, Debug)]
pub struct Screen {
    pub shape: Shape,
    /// 1 / cell size in pixels.
    pub inv_cell: f64,
    /// Screen rotation (cos, sin of the angle).
    pub cs: f64,
    pub sn: f64,
    /// Edge softness, in cell units.
    pub soft: f64,
    /// Dot radius per ink level, `LUT + 1` entries.
    pub rad: [f64; LUT + 1],
}

impl Screen {
    /// `cell` and `soft` in pixels; `angle_deg` in degrees (the
    /// original's `sa_halftone_init`). A cell below 1 px (or
    /// NaN) is floored to 1; a negative (or NaN) softness becomes
    /// 0 — zero softness is kept, not floored: it is the crisp
    /// bitmap-print look, and `smoothstep` handles it.
    pub fn new(shape: Shape, cell: f64, angle_deg: f64, soft: f64) -> Self {
        let cell = if cell >= 1.0 { cell } else { 1.0 };
        let inv_cell = 1.0 / cell;
        let a = ae_detmath::to_radians(angle_deg);
        let (sn, cs) = ae_detmath::sin_cos(a);
        let soft = if soft >= 0.0 { soft } else { 0.0 };
        // The bisections are the same for every screen.
        static RAD: std::sync::OnceLock<[f64; LUT + 1]> = std::sync::OnceLock::new();
        let rad = *RAD
            .get_or_init(|| std::array::from_fn(|i| disc_radius_for_area(i as f64 / LUT as f64)));
        Self {
            shape,
            inv_cell,
            cs,
            sn,
            soft: soft * inv_cell,
            rad,
        }
    }

    /// Dot radius for an ink coverage (the original's
    /// `sa_halftone_radius`): table lookup with linear
    /// interpolation.
    pub fn radius(&self, area: f64) -> f64 {
        let s = clamp01(area) * LUT as f64;
        let i = s as usize;
        if i >= LUT {
            return self.rad[LUT];
        }
        let f = s - i as f64;
        self.rad[i] + (self.rad[i + 1] - self.rad[i]) * f
    }

    /// Pixel → local cell coordinates in [-0.5, 0.5] (the
    /// original's `sa_halftone_cell`).
    pub fn cell(&self, px: f64, py: f64) -> (f64, f64) {
        let rx = (px * self.cs + py * self.sn) * self.inv_cell;
        let ry = (-px * self.sn + py * self.cs) * self.inv_cell;
        (rx - rx.floor() - 0.5, ry - ry.floor() - 0.5)
    }

    /// Ink-free fraction at pixel position (`px`, `py`) for tone
    /// `value` (0 = black, 1 = white; clamped): 1 = paper,
    /// 0 = solid ink (the original's `sa_halftone_screen`).
    pub fn screen(&self, px: f64, py: f64, value: f64) -> f64 {
        let area = 1.0 - clamp01(value); // ink coverage wanted
        if area <= 0.0 {
            return 1.0;
        }
        if area >= 1.0 {
            return 0.0;
        }
        let (gx, gy) = self.cell(px, py);
        let s = self.soft;
        match self.shape {
            Shape::Line => {
                let t = area * 0.5;
                smoothstep(t - s, t + s, gy.abs())
            }
            Shape::Cross => {
                let t = (1.0 - (1.0 - area).sqrt()) * 0.5;
                let a = smoothstep(t - s, t + s, gx.abs());
                let b = smoothstep(t - s, t + s, gy.abs());
                a.min(b) // ink is the union of the bars
            }
            Shape::Square => {
                let q = area.sqrt() * 0.5;
                let m = gx.abs().max(gy.abs());
                smoothstep(q - s, q + s, m)
            }
            Shape::Dot => {
                let r = self.radius(area);
                let d = (gx * gx + gy * gy).sqrt();
                smoothstep(r - s, r + s, d)
            }
        }
    }
}

/// Rec. 709 luma of a straight colour (the original's
/// `sa_luminance`).
fn luminance(rgb: [f32; 3]) -> f32 {
    rgb[0] * LUMA_WEIGHTS[0] + rgb[1] * LUMA_WEIGHTS[1] + rgb[2] * LUMA_WEIGHTS[2]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Dot shape of the screen.
    pub shape: Shape,
    /// Cell size in BUFFER pixels (already downsample-scaled).
    pub cell: f32,
    /// Screen angle in degrees.
    pub angle: f32,
    /// Edge softness in BUFFER pixels (already scaled).
    pub soft: f32,
    /// Luminance (two-colour) or per-channel RGB screening.
    pub channel: Channel,
    /// Ink colour (Luminance mode), straight RGB.
    pub ink: [f32; 3],
    /// Paper colour (Luminance mode), straight RGB.
    pub paper: [f32; 3],
    /// Amount as a fraction (1 == full effect).
    pub amount: f32,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        Self {
            shape: Shape::Dot,
            cell: 8.0,
            angle: 45.0,
            soft: 1.0,
            channel: Channel::Luminance,
            ink: [0.0, 0.0, 0.0],
            paper: [1.0, 1.0, 1.0],
            amount: 1.0,
        }
    }
}

impl Settings {
    /// Finite, in-range values; non-finite values fall back to
    /// the defaults (softness: to 0, as the original's init).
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
            shape: self.shape,
            cell: keep(self.cell, MIN_CELL, MAX_CELL, d.cell),
            angle: if self.angle.is_finite() {
                self.angle
            } else {
                d.angle
            },
            soft: keep(self.soft, MIN_SOFT, MAX_SOFT, 0.0),
            channel: self.channel,
            ink: [
                finite_or_zero(self.ink[0]),
                finite_or_zero(self.ink[1]),
                finite_or_zero(self.ink[2]),
            ],
            paper: [
                finite_or_zero(self.paper[0]),
                finite_or_zero(self.paper[1]),
                finite_or_zero(self.paper[2]),
            ],
            amount: keep(self.amount, MIN_AMOUNT, MAX_AMOUNT, d.amount),
        }
    }

    /// The three screens (the original builds all three even in
    /// Luminance mode; [0] is the single screen there). In RGB
    /// mode the channels sit at angle + 0°/30°/60°.
    fn screens(&self) -> [Screen; 3] {
        let rgb = self.channel == Channel::Rgb;
        std::array::from_fn(|k| {
            let off = if rgb { RGB_ANGLE_OFFSETS[k] } else { 0.0 };
            Screen::new(
                self.shape,
                self.cell as f64,
                self.angle as f64 + off as f64,
                self.soft as f64,
            )
        })
    }
}

// ---------------------------------------------------------------------------
// Render

/// One pixel, exactly the original's inner loop: keep the
/// premultiplied original, unpremultiply for the colour read,
/// screen, re-premultiply, cross-fade against the original in
/// premultiplied space, then back to straight for the kit's
/// image format (a fully transparent pixel outputs rgb 0, per
/// the repo's alpha contract — its premultiplied value is 0
/// anyway, so nothing is lost). (`lx`, `ly`) is the pixel's
/// centre in layer coordinates.
///
/// Finite values first (NaN is 0); alpha clipped to 0..1, colour
/// kept raw (the screen clamps the tone, as in the original).
fn render_pixel(s: &Settings, scr: &[Screen; 3], p: [f32; 4], lx: f64, ly: f64) -> [f32; 4] {
    let p = [
        finite_or_zero(p[0]),
        finite_or_zero(p[1]),
        finite_or_zero(p[2]),
        sanitize(p[3], 0.0, 1.0, 0.0),
    ];
    let a = p[3];
    // The untouched original, premultiplied.
    let orig = [p[0] * a, p[1] * a, p[2] * a];
    // sa_unpremul: alpha 1 is exact, alpha <= 1e-6 reads black.
    let straight = if a == 1.0 {
        [p[0], p[1], p[2]]
    } else if a <= ALPHA_EPSILON {
        [0.0, 0.0, 0.0]
    } else {
        [orig[0] / a, orig[1] / a, orig[2] / a]
    };

    let mut rgb = [0.0f32; 3];
    if s.channel == Channel::Rgb {
        for k in 0..3 {
            rgb[k] = scr[k].screen(lx, ly, straight[k] as f64) as f32;
        }
    } else {
        let f = scr[0].screen(lx, ly, luminance(straight) as f64) as f32;
        // f is the ink-FREE fraction, so 1 means paper.
        for k in 0..3 {
            rgb[k] = lerp(s.ink[k], s.paper[k], f);
        }
    }

    // Back to premultiplied. Alpha is untouched: this effect
    // inks the image, it does not change what is covered.
    for k in 0..3 {
        rgb[k] *= a;
    }
    if s.amount < 1.0 {
        for k in 0..3 {
            rgb[k] = lerp(orig[k], rgb[k], s.amount);
        }
    }

    if a > 0.0 {
        [rgb[0] / a, rgb[1] / a, rgb[2] / a, a]
    } else {
        [0.0, 0.0, 0.0, a]
    }
}

/// The settings applied to `input` (whole frame), the screen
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

/// `region` of the result, the screen anchored at the layer
/// origin: rendering the region's pixels with their absolute
/// positions equals the same pixels of [`render`], bit for bit.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render_region_at(settings, input, region, (0, 0))
}

/// `region` of the result when `input`'s top-left pixel sits at
/// `origin` in layer coordinates (a partial checkout): the
/// screen stays locked to the layer, not to the buffer.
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
    let press = Press::new(settings);
    let lx = (origin.0 + region.x as i32) as f64 + 0.5;
    // SAFETY: `row` writes every pixel of its row.
    let out = unsafe {
        new_rows(w * h, w, 16, workers, |y0, rows| {
            for (dy, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = region.y + y0 + dy;
                let ly = (origin.1 + y as i32) as f64 + 0.5;
                press.row(
                    lx,
                    ly,
                    &input.pixels[y * input.width + region.x..][..w],
                    row,
                );
            }
        })
    };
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
    let press = Press::new(settings);
    let workers = workers_for(width * height, 65_536, DEFAULT_MAX_WORKERS);
    par_rows(out, out_stride, 16, workers, |y0, rows| {
        for (y, row) in (y0..height).zip(rows.chunks_mut(out_stride)) {
            let src = &input[y * in_stride..][..width * 4];
            press.row_bgra8(y as f64 + 0.5, src, &mut row[..width * 4]);
        }
    });
}

/// What an f32 version of the formula needs for opaque pixels. It places
/// the edge between ink and paper to within `margin` widths, so that only
/// bytes of pixels on an edge that are closer than `near` to rounding
/// differently need the exact formula. Off the edge both give the same bits.
#[cfg(target_arch = "x86_64")]
struct Quick {
    /// Half the edge's width, in cells, and the inverse of its width.
    half: f32,
    inv: f32,
    margin: f32,
    near: f32,
    /// The edge's start for white and black in Luminance mode.
    white: f32,
    black: f32,
    /// The edge's start for each byte in RGB mode.
    starts: [f32; 256],
    /// `Press::rad`.
    rad: [[f32; 2]; 128],
}

#[cfg(target_arch = "x86_64")]
impl Quick {
    /// `edge` gives the exact edge of a tone. `None` for ink or paper that
    /// bytes do not hold.
    fn new(
        s: &Settings,
        soft: f64,
        rad: &[[f64; 2]; 128],
        edge: impl Fn(f32) -> [f64; 2],
    ) -> Option<Self> {
        if !s
            .ink
            .iter()
            .chain(&s.paper)
            .all(|c| (0.0..=1.0).contains(c))
        {
            return None;
        }
        // A hard edge becomes a very steep one, on which nothing is certain.
        let half = soft.max(5e-6);
        // How much the size of the shape follows an error of the luminance.
        let slope = match s.shape {
            _ if s.channel == Channel::Rgb => 0.3,
            Shape::Line | Shape::Cross => 1.0,
            // Of the square root at the brightest colour below white.
            Shape::Square => 15.0,
            Shape::Dot => rad.iter().fold(0.0, |m, r| r[1].max(m)) * LUT as f64,
        };
        // The errors of the position in the cell and of the luminance.
        let margin = (4e-7 + slope * 3e-7) / (2.0 * half) + 3e-7;
        let start = |tone: f32| (edge(tone)[0] + (soft - half)).clamp(-1e6, 1e6) as f32;
        Some(Self {
            half: half as f32,
            inv: (0.5 / half) as f32,
            margin: margin as f32,
            // The smoothstep is at most 1.5 times as steep as its edge.
            near: (255.0 * 1.5 * margin + 3e-4) as f32,
            white: start(LUMA_WEIGHTS[0] + LUMA_WEIGHTS[1] + LUMA_WEIGHTS[2]),
            black: start(0.0),
            starts: std::array::from_fn(|c| start(c as f32 / 255.0)),
            rad: rad.map(|r| r.map(|v| v as f32)),
        })
    }
}

/// The settings prepared for rows of pixels.
struct Press {
    settings: Settings,
    screens: [Screen; 3],
    /// Dot radius and the step to the next one, per ink level (the last
    /// radius repeats, so that seven bits index it).
    rad: [[f64; 2]; 128],
    /// Start and width of the screen's edge for each byte of an opaque
    /// pixel in RGB mode; the three screens differ in their angle only.
    edges: [[f64; 2]; 256],
    #[cfg(target_arch = "x86_64")]
    quick: Option<Quick>,
}

impl Press {
    fn new(settings: Settings) -> Self {
        let s = settings.sanitized();
        let screens = s.screens();
        let r = &screens[0].rad;
        let soft = screens[0].soft;
        let edge = |tone: f32| {
            let area = 1.0 - clamp01(tone as f64);
            // An edge at the end of the world: all paper or all ink.
            if area <= 0.0 {
                return [f64::NEG_INFINITY, 1.0];
            }
            if area >= 1.0 {
                return [f64::INFINITY, 1.0];
            }
            let t = match s.shape {
                Shape::Line => area * 0.5,
                Shape::Cross => (1.0 - (1.0 - area).sqrt()) * 0.5,
                Shape::Square => area.sqrt() * 0.5,
                Shape::Dot => screens[0].radius(area),
            };
            [t - soft, (t + soft) - (t - soft)]
        };
        let rad = std::array::from_fn(|i| {
            let at = |i: usize| r[i.min(LUT)];
            [at(i), at(i + 1) - at(i)]
        });
        Self {
            settings: s,
            #[cfg(target_arch = "x86_64")]
            quick: Quick::new(&s, soft, &rad, edge),
            rad,
            edges: std::array::from_fn(|c| edge(c as f32 / 255.0)),
            screens,
        }
    }

    /// A row whose first pixel's centre is at layer position (`lx`, `ly`).
    fn row(&self, lx: f64, ly: f64, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { avx2::row(self, lx, ly, src, dst) };
        }
        self.row_scalar(lx, ly, src, dst);
    }

    fn row_scalar(&self, lx: f64, ly: f64, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        for (x, (d, p)) in dst.iter_mut().zip(src).enumerate() {
            *d = render_pixel(&self.settings, &self.screens, *p, lx + x as f64, ly);
        }
    }

    /// The row at layer height `ly` of a frame at the layer origin.
    fn row_bgra8(&self, ly: f64, src: &[u8], dst: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            return unsafe { avx2::row_bgra8(self, 0.5, ly, src, dst) };
        }
        self.row_bgra8_scalar(ly, src, dst);
    }

    fn row_bgra8_scalar(&self, ly: f64, src: &[u8], dst: &mut [u8]) {
        for (x, (d, p)) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)).enumerate() {
            let p = from_bgra8([p[0], p[1], p[2], p[3]]);
            let out = render_pixel(&self.settings, &self.screens, p, x as f64 + 0.5, ly);
            d.copy_from_slice(&to_bgra8(out));
        }
    }
}

/// Eight pixels per step, designed in
/// `blood/effects/41_halftone/halftone.blood`; the arithmetic per value is
/// that of [`render_pixel`], `from_bgra8` and `to_bgra8`.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Channel, Press, Quick, Screen, Shape, ALPHA_EPSILON, LUMA_WEIGHTS, LUT};
    use std::arch::x86_64::*;

    /// R, G, B and A of eight pixels.
    type Px = [__m256; 4];

    const DOT: i32 = Shape::Dot as i32;
    const LINE: i32 = Shape::Line as i32;
    const CROSS: i32 = Shape::Cross as i32;
    const SQUARE: i32 = Shape::Square as i32;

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
    fn map_bgra8(src: &[u8], dst: &mut [u8], mut f: impl FnMut(usize, __m256i) -> __m256i) {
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

    /// `clamp01`: `max(0, v)` and `min(1, v)` keep `v` when it is equal.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp01(v: __m256d) -> __m256d {
        _mm256_min_pd(_mm256_set1_pd(1.0), _mm256_max_pd(_mm256_setzero_pd(), v))
    }

    /// One screen on one row of pixels.
    struct Line {
        cs: f64,
        sn: f64,
        py_sn: f64,
        py_cs: f64,
        inv_cell: f64,
    }

    impl Line {
        fn new(s: &Screen, py: f64) -> Self {
            Self {
                cs: s.cs,
                sn: s.sn,
                py_sn: py * s.sn,
                py_cs: py * s.cs,
                inv_cell: s.inv_cell,
            }
        }
    }

    /// `Screen::screen` at four pixels, given the start and width of the
    /// edge of each one's tone.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn screen<const SHAPE: i32>(l: &Line, px: __m256d, [e0, d]: [__m256d; 2]) -> __m256d {
        let num = |v: f64| _mm256_set1_pd(v);
        // |x - floor(x) - 0.5|: only distances from the cell centre count.
        let local = |x: __m256d| {
            let x = _mm256_mul_pd(x, num(l.inv_cell));
            let x = _mm256_sub_pd(_mm256_sub_pd(x, _mm256_floor_pd(x)), num(0.5));
            _mm256_andnot_pd(num(-0.0), x)
        };
        let smoothstep = |x: __m256d| {
            let t = clamp01(_mm256_div_pd(_mm256_sub_pd(x, e0), d));
            let curve = _mm256_sub_pd(num(3.0), _mm256_mul_pd(num(2.0), t));
            let soft = _mm256_mul_pd(_mm256_mul_pd(t, t), curve);
            let hard = _mm256_andnot_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(x, e0), num(1.0));
            let zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(d, _mm256_setzero_pd());
            _mm256_blendv_pd(soft, hard, zero)
        };
        let gy = local(_mm256_sub_pd(num(l.py_cs), _mm256_mul_pd(px, num(l.sn))));
        if SHAPE == LINE {
            return smoothstep(gy);
        }
        let gx = local(_mm256_add_pd(_mm256_mul_pd(px, num(l.cs)), num(l.py_sn)));
        match SHAPE {
            CROSS => _mm256_min_pd(smoothstep(gx), smoothstep(gy)),
            SQUARE => smoothstep(_mm256_max_pd(gx, gy)),
            _ => {
                let sum = _mm256_add_pd(_mm256_mul_pd(gx, gx), _mm256_mul_pd(gy, gy));
                smoothstep(_mm256_sqrt_pd(sum))
            }
        }
    }

    /// Four `[f64; 2]` as two registers.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pairs(p: [&[f64; 2]; 4]) -> [__m256d; 2] {
        // SAFETY: two values each.
        let [a, b, c, d] = p.map(|p| unsafe { _mm_loadu_pd(p.as_ptr()) });
        let (ac, bd) = (_mm256_set_m128d(c, a), _mm256_set_m128d(d, b));
        [_mm256_unpacklo_pd(ac, bd), _mm256_unpackhi_pd(ac, bd)]
    }

    /// Start and width of the edge for four tones; the shape's size as in
    /// `Screen::screen`, with the special tones as in `Press::edges`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn edge<const SHAPE: i32>(p: &Press, value: __m256d) -> [__m256d; 2] {
        let num = |v: f64| _mm256_set1_pd(v);
        let area = _mm256_sub_pd(num(1.0), clamp01(value));
        let t = match SHAPE {
            LINE => _mm256_mul_pd(area, num(0.5)),
            CROSS => {
                let left = _mm256_sqrt_pd(_mm256_sub_pd(num(1.0), area));
                _mm256_mul_pd(_mm256_sub_pd(num(1.0), left), num(0.5))
            }
            SQUARE => _mm256_mul_pd(_mm256_sqrt_pd(area), num(0.5)),
            _ => {
                let s = _mm256_mul_pd(area, num(LUT as f64));
                let i = _mm256_cvttpd_epi32(s);
                let f = _mm256_sub_pd(s, _mm256_cvtepi32_pd(i));
                let (lo, hi) = (
                    _mm_cvtsi128_si64(i) as u64,
                    _mm_extract_epi64::<1>(i) as u64,
                );
                let at = |i: u64| &p.rad[i as usize & 127];
                let [r, step] = pairs([at(lo), at(lo >> 32), at(hi), at(hi >> 32)]);
                _mm256_add_pd(r, _mm256_mul_pd(step, f))
            }
        };
        let soft = num(p.screens[0].soft);
        let e0 = _mm256_sub_pd(t, soft);
        let d = _mm256_sub_pd(_mm256_add_pd(t, soft), e0);
        let paper = _mm256_cmp_pd::<_CMP_LE_OQ>(area, _mm256_setzero_pd());
        let ink = _mm256_cmp_pd::<_CMP_GE_OQ>(area, num(1.0));
        let e0 = _mm256_blendv_pd(e0, num(f64::NEG_INFINITY), paper);
        let e0 = _mm256_blendv_pd(e0, num(f64::INFINITY), ink);
        [e0, _mm256_blendv_pd(d, num(1.0), _mm256_or_pd(paper, ink))]
    }

    /// Eight pixels from centre `px` on, the edges in two halves.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn both<const SHAPE: i32>(l: &Line, px: f64, edges: [[__m256d; 2]; 2]) -> __m256 {
        let px = _mm256_set1_pd(px);
        let lo = _mm256_add_pd(px, _mm256_setr_pd(0.0, 1.0, 2.0, 3.0));
        let hi = _mm256_add_pd(px, _mm256_setr_pd(4.0, 5.0, 6.0, 7.0));
        _mm256_set_m128(
            _mm256_cvtpd_ps(screen::<SHAPE>(l, hi, edges[1])),
            _mm256_cvtpd_ps(screen::<SHAPE>(l, lo, edges[0])),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn tones<const SHAPE: i32>(p: &Press, l: &Line, px: f64, v: __m256) -> __m256 {
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
        both::<SHAPE>(l, px, [edge::<SHAPE>(p, lo), edge::<SHAPE>(p, hi)])
    }

    /// The Ink and Paper colours mixed by the screen of the luminance.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn inked<const SHAPE: i32>(p: &Press, l: &Line, px: f64, c: [__m256; 3]) -> [__m256; 3] {
        let [r, g, b]: [__m256; 3] =
            std::array::from_fn(|k| _mm256_mul_ps(c[k], _mm256_set1_ps(LUMA_WEIGHTS[k])));
        let luma = _mm256_add_ps(_mm256_add_ps(r, g), b);
        let f = tones::<SHAPE>(p, l, px, luma);
        std::array::from_fn(|k| {
            let (ink, paper) = (p.settings.ink[k], p.settings.paper[k]);
            let step = _mm256_mul_ps(_mm256_set1_ps(paper - ink), f);
            _mm256_add_ps(_mm256_set1_ps(ink), step)
        })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn fade(from: __m256, to: __m256, amount: f32) -> __m256 {
        let step = _mm256_mul_ps(_mm256_sub_ps(to, from), _mm256_set1_ps(amount));
        _mm256_add_ps(from, step)
    }

    /// [`super::render_pixel`] of clean pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pixels<const SHAPE: i32, const RGB: bool>(
        p: &Press,
        lines: &[Line; 3],
        px: f64,
        [r, g, b, a]: Px,
    ) -> Px {
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_set1_ps(ALPHA_EPSILON));
        let orig = [r, g, b].map(|c| _mm256_mul_ps(c, a));
        let straight = orig.map(|c| _mm256_and_ps(_mm256_div_ps(c, a), some));
        let rgb = if RGB {
            std::array::from_fn(|k| tones::<SHAPE>(p, &lines[k], px, straight[k]))
        } else {
            inked::<SHAPE>(p, &lines[0], px, straight)
        };
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
        let [r, g, b] = std::array::from_fn(|k| {
            let mut c = _mm256_mul_ps(rgb[k], a);
            if p.settings.amount < 1.0 {
                c = fade(orig[k], c, p.settings.amount);
            }
            _mm256_and_ps(_mm256_div_ps(c, a), some)
        });
        [r, g, b, a]
    }

    /// The same for opaque bytes: nothing to divide by, and in RGB mode
    /// every channel's edge comes from the table.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn opaque<const SHAPE: i32, const RGB: bool>(
        p: &Press,
        lines: &[Line; 3],
        px: f64,
        bytes: __m256i,
    ) -> __m256i {
        let [r, g, b, a] = decode(bytes, true);
        let orig = [r, g, b];
        let mut rgb = if RGB {
            let mut at = [0u8; 32];
            // SAFETY: 32 bytes.
            unsafe { _mm256_storeu_si256(at.as_mut_ptr().cast(), bytes) };
            std::array::from_fn(|k| {
                let four = |i: usize| {
                    pairs(std::array::from_fn(|j| {
                        &p.edges[at[4 * (i + j) + 2 - k] as usize]
                    }))
                };
                both::<SHAPE>(&lines[k], px, [four(0), four(4)])
            })
        } else {
            inked::<SHAPE>(p, &lines[0], px, orig)
        };
        if p.settings.amount < 1.0 {
            rgb = std::array::from_fn(|k| fade(orig[k], rgb[k], p.settings.amount));
        }
        encode([rgb[0], rgb[1], rgb[2], a], true)
    }

    /// Runs `$row::<SHAPE, RGB>` for the settings: one loop for each.
    macro_rules! per_screen {
        ($s:expr, $row:ident $args:tt) => {
            match ($s.shape, $s.channel) {
                (Shape::Dot, Channel::Luminance) => $row::<DOT, false> $args,
                (Shape::Line, Channel::Luminance) => $row::<LINE, false> $args,
                (Shape::Cross, Channel::Luminance) => $row::<CROSS, false> $args,
                (Shape::Square, Channel::Luminance) => $row::<SQUARE, false> $args,
                (Shape::Dot, Channel::Rgb) => $row::<DOT, true> $args,
                (Shape::Line, Channel::Rgb) => $row::<LINE, true> $args,
                (Shape::Cross, Channel::Rgb) => $row::<CROSS, true> $args,
                (Shape::Square, Channel::Rgb) => $row::<SQUARE, true> $args,
            }
        };
    }

    #[target_feature(enable = "avx2")]
    pub fn row_bgra8(p: &Press, lx: f64, ly: f64, src: &[u8], dst: &mut [u8]) {
        let Some(quick) = &p.quick else {
            return per_screen!(p.settings, bytes(p, lx, ly, src, dst));
        };
        let same = |c: [f32; 3]| c[0] == c[1] && c[0] == c[2];
        let grey = same(p.settings.ink) && same(p.settings.paper);
        if p.settings.amount < 1.0 {
            per_screen!(p.settings, quick_mixed(p, quick, lx, ly, src, dst));
        } else if grey && p.settings.channel == Channel::Luminance {
            per_screen!(p.settings, quick_grey(p, quick, lx, ly, src, dst));
        } else {
            per_screen!(p.settings, quick_plain(p, quick, lx, ly, src, dst));
        }
    }

    #[target_feature(enable = "avx2")]
    fn bytes<const SHAPE: i32, const RGB: bool>(
        p: &Press,
        lx: f64,
        ly: f64,
        src: &[u8],
        dst: &mut [u8],
    ) {
        let lines = p.screens.each_ref().map(|s| Line::new(s, ly));
        let alpha = _mm256_set1_epi32(0xff00_0000u32 as i32);
        map_bgra8(src, dst, |x, v| {
            let px = lx + x as f64;
            if _mm256_testc_si256(v, alpha) == 1 {
                opaque::<SHAPE, RGB>(p, &lines, px, v)
            } else if _mm256_testz_si256(v, alpha) == 1 {
                _mm256_setzero_si256()
            } else {
                encode(pixels::<SHAPE, RGB>(p, &lines, px, decode(v, false)), false)
            }
        });
    }

    /// The positions of eight pixels in the cells of one screen: distances
    /// from the middle, as signed fractions of 2^32 which wrap at the cell's
    /// border.
    #[derive(Clone, Copy)]
    struct Phases {
        x: __m256i,
        y: __m256i,
        dx: __m256i,
        dy: __m256i,
    }

    /// Pixels between two exact positions; the phases' error grows by up to
    /// 2^-32 cells per step.
    const SPAN: usize = 256;

    impl Phases {
        /// From the pixel centre `px` on.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn new(l: &Line, px: f64) -> Self {
            // From positions in cells; truncating a u64 wraps it.
            let turn = |v: f64| ((v - v.floor()) * (1u64 << 32) as f64) as u64 as i32;
            let steps = |v: f64| {
                let k = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                _mm256_mullo_epi32(k, _mm256_set1_epi32(turn(v)))
            };
            let (right, down) = (l.cs * l.inv_cell, -l.sn * l.inv_cell);
            let x = (px * l.cs + l.py_sn) * l.inv_cell - 0.5;
            let y = (l.py_cs - px * l.sn) * l.inv_cell - 0.5;
            Self {
                x: _mm256_add_epi32(_mm256_set1_epi32(turn(x)), steps(right)),
                y: _mm256_add_epi32(_mm256_set1_epi32(turn(y)), steps(down)),
                dx: _mm256_set1_epi32(turn(8.0 * right)),
                dy: _mm256_set1_epi32(turn(8.0 * down)),
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn step(&mut self) {
            self.x = _mm256_add_epi32(self.x, self.dx);
            self.y = _mm256_add_epi32(self.y, self.dy);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn abs(v: __m256) -> __m256 {
        _mm256_andnot_ps(_mm256_set1_ps(-0.0), v)
    }

    /// `screen` in f32 given the start of each pixel's edge, and where the
    /// pixel may be on the edge.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn quick_screen<const SHAPE: i32>(q: &Quick, at: &Phases, start: __m256) -> (__m256, __m256) {
        let num = |v: f32| _mm256_set1_ps(v);
        let local =
            |v: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(v), num(1.0 / (1u64 << 32) as f32));
        let y = local(at.y);
        let g = match SHAPE {
            LINE => abs(y),
            // The smaller of the two steps is that of the smaller distance.
            CROSS => _mm256_min_ps(abs(local(at.x)), abs(y)),
            SQUARE => _mm256_max_ps(abs(local(at.x)), abs(y)),
            _ => {
                let x = local(at.x);
                _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(x, x), _mm256_mul_ps(y, y)))
            }
        };
        let t = _mm256_mul_ps(_mm256_sub_ps(g, start), num(q.inv));
        let off = abs(_mm256_sub_ps(t, num(0.5)));
        let edge = _mm256_cmp_ps::<_CMP_LE_OQ>(off, num(0.5 + q.margin));
        let t = _mm256_min_ps(_mm256_max_ps(t, _mm256_setzero_ps()), num(1.0));
        let curve = _mm256_sub_ps(num(3.0), _mm256_mul_ps(num(2.0), t));
        (_mm256_mul_ps(_mm256_mul_ps(t, t), curve), edge)
    }

    /// The start of the edge for the luminance of opaque pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn quick_start<const SHAPE: i32>(q: &Quick, px: __m256i, [r, g, b]: [__m256; 3]) -> __m256 {
        let num = |v: f32| _mm256_set1_ps(v);
        let part = |c: __m256, k: usize| _mm256_mul_ps(c, num(LUMA_WEIGHTS[k]));
        let tone = _mm256_add_ps(_mm256_add_ps(part(r, 0), part(g, 1)), part(b, 2));
        // Of white it may be negative.
        let area = _mm256_max_ps(_mm256_sub_ps(num(1.0), tone), _mm256_setzero_ps());
        let size = match SHAPE {
            LINE => _mm256_mul_ps(area, num(0.5)),
            CROSS => _mm256_sub_ps(num(0.5), _mm256_mul_ps(_mm256_sqrt_ps(tone), num(0.5))),
            SQUARE => _mm256_mul_ps(_mm256_sqrt_ps(area), num(0.5)),
            _ => {
                let at = _mm256_mul_ps(area, num(LUT as f32));
                let i = _mm256_cvttps_epi32(at);
                let f = _mm256_sub_ps(at, _mm256_cvtepi32_ps(i));
                let mut index = [0u32; 8];
                // SAFETY: eight values, then two of each pair.
                let pair = |i: u32| unsafe {
                    _mm_castpd_ps(_mm_load_sd(q.rad[i as usize & 127].as_ptr().cast()))
                };
                unsafe { _mm256_storeu_si256(index.as_mut_ptr().cast(), i) };
                let four = |k: usize| {
                    let (a, b) = (index[k], index[k + 1]);
                    let (c, d) = (index[k + 4], index[k + 5]);
                    let lo = _mm_unpacklo_ps(pair(a), pair(b));
                    _mm256_set_m128(_mm_unpacklo_ps(pair(c), pair(d)), lo)
                };
                let (lo, hi) = (_mm256_castps_pd(four(0)), _mm256_castps_pd(four(2)));
                let r = _mm256_castpd_ps(_mm256_unpacklo_pd(lo, hi));
                let step = _mm256_castpd_ps(_mm256_unpackhi_pd(lo, hi));
                _mm256_add_ps(r, _mm256_mul_ps(step, f))
            }
        };
        let start = _mm256_sub_ps(size, num(q.half));
        // White and black are at the ends of the ramp, where it jumps.
        let is = |c: i32| _mm256_castsi256_ps(_mm256_cmpeq_epi32(px, _mm256_set1_epi32(c)));
        let start = _mm256_blendv_ps(start, num(q.white), is(-1));
        _mm256_blendv_ps(start, num(q.black), is(0xff00_0000u32 as i32))
    }

    /// Entries of a table for eight bytes, each the lowest of `step` bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lookup(table: &[f32; 256], bytes: &[u8; 32], first: usize) -> __m256 {
        let at = |i: usize| table[bytes[4 * i + first] as usize];
        _mm256_setr_ps(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7))
    }

    #[target_feature(enable = "avx2")]
    fn quick_mixed<const SHAPE: i32, const RGB: bool>(
        p: &Press,
        q: &Quick,
        lx: f64,
        ly: f64,
        src: &[u8],
        dst: &mut [u8],
    ) {
        quick_bytes::<SHAPE, RGB, true, false>(p, q, lx, ly, src, dst);
    }

    #[target_feature(enable = "avx2")]
    fn quick_plain<const SHAPE: i32, const RGB: bool>(
        p: &Press,
        q: &Quick,
        lx: f64,
        ly: f64,
        src: &[u8],
        dst: &mut [u8],
    ) {
        quick_bytes::<SHAPE, RGB, false, false>(p, q, lx, ly, src, dst);
    }

    #[target_feature(enable = "avx2")]
    fn quick_grey<const SHAPE: i32, const RGB: bool>(
        p: &Press,
        q: &Quick,
        lx: f64,
        ly: f64,
        src: &[u8],
        dst: &mut [u8],
    ) {
        quick_bytes::<SHAPE, RGB, false, true>(p, q, lx, ly, src, dst);
    }

    /// A row in f32 where that decides every byte (see [`Quick`]). `MIXED`:
    /// Amount below 1. `GREY`: Luminance mode with ink and paper without
    /// colour.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn quick_bytes<const SHAPE: i32, const RGB: bool, const MIXED: bool, const GREY: bool>(
        p: &Press,
        q: &Quick,
        lx: f64,
        ly: f64,
        src: &[u8],
        dst: &mut [u8],
    ) {
        let num = |v: f32| _mm256_set1_ps(v);
        let lines = p.screens.each_ref().map(|s| Line::new(s, ly));
        let alpha = _mm256_set1_epi32(0xff00_0000u32 as i32);
        let screens = if RGB { 3 } else { 1 };
        // Groups for the exact formula.
        let mut redo = [0u32; SPAN / 8];
        for (i, (src, dst)) in src
            .chunks(SPAN * 4)
            .zip(dst.chunks_mut(SPAN * 4))
            .enumerate()
        {
            let lx = lx + (i * SPAN) as f64;
            let mut at = lines.each_ref().map(|l| Phases::new(l, lx));
            let mut count = 0;
            let mut again = |x: usize| {
                redo[count] = x as u32;
                count += 1;
            };
            map_bgra8(src, dst, |x, px| {
                let here = at;
                at[..screens].iter_mut().for_each(|a| a.step());
                if _mm256_testc_si256(px, alpha) == 0 {
                    if _mm256_testz_si256(px, alpha) == 0 {
                        again(x);
                    }
                    return _mm256_setzero_si256();
                }
                let mut own = [_mm256_setzero_ps(); 3];
                if !RGB || MIXED {
                    let [r, g, b, _] = decode(px, true);
                    own = [r, g, b];
                }
                let mut cover = [(_mm256_setzero_ps(), _mm256_setzero_ps()); 3];
                if RGB {
                    let mut bytes = [0u8; 32];
                    // SAFETY: 32 bytes.
                    unsafe { _mm256_storeu_si256(bytes.as_mut_ptr().cast(), px) };
                    cover = std::array::from_fn(|k| {
                        let start = lookup(&q.starts, &bytes, 2 - k);
                        quick_screen::<SHAPE>(q, &here[k], start)
                    });
                } else {
                    let start = quick_start::<SHAPE>(q, px, own);
                    cover[0] = quick_screen::<SHAPE>(q, &here[0], start);
                }
                let mut unsure = _mm256_setzero_ps();
                let mut byte = |k: usize| {
                    let (f, edge) = cover[if RGB { k } else { 0 }];
                    // From here on the operations of `render_pixel`.
                    let mut v = f;
                    if !RGB {
                        let (ink, paper) = (p.settings.ink[k], p.settings.paper[k]);
                        v = _mm256_add_ps(num(ink), _mm256_mul_ps(num(paper - ink), f));
                    }
                    if MIXED {
                        v = fade(own[k], v, p.settings.amount);
                    }
                    let v = _mm256_add_ps(_mm256_mul_ps(v, num(255.0)), num(0.5));
                    let whole = _mm256_cvttps_epi32(v);
                    let rest = _mm256_sub_ps(v, _mm256_cvtepi32_ps(whole));
                    let off = abs(_mm256_sub_ps(rest, num(0.5)));
                    let close = _mm256_cmp_ps::<_CMP_GT_OQ>(off, num(0.5 - q.near));
                    unsure = _mm256_or_ps(unsure, _mm256_and_ps(close, edge));
                    whole
                };
                let rgb = if GREY {
                    _mm256_mullo_epi32(byte(0), _mm256_set1_epi32(0x0001_0101))
                } else {
                    let (r, g, b) = (byte(0), byte(1), byte(2));
                    let bg = _mm256_or_si256(b, _mm256_slli_epi32::<8>(g));
                    _mm256_or_si256(bg, _mm256_slli_epi32::<16>(r))
                };
                if _mm256_testz_ps(unsure, unsure) == 0 {
                    again(x);
                }
                _mm256_or_si256(rgb, alpha)
            });
            for x in &redo[..count] {
                let x = *x as usize;
                let group = 4 * x..src.len().min(4 * x + 32);
                let lx = lx + x as f64;
                bytes::<SHAPE, RGB>(p, lx, ly, &src[group.clone()], &mut dst[group]);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub fn row(p: &Press, lx: f64, ly: f64, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
        per_screen!(p.settings, floats(p, lx, ly, src, dst));
    }

    #[target_feature(enable = "avx2")]
    fn floats<const SHAPE: i32, const RGB: bool>(
        p: &Press,
        lx: f64,
        ly: f64,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
    ) {
        let lines = p.screens.each_ref().map(|s| Line::new(s, ly));
        map_floats(src, dst, |x, v| {
            pixels::<SHAPE, RGB>(p, &lines, lx + x as f64, clean(v))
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

    const SHAPES: [Shape; 4] = [Shape::Dot, Shape::Line, Shape::Cross, Shape::Square];

    // The original's test_math.cpp, sections 1-10, ported.

    #[test]
    fn clipped_disc_area() {
        assert!(near(disc_area_in_cell(0.0), 0.0, 1e-12));
        // Below r = 1/2 it is just the circle.
        assert!(near(
            disc_area_in_cell(0.25),
            std::f64::consts::PI / 16.0,
            1e-12
        ));
        assert!(near(
            disc_area_in_cell(0.5),
            std::f64::consts::PI / 4.0,
            1e-12
        ));
        // At the half diagonal the disc covers the whole cell.
        assert!(near(disc_area_in_cell(R_MAX), 1.0, 1e-12));
        assert_eq!(disc_area_in_cell(2.0), 1.0);
        // Strictly increasing, which is what the bisection relies on.
        let mut prev = -1.0;
        for i in 0..=400 {
            let a = disc_area_in_cell(i as f64 / 400.0 * R_MAX);
            assert!(a >= prev - 1e-12, "i={i}");
            prev = a;
        }
    }

    #[test]
    fn radius_solver_round_trips() {
        let mut worst = 0.0f64;
        for i in 0..=200 {
            let a = i as f64 / 200.0;
            let back = disc_area_in_cell(disc_radius_for_area(a));
            worst = worst.max((back - a).abs());
        }
        // The original asserts < 1e-4 in f32; f64 bisection is
        // far tighter.
        assert!(worst < 1e-9, "worst inversion error {worst:e}");
    }

    #[test]
    fn extremes_are_flat() {
        for shape in SHAPES {
            let h = Screen::new(shape, 12.0, 22.5, 1.0);
            for i in 0..50 {
                let (px, py) = (i as f64 * 1.7, i as f64 * 2.9);
                assert_eq!(h.screen(px, py, 1.0), 1.0, "{shape:?}");
                assert_eq!(h.screen(px, py, 0.0), 0.0, "{shape:?}");
                // Out-of-range 32 bpc values must not tear the screen open.
                assert_eq!(h.screen(px, py, 4.0), 1.0, "{shape:?}");
                assert_eq!(h.screen(px, py, -2.0), 0.0, "{shape:?}");
            }
        }
    }

    #[test]
    fn screen_output_range() {
        for shape in SHAPES {
            let h = Screen::new(shape, 9.0, 15.0, 1.0);
            for i in 0..3000 {
                let px = (rand2(i, 1) - 0.5) * 800.0;
                let py = (rand2(i, 2) - 0.5) * 800.0;
                let o = h.screen(px, py, rand2(i, 3));
                assert!((0.0..=1.0).contains(&o), "{shape:?} i={i}");
                assert!(o.is_finite());
            }
        }
    }

    /// Mean ink-free fraction over one cell, sampled on an NxN
    /// grid (the original's `cell_mean`).
    fn cell_mean(h: &Screen, cell: f64, value: f64, n: usize) -> f64 {
        let mut sum = 0.0f64;
        for j in 0..n {
            for i in 0..n {
                let px = (i as f64 + 0.5) / n as f64 * cell;
                let py = (j as f64 + 0.5) / n as f64 * cell;
                sum += h.screen(px, py, value);
            }
        }
        sum / (n * n) as f64
    }

    #[test]
    fn cell_mean_tracks_the_input_tone() {
        // THE headline property: the average of a screened cell
        // equals the tone it replaced, or midtones drift. This
        // is what the area-exact dot geometry buys.
        for shape in SHAPES {
            // A large cell and no rotation so the sampling grid
            // resolves the shape; softness small so the edge is
            // nearly hard.
            let h = Screen::new(shape, 64.0, 0.0, 0.5);
            let mut worst = 0.0f64;
            for i in 1..20 {
                let v = i as f64 / 20.0;
                let d = (cell_mean(&h, 64.0, v, 128) - v).abs();
                worst = worst.max(d);
            }
            // 2% of full scale (the original's bound): below an
            // 8 bpc eye's tolerance, and far tighter than the
            // ~15% error a naive sqrt(value) radius produces.
            assert!(worst < 0.02, "{shape:?}: worst tone error {worst}");
        }
    }

    #[test]
    fn naive_radius_would_fail_the_tone_test() {
        // Guard the guard: a disc sized by the naive
        // r = sqrt(area/pi) (no corner clipping) must NOT meet
        // the 2% bound at dark tones, proving the tone test can
        // actually catch a wrong dot geometry.
        let h = Screen::new(Shape::Dot, 64.0, 0.0, 0.5);
        let v = 0.1f64;
        let area = 1.0 - v;
        // Ink fraction of the naive disc, integrated the same way.
        let mut sum = 0.0f64;
        let n = 128usize;
        let r_naive = (area / std::f64::consts::PI).sqrt();
        for j in 0..n {
            for i in 0..n {
                let px = (i as f64 + 0.5) / n as f64 * 64.0;
                let py = (j as f64 + 0.5) / n as f64 * 64.0;
                let (gx, gy) = h.cell(px, py);
                let d = (gx * gx + gy * gy).sqrt();
                sum += smoothstep(r_naive - h.soft, r_naive + h.soft, d);
            }
        }
        let mean = sum / (n * n) as f64;
        assert!((mean - v).abs() > 0.02, "naive mean {mean} vs tone {v}");
        // And the real table passes at the same tone.
        assert!((cell_mean(&h, 64.0, v, 128) - v).abs() < 0.02);
    }

    #[test]
    fn screen_is_monotonic_in_value() {
        for shape in SHAPES {
            let h = Screen::new(shape, 20.0, 30.0, 1.0);
            for p in 0..40 {
                let px = rand2(p, 7) * 200.0;
                let py = rand2(p, 8) * 200.0;
                let mut prev = -1.0;
                for i in 0..=100 {
                    let o = h.screen(px, py, i as f64 / 100.0);
                    assert!(o >= prev - 1e-9, "{shape:?}");
                    prev = o;
                }
            }
        }
    }

    #[test]
    fn screen_is_periodic_in_the_cell() {
        for shape in SHAPES {
            // Angle 0 so a whole-cell step in x/y is also a
            // whole-cell step in the rotated frame.
            let h = Screen::new(shape, 16.0, 0.0, 1.0);
            for i in 0..200 {
                let px = rand2(i, 11) * 100.0;
                let py = rand2(i, 12) * 100.0;
                assert!(near(
                    h.screen(px, py, 0.35),
                    h.screen(px + 16.0, py, 0.35),
                    1e-9
                ));
                assert!(near(
                    h.screen(px, py, 0.35),
                    h.screen(px, py + 16.0, 0.35),
                    1e-9
                ));
            }
        }
    }

    #[test]
    fn rotation_actually_rotates_and_cancels() {
        let a = Screen::new(Shape::Line, 20.0, 0.0, 1.0);
        let b = Screen::new(Shape::Line, 20.0, 45.0, 1.0);
        let mut differ = 0;
        for i in 0..400 {
            let px = rand2(i, 21) * 200.0;
            let py = rand2(i, 22) * 200.0;
            if (a.screen(px, py, 0.5) - b.screen(px, py, 0.5)).abs() > 0.5 {
                differ += 1;
            }
        }
        assert!(differ > 40, "a 45 degree screen is visibly different");

        // Rotating the screen by A and the sample point by -A
        // must cancel.
        let ang = 30.0f64;
        let r = Screen::new(Shape::Dot, 18.0, ang, 1.0);
        let z = Screen::new(Shape::Dot, 18.0, 0.0, 1.0);
        let rad = ae_detmath::to_radians(ang);
        let (sn, cs) = ae_detmath::sin_cos(rad);
        for i in 0..200 {
            let px = rand2(i, 31) * 150.0;
            let py = rand2(i, 32) * 150.0;
            let qx = px * cs + py * sn;
            let qy = -px * sn + py * cs;
            assert!(
                near(r.screen(px, py, 0.4), z.screen(qx, qy, 0.4), 1e-9),
                "i={i}"
            );
        }
    }

    #[test]
    fn clamping_and_hard_edge() {
        let h = Screen::new(Shape::Dot, 0.0, 0.0, 0.0);
        assert!(h.inv_cell <= 1.0, "cell size floored to 1 px");
        assert_eq!(h.soft, 0.0, "zero softness is kept, not floored");
        for i in 0..100 {
            assert!(h.screen(i as f64, i as f64, 0.5).is_finite());
        }

        // Softness 0 must give a hard edge, not a division by
        // zero: every sample is exactly paper or exactly ink.
        let hard = Screen::new(Shape::Dot, 16.0, 0.0, 0.0);
        assert_eq!(hard.soft, 0.0);
        for i in 0..400 {
            let o = hard.screen(rand2(i, 71) * 200.0, rand2(i, 72) * 200.0, 0.5);
            assert!(o.is_finite());
            assert!(o == 0.0 || o == 1.0, "o={o}");
        }
        // ...and a positive softness must actually produce
        // partial coverage, or the parameter would do nothing.
        let smooth = Screen::new(Shape::Dot, 16.0, 0.0, 2.0);
        let mut partial = 0;
        for i in 0..400 {
            let o = smooth.screen(rand2(i, 71) * 200.0, rand2(i, 72) * 200.0, 0.5);
            if o > 0.001 && o < 0.999 {
                partial += 1;
            }
        }
        assert!(partial > 0, "positive softness antialiases the edge");
    }

    #[test]
    fn screen_is_deterministic() {
        for shape in SHAPES {
            let a = Screen::new(shape, 14.0, 12.5, 1.0);
            let b = Screen::new(shape, 14.0, 12.5, 1.0);
            for i in 0..300 {
                let px = rand2(i, 51) * 300.0;
                let py = rand2(i, 52) * 300.0;
                assert_eq!(a.screen(px, py, 0.45), b.screen(px, py, 0.45));
            }
        }
    }

    // Render-level property tests.

    #[test]
    fn defaults_are_the_originals() {
        let d = Settings::default();
        assert_eq!(d.shape, Shape::Dot);
        assert_eq!(d.cell, 8.0);
        assert_eq!(d.angle, 45.0);
        assert_eq!(d.soft, 1.0);
        assert_eq!(d.channel, Channel::Luminance);
        assert_eq!(d.ink, [0.0, 0.0, 0.0]);
        assert_eq!(d.paper, [1.0, 1.0, 1.0]);
        assert_eq!(d.amount, 1.0);
        assert_eq!(Shape::LABELS, ["Dot", "Line", "Cross", "Square"]);
        assert_eq!(Channel::LABELS, ["Luminance", "RGB"]);
        assert_eq!(Shape::from_popup(1), Shape::Dot);
        assert_eq!(Shape::from_popup(2), Shape::Line);
        assert_eq!(Shape::from_popup(3), Shape::Cross);
        assert_eq!(Shape::from_popup(4), Shape::Square);
        // Unknown shapes fall back to Dot, as in the original's
        // switch default arm.
        assert_eq!(Shape::from_popup(999), Shape::Dot);
        assert_eq!(Shape::from_popup(0), Shape::Dot);
        assert_eq!(Channel::from_popup(2), Channel::Rgb);
        assert_eq!(Channel::from_popup(7), Channel::Luminance);
        assert_eq!(RGB_ANGLE_OFFSETS, [0.0, 30.0, 60.0]);
        assert_eq!(LUMA_WEIGHTS, [0.2126, 0.7152, 0.0722]);
    }

    #[test]
    fn widened_range_ends_render_finite() {
        let img = Image::new(
            16,
            12,
            (0..192)
                .map(|i| [i as f32 / 192.0, 0.5, 1.0 - i as f32 / 192.0, 1.0])
                .collect(),
        );
        for (cell, soft) in [(MAX_CELL, MAX_SOFT), (MIN_CELL, MAX_SOFT), (MAX_CELL, 0.0)] {
            let out = render(
                Settings {
                    cell,
                    soft,
                    ..Settings::default()
                },
                &img,
            );
            assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            cell: 0.0,
            soft: -3.0,
            amount: 7.0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.cell, MIN_CELL);
        assert_eq!(s.soft, 0.0);
        assert_eq!(s.amount, MAX_AMOUNT);
        let s = Settings {
            cell: f32::NAN,
            angle: f32::INFINITY,
            soft: f32::NAN,
            amount: f32::NAN,
            ink: [f32::NAN, 0.0, 0.0],
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.cell, 8.0);
        assert_eq!(s.angle, 45.0);
        assert_eq!(s.soft, 0.0);
        assert_eq!(s.amount, 1.0);
        assert_eq!(s.ink, [0.0, 0.0, 0.0]);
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
    fn flat_tones_hit_the_endpoints() {
        // Luma mode: flat black is solid ink everywhere, flat
        // white is bare paper everywhere, at any position.
        let black = render(
            Settings::default(),
            &image(24, 18, |_, _| [0.0, 0.0, 0.0, 1.0]),
        );
        assert!(black.pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 1.0]));
        let white = render(
            Settings::default(),
            &image(24, 18, |_, _| [1.0, 1.0, 1.0, 1.0]),
        );
        assert!(white.pixels.iter().all(|p| *p == [1.0, 1.0, 1.0, 1.0]));
        // Custom ink/paper colours are honoured exactly.
        let s = Settings {
            ink: [0.1, 0.2, 0.3],
            paper: [0.9, 0.8, 0.7],
            ..Settings::default()
        };
        let out = render(s, &image(8, 8, |_, _| [0.0, 0.0, 0.0, 1.0]));
        assert!(out.pixels.iter().all(|p| *p == [0.1, 0.2, 0.3, 1.0]));
        let out = render(s, &image(8, 8, |_, _| [1.0, 1.0, 1.0, 1.0]));
        assert!(out.pixels.iter().all(|p| *p == [0.9, 0.8, 0.7, 1.0]));
        // RGB mode: flat black/white screen to themselves.
        let s = Settings {
            channel: Channel::Rgb,
            ..Settings::default()
        };
        let out = render(s, &image(16, 16, |_, _| [0.0, 0.0, 0.0, 1.0]));
        assert!(out.pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 1.0]));
        let out = render(s, &image(16, 16, |_, _| [1.0, 1.0, 1.0, 1.0]));
        assert!(out.pixels.iter().all(|p| *p == [1.0, 1.0, 1.0, 1.0]));
    }

    #[test]
    fn alpha_is_never_touched_and_transparent_is_zero() {
        let img = image(23, 19, |x, y| {
            let v = ((x * 11 + y * 5) % 9) as f32 / 8.0;
            [v, 0.4, 0.9, ((x + y) % 5) as f32 * 0.25]
        });
        for s in [
            Settings::default(),
            Settings {
                channel: Channel::Rgb,
                shape: Shape::Cross,
                ..Settings::default()
            },
        ] {
            let out = render(s, &img);
            for (p, q) in out.pixels.iter().zip(&img.pixels) {
                assert_eq!(p[3], q[3], "{s:?}");
                if q[3] == 0.0 {
                    assert_eq!(&p[..3], &[0.0, 0.0, 0.0], "{s:?}");
                }
            }
        }
    }

    #[test]
    fn semi_transparent_colour_is_read_unpremultiplied() {
        // A 50%-alpha white pixel has luminance 1 (its colour is
        // white), so Luma mode puts it on paper, not halfway
        // down — the false-halo bug the original's unpremultiply
        // prevents. A 50%-alpha black pixel inks solid.
        let img = image(4, 4, |_, _| [1.0, 1.0, 1.0, 0.5]);
        let out = render(Settings::default(), &img);
        assert!(out.pixels.iter().all(|p| *p == [1.0, 1.0, 1.0, 0.5]));
        let img = image(4, 4, |_, _| [0.0, 0.0, 0.0, 0.5]);
        let out = render(Settings::default(), &img);
        assert!(out.pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.5]));
    }

    #[test]
    fn rgb_mode_screens_channels_on_different_angles() {
        // Mid grey in RGB mode: each channel is screened by its
        // own rotated screen, so across a frame the three
        // channels must sometimes disagree (in Luma mode they
        // never do — one fraction drives all three).
        let img = image(64, 64, |_, _| [0.5, 0.5, 0.5, 1.0]);
        let out = render(
            Settings {
                channel: Channel::Rgb,
                angle: 0.0,
                ..Settings::default()
            },
            &img,
        );
        let mut disagree = 0;
        for p in &out.pixels {
            assert!((0.0..=1.0).contains(&p[0]));
            if p[0] != p[1] || p[1] != p[2] {
                disagree += 1;
            }
        }
        assert!(disagree > 100, "disagree={disagree}");
        let out = render(
            Settings {
                angle: 0.0,
                ..Settings::default()
            },
            &img,
        );
        // Luma mode with black ink / white paper on a grey input:
        // neutral in, neutral out.
        assert!(out.pixels.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
    }

    #[test]
    fn rendered_mean_tracks_the_tone() {
        // The tone-reproduction property end to end: a flat
        // mid-grey frame, screened in Luma mode with a hard-ish
        // edge, averages back to (nearly) the grey it replaced.
        // Conditions mirror the original's tone test (64 px
        // cells, 0.5 px softness): at small cells the pixel grid
        // itself quantises the thin bars, which is sampling, not
        // tone error.
        for shape in SHAPES {
            let s = Settings {
                shape,
                cell: 64.0,
                angle: 0.0,
                soft: 0.5,
                ..Settings::default()
            };
            let out = render(s, &image(256, 256, |_, _| [0.5, 0.5, 0.5, 1.0]));
            let mean =
                out.pixels.iter().map(|p| p[0] as f64).sum::<f64>() / out.pixels.len() as f64;
            assert!((mean - 0.5).abs() < 0.02, "{shape:?}: mean {mean}");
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
                channel: Channel::Rgb,
                shape: Shape::Square,
                angle: 15.0,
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
            shape: Shape::Cross,
            angle: 30.0,
            cell: 7.0,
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
        // A partial checkout whose buffer starts at (100, 50) in
        // layer coordinates must produce exactly the matching
        // pixels of the full-layer render — the screen is locked
        // to the layer, not to the buffer.
        let big = image(64, 48, |x, y| {
            [
                ((x * 3 + y * 5) % 17) as f32 / 16.0,
                x as f32 / 63.0,
                y as f32 / 47.0,
                1.0,
            ]
        });
        let s = Settings {
            shape: Shape::Dot,
            angle: 45.0,
            cell: 8.0,
            channel: Channel::Rgb,
            ..Settings::default()
        };
        let full = render(s, &big);
        // The sub-buffer covering layer rect (20, 10, 24, 16).
        let sub_region = Region {
            x: 20,
            y: 10,
            width: 24,
            height: 16,
        };
        let sub = big.crop(sub_region);
        let out = render_region_at(s, &sub, Region::full(sub.width, sub.height), (20, 10));
        assert_eq!(out, full.crop(sub_region));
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
                channel: Channel::Rgb,
                shape: Shape::Line,
                cell: 200.0,
                soft: 10.0,
                amount: 0.5,
                ..Settings::default()
            },
        ] {
            let out = render(s, &img);
            assert!(out.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
        // An overbright pixel's tone clamps to paper in Luma mode.
        let out = render(
            Settings::default(),
            &image(4, 4, |_, _| [4.0, 4.0, 4.0, 1.0]),
        );
        assert!(out.pixels.iter().all(|p| *p == [1.0, 1.0, 1.0, 1.0]));
    }

    #[test]
    fn fast_rows_equal_the_pixel_formula_for_any_value() {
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
        for shape in SHAPES {
            for channel in [Channel::Luminance, Channel::Rgb] {
                for (cell, soft, amount) in [(8.0, 1.0, 1.0), (2.5, 0.0, 0.3), (40.0, 4.0, 0.0)] {
                    let ink = [0.1, 0.9, 0.0];
                    let s = Settings {
                        shape,
                        channel,
                        cell,
                        soft,
                        amount,
                        ink,
                        ..Default::default()
                    };
                    let press = Press::new(s);
                    let (mut a, mut b) = (vec![[9.0; 4]; src.len()], vec![[0.0; 4]; src.len()]);
                    press.row(-70.5, 33.5, &src, &mut a);
                    press.row_scalar(-70.5, 33.5, &src, &mut b);
                    let bits =
                        |v: &[[f32; 4]]| v.iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>();
                    assert_eq!(bits(&a), bits(&b), "{s:?}");
                    let (mut a, mut b) = (vec![9; bytes.len()], vec![0; bytes.len()]);
                    press.row_bgra8(7.5, &bytes, &mut a);
                    press.row_bgra8_scalar(7.5, &bytes, &mut b);
                    assert_eq!(a, b, "{s:?}");
                }
            }
        }
    }

    /// Opaque rows of all bytes, over several spans of the f32 formula, with
    /// settings all over their ranges and values between two bytes.
    #[test]
    fn quick_bytes_equal_the_pixel_formula() {
        let mut seed = 1u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let (mut a, mut b) = (vec![9; 4 * 1501], vec![0; 4 * 1501]);
        for round in 0..1500 {
            let mut pick = |from: &[f32]| from[next() as usize % from.len()];
            let mut colour = || std::array::from_fn(|_| pick(&[0.0, 1.0, 0.5, 0.1, 1.0 / 3.0]));
            let (ink, paper) = (colour(), colour());
            let grey = round % 3 == 0;
            let s = Settings {
                shape: SHAPES[round % 4],
                channel: [Channel::Luminance, Channel::Rgb][round / 4 % 2],
                ink: if grey { [ink[0]; 3] } else { ink },
                paper: if grey { [paper[0]; 3] } else { paper },
                cell: pick(&[1.0, 2.0, 7.3, 8.0, 40.0, 1000.0]),
                angle: pick(&[0.0, 45.0, 90.0, 33.3, -720.1, 1e6]),
                soft: pick(&[0.0, 1e-4, 0.01, 0.5, 1.0, 4.0, 50.0]),
                amount: pick(&[1.0, 1.0, 0.5, 0.25, 0.3, 0.0]),
            };
            // Noise, or flat steps down to black and up to white.
            let bytes: Vec<u8> = (0..a.len())
                .map(|i| match (i % 4, round % 2) {
                    (3, _) => 255,
                    (_, 0) => next() as u8,
                    _ => (i / 4 / 5) as u8,
                })
                .collect();
            let ly = (next() % 2160) as f64 + 0.5;
            let press = Press::new(s);
            press.row_bgra8(ly, &bytes, &mut a);
            press.row_bgra8_scalar(ly, &bytes, &mut b);
            let differs = a.iter().zip(&b).position(|(a, b)| a != b);
            assert_eq!(differs, None, "{s:?} {ly}");
        }
    }
}
