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
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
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
        let mut rad = [0.0f64; LUT + 1];
        for (i, r) in rad.iter_mut().enumerate() {
            *r = disc_radius_for_area(i as f64 / LUT as f64);
        }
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
fn render_pixel(s: &Settings, scr: &[Screen; 3], p: [f32; 4], lx: f64, ly: f64) -> [f32; 4] {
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
    let s = settings.sanitized();
    let (w, h) = (region.width, region.height);
    if w == 0 || h == 0 || input.width == 0 || input.height == 0 {
        return Image::new(w, h, vec![[0.0; 4]; w * h]);
    }
    let scr = s.screens();
    let mut out = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = region.y + y0 + dy;
            let ly = (origin.1 + y as i32) as f64 + 0.5;
            let src = &input.pixels[y * input.width..(y + 1) * input.width];
            for (dx, cell) in row.iter_mut().enumerate() {
                let x = region.x + dx;
                let p = src[x];
                // Finite values first (NaN is 0); alpha clipped
                // to 0..1, colour kept raw (the screen clamps
                // the tone, as in the original).
                let clean = [
                    finite_or_zero(p[0]),
                    finite_or_zero(p[1]),
                    finite_or_zero(p[2]),
                    sanitize(p[3], 0.0, 1.0, 0.0),
                ];
                let lx = (origin.0 + x as i32) as f64 + 0.5;
                *cell = render_pixel(&s, &scr, clean, lx, ly);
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
}
