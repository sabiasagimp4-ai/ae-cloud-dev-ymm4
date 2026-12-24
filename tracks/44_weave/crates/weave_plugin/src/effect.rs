//! Sa_weave: basket weave. A faithful Rust port of the
//! author's own `Sa_weave` (After Effects C++, `Sabia_effects`
//! pack; core in `Sa_weaveMath.h`, render loop in
//! `Sa_weave.cpp`).
//!
//! The frame is cut into horizontal and vertical strips of the
//! same pitch. At every crossing one of the two passes over
//! the other, alternating in a checkerboard — `(i + j) & 1`
//! over the strip indices — which is what makes it read as
//! woven rather than as a grid.
//!
//! Each visible strip:
//! * is sampled with a shift ALONG its own direction only,
//!   alternating in sign from strip to strip (the stagger);
//!   a strip never displaces perpendicular to itself — a
//!   horizontal strip that moved in y would tear the weave
//!   apart at every crossing (the original's test [5] pins
//!   this);
//! * is shaded across its width like a cylinder,
//!   `sqrt(1 − t²)` mixed by Depth, so it looks like a band
//!   with a rounded surface rather than a flat ribbon;
//! * darkens towards its edges inside the Gap, standing in
//!   for the shadow where one strip passes under another.
//!
//! Sampling is a gather (inverse map): edge-clamped bilinear,
//! because the strips slide by a non-integer amount and
//! nearest sampling would make that slide visibly stepped.
//! Edge-clamped rather than transparent, because the strip is
//! a solid ribbon — a hole at its end would look like a tear.
//! Shading multiplies the premultiplied colour only; alpha
//! stays as sampled, so the ribbon keeps the source's own
//! transparency. Amount < 1 cross-fades toward the untouched
//! original in premultiplied space, all four channels.
//!
//! Position: the weave is anchored to LAYER coordinates (the
//! original's `ox/oy + 0.5` sample positions), so tiles and
//! partial renders line up — see [`render_region_at`]. The
//! halo is one pitch plus a pixel: a strip reads the source
//! up to `shift` (at most one pitch) away.
//!
//! Precision: the original computes in f32 (`floorf`,
//! `sqrtf`). This port runs the geometry in f64. The only
//! transcendental is the square root, which is IEEE-exact
//! (correctly rounded on every platform), so — as with
//! stitch and halftone — it needs no `ae_detmath` routing for
//! the native preview and the Windows .aex to agree bit for
//! bit. Against the f32 original the difference is last-ulp
//! noise, measured by the reference cross-check in the track
//! README. `Strip Width` arrives here already scaled by the
//! host downsample factor (the original's PreRender
//! scaling), i.e. in buffer pixels.

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

/// Smallest Strip Width in pixels (SA_WEAVE_PITCH_MIN).
pub const MIN_PITCH: f32 = 2.0;
/// Largest Strip Width (SA_PITCH_MAX).
pub const MAX_PITCH: f32 = 1000.0;
/// Largest Gap as a fraction of the pitch (SA_WEAVE_GAP_MAX).
pub const MAX_GAP: f32 = 0.4;

/// The original's `sa_clamp01` (NaN passes through, as in C).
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

/// One prepared weave (the original's `SaWeave`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weave {
    /// Strip pitch in pixels.
    pub pitch: f64,
    /// 1 / pitch.
    pub inv_pitch: f64,
    /// Gap, 0..0.4, as a fraction of the pitch.
    pub gap: f64,
    /// Cylindrical shading depth, 0..1.
    pub depth: f64,
    /// Stagger in pixels (the Strip Offset fraction, resolved).
    pub shift: f64,
}

impl Weave {
    /// The original's `sa_weave_init`. A pitch below the
    /// minimum (or NaN) is floored to it; gap is clamped to
    /// its fraction range; depth to 0..1. The shift fraction
    /// is NOT clamped here, as in the original — the AE
    /// parameter's own range (0..100%) bounds it.
    pub fn new(pitch: f64, gap: f64, depth: f64, shift_frac: f64) -> Self {
        let pitch = if pitch >= MIN_PITCH as f64 {
            pitch
        } else {
            MIN_PITCH as f64
        };
        Self {
            pitch,
            inv_pitch: 1.0 / pitch,
            gap: clampf(gap, 0.0, MAX_GAP as f64),
            depth: clamp01(depth),
            shift: shift_frac * pitch,
        }
    }

    /// Which strip is on top at strip indices (i, j): true =
    /// the horizontal one (the original's
    /// `sa_weave_horizontal_on_top`).
    pub fn horizontal_on_top(i: i64, j: i64) -> bool {
        ((i + j) & 1) == 0
    }

    /// Shading across a strip, given the position within its
    /// width (0..1): 1 in the middle, falling to (1 − depth)
    /// at the edges and further to 0 inside the gap (the
    /// original's `sa_weave_shade`).
    pub fn shade(&self, f: f64) -> f64 {
        // Cylindrical body.
        let t = (clamp01(f) - 0.5) * 2.0; // -1 .. 1
        let round = (1.0 - clamp01(t * t)).sqrt();
        let mut sh = lerp(1.0 - self.depth, 1.0, round);

        // Shadow where the strip passes under its neighbour.
        // (The gap test uses the raw f, as in the original;
        // f from `sample` is always in [0, 1) anyway.)
        if self.gap > 0.0 {
            let edge = if f < 1.0 - f { f } else { 1.0 - f };
            sh *= smoothstep(0.0, self.gap, edge);
        }
        clamp01(sh)
    }

    /// Everything the renderer needs for one pixel (the
    /// original's `sa_weave_sample`): where to read the
    /// source, the shade multiplier for the sampled colour,
    /// and whether the horizontal strip is the visible one.
    pub fn sample(&self, px: f64, py: f64) -> (f64, f64, f64, bool) {
        let gx = px * self.inv_pitch;
        let gy = py * self.inv_pitch;
        let fi = gx.floor();
        let fj = gy.floor();
        let i = fi as i64;
        let j = fj as i64;

        let h = Self::horizontal_on_top(i, j);

        if h {
            // Horizontal strip j: shaded across y, shifted
            // along x. The sign alternates per strip so
            // neighbouring bands slide opposite ways.
            let f = gy - fj;
            let s = if (j & 1) != 0 {
                self.shift
            } else {
                -self.shift
            };
            (px + s, py, self.shade(f), true)
        } else {
            // Vertical strip i: shaded across x, shifted
            // along y.
            let f = gx - fi;
            let s = if (i & 1) != 0 {
                self.shift
            } else {
                -self.shift
            };
            (px, py + s, self.shade(f), false)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Strip width in BUFFER pixels (already downsample-scaled).
    pub pitch: f32,
    /// Gap as a fraction of the pitch.
    pub gap: f32,
    /// Cylindrical shading depth, 0..1.
    pub depth: f32,
    /// Strip offset as a fraction of the pitch.
    pub shift: f32,
    /// Amount as a fraction (1 == full effect).
    pub amount: f32,
}

impl Default for Settings {
    /// The original's parameter defaults.
    fn default() -> Self {
        Self {
            pitch: 18.0,
            gap: 0.12,
            depth: 0.45,
            shift: 0.5,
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
            pitch: keep(self.pitch, MIN_PITCH, MAX_PITCH, d.pitch),
            gap: keep(self.gap, 0.0, MAX_GAP, d.gap),
            depth: keep(self.depth, 0.0, 1.0, d.depth),
            shift: keep(self.shift, 0.0, 1.0, d.shift),
            amount: keep(self.amount, 0.0, 1.0, d.amount),
        }
    }

    /// The prepared weave.
    fn weave(&self) -> Weave {
        Weave::new(
            self.pitch as f64,
            self.gap as f64,
            self.depth as f64,
            self.shift as f64,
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
/// original's `sa_sample_clamp`), converted to premultiplied
/// — the original loads premultiplied pixels from the AE
/// world; the kit's Image is straight.
fn sample_clamp_premul(input: &Image, x: i64, y: i64) -> [f64; 4] {
    let sx = x.clamp(0, input.width as i64 - 1) as usize;
    let sy = y.clamp(0, input.height as i64 - 1) as usize;
    let p = clean(input.pixels[sy * input.width + sx]);
    [
        p[0] as f64 * p[3] as f64,
        p[1] as f64 * p[3] as f64,
        p[2] as f64 * p[3] as f64,
        p[3] as f64,
    ]
}

/// Edge-clamped bilinear fetch at a continuous buffer
/// coordinate (the original's `sa_sample_bilinear`), over
/// premultiplied values: bilinear of premultiplied pixels is
/// not the premultiply of a bilinear of straight pixels when
/// alpha varies, and the original samples the premultiplied
/// world.
fn sample_bilinear_premul(input: &Image, x: f64, y: f64) -> [f64; 4] {
    let fx = x.floor();
    let fy = y.floor();
    let tx = x - fx;
    let ty = y - fy;
    let x0 = fx as i64;
    let y0 = fy as i64;

    let p00 = sample_clamp_premul(input, x0, y0);
    let p10 = sample_clamp_premul(input, x0 + 1, y0);
    let p01 = sample_clamp_premul(input, x0, y0 + 1);
    let p11 = sample_clamp_premul(input, x0 + 1, y0 + 1);

    let mut out = [0.0; 4];
    for k in 0..4 {
        let a = lerp(p00[k], p10[k], tx);
        let b = lerp(p01[k], p11[k], tx);
        out[k] = lerp(a, b, ty);
    }
    out
}

/// One pixel, the original's inner loop. (`bx`, `by`) is the
/// pixel's buffer position; `origin` is the layer position of
/// the buffer's top-left pixel, so the pixel's centre in layer
/// coordinates is `origin + (bx, by) + 0.5`. All compositing
/// is premultiplied, as in the C++; the result is converted
/// back to the kit's straight alpha at the end (a fully
/// transparent pixel outputs rgb 0 — its premultiplied value
/// is 0 anyway, so nothing is lost).
fn render_pixel(
    s: &Settings,
    wv: &Weave,
    input: &Image,
    bx: usize,
    by: usize,
    origin: (i32, i32),
) -> [f32; 4] {
    let lx = (origin.0 + bx as i32) as f64 + 0.5;
    let ly = (origin.1 + by as i32) as f64 + 0.5;

    let (sx, sy, shade, _) = wv.sample(lx, ly);

    // The sample position is a layer position; the buffer
    // sits at `origin` within the layer, and the original
    // samples at (sx − origin − 0.5) in buffer coordinates.
    let mut p = sample_bilinear_premul(
        input,
        sx - origin.0 as f64 - 0.5,
        sy - origin.1 as f64 - 0.5,
    );

    // Shading multiplies colour only. The pixels are
    // premultiplied, so alpha stays as sampled and the ribbon
    // keeps the source's own transparency.
    p[0] *= shade;
    p[1] *= shade;
    p[2] *= shade;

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

/// The settings applied to `input` (whole frame), the weave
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

/// `region` of the result, the weave anchored at the layer
/// origin: rendering the region's pixels with their absolute
/// positions equals the same pixels of [`render`], bit for
/// bit. (`input` must extend at least one pitch plus a pixel
/// past the region — the AE checkout's margin — for the
/// shifted samples near the region edge to see the same
/// pixels as the full render.)
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render_region_at(settings, input, region, (0, 0))
}

/// `region` of the result when `input`'s top-left pixel sits
/// at `origin` in layer coordinates (a partial checkout):
/// the weave stays locked to the layer, not to the buffer.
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
    let wv = s.weave();
    let mut out = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = region.y + y0 + dy;
            for (dx, cell) in row.iter_mut().enumerate() {
                let x = region.x + dx;
                *cell = render_pixel(&s, &wv, input, x, y, origin);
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

    /// Deterministic pseudo-random in [0, 1) (stands in for
    /// the original test's `sa_rand2`).
    fn rand2(i: usize, seed: u64) -> f64 {
        let mut z = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    // The original's test_math.cpp, sections 1-9, ported.

    #[test]
    fn init_clamping() {
        let w = Weave::new(0.0, 0.1, 0.4, 0.5);
        assert!(w.pitch >= MIN_PITCH as f64, "pitch floored");
        let w = Weave::new(18.0, 9.0, 0.4, 0.5);
        assert_eq!(w.gap, MAX_GAP as f64, "gap clamped high");
        let w = Weave::new(18.0, -1.0, 5.0, 0.5);
        assert_eq!(w.gap, 0.0, "gap clamped low");
        assert_eq!(w.depth, 1.0, "depth clamped");
        // NaN pitch floors to the minimum (the C `!(pitch >= MIN)` test).
        assert_eq!(Weave::new(f64::NAN, 0.1, 0.4, 0.5).pitch, MIN_PITCH as f64);
        // The shift fraction resolves against the pitch.
        assert_eq!(Weave::new(20.0, 0.0, 0.0, 0.5).shift, 10.0);
    }

    #[test]
    fn checkerboard_interlace() {
        for j in -8..=8i64 {
            for i in -8..=8i64 {
                let h = Weave::horizontal_on_top(i, j);
                assert_ne!(h, Weave::horizontal_on_top(i + 1, j), "flips across x");
                assert_ne!(h, Weave::horizontal_on_top(i, j + 1), "flips across y");
                assert_eq!(h, Weave::horizontal_on_top(i + 2, j), "period 2 in x");
                assert_eq!(h, Weave::horizontal_on_top(i, j + 2), "period 2 in y");
                assert_eq!(
                    h,
                    Weave::horizontal_on_top(i + 1, j + 1),
                    "diagonal neighbours match"
                );
            }
        }
        // Both kinds actually occur in equal measure.
        let mut nh = 0;
        let mut total = 0;
        for j in 0..40i64 {
            for i in 0..40i64 {
                nh += Weave::horizontal_on_top(i, j) as i64;
                total += 1;
            }
        }
        assert_eq!(nh * 2, total, "half the crossings are horizontal");
    }

    #[test]
    fn cylindrical_shading() {
        let w = Weave::new(20.0, 0.12, 0.45, 0.5);

        assert!(near(w.shade(0.5), 1.0, 1e-9), "brightest in the middle");
        assert!(w.shade(0.5) > w.shade(0.25), "falls off towards the edge");
        assert!(w.shade(0.25) > w.shade(0.02), "darkest at the edge");
        assert!(near(w.shade(0.0), 0.0, 1e-9), "the gap is fully dark");
        assert!(near(w.shade(1.0), 0.0, 1e-9), "the gap is fully dark");

        // Symmetric about the middle of the strip.
        for i in 0..=200 {
            let f = i as f64 / 200.0;
            assert!(near(w.shade(f), w.shade(1.0 - f), 1e-9), "symmetric");
        }

        // In range and continuous — a jump here would show as
        // a hard line running down the middle of every strip.
        let mut prev = w.shade(0.0);
        let mut worst = 0.0f64;
        for i in 1..=4000 {
            let s = w.shade(i as f64 / 4000.0);
            assert!((0.0..=1.0).contains(&s), "in [0,1]");
            let d = (s - prev).abs();
            if d > worst {
                worst = d;
            }
            prev = s;
        }
        assert!(worst < 0.01, "no discontinuity across the strip");
    }

    #[test]
    fn no_shading_when_both_controls_are_off() {
        let w = Weave::new(16.0, 0.0, 0.0, 0.0);
        for i in 0..=500 {
            assert!(near(w.shade(i as f64 / 500.0), 1.0, 1e-9), "flat");
        }
        // And with shift 0 too, the sample position is the identity.
        for k in 0..2000 {
            let px = (rand2(k, 1) - 0.5) * 800.0;
            let py = (rand2(k, 2) - 0.5) * 800.0;
            let (sx, sy, _, _) = w.sample(px, py);
            assert!(near(sx, px, 1e-9), "no shift in x");
            assert!(near(sy, py, 1e-9), "no shift in y");
        }
    }

    #[test]
    fn strips_only_slide_along_their_own_direction() {
        // A horizontal strip that moved in y would tear the
        // weave apart at every crossing.
        let w = Weave::new(18.0, 0.12, 0.45, 0.7);
        for k in 0..6000 {
            let px = (rand2(k, 11) - 0.5) * 1200.0;
            let py = (rand2(k, 12) - 0.5) * 1200.0;
            let (sx, sy, _, h) = w.sample(px, py);
            if h {
                assert!(near(sy, py, 1e-9), "horizontal strip keeps its y");
                assert!((sx - px).abs() <= w.shift.abs() + 1e-9, "x shift bounded");
            } else {
                assert!(near(sx, px, 1e-9), "vertical strip keeps its x");
                assert!((sy - py).abs() <= w.shift.abs() + 1e-9, "y shift bounded");
            }
        }
    }

    #[test]
    fn adjacent_strips_stagger_in_opposite_directions() {
        let w = Weave::new(20.0, 0.0, 0.0, 0.5);
        // Pick two horizontal strips one apart: j and j+2 have
        // the same parity, j and j+1 are opposite. Sample
        // where the horizontal strip is on top in both.
        let mut checked = 0;
        for j in 0..20i64 {
            for i in 0..20i64 {
                if !Weave::horizontal_on_top(i, j) {
                    continue;
                }
                if !Weave::horizontal_on_top(i + 1, j + 1) {
                    continue;
                }
                let ax = (i as f64 + 0.5) * 20.0;
                let ay = (j as f64 + 0.5) * 20.0;
                let bx = (i as f64 + 1.5) * 20.0;
                let by = (j as f64 + 1.5) * 20.0;
                let (asx, _, _, _) = w.sample(ax, ay);
                let (bsx, _, _, _) = w.sample(bx, by);
                assert!((asx - ax) * (bsx - bx) < 0.0, "opposite shift directions");
                checked += 1;
            }
        }
        assert!(checked > 50, "the test actually found pairs to compare");
    }

    #[test]
    fn the_pattern_tiles() {
        let w = Weave::new(15.0, 0.12, 0.45, 0.5);
        let p = 2.0 * 15.0; // the weave repeats every 2 strips
        for k in 0..3000 {
            let px = rand2(k, 21) * 200.0;
            let py = rand2(k, 22) * 200.0;
            let (_, _, s1, h1) = w.sample(px, py);
            let (_, _, s2, h2) = w.sample(px + p, py);
            assert_eq!(h1, h2, "same strip kind one period along x");
            assert!(near(s1, s2, 1e-4), "same shading one period along x");
            let (_, _, s2, h2) = w.sample(px, py + p);
            assert_eq!(h1, h2, "same strip kind one period along y");
            assert!(near(s1, s2, 1e-4), "same shading one period along y");
        }
    }

    #[test]
    fn negative_coordinates_behave() {
        let w = Weave::new(10.0, 0.12, 0.45, 0.5);

        // An int cast instead of floor truncates towards
        // zero, so the strips at x = −pitch/2 and x = +pitch/2
        // would both land on index 0 and the weave would
        // mirror about the origin instead of continuing. They
        // are adjacent strips, so their over/under state must
        // differ.
        let (_, _, _, hl) = w.sample(-w.pitch * 0.5, 5.0);
        let (_, _, _, hr) = w.sample(w.pitch * 0.5, 5.0);
        assert_ne!(
            hl, hr,
            "the strips either side of the origin are different strips"
        );
        let (_, _, _, vt) = w.sample(5.0, -w.pitch * 0.5);
        let (_, _, _, vb) = w.sample(5.0, w.pitch * 0.5);
        assert_ne!(vt, vb, "same across the origin in y");

        // And the whole pattern is still periodic out in
        // negative territory.
        let p = 2.0 * w.pitch;
        for k in 0..1500 {
            let px = -rand2(k, 41) * 600.0 - 1.0;
            let py = -rand2(k, 42) * 600.0 - 1.0;
            let (_, _, sh1, h1) = w.sample(px, py);
            let (_, _, sh2, h2) = w.sample(px + p, py + p);
            assert_eq!(h1, h2, "same strip kind one period on");
            assert!(near(sh1, sh2, 1e-4), "same shading one period on");
            assert!(
                (0.0..=1.0).contains(&sh1),
                "shade in range at negative coords"
            );
        }
    }

    #[test]
    fn sample_is_deterministic() {
        let a = Weave::new(17.0, 0.13, 0.4, 0.55);
        let b = Weave::new(17.0, 0.13, 0.4, 0.55);
        for k in 0..2000 {
            let px = (rand2(k, 31) - 0.5) * 900.0;
            let py = (rand2(k, 32) - 0.5) * 900.0;
            assert_eq!(a.sample(px, py), b.sample(px, py), "bit-identical");
        }
    }

    // Render-level property tests.

    #[test]
    fn defaults_are_the_originals() {
        let d = Settings::default();
        assert_eq!(d.pitch, 18.0);
        assert_eq!(d.gap, 0.12);
        assert_eq!(d.depth, 0.45);
        assert_eq!(d.shift, 0.5);
        assert_eq!(d.amount, 1.0);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            pitch: 0.0,
            gap: 9.0,
            depth: -1.0,
            shift: 7.0,
            amount: -2.0,
        }
        .sanitized();
        assert_eq!(s.pitch, MIN_PITCH);
        assert_eq!(s.gap, MAX_GAP);
        assert_eq!(s.depth, 0.0);
        assert_eq!(s.shift, 1.0);
        assert_eq!(s.amount, 0.0);
        let s = Settings {
            pitch: f32::NAN,
            gap: f32::INFINITY,
            depth: f32::NAN,
            shift: f32::NAN,
            amount: f32::NAN,
        }
        .sanitized();
        assert_eq!(s, Settings::default());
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
    fn zero_strength_is_the_identity() {
        // Depth 0, Gap 0, Strip Offset 0: shade is 1
        // everywhere and the sample position is the pixel
        // itself, so the weave is invisible.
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
                depth: 0.0,
                gap: 0.0,
                shift: 0.0,
                ..Settings::default()
            },
            &img,
        );
        for (p, q) in out.pixels.iter().zip(&img.pixels) {
            for c in 0..3 {
                assert!((p[c] - q[c]).abs() <= 1e-6, "{p:?} vs {q:?}");
            }
            assert_eq!(p[3], q[3]);
        }
    }

    #[test]
    fn strips_sample_along_their_own_direction() {
        // r encodes x, g encodes y. Pitch 20, no shading
        // (Depth 0, Gap 0), Strip Offset 50% = 10 px.
        let img = image(40, 40, |x, y| [x as f32 / 39.0, y as f32 / 39.0, 0.25, 1.0]);
        let out = render(
            Settings {
                pitch: 20.0,
                gap: 0.0,
                depth: 0.0,
                shift: 0.5,
                amount: 1.0,
            },
            &img,
        );
        let px = |x: usize, y: usize| out.pixels[y * 40 + x];
        // Pixel (15, 5): strip (0, 0) — horizontal on top,
        // strip j=0 slides −10 in x, so it shows source x=5;
        // y is untouched.
        let p = px(15, 5);
        assert!(
            (p[0] - 5.0 / 39.0).abs() <= 1e-6,
            "horizontal strip slid in x: {p:?}"
        );
        assert!((p[1] - 5.0 / 39.0).abs() <= 1e-6, "y untouched: {p:?}");
        // Pixel (25, 5): strip (1, 0) — vertical on top,
        // strip i=1 slides +10 in y, so it shows source y=15;
        // x is untouched.
        let p = px(25, 5);
        assert!((p[0] - 25.0 / 39.0).abs() <= 1e-6, "x untouched: {p:?}");
        assert!(
            (p[1] - 15.0 / 39.0).abs() <= 1e-6,
            "vertical strip slid in y: {p:?}"
        );
        // Pixel (5, 25): strip (0, 1) — vertical on top,
        // strip i=0 slides −10 in y, so it shows source y=15.
        let p = px(5, 25);
        assert!(
            (p[1] - 15.0 / 39.0).abs() <= 1e-6,
            "vertical strip slid in y: {p:?}"
        );
    }

    #[test]
    fn strip_centre_is_unshaded_and_the_edge_is_dark() {
        // Pitch 11 puts a strip centre exactly on pixel
        // (5, 5)'s centre (f = 0.5 in both axes), where the
        // shade is exactly 1 and the gap does not reach; the
        // image is constant, so the pixel is the colour
        // itself. Pixel (0, 0) sits at f ≈ 0.045, inside the
        // gap's reach: it darkens by exactly shade(f).
        let colour = [0.8, 0.6, 0.4, 1.0];
        let img = image(23, 23, |_, _| colour);
        let s = Settings {
            pitch: 11.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_eq!(out.pixels[5 * 23 + 5], colour);
        let wv = s.weave();
        let sh = wv.shade(0.5 / 11.0) as f32;
        let p = out.pixels[0];
        for c in 0..3 {
            assert!((p[c] - colour[c] * sh).abs() <= 1e-6, "{p:?} vs shade {sh}");
        }
        assert_eq!(p[3], 1.0);
        assert!(sh < 0.5, "the gap edge is properly dark: {sh}");
    }

    #[test]
    fn alpha_is_the_sampled_alpha_not_the_shaded_one() {
        // Shading touches colour only: a pixel deep in the
        // gap (shade near 0) on a semi-transparent source
        // keeps the sampled alpha, only its colour darkens.
        let img = image(23, 23, |_, _| [0.8, 0.6, 0.4, 0.5]);
        let out = render(
            Settings {
                pitch: 11.0,
                ..Settings::default()
            },
            &img,
        );
        assert!(out.pixels.iter().all(|p| p[3] == 0.5));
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
                pitch: 7.0,
                gap: 0.4,
                depth: 1.0,
                shift: 1.0,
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
        // The input extends one pitch plus a pixel past the
        // region on every side (the AE checkout margin), so
        // shifted samples near the region edge see the same
        // pixels as the full render.
        let img = image(64, 48, |x, y| {
            [
                ((x * 3 + y * 5) % 17) as f32 / 16.0,
                x as f32 / 63.0,
                y as f32 / 47.0,
                ((x + y) % 3) as f32 * 0.5,
            ]
        });
        let s = Settings::default(); // pitch 18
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
        // A partial checkout whose buffer starts at (19, 19)
        // in layer coordinates, grown by one pitch plus a
        // pixel (19) past the output rect on every side, must
        // produce exactly the matching pixels of the
        // full-layer render — the weave is locked to the
        // layer, not to the buffer.
        let big = image(128, 96, |x, y| {
            [
                ((x * 3 + y * 5) % 17) as f32 / 16.0,
                x as f32 / 127.0,
                y as f32 / 95.0,
                1.0,
            ]
        });
        let s = Settings::default(); // pitch 18, margin 19 in the plug-in
        let full = render(s, &big);
        // The checkout covers layer rect (19, 19, 90, 58); the
        // output rect inside it is (38, 38, 52, 20).
        let checkout = Region {
            x: 19,
            y: 19,
            width: 90,
            height: 58,
        };
        let sub = big.crop(checkout);
        let inner = Region {
            x: 19,
            y: 19,
            width: 52,
            height: 20,
        };
        let out = render_region_at(s, &sub, inner, (19, 19));
        let want = Region {
            x: 38,
            y: 38,
            width: 52,
            height: 20,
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
                pitch: MAX_PITCH,
                gap: 0.4,
                depth: 1.0,
                shift: 1.0,
                amount: 0.5,
                ..Settings::default()
            },
        ] {
            let out = render(s, &img);
            assert!(out.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
    }
}
