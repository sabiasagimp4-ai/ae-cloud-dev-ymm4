//! Anaflare core: an anamorphic lens flare simulated from the
//! frame's own bright sources — no textures, no stamps. A port of
//! the director-approved Python prototype `proto_anaflare.py`
//! (four tuning rounds; approved looks archived under
//! `test_image_archive/outputs/87_anaflare_proto/`).
//!
//! The pipeline, all of it derived from the input frame alone:
//!
//! 1. **Bright-pass.** Rec.709 luminance through a soft threshold
//!    (smoothstep over a 0.25 knee above the threshold) gives `bp`,
//!    the energy the virtual lens gets to work with.
//! 2. **Source detection.** Compact bright blobs with real local
//!    energy become "lights": score = local contrast (luminance
//!    minus its σ9 blur, clipped at 0) × a brightness weight
//!    (`(lum − 0.45) / 0.55` clipped), smoothed at σ3; greedy peaks
//!    at least 45 px apart, keeping peaks ≥ 18 % of the top score,
//!    each with `strength = score / top`. Detection runs on a
//!    quarter-resolution luminance (sigmas and the minimum
//!    distance scaled by the same factor) — the brief's sanctioned
//!    speed trade; the peak grid is therefore 4 px-quantised,
//!    which the soft flare shapes do not show.
//! 3. **The lens.** Each light produces, in a half-resolution
//!    flare buffer (ghosts and streaks are soft; the composite
//!    upsamples bilinearly):
//!    - a long **horizontal streak**: the light's own bright patch
//!      (±12 px) smeared horizontally — a wide soft body (σy 0.8)
//!      plus a thin bright core (σy 0.30, 1.7× longer) — under the
//!      blue anamorphic coating tint (0.55, 0.70, 1.25);
//!    - a soft vertically-elongated **halo** at the source (the
//!      anamorphic aperture's bokeh shape), radius 0.34 · base_r;
//!    - a train of **ghosts** along the optical axis (the line
//!      source → frame centre → beyond): ghost k sits at
//!      `centre + (centre − source) · f_k`, a soft ellipse
//!      (vertical radius = horizontal · Squeeze) with a faint rim,
//!      a spectral tint, distance attenuation `1 / (1 + 0.35 f_k)`
//!      and a fade when it lands close to its own source.
//!    `base_r = min(w, h) · 0.16` sets the flare's overall scale.
//! 4. **Composite.** `out = rgb + flare · Intensity`; alpha is the
//!    sanitised input alpha, passed through untouched.
//!
//! Gaussian blurs are separable 3-cascaded sliding-window box
//! blurs (the standard box approximation of a Gaussian; the
//! prototype used scipy's true Gaussian — the look matches, bit
//! equality with the prototype is not a goal). Box widths come
//! from the usual variance-matching formula, so cost is
//! independent of σ: the streak stays O(1) per pixel even at
//! Streak Length 100 %.
//!
//! The effect is **global**: a source anywhere affects the whole
//! frame, so [`render_region`] renders the full frame and crops.
//! Everything is fixed-order arithmetic over row-partitioned
//! buffers, so the output is bit-identical for any worker count.
//! A frame with no detected sources (or Intensity 0) comes out
//! bit-identical to the sanitised input — flare exactly 0.

pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;

use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

// ---------------------------------------------------------------------------
// Parameters

/// Threshold (bright-pass), as a fraction.
pub const THRESHOLD_MIN: f32 = 0.0;
pub const THRESHOLD_MAX: f32 = 1.0;
/// Intensity (flare gain), as a multiple.
pub const INTENSITY_MIN: f32 = 0.0;
pub const INTENSITY_MAX: f32 = 10.0;

/// The slider's range end for Nsity Max (larger values can be typed in).
pub const SLIDER_INTENSITY_MAX: f32 = 3.0;
/// Streak Length, as a fraction.
pub const STREAK_LEN_MIN: f32 = 0.0;
pub const STREAK_LEN_MAX: f32 = 2.0;

/// The slider's range end for Ak Len Max (larger values can be typed in).
pub const SLIDER_STREAK_LEN_MAX: f32 = 1.0;
/// Streak Intensity, as a multiple.
pub const STREAK_INTENSITY_MIN: f32 = 0.0;
pub const STREAK_INTENSITY_MAX: f32 = 10.0;

/// The slider's range end for Ak Intensity Max (larger values can be typed in).
pub const SLIDER_STREAK_INTENSITY_MAX: f32 = 2.0;
/// Ghost Intensity, as a multiple.
pub const GHOST_INTENSITY_MIN: f32 = 0.0;
pub const GHOST_INTENSITY_MAX: f32 = 10.0;

/// The slider's range end for T Intensity Max (larger values can be typed in).
pub const SLIDER_GHOST_INTENSITY_MAX: f32 = 2.0;
/// Squeeze (ghost/halo vertical elongation), as a multiple.
pub const SQUEEZE_MIN: f32 = 1.0;
pub const SQUEEZE_MAX: f32 = 3.0;
/// Sources (maximum detected lights).
pub const SOURCES_MIN: i32 = 0;
pub const SOURCES_MAX: i32 = 32;

/// The slider's range end for Ces Max (larger values can be typed in).
pub const SLIDER_SOURCES_MAX: i32 = 8;

/// Core settings, in core units (fractions / multiples). The AE
/// boundary divides the percent sliders by 100 to get here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Bright-pass threshold (fraction); the soft knee spans
    /// 0.25 above it.
    pub threshold: f32,
    /// Overall flare gain (0–3).
    pub intensity: f32,
    /// Streak horizontal extent (fraction of the frame width).
    pub streak_len: f32,
    /// Streak gain (0–2).
    pub streak_intensity: f32,
    /// Ghost-train gain (0–2). The halo is not scaled by this.
    pub ghost_intensity: f32,
    /// Vertical elongation of ghosts and halo (1–3).
    pub squeeze: f32,
    /// Maximum number of detected light sources (1–8).
    pub sources: i32,
}

impl Default for Settings {
    fn default() -> Self {
        // Every default is exactly representable in f32, so the
        // host's f32-widened defaults equal these numbers exactly.
        Settings {
            threshold: 0.55,
            intensity: 1.0,
            streak_len: 0.55,
            streak_intensity: 1.0,
            ghost_intensity: 1.0,
            squeeze: 1.8,
            sources: 5,
        }
    }
}

impl Settings {
    /// Clamp every field to its valid range; a non-finite float
    /// field falls back to that field's default. Applied by
    /// [`render`] (and therefore at every host boundary that goes
    /// through it), so the AE glue, preview and FFI all share one
    /// sanitisation.
    pub fn sanitized(self) -> Settings {
        let d = Settings::default();
        Settings {
            threshold: sanitize(self.threshold, THRESHOLD_MIN, THRESHOLD_MAX, d.threshold),
            intensity: sanitize(self.intensity, INTENSITY_MIN, INTENSITY_MAX, d.intensity),
            streak_len: sanitize(
                self.streak_len,
                STREAK_LEN_MIN,
                STREAK_LEN_MAX,
                d.streak_len,
            ),
            streak_intensity: sanitize(
                self.streak_intensity,
                STREAK_INTENSITY_MIN,
                STREAK_INTENSITY_MAX,
                d.streak_intensity,
            ),
            ghost_intensity: sanitize(
                self.ghost_intensity,
                GHOST_INTENSITY_MIN,
                GHOST_INTENSITY_MAX,
                d.ghost_intensity,
            ),
            squeeze: sanitize(self.squeeze, SQUEEZE_MIN, SQUEEZE_MAX, d.squeeze),
            sources: self.sources.clamp(SOURCES_MIN, SOURCES_MAX),
        }
    }

    /// The effect is global: SmartPreRender must ask for the
    /// whole layer whatever was requested, so the margin is the
    /// layer itself (the diffusioncurves arrangement).
    pub fn margin(self, layer: (i32, i32)) -> (i32, i32) {
        (layer.0.max(0), layer.1.max(0))
    }
}

// ---------------------------------------------------------------------------
// Prototype constants (proto_anaflare.py, final tuned version)

/// Soft knee width above the bright-pass threshold.
const KNEE: f32 = 0.25;
/// Rec.709 luma weights (on the stored, non-linearised values —
/// the prototype works on display-referred frames).
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// Blue anamorphic coating tint on the streak.
const STREAK_TINT: [f32; 3] = [0.55, 0.70, 1.25];
/// Streak component gains: wide body, thin core, total.
const STREAK_BODY_GAIN: f32 = 0.8;
const STREAK_CORE_GAIN: f32 = 1.1;
const STREAK_TOTAL_GAIN: f32 = 2.4;
/// Streak sigmas (full-res): body σy, core σy, core σx multiple.
const STREAK_BODY_SIGMA_Y: f32 = 0.8;
const STREAK_CORE_SIGMA_Y: f32 = 0.30;
const STREAK_CORE_LEN_MUL: f32 = 1.7;
/// Half-size of the bright patch each source seeds its streak
/// with (full-res pixels).
const SEED_PATCH_R: f32 = 12.0;
/// Halo: radius as a fraction of base_r, gain, disc softness,
/// and the blue-white colour the source colour mixes toward.
const HALO_R_SCALE: f32 = 0.34;
const HALO_GAIN: f32 = 0.15;
const HALO_SOFT: f32 = 0.55;
const HALO_TINT: [f32; 3] = [0.6, 0.75, 1.0];
const HALO_SRC_MIX: f32 = 0.35;
/// Flare scale: base_r = min(w, h) · BASE_R_FRAC.
const BASE_R_FRAC: f32 = 0.16;
/// Ghost shape: disc weight, rim weight, rim inner radius,
/// disc softness, radius boost over the table's scale.
const GHOST_DISC_W: f32 = 0.42;
const GHOST_RIM_W: f32 = 0.30;
const GHOST_RIM_INNER: f32 = 0.78;
const GHOST_SOFT: f32 = 0.95;
const GHOST_R_BOOST: f32 = 1.2;
/// Ghost gain factor on top of the table strength, and the
/// distance attenuation `1 / (1 + GHOST_ATTEN · f)`.
const GHOST_GAIN: f32 = 0.5;
const GHOST_ATTEN: f32 = 0.35;
/// Tint desaturation toward white and source-colour mix.
const TINT_DESAT: f32 = 0.55;
const GHOST_SRC_MIX: f32 = 0.45;
/// The ghost train: (axis fraction f, radius scale, tint,
/// strength). Position = centre + (centre − source) · f.
const GHOSTS: [(f32, f32, [f32; 3], f32); 7] = [
    (0.15, 0.35, [0.45, 0.65, 1.00], 0.50),
    (0.35, 0.18, [1.00, 0.55, 0.35], 0.42),
    (0.60, 0.55, [0.40, 0.90, 0.80], 0.38),
    (1.00, 0.28, [0.65, 0.50, 1.00], 0.55),
    (1.45, 0.80, [0.35, 0.55, 1.00], 0.34),
    (2.10, 0.45, [1.00, 0.75, 0.40], 0.30),
    (3.00, 1.15, [0.50, 0.45, 0.95], 0.26),
];
/// Detection: luminance-contrast blur sigma and score-smoothing
/// sigma (full-res), brightness-weight ramp, peak minimum
/// distance (full-res px), keep fraction of the top score, and
/// the downsample factor detection runs at.
const DETECT_BLUR_SIGMA: f32 = 9.0;
const DETECT_SMOOTH_SIGMA: f32 = 3.0;
const DETECT_WEIGHT_LO: f32 = 0.45;
const DETECT_WEIGHT_HI: f32 = 0.55;
const DETECT_MIN_DIST: f32 = 45.0;
const DETECT_KEEP_FRAC: f32 = 0.18;
const DETECT_EPS: f32 = 1e-6;
const DETECT_DOWN: usize = 4;

// ---------------------------------------------------------------------------
// Small numeric helpers

fn smoothstep01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The three box widths whose cascade approximates a Gaussian of
/// the given sigma (variance matching; boxes are odd, ≥ 1). A
/// width-1 box is the identity, so callers skip it — a sigma below
/// ~0.45 therefore blurs (almost) not at all, which at the streak
/// core's σy is the intended hair-thin profile.
fn box_widths(sigma: f32) -> [usize; 3] {
    if !(sigma > 0.01) {
        return [1, 1, 1];
    }
    let w_ideal = (12.0 * sigma * sigma / 3.0 + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m = ((12.0 * sigma * sigma - 3.0 * (wl * wl) as f32 - 12.0 * wl as f32 - 9.0)
        / (-4.0 * wl as f32 - 4.0))
        .round()
        .clamp(0.0, 3.0) as usize;
    let mut widths = [wu; 3];
    widths[..m].fill(wl);
    widths
}

/// One sliding-window box pass along x over a flat interleaved
/// field (`ch` channels, `ch` ≤ 3), edge-replicated. O(1) per
/// pixel whatever the width. Rows are partitioned across
/// workers; each output row is a pure function of its input row,
/// so the result is worker-count invariant.
fn box_blur_h(
    src: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    width: usize,
    workers: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    if width <= 1 || w == 0 || h == 0 {
        out.copy_from_slice(src);
        return out;
    }
    let r = (width / 2) as i32;
    let inv = 1.0 / width as f32;
    let row_len = w * ch;
    let last = w as i32 - 1;
    for_each_row_chunk(&mut out, row_len, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(row_len).enumerate() {
            let srow = &src[(y0 + dy) * row_len..(y0 + dy + 1) * row_len];
            let mut acc = [0.0f32; 3];
            for i in -r..=r {
                let sx = i.clamp(0, last) as usize;
                for (c, a) in acc.iter_mut().enumerate().take(ch) {
                    *a += srow[sx * ch + c];
                }
            }
            for x in 0..w {
                for c in 0..ch {
                    row[x * ch + c] = acc[c] * inv;
                }
                if x + 1 < w {
                    let xi = x as i32;
                    let out_i = (xi - r).clamp(0, last) as usize;
                    let in_i = (xi + r + 1).clamp(0, last) as usize;
                    for c in 0..ch {
                        acc[c] += srow[in_i * ch + c] - srow[out_i * ch + c];
                    }
                }
            }
        }
    });
    out
}

/// Transpose a flat interleaved field: the output has width `h`
/// and height `w`, element (x, y) moving to (y, x). Used to run
/// the x-only box pass down the columns.
fn transpose(field: &[f32], w: usize, h: usize, ch: usize, workers: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; field.len()];
    if w == 0 || h == 0 {
        return out;
    }
    for_each_row_chunk(&mut out, h * ch, workers, |x0, chunk| {
        for (dx, row) in chunk.chunks_mut(h * ch).enumerate() {
            let x = x0 + dx;
            for y in 0..h {
                for c in 0..ch {
                    row[y * ch + c] = field[(y * w + x) * ch + c];
                }
            }
        }
    });
    out
}

/// The worker count for one pipeline stage: the kit's
/// minimum-work rule applied per stage, so a small field (the
/// quarter-res detection planes) does not pay scoped-thread
/// spawn latency for microseconds of arithmetic, while the
/// frame-sized stages keep the render's worker count. The
/// output is identical either way (every stage is a pure
/// row-partitioned function).
fn stage_workers(elements: usize, workers: usize) -> usize {
    if elements < DEFAULT_MIN_ELEMENTS {
        1
    } else {
        workers
    }
}

/// Separable box-Gaussian blur of a flat interleaved field.
fn gauss_blur(
    field: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    sigma_x: f32,
    sigma_y: f32,
    workers: usize,
) -> Vec<f32> {
    let workers = stage_workers(w * h * ch, workers);
    let mut cur = field.to_vec();
    for width in box_widths(sigma_x) {
        if width > 1 {
            cur = box_blur_h(&cur, w, h, ch, width, workers);
        }
    }
    let widths_y = box_widths(sigma_y);
    if widths_y.iter().any(|&b| b > 1) {
        let mut t = transpose(&cur, w, h, ch, workers);
        for width in widths_y {
            if width > 1 {
                t = box_blur_h(&t, h, w, ch, width, workers);
            }
        }
        cur = transpose(&t, h, w, ch, workers);
    }
    cur
}

/// `for_each_row_chunk` over three row-major buffers at once,
/// with the kit helper's partitioning (contiguous row chunks,
/// one scoped thread per chunk). Used for the fused front pass,
/// which produces the sanitised frame, the luminance plane and
/// the bright-pass in a single traversal. All three buffers
/// must have the same row count (`a.len() / row_len_a`).
fn for_each_row_chunk3<A: Send, B: Send, C: Send>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    row_len_a: usize,
    row_len_b: usize,
    row_len_c: usize,
    workers: usize,
    run: impl Fn(usize, &mut [A], &mut [B], &mut [C]) + Sync,
) {
    if a.is_empty() || row_len_a == 0 {
        return;
    }
    let rows = a.len() / row_len_a;
    let workers = workers.clamp(1, rows);
    if workers == 1 {
        run(0, a, b, c);
        return;
    }
    let rpc = rows.div_ceil(workers);
    let run = &run;
    ae_plugin_kit::scoped::scope(|scope| {
        let mut rest_a = a;
        let mut rest_b = b;
        let mut rest_c = c;
        let mut y0 = 0usize;
        while !rest_a.is_empty() {
            let take = (rpc * row_len_a).min(rest_a.len());
            let (ca, ra) = rest_a.split_at_mut(take);
            let (cb, rb) = rest_b.split_at_mut(take / row_len_a * row_len_b);
            let (cc, rc) = rest_c.split_at_mut(take / row_len_a * row_len_c);
            rest_a = ra;
            rest_b = rb;
            rest_c = rc;
            let start = y0;
            y0 += take / row_len_a;
            scope.spawn(move || run(start, ca, cb, cc));
        }
    });
}

/// Horizontal-only box-Gaussian (the streak's vertical sigmas
/// are sub-half-pixel at half resolution, where the box cascade
/// is the identity — see `build_flare`).
fn gauss_blur_h(
    field: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    sigma: f32,
    workers: usize,
) -> Vec<f32> {
    let workers = stage_workers(w * h * ch, workers);
    let mut cur = field.to_vec();
    for width in box_widths(sigma) {
        if width > 1 {
            cur = box_blur_h(&cur, w, h, ch, width, workers);
        }
    }
    cur
}

// ---------------------------------------------------------------------------
// Source detection

/// A detected light: full-res position (on the 4 px detection
/// grid) and relative strength (top source = 1).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Source {
    x: f32,
    y: f32,
    strength: f32,
}

/// Find the frame's light sources from its luminance plane,
/// following the prototype's scoring (see the module docs).
/// Runs on a quarter-resolution box-averaged luminance with the
/// sigmas and minimum distance scaled by the same factor.
fn detect_sources(
    lum: &[f32],
    w: usize,
    h: usize,
    max_sources: usize,
    workers: usize,
) -> Vec<Source> {
    let dw = w.div_ceil(DETECT_DOWN);
    let dh = h.div_ceil(DETECT_DOWN);
    // Quarter-res luminance: box average of each 4×4 block
    // (partial blocks at the edges average what exists).
    let mut small = vec![0.0f32; dw * dh];
    let workers = stage_workers(dw * dh, workers);
    for_each_row_chunk(&mut small, dw, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(dw).enumerate() {
            let sy = (y0 + dy) * DETECT_DOWN;
            let y_end = (sy + DETECT_DOWN).min(h);
            for (sx4, cell) in row.iter_mut().enumerate() {
                let sx = sx4 * DETECT_DOWN;
                let x_end = (sx + DETECT_DOWN).min(w);
                let mut sum = 0.0f32;
                for yy in sy..y_end {
                    for xx in sx..x_end {
                        sum += lum[yy * w + xx];
                    }
                }
                *cell = sum / ((x_end - sx) * (y_end - sy)) as f32;
            }
        }
    });
    let scale = DETECT_DOWN as f32;
    let blurred = gauss_blur(
        &small,
        dw,
        dh,
        1,
        DETECT_BLUR_SIGMA / scale,
        DETECT_BLUR_SIGMA / scale,
        workers,
    );
    let mut score: Vec<f32> = small
        .iter()
        .zip(&blurred)
        .map(|(&l, &b)| {
            (l - b).max(0.0) * ((l - DETECT_WEIGHT_LO) / DETECT_WEIGHT_HI).clamp(0.0, 1.0)
        })
        .collect();
    score = gauss_blur(
        &score,
        dw,
        dh,
        1,
        DETECT_SMOOTH_SIGMA / scale,
        DETECT_SMOOTH_SIGMA / scale,
        workers,
    );
    let top = score.iter().fold(0.0f32, |a, &b| a.max(b));
    if !(top > DETECT_EPS) {
        return Vec::new();
    }
    // Greedy peaks: take the strongest remaining score, blank a
    // disc of the minimum distance around it, repeat. Scanning
    // in row-major order with a strict comparison keeps the
    // first of any tied maxima — fixed order, no hash maps.
    let min_d = DETECT_MIN_DIST / scale;
    let min_d2 = min_d * min_d;
    let rad = min_d.ceil() as i32;
    let mut work = score;
    let mut sources = Vec::new();
    for _ in 0..max_sources {
        let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in work.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if !(best_v > DETECT_KEEP_FRAC * top) {
            break;
        }
        let (px, py) = (best_i % dw, best_i / dw);
        sources.push(Source {
            x: (px * DETECT_DOWN) as f32,
            y: (py * DETECT_DOWN) as f32,
            strength: best_v / top,
        });
        for yy in (py as i32 - rad).max(0)..=(py as i32 + rad).min(dh as i32 - 1) {
            for xx in (px as i32 - rad).max(0)..=(px as i32 + rad).min(dw as i32 - 1) {
                let ddx = xx - px as i32;
                let ddy = yy - py as i32;
                if (ddx * ddx + ddy * ddy) as f32 <= min_d2 {
                    work[yy as usize * dw + xx as usize] = 0.0;
                }
            }
        }
    }
    sources
}

// ---------------------------------------------------------------------------
// Flare construction (half resolution)

/// The prototype's ellipse disc, from a squared normalised
/// distance: 1 inside, smoothstepping to 0 at distance 1, with
/// `soft` the transition width; exactly 0 beyond the
/// transition's reach (the bounding-box loops use this to skip
/// the sqrt for outside pixels).
fn disc_from_d2(d2: f32, soft: f32) -> f32 {
    let reach = 1.0 + soft;
    if d2 >= reach * reach {
        0.0
    } else {
        smoothstep01((1.0 - d2.sqrt()) / soft)
    }
}

/// Add `disc · colour · gain` over the ellipse's bounding box.
/// Rows are visited span by span: for each row the x-range the
/// disc can reach is solved analytically (one sqrt per row), so
/// the per-pixel loop only touches pixels inside the reach.
#[allow(clippy::too_many_arguments)]
fn add_disc(
    flare: &mut [f32],
    fw: usize,
    fh: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    soft: f32,
    colour: [f32; 3],
    gain: f32,
) {
    // The disc reaches normalised distance 1 + soft at most.
    let reach = 1.0 + soft;
    let rxm = rx.max(0.5);
    let rym = ry.max(0.5);
    let y0 = ((cy - rym * reach).floor() as i32).max(0);
    let y1 = ((cy + rym * reach).ceil() as i32).min(fh as i32 - 1);
    if y0 > y1 {
        return;
    }
    let irxm = 1.0 / rxm;
    for yy in y0..=y1 {
        let dy = (yy as f32 - cy) / rym;
        let q = reach * reach - dy * dy;
        if q <= 0.0 {
            continue;
        }
        let half = rxm * q.sqrt();
        let x0 = ((cx - half).floor() as i32).max(0);
        let x1 = ((cx + half).ceil() as i32).min(fw as i32 - 1);
        for xx in x0..=x1 {
            let dx = (xx as f32 - cx) * irxm;
            let d = disc_from_d2(dx * dx + dy * dy, soft);
            if d > 0.0 {
                let i = (yy as usize * fw + xx as usize) * 3;
                for c in 0..3 {
                    flare[i + c] += d * colour[c] * gain;
                }
            }
        }
    }
}

/// Add one ghost: `disc · 0.42 + rim · 0.30`, the rim being the
/// outer disc minus the 0.78-scaled inner disc, clipped at 0.
/// Same row-span iteration as [`add_disc`].
#[allow(clippy::too_many_arguments)]
fn add_ghost(
    flare: &mut [f32],
    fw: usize,
    fh: usize,
    cx: f32,
    cy: f32,
    r: f32,
    squeeze: f32,
    colour: [f32; 3],
    gain: f32,
) {
    let ry = r * squeeze;
    let reach = 1.0 + GHOST_SOFT;
    let rm = r.max(0.5);
    let rym = ry.max(0.5);
    let irm = (r * GHOST_RIM_INNER).max(0.5);
    let irym = (ry * GHOST_RIM_INNER).max(0.5);
    let y0 = ((cy - rym * reach).floor() as i32).max(0);
    let y1 = ((cy + rym * reach).ceil() as i32).min(fh as i32 - 1);
    if y0 > y1 {
        return;
    }
    let irmul = 1.0 / rm;
    let iirmul = 1.0 / irm;
    let reach2 = reach * reach;
    for yy in y0..=y1 {
        let y = yy as f32;
        let dy = (y - cy) / rym;
        let idy = (y - cy) / irym;
        let q = reach2 - dy * dy;
        if q <= 0.0 {
            continue;
        }
        let half = rm * q.sqrt();
        let x0 = ((cx - half).floor() as i32).max(0);
        let x1 = ((cx + half).ceil() as i32).min(fw as i32 - 1);
        let idy2 = idy * idy;
        for xx in x0..=x1 {
            let x = xx as f32;
            let dx = (x - cx) * irmul;
            let disc = disc_from_d2(dx * dx + dy * dy, GHOST_SOFT);
            if disc <= 0.0 {
                continue;
            }
            let idx = (x - cx) * iirmul;
            let id2 = idx * idx + idy2;
            // The inner disc is exactly 0 beyond its own reach,
            // which is most of the outer disc's area.
            let inner = if id2 >= reach2 {
                0.0
            } else {
                disc_from_d2(id2, GHOST_SOFT)
            };
            let shape = disc * GHOST_DISC_W + (disc - inner).clamp(0.0, 1.0) * GHOST_RIM_W;
            let i = (yy as usize * fw + xx as usize) * 3;
            for c in 0..3 {
                flare[i + c] += shape * colour[c] * gain;
            }
        }
    }
}

/// Render the flare into a half-resolution RGB buffer (flat,
/// 3 channels). `bp` is the full-res bright-pass (flat, 3
/// channels); sources carry full-res positions.
fn build_flare(
    s: &Settings,
    bp: &[f32],
    w: usize,
    h: usize,
    sources: &[Source],
    workers: usize,
) -> (Vec<f32>, usize, usize) {
    let fw = w.div_ceil(2);
    let fh = h.div_ceil(2);
    // Half-res bright-pass: 2×2 box average (partial at edges).
    let mut bp2 = vec![0.0f32; fw * fh * 3];
    for_each_row_chunk(&mut bp2, fw * 3, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(fw * 3).enumerate() {
            let sy = (y0 + dy) * 2;
            let y_end = (sy + 2).min(h);
            for xx in 0..fw {
                let sx = xx * 2;
                let x_end = (sx + 2).min(w);
                let n = ((x_end - sx) * (y_end - sy)) as f32;
                for c in 0..3 {
                    let mut sum = 0.0f32;
                    for yy in sy..y_end {
                        for xxx in sx..x_end {
                            sum += bp[(yy * w + xxx) * 3 + c];
                        }
                    }
                    row[xx * 3 + c] = sum / n;
                }
            }
        }
    });
    let mut flare = vec![0.0f32; fw * fh * 3];

    // --- Streak: every source seeds its own bright patch, then
    // one shared pair of horizontal smears (the prototype blurs
    // the summed seed field, which is what makes close sources
    // merge into one continuous streak).
    if s.streak_intensity > 0.0 {
        let mut seeds = vec![0.0f32; fw * fh * 3];
        let pr = (SEED_PATCH_R * 0.5).round() as i32; // 12 px full-res → 6
                                                      // Rows any seed patch touches. The streak's vertical
                                                      // sigmas are sub-half-pixel at half resolution (0.4 and
                                                      // 0.15), where the box cascade is exactly the identity,
                                                      // so streak energy never leaves these rows: the smears
                                                      // run on the gathered rows only (a ~7x saving at 1080p).
                                                      // If a future sigma ever made the vertical cascade
                                                      // non-trivial, the full-field path below still applies.
        let mut seed_row = vec![false; fh];
        for src in sources {
            let cxh = (src.x * 0.5) as i32;
            let cyh = (src.y * 0.5) as i32;
            for yy in (cyh - pr).max(0)..=(cyh + pr).min(fh as i32 - 1) {
                seed_row[yy as usize] = true;
                for xx in (cxh - pr).max(0)..=(cxh + pr).min(fw as i32 - 1) {
                    let i = (yy as usize * fw + xx as usize) * 3;
                    for c in 0..3 {
                        seeds[i + c] += bp2[i + c] * src.strength;
                    }
                }
            }
        }
        let sx_full = (w as f32 * s.streak_len / 6.0).max(2.0);
        let gain = STREAK_TOTAL_GAIN * s.streak_intensity;
        let rows: Vec<usize> = (0..fh).filter(|&y| seed_row[y]).collect();
        let vertical_identity = box_widths(STREAK_BODY_SIGMA_Y * 0.5) == [1, 1, 1]
            && box_widths(STREAK_CORE_SIGMA_Y * 0.5) == [1, 1, 1];
        if vertical_identity && !rows.is_empty() {
            let rh = rows.len();
            let mut compact = vec![0.0f32; rh * fw * 3];
            for (j, &y) in rows.iter().enumerate() {
                compact[j * fw * 3..(j + 1) * fw * 3]
                    .copy_from_slice(&seeds[y * fw * 3..(y + 1) * fw * 3]);
            }
            let body = gauss_blur_h(&compact, fw, rh, 3, sx_full * 0.5, workers);
            let core = gauss_blur_h(
                &compact,
                fw,
                rh,
                3,
                sx_full * STREAK_CORE_LEN_MUL * 0.5,
                workers,
            );
            for (j, &y) in rows.iter().enumerate() {
                let src_base = j * fw * 3;
                let dst_base = y * fw * 3;
                for x in 0..fw * 3 {
                    let c = x % 3;
                    flare[dst_base + x] += (body[src_base + x] * STREAK_BODY_GAIN
                        + core[src_base + x] * STREAK_CORE_GAIN)
                        * STREAK_TINT[c]
                        * gain;
                }
            }
        } else {
            let body = gauss_blur(
                &seeds,
                fw,
                fh,
                3,
                sx_full * 0.5,
                STREAK_BODY_SIGMA_Y * 0.5,
                workers,
            );
            let core = gauss_blur(
                &seeds,
                fw,
                fh,
                3,
                sx_full * STREAK_CORE_LEN_MUL * 0.5,
                STREAK_CORE_SIGMA_Y * 0.5,
                workers,
            );
            for_each_row_chunk(&mut flare, fw * 3, workers, |y0, chunk| {
                for (dy, row) in chunk.chunks_mut(fw * 3).enumerate() {
                    let base = (y0 + dy) * fw * 3;
                    for (j, cell) in row.iter_mut().enumerate() {
                        let c = j % 3;
                        *cell += (body[base + j] * STREAK_BODY_GAIN
                            + core[base + j] * STREAK_CORE_GAIN)
                            * STREAK_TINT[c]
                            * gain;
                    }
                }
            });
        }
    }

    // --- Halo + ghost train per source (fixed table order,
    // sequential adds: deterministic by construction).
    let base_r_h = (w.min(h) as f32 * BASE_R_FRAC) * 0.5;
    let cxh = w as f32 * 0.25;
    let cyh = h as f32 * 0.25;
    for src in sources {
        // Source colour: bright-pass at the source pixel,
        // normalised by its max (the prototype's `col`).
        let bi = (src.y as usize * w + src.x as usize) * 3;
        let mut col = [bp[bi], bp[bi + 1], bp[bi + 2]];
        let m = col[0].max(col[1]).max(col[2]);
        if m > DETECT_EPS {
            col = [col[0] / m, col[1] / m, col[2] / m];
        }
        let sxh = src.x * 0.5;
        let syh = src.y * 0.5;
        // Halo: the anamorphic aperture's bokeh at the source.
        let halo_r = base_r_h * HALO_R_SCALE;
        let halo_colour = [
            col[0] * HALO_SRC_MIX + HALO_TINT[0] * (1.0 - HALO_SRC_MIX),
            col[1] * HALO_SRC_MIX + HALO_TINT[1] * (1.0 - HALO_SRC_MIX),
            col[2] * HALO_SRC_MIX + HALO_TINT[2] * (1.0 - HALO_SRC_MIX),
        ];
        add_disc(
            &mut flare,
            fw,
            fh,
            sxh,
            syh,
            halo_r,
            halo_r * s.squeeze,
            HALO_SOFT,
            halo_colour,
            HALO_GAIN * src.strength,
        );
        // Ghost train along the optical axis.
        if s.ghost_intensity > 0.0 {
            let vx = cxh - sxh;
            let vy = cyh - syh;
            for &(f, rscale, tint, gstr) in &GHOSTS {
                let gx = cxh + vx * f;
                let gy = cyh + vy * f;
                if gx < -base_r_h
                    || gx >= fw as f32 + base_r_h
                    || gy < -base_r_h
                    || gy >= fh as f32 + base_r_h
                {
                    continue;
                }
                let r = base_r_h * rscale * GHOST_R_BOOST;
                let near =
                    ((gx - sxh) * (gx - sxh) + (gy - syh) * (gy - syh)).sqrt() / base_r_h.max(1e-6);
                let atten =
                    (1.0 / (1.0 + GHOST_ATTEN * f)) * ((near - 0.35) / 0.65).clamp(0.15, 1.0);
                let gain = gstr * GHOST_GAIN * s.ghost_intensity * src.strength * atten;
                let colour = [
                    (tint[0] * TINT_DESAT + (1.0 - TINT_DESAT))
                        * (col[0] * GHOST_SRC_MIX + (1.0 - GHOST_SRC_MIX)),
                    (tint[1] * TINT_DESAT + (1.0 - TINT_DESAT))
                        * (col[1] * GHOST_SRC_MIX + (1.0 - GHOST_SRC_MIX)),
                    (tint[2] * TINT_DESAT + (1.0 - TINT_DESAT))
                        * (col[2] * GHOST_SRC_MIX + (1.0 - GHOST_SRC_MIX)),
                ];
                add_ghost(&mut flare, fw, fh, gx, gy, r, s.squeeze, colour, gain);
            }
        }
    }
    (flare, fw, fh)
}

// ---------------------------------------------------------------------------
// Render

fn workers_for_frame(w: usize, h: usize) -> usize {
    workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS)
}

/// Render the effect at the kit's worker decision.
pub fn render(settings: Settings, input: &Image) -> Image {
    render_with_workers(
        settings,
        input,
        workers_for_frame(input.width, input.height),
    )
}

/// Render with an explicit worker count (the preview's timing
/// sweep and the worker-invariance tests use this; the output is
/// bit-identical for every count).
pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let sanitize_px = |p: &[f32; 4]| {
        [
            finite_or_zero(p[0]),
            finite_or_zero(p[1]),
            finite_or_zero(p[2]),
            sanitize(p[3], 0.0, 1.0, 0.0),
        ]
    };
    if w == 0 || h == 0 || s.intensity == 0.0 {
        let clean: Vec<[f32; 4]> = input.pixels.iter().map(sanitize_px).collect();
        return Image::new(w, h, clean);
    }
    // Fused front pass: the sanitised frame, the luminance
    // plane and the bright-pass in one traversal.
    let mut clean = vec![[0.0f32; 4]; w * h];
    let mut lum = vec![0.0f32; w * h];
    let mut bp = vec![0.0f32; w * h * 3];
    for_each_row_chunk3(
        &mut clean,
        &mut lum,
        &mut bp,
        w,
        w,
        w * 3,
        workers,
        |y0, clean_c, lum_c, bp_c| {
            for (dy, crow) in clean_c.chunks_mut(w).enumerate() {
                let y = y0 + dy;
                let src = &input.pixels[y * w..(y + 1) * w];
                let lrow = &mut lum_c[dy * w..(dy + 1) * w];
                let brow = &mut bp_c[dy * w * 3..(dy + 1) * w * 3];
                for x in 0..w {
                    let px = sanitize_px(&src[x]);
                    crow[x] = px;
                    let l = LUMA[0] * px[0] + LUMA[1] * px[1] + LUMA[2] * px[2];
                    lrow[x] = l;
                    let weight = smoothstep01((l - s.threshold) / KNEE);
                    brow[x * 3] = px[0] * weight;
                    brow[x * 3 + 1] = px[1] * weight;
                    brow[x * 3 + 2] = px[2] * weight;
                }
            }
        },
    );
    let sources = detect_sources(&lum, w, h, s.sources as usize, workers);
    if sources.is_empty() {
        return Image::new(w, h, clean);
    }
    let (flare, fw, fh) = build_flare(&s, &bp, w, h, &sources, workers);
    // Composite: out = clean + bilinear(flare) · intensity.
    // The horizontal taps depend only on x, so they are computed
    // once per column instead of once per pixel (identical
    // values, just hoisted).
    let mut out = clean;
    let fx_scale = fw as f32 / w as f32;
    let fy_scale = fh as f32 / h as f32;
    let xtaps: Vec<(usize, usize, f32)> = (0..w)
        .map(|x| {
            let fx = ((x as f32 + 0.5) * fx_scale - 0.5).clamp(0.0, (fw - 1) as f32);
            let xa = fx.floor() as usize;
            (xa, (xa + 1).min(fw - 1), fx - xa as f32)
        })
        .collect();
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            let fy = ((y as f32 + 0.5) * fy_scale - 0.5).clamp(0.0, (fh - 1) as f32);
            let ya = fy.floor() as usize;
            let yb = (ya + 1).min(fh - 1);
            let ty = fy - ya as f32;
            let row_a = ya * fw * 3;
            let row_b = yb * fw * 3;
            for (x, px) in row.iter_mut().enumerate() {
                let (xa, xb, tx) = xtaps[x];
                let (oa, ob) = (row_a + xa * 3, row_a + xb * 3);
                let (oa2, ob2) = (row_b + xa * 3, row_b + xb * 3);
                for c in 0..3 {
                    let top = flare[oa + c] * (1.0 - tx) + flare[ob + c] * tx;
                    let bot = flare[oa2 + c] * (1.0 - tx) + flare[ob2 + c] * tx;
                    px[c] += (top * (1.0 - ty) + bot * ty) * s.intensity;
                }
            }
        }
    });
    Image::new(w, h, out)
}

/// Render the requested region of the output. The effect is
/// global, so this renders the full frame from the full input
/// and crops — the region always sees the whole layer's lights.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    render(settings, input).crop(region)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize, px: [f32; 4]) -> Image {
        Image::new(w, h, vec![px; w * h])
    }

    fn set_block(img: &mut Image, cx: usize, cy: usize, half: usize, px: [f32; 4]) {
        for y in cy.saturating_sub(half)..=(cy + half).min(img.height - 1) {
            for x in cx.saturating_sub(half)..=(cx + half).min(img.width - 1) {
                img.pixels[y * img.width + x] = px;
            }
        }
    }

    fn at(img: &Image, x: usize, y: usize) -> [f32; 4] {
        img.pixels[y * img.width + x]
    }

    #[test]
    fn defaults_are_the_briefs() {
        let d = Settings::default();
        assert_eq!(d.threshold, 0.55);
        assert_eq!(d.intensity, 1.0);
        assert_eq!(d.streak_len, 0.55);
        assert_eq!(d.streak_intensity, 1.0);
        assert_eq!(d.ghost_intensity, 1.0);
        assert_eq!(d.squeeze, 1.8);
        assert_eq!(d.sources, 5);
    }

    #[test]
    fn settings_are_sanitized() {
        let s = Settings {
            threshold: f32::NAN,
            intensity: 99.0,
            streak_len: -1.0,
            streak_intensity: f32::INFINITY,
            ghost_intensity: 1.5,
            squeeze: 0.5,
            sources: 42,
        }
        .sanitized();
        assert_eq!(s.threshold, 0.55);
        assert_eq!(s.intensity, INTENSITY_MAX);
        assert_eq!(s.streak_len, 0.0);
        assert_eq!(s.streak_intensity, 1.0);
        assert_eq!(s.ghost_intensity, 1.5);
        assert_eq!(s.squeeze, SQUEEZE_MIN);
        assert_eq!(s.sources, SOURCES_MAX);
    }

    #[test]
    fn box_widths_match_variance_targets() {
        // Width-1 boxes are identity: sub-half-pixel sigmas blur
        // (almost) not at all.
        assert_eq!(box_widths(0.15), [1, 1, 1]);
        assert_eq!(box_widths(0.0), [1, 1, 1]);
        // Larger sigmas pick odd widths whose summed box variance
        // (b² − 1)/12 lands near σ².
        for sigma in [0.75f32, 2.25, 9.0, 80.0, 272.0] {
            let ws = box_widths(sigma);
            assert!(
                ws.iter().all(|b| b % 2 == 1 && *b >= 1),
                "sigma {sigma}: {ws:?}"
            );
            let var: f32 = ws.iter().map(|b| (b * b - 1) as f32 / 12.0).sum();
            assert!(
                (var - sigma * sigma).abs() <= (sigma * sigma).max(1.0) * 0.35,
                "sigma {sigma}: variance {var} vs {}",
                sigma * sigma
            );
        }
    }

    #[test]
    fn dark_frame_without_sources_is_identity() {
        // Everything below the detection brightness weight's
        // floor (lum ≤ 0.45): no sources, flare exactly 0.
        let mut img = frame(64, 48, [0.0, 0.0, 0.0, 1.0]);
        for (i, px) in img.pixels.iter_mut().enumerate() {
            let v = (i % 29) as f32 / 100.0; // 0.00..=0.28
            *px = [v, v * 0.5, v * 0.25, 1.0];
        }
        let out = render(Settings::default(), &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn intensity_zero_is_identity_even_with_sources() {
        let mut img = frame(200, 120, [0.0, 0.0, 0.0, 1.0]);
        set_block(&mut img, 40, 60, 4, [1.0, 1.0, 1.0, 1.0]);
        let s = Settings {
            intensity: 0.0,
            ..Settings::default()
        };
        let out = render(s, &img);
        assert_eq!(out.pixels, img.pixels);
    }

    #[test]
    fn detection_finds_one_block_as_one_source() {
        let mut img = frame(400, 240, [0.0, 0.0, 0.0, 1.0]);
        set_block(&mut img, 100, 120, 4, [1.0, 1.0, 1.0, 1.0]);
        let mut lum = vec![0.0f32; img.width * img.height];
        for (cell, px) in lum.iter_mut().zip(&img.pixels) {
            *cell = LUMA[0] * px[0] + LUMA[1] * px[1] + LUMA[2] * px[2];
        }
        let sources = detect_sources(&lum, img.width, img.height, 5, 1);
        assert_eq!(sources.len(), 1, "sources: {sources:?}");
        assert!((sources[0].x - 100.0).abs() <= 4.0, "x = {}", sources[0].x);
        assert!((sources[0].y - 120.0).abs() <= 4.0, "y = {}", sources[0].y);
        assert_eq!(sources[0].strength, 1.0);
    }

    /// The brief's look test: one bright block left of centre on
    /// a black frame must throw a horizontal streak along its own
    /// row and a ghost train on the optical axis — the f = 1
    /// ghost sits at the mirror point (300, 120), brighter than
    /// the off-axis point at the same distance from the centre.
    #[test]
    fn one_dot_makes_a_streak_and_axis_ghosts() {
        let mut img = frame(400, 240, [0.0, 0.0, 0.0, 1.0]);
        set_block(&mut img, 100, 120, 4, [1.0, 1.0, 1.0, 1.0]);
        let out = render(Settings::default(), &img);
        // Streak: on the source row, 60 px toward the centre,
        // the blue channel (coating tint 1.25) is clearly lit;
        // 40 px off the row it is not.
        let row_blue = at(&out, 160, 120)[2];
        let off_blue = at(&out, 160, 80)[2];
        assert!(row_blue > 0.02, "streak row blue = {row_blue}");
        assert!(
            off_blue < row_blue * 0.25,
            "off-row blue {off_blue} vs row {row_blue}"
        );
        // Ghost: the mirror point on the axis carries energy;
        // the off-axis point 60 px above it does not.
        let ghost = at(&out, 300, 120);
        let ghost_e = ghost[0] + ghost[1] + ghost[2];
        let off = at(&out, 300, 60);
        let off_e = off[0] + off[1] + off[2];
        assert!(ghost_e > 0.03, "mirror ghost energy = {ghost_e}");
        assert!(off_e < ghost_e * 0.3, "off-axis {off_e} vs ghost {ghost_e}");
        // Alpha passes through untouched everywhere.
        assert!(out.pixels.iter().all(|p| p[3] == 1.0));
    }

    #[test]
    fn worker_count_does_not_change_a_single_bit() {
        let mut img = frame(320, 180, [0.05, 0.04, 0.08, 1.0]);
        set_block(&mut img, 60, 90, 5, [1.0, 0.9, 0.7, 1.0]);
        set_block(&mut img, 250, 60, 3, [0.8, 0.95, 1.0, 1.0]);
        let s = Settings::default();
        let one = render_with_workers(s, &img, 1);
        let eight = render_with_workers(s, &img, 8);
        assert_eq!(one.pixels.len(), eight.pixels.len());
        for (a, b) in one.pixels.iter().zip(&eight.pixels) {
            for c in 0..4 {
                assert_eq!(a[c].to_bits(), b[c].to_bits(), "channel {c}");
            }
        }
    }

    #[test]
    fn region_render_is_the_full_render_cropped() {
        let mut img = frame(320, 180, [0.05, 0.04, 0.08, 1.0]);
        set_block(&mut img, 60, 90, 5, [1.0, 0.9, 0.7, 1.0]);
        let s = Settings::default();
        let region = Region {
            x: 50,
            y: 40,
            width: 120,
            height: 90,
        };
        let cropped = render(s, &img).crop(region);
        let direct = render_region(s, &img, region);
        assert_eq!(direct.width, cropped.width);
        assert_eq!(direct.height, cropped.height);
        assert_eq!(direct.pixels, cropped.pixels);
    }

    #[test]
    fn nonfinite_inputs_stay_finite() {
        let mut img = frame(120, 90, [0.1, 0.1, 0.1, 1.0]);
        set_block(&mut img, 30, 45, 4, [1.0, 1.0, 1.0, 1.0]);
        img.pixels[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        img.pixels[500] = [f32::INFINITY, 0.5, 0.5, 2.0];
        let out = render(Settings::default(), &img);
        assert!(out.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn alpha_is_passed_through_with_flare_present() {
        let mut img = frame(200, 120, [0.0, 0.0, 0.0, 0.5]);
        set_block(&mut img, 40, 60, 4, [1.0, 1.0, 1.0, 0.25]);
        let out = render(Settings::default(), &img);
        for (o, i) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(o[3], i[3]);
        }
        // And the flare really is present (the test above is not
        // vacuously guarding an identity render).
        assert!(at(&out, 100, 60)[2] > 0.0);
    }
    #[test]
    fn zero_sources_is_identity_and_wide_gains_stay_finite() {
        let (w, h) = (96usize, 64usize);
        let mut px = vec![[0.1f32, 0.1, 0.1, 1.0]; w * h];
        for y in 28..36 {
            for x in 40..48 {
                px[y * w + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        let img = Image::new(w, h, px);
        let none = render(
            Settings {
                sources: 0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(
            none.pixels,
            render(
                Settings {
                    intensity: 0.0,
                    ..Settings::default()
                },
                &img
            )
            .pixels
        );
        let hot = Settings {
            intensity: INTENSITY_MAX,
            streak_len: STREAK_LEN_MAX,
            streak_intensity: STREAK_INTENSITY_MAX,
            ghost_intensity: GHOST_INTENSITY_MAX,
            sources: SOURCES_MAX,
            ..Settings::default()
        };
        assert!(render(hot, &img)
            .pixels
            .iter()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    #[ignore]
    fn zz_range_bench() {
        let (w, h) = (1920usize, 1080usize);
        let mut px = vec![[0.05f32, 0.05, 0.05, 1.0]; w * h];
        for k in 0..40 {
            let (cx, cy) = (100 + k * 43 % 1700, 80 + k * 97 % 900);
            for y in cy..cy + 10 {
                for x in cx..cx + 10 {
                    px[y * w + x] = [1.0, 1.0, 1.0, 1.0];
                }
            }
        }
        let img = Image::new(w, h, px);
        for (name, s) in [
            ("default", Settings::default()),
            (
                "old max",
                Settings {
                    sources: 8,
                    streak_len: 1.0,
                    intensity: 3.0,
                    ..Settings::default()
                },
            ),
            (
                "new max",
                Settings {
                    sources: SOURCES_MAX,
                    streak_len: STREAK_LEN_MAX,
                    intensity: INTENSITY_MAX,
                    streak_intensity: STREAK_INTENSITY_MAX,
                    ghost_intensity: GHOST_INTENSITY_MAX,
                    ..Settings::default()
                },
            ),
        ] {
            let t = std::time::Instant::now();
            let _ = render(s, &img);
            eprintln!("BENCH {name}: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }
}
