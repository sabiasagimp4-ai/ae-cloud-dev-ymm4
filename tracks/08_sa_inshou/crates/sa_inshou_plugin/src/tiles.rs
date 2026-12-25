//! Paints the brush strokes of one tile, eight pixels at a time.
//!
//! Strokes pile up some twenty deep and nearly all of that is hidden. A
//! stroke blends as `o += k (v - o)`; with `k = 1` and `v / 2 <= o <= 2 v` the
//! subtraction is exact (Sterbenz), so the pixel becomes `v` whatever `o` was.
//! One pass from the top finds the uppermost stroke of every pixel for which
//! that holds, and the painting starts there: not a bit changes.
//!
//! Designed in `blood/effects/08_sa_inshou/tile.blood`.

use super::{
    fix, highlight_fade, smoothstep, Canvas, Plan, Stroke, BOUND_HI, BOUND_HI2, BOUND_LO,
    BOUND_LO2, EDGE_WOBBLE, LINE_HI, LINE_KEEP, LINE_LO, LINE_RADIUS, ONE,
};
use ae_detmath::Lattice1;
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
use ae_plugin_kit::image::finite_or_zero;
use ae_plugin_kit::pixels::Rgba;

/// Side of the square tiles the painting is split into (rendered pixels).
pub const TILE: usize = 128;
/// Groups of eight pixels in a row of a tile.
const ACROSS: usize = TILE / 8;

/// Eight neighbouring pixels, channel by channel.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct Eight(pub [[f32; 8]; 4]);

/// The picture and the canvas of a tile (premultiplied), and working space.
/// Rows are `ACROSS` groups wide whatever the tile's width.
pub struct Tile {
    /// Layer position of the top left pixel (rendered pixels).
    pub x: i64,
    pub y: i64,
    pub w: usize,
    pub h: usize,
    picture: Vec<Eight>,
    canvas: Vec<Eight>,
    /// For every pixel the first stroke that shows there (counted from 1).
    first: Vec<Ranks>,
    blocks: Vec<Block>,
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Ranks([u32; 8]);

/// What is known about 8 x 8 pixels, per channel.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Block {
    /// The picture's smallest and largest values.
    picture: [Rgba; 2],
    /// Bounds of anything the canvas can hold at any time.
    canvas: [Rgba; 2],
}

impl Default for Tile {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            picture: vec![Eight([[0.0; 8]; 4]); ACROSS * TILE],
            canvas: vec![Eight([[0.0; 8]; 4]); ACROSS * TILE],
            first: vec![Ranks([0; 8]); ACROSS * TILE],
            blocks: vec![
                Block {
                    picture: [[0.0; 4]; 2],
                    canvas: [[0.0; 4]; 2],
                };
                ACROSS * TILE.div_ceil(8)
            ],
        }
    }
}

impl Tile {
    /// Starts a tile at the layer pixel `at`; `row(y)` is the picture in it.
    pub fn start<'a>(
        &mut self,
        at: (i64, i64),
        (w, h): (usize, usize),
        row: impl Fn(usize) -> &'a [Rgba],
    ) {
        (self.x, self.y, self.w, self.h) = (at.0, at.1, w, h);
        for y in 0..h {
            let to = &mut self.picture[y * ACROSS..][..w.div_ceil(8)];
            for (g, px) in to.iter_mut().zip(row(y)[..w].chunks(8)) {
                for (x, p) in px.iter().enumerate() {
                    for c in 0..4 {
                        g.0[c][x] = p[c];
                    }
                }
                // Beyond the edge: more of the last pixel.
                for x in px.len()..8 {
                    for c in 0..4 {
                        g.0[c][x] = px[px.len() - 1][c];
                    }
                }
            }
        }
        self.canvas[..h * ACROSS].copy_from_slice(&self.picture[..h * ACROSS]);
    }

    /// Paints `strokes` in the given order.
    pub fn paint(&mut self, p: &Plan, strokes: &[Stroke], order: &[u32]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            unsafe { avx2::paint(self, p, strokes, order) };
            return;
        }
        for &i in order {
            self.paint_one(p, &strokes[i as usize]);
        }
    }

    /// Paints one stroke, pixel by pixel: the definition of the result.
    fn paint_one(&mut self, p: &Plan, s: &Stroke) {
        let (inv_x, inv_y) = (1.0 / p.sx, 1.0 / p.sy);
        // Rendered pixels per full-resolution pixel.
        let aa_px = 1.0 / p.aa;
        let tex = texture(p, s);
        let Some((xs, ys)) = self.covered(s) else {
            return;
        };
        let Edge {
            rr,
            ll,
            len,
            wob_max,
            ..
        } = Edge::new(p, s, tex);
        let (lat_w, lat_s) = if tex > 0.0 {
            (
                Lattice1::new(s.grain, 0, -ll / len * 3.0, ll / len * 3.0),
                Lattice1::new(
                    s.grain,
                    1,
                    -rr / s.radius * 3.5 + 4.0,
                    rr / s.radius * 3.5 + 4.0,
                ),
            )
        } else {
            (Lattice1::new(0, 0, 1.0, 0.0), Lattice1::new(0, 0, 1.0, 0.0))
        };
        for y in ys.0..=ys.1 {
            let fy = ((self.y + y as i64) as f64 + 0.5) * inv_y - s.cy;
            for x in xs.0..=xs.1 {
                let fx = ((self.x + x as i64) as f64 + 0.5) * inv_x - s.cx;
                let along = fx * s.dir.0 + fy * s.dir.1;
                let across = fy * s.dir.0 - fx * s.dir.1;
                let t = along.clamp(-s.half, s.half);
                let da = along - t;
                let dist = (da * da + across * across).sqrt();
                // Position along the stroke in -1..1 (round ends included).
                let u = along / (s.half + s.radius);
                let taper = if tex > 0.0 {
                    1.0 - tex * 0.25 * (u + 1.0) * 0.5
                } else {
                    1.0
                };
                // radius <= s.radius taper+ wob_max, so beyond this k is 0.
                if !(dist <= s.radius * taper.max(0.0) * wob_max + p.aa) {
                    continue;
                }
                // Island boundary: a stroke stops where the picture is far
                // from its sampled colour.
                let at = y * ACROSS + x / 8;
                let q = &self.picture[at].0;
                let d2: f32 = (0..4).map(|c| (q[c][x % 8] - s.sampled[c]).powi(2)).sum();
                let d2f = d2 as f64;
                let bound = if d2f < BOUND_LO2 {
                    1.0f32
                } else if d2f > BOUND_HI2 {
                    continue;
                } else {
                    1.0 - smoothstep(BOUND_LO, BOUND_HI, d2.sqrt() as f64) as f32
                };
                let (radius, shade) = if tex > 0.0 {
                    // Taper towards the end, a wobbly edge, bristle streaks.
                    let wobble = 1.0 + tex * 2.0 * EDGE_WOBBLE * (lat_w.value(u * 3.0) - 0.5);
                    let streak = lat_s.value(across / s.radius * 3.5 + 4.0);
                    (s.radius * taper * wobble, 1.0 + tex * 0.35 * (streak - 0.5))
                } else {
                    (s.radius, 1.0)
                };
                let mut k = ((radius - dist) * aa_px + 0.5).clamp(0.0, 1.0) as f32;
                if k > 0.0 {
                    k *= bound;
                }
                if k > 0.0 {
                    let o = &mut self.canvas[at].0;
                    let sh = shade as f32;
                    for c in 0..3 {
                        o[c][x % 8] += k * (s.paint[c] * sh - o[c][x % 8]);
                    }
                    o[3][x % 8] += k * (s.paint[3] - o[3][x % 8]);
                }
            }
        }
    }

    /// Puts the input's thin dark lines back over the strokes: a pixel clearly
    /// darker than the mean of the small window around it is part of a line
    /// (line art, lashes, hair strands), which strokes would break up.
    pub fn keep_lines(&mut self, p: &Plan, canvas: &Canvas) {
        let rx = (LINE_RADIUS * p.sx).round().max(1.0) as i64;
        let ry = (LINE_RADIUS * p.sy).round().max(1.0) as i64;
        // Buffer columns of the tile and the windows around it.
        let x0 = self.x - canvas.ox;
        let (c0, c1) = (
            (x0 - rx).max(0),
            (x0 + self.w as i64 + rx).min(canvas.w as i64),
        );
        let row = |y: i64| &canvas.pre[y as usize * canvas.w..][c0 as usize..c1 as usize];
        // Sums of the columns over the rows of the window: at most 7 x 7
        // numbers of 23 bits, so 32 bits are plenty.
        let mut columns = [[0i32; 4]; TILE + 8];
        let columns = &mut columns[..(c1 - c0) as usize];
        let (mut top, mut end) = (0, 0);
        for y in 0..self.h {
            let ly = self.y - canvas.oy + y as i64;
            let (a, b) = ((ly - ry).max(0), (ly + ry + 1).min(canvas.h as i64));
            if y == 0 {
                (top, end) = (a, a);
            }
            for y in end..b {
                add_row(columns, row(y), false);
            }
            for y in top..a {
                add_row(columns, row(y), true);
            }
            (top, end) = (a, b);
            let mut window = [0i32; 4];
            let at = |x: i64| (x0 + x - c0) as usize;
            for c in &columns[..at(rx.min(c1 - x0))] {
                (0..4).for_each(|k| window[k] += c[k]);
            }
            for x in 0..self.w as i64 {
                // Column x + rx comes in, x - rx - 1 goes out.
                if x0 + x + rx < c1 {
                    let c = columns[at(x + rx)];
                    (0..4).for_each(|k| window[k] += c[k]);
                }
                if x0 + x - rx - 1 >= c0 {
                    let c = columns[at(x - rx - 1)];
                    (0..4).for_each(|k| window[k] -= c[k]);
                }
                let nx = (x0 + x + rx + 1).min(c1) - (x0 + x - rx).max(c0);
                self.keep_line(x as usize, y, &window, (nx * (b - a)) as f64);
            }
        }
    }

    /// One pixel of [`Self::keep_lines`], from the sums of the `n` pixels
    /// around it.
    #[inline(always)]
    fn keep_line(&mut self, x: usize, y: usize, window: &[i32; 4], n: f64) {
        let at = y * ACROSS + x / 8;
        let q = std::array::from_fn(|c| self.picture[at].0[c][x % 8]);
        let k = line_strength(q, window, n);
        if k > 0.0 {
            for c in 0..4 {
                let o = &mut self.canvas[at].0[c][x % 8];
                *o += k * (q[c] - *o);
            }
        }
    }

    /// The straight result of row `y`, mixed with the picture (in whole
    /// eights of pixels).
    pub fn finish(&self, y: usize, mix: f32, out: &mut [Rgba; TILE]) {
        let row = y * ACROSS..y * ACROSS + self.w.div_ceil(8);
        let rows = self.picture[row.clone()].iter().zip(&self.canvas[row]);
        for ((q, o), out) in rows.zip(out.chunks_exact_mut(8)) {
            for (x, out) in out.iter_mut().enumerate() {
                *out = unpremultiply(std::array::from_fn(|c| {
                    q.0[c][x] + mix * (o.0[c][x] - q.0[c][x])
                }));
            }
        }
    }

    /// Columns and rows of the tile (inclusive) in the stroke's box.
    #[inline]
    fn covered(&self, s: &Stroke) -> Option<((usize, usize), (usize, usize))> {
        let b = s.area.map(|v| v as i64);
        let (xa, xb) = (
            (b[0] - self.x).max(0),
            (b[2] - self.x).min(self.w as i64 - 1),
        );
        let (ya, yb) = (
            (b[1] - self.y).max(0),
            (b[3] - self.y).min(self.h as i64 - 1),
        );
        (xa <= xb && ya <= yb).then_some(((xa as usize, xb as usize), (ya as usize, yb as usize)))
    }
}

/// Adds a row of the picture to the column sums, or takes it away.
#[inline(always)]
fn add_row(columns: &mut [[i32; 4]], row: &[Rgba], away: bool) {
    for (s, q) in columns.iter_mut().zip(row) {
        for k in 0..4 {
            let v = fix(q[k]) as i32;
            s[k] += if away { -v } else { v };
        }
    }
}

/// How much of the picture's (premultiplied) pixel `q` comes back over the
/// strokes, from the sums of the `n` pixels around it.
#[inline(always)]
fn line_strength(q: Rgba, window: &[i32; 4], n: f64) -> f32 {
    if !(q[3] > TRANSPARENT_EPSILON) {
        return 0.0;
    }
    let l = |q: [f64; 3]| 0.2126 * q[0] + 0.7152 * q[1] + 0.0722 * q[2];
    let m = window.map(|v| v as f64 / (ONE * n));
    // Compare straight lumas (alpha only weighs the window).
    if !(m[3] > 1e-4) {
        return 0.0;
    }
    let around = l([m[0] / m[3], m[1] / m[3], m[2] / m[3]]);
    let here = l([q[0] as f64, q[1] as f64, q[2] as f64]) / q[3] as f64;
    smoothstep(LINE_LO, LINE_HI, around - here) as f32 * LINE_KEEP
}

#[inline(always)]
fn unpremultiply(p: Rgba) -> Rgba {
    let a = p[3].clamp(0.0, 1.0);
    if !(a > TRANSPARENT_EPSILON) {
        return [0.0; 4];
    }
    let f = |v: f32| finite_or_zero(v / a);
    [f(p[0]), f(p[1]), f(p[2]), a]
}

/// Strength of the texture on a stroke. Bristle shading only darkens or
/// lightens the paint by a factor, which on white reads as grey scratches: it
/// fades out in the highlights like the colour split.
#[inline]
fn texture(p: &Plan, s: &Stroke) -> f64 {
    let pa = s.paint[3];
    if pa > TRANSPARENT_EPSILON {
        let y = (0.2126 * s.paint[0] + 0.7152 * s.paint[1] + 0.0722 * s.paint[2]) / pa;
        p.texture * highlight_fade(y as f64)
    } else {
        p.texture
    }
}

/// How far a stroke reaches (full-resolution pixels).
struct Edge {
    /// Half the length, round ends included.
    len: f64,
    /// The most the wobble widens the stroke.
    wob_max: f64,
    /// Nothing is painted further than this from the axis / the centre.
    rr: f64,
    ll: f64,
}

impl Edge {
    /// The widest the edge can get: the taper is largest at the smallest `u`
    /// the box reaches, the wobble at most 1 + tex EDGE_WOBBLE. A pixel further
    /// than that (plus the anti-aliasing) gets k = 0.
    #[inline]
    fn new(p: &Plan, s: &Stroke, tex: f64) -> Self {
        let len = s.half + s.radius;
        let e = s.half + s.radius * (1.0 + EDGE_WOBBLE) + p.aa;
        // |along| <= sqrt(2) (e + aa / 2) anywhere in the box.
        let u_min = -1.5 * (e + p.aa) / len;
        let taper_max = 1.0 + tex * 0.125 * (-u_min - 1.0).max(0.0);
        let wob_max = 1.0 + tex * EDGE_WOBBLE;
        let rr = s.radius * taper_max * wob_max + p.aa;
        Self {
            len,
            wob_max,
            rr,
            ll: s.half + rr,
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use ae_detmath::unit;
    use std::arch::x86_64::*;

    // `d2 < LO2` and `d2 >= HI2` in f32 are the f64 comparisons
    // `d2 < BOUND_LO2` and `d2 > BOUND_HI2`: both round up to f32.
    const LO2: f32 = BOUND_LO2 as f32;
    const HI2: f32 = BOUND_HI2 as f32;
    const _: () = assert!(LO2 as f64 > BOUND_LO2 && HI2 as f64 > BOUND_HI2);
    /// No channel of a colour within `HI2` is further away than this.
    const FAR: f32 = 0.1405;
    const _: () = assert!(FAR * FAR > HI2 * 1.001);

    /// Points of a noise along one axis, as pairs (value, next - value).
    struct Lattice {
        k0: f64,
        last: i32,
        v: [[f64; 2]; Lattice::MAX],
    }

    impl Lattice {
        const MAX: usize = 64;

        const EMPTY: Self = Self {
            k0: 0.0,
            last: 0,
            v: [[0.0; 2]; Lattice::MAX],
        };

        /// The numbers of [`Lattice1`] for `x` in `[lo, hi]`; false if they
        /// do not fit.
        #[inline]
        fn fill(&mut self, seed: u64, channel: u64, lo: f64, hi: f64) -> bool {
            // A point more on each side: rounding may step over the ends.
            let (k0, k1) = (lo.floor() as i64 - 1, hi.floor() as i64 + 1);
            let n = k1 - k0 + 1;
            if !(1..=Self::MAX as i64).contains(&n) {
                return false;
            }
            let h = seed ^ channel.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut a = unit(h, k0 as u64);
            for (i, v) in self.v[..n as usize].iter_mut().enumerate() {
                let b = unit(h, (k0 + i as i64 + 1) as u64);
                *v = [a, b - a];
                a = b;
            }
            self.k0 = k0 as f64;
            self.last = n as i32 - 1;
            true
        }

        /// [`Lattice1::value`]; anything outside the range gives any number.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn at(&self, x: __m256d) -> __m256d {
            let i = _mm256_floor_pd(x);
            let f = _mm256_sub_pd(x, i);
            let j = _mm256_cvttpd_epi32(_mm256_sub_pd(i, _mm256_set1_pd(self.k0)));
            let j = _mm_min_epi32(
                _mm_max_epi32(j, _mm_setzero_si128()),
                _mm_set1_epi32(self.last),
            );
            let lo = _mm_cvtsi128_si64(j) as u64;
            let hi = _mm_extract_epi64::<1>(j) as u64;
            // SAFETY: 0 <= j <= last < MAX.
            let pair =
                |j: u64| unsafe { _mm_loadu_pd(self.v.as_ptr().add(j as usize).cast::<f64>()) };
            let p = _mm256_insertf128_pd::<1>(
                _mm256_castpd128_pd256(pair(lo & 0xffff_ffff)),
                pair(hi & 0xffff_ffff),
            );
            let q =
                _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(pair(lo >> 32)), pair(hi >> 32));
            let (a, d) = (_mm256_unpacklo_pd(p, q), _mm256_unpackhi_pd(p, q));
            let s = _mm256_mul_pd(
                _mm256_mul_pd(f, f),
                _mm256_sub_pd(_mm256_set1_pd(3.0), _mm256_mul_pd(_mm256_set1_pd(2.0), f)),
            );
            _mm256_add_pd(a, _mm256_mul_pd(s, d))
        }
    }

    /// The columns `lo..=hi` of a row that `fx` in `[a, b]` (relative to the
    /// stroke's centre) can touch, a pixel more on both sides, inside `0..=last`.
    #[inline(always)]
    fn columns(a: f64, b: f64, base: f64, sx: f64, last: i32) -> (i32, i32) {
        // fx = base + x / sx. Conversions saturate.
        let lo = ((a - base) * sx) as i32;
        let hi = ((b - base) * sx) as i32;
        (lo.saturating_sub(1).max(0), hi.saturating_add(1).min(last))
    }

    /// Where `|across| <= rr` and `|along| <= ll` in a row.
    struct Band {
        /// 1 / direction, or infinite where it limits nothing.
        along: Option<(f64, f64, f64)>,
        across: Option<(f64, f64, f64)>,
    }

    impl Band {
        #[inline(always)]
        fn new(dir: (f64, f64), rr: f64, ll: f64) -> Self {
            // across = fy d0 - fx d1; along = fx d0 + fy d1.
            let limit = |a: f64, m: f64, e: f64| {
                (a.abs() > 1e-6).then(|| {
                    let r = 1.0 / a;
                    (m * r, (e * r).abs(), 0.0)
                })
            };
            Self {
                across: limit(dir.1, dir.0, rr),
                along: limit(dir.0, -dir.1, ll),
            }
        }

        #[inline(always)]
        fn row(&self, fy: f64, e: f64) -> (f64, f64) {
            let (mut lo, mut hi) = (-e, e);
            for (m, w, _) in [self.across, self.along].into_iter().flatten() {
                lo = lo.max(fy * m - w);
                hi = hi.min(fy * m + w);
            }
            (lo, hi)
        }
    }

    /// What a stroke can leave on the canvas: its paint under any shade.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn paints(s: &Stroke, tex: f64) -> (__m128, __m128) {
        // SAFETY: four floats.
        let v = unsafe { _mm_loadu_ps(s.paint.as_ptr()) };
        let e = (tex * 0.175 + 1e-6) as f32;
        let a = _mm_mul_ps(v, _mm_setr_ps(1.0 - e, 1.0 - e, 1.0 - e, 1.0));
        let b = _mm_mul_ps(v, _mm_setr_ps(1.0 + e, 1.0 + e, 1.0 + e, 1.0));
        // A number that is not finite must not count as known.
        let known =
            _mm_cmp_ps::<_CMP_LT_OQ>(_mm_andnot_ps(_mm_set1_ps(-0.0), v), _mm_set1_ps(1e30));
        (
            _mm_blendv_ps(_mm_set1_ps(f32::MIN), _mm_min_ps(a, b), known),
            _mm_blendv_ps(_mm_set1_ps(f32::MAX), _mm_max_ps(a, b), known),
        )
    }

    /// Whether any paint in `[v0, v1]` with k = 1 on any canvas in `[lo, hi]`
    /// gives exactly the paint: `v / 2 <= o <= 2 v`, or v = 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn hides((v0, v1): (__m128, __m128), b: &Block) -> bool {
        // SAFETY: four floats each.
        let (lo, hi) = unsafe {
            (
                _mm_loadu_ps(b.canvas[0].as_ptr()),
                _mm_loadu_ps(b.canvas[1].as_ptr()),
            )
        };
        // Blending rounds: the canvas may be a little outside.
        let slack = _mm_mul_ps(hi, _mm_set1_ps(1e-5));
        let (lo1, hi1) = (_mm_sub_ps(lo, slack), _mm_add_ps(hi, slack));
        let near = _mm_and_ps(
            _mm_and_ps(
                _mm_cmp_ps::<_CMP_GT_OQ>(v0, _mm_mul_ps(hi1, _mm_set1_ps(0.5))),
                _mm_cmp_ps::<_CMP_LT_OQ>(v1, _mm_mul_ps(lo1, _mm_set1_ps(2.0))),
            ),
            _mm_cmp_ps::<_CMP_GT_OQ>(lo1, _mm_setzero_ps()),
        );
        let zero = _mm_and_ps(
            _mm_and_ps(
                _mm_cmp_ps::<_CMP_EQ_OQ>(v0, _mm_setzero_ps()),
                _mm_cmp_ps::<_CMP_EQ_OQ>(v1, _mm_setzero_ps()),
            ),
            _mm_and_ps(
                _mm_cmp_ps::<_CMP_GT_OQ>(lo, _mm_set1_ps(-1e30)),
                _mm_cmp_ps::<_CMP_LT_OQ>(hi, _mm_set1_ps(1e30)),
            ),
        );
        _mm_movemask_ps(_mm_or_ps(near, zero)) == 15
    }

    /// Squared distance of the picture's colours to `s`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn colour_distance(q: &Eight, s: &[__m256; 4]) -> __m256 {
        // SAFETY: eight aligned floats per channel.
        let sq = |c: usize| unsafe {
            let d = _mm256_sub_ps(_mm256_load_ps(q.0[c].as_ptr()), s[c]);
            _mm256_mul_ps(d, d)
        };
        _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(sq(0), sq(1)), sq(2)), sq(3))
    }

    /// `1 - smoothstep(BOUND_LO, BOUND_HI, sqrt(d2))`, 1 below `LO2`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn bound(d2: __m256) -> __m256 {
        let d = _mm256_sqrt_ps(d2);
        let one = _mm256_set1_pd(1.0);
        let smooth = |v: __m128| {
            let v = _mm256_sub_pd(_mm256_cvtps_pd(v), _mm256_set1_pd(BOUND_LO));
            let t = _mm256_div_pd(v, _mm256_set1_pd(BOUND_HI - BOUND_LO));
            // `max` gives its second operand for NaN: 0, as `smoothstep` does.
            let t = _mm256_min_pd(_mm256_max_pd(t, _mm256_setzero_pd()), one);
            let s = _mm256_sub_pd(_mm256_set1_pd(3.0), _mm256_mul_pd(_mm256_set1_pd(2.0), t));
            _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(t, t), s))
        };
        let s = _mm256_set_m128(
            smooth(_mm256_extractf128_ps::<1>(d)),
            smooth(_mm256_castps256_ps128(d)),
        );
        let one = _mm256_set1_ps(1.0);
        let full = _mm256_cmp_ps::<_CMP_LT_OQ>(d2, _mm256_set1_ps(LO2));
        _mm256_blendv_ps(_mm256_sub_ps(one, s), one, full)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn splat(c: &Rgba) -> [__m256; 4] {
        [
            _mm256_set1_ps(c[0]),
            _mm256_set1_ps(c[1]),
            _mm256_set1_ps(c[2]),
            _mm256_set1_ps(c[3]),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub fn paint(tile: &mut Tile, p: &Plan, strokes: &[Stroke], order: &[u32]) {
        assert!(tile.w <= TILE && tile.h <= TILE && order.len() < i32::MAX as usize);
        let across = tile.w.div_ceil(8);
        bound_blocks(tile, across);
        for &i in order {
            widen_blocks(tile, p, &strokes[i as usize]);
        }
        tile.first[..tile.h * ACROSS].fill(Ranks([0; 8]));
        for (k, &i) in order.iter().enumerate().rev() {
            mark(tile, p, &strokes[i as usize], k as i32 + 1);
        }
        // From here on: the lowest stroke wanted anywhere in the block.
        let mut low = [[0i32; ACROSS]; TILE.div_ceil(8)];
        for (by, low) in low[..tile.h.div_ceil(8)].iter_mut().enumerate() {
            for (g, low) in low[..across].iter_mut().enumerate() {
                let mut m = _mm256_set1_epi32(i32::MAX);
                for y in 8 * by..(8 * by + 8).min(tile.h) {
                    // SAFETY: eight aligned integers.
                    m = _mm256_min_epi32(m, unsafe {
                        _mm256_load_si256(tile.first[y * ACROSS + g].0.as_ptr().cast())
                    });
                }
                let m = _mm_min_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
                let m = _mm_min_epi32(m, _mm_shuffle_epi32::<0b01_00_11_10>(m));
                let m = _mm_min_epi32(m, _mm_shuffle_epi32::<0b10_11_00_01>(m));
                *low = _mm_cvtsi128_si32(m);
            }
        }
        let (mut edge, mut bristle) = (Lattice::EMPTY, Lattice::EMPTY);
        for (k, &i) in order.iter().enumerate() {
            let s = &strokes[i as usize];
            let rank = k as i32 + 1;
            let Some((xs, ys)) = tile.covered(s) else {
                continue;
            };
            let shows = low[ys.0 / 8..=ys.1 / 8]
                .iter()
                .any(|l| l[xs.0 / 8..=xs.1 / 8].iter().any(|&l| l <= rank));
            if !shows {
                continue;
            }
            let tex = texture(p, s);
            let reach = Edge::new(p, s, tex);
            if tex > 0.0 {
                let e = reach.ll / reach.len * 3.0;
                let b = reach.rr / s.radius * 3.5;
                if !(edge.fill(s.grain, 0, -e, e) && bristle.fill(s.grain, 1, 4.0 - b, 4.0 + b)) {
                    tile.paint_one(p, s);
                    continue;
                }
                stroke::<true>(
                    tile,
                    p,
                    s,
                    rank,
                    &low,
                    tex,
                    &reach,
                    (&edge, &bristle),
                    xs,
                    ys,
                );
            } else {
                stroke::<false>(
                    tile,
                    p,
                    s,
                    rank,
                    &low,
                    tex,
                    &reach,
                    (&edge, &bristle),
                    xs,
                    ys,
                );
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn bound_blocks(tile: &mut Tile, across: usize) {
        for by in 0..tile.h.div_ceil(8) {
            for g in 0..across {
                let b = &mut tile.blocks[by * ACROSS + g];
                for c in 0..4 {
                    let mut lo = _mm256_set1_ps(f32::MAX);
                    let mut hi = _mm256_set1_ps(f32::MIN);
                    for y in 8 * by..(8 * by + 8).min(tile.h) {
                        // SAFETY: eight aligned floats.
                        let v =
                            unsafe { _mm256_load_ps(tile.picture[y * ACROSS + g].0[c].as_ptr()) };
                        lo = _mm256_min_ps(v, lo);
                        hi = _mm256_max_ps(v, hi);
                    }
                    let lo = _mm_min_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps::<1>(lo));
                    let hi = _mm_max_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps::<1>(hi));
                    let lo = _mm_min_ps(lo, _mm_movehl_ps(lo, lo));
                    let hi = _mm_max_ps(hi, _mm_movehl_ps(hi, hi));
                    b.picture[0][c] = _mm_cvtss_f32(_mm_min_ss(lo, _mm_shuffle_ps::<1>(lo, lo)));
                    b.picture[1][c] = _mm_cvtss_f32(_mm_max_ss(hi, _mm_shuffle_ps::<1>(hi, hi)));
                }
                b.canvas = b.picture;
            }
        }
    }

    /// Adds what the stroke can leave to the bounds of the blocks it touches.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn widen_blocks(tile: &mut Tile, p: &Plan, s: &Stroke) {
        let Some((xs, ys)) = tile.covered(s) else {
            return;
        };
        let (v0, v1) = paints(s, texture(p, s));
        let far = _mm_set1_ps(FAR);
        // SAFETY: four floats each, inside the block.
        unsafe {
            let sampled = _mm_loadu_ps(s.sampled.as_ptr());
            for by in ys.0 / 8..=ys.1 / 8 {
                for b in &mut tile.blocks[by * ACROSS..][xs.0 / 8..=xs.1 / 8] {
                    let q0 = _mm_loadu_ps(b.picture[0].as_ptr());
                    let q1 = _mm_loadu_ps(b.picture[1].as_ptr());
                    // The stroke stops where the picture is far from its colour.
                    let away = _mm_or_ps(
                        _mm_cmp_ps::<_CMP_GT_OQ>(_mm_sub_ps(sampled, q1), far),
                        _mm_cmp_ps::<_CMP_GT_OQ>(_mm_sub_ps(q0, sampled), far),
                    );
                    if _mm_movemask_ps(away) != 0 {
                        continue;
                    }
                    let [lo, hi] = &mut b.canvas;
                    _mm_storeu_ps(lo.as_mut_ptr(), _mm_min_ps(v0, _mm_loadu_ps(lo.as_ptr())));
                    _mm_storeu_ps(hi.as_mut_ptr(), _mm_max_ps(v1, _mm_loadu_ps(hi.as_ptr())));
                }
            }
        }
    }

    /// Multiples of a pixel's width, and whatever else a row of a stroke needs
    /// in single precision: only good for clear cases.
    struct Rough {
        d0: __m256,
        d1: __m256,
        half: __m256,
        base: __m256,
        step: __m256,
        eight: __m256,
    }

    impl Rough {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn new(s: &Stroke, base: f64, inv_x: f64) -> Self {
            let eight = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
            let step = _mm256_set1_ps(inv_x as f32);
            Self {
                d0: _mm256_set1_ps(s.dir.0 as f32),
                d1: _mm256_set1_ps(s.dir.1 as f32),
                half: _mm256_set1_ps(s.half as f32),
                base: _mm256_add_ps(_mm256_set1_ps(base as f32), _mm256_mul_ps(eight, step)),
                step: _mm256_mul_ps(_mm256_set1_ps(8.0), step),
                eight,
            }
        }

        /// Squared distance to the stroke's straight part.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn distance(&self, g: usize, (y0, y1): (__m256, __m256)) -> __m256 {
            let _ = self.eight;
            let fx = _mm256_add_ps(
                self.base,
                _mm256_mul_ps(_mm256_set1_ps(g as f32), self.step),
            );
            let along = _mm256_add_ps(_mm256_mul_ps(fx, self.d0), y1);
            let across = _mm256_sub_ps(y0, _mm256_mul_ps(fx, self.d1));
            let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), along);
            let da = _mm256_max_ps(_mm256_sub_ps(abs, self.half), _mm256_setzero_ps());
            _mm256_add_ps(_mm256_mul_ps(da, da), _mm256_mul_ps(across, across))
        }
    }

    /// Up to this distance from the axis k is 1 whatever the texture does.
    #[inline(always)]
    fn solid(p: &Plan, s: &Stroke, tex: f64) -> f64 {
        s.radius * (1.0 - tex * 0.25) * (1.0 - tex * EDGE_WOBBLE) - 0.5 * p.aa - rough(p, s)
    }

    /// More than the error of [`Rough`] distances.
    #[inline(always)]
    fn rough(p: &Plan, s: &Stroke) -> f64 {
        1e-3 * p.aa + 1e-5 * (s.half + s.radius)
    }

    /// Notes `rank` where the stroke hides all below it and nothing above
    /// has been found to do so.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn mark(tile: &mut Tile, p: &Plan, s: &Stroke, rank: i32) {
        let tex = texture(p, s);
        let solid = solid(p, s, tex);
        if !(solid > 0.0) {
            return;
        }
        let Some((xs, ys)) = tile.covered(s) else {
            return;
        };
        let paints = paints(s, tex);
        let sampled = splat(&s.sampled);
        let (inv_x, inv_y) = (1.0 / p.sx, 1.0 / p.sy);
        let base = (tile.x as f64 + 0.5) * inv_x - s.cx;
        let r = Rough::new(s, base, inv_x);
        let limit = _mm256_set1_ps((solid * solid) as f32);
        let band = Band::new(s.dir, solid, s.half + solid);
        let ex = s.half * s.dir.0.abs() + solid;
        let ey = s.half * s.dir.1.abs() + solid;
        let mut open = [false; ACROSS];
        let mut block = usize::MAX;
        let mut any = false;
        for y in ys.0..=ys.1 {
            let fy = ((tile.y + y as i64) as f64 + 0.5) * inv_y - s.cy;
            if fy.abs() > ey {
                continue;
            }
            if y / 8 != block {
                block = y / 8;
                any = false;
                for g in xs.0 / 8..=xs.1 / 8 {
                    open[g] = hides(paints, &tile.blocks[block * ACROSS + g]);
                    any |= open[g];
                }
            }
            if !any {
                continue;
            }
            let (a, b) = band.row(fy, ex);
            let (a, b) = columns(a, b, base, p.sx, tile.w as i32 - 1);
            if a > b {
                continue;
            }
            let fy = (
                _mm256_set1_ps((fy * s.dir.0) as f32),
                _mm256_set1_ps((fy * s.dir.1) as f32),
            );
            for g in a as usize / 8..=b as usize / 8 {
                if !open[g] {
                    continue;
                }
                let at = y * ACROSS + g;
                let first = tile.first[at].0.as_mut_ptr().cast::<__m256i>();
                // SAFETY: eight aligned integers.
                let was = unsafe { _mm256_load_si256(first) };
                let bare = _mm256_cmpeq_epi32(was, _mm256_setzero_si256());
                if _mm256_testz_si256(bare, bare) == 1 {
                    continue;
                }
                let inside = _mm256_cmp_ps::<_CMP_LT_OQ>(r.distance(g, fy), limit);
                let same = _mm256_cmp_ps::<_CMP_LT_OQ>(
                    colour_distance(&tile.picture[at], &sampled),
                    _mm256_set1_ps(LO2),
                );
                let hides =
                    _mm256_and_si256(_mm256_castps_si256(_mm256_and_ps(inside, same)), bare);
                let now = _mm256_or_si256(was, _mm256_and_si256(hides, _mm256_set1_epi32(rank)));
                // SAFETY: as above.
                unsafe { _mm256_store_si256(first, now) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx2")]
    fn stroke<const TEXTURE: bool>(
        tile: &mut Tile,
        p: &Plan,
        s: &Stroke,
        rank: i32,
        low: &[[i32; ACROSS]; TILE.div_ceil(8)],
        tex: f64,
        reach: &Edge,
        (edge, bristle): (&Lattice, &Lattice),
        xs: (usize, usize),
        ys: (usize, usize),
    ) {
        let d = |v: f64| _mm256_set1_pd(v);
        let (inv_x, inv_y) = (1.0 / p.sx, 1.0 / p.sy);
        let base = (tile.x as f64 + 0.5) * inv_x - s.cx;
        let r = Rough::new(s, base, inv_x);
        let solid = solid(p, s, tex).max(0.0);
        let solid = _mm256_set1_ps((solid * solid) as f32);
        let outer = reach.rr + rough(p, s);
        let outer = _mm256_set1_ps((outer * outer) as f32);
        let band = Band::new(s.dir, reach.rr, reach.ll);
        let (sampled, paint) = (splat(&s.sampled), splat(&s.paint));
        let rank8 = _mm256_set1_epi32(rank);
        let (d0, d1) = (d(s.dir.0), d(s.dir.1));
        let half = d(0.5);
        let one = _mm256_set1_ps(1.0);
        for y in ys.0..=ys.1 {
            let fy = ((tile.y + y as i64) as f64 + 0.5) * inv_y - s.cy;
            let (a, b) = band.row(fy, f64::INFINITY);
            let (a, b) = columns(a, b, base, p.sx, xs.1 as i32);
            let a = a.max(xs.0 as i32);
            if a > b {
                continue;
            }
            let rows = (
                _mm256_set1_ps((fy * s.dir.0) as f32),
                _mm256_set1_ps((fy * s.dir.1) as f32),
            );
            let (y0, y1) = (d(fy * s.dir.0), d(fy * s.dir.1));
            let low = &low[y / 8];
            for g in a as usize / 8..=b as usize / 8 {
                if low[g] > rank {
                    continue;
                }
                let at = y * ACROSS + g;
                // SAFETY: eight aligned integers.
                let first = unsafe { _mm256_load_si256(tile.first[at].0.as_ptr().cast()) };
                let hidden = _mm256_castsi256_ps(_mm256_cmpgt_epi32(first, rank8));
                let dist = r.distance(g, rows);
                let out = _mm256_or_ps(hidden, _mm256_cmp_ps::<_CMP_GT_OQ>(dist, outer));
                if _mm256_movemask_ps(out) == 255 {
                    continue;
                }
                let d2 = colour_distance(&tile.picture[at], &sampled);
                let out = _mm256_or_ps(out, _mm256_cmp_ps::<_CMP_GE_OQ>(d2, _mm256_set1_ps(HI2)));
                let live = !_mm256_movemask_ps(out) & 255;
                if live == 0 {
                    continue;
                }
                let inside = _mm256_cmp_ps::<_CMP_LT_OQ>(dist, solid);
                let edges = live & !_mm256_movemask_ps(inside);
                let mut k = [_mm_set1_ps(1.0); 2];
                let mut shade = [_mm_set1_ps(1.0); 2];
                for part in 0..2 {
                    if (live >> (4 * part)) & 15 == 0 || !TEXTURE && (edges >> (4 * part)) & 15 == 0
                    {
                        continue;
                    }
                    let lx = d((tile.x + (8 * g + 4 * part) as i64) as f64);
                    let lx = _mm256_add_pd(lx, _mm256_setr_pd(0.0, 1.0, 2.0, 3.0));
                    let fx =
                        _mm256_sub_pd(_mm256_mul_pd(_mm256_add_pd(lx, half), d(inv_x)), d(s.cx));
                    let across = _mm256_sub_pd(y0, _mm256_mul_pd(fx, d1));
                    if (edges >> (4 * part)) & 15 != 0 {
                        let along = _mm256_add_pd(_mm256_mul_pd(fx, d0), y1);
                        let t = _mm256_min_pd(_mm256_max_pd(along, d(-s.half)), d(s.half));
                        let da = _mm256_sub_pd(along, t);
                        let dist = _mm256_sqrt_pd(_mm256_add_pd(
                            _mm256_mul_pd(da, da),
                            _mm256_mul_pd(across, across),
                        ));
                        let mut radius = d(s.radius);
                        if TEXTURE {
                            // Taper towards the end and a wobbly edge.
                            let u = _mm256_div_pd(along, d(reach.len));
                            let taper = _mm256_sub_pd(
                                d(1.0),
                                _mm256_mul_pd(
                                    _mm256_mul_pd(d(tex * 0.25), _mm256_add_pd(u, d(1.0))),
                                    half,
                                ),
                            );
                            let noise = edge.at(_mm256_mul_pd(u, d(3.0)));
                            let wobble = _mm256_add_pd(
                                d(1.0),
                                _mm256_mul_pd(
                                    d(tex * 2.0 * EDGE_WOBBLE),
                                    _mm256_sub_pd(noise, half),
                                ),
                            );
                            radius = _mm256_mul_pd(_mm256_mul_pd(radius, taper), wobble);
                        }
                        let v = _mm256_add_pd(
                            _mm256_mul_pd(_mm256_sub_pd(radius, dist), d(1.0 / p.aa)),
                            half,
                        );
                        let v = _mm256_min_pd(_mm256_max_pd(v, _mm256_setzero_pd()), d(1.0));
                        k[part] = _mm256_cvtpd_ps(v);
                    }
                    if TEXTURE {
                        // Bristle streaks.
                        let x = _mm256_mul_pd(_mm256_div_pd(across, d(s.radius)), d(3.5));
                        let streak = bristle.at(_mm256_add_pd(x, d(4.0)));
                        shade[part] = _mm256_cvtpd_ps(_mm256_add_pd(
                            d(1.0),
                            _mm256_mul_pd(d(tex * 0.35), _mm256_sub_pd(streak, half)),
                        ));
                    }
                }
                let mut k = _mm256_set_m128(k[1], k[0]);
                let same = _mm256_cmp_ps::<_CMP_LT_OQ>(d2, _mm256_set1_ps(LO2));
                if live & !_mm256_movemask_ps(same) != 0 {
                    k = _mm256_mul_ps(k, bound(d2));
                }
                let on = _mm256_andnot_ps(out, _mm256_cmp_ps::<_CMP_GT_OQ>(k, _mm256_setzero_ps()));
                let shade = if TEXTURE {
                    _mm256_set_m128(shade[1], shade[0])
                } else {
                    one
                };
                for (c, o) in tile.canvas[at].0.iter_mut().enumerate() {
                    let v = if c < 3 {
                        _mm256_mul_ps(paint[c], shade)
                    } else {
                        paint[c]
                    };
                    // SAFETY: eight aligned floats.
                    unsafe {
                        let was = _mm256_load_ps(o.as_ptr());
                        let now = _mm256_add_ps(was, _mm256_mul_ps(k, _mm256_sub_ps(v, was)));
                        _mm256_store_ps(o.as_mut_ptr(), _mm256_blendv_ps(was, now, on));
                    }
                }
            }
        }
    }
}
