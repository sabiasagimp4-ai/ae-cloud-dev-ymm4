//! Paints the brush strokes of one tile, eight pixels at a time.
//!
//! Strokes pile up some twenty deep and nearly all of that is hidden. A
//! stroke blends as `o += k (v - o)`; with `k = 1` and `v / 2 <= o <= 2 v` the
//! subtraction is exact (Sterbenz), so the pixel becomes `v` whatever `o` was.
//! One pass from the top finds, for every pixel, the uppermost stroke for which
//! that is certain: what lies between it and the next one with `k = 1` below
//! (or the picture) bounds `o`. Painting starts there, and only the pixels at
//! the edges of strokes need the distance in double precision: not a bit
//! changes.
//!
//! Designed in `blood/effects/08_sa_inshou/tile.blood`.

use super::{
    fix, smoothstep, Canvas, Plan, Stroke, BOUND_HI, BOUND_HI2, BOUND_LO, BOUND_LO2, EDGE_WOBBLE,
    LINE_HI, LINE_KEEP, LINE_LO, LINE_RADIUS, ONE,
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
    place: Place,
    picture: Vec<Eight>,
    canvas: Vec<Eight>,
    hiding: Vec<Hiding>,
    /// What the strokes have to paint, uppermost stroke first, and where the
    /// pieces of a stroke (its place in the order) start.
    pieces: Vec<Piece>,
    spans: Vec<(u32, u32)>,
    brush: Box<Brush>,
}

/// Where a tile is.
#[derive(Clone, Copy, Default)]
struct Place {
    /// Layer position of the top left pixel (rendered pixels).
    x: i64,
    y: i64,
    w: usize,
    h: usize,
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Ranks([u32; 8]);

/// What is known about eight pixels while going through the strokes from the
/// top. Strokes are counted from 1.
#[derive(Clone, Copy)]
#[repr(C)]
struct Hiding {
    /// The stroke that hides all below it.
    first: Ranks,
    /// The stroke that does if what comes stays inside `range` (least and most,
    /// a byte per channel) down to the next one with k = 1.
    next: Ranks,
    range: [Ranks; 2],
}

/// Eight pixels of a stroke that may show.
#[derive(Clone, Copy)]
struct Piece {
    at: u16,
    /// Bits: the stroke may change the pixel.
    live: u8,
    /// The pixel is well inside the stroke, whatever its edge does.
    inside: u8,
    /// The picture is so close to the stroke's colour that it stops nothing.
    same: u8,
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Lanes([f32; 8]);

/// The stroke being painted, group by group.
struct Brush {
    at: [u16; ACROSS * TILE],
    k: [Lanes; ACROSS * TILE],
    shade: [Lanes; ACROSS * TILE],
    /// Pixels at the edge of the stroke, and inside.
    pixels: [[u32; TILE * TILE + 8]; 2],
    counts: [usize; 2],
}

impl Default for Tile {
    fn default() -> Self {
        Self {
            place: Place::default(),
            picture: vec![Eight([[0.0; 8]; 4]); ACROSS * TILE],
            canvas: vec![Eight([[0.0; 8]; 4]); ACROSS * TILE],
            hiding: vec![
                Hiding {
                    first: Ranks([0; 8]),
                    next: Ranks([0; 8]),
                    range: [Ranks([0; 8]); 2],
                };
                ACROSS * TILE
            ],
            pieces: Vec::new(),
            spans: Vec::new(),
            brush: Box::new(Brush {
                at: [0; ACROSS * TILE],
                k: [Lanes([0.0; 8]); ACROSS * TILE],
                shade: [Lanes([0.0; 8]); ACROSS * TILE],
                pixels: [[0; TILE * TILE + 8]; 2],
                counts: [0; 2],
            }),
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
        self.place = Place {
            x: at.0,
            y: at.1,
            w,
            h,
        };
        for y in 0..h {
            let (row, to) = (row(y), &mut self.picture[y * ACROSS..][..w.div_ceil(8)]);
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let mut done = 0;
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is present.
                done = unsafe { avx2::apart(&row[..w], to) };
            }
            for (g, px) in to.iter_mut().zip(row[..w].chunks(8)).skip(done) {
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
    pub fn paint_one(&mut self, p: &Plan, s: &Stroke) {
        let (inv_x, inv_y) = (1.0 / p.sx, 1.0 / p.sy);
        // Rendered pixels per full-resolution pixel.
        let aa_px = 1.0 / p.aa;
        let tex = s.texture;
        let Some((xs, ys)) = self.place.covered(s) else {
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
            let fy = ((self.place.y + y as i64) as f64 + 0.5) * inv_y - s.cy;
            for x in xs.0..=xs.1 {
                let fx = ((self.place.x + x as i64) as f64 + 0.5) * inv_x - s.cx;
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
        #[cfg(target_arch = "x86_64")]
        if rx <= 3 && ry <= 3 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            unsafe { avx2::keep_lines(self, canvas, rx as usize, ry as usize) };
            return;
        }
        // Buffer columns of the tile and the windows around it.
        let x0 = self.place.x - canvas.ox;
        let (c0, c1) = (
            (x0 - rx).max(0),
            (x0 + self.place.w as i64 + rx).min(canvas.w as i64),
        );
        let row = |y: i64| &canvas.pre[y as usize * canvas.w..][c0 as usize..c1 as usize];
        // Sums of the columns over the rows of the window: at most 7 x 7
        // numbers of 23 bits, so 32 bits are plenty.
        let mut columns = [[0i32; 4]; TILE + 8];
        let columns = &mut columns[..(c1 - c0) as usize];
        let (mut top, mut end) = (0, 0);
        for y in 0..self.place.h {
            let ly = self.place.y - canvas.oy + y as i64;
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
            for x in 0..self.place.w as i64 {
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
        let row = y * ACROSS..y * ACROSS + self.place.w.div_ceil(8);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present.
            unsafe { avx2::finish(&self.picture[row.clone()], &self.canvas[row], mix, out) };
            return;
        }
        let rows = self.picture[row.clone()].iter().zip(&self.canvas[row]);
        for ((q, o), out) in rows.zip(out.chunks_exact_mut(8)) {
            for (x, out) in out.iter_mut().enumerate() {
                *out = unpremultiply(std::array::from_fn(|c| {
                    q.0[c][x] + mix * (o.0[c][x] - q.0[c][x])
                }));
            }
        }
    }
}

impl Place {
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
pub mod avx2 {
    use super::super::sums;
    use super::*;
    use std::arch::x86_64::*;

    // `d2 < LO2` and `d2 >= HI2` in f32 are the f64 comparisons
    // `d2 < BOUND_LO2` and `d2 > BOUND_HI2`: both round up to f32.
    const LO2: f32 = BOUND_LO2 as f32;
    const HI2: f32 = BOUND_HI2 as f32;
    const _: () = assert!(LO2 as f64 > BOUND_LO2 && HI2 as f64 > BOUND_HI2);

    /// Bits of a pixel's column (and row) in the tile, and of both.
    const SIDE: u32 = TILE.trailing_zeros();
    const _: () = assert!(TILE == 1 << SIDE && 4 * SIDE < 31);

    /// Eight pixels channel by channel, or back: transposes both halves.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose(v: [__m256; 4]) -> [__m256; 4] {
        let (a, b) = (
            _mm256_unpacklo_ps(v[0], v[1]),
            _mm256_unpackhi_ps(v[0], v[1]),
        );
        let (c, d) = (
            _mm256_unpacklo_ps(v[2], v[3]),
            _mm256_unpackhi_ps(v[2], v[3]),
        );
        [
            _mm256_shuffle_ps::<0b01_00_01_00>(a, c),
            _mm256_shuffle_ps::<0b11_10_11_10>(a, c),
            _mm256_shuffle_ps::<0b01_00_01_00>(b, d),
            _mm256_shuffle_ps::<0b11_10_11_10>(b, d),
        ]
    }

    /// Vectors of the pixels (0, 1), (2, 3), (4, 5), (6, 7) as (0, 4), (1, 5),
    /// (2, 6), (3, 7), and back.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pairs(v: [__m256; 4]) -> [__m256; 4] {
        [
            _mm256_permute2f128_ps::<0x20>(v[0], v[2]),
            _mm256_permute2f128_ps::<0x31>(v[0], v[2]),
            _mm256_permute2f128_ps::<0x20>(v[1], v[3]),
            _mm256_permute2f128_ps::<0x31>(v[1], v[3]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn unpairs(v: [__m256; 4]) -> [__m256; 4] {
        [
            _mm256_permute2f128_ps::<0x20>(v[0], v[1]),
            _mm256_permute2f128_ps::<0x20>(v[2], v[3]),
            _mm256_permute2f128_ps::<0x31>(v[0], v[1]),
            _mm256_permute2f128_ps::<0x31>(v[2], v[3]),
        ]
    }

    /// The whole eights of a row; returns their number.
    #[target_feature(enable = "avx2")]
    pub fn apart(row: &[Rgba], to: &mut [Eight]) -> usize {
        for (px, to) in row.chunks_exact(8).zip(&mut *to) {
            // SAFETY: eight pixels, eight aligned floats per channel.
            unsafe {
                let at = |i: usize| _mm256_loadu_ps(px.as_ptr().add(2 * i).cast());
                let v = transpose(pairs([at(0), at(1), at(2), at(3)]));
                for (to, v) in to.0.iter_mut().zip(v) {
                    _mm256_store_ps(to.as_mut_ptr(), v);
                }
            }
        }
        row.len() / 8
    }

    /// [`Tile::finish`].
    #[target_feature(enable = "avx2")]
    pub fn finish(picture: &[Eight], canvas: &[Eight], mix: f32, out: &mut [Rgba; TILE]) {
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
        let infinite = _mm256_set1_ps(f32::INFINITY);
        for ((q, o), out) in picture.iter().zip(canvas).zip(out.chunks_exact_mut(8)) {
            // SAFETY: eight aligned floats per channel; eight pixels.
            unsafe {
                let mixed = |c: usize| {
                    let q = _mm256_load_ps(q.0[c].as_ptr());
                    let o = _mm256_load_ps(o.0[c].as_ptr());
                    _mm256_add_ps(q, _mm256_mul_ps(_mm256_set1_ps(mix), _mm256_sub_ps(o, q)))
                };
                // Not a number stays that and then counts as transparent.
                let a = _mm256_min_ps(one, _mm256_max_ps(zero, mixed(3)));
                let seen = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_set1_ps(TRANSPARENT_EPSILON));
                let straight = |c: usize| {
                    let v = _mm256_div_ps(mixed(c), a);
                    let finite = _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_and_ps(v, abs), infinite);
                    _mm256_and_ps(v, _mm256_and_ps(finite, seen))
                };
                let v = [
                    straight(0),
                    straight(1),
                    straight(2),
                    _mm256_and_ps(a, seen),
                ];
                for (i, v) in unpairs(transpose(v)).into_iter().enumerate() {
                    _mm256_storeu_ps(out.as_mut_ptr().add(2 * i).cast(), v);
                }
            }
        }
    }

    /// Room for the columns of the windows around a tile's rows.
    const WIDE: usize = TILE + 16;

    /// [`Tile::keep_lines`] for windows of up to 7 x 7 pixels.
    #[target_feature(enable = "avx2")]
    pub fn keep_lines(tile: &mut Tile, canvas: &Canvas, rx: usize, ry: usize) {
        // Buffer position of the tile, and its columns in the windows' ones,
        // which start `rx` further left. Columns outside the buffer stay 0.
        let (x0, y0) = (tile.place.x - canvas.ox, tile.place.y - canvas.oy);
        let (rx_, ry_) = (rx as i64, ry as i64);
        let (c0, c1) = (
            (x0 - rx_).max(0),
            (x0 + tile.place.w as i64 + rx_).min(canvas.w as i64),
        );
        let skip = (c0 - (x0 - rx_)) as usize;
        let len = (c1 - c0) as usize;
        // Columns of the buffer in every pixel's window.
        let mut across = [0.0f32; WIDE];
        for (x, n) in across[..tile.place.w].iter_mut().enumerate() {
            let x = x0 + x as i64;
            *n = ((x + rx_ + 1).min(c1) - (x - rx_).max(c0)) as f32;
        }
        // The rows in the window in fixed point, and their sums.
        let mut rows = [[[0i32; 4]; WIDE]; 8];
        let mut columns = [[0i32; 4]; WIDE];
        let (mut top, mut end) = ((y0 - ry_).max(0), (y0 - ry_).max(0));
        for y in 0..tile.place.h {
            let ly = y0 + y as i64;
            let (a, b) = ((ly - ry_).max(0), (ly + ry_ + 1).min(canvas.h as i64));
            while end < b {
                let px = &canvas.pre[end as usize * canvas.w..][c0 as usize..c1 as usize];
                let gone = end - top > 2 * ry_;
                let row = &mut rows[end as usize % (2 * ry + 1)][skip..skip + len];
                add_row(px, row, &mut columns[skip..skip + len], gone);
                top += gone as i64;
                end += 1;
            }
            while top < a {
                let row = &rows[top as usize % (2 * ry + 1)];
                for (s, v) in columns.iter_mut().zip(row) {
                    *s = std::array::from_fn(|c| s[c] - v[c]);
                }
                top += 1;
            }
            for g in 0..tile.place.w.div_ceil(8) {
                let at = y * ACROSS + g;
                // SAFETY: x + 8 + 2 rx is inside `columns`; aligned floats.
                unsafe {
                    let sum = |x: usize| {
                        let from = columns.as_ptr().add(8 * g + x);
                        let mut s = _mm256_loadu_si256(from.cast());
                        for i in 1..=2 * rx {
                            s = _mm256_add_epi32(s, _mm256_loadu_si256(from.add(i).cast()));
                        }
                        _mm256_castsi256_ps(s)
                    };
                    let w = transpose(pairs([sum(0), sum(2), sum(4), sum(6)]));
                    let w = [0, 1, 2, 3].map(|c| _mm256_castps_si256(w[c]));
                    let n = _mm256_mul_ps(
                        _mm256_loadu_ps(across.as_ptr().add(8 * g)),
                        _mm256_set1_ps((b - a) as f32),
                    );
                    keep_group(&tile.picture[at], &mut tile.canvas[at], &w, n);
                }
            }
        }
    }

    /// Adds a row of the picture to the sums of the columns; with `gone`, the
    /// row it takes the place of in `row` leaves them.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn add_row(px: &[Rgba], row: &mut [[i32; 4]], columns: &mut [[i32; 4]], gone: bool) {
        let n = px.len() / 2 * 2;
        let keep = _mm256_set1_epi32(if gone { -1 } else { 0 });
        assert!(row.len() == px.len() && columns.len() == px.len());
        for x in (0..n).step_by(2) {
            // SAFETY: two pixels each.
            unsafe {
                let v = sums::avx2::fix8(_mm256_loadu_ps(px.as_ptr().add(x).cast()));
                let row = row.as_mut_ptr().add(x).cast::<__m256i>();
                let sum = columns.as_mut_ptr().add(x).cast::<__m256i>();
                let old = _mm256_and_si256(_mm256_loadu_si256(row), keep);
                let s = _mm256_sub_epi32(_mm256_loadu_si256(sum), old);
                _mm256_storeu_si256(sum, _mm256_add_epi32(s, v));
                _mm256_storeu_si256(row, v);
            }
        }
        for x in n..px.len() {
            let v = px[x].map(|v| fix(v) as i32);
            for c in 0..4 {
                columns[x][c] += v[c] - if gone { row[x][c] } else { 0 };
            }
            row[x] = v;
        }
    }

    /// Eight pixels, from the sums `w` over the `n` pixels around each.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn keep_group(q: &Eight, o: &mut Eight, w: &[__m256i; 4], n: __m256) {
        // SAFETY: eight aligned floats.
        let q = [0, 1, 2, 3].map(|c| unsafe { _mm256_load_ps(q.0[c].as_ptr()) });
        let luma = |r, g, b| {
            _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(_mm256_set1_ps(0.2126), r),
                    _mm256_mul_ps(_mm256_set1_ps(0.7152), g),
                ),
                _mm256_mul_ps(_mm256_set1_ps(0.0722), b),
            )
        };
        // Is anything darker than its surroundings by about `LINE_LO`? Both
        // sides times both alphas, with room for the rounding.
        let f = [0, 1, 2, 3].map(|c| _mm256_cvtepi32_ps(w[c]));
        let around = _mm256_mul_ps(luma(f[0], f[1], f[2]), q[3]);
        let here = _mm256_mul_ps(luma(q[0], q[1], q[2]), f[3]);
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
        let slack = _mm256_mul_ps(
            _mm256_set1_ps(1e-5),
            _mm256_add_ps(_mm256_and_ps(around, abs), _mm256_and_ps(here, abs)),
        );
        let least = _mm256_mul_ps(
            _mm256_set1_ps((LINE_LO - 1e-4) as f32),
            _mm256_mul_ps(f[3], q[3]),
        );
        let above = _mm256_add_ps(_mm256_sub_ps(around, here), slack);
        let maybe = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(above, least));
        if maybe == 0 {
            return;
        }
        let strength = |part: usize| {
            if maybe >> (4 * part) & 15 == 0 {
                return _mm_setzero_ps();
            }
            let set = |v: f64| _mm256_set1_pd(v);
            let floats = |v: __m256| {
                _mm256_cvtps_pd(if part == 0 {
                    _mm256_castps256_ps128(v)
                } else {
                    _mm256_extractf128_ps::<1>(v)
                })
            };
            let whole = |v: __m256i| {
                _mm256_cvtepi32_pd(if part == 0 {
                    _mm256_castsi256_si128(v)
                } else {
                    _mm256_extracti128_si256::<1>(v)
                })
            };
            let luma = |r, g, b| {
                _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(set(0.2126), r), _mm256_mul_pd(set(0.7152), g)),
                    _mm256_mul_pd(set(0.0722), b),
                )
            };
            // The steps of `line_strength`.
            let unit = _mm256_mul_pd(set(ONE), floats(n));
            let m = [0, 1, 2, 3].map(|c| _mm256_div_pd(whole(w[c]), unit));
            let [r, g, b] = [0, 1, 2].map(|c| _mm256_div_pd(m[c], m[3]));
            let a = floats(q[3]);
            let here = luma(floats(q[0]), floats(q[1]), floats(q[2]));
            let v = _mm256_sub_pd(luma(r, g, b), _mm256_div_pd(here, a));
            let t = _mm256_div_pd(_mm256_sub_pd(v, set(LINE_LO)), set(LINE_HI - LINE_LO));
            // Not a number gives 0, as in `smoothstep`.
            let t = _mm256_min_pd(_mm256_max_pd(t, _mm256_setzero_pd()), set(1.0));
            let s = _mm256_sub_pd(set(3.0), _mm256_mul_pd(set(2.0), t));
            let s = _mm256_mul_pd(_mm256_mul_pd(t, t), s);
            let seen = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(a, set(TRANSPARENT_EPSILON as f64)),
                _mm256_cmp_pd::<_CMP_GT_OQ>(m[3], set(1e-4)),
            );
            _mm_mul_ps(
                _mm256_cvtpd_ps(_mm256_and_pd(s, seen)),
                _mm_set1_ps(LINE_KEEP),
            )
        };
        let k = _mm256_set_m128(strength(1), strength(0));
        let on = _mm256_cmp_ps::<_CMP_GT_OQ>(k, _mm256_setzero_ps());
        for (o, q) in o.0.iter_mut().zip(q) {
            // SAFETY: eight aligned floats.
            unsafe {
                let was = _mm256_load_ps(o.as_ptr());
                let now = _mm256_add_ps(was, _mm256_mul_ps(k, _mm256_sub_ps(q, was)));
                _mm256_store_ps(o.as_mut_ptr(), _mm256_blendv_ps(was, now, on));
            }
        }
    }

    /// Points of a noise along one axis, as pairs (value, next - value).
    struct Lattice {
        k0: f64,
        last: i32,
        v: [[f64; 2]; Lattice::MAX],
    }

    /// The low halves of the products with `b`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn times(a: __m256i, b: u64) -> __m256i {
        let (lo, hi) = (
            _mm256_set1_epi64x(b as u32 as i64),
            _mm256_set1_epi64x((b >> 32) as i64),
        );
        let cross = _mm256_add_epi64(
            _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), lo),
            _mm256_mul_epu32(a, hi),
        );
        _mm256_add_epi64(_mm256_mul_epu32(a, lo), _mm256_slli_epi64::<32>(cross))
    }

    /// [`ae_detmath::mix64`].
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn mix4(z: __m256i) -> __m256i {
        let z = _mm256_add_epi64(z, _mm256_set1_epi64x(0x9e37_79b9_7f4a_7c15_u64 as i64));
        let z = times(
            _mm256_xor_si256(z, _mm256_srli_epi64::<30>(z)),
            0xbf58_476d_1ce4_e5b9,
        );
        let z = times(
            _mm256_xor_si256(z, _mm256_srli_epi64::<27>(z)),
            0x94d0_49bb_1331_11eb,
        );
        _mm256_xor_si256(z, _mm256_srli_epi64::<31>(z))
    }

    /// [`ae_detmath::mix64`] of `z` as [`ae_detmath::unit`] makes a number of
    /// it.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn unit4(z: __m256i) -> __m256d {
        let z = _mm256_srli_epi64::<11>(mix4(z));
        // 53 bits in two parts, in the mantissas of 2^84 and 2^52: exact.
        let set = |v: u64| _mm256_castsi256_pd(_mm256_set1_epi64x(v as i64));
        let (top, low) = (set(0x4530 << 48), set(0x4330 << 48));
        let hi = _mm256_or_pd(_mm256_castsi256_pd(_mm256_srli_epi64::<32>(z)), top);
        let lo = _mm256_castps_pd(_mm256_blend_ps::<0b1010_1010>(
            _mm256_castsi256_ps(z),
            _mm256_castpd_ps(low),
        ));
        let v = _mm256_add_pd(_mm256_sub_pd(_mm256_sub_pd(hi, top), low), lo);
        _mm256_mul_pd(v, _mm256_set1_pd(1.0 / (1u64 << 53) as f64))
    }

    /// What [`ae_detmath::unit`] multiplies its number with.
    pub const STEP: i64 = 0xd1b5_4a32_d192_ed03_u64 as i64;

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
        #[target_feature(enable = "avx2")]
        fn fill(&mut self, seed: u64, channel: u64, lo: f64, hi: f64) -> bool {
            // A point more on each side: rounding may step over the ends.
            let (k0, k1) = (lo.floor() as i64 - 1, hi.floor() as i64 + 1);
            let n = k1 - k0 + 1;
            if !(1..=Self::MAX as i64).contains(&n) {
                return false;
            }
            let n = n as usize;
            let h = seed ^ channel.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let h = _mm256_set1_epi64x(h as i64);
            let mut k = _mm256_add_epi64(
                _mm256_set1_epi64x(k0.wrapping_mul(STEP)),
                _mm256_setr_epi64x(0, STEP, STEP.wrapping_mul(2), STEP.wrapping_mul(3)),
            );
            let four = _mm256_set1_epi64x(STEP.wrapping_mul(4));
            let mut next = unit4(_mm256_xor_si256(h, k));
            for v in self.v.chunks_exact_mut(4).take(n.div_ceil(4)) {
                let a = next;
                k = _mm256_add_epi64(k, four);
                next = unit4(_mm256_xor_si256(h, k));
                // The points one further on.
                let b = _mm256_permute4x64_pd::<0b00_11_10_01>(_mm256_blend_pd::<1>(a, next));
                let d = _mm256_sub_pd(b, a);
                let (p, q) = (_mm256_unpacklo_pd(a, d), _mm256_unpackhi_pd(a, d));
                // SAFETY: four pairs.
                unsafe {
                    let to = v.as_mut_ptr().cast::<f64>();
                    _mm256_storeu_pd(to, _mm256_permute2f128_pd::<0x20>(p, q));
                    _mm256_storeu_pd(to.add(4), _mm256_permute2f128_pd::<0x31>(p, q));
                }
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

    /// Coarse logarithms of colours, 16 steps an octave, a byte each. Zero is
    /// anything too small to be compared (or negative).
    struct Codes {
        zero: i32,
        /// False if a colour is not finite.
        usable: bool,
    }

    impl Codes {
        #[target_feature(enable = "avx2")]
        fn new(tile: &Tile, strokes: &[Stroke]) -> Self {
            let sign = _mm256_set1_ps(-0.0);
            let mut top = _mm256_set1_ps(1e-20);
            for q in &tile.picture[..tile.place.h * ACROSS] {
                for q in &q.0 {
                    // SAFETY: eight aligned floats.
                    let v = _mm256_andnot_ps(sign, unsafe { _mm256_load_ps(q.as_ptr()) });
                    top = _mm256_max_ps(v, top);
                }
            }
            for s in strokes {
                // SAFETY: four floats.
                let v = _mm256_castps128_ps256(unsafe { _mm_loadu_ps(s.paint.as_ptr()) });
                top = _mm256_max_ps(_mm256_blend_ps::<0x0f>(top, _mm256_andnot_ps(sign, v)), top);
            }
            // SAFETY: as large as each other.
            let top: [f32; 8] = unsafe { std::mem::transmute(top) };
            // The shade of the bristles is below 2.
            let top = top.into_iter().fold(0.0f32, f32::max) * 2.0;
            Self {
                // The largest value gets 200, so rounding in a blend (some
                // 2^-23 of it) is far less than a step wherever the code is
                // not zero.
                zero: (top.to_bits() >> 19) as i32 - 200,
                usable: top < 1e30,
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn raw(&self, v: __m128) -> __m128i {
            _mm_sub_epi32(
                _mm_srai_epi32::<19>(_mm_castps_si128(v)),
                _mm_set1_epi32(self.zero),
            )
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn bytes(v: __m128i) -> __m256i {
            let v = _mm_packs_epi32(v, v);
            _mm256_set1_epi32(_mm_cvtsi128_si32(_mm_packus_epi16(v, v)))
        }

        /// Codes of the least and the most in a stroke's paint, and the codes
        /// between which a canvas `o` is replaced exactly by the paint `v`
        /// where k = 1: `v / 2 <= o <= 2 v`, or v = 0.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn of(&self, s: &Stroke, tex: f64) -> [__m256i; 4] {
            let (all, none) = (_mm256_set1_epi32(-1), _mm256_setzero_si256());
            if !self.usable {
                return [none, all, all, none];
            }
            // SAFETY: four floats.
            let v = unsafe { _mm_loadu_ps(s.paint.as_ptr()) };
            let e = (tex * 0.175 + 1e-6) as f32;
            let a = self.raw(_mm_mul_ps(v, _mm_setr_ps(1.0 - e, 1.0 - e, 1.0 - e, 1.0)));
            let b = self.raw(_mm_mul_ps(v, _mm_setr_ps(1.0 + e, 1.0 + e, 1.0 + e, 1.0)));
            // 16 steps are a factor of 2; two less for rounding.
            let near = _mm_set1_epi32(14);
            let zero = _mm_castps_si128(_mm_cmp_ps::<_CMP_EQ_OQ>(v, _mm_setzero_ps()));
            let least = _mm_max_epi32(_mm_sub_epi32(b, near), _mm_set1_epi32(1));
            let most = _mm_min_epi32(_mm_add_epi32(a, near), _mm_set1_epi32(254));
            [
                Self::bytes(a),
                Self::bytes(b),
                Self::bytes(_mm_andnot_si128(zero, least)),
                Self::bytes(_mm_blendv_epi8(most, _mm_set1_epi32(254), zero)),
            ]
        }

        /// The codes of eight pixels.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn pixels(&self, q: &Eight) -> __m256i {
            // SAFETY: eight aligned floats.
            let code = |c: usize| unsafe {
                let v = _mm256_castps_si256(_mm256_load_ps(q.0[c].as_ptr()));
                let v = _mm256_sub_epi32(_mm256_srai_epi32::<19>(v), _mm256_set1_epi32(self.zero));
                let v = _mm256_max_epi32(v, _mm256_setzero_si256());
                _mm256_min_epi32(v, _mm256_set1_epi32(255))
            };
            _mm256_or_si256(
                _mm256_or_si256(code(0), _mm256_slli_epi32::<8>(code(1))),
                _mm256_or_si256(
                    _mm256_slli_epi32::<16>(code(2)),
                    _mm256_slli_epi32::<24>(code(3)),
                ),
            )
        }
    }

    /// Lanes where all of `[lo, hi]` is inside the range of codes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn within(lo: __m256i, hi: __m256i, range: &[Ranks; 2]) -> __m256i {
        // SAFETY: aligned vectors.
        let (least, most) = unsafe {
            (
                _mm256_load_si256(range[0].0.as_ptr().cast()),
                _mm256_load_si256(range[1].0.as_ptr().cast()),
            )
        };
        _mm256_and_si256(
            _mm256_cmpeq_epi32(_mm256_max_epu8(lo, least), lo),
            _mm256_cmpeq_epi32(_mm256_min_epu8(hi, most), hi),
        )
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
        assert!(tile.place.w <= TILE && tile.place.h <= TILE && order.len() < i32::MAX as usize);
        find(tile, p, strokes, order);
        let (mut edge, mut bristle) = (Lattice::EMPTY, Lattice::EMPTY);
        let mut end = tile.pieces.len();
        for i in (0..tile.spans.len()).rev() {
            let (k, start) = tile.spans[i];
            let (range, rank) = (start as usize..end, k as i32 + 1);
            end = start as usize;
            if i >= 8 {
                fetch(&strokes[order[tile.spans[i - 8].0 as usize] as usize]);
            }
            let s = &strokes[order[k as usize] as usize];
            let n = collect(tile, s, rank, range);
            if n == 0 {
                continue;
            }
            let tex = s.texture;
            if tex > 0.0 {
                // Nothing `find` leaves is further from the axis.
                let len = s.half + s.radius;
                let r = reach(p, s);
                let e = (s.half + r) / len * 3.0;
                let b = r / s.radius * 3.5;
                let edges = tile.brush.counts[0] > 0;
                if !((!edges || edge.fill(s.grain, 0, -e, e))
                    && bristle.fill(s.grain, 1, 4.0 - b, 4.0 + b))
                {
                    tile.paint_one(p, s);
                    continue;
                }
                stroke::<true>(tile, p, s, tex, (&edge, &bristle), n);
            } else {
                stroke::<false>(tile, p, s, tex, (&edge, &bristle), n);
            }
        }
    }

    /// Rows and groups of columns that a stroke can touch, and their shares of
    /// the distances.
    struct Spans {
        /// First and last group of every row, counted from the first; none if
        /// the last comes first.
        lo: [i32; TILE + 8],
        hi: [i32; TILE + 8],
        y0: [f32; TILE + 8],
        y1: [f32; TILE + 8],
        x0: [Lanes; ACROSS],
        x1: [Lanes; ACROSS],
    }

    impl Spans {
        /// The stroke is where `across` is within `out.0 + out.1 along` on both
        /// sides, and `along` within as much from the ends of the axis; `base`
        /// is the tile's first pixel seen from its centre.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn fill(
            &mut self,
            p: &Plan,
            s: &Stroke,
            base: (f64, f64),
            out: (f64, f64),
            xs: (usize, usize),
            ys: (usize, usize),
        ) {
            let set = |v: f64| _mm256_set1_ps(v as f32);
            let iota = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
            let (d0, d1) = s.dir;
            let inv = (1.0 / p.sx, 1.0 / p.sy);
            // The four sides as a x + b y <= c.
            let a = _mm256_setr_pd(-d1 - out.1 * d0, d1 - out.1 * d0, d0, -d0);
            let b = _mm256_setr_pd(d0 - out.1 * d1, -d0 - out.1 * d1, d1, -d1);
            let c = _mm256_div_pd(
                _mm256_setr_pd(out.0, out.0, s.half + out.0, s.half + out.0),
                _mm256_setr_pd(1.0, 1.0, 1.0 - out.1, 1.0 + out.1),
            );
            // Solved for the column of the tile; a side along the rows hardly
            // limits it and is left out.
            let sx = _mm256_div_pd(_mm256_set1_pd(p.sx), a);
            let slope = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_xor_pd(b, _mm256_set1_pd(-0.0)), sx));
            let start = _mm256_cvtpd_ps(_mm256_sub_pd(
                _mm256_mul_pd(c, sx),
                _mm256_set1_pd(base.0 * p.sx),
            ));
            let a = _mm256_cvtpd_ps(a);
            let far = _mm_set1_ps(1e6);
            let side = |on: __m128, none: __m128| {
                let (slope, start) = (_mm_and_ps(slope, on), _mm_blendv_ps(none, start, on));
                // SAFETY: as large as each other.
                unsafe {
                    (
                        std::mem::transmute::<__m128, [f32; 4]>(slope),
                        std::mem::transmute::<__m128, [f32; 4]>(start),
                    )
                }
            };
            let above = side(_mm_cmp_ps::<_CMP_GT_OQ>(a, _mm_set1_ps(1e-2)), far);
            let below = side(
                _mm_cmp_ps::<_CMP_LT_OQ>(a, _mm_set1_ps(-1e-2)),
                _mm_sub_ps(_mm_setzero_ps(), far),
            );
            let set1 = |v: f32| _mm256_set1_ps(v);
            let step = _mm256_mul_ps(iota, set(inv.1));
            let (first, last) = (set1(xs.0 as f32), set1(xs.1 as f32));
            let near = set1(0.02);
            for i in (0..=ys.1 - ys.0).step_by(8) {
                let fy = _mm256_add_ps(set(base.1 + (ys.0 + i) as f64 * inv.1), step);
                let at = |(slope, start): &([f32; 4], [f32; 4]), k: usize| {
                    _mm256_add_ps(_mm256_mul_ps(fy, set1(slope[k])), set1(start[k]))
                };
                let lo = _mm256_max_ps(
                    _mm256_max_ps(at(&below, 0), at(&below, 1)),
                    _mm256_max_ps(at(&below, 2), at(&below, 3)),
                );
                let hi = _mm256_min_ps(
                    _mm256_min_ps(at(&above, 0), at(&above, 1)),
                    _mm256_min_ps(at(&above, 2), at(&above, 3)),
                );
                let lo = _mm256_ceil_ps(_mm256_sub_ps(lo, near));
                let hi = _mm256_floor_ps(_mm256_add_ps(hi, near));
                // Bounded on both sides, so they fit integers.
                let lo = _mm256_min_ps(_mm256_max_ps(lo, first), set1(TILE as f32));
                let hi = _mm256_max_ps(_mm256_min_ps(hi, last), set1(-1.0));
                let (lo, hi) = (_mm256_cvttps_epi32(lo), _mm256_cvttps_epi32(hi));
                let none = _mm256_cmpgt_epi32(lo, hi);
                let hi = _mm256_or_si256(_mm256_srai_epi32::<3>(hi), none);
                // SAFETY: i <= TILE - 1, and there is room for eight more.
                unsafe {
                    let to = self.lo.as_mut_ptr().add(i).cast();
                    _mm256_storeu_si256(to, _mm256_srli_epi32::<3>(lo));
                    _mm256_storeu_si256(self.hi.as_mut_ptr().add(i).cast(), hi);
                    _mm256_storeu_ps(self.y0.as_mut_ptr().add(i), _mm256_mul_ps(fy, set(d0)));
                    _mm256_storeu_ps(self.y1.as_mut_ptr().add(i), _mm256_mul_ps(fy, set(d1)));
                }
            }
            let step = _mm256_mul_ps(iota, set(inv.0));
            let (d0, d1) = (set(d0), set(d1));
            for g in xs.0 / 8..=(xs.1 / 8).min(ACROSS - 1) {
                let fx = _mm256_add_ps(set(base.0 + (8 * g) as f64 * inv.0), step);
                // SAFETY: eight aligned floats.
                unsafe {
                    _mm256_store_ps(self.x0[g].0.as_mut_ptr(), _mm256_mul_ps(fx, d0));
                    _mm256_store_ps(self.x1[g].0.as_mut_ptr(), _mm256_mul_ps(fx, d1));
                }
            }
        }
    }

    /// Strokes lie in the order they were made, not in that of the painting.
    #[inline(always)]
    fn fetch(s: &Stroke) {
        for i in 0..size_of::<Stroke>().div_ceil(64) {
            let at = std::ptr::from_ref(s).cast::<i8>().wrapping_add(64 * i);
            // SAFETY: a hint; any address will do.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(at) };
        }
    }

    /// More than the error of the distances in [`find`].
    #[inline(always)]
    fn rough(p: &Plan, s: &Stroke) -> f64 {
        1e-3 * p.aa + 1e-5 * (s.half + s.radius)
    }

    /// No pixel further than this from the axis is painted.
    #[inline(always)]
    fn reach(p: &Plan, s: &Stroke) -> f64 {
        let taper = s.texture * 0.125 * s.radius / (s.half + s.radius);
        s.radius * (1.0 + s.texture * EDGE_WOBBLE) * (1.0 + taper) + p.aa + 2.0 * rough(p, s)
    }

    /// Goes through the strokes from the top. Notes which groups of pixels
    /// each has something to paint in, down to the stroke that hides the rest.
    ///
    /// Distances are in single precision here and only decide clear cases.
    #[target_feature(enable = "avx2")]
    fn find(tile: &mut Tile, p: &Plan, strokes: &[Stroke], order: &[u32]) {
        tile.pieces.clear();
        tile.spans.clear();
        let none = _mm256_setzero_si256();
        let all = _mm256_set1_epi32(-1);
        // Groups that are finished, a bit per row of a block.
        let mut done = [[0u8; ACROSS]; TILE.div_ceil(8)];
        if tile.place.h % 8 != 0 {
            done[tile.place.h / 8] = [255 << (tile.place.h % 8); ACROSS];
        }
        let nothing = Hiding {
            first: Ranks([0; 8]),
            next: Ranks([0; 8]),
            range: [Ranks([u32::MAX; 8]), Ranks([0; 8])],
        };
        tile.hiding[..tile.place.h * ACROSS].fill(nothing);
        if tile.place.w % 8 != 0 {
            for y in 0..tile.place.h {
                tile.hiding[y * ACROSS + tile.place.w / 8].first.0[tile.place.w % 8..]
                    .fill(u32::MAX);
            }
        }
        let codes = Codes::new(tile, strokes);
        let inv = (1.0 / p.sx, 1.0 / p.sy);
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
        let mut spans = Spans {
            lo: [0; TILE + 8],
            hi: [0; TILE + 8],
            y0: [0.0; TILE + 8],
            y1: [0.0; TILE + 8],
            x0: [Lanes([0.0; 8]); ACROSS],
            x1: [Lanes([0.0; 8]); ACROSS],
        };
        let place = tile.place;
        let Tile {
            picture,
            hiding,
            pieces,
            spans: found,
            ..
        } = tile;
        const ALL: usize = ACROSS * TILE;
        // Of that size, so that a group's number needs no test.
        let (Ok(picture), Ok(hiding)) = (
            <&[Eight; ALL]>::try_from(&picture[..]),
            <&mut [Hiding; ALL]>::try_from(&mut hiding[..]),
        ) else {
            unreachable!()
        };
        for (k, &i) in order.iter().enumerate().rev() {
            if k >= 8 {
                fetch(&strokes[order[k - 8] as usize]);
            }
            let s = &strokes[i as usize];
            let Some((xs, ys)) = place.covered(s) else {
                continue;
            };
            if (ys.0 / 8..=ys.1 / 8).all(|b| done[b][xs.0 / 8..=xs.1 / 8].iter().all(|&d| d == 255))
            {
                continue;
            }
            let tex = s.texture;
            // The radius is r0 - r1 along, +- the wobble.
            let (r0, r1) = (
                s.radius * (1.0 - tex * 0.125),
                s.radius * (tex * 0.125) / (s.half + s.radius),
            );
            let (thin, wide) = (1.0 - tex * EDGE_WOBBLE, 1.0 + tex * EDGE_WOBBLE);
            let margin = 0.5 * p.aa + rough(p, s);
            let inner = (r0 * thin - margin, -r1 * thin);
            let outer = (r0 * wide + margin, -r1 * wide);
            let base = (
                (place.x as f64 + 0.5) * inv.0 - s.cx,
                (place.y as f64 + 0.5) * inv.1 - s.cy,
            );
            // The rows it can really reach.
            let e = s.half * s.dir.1.abs() + reach(p, s);
            let ys = (
                ys.0.max(((-e - base.1) * p.sy) as usize),
                ys.1.min(((e - base.1) * p.sy).max(0.0) as usize),
            );
            if ys.0 > ys.1 {
                continue;
            }
            spans.fill(p, s, base, outer, xs, ys);
            let start = pieces.len();
            // At most a piece per group.
            pieces.reserve(ACROSS * TILE);
            let mut to = pieces.as_mut_ptr().wrapping_add(start);
            let [paint0, paint1, range0, range1] = codes.of(s, tex);
            let sampled = splat(&s.sampled);
            let rank = _mm256_set1_epi32(k as i32 + 1);
            let set = |v: f64| _mm256_set1_ps(v as f32);
            let (in0, in1) = (set(inner.0), set(inner.1));
            let (out0, out1) = (set(outer.0), set(outer.1));
            let half = set(s.half);
            let zero = _mm256_setzero_ps();
            for y in ys.0..=ys.1 {
                let i = y - ys.0;
                let (lo, hi) = (spans.lo[i], spans.hi[i]);
                if lo > hi {
                    continue;
                }
                let (y0, y1) = (_mm256_set1_ps(spans.y0[i]), _mm256_set1_ps(spans.y1[i]));
                let done = &mut done[y / 8];
                let bit = 1 << (y % 8);
                for g in lo as usize..=hi as usize {
                    let done = &mut done[g % ACROSS];
                    if *done & bit != 0 {
                        continue;
                    }
                    let g = g % ACROSS;
                    // SAFETY: eight aligned floats each.
                    let (x0, x1) = unsafe {
                        (
                            _mm256_load_ps(spans.x0[g].0.as_ptr()),
                            _mm256_load_ps(spans.x1[g].0.as_ptr()),
                        )
                    };
                    let along = _mm256_add_ps(x0, y1);
                    let across = _mm256_sub_ps(y0, x1);
                    let da = _mm256_max_ps(_mm256_sub_ps(_mm256_and_ps(along, abs), half), zero);
                    let d2 = _mm256_add_ps(_mm256_mul_ps(da, da), _mm256_mul_ps(across, across));
                    // d2 < (a + b along)^2 if that is a radius at all.
                    let closer = |a: __m256, b: __m256| {
                        let r = _mm256_max_ps(_mm256_add_ps(a, _mm256_mul_ps(b, along)), zero);
                        _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(d2, _mm256_mul_ps(r, r)))
                    };
                    let at = y * ACROSS + g;
                    let h = &mut hiding[at % ALL];
                    // SAFETY: aligned vectors.
                    let first = unsafe { _mm256_load_si256(h.first.0.as_ptr().cast()) };
                    let touched =
                        _mm256_and_si256(closer(out0, out1), _mm256_cmpeq_epi32(first, none));
                    if _mm256_testz_si256(touched, touched) == 1 {
                        continue;
                    }
                    let far = colour_distance(&picture[at % ALL], &sampled);
                    let known = |limit| {
                        _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(far, _mm256_set1_ps(limit)))
                    };
                    // `far >= HI2` leaves the pixel alone; a distance that is
                    // not a number does not.
                    let touched = _mm256_andnot_si256(
                        _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(far, _mm256_set1_ps(HI2))),
                        touched,
                    );
                    if _mm256_testz_si256(touched, touched) == 1 {
                        continue;
                    }
                    let (inside, same) = (closer(in0, in1), known(LO2));
                    let full = _mm256_and_si256(_mm256_and_si256(inside, same), touched);
                    // The stroke above that hides all of this one's paint, if
                    // everything since was close to its paint too.
                    let fits = within(paint0, paint1, &h.range);
                    let hidden = _mm256_and_si256(full, fits);
                    let lost = _mm256_andnot_si256(fits, touched);
                    // SAFETY: aligned vectors.
                    unsafe {
                        let next = _mm256_load_si256(h.next.0.as_ptr().cast());
                        let first = _mm256_or_si256(first, _mm256_and_si256(next, hidden));
                        _mm256_store_si256(h.first.0.as_mut_ptr().cast(), first);
                        let open = _mm256_cmpeq_epi32(first, none);
                        if _mm256_testz_si256(open, open) == 1 {
                            *done |= bit;
                        }
                        // This one is the next candidate if it was not.
                        let put = |to: &mut Ranks, new: __m256i, none: __m256i| {
                            let was = _mm256_load_si256(to.0.as_ptr().cast());
                            let new = _mm256_blendv_epi8(none, new, full);
                            _mm256_store_si256(
                                to.0.as_mut_ptr().cast(),
                                _mm256_blendv_epi8(was, new, lost),
                            );
                        };
                        put(&mut h.next, rank, none);
                        put(&mut h.range[0], range0, all);
                        put(&mut h.range[1], range1, none);
                    }
                    let mask = |v: __m256i| _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u8;
                    let live = mask(_mm256_andnot_si256(hidden, touched));
                    // SAFETY: there is room for a piece per group.
                    unsafe {
                        *to = Piece {
                            at: at as u16,
                            live,
                            inside: mask(inside),
                            same: mask(same),
                        };
                        to = to.add((live != 0) as usize);
                    }
                }
            }
            // SAFETY: that many were written.
            unsafe { pieces.set_len(to.offset_from(pieces.as_ptr()) as usize) };
            if pieces.len() > start {
                found.push((k as u32, start as u32));
            }
        }
        // Below the last stroke is the picture.
        for (y, done) in (0..place.h).map(|y| (y, &done[y / 8])) {
            for g in 0..place.w.div_ceil(8) {
                if done[g] >> (y % 8) & 1 != 0 {
                    continue;
                }
                let at = y * ACROSS + g;
                let h = &mut hiding[at];
                let q = codes.pixels(&picture[at]);
                let fits = within(q, q, &h.range);
                // SAFETY: aligned vectors.
                unsafe {
                    let first = _mm256_load_si256(h.first.0.as_ptr().cast());
                    let next = _mm256_load_si256(h.next.0.as_ptr().cast());
                    let found = _mm256_and_si256(
                        _mm256_and_si256(next, fits),
                        _mm256_cmpeq_epi32(first, none),
                    );
                    _mm256_store_si256(
                        h.first.0.as_mut_ptr().cast(),
                        _mm256_or_si256(first, found),
                    );
                }
            }
        }
    }

    /// For every mask the lanes that are set, in front.
    static PACK: [[u32; 8]; 256] = {
        let mut t = [[0; 8]; 256];
        let mut m = 0;
        while m < 256 {
            let (mut n, mut i) = (0, 0);
            while i < 8 {
                if m >> i & 1 == 1 {
                    t[m][n] = i;
                    n += 1;
                }
                i += 1;
            }
            m += 1;
        }
        t
    };

    /// Gathers what is still to be seen of a stroke's pieces: the groups, how
    /// strongly the picture's colours let it paint, and the pixels at its edge
    /// and inside. Returns the number of groups.
    ///
    /// Where the stroke hides all below, the canvas becomes 0: what was not
    /// painted there would have been so close to this paint `v` that
    /// `o + (v - o)` is exactly v, but the picture need not be.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn collect(tile: &mut Tile, s: &Stroke, rank: i32, range: std::ops::Range<usize>) -> usize {
        let Tile {
            picture,
            hiding,
            pieces,
            brush,
            canvas,
            ..
        } = tile;
        let sampled = splat(&s.sampled);
        let rank = _mm256_set1_epi32(rank);
        let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let each = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let each = _mm256_or_si256(each, _mm256_slli_epi32::<{ 2 * SIDE as i32 }>(each));
        let one = _mm256_set1_ps(1.0);
        let mut n = 0;
        let mut counts = [0; 2];
        for piece in &pieces[range] {
            let at = piece.at as usize;
            // SAFETY: eight aligned integers.
            let first = unsafe { _mm256_load_si256(hiding[at].first.0.as_ptr().cast()) };
            let hidden =
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(first, rank))) as u8;
            let live = piece.live & !hidden;
            if live == 0 {
                continue;
            }
            let lowest = _mm256_castsi256_ps(_mm256_cmpeq_epi32(first, rank));
            for o in &mut canvas[at].0 {
                // SAFETY: eight aligned floats.
                unsafe {
                    let was = _mm256_load_ps(o.as_ptr());
                    _mm256_store_ps(o.as_mut_ptr(), _mm256_andnot_ps(lowest, was));
                }
            }
            let lanes = _mm256_and_si256(_mm256_set1_epi32(live as i32), bits);
            let lanes = _mm256_castsi256_ps(_mm256_cmpeq_epi32(lanes, bits));
            let mut k = _mm256_and_ps(one, lanes);
            if live & !piece.same != 0 {
                k = _mm256_and_ps(bound(colour_distance(&picture[at], &sampled)), lanes);
            }
            brush.at[n] = piece.at;
            // SAFETY: eight aligned floats.
            unsafe { _mm256_store_ps(brush.k[n].0.as_mut_ptr(), k) };
            // A pixel: its number in the brush, then its place in the tile.
            let ids =
                _mm256_add_epi32(_mm256_set1_epi32(((n << (2 * SIDE)) | at) as i32 * 8), each);
            for (i, m) in [live & !piece.inside, live & piece.inside]
                .into_iter()
                .enumerate()
            {
                // SAFETY: at most eight pixels a group, and room for more.
                unsafe {
                    let pack = _mm256_loadu_si256(PACK[m as usize].as_ptr().cast());
                    _mm256_storeu_si256(
                        brush.pixels[i].as_mut_ptr().add(counts[i]).cast(),
                        _mm256_permutevar8x32_epi32(ids, pack),
                    );
                }
                counts[i] += m.count_ones() as usize;
            }
            n += 1;
        }
        // Whole fours: the last pixel again.
        for (pixels, &count) in brush.pixels.iter_mut().zip(&counts) {
            if count > 0 {
                let last = pixels[count - 1];
                pixels[count..count + 3].fill(last);
            }
        }
        brush.counts = counts;
        n
    }

    /// Paints the `n` groups of [`collect`].
    #[inline]
    #[target_feature(enable = "avx2")]
    fn stroke<const TEXTURE: bool>(
        tile: &mut Tile,
        p: &Plan,
        s: &Stroke,
        tex: f64,
        (edge, bristle): (&Lattice, &Lattice),
        n: usize,
    ) {
        let d = |v: f64| _mm256_set1_pd(v);
        let half = d(0.5);
        let (left, top) = (d(tile.place.x as f64), d(tile.place.y as f64));
        let brush = &mut *tile.brush;
        let len = s.half + s.radius;
        for (i, &count) in brush.counts.iter().enumerate() {
            let at_edge = i == 0;
            if !TEXTURE && !at_edge {
                break;
            }
            for ids in brush.pixels[i][..count.next_multiple_of(4)].chunks_exact(4) {
                // SAFETY: four integers.
                let at = unsafe { _mm_loadu_si128(ids.as_ptr().cast()) };
                let side = _mm_set1_epi32(TILE as i32 - 1);
                let x = _mm256_cvtepi32_pd(_mm_and_si128(at, side));
                let y =
                    _mm256_cvtepi32_pd(_mm_and_si128(_mm_srli_epi32::<{ SIDE as i32 }>(at), side));
                let centre = |v, first, inv: f64, c: f64| {
                    _mm256_sub_pd(
                        _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(first, v), half), d(inv)),
                        d(c),
                    )
                };
                let fx = centre(x, left, 1.0 / p.sx, s.cx);
                let fy = centre(y, top, 1.0 / p.sy, s.cy);
                let (d0, d1) = (d(s.dir.0), d(s.dir.1));
                let across = _mm256_sub_pd(_mm256_mul_pd(fy, d0), _mm256_mul_pd(fx, d1));
                if at_edge {
                    let along = _mm256_add_pd(_mm256_mul_pd(fx, d0), _mm256_mul_pd(fy, d1));
                    let t = _mm256_min_pd(_mm256_max_pd(along, d(-s.half)), d(s.half));
                    let da = _mm256_sub_pd(along, t);
                    let dist = _mm256_sqrt_pd(_mm256_add_pd(
                        _mm256_mul_pd(da, da),
                        _mm256_mul_pd(across, across),
                    ));
                    let mut radius = d(s.radius);
                    if TEXTURE {
                        // Taper towards the end and a wobbly edge.
                        let u = _mm256_div_pd(along, d(len));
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
                            _mm256_mul_pd(d(tex * 2.0 * EDGE_WOBBLE), _mm256_sub_pd(noise, half)),
                        );
                        radius = _mm256_mul_pd(_mm256_mul_pd(radius, taper), wobble);
                    }
                    let v = _mm256_add_pd(
                        _mm256_mul_pd(_mm256_sub_pd(radius, dist), d(1.0 / p.aa)),
                        half,
                    );
                    let v = _mm256_min_pd(_mm256_max_pd(v, _mm256_setzero_pd()), d(1.0));
                    let k = brush.k.as_mut_ptr().cast::<f32>();
                    // SAFETY: the pixels of `collect`; all are read before
                    // any is written, since the last one may be repeated.
                    unsafe {
                        let at = |i: usize| k.add((ids[i] >> (2 * SIDE)) as usize);
                        let was = _mm_setr_ps(*at(0), *at(1), *at(2), *at(3));
                        let new = _mm_mul_ps(_mm256_cvtpd_ps(v), was);
                        let new: [f32; 4] = std::mem::transmute(new);
                        for (i, v) in new.into_iter().enumerate() {
                            *at(i) = v;
                        }
                    }
                }
                if TEXTURE {
                    // Bristle streaks.
                    let x = _mm256_mul_pd(_mm256_div_pd(across, d(s.radius)), d(3.5));
                    let streak = bristle.at(_mm256_add_pd(x, d(4.0)));
                    let shade = _mm256_cvtpd_ps(_mm256_add_pd(
                        d(1.0),
                        _mm256_mul_pd(d(tex * 0.35), _mm256_sub_pd(streak, half)),
                    ));
                    let to = brush.shade.as_mut_ptr().cast::<f32>();
                    // SAFETY: the pixels of `collect`.
                    unsafe {
                        let shade: [f32; 4] = std::mem::transmute(shade);
                        for (id, v) in ids.iter().zip(shade) {
                            *to.add((id >> (2 * SIDE)) as usize) = v;
                        }
                    }
                }
            }
        }
        let paint = splat(&s.paint);
        for i in 0..n {
            // SAFETY: eight aligned floats each.
            unsafe {
                let k = _mm256_load_ps(brush.k[i].0.as_ptr());
                let on = _mm256_cmp_ps::<_CMP_GT_OQ>(k, _mm256_setzero_ps());
                let shade = _mm256_load_ps(brush.shade[i].0.as_ptr());
                for (c, o) in tile.canvas[brush.at[i] as usize].0.iter_mut().enumerate() {
                    let v = if TEXTURE && c < 3 {
                        _mm256_mul_ps(paint[c], shade)
                    } else {
                        paint[c]
                    };
                    let was = _mm256_load_ps(o.as_ptr());
                    let now = _mm256_add_ps(was, _mm256_mul_ps(k, _mm256_sub_ps(v, was)));
                    _mm256_store_ps(o.as_mut_ptr(), _mm256_blendv_ps(was, now, on));
                }
            }
        }
    }
}
