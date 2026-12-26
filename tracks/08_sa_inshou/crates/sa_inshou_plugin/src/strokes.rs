//! Makes the strokes of a tile with AVX2: the same numbers as `cell_strokes`,
//! four strokes (or channels, or quadrants) at a time.
//!
//! Designed in `blood/effects/08_sa_inshou/strokes.blood`.

use super::tiles::avx2::{mix4, unit4, STEP};
use super::*;
use ae_detmath::x4::avx2::sin_cos;
use ae_kuwahara::kuwahara::EPS;
use std::arch::x86_64::*;

/// What windows around a pixel gave. With cells smaller than a pixel many
/// strokes ask for the same one.
pub struct Memo<T> {
    slots: Vec<((i64, i64), T)>,
}

impl<T: Copy + Default> Memo<T> {
    const ACROSS: usize = 256;
    const ROWS: usize = 4;

    /// An empty one, which `on` switches on.
    fn new(on: bool) -> Self {
        let len = if on { Self::ACROSS * Self::ROWS } else { 0 };
        Self {
            // No pixel this far away is ever asked for.
            slots: vec![((i64::MIN, i64::MIN), T::default()); len],
        }
    }

    #[inline(always)]
    fn get(&mut self, at: (i64, i64), new: impl FnOnce() -> T) -> T {
        if self.slots.is_empty() {
            return new();
        }
        let i = at.0 as usize % Self::ACROSS + at.1 as usize % Self::ROWS * Self::ACROSS;
        let slot = &mut self.slots[i];
        if slot.0 != at {
            *slot = (at, new());
        }
        slot.1
    }
}

/// What the cells of a tile share.
pub struct Maker<'a> {
    c: &'a Canvas,
    p: &'a Plan,
    layer: usize,
    near: [i32; 4],
    /// Cells are smaller than pixels.
    dense: bool,
    noises: Noises,
    tensors: Memo<[f64; 4]>,
    colours: Memo<Rgba>,
    attention: Memo<f64>,
    /// Half-sizes of the windows of the tensor and the colour.
    tensor: (i64, i64),
    colour: (i64, i64),
    /// Those of the attention: centre, two surrounds, two for the detail.
    eye: [(i64, i64); 5],
    four: Four,
}

/// Four strokes waiting for their direction and paint.
#[derive(Default)]
struct Four {
    n: usize,
    strokes: [Option<Stroke>; 4],
    tensor: [[f64; 4]; 4],
    jitter: [f64; 4],
    turn: [f64; 4],
    light: [f64; 4],
    amount: [f64; 4],
    sign: [f64; 4],
}

impl<'a> Maker<'a> {
    pub fn new(c: &'a Canvas, p: &'a Plan, layer: usize, near: [i32; 4]) -> Self {
        let g = p.cell(layer);
        let dense = g * p.sx < 1.5 && g * p.sy < 1.5;
        let half = |r: f64| (window(r, p.sx), window(r, p.sy));
        let size = |r: f64, s: f64| (r * s).round().max(1.0) as i64;
        let [s0, s1] = ATTN_SURROUND;
        let [d0, d1] = ATTN_DETAIL;
        Self {
            c,
            p,
            layer,
            near,
            dense,
            noises: Noises::new(p),
            tensors: Memo::new(dense),
            colours: Memo::new(dense),
            attention: Memo::new(dense),
            tensor: half(p.tensor_radius(layer)),
            colour: half(p.color_radius(layer)),
            eye: [ATTN_CENTRE, s0, s1, d0, d1].map(|r| (size(r, p.sx), size(r, p.sy))),
            four: Four::default(),
        }
    }

    /// Asks for the corners of the windows around a pixel ahead of their use:
    /// they are far apart in a table larger than the caches.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn fetch(&self, x: f64, y: f64) {
        let (px, py) = pixel_of(self.p, x, y);
        for half in self.eye {
            let (xs, ys) = around(self.c, half, (px, py));
            self.c.sums.fetch(xs, ys);
        }
    }

    /// `cell_strokes` of the cells `i0..i1` of the row `j`.
    #[target_feature(enable = "avx2")]
    pub fn row(&mut self, (i0, i1): (i64, i64), j: i64, out: &mut Vec<Stroke>) {
        let (c, p, layer, near) = (self.c, self.p, self.layer, self.near);
        let g = p.cell(layer);
        let w = p.width(layer);
        let ds = p.width(0) * DRIFT_SCALE;
        let drift_amp = DRIFT * (p.jitter / to_radians(DEFAULT_JITTER as f64)).min(1.0);
        let plain = p.split == 0.0 && p.lightness == 0.0;
        for i in i0..i1 {
            if !(plain || self.dense) {
                self.fetch((i as f64 + 4.5) * g, (j as f64 + 0.5) * g);
            }
            let h = cell_hash(p.seed, layer, i, j);
            let keep = unit(h, 0);
            if !(keep < p.density) {
                continue;
            }
            let centre = ((i as f64 + 0.5) * g, (j as f64 + 0.5) * g);
            let mut tensor = |x: f64, y: f64| {
                let (px, py) = pixel_of(p, x, y);
                let at = c.clamp_px(px, py);
                let r = self.tensor;
                self.tensors.get(at, || tensor(c, p, r, at))
            };
            if layer > 0 {
                let [_, xx, xy, yy] = tensor(centre.0, centre.1);
                if !(unit(h, 1) < detail_probability(p, (xx, xy, yy))) {
                    continue;
                }
            }
            // Four of the numbers `unit(h, k)`.
            let units = |k: [i64; 4]| {
                let [a, b, c, d] = k.map(|k| k.wrapping_mul(STEP) ^ h as i64);
                // SAFETY: as large as each other.
                unsafe {
                    std::mem::transmute::<__m256d, [f64; 4]>(unit4(_mm256_setr_epi64x(a, b, c, d)))
                }
            };
            let [x0, y0, x1, y1] = units([8, 9, 16, 17]);
            let [size0, size1, turn0, turn1] = units([10, 18, 11, 19]);
            let geo = [(x0, y0, size0), (x1, y1, size1)].map(|(x, y, size)| {
                let cx = (i as f64 + x) * g;
                let cy = (j as f64 + y) * g;
                let scale = 1.0 + SIZE_VARIATION * (2.0 * size - 1.0);
                let radius = 0.5 * w * scale;
                let half = (0.5 * w * scale * p.length - radius).max(0.0);
                let e = half + radius * (1.0 + EDGE_WOBBLE) + p.aa;
                (cx, cy, half, radius, area(p, cx, cy, e))
            });
            let touches = |a: &[i32; 4]| {
                a[0] <= near[2] && a[1] <= near[3] && a[2] >= near[0] && a[3] >= near[1]
            };
            let touched = [touches(&geo[0].4), touches(&geo[1].4)];
            if !(touched[0] || touched[1]) {
                continue;
            }
            let [side, turn, light, first] = units([2, 3, 4, 5]);
            let turn_sign = if side < 0.5 { -1.0 } else { 1.0 };
            let turn = turn_sign * (TURN_MIN + (TURN_MAX - TURN_MIN) * turn);
            let light = 2.0 * light - 1.0;
            let first = if first < 0.5 { 1.0 } else { -1.0 };
            let seeds = [12u64, 13, 20, 21].map(|k| (h ^ k) as i64);
            let [a, b, d, e] = seeds;
            // SAFETY: as large as each other.
            let [order0, grain0, order1, grain1]: [u64; 4] =
                unsafe { std::mem::transmute(mix4(_mm256_setr_epi64x(a, b, d, e))) };
            let (orders, grains) = ([order0, order1], [grain0, grain1]);
            let tensors = [tensor(geo[0].0, geo[0].1), tensor(geo[1].0, geo[1].1)];
            let energy = tensors.iter().map(|t| (t[1] + t[3]).max(0.0)).sum::<f64>()
                / STROKES_PER_CELL as f64;
            // Only the split and the lightness ask for the amount.
            let amount = if plain {
                0.0
            } else {
                let at = pixel_of(p, centre.0, centre.1);
                let seen = self.attention.get(at, || attention(c, p, &self.eye, at));
                split_amount(p, &mut self.noises.patch, centre, energy, seen)
            };
            for (k, &(cx, cy, half, radius, area)) in geo.iter().enumerate() {
                if !touched[k] {
                    continue;
                }
                let drift = drift_amp * (2.0 * self.noises.drift.at(cx / ds, cy / ds) - 1.0);
                let jitter = p.jitter * (2.0 * [turn0, turn1][k] - 1.0) + drift;
                let (px, py) = pixel_of(p, cx, cy);
                let at = c.clamp_px(px, py);
                let r = self.colour;
                let sampled = self.colours.get(at, || colour(c, p, r, at));
                let f = &mut self.four;
                let n = f.n;
                f.strokes[n] = Some(Stroke {
                    layer: layer as u8,
                    order: (orders[k] >> 32) as u32,
                    cell: (i, j),
                    index: k as u8,
                    area,
                    cx,
                    cy,
                    dir: (0.0, 0.0),
                    half,
                    radius,
                    paint: sampled,
                    sampled,
                    texture: 0.0,
                    grain: grains[k],
                });
                f.tensor[n] = tensors[k];
                f.jitter[n] = jitter;
                f.turn[n] = turn;
                f.light[n] = light * amount;
                f.amount[n] = amount;
                f.sign[n] = if k == 0 { first } else { -first };
                f.n += 1;
                if f.n == 4 {
                    f.finish(p, out);
                }
            }
        }
    }

    /// The strokes still waiting.
    #[target_feature(enable = "avx2")]
    pub fn end(&mut self, out: &mut Vec<Stroke>) {
        self.four.finish(self.p, out);
    }
}

/// The pixels a stroke that reaches `e` from its centre can touch.
#[inline]
#[target_feature(enable = "avx2")]
fn area(p: &Plan, cx: f64, cy: f64, e: f64) -> [i32; 4] {
    let c = _mm256_setr_pd(cx, cy, cx, cy);
    let e = _mm256_setr_pd(-e, -e, e, e);
    let s = _mm256_setr_pd(p.sx, p.sy, p.sx, p.sy);
    let v = _mm256_floor_pd(_mm256_mul_pd(_mm256_add_pd(c, e), s));
    // Far off values stay far off.
    let v = _mm256_min_pd(
        _mm256_max_pd(v, _mm256_set1_pd(i32::MIN as f64)),
        _mm256_set1_pd(i32::MAX as f64),
    );
    // SAFETY: as large as each other.
    unsafe { std::mem::transmute(_mm256_cvttpd_epi32(v)) }
}

/// Four whole numbers in double precision, rounded like `as f64`.
#[inline]
#[target_feature(enable = "avx2")]
fn float(v: __m256i) -> __m256d {
    // The upper 48 and the lower 16 bits each in the mantissa of a number that
    // large (3 * 2^67 and 2^52); both parts are exact.
    let high = _mm256_blend_epi16::<0x33>(_mm256_srai_epi32::<16>(v), _mm256_setzero_si256());
    let high = _mm256_add_epi64(
        high,
        _mm256_castpd_si256(_mm256_set1_pd(442_721_857_769_029_238_784.0)),
    );
    let low = _mm256_blend_epi16::<0x88>(
        v,
        _mm256_castpd_si256(_mm256_set1_pd(4_503_599_627_370_496.0)),
    );
    let high = _mm256_sub_pd(
        _mm256_castsi256_pd(high),
        _mm256_set1_pd(442_726_361_368_656_609_280.0),
    );
    _mm256_add_pd(high, _mm256_castsi256_pd(low))
}

/// Pixels `[r - half, r + half]` cut to `0..len`, as a half-open range.
#[inline(always)]
fn cut(at: i64, origin: i64, half: (i64, i64), len: usize) -> (usize, usize) {
    let c = |v: i64| (v - origin).clamp(0, len as i64) as usize;
    (c(at - half.0), c(at + half.1 + 1))
}

/// `tensor` around a pixel of the buffer, after a number without a use.
#[inline]
#[target_feature(enable = "avx2")]
fn tensor(c: &Canvas, p: &Plan, (rx, ry): (i64, i64), (px, py): (i64, i64)) -> [f64; 4] {
    let (xs, ys) = (cut(px, c.ox, (rx, rx), c.w), cut(py, c.oy, (ry, ry), c.h));
    let n = ((xs.1 - xs.0) * (ys.1 - ys.0)) as f64;
    let t = float(c.sums.four::<GRADIENT>(xs, ys));
    const _: () = assert!(TENSOR == GRADIENT + 1);
    let t = _mm256_div_pd(t, _mm256_set1_pd(TENSOR_ONE * n));
    let t = _mm256_mul_pd(t, _mm256_setr_pd(1.0, p.sx, p.sx, p.sy));
    let t = _mm256_mul_pd(t, _mm256_setr_pd(1.0, p.sx, p.sy, p.sy));
    // SAFETY: as large as each other.
    unsafe { std::mem::transmute(t) }
}

/// `sample_color` at a pixel of the buffer.
#[inline]
#[target_feature(enable = "avx2")]
fn colour(c: &Canvas, p: &Plan, (rx, ry): (i64, i64), (px, py): (i64, i64)) -> Rgba {
    let centre = c.pre[c.index(px, py)];
    if p.flatten == 0.0 {
        return centre;
    }
    let set = |v: f64| _mm256_set1_pd(v);
    // SAFETY: four floats.
    let centre = unsafe { _mm_loadu_ps(centre.as_ptr()) };
    let fixed = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sums::avx2::fix8(
        _mm256_castps128_ps256(centre),
    )));
    let centre = _mm256_cvtps_pd(centre);
    let xs = [cut(px, c.ox, (rx, 0), c.w), cut(px, c.ox, (0, rx), c.w)];
    let ys = [cut(py, c.oy, (ry, 0), c.h), cut(py, c.oy, (0, ry), c.h)];
    let mut means = [_mm256_setzero_pd(); 4];
    let mut counts = [0.0; 4];
    let mut squares = [0i64; 4];
    for k in 0..4 {
        let (xs, ys) = (xs[k % 2], ys[k / 2]);
        let n = ((xs.1 - xs.0) * (ys.1 - ys.0)) as i64;
        // The mean as the centre plus the difference of the sums from n
        // centres: a flat area gives exactly the centre.
        let d = _mm256_sub_epi64(
            c.sums.four::<0>(xs, ys),
            _mm256_mul_epi32(fixed, _mm256_set1_epi64x(n)),
        );
        counts[k] = n as f64;
        means[k] = _mm256_add_pd(centre, _mm256_div_pd(float(d), set(ONE * n as f64)));
        squares[k] = c.sums.one::<LUMA2>(xs, ys);
    }
    // SAFETY: four numbers each.
    let (counts, squares) = unsafe {
        (
            _mm256_loadu_pd(counts.as_ptr()),
            _mm256_loadu_si256(squares.as_ptr().cast()),
        )
    };
    let [r, g, b] = columns(&means);
    let l = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(set(0.2126), r), _mm256_mul_pd(set(0.7152), g)),
        _mm256_mul_pd(set(0.0722), b),
    );
    let v = _mm256_sub_pd(
        _mm256_div_pd(float(squares), _mm256_mul_pd(set(LUMA2_ONE), counts)),
        _mm256_mul_pd(l, l),
    );
    // Not a number, and infinity, become 0.
    let v = _mm256_max_pd(v, _mm256_setzero_pd());
    let v = _mm256_and_pd(v, _mm256_cmp_pd::<_CMP_LT_OQ>(v, set(f64::INFINITY)));
    // `blend` with a sharpness of 4.
    let least = _mm256_min_pd(v, _mm256_permute4x64_pd::<0b01_00_11_10>(v));
    let least = _mm256_min_pd(least, _mm256_permute_pd::<0b0101>(least));
    let weight = _mm256_div_pd(_mm256_add_pd(least, set(EPS)), _mm256_add_pd(v, set(EPS)));
    let weight = _mm256_mul_pd(weight, weight);
    // SAFETY: as large as each other.
    let weight: [f64; 4] = unsafe { std::mem::transmute(_mm256_mul_pd(weight, weight)) };
    let mut total = 0.0;
    let mut flat = _mm256_setzero_pd();
    for (m, w) in means.into_iter().zip(weight) {
        total += w;
        flat = _mm256_add_pd(flat, _mm256_mul_pd(m, set(w)));
    }
    let flat = _mm256_div_pd(flat, set(total));
    let out = _mm256_mul_pd(set(p.flatten), _mm256_sub_pd(flat, centre));
    let out = _mm256_cvtpd_ps(_mm256_add_pd(centre, out));
    // SAFETY: as large as each other.
    unsafe { std::mem::transmute(out) }
}

/// The first three columns of four rows.
#[inline]
#[target_feature(enable = "avx2")]
fn columns(v: &[__m256d; 4]) -> [__m256d; 3] {
    let (a, b) = (
        _mm256_unpacklo_pd(v[0], v[1]),
        _mm256_unpackhi_pd(v[0], v[1]),
    );
    let (c, d) = (
        _mm256_unpacklo_pd(v[2], v[3]),
        _mm256_unpackhi_pd(v[2], v[3]),
    );
    [
        _mm256_permute2f128_pd::<0x20>(a, c),
        _mm256_permute2f128_pd::<0x20>(b, d),
        _mm256_permute2f128_pd::<0x31>(a, c),
    ]
}

/// The columns and rows of a window around a rendered layer pixel.
#[inline(always)]
fn around(
    c: &Canvas,
    (rx, ry): (i64, i64),
    (px, py): (i64, i64),
) -> ((usize, usize), (usize, usize)) {
    (cut(px, c.ox, (rx, rx), c.w), cut(py, c.oy, (ry, ry), c.h))
}

#[inline(always)]
fn area_of(xs: (usize, usize), ys: (usize, usize)) -> f64 {
    ((xs.1 - xs.0) * (ys.1 - ys.0)) as f64
}

/// `attention` at a rendered layer pixel.
#[inline]
#[target_feature(enable = "avx2")]
fn attention(c: &Canvas, p: &Plan, eye: &[(i64, i64); 5], at: (i64, i64)) -> f64 {
    let colour = |half| {
        let (xs, ys) = around(c, half, at);
        let n = area_of(xs, ys);
        if n == 0.0 {
            return _mm256_setzero_pd();
        }
        let m = _mm256_div_pd(float(c.sums.four::<0>(xs, ys)), _mm256_set1_pd(ONE * n));
        let a = _mm256_permute4x64_pd::<0xff>(m);
        let seen = _mm256_cmp_pd::<_CMP_GT_OQ>(a, _mm256_set1_pd(1e-4));
        _mm256_and_pd(_mm256_div_pd(m, a), seen)
    };
    let gradient = |half| {
        let (xs, ys) = around(c, half, at);
        let n = area_of(xs, ys);
        if n == 0.0 {
            return 0.0;
        }
        c.sums.one::<GRADIENT>(xs, ys) as f64 / (ONE * n)
    };
    let surround = _mm256_add_pd(colour(eye[1]), colour(eye[2]));
    let d = _mm256_sub_pd(colour(eye[0]), _mm256_mul_pd(_mm256_set1_pd(0.5), surround));
    // SAFETY: as large as each other.
    let d: [f64; 4] = unsafe { std::mem::transmute(_mm256_mul_pd(d, d)) };
    let g = 0.5 * (gradient(eye[3]) + gradient(eye[4]));
    draw((d[0] + d[1] + d[2]).sqrt(), g * p.sx.min(p.sy))
}

/// Lanes that are finite.
#[inline]
#[target_feature(enable = "avx2")]
fn finite(v: __m128) -> __m128 {
    let abs = _mm_castsi128_ps(_mm_set1_epi32(i32::MAX));
    _mm_cmp_ps::<_CMP_LT_OQ>(_mm_and_ps(v, abs), _mm_set1_ps(f32::INFINITY))
}

/// `shadow_fade` and `highlight_fade` of finite numbers.
#[inline]
#[target_feature(enable = "avx2")]
fn shadow(y: __m256d) -> __m256d {
    let sm = smooth(_mm256_div_pd(y, _mm256_set1_pd(SHADOW_START)));
    let v = _mm256_mul_pd(_mm256_set1_pd(1.0 - SHADOW_FLOOR), sm);
    _mm256_add_pd(_mm256_set1_pd(SHADOW_FLOOR), _mm256_mul_pd(v, sm))
}

#[inline]
#[target_feature(enable = "avx2")]
fn highlight(y: __m256d) -> __m256d {
    let t = _mm256_sub_pd(y, _mm256_set1_pd(HIGHLIGHT_START));
    let sm = smooth(_mm256_div_pd(t, _mm256_set1_pd(1.0 - HIGHLIGHT_START)));
    let v = _mm256_mul_pd(_mm256_set1_pd(1.0 - HIGHLIGHT_FLOOR), sm);
    _mm256_sub_pd(_mm256_set1_pd(1.0), v)
}

/// `t t (3 - 2 t)` for t clamped to 0..1.
#[inline]
#[target_feature(enable = "avx2")]
fn smooth(t: __m256d) -> __m256d {
    let t = _mm256_min_pd(_mm256_max_pd(t, _mm256_setzero_pd()), _mm256_set1_pd(1.0));
    let s = _mm256_sub_pd(_mm256_set1_pd(3.0), _mm256_mul_pd(_mm256_set1_pd(2.0), t));
    _mm256_mul_pd(_mm256_mul_pd(t, t), s)
}

/// 0.2126 r + 0.7152 g + 0.0722 b.
#[inline]
#[target_feature(enable = "avx2")]
fn luma4(c: [__m128; 3]) -> __m128 {
    let part = |k: f32, v| _mm_mul_ps(_mm_set1_ps(k), v);
    _mm_add_ps(
        _mm_add_ps(part(0.2126, c[0]), part(0.7152, c[1])),
        part(0.0722, c[2]),
    )
}

impl Four {
    /// Works out the directions and paints of the strokes and hands them on.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn finish(&mut self, p: &Plan, out: &mut Vec<Stroke>) {
        let n = std::mem::take(&mut self.n);
        // SAFETY: four numbers each.
        let load = |v: &[f64; 4]| unsafe { _mm256_loadu_pd(v.as_ptr()) };
        let sampled = self.strokes.map(|s| s.map_or([0.0; 4], |s| s.sampled));
        // SAFETY: four floats each.
        let mut c = sampled.map(|c| unsafe { _mm_loadu_ps(c.as_ptr()) });
        let [c0, c1, c2, c3] = &mut c;
        _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
        let direction = self.directions(p, load(&self.jitter));
        let (colours, ok) = self.paints(p, c);
        let mut paint = [colours[0], colours[1], colours[2], c[3]];
        // The texture fades out in the highlights.
        let y = _mm256_cvtps_pd(_mm_div_ps(luma4(colours), c[3]));
        let texture = _mm256_mul_pd(_mm256_set1_pd(p.texture), highlight(y));
        let [c0, c1, c2, c3] = &mut paint;
        _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
        // SAFETY: as large as each other.
        let (paint, texture, dx, dy): ([Rgba; 4], [f64; 4], [f64; 4], [f64; 4]) = unsafe {
            (
                std::mem::transmute(paint),
                std::mem::transmute(texture),
                std::mem::transmute(direction.0),
                std::mem::transmute(direction.1),
            )
        };
        for i in 0..n {
            let Some(mut s) = self.strokes[i] else {
                continue;
            };
            s.dir = (dx[i], dy[i]);
            if ok >> i & 1 != 0 {
                s.paint = paint[i];
                s.texture = texture[i];
            } else {
                s.paint = super::paint(
                    p,
                    s.sampled,
                    self.sign[i],
                    self.turn[i],
                    self.light[i],
                    self.amount[i],
                );
                s.texture = super::texture(p, &s.paint);
            }
            out.push(s);
        }
    }

    /// `direction` of the four strokes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn directions(&self, p: &Plan, jitter: __m256d) -> (__m256d, __m256d) {
        let set = |v: f64| _mm256_set1_pd(v);
        // SAFETY: four numbers.
        let [a, b, c, d] =
            [0, 1, 2, 3].map(|i| unsafe { _mm256_loadu_pd(self.tensor[i].as_ptr()) });
        let [xx, xy, yy] = {
            let shift = |v| _mm256_permute4x64_pd::<0b00_11_10_01>(v);
            columns(&[shift(a), shift(b), shift(c), shift(d)])
        };
        let (zero, one) = (_mm256_setzero_pd(), set(1.0));
        let above = |v, limit| _mm256_cmp_pd::<_CMP_GT_OQ>(v, set(limit));
        let a = _mm256_sub_pd(xx, yy);
        let b = _mm256_mul_pd(set(2.0), xy);
        let r = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(a, a), _mm256_mul_pd(b, b)));
        let tr = _mm256_add_pd(xx, yy);
        let coherence = _mm256_mul_pd(
            _mm256_div_pd(r, tr),
            _mm256_div_pd(tr, _mm256_add_pd(tr, set(FLAT_ENERGY * FLAT_ENERGY))),
        );
        let coherence = _mm256_and_pd(coherence, above(tr, 0.0));
        let w = _mm256_mul_pd(set(p.follow), coherence);
        let rest = _mm256_sub_pd(one, w);
        let turned = |v: __m256d, fixed: f64| {
            let t = _mm256_div_pd(_mm256_xor_pd(v, set(-0.0)), r);
            let t = _mm256_and_pd(t, above(r, 0.0));
            _mm256_add_pd(_mm256_mul_pd(w, t), _mm256_mul_pd(rest, set(fixed)))
        };
        let (vx, vy) = (turned(a, p.fixed2.0), turned(b, p.fixed2.1));
        let n = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)));
        let clear = above(n, 1e-9);
        let vx = _mm256_blendv_pd(set(p.fixed2.0), _mm256_div_pd(vx, n), clear);
        let vy = _mm256_blendv_pd(set(p.fixed2.1), _mm256_div_pd(vy, n), clear);
        // Half angle.
        let root = |v| _mm256_sqrt_pd(_mm256_max_pd(_mm256_mul_pd(v, set(0.5)), zero));
        let cx = root(_mm256_add_pd(one, vx));
        let sy = root(_mm256_sub_pd(one, vx));
        let below = _mm256_cmp_pd::<_CMP_LT_OQ>(vy, zero);
        let sy = _mm256_xor_pd(sy, _mm256_and_pd(below, set(-0.0)));
        let (sj, cj) = sin_cos(jitter);
        (
            _mm256_sub_pd(_mm256_mul_pd(cx, cj), _mm256_mul_pd(sy, sj)),
            _mm256_add_pd(_mm256_mul_pd(cx, sj), _mm256_mul_pd(sy, cj)),
        )
    }

    /// The colours of `paint` for the sampled channels `c`, and the strokes
    /// (bits) for which they are right.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn paints(&self, p: &Plan, c: [__m128; 4]) -> ([__m128; 3], i32) {
        let set = |v: f64| _mm256_set1_pd(v);
        // SAFETY: four numbers.
        let load = |v: &[f64; 4]| unsafe { _mm256_loadu_pd(v.as_ptr()) };
        let zero = _mm256_setzero_pd();
        let a = c[3];
        let s = [0, 1, 2].map(|k| _mm_div_ps(c[k], a));
        let ok = _mm_cmp_ps::<_CMP_GT_OQ>(a, _mm_set1_ps(TRANSPARENT_EPSILON));
        let ok = _mm_and_ps(ok, _mm_and_ps(finite(s[0]), finite(s[1])));
        let ok = _mm_movemask_ps(_mm_and_ps(ok, finite(s[2])));
        if p.split == 0.0 && p.lightness == 0.0 {
            return ([c[0], c[1], c[2]], ok);
        }
        // `split_vector`.
        let part = |k: f32, v| _mm_mul_ps(v, _mm_set1_ps(k));
        let q1 = _mm256_cvtps_pd(_mm_add_ps(
            _mm_add_ps(part(U1[0], s[0]), part(U1[1], s[1])),
            part(U1[2], s[2]),
        ));
        let q2 = _mm256_cvtps_pd(_mm_add_ps(part(U2[1], s[1]), part(U2[2], s[2])));
        let rho = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(q1, q1), _mm256_mul_pd(q2, q2)));
        let coloured = _mm256_cmp_pd::<_CMP_GT_OQ>(rho, set(1e-6));
        let c1 = _mm256_blendv_pd(set(1.0), _mm256_div_pd(q1, rho), coloured);
        let c2 = _mm256_and_pd(_mm256_div_pd(q2, rho), coloured);
        let (st, ct) = sin_cos(load(&self.turn));
        let d1 = _mm256_sub_pd(_mm256_mul_pd(c1, ct), _mm256_mul_pd(c2, st));
        let d2 = _mm256_add_pd(_mm256_mul_pd(c1, st), _mm256_mul_pd(c2, ct));
        let m = _mm256_cvtps_pd(_mm_div_ps(
            _mm_add_ps(_mm_add_ps(s[0], s[1]), s[2]),
            _mm_set1_ps(3.0),
        ));
        let y = _mm256_cvtps_pd(luma4(s));
        let size = _mm256_min_pd(_mm256_add_pd(set(GREY_SPLIT), rho), set(MAX_CHROMA_SPLIT));
        let size = _mm256_mul_pd(set(p.split), size);
        let size = _mm256_mul_pd(_mm256_mul_pd(size, shadow(y)), highlight(y));
        let size = _mm256_mul_pd(size, load(&self.amount));
        let size = _mm256_min_pd(size, _mm256_mul_pd(set(HUE_KEEP), rho));
        let m = _mm256_max_pd(_mm256_andnot_pd(set(-0.0), m), set(0.08));
        let l = _mm256_mul_pd(set(p.lightness), load(&self.light));
        let l = _mm256_mul_pd(_mm256_mul_pd(l, m), set(0.6));
        let s = s.map(|s| _mm256_cvtps_pd(s));
        // `symmetric_limit`.
        let hi = _mm256_max_pd(_mm256_max_pd(set(1.0), s[0]), _mm256_max_pd(s[1], s[2]));
        let lo = _mm256_min_pd(_mm256_min_pd(zero, s[0]), _mm256_min_pd(s[1], s[2]));
        let mut t = set(1.0);
        let d = [0, 1, 2].map(|k| {
            let d = _mm256_add_pd(
                _mm256_mul_pd(d1, set(U1[k] as f64)),
                _mm256_mul_pd(d2, set(U2[k] as f64)),
            );
            let d = _mm256_add_pd(_mm256_mul_pd(size, d), l);
            let a = _mm256_andnot_pd(set(-0.0), d);
            // The nearer end; dividing both by `a` keeps their order.
            let room = _mm256_min_pd(_mm256_sub_pd(hi, s[k]), _mm256_sub_pd(s[k], lo));
            let limit = _mm256_min_pd(_mm256_div_pd(room, a), t);
            t = _mm256_blendv_pd(t, limit, _mm256_cmp_pd::<_CMP_GT_OQ>(a, zero));
            d
        });
        let t = _mm256_mul_pd(_mm256_max_pd(t, zero), load(&self.sign));
        let a = _mm256_cvtps_pd(a);
        let out = [0, 1, 2].map(|k| {
            let v = _mm256_add_pd(s[k], _mm256_mul_pd(t, d[k]));
            let v = _mm256_min_pd(_mm256_max_pd(v, lo), hi);
            _mm256_cvtpd_ps(_mm256_mul_pd(v, a))
        });
        (out, ok)
    }
}
