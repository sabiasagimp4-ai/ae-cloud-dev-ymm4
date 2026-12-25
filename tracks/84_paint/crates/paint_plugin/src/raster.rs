//! Opaque flat strokes drawn in order, on every core. A colour is any
//! number: the canvas is made of them.
//!
//! Later strokes cover earlier ones, so the canvas is cut into bands of
//! rows: each band draws all of its strokes in their order and no two
//! threads touch the same row. The coverage of each shape is the pixel
//! test of the original code; because every shape is convex, a row is
//! filled between the first and the last pixel that pass it.

use ae_plugin_kit::parallel::par_rows;
use ae_plugin_kit::simd::with_avx2;

const BAND: usize = 16;

/// Squared distance from a point to the segment a-b.
#[inline(always)]
pub fn dist2_to_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let (dx, dy) = (bx - ax, by - ay);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (qx, qy) = (ax + t * dx - px, ay + t * dy - py);
    qx * qx + qy * qy
}

#[derive(Clone, Copy)]
enum Shape {
    /// Pixels within `r` of the segment a-b.
    Capsule {
        a: (f64, f64),
        b: (f64, f64),
        r: f64,
    },
    Disc {
        c: (f64, f64),
        r: f64,
    },
    /// A convex quadrilateral.
    Quad([(f64, f64); 4]),
}

#[derive(Clone, Copy)]
enum Form {
    One(Shape),
    /// Capsules of radius `r` along `points[first..end]`.
    Line {
        first: u32,
        end: u32,
        r: f64,
    },
}

#[derive(Clone, Copy)]
struct Item {
    form: Form,
    colour: u32,
    /// Only pixels with this label are painted (no labels: ignored).
    keep: i32,
    y0: i32,
    y1: i32,
}

/// Strokes waiting to be drawn.
#[derive(Default)]
pub struct Strokes {
    items: Vec<Item>,
    points: Vec<(f64, f64)>,
}

impl Strokes {
    fn push(&mut self, form: Form, colour: u32, keep: i32, (lo, hi): (f64, f64)) {
        self.items.push(Item {
            form,
            colour,
            keep,
            y0: lo.floor() as i32,
            y1: hi.ceil() as i32,
        });
    }

    /// A thick polyline; a single point is a disc.
    pub fn capsule(&mut self, pts: &[(f64, f64)], r: f64, colour: u32, keep: i32) {
        if pts.is_empty() || !(r >= 0.0) {
            return;
        }
        let first = self.points.len() as u32;
        self.points.extend_from_slice(pts);
        if pts.len() == 1 {
            self.points.push(pts[0]);
        }
        let (lo, hi) = pts.iter().fold(EMPTY, |m, p| (m.0.min(p.1), m.1.max(p.1)));
        let form = Form::Line {
            first,
            end: self.points.len() as u32,
            r,
        };
        self.push(form, colour, keep, (lo - r, hi + r));
    }

    /// Everything in `other` on top.
    pub fn append(&mut self, other: Strokes) {
        let base = self.points.len() as u32;
        self.points.extend(other.points);
        self.items.extend(other.items.into_iter().map(|mut it| {
            if let Form::Line { first, end, .. } = &mut it.form {
                *first += base;
                *end += base;
            }
            it
        }));
    }

    pub fn disc(&mut self, x: f64, y: f64, r: f64, colour: u32) {
        if r > 0.0 {
            self.push(
                Form::One(Shape::Disc { c: (x, y), r }),
                colour,
                0,
                (y - r, y + r),
            );
        }
    }

    pub fn quad(&mut self, corners: [(f64, f64); 4], colour: u32) {
        let rows = corners
            .iter()
            .fold(EMPTY, |m, c| (m.0.min(c.1), m.1.max(c.1)));
        self.push(Form::One(Shape::Quad(corners)), colour, 0, rows);
    }

    /// Draws everything in order onto the `w`-wide canvas.
    pub fn draw(self, px: &mut [u32], w: usize, labels: Option<&[i32]>, workers: usize) {
        if self.items.is_empty() || px.is_empty() {
            return;
        }
        assert!(labels.is_none_or(|l| l.len() == px.len()));
        let h = px.len() / w;
        let bands = self.bands(h);
        let workers = if self.items.len() < 64 { 1 } else { workers };
        par_rows(px, w, BAND, workers, |first, rows| {
            with_avx2(|| {
                let mut band = Band {
                    w,
                    first,
                    count: rows.len() / w,
                    left: rows.len(),
                    done: vec![[0; BAND]; w.div_ceil(64)],
                    labels: labels.map(|l| &l[first * w..][..rows.len()]),
                    px: rows,
                };
                // The last ones first: each pixel is painted once.
                for piece in bands[first / BAND].iter().rev() {
                    self.paint(piece, &mut band);
                    if band.left == 0 {
                        break;
                    }
                }
            })
        });
    }

    /// What each band of rows sees, in order.
    fn bands(&self, h: usize) -> Vec<Vec<Piece>> {
        let mut bands: Vec<Vec<Piece>> = vec![Vec::new(); h.div_ceil(BAND)];
        let range = |lo: f64, hi: f64| {
            let (lo, hi) = (lo.floor().max(0.0), hi.ceil().min(h as f64 - 1.0));
            if lo <= hi {
                lo as usize / BAND..hi as usize / BAND + 1
            } else {
                0..0
            }
        };
        for (i, it) in self.items.iter().enumerate() {
            let item = i as u32;
            let Form::Line { first, end, r } = it.form else {
                for band in &mut bands[range(it.y0 as f64, it.y1 as f64)] {
                    band.push(Piece {
                        item,
                        first: 0,
                        end: 0,
                    });
                }
                continue;
            };
            for k in first..end - 1 {
                let (a, b) = (self.points[k as usize].1, self.points[k as usize + 1].1);
                for band in &mut bands[range(a.min(b) - r, a.max(b) + r)] {
                    match band.last_mut() {
                        // The previous segment is seen, too.
                        Some(p) if p.item == item && p.end == k + 1 => p.end += 1,
                        _ => band.push(Piece {
                            item,
                            first: k,
                            end: k + 2,
                        }),
                    }
                }
            }
        }
        bands
    }

    #[inline(always)]
    fn paint(&self, piece: &Piece, band: &mut Band) {
        let it = &self.items[piece.item as usize];
        let (first, last) = (band.first, band.first + band.count - 1);
        match it.form {
            Form::One(shape) => {
                let y0 = it.y0.max(first as i32) as usize;
                let y1 = (it.y1.min(last as i32) + 1) as usize;
                if !band.open(shape.columns(), y0..y1) {
                    return;
                }
                for y in y0..y1 {
                    if let Some(x) = span(&shape, y as f64, band.w) {
                        band.fill(y - first, x, it);
                    }
                }
            }
            Form::Line { r, .. } => {
                for s in self.points[piece.first as usize..piece.end as usize].windows(2) {
                    let (a, b) = (s[0], s[1]);
                    let y0 = (a.1.min(b.1) - r).floor().max(first as f64);
                    let y1 = (a.1.max(b.1) + r).ceil().min(last as f64);
                    if !(y0 <= y1) {
                        continue;
                    }
                    let (y0, y1) = (y0 as usize, y1 as usize + 1);
                    let columns = (a.0.min(b.0) - r, a.0.max(b.0) + r);
                    if band.open(columns, y0..y1) {
                        let w = band.w;
                        capsule_spans(a, b, r, y0, y1 - y0, w, |y, x| band.fill(y - first, x, it));
                    }
                }
            }
        }
    }
}

/// The part of an item that a band sees: for a line its points
/// `first..end`.
#[derive(Clone, Copy)]
struct Piece {
    item: u32,
    first: u32,
    end: u32,
}

/// A band of rows being painted from the last stroke to the first.
struct Band<'a> {
    w: usize,
    first: usize,
    count: usize,
    /// Pixels not painted yet.
    left: usize,
    /// For 64 columns and every row: a bit per painted pixel.
    done: Vec<[u64; BAND]>,
    labels: Option<&'a [i32]>,
    px: &'a mut [u32],
}

/// The bits `a..=b` of the word that starts with column `at`.
#[inline(always)]
fn bits(at: usize, a: usize, b: usize) -> u64 {
    let (a, b) = (a.max(at) - at, (b - at).min(63));
    u64::MAX << a & u64::MAX >> (63 - b)
}

impl Band<'_> {
    /// Whether something in this rectangle has not been painted yet.
    #[inline(always)]
    fn open(&self, (x0, x1): (f64, f64), rows: std::ops::Range<usize>) -> bool {
        let (x0, x1) = (x0.floor().max(0.0), x1.ceil().min(self.w as f64 - 1.0));
        if !(x0 <= x1) {
            return false;
        }
        let (x0, x1) = (x0 as usize, x1 as usize);
        let rows = rows.start - self.first..rows.end - self.first;
        (x0 / 64..=x1 / 64).any(|word| {
            let want = bits(word * 64, x0, x1);
            let done = &self.done[word][rows.clone()];
            done.iter().fold(false, |any, d| any | (want & !d != 0))
        })
    }

    /// The pixels x0..=x1 of a row, as far as they still show.
    #[inline(always)]
    fn fill(&mut self, y: usize, (x0, x1): (usize, usize), it: &Item) {
        for word in x0 / 64..=x1 / 64 {
            let done = &mut self.done[word][y];
            let new = bits(word * 64, x0, x1) & !*done;
            if new == 0 {
                continue;
            }
            let row = y * self.w + word * 64;
            // SAFETY: the bits stand for pixels of the row, x1 < w.
            let new = unsafe {
                put(
                    self.px.as_mut_ptr().add(row),
                    self.labels.map(|l| l.as_ptr().add(row)),
                    new,
                    it,
                )
            };
            *done |= new;
            self.left -= new.count_ones() as usize;
        }
    }
}

/// Paints the pixels of `new` whose label fits; returns them.
///
/// # Safety
/// The pixels (and labels) that the bits stand for exist.
#[inline(always)]
unsafe fn put(px: *mut u32, labels: Option<*const i32>, new: u64, it: &Item) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return avx2::put(px, labels, new, it.colour, it.keep);
    }
    let (mut open, mut put) = (new, 0);
    while open != 0 {
        let i = open.trailing_zeros() as usize;
        open &= open - 1;
        if labels.is_none_or(|l| *l.add(i) == it.keep) {
            *px.add(i) = it.colour;
            put |= 1 << i;
        }
    }
    put
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{BAND, CLOSE};
    use std::arch::x86_64::*;

    /// See [`super::put`].
    ///
    /// # Safety
    /// Needs AVX2, and as there.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn put(
        px: *mut u32,
        labels: Option<*const i32>,
        new: u64,
        colour: u32,
        keep: i32,
    ) -> u64 {
        let colour = _mm256_set1_epi32(colour as i32);
        let lane = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let (mut open, mut put) = (new, 0);
        while open != 0 {
            let at = open.trailing_zeros() as usize & !7;
            let some = open >> at & 255;
            open &= !(255 << at);
            let to = px.add(at).cast::<i32>();
            if labels.is_none() && some == 255 {
                _mm256_storeu_si256(to.cast(), colour);
                continue;
            }
            let v = _mm256_and_si256(_mm256_set1_epi32(some as i32), lane);
            let mut v = _mm256_cmpeq_epi32(v, lane);
            if let Some(labels) = labels {
                let l = _mm256_maskload_epi32(labels.add(at), v);
                v = _mm256_and_si256(v, _mm256_cmpeq_epi32(l, _mm256_set1_epi32(keep)));
                put |= (_mm256_movemask_ps(_mm256_castsi256_ps(v)) as u64) << at;
            }
            _mm256_maskstore_epi32(to, v, colour);
        }
        if labels.is_none() {
            new
        } else {
            put
        }
    }

    /// First and last columns of the rows from `y0` on, and a bit for every
    /// row where they are sure; as [`super::capsule_spans`].
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn capsule(
        (top, low): ((f64, f64), (f64, f64)),
        r: f64,
        y0: usize,
        n: usize,
        w: usize,
    ) -> ([i32; BAND], [i32; BAND], u32) {
        let set = |v: f64| _mm256_set1_pd(v);
        let (dx, dy) = (low.0 - top.0, low.1 - top.1);
        let len = (dx * dx + dy * dy).sqrt();
        let (nx, ny) = (dy / len * r, -dx / len * r);
        let slope = set(dx / dy);
        let (r2, zero) = (set(r * r), _mm256_setzero_pd());
        let inner = (set(top.1 - r * (1.0 - 1e-9)), set(low.1 + r * (1.0 - 1e-9)));
        let (mut lo, mut hi, mut sure) = ([0i32; BAND], [0i32; BAND], 0);
        for k in (0..n).step_by(4) {
            let y = _mm256_add_pd(set((y0 + k) as f64), _mm256_setr_pd(0.0, 1.0, 2.0, 3.0));
            let half = |c: f64| {
                let d = _mm256_sub_pd(y, set(c));
                _mm256_sqrt_pd(_mm256_max_pd(_mm256_sub_pd(r2, _mm256_mul_pd(d, d)), zero))
            };
            let (s0, s1) = (half(top.1), half(low.1));
            let side = |sign: f64| {
                let flip = set(if sign < 0.0 { -0.0 } else { 0.0 });
                let (e0, e1) = (set(top.1 + sign * ny), set(low.1 + sign * ny));
                let arc0 = _mm256_add_pd(set(top.0), _mm256_xor_pd(s0, flip));
                let arc1 = _mm256_add_pd(set(low.0), _mm256_xor_pd(s1, flip));
                let edge = _mm256_add_pd(
                    set(top.0 + sign * nx),
                    _mm256_mul_pd(_mm256_sub_pd(y, e0), slope),
                );
                let v = _mm256_blendv_pd(edge, arc1, _mm256_cmp_pd::<_CMP_GT_OQ>(y, e1));
                _mm256_blendv_pd(v, arc0, _mm256_cmp_pd::<_CMP_LT_OQ>(y, e0))
            };
            let (l, h) = (side(-1.0), side(1.0));
            // Not next to a whole number.
            let clear = |v: __m256d| {
                let whole = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
                let off = _mm256_andnot_pd(set(-0.0), _mm256_sub_pd(v, whole));
                _mm256_cmp_pd::<_CMP_GT_OQ>(off, set(CLOSE))
            };
            let ok = _mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(y, inner.0),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(y, inner.1),
                ),
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_sub_pd(h, l), set(1e-3)),
                    _mm256_and_pd(clear(l), clear(h)),
                ),
            );
            sure |= (_mm256_movemask_pd(ok) as u32) << k;
            // Within the range of the integers, whatever they are.
            let l = _mm256_min_pd(_mm256_max_pd(_mm256_ceil_pd(l), zero), set(w as f64));
            let h = _mm256_max_pd(h, set(-1.0));
            let h = _mm256_min_pd(_mm256_floor_pd(h), set(w as f64 - 1.0));
            // SAFETY: k + 4 <= BAND, a multiple of 4.
            unsafe {
                _mm_storeu_si128(lo.as_mut_ptr().add(k).cast(), _mm256_cvttpd_epi32(l));
                _mm_storeu_si128(hi.as_mut_ptr().add(k).cast(), _mm256_cvttpd_epi32(h));
            }
        }
        (lo, hi, sure)
    }
}

/// The spans of the capsule a-b in the `n` rows from `y0` on (at most
/// [`BAND`]): [`span`] for all rows at once.
#[inline(always)]
fn capsule_spans(
    a: (f64, f64),
    b: (f64, f64),
    r: f64,
    y0: usize,
    n: usize,
    w: usize,
    mut put: impl FnMut(usize, (usize, usize)),
) {
    // Each side is a straight edge between two tangent points and the
    // arcs of the end discs beyond them.
    let (top, low) = if a.1 <= b.1 { (a, b) } else { (b, a) };
    let (dx, dy) = (low.0 - top.0, low.1 - top.1);
    #[cfg(target_arch = "x86_64")]
    if dy > 1e-9 * r && dy > 0.0 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        let (lo, hi, sure) = unsafe { avx2::capsule((top, low), r, y0, n, w) };
        for k in 0..n {
            if sure >> k & 1 == 0 {
                if let Some(x) = span(&Shape::Capsule { a, b, r }, (y0 + k) as f64, w) {
                    put(y0 + k, x);
                }
            } else if lo[k] <= hi[k] {
                put(y0 + k, (lo[k] as usize, hi[k] as usize));
            }
        }
        return;
    }
    let len = (dx * dx + dy * dy).sqrt();
    let (nx, ny) = if len > 0.0 {
        (dy / len * r, -dx / len * r)
    } else {
        (r, 0.0)
    };
    let slope = if dy > 0.0 { dx / dy } else { 0.0 };
    let (r2, w1) = (r * r, w as f64 - 1.0);
    let mut lo = [0.0f64; BAND];
    let mut hi = [0.0f64; BAND];
    for (side, out) in [(-1.0, &mut lo), (1.0, &mut hi)] {
        let (e0, e1) = (top.1 + side * ny, low.1 + side * ny);
        let x0 = top.0 + side * nx;
        for (k, o) in out[..n].iter_mut().enumerate() {
            let y = (y0 + k) as f64;
            let (d0, d1) = (y - top.1, y - low.1);
            let arc0 = top.0 + side * (r2 - d0 * d0).max(0.0).sqrt();
            let arc1 = low.0 + side * (r2 - d1 * d1).max(0.0).sqrt();
            let edge = x0 + (y - e0) * slope;
            // A flat piece has no edge rows: e0 == e1.
            *o = if y < e0 {
                arc0
            } else if y > e1 {
                arc1
            } else {
                edge
            };
        }
    }
    // Where rounding could decide, `span` does.
    let flat = !(dy > 1e-9 * r);
    let (y_in0, y_in1) = (top.1 - r * (1.0 - 1e-9), low.1 + r * (1.0 - 1e-9));
    for k in 0..n {
        let y = (y0 + k) as f64;
        let (l, h) = (lo[k], hi[k]);
        let clear = |v: f64| (v - v.round()).abs() > CLOSE;
        let x = if !flat && y > y_in0 && y < y_in1 && h - l > 1e-3 && clear(l) && clear(h) {
            let (p, q) = (l.ceil().max(0.0), h.floor().min(w1));
            (p <= q).then_some((p as usize, q as usize))
        } else {
            span(&Shape::Capsule { a, b, r }, y, w)
        };
        if let Some(x) = x {
            put(y0 + k, x);
        }
    }
}

impl Shape {
    /// First and last column, roughly.
    #[inline(always)]
    fn columns(&self) -> (f64, f64) {
        match self {
            Shape::Capsule { a, b, r } => (a.0.min(b.0) - r, a.0.max(b.0) + r),
            Shape::Disc { c, r } => (c.0 - r, c.0 + r),
            Shape::Quad(q) => q.iter().fold(EMPTY, |m, c| (m.0.min(c.0), m.1.max(c.0))),
        }
    }
}

fn covers(shape: &Shape, x: f64, y: f64) -> bool {
    match *shape {
        Shape::Capsule { a, b, r } => dist2_to_segment(x, y, a.0, a.1, b.0, b.1) <= r * r,
        Shape::Disc { c, r } => {
            let (dx, dy) = ((x - c.0) / r, (y - c.1) / r);
            dx * dx + dy * dy <= 1.0
        }
        Shape::Quad(q) => {
            let mut sign = 0.0f64;
            for i in 0..4 {
                let ((ax, ay), (bx, by)) = (q[i], q[(i + 1) % 4]);
                let cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
                if cross != 0.0 {
                    if sign == 0.0 {
                        sign = cross;
                    } else if (cross < 0.0) != (sign < 0.0) {
                        return false;
                    }
                }
            }
            true
        }
    }
}

/// Closer to a pixel centre than this, `covers` decides.
const CLOSE: f64 = 1e-5;
const EMPTY: (f64, f64) = (f64::INFINITY, f64::NEG_INFINITY);

/// Where the row `y` enters and leaves the shape, from its geometry
/// (good to a millionth of a pixel).
#[inline(always)]
fn outline(shape: &Shape, y: f64) -> (f64, f64) {
    match *shape {
        Shape::Disc { c, r } => {
            let d = y - c.1;
            let e2 = r * r - d * d;
            if e2 < -1e-9 * r * r {
                return EMPTY;
            }
            let e = e2.max(0.0).sqrt();
            (c.0 - e, c.0 + e)
        }
        Shape::Capsule { a, b, r } => {
            // Each side is a straight edge between two tangent points and
            // the arcs of the end discs beyond them.
            let (top, low) = if a.1 <= b.1 { (a, b) } else { (b, a) };
            let (dx, dy) = (low.0 - top.0, low.1 - top.1);
            let len = (dx * dx + dy * dy).sqrt();
            let (nx, ny) = if len > 0.0 {
                (dy / len * r, -dx / len * r)
            } else {
                (r, 0.0)
            };
            if y < top.1 - r * (1.0 + 1e-9) || y > low.1 + r * (1.0 + 1e-9) {
                return EMPTY;
            }
            let side = |sign: f64| {
                let (y0, y1) = (top.1 + sign * ny, low.1 + sign * ny);
                let c = if y < y0 {
                    top
                } else if y > y1 {
                    low
                } else if y1 > y0 {
                    return top.0 + sign * nx + (y - y0) / dy * dx;
                } else if sign * dx > 0.0 {
                    low
                } else {
                    top
                };
                let d = y - c.1;
                c.0 + sign * (r * r - d * d).max(0.0).sqrt()
            };
            (side(-1.0), side(1.0))
        }
        Shape::Quad(q) => {
            let mut row = EMPTY;
            for i in 0..4 {
                let (a, b) = (q[i], q[(i + 1) % 4]);
                if y < a.1.min(b.1) || y > a.1.max(b.1) {
                    continue;
                }
                let (l, r) = if a.1 == b.1 {
                    (a.0.min(b.0), a.0.max(b.0))
                } else {
                    let x = a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0);
                    (x, x)
                };
                row = (row.0.min(l), row.1.max(r));
            }
            row
        }
    }
}

/// First and last pixel of the row that `covers` accepts.
#[inline(always)]
fn span(shape: &Shape, y: f64, w: usize) -> Option<(usize, usize)> {
    let (lo, hi) = outline(shape, y);
    if !(lo <= hi) {
        return None;
    }
    let clear = |v: f64| (v - v.round()).abs() > CLOSE;
    if hi - lo > 1e-3 && clear(lo) && clear(hi) {
        let a = lo.ceil().max(0.0);
        let b = hi.floor().min(w as f64 - 1.0);
        return (a <= b).then_some((a as usize, b as usize));
    }
    let mut a = (lo.floor() - 1.0).max(0.0) as i64;
    let mut b = ((hi.ceil() + 1.0) as i64).min(w as i64 - 1);
    while a <= b && !covers(shape, a as f64, y) {
        a += 1;
    }
    while b > a && !covers(shape, b as f64, y) {
        b -= 1;
    }
    (a <= b).then_some((a as usize, b as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Painting by spans equals testing every pixel, stroke by stroke.
    #[test]
    fn spans_equal_the_pixel_test() {
        let (w, h) = (97, 83);
        let mut rng = ae_detmath::SplitMix64::new(5);
        let mut r = |lo: f64, hi: f64| lo + (hi - lo) * rng.next_f64();
        let labels: Vec<i32> = (0..w * h)
            .map(|i| ((i % w) / 9 + i / w / 7) as i32 % 3)
            .collect();
        for round in 0..40 {
            let masked = round % 2 == 1;
            let mut s = Strokes::default();
            for k in 0..200 {
                let colour = k as u32 + 1;
                // whole numbers now and then: ties and flat edges
                let snap = |v: f64| if k % 3 == 0 { v.round() } else { v };
                let mut p = || (snap(r(-20.0, 115.0)), snap(r(-20.0, 100.0)));
                match k % 5 {
                    0 | 1 => {
                        let a = p();
                        let pts = [a, (a.0 + 9.0, a.1), p()];
                        s.capsule(&pts[..1 + k % 3], snap(r(0.0, 12.0)), colour, k as i32 % 3);
                    }
                    2 => s.capsule(&[p(), p()], r(0.2, 5.0), colour, k as i32 % 3),
                    3 => {
                        let c = p();
                        s.disc(c.0, c.1, snap(r(0.0, 9.0)), colour);
                    }
                    _ => {
                        let c = p();
                        let (sin, cos) = ae_detmath::sin_cos(r(0.0, 6.3));
                        let (l, m) = (r(2.0, 20.0), r(1.5, 9.0));
                        s.quad(
                            [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)].map(|(a, b)| {
                                (
                                    c.0 + a * l * cos - b * m * sin,
                                    c.1 + a * l * sin + b * m * cos,
                                )
                            }),
                            colour,
                        );
                    }
                }
            }
            let mut want = vec![0u32; w * h];
            for it in &s.items {
                for i in 0..w * h {
                    let at = ((i % w) as f64, (i / w) as f64);
                    let inside = match it.form {
                        Form::One(shape) => covers(&shape, at.0, at.1),
                        Form::Line { first, end, r } => {
                            s.points[first as usize..end as usize].windows(2).any(|p| {
                                covers(
                                    &Shape::Capsule {
                                        a: p[0],
                                        b: p[1],
                                        r,
                                    },
                                    at.0,
                                    at.1,
                                )
                            })
                        }
                    };
                    if (!masked || labels[i] == it.keep) && inside {
                        want[i] = it.colour;
                    }
                }
            }
            let mut got = vec![0u32; w * h];
            s.draw(&mut got, w, masked.then_some(&labels[..]), 7);
            assert!(got == want, "masked {masked}");
        }
    }
}
