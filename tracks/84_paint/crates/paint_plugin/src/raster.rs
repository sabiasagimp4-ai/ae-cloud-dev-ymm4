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
        let h = px.len() / w;
        let mut bands: Vec<Vec<u32>> = vec![Vec::new(); h.div_ceil(BAND)];
        for (i, it) in self.items.iter().enumerate() {
            if it.y1 < 0 || it.y0 >= h as i32 {
                continue;
            }
            let (a, b) = (
                it.y0.max(0) as usize / BAND,
                (it.y1 as usize).min(h - 1) / BAND,
            );
            for band in &mut bands[a..=b] {
                band.push(i as u32);
            }
        }
        let workers = if self.items.len() < 64 { 1 } else { workers };
        par_rows(px, w, BAND, workers, |first, rows| {
            with_avx2(|| {
                let last = first + rows.len() / w - 1;
                for &i in &bands[first / BAND] {
                    let it = &self.items[i as usize];
                    let mut fill = |y: usize, (x0, x1): (usize, usize)| {
                        let row = &mut rows[(y - first) * w..][x0..=x1];
                        match labels {
                            None => row.fill(it.colour),
                            Some(labels) => {
                                for (p, &l) in row.iter_mut().zip(&labels[y * w + x0..]) {
                                    if l == it.keep {
                                        *p = it.colour;
                                    }
                                }
                            }
                        }
                    };
                    match it.form {
                        Form::One(shape) => {
                            for y in
                                it.y0.max(first as i32) as usize..=it.y1.min(last as i32) as usize
                            {
                                if let Some(x) = span(&shape, y as f64, w) {
                                    fill(y, x);
                                }
                            }
                        }
                        Form::Line { first: a, end, r } => {
                            // Neighbouring pieces overlap: fill what they cover
                            // together in a row once.
                            let mut open: [Option<(usize, usize)>; BAND] = [None; BAND];
                            for s in self.points[a as usize..end as usize].windows(2) {
                                capsule_spans(s[0], s[1], r, first, last, w, |y, (x0, x1)| {
                                    let o = &mut open[y - first];
                                    match o {
                                        Some(o) if x0 <= o.1 + 1 && o.0 <= x1 + 1 => {
                                            *o = (o.0.min(x0), o.1.max(x1))
                                        }
                                        _ => {
                                            if let Some(o) = o.replace((x0, x1)) {
                                                fill(y, o);
                                            }
                                        }
                                    }
                                });
                            }
                            for (k, o) in open.iter().enumerate() {
                                if let Some(o) = o {
                                    fill(first + k, *o);
                                }
                            }
                        }
                    }
                }
            })
        });
    }
}

/// The spans of the capsule a-b in the rows `first..=last` (at most
/// [`BAND`] of them): [`span`] for all rows at once.
#[inline(always)]
fn capsule_spans(
    a: (f64, f64),
    b: (f64, f64),
    r: f64,
    first: usize,
    last: usize,
    w: usize,
    mut put: impl FnMut(usize, (usize, usize)),
) {
    let y0 = (a.1.min(b.1) - r).floor().max(first as f64);
    let y1 = (a.1.max(b.1) + r).ceil().min(last as f64);
    if !(y0 <= y1) {
        return;
    }
    let (y0, n) = (y0 as usize, (y1 - y0) as usize + 1);
    // Each side is a straight edge between two tangent points and the
    // arcs of the end discs beyond them.
    let (top, low) = if a.1 <= b.1 { (a, b) } else { (b, a) };
    let (dx, dy) = (low.0 - top.0, low.1 - top.1);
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
