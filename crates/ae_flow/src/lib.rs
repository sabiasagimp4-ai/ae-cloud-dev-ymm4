//! Flow along an image's edges, host independent.
//!
//! - [`TangentField`]: one unit vector per pixel, the minor eigenvector of the
//!   smoothed structure tensor (the direction in which the image changes
//!   least, i.e. along its edges and brush strokes). The tensor is
//!   [`ae_kuwahara::sector::orientations`] (Sobel gradients, box-smoothed
//!   twice), shared with the anisotropic Kuwahara windows.
//! - [`trace`]: follows a streamline of the field from a point (Euler steps of
//!   [`STEP`] rendered pixels, the tangent interpolated bilinearly), keeping
//!   the direction consistent although eigenvectors have no sign, and reports
//!   each sample with its position and arc length in full-resolution pixels.
//!   [`Tracer`] is the same trace stepped sample by sample, for callers that
//!   interleave several traces.
//! - [`bilinear`]: the four pixels and weights of a bilinear sample (edge
//!   pixels repeated), for sampling a texture along the streamline.
//!
//! This is the integration half of line integral convolution (Cabral &
//! Leedom 1993); the weighting of the samples is left to the caller.
//!
//! Only +, -, *, / and sqrt (exactly rounded in IEEE 754): bit-identical on
//! every platform and for every worker count. No libm calls. The walk's
//! arithmetic must not be approximated — see [`TangentField::direction`]
//! for why (the consumer's texture is discontinuous).

// `!(x < y)` is deliberate (NaN goes to the safe branch).
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use ae_kuwahara::sector::orientations;
use ae_plugin_kit::parallel::{for_each_row_range, new_rows};
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_arch = "x86_64")]
pub mod x4;

/// Length of one tracing step, in rendered pixels.
pub const STEP: f64 = 0.5;

/// How far the squared length of a unit vector may be from 1.
const UNIT_ERROR: f64 = 1.0 / (1u64 << 49) as f64;

/// `at(i)` for every pixel `i` of a `width x height` image, surrounded by a
/// border of one repeated pixel: `(width + 2) * (height + 2)` values.
pub fn bordered<T: Copy + Send + Pod>(
    width: usize,
    height: usize,
    workers: usize,
    at: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let stride = width + 2;
    if width == 0 || height == 0 {
        return Vec::new();
    }
    // SAFETY: every element is written, and `T` has no invalid bit patterns.
    unsafe {
        new_rows(stride * (height + 2), stride, 16, workers, |y0, rows| {
            for (dy, row) in rows.chunks_exact_mut(stride).enumerate() {
                let y = ((y0 + dy).clamp(1, height) - 1) * width;
                for (x, v) in row[1..=width].iter_mut().enumerate() {
                    *v = at(y + x);
                }
                row[0] = row[1];
                row[width + 1] = row[width];
            }
        })
    }
}

/// Types [`bordered`] may leave unset until it writes them.
///
/// # Safety
/// Every bit pattern must be valid.
pub unsafe trait Pod {}
// SAFETY: floats and arrays of them.
unsafe impl Pod for f32 {}
unsafe impl Pod for [f32; 4] {}
unsafe impl Pod for [f64; 2] {}

/// A unit tangent vector per pixel of a `width x height` image (row-major).
pub struct TangentField {
    width: usize,
    height: usize,
    /// The vectors with a border of one repeated pixel (see [`bordered`]), so
    /// that the pixels of a bilinear sample need no clamping.
    t: Vec<[f64; 2]>,
    /// Whether every tangent is a unit vector (within rounding). True for
    /// fields built from an image (the tensor eigenvector code only returns
    /// unit vectors); explicit vectors are not trusted.
    unit: bool,
}

impl TangentField {
    /// The minor eigenvectors of the structure tensor of a `width x height`
    /// image; `value(i)` gives the channels of pixel `i` (e.g. premultiplied
    /// R, G, B). The tensor is box-smoothed twice with `radius` pixels (0: not
    /// smoothed). Flat areas get the horizontal direction.
    pub fn from_image<const CH: usize>(
        width: usize,
        height: usize,
        radius: usize,
        workers: usize,
        value: impl Fn(usize) -> [f64; CH] + Sync,
    ) -> Self {
        let o = orientations(width, height, (0, 0, width, height), radius, workers, value);
        Self {
            width,
            height,
            t: bordered(width, height, workers, |i| [o[i].c, o[i].s]),
            unit: true,
        }
    }

    /// A field from explicit vectors (`width * height` of them, row-major).
    pub fn from_vectors(width: usize, height: usize, t: Vec<[f64; 2]>) -> Self {
        assert_eq!(t.len(), width * height, "one vector per pixel");
        Self {
            width,
            height,
            t: bordered(width, height, 1, |i| t[i]),
            unit: false,
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// Row-major index of the pixel containing `(x, y)` (pixel `(i, j)` covers
    /// `[i, i + 1) x [j, j + 1)`), or `None` outside the image.
    #[inline]
    pub fn index(&self, x: f64, y: f64) -> Option<usize> {
        if !(x >= 0.0 && y >= 0.0) {
            return None;
        }
        // truncation is floor for non-negative values
        let (ix, iy) = (x as usize, y as usize);
        (ix < self.width && iy < self.height).then(|| iy * self.width + ix)
    }

    /// The tangent of pixel `i`.
    #[inline]
    pub fn get(&self, i: usize) -> [f64; 2] {
        self.t[(i / self.width + 1) * (self.width + 2) + i % self.width + 1]
    }

    /// Whether every tangent has length 1 within a few ulp, so that every
    /// step of a streamline is [`STEP`] within a few ulp too.
    pub fn is_unit(&self, workers: usize) -> bool {
        let stride = self.width + 2;
        let bad = AtomicBool::new(false);
        for_each_row_range(self.t.len() / stride, workers, |rows| {
            let near = |t: &[f64; 2]| (t[0] * t[0] + t[1] * t[1] - 1.0).abs() <= UNIT_ERROR;
            let row = |y: usize| &self.t[y * stride..(y + 1) * stride];
            if !rows.map(row).all(|r| r.iter().all(near)) {
                bad.store(true, Ordering::Relaxed);
            }
        });
        !bad.into_inner()
    }

    /// The tangent at `(x, y)`, interpolated bilinearly and pointing the way
    /// of `d`: eigenvectors have no sign, so each of the four pixels' tangents
    /// is flipped towards `d` before they are mixed (mixing them as they are
    /// would cancel opposite ones). Falls back to `nearest`'s tangent where
    /// the mix vanishes.
    ///
    /// This stays in full f64 on purpose: the walk's samples feed a
    /// discontinuous texture in the consumer (per-pixel cell noise), so a
    /// ~1e-7 perturbation of the direction — an f32 mix, say — diverges
    /// individual streamlines near the field's singular points and shows up
    /// as isolated full-scale outliers in the output (measured on Track 12:
    /// max |Δ| 0.60 of full scale at f32 directions, while approximations
    /// that leave the walk's arithmetic untouched — f32 accumulation of
    /// the samples — stay at max |Δ| 2e-6).
    #[inline]
    pub fn direction(&self, x: f64, y: f64, nearest: usize, d: [f64; 2]) -> [f64; 2] {
        let align = |t: [f64; 2]| {
            if t[0] * d[0] + t[1] * d[1] < 0.0 {
                [-t[0], -t[1]]
            } else {
                t
            }
        };
        let (idx, w) = bilinear(self.width, self.height, x, y);
        let (mut u, mut v) = (0.0, 0.0);
        for k in 0..4 {
            let t = align(self.get(idx[k]));
            u += w[k] * t[0];
            v += w[k] * t[1];
        }
        let len = (u * u + v * v).sqrt();
        if len > 0.0 {
            [u / len, v / len]
        } else {
            align(self.get(nearest))
        }
    }
}

/// `f.floor()` without a libm call: on the base x86-64 target (SSE2 only,
/// no `roundsd`) `f64::floor` goes through the PLT, and this crate promises
/// no libm calls. (Measured speed-neutral in the walk; kept for the
/// promise.) This is bit-identical to `floor` for every input: NaN and
/// the infinities return themselves, |f| >= 2^52 is already an integer,
/// below that the truncating cast is exact and the -1 adjustment is an
/// exact integer step; -0.0 keeps its sign via the `t == f` arm.
#[inline]
fn floor(f: f64) -> f64 {
    if f.is_nan() || !(f.abs() < 4_503_599_627_370_496.0) {
        return f;
    }
    let t = f as i64 as f64;
    if t > f {
        t - 1.0
    } else if t < f {
        t
    } else {
        f
    }
}

/// The four pixels (row-major indices) and weights of a bilinear sample of a
/// `width x height` image at `(x, y)` (pixel centres at `i + 0.5`; pixels
/// beyond the edge repeat the edge). The weights sum to 1.
#[inline]
pub fn bilinear(width: usize, height: usize, x: f64, y: f64) -> ([usize; 4], [f64; 4]) {
    let axis = |p: f64, n: usize| {
        let f = p - 0.5;
        let f0 = floor(f);
        let a = f - f0;
        let last = n as f64 - 1.0;
        let i0 = f0.clamp(0.0, last) as usize;
        let i1 = (f0 + 1.0).clamp(0.0, last) as usize;
        (i0, i1, a)
    };
    let (x0, x1, ax) = axis(x, width);
    let (y0, y1, ay) = axis(y, height);
    (
        [
            y0 * width + x0,
            y0 * width + x1,
            y1 * width + x0,
            y1 * width + x1,
        ],
        [
            (1.0 - ax) * (1.0 - ay),
            ax * (1.0 - ay),
            (1.0 - ax) * ay,
            ax * ay,
        ],
    )
}

/// One streamline trace in progress, stepped sample by sample (the core of
/// [`trace`]). Stepping several tracers alternately computes exactly the
/// same samples in exactly the same order as running each trace on its own;
/// it only interleaves independent work.
pub struct Tracer<'a> {
    field: &'a TangentField,
    px: f64,
    py: f64,
    s: f64,
    d: [f64; 2],
    ds: (f64, f64),
    reach: f64,
    unit_ds: bool,
    step_lo: f64,
    done: bool,
}

impl<'a> Tracer<'a> {
    /// A trace through `(x, y)` starting along the tangent there (`sign` = 1)
    /// or against it (`sign` = -1); see [`trace`] for the exact semantics.
    /// A start outside the field yields a tracer that is already done.
    pub fn new(
        field: &'a TangentField,
        x: f64,
        y: f64,
        sign: f64,
        reach: f64,
        ds: (f64, f64),
    ) -> Self {
        // `x / 1.0 == x` for every f64, so a unit downsample needs no division.
        let unit_ds = ds.0 == 1.0 && ds.1 == 1.0;
        // Lower bound of the arc length one more step would add in a unit
        // field: whatever direction comes next, its length after the `ds`
        // scaling is at least the smaller axis factor (the 1e-9 margin covers
        // the rounding of the tangents and of the interpolated direction,
        // each a few ulp).
        let step_lo = STEP * (1.0 / ds.0.abs()).min(1.0 / ds.1.abs()) * (1.0 - 1e-9);
        let Some(start) = field.index(x, y) else {
            return Self {
                field,
                px: x,
                py: y,
                s: 0.0,
                d: [0.0, 0.0],
                ds,
                reach,
                unit_ds,
                step_lo,
                done: true,
            };
        };
        let t = field.get(start);
        Self {
            field,
            px: x,
            py: y,
            s: 0.0,
            d: [t[0] * sign, t[1] * sign],
            ds,
            reach,
            unit_ds,
            step_lo,
            done: false,
        }
    }

    /// The next sample `(s, x, y, i)` of the streamline, or `None` when the
    /// trace has ended (at `reach`, at the edge of the field, or where the
    /// field is zero).
    pub fn next_sample(&mut self) -> Option<(f64, f64, f64, usize)> {
        if self.done {
            return None;
        }
        let (u, v) = if self.unit_ds {
            (self.d[0], self.d[1])
        } else {
            (self.d[0] / self.ds.0, self.d[1] / self.ds.1)
        };
        let step = STEP * (u * u + v * v).sqrt();
        if !(step > 0.0) {
            self.done = true;
            return None;
        }
        self.s += step;
        if !(self.s < self.reach) {
            self.done = true;
            return None;
        }
        self.px += STEP * self.d[0];
        self.py += STEP * self.d[1];
        let Some(i) = self.field.index(self.px, self.py) else {
            self.done = true;
            return None;
        };
        let sample = (self.s, self.px, self.py, i);
        // The direction computed here feeds only the next step's length and
        // move, and the reach check runs before both: when even the shortest
        // possible next step ends the trace there, computing the direction
        // cannot change anything, so skip it.
        if self.field.unit && self.s + self.step_lo >= self.reach {
            self.done = true;
        } else {
            self.d = self.field.direction(self.px, self.py, i, self.d);
        }
        Some(sample)
    }
}

/// Follows the streamline through `(x, y)` (rendered pixels; pixel centres
/// are at `i + 0.5`), starting along the tangent there (`sign` = 1) or against
/// it (`sign` = -1), and calls `visit(s, x, y, i)` for every sample after the
/// start: `s` is the arc length so far in full-resolution pixels (each
/// rendered step is scaled by the downsampling `ds`, x and y), strictly
/// increasing and below `reach`, `(x, y)` the sample's position and `i` the
/// index of the pixel it falls in.
///
/// At each sample the next direction is the bilinear tangent there
/// ([`TangentField::direction`]), turned to keep going the same way. The streamline ends at `reach`, at the edge of the field, or where the
/// field is zero. Samples stay within `reach * ds` rendered pixels (per axis)
/// of the start.
pub fn trace(
    field: &TangentField,
    x: f64,
    y: f64,
    sign: f64,
    reach: f64,
    ds: (f64, f64),
    mut visit: impl FnMut(f64, f64, f64, usize),
) {
    let mut tracer = Tracer::new(field, x, y, sign, reach, ds);
    while let Some((s, px, py, i)) = tracer.next_sample() {
        visit(s, px, py, i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(w: usize, h: usize, t: [f64; 2]) -> TangentField {
        TangentField::from_vectors(w, h, vec![t; w * h])
    }

    fn samples(field: &TangentField, x: f64, y: f64, sign: f64, reach: f64) -> Vec<(f64, usize)> {
        let mut v = Vec::new();
        trace(field, x, y, sign, reach, (1.0, 1.0), |s, _, _, i| {
            v.push((s, i))
        });
        v
    }

    #[test]
    fn straight_field_steps_half_a_pixel() {
        let f = uniform(16, 16, [1.0, 0.0]);
        let v = samples(&f, 5.5, 5.5, 1.0, 3.0);
        let s: Vec<f64> = v.iter().map(|p| p.0).collect();
        assert_eq!(s, [0.5, 1.0, 1.5, 2.0, 2.5]);
        let x: Vec<usize> = v.iter().map(|p| p.1 % 16).collect();
        assert_eq!(x, [6, 6, 7, 7, 8]);
        assert!(v.iter().all(|p| p.1 / 16 == 5));
        // backwards
        let x: Vec<usize> = samples(&f, 5.5, 5.5, -1.0, 3.0)
            .iter()
            .map(|p| p.1 % 16)
            .collect();
        assert_eq!(x, [5, 4, 4, 3, 3]);
    }

    #[test]
    fn eigenvector_signs_do_not_turn_the_streamline_back() {
        // Tangents alternate sign from column to column.
        let (w, h) = (32, 4);
        let t = (0..w * h)
            .map(|i| if i % 2 == 0 { [1.0, 0.0] } else { [-1.0, 0.0] })
            .collect();
        let f = TangentField::from_vectors(w, h, t);
        let v = samples(&f, 10.5, 1.5, 1.0, 8.0);
        let x: Vec<usize> = v.iter().map(|p| p.1 % w).collect();
        assert!(x.windows(2).all(|p| p[1] >= p[0]), "{x:?}");
        assert_eq!(*x.last().unwrap(), 18);
    }

    #[test]
    fn stops_at_the_edge_and_for_zero_or_invalid_input() {
        let f = uniform(8, 8, [0.0, 1.0]);
        let v = samples(&f, 3.5, 6.5, 1.0, 100.0);
        // y = 7.0, 7.5 inside, 8.0 outside
        assert_eq!(v.len(), 2);
        let z = uniform(8, 8, [0.0, 0.0]);
        assert!(samples(&z, 3.5, 3.5, 1.0, 100.0).is_empty());
        assert!(samples(&f, -1.0, 3.5, 1.0, 100.0).is_empty());
        assert!(samples(&f, 3.5, 3.5, 1.0, 0.0).is_empty());
        assert!(samples(&f, 3.5, 3.5, 1.0, f64::NAN).is_empty());
    }

    #[test]
    fn downsampling_scales_the_arc_length() {
        let f = uniform(64, 4, [1.0, 0.0]);
        let mut half = Vec::new();
        trace(&f, 10.5, 1.5, 1.0, 6.0, (0.5, 0.5), |s, _, _, i| {
            half.push((s, i))
        });
        // 0.5 rendered px = 1 full-resolution px; reach 6 = 3 rendered px
        assert_eq!(
            half.iter().map(|p| p.0).collect::<Vec<_>>(),
            [1.0, 2.0, 3.0, 4.0, 5.0]
        );
        // the same pixels as a full-resolution reach of 3
        let full = samples(&f, 10.5, 1.5, 1.0, 3.0);
        assert_eq!(
            half.iter().map(|p| p.1).collect::<Vec<_>>(),
            full.iter().map(|p| p.1).collect::<Vec<_>>()
        );
    }

    #[test]
    fn follows_a_circular_field() {
        // Tangents of circles around (32, 32).
        let n = 64;
        let t = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f64 + 0.5 - 32.0, (i / n) as f64 + 0.5 - 32.0);
                let r = (x * x + y * y).sqrt();
                if r > 0.0 {
                    [-y / r, x / r]
                } else {
                    [1.0, 0.0]
                }
            })
            .collect();
        let f = TangentField::from_vectors(n, n, t);
        let r0 = 20.0;
        let mut worst: f64 = 0.0;
        trace(&f, 32.0 + r0, 32.0, 1.0, 30.0, (1.0, 1.0), |_, x, y, _| {
            let (x, y) = (x - 32.0, y - 32.0);
            worst = worst.max(((x * x + y * y).sqrt() - r0).abs());
        });
        assert!(worst < 1.0, "drifted {worst} px off the circle");
    }

    #[test]
    fn bilinear_weights_and_edges() {
        // Pixel centres sample exactly one pixel.
        let (i, w) = bilinear(4, 3, 2.5, 1.5);
        assert_eq!(i[0], 6);
        assert_eq!(w, [1.0, 0.0, 0.0, 0.0]);
        // Half way between four pixels.
        let (i, w) = bilinear(4, 3, 2.0, 1.0);
        assert_eq!(i, [1, 2, 5, 6]);
        assert_eq!(w, [0.25; 4]);
        // Beyond the edge the edge pixel repeats.
        let (i, w) = bilinear(4, 3, 0.1, 2.9);
        assert!(i.iter().zip(w).all(|(&i, w)| w == 0.0 || i == 8));
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn interpolated_tangents_align_signs_first() {
        // Left column (1, 0), right column (-1, 0): the same line, opposite
        // signs. Mixed as they are they would cancel half way.
        let f = TangentField::from_vectors(2, 1, vec![[1.0, 0.0], [-1.0, 0.0]]);
        assert_eq!(f.direction(1.0, 0.5, 0, [1.0, 0.0]), [1.0, 0.0]);
        assert_eq!(f.direction(1.0, 0.5, 0, [-1.0, 0.0]), [-1.0, 0.0]);
        // Between a horizontal and a vertical tangent: the diagonal.
        let f = TangentField::from_vectors(2, 1, vec![[1.0, 0.0], [0.0, 1.0]]);
        let t = f.direction(1.0, 0.5, 0, [1.0, 1.0]);
        let r = 0.5f64.sqrt();
        assert!(
            (t[0] - r).abs() < 1e-15 && (t[1] - r).abs() < 1e-15,
            "{t:?}"
        );
    }

    #[test]
    fn tangents_follow_the_edges_of_an_image() {
        // Vertical stripes: the image changes along x only, so the tangent
        // (minor eigenvector) is vertical.
        let (w, h) = (24, 24);
        let f = TangentField::from_image(w, h, 2, 1, |i| {
            let x = i % w;
            [if (x / 4) % 2 == 0 { 0.0 } else { 1.0 }]
        });
        for y in 4..20 {
            for x in 4..20 {
                let t = f.get(y * w + x);
                assert!(
                    t[0].abs() < 1e-9 && (t[1].abs() - 1.0).abs() < 1e-9,
                    "{t:?}"
                );
            }
        }
        // Horizontal stripes: horizontal tangent.
        let f = TangentField::from_image(w, h, 1, 2, |i| {
            let y = i / w;
            [if (y / 3) % 2 == 0 { 0.2 } else { 0.9 }]
        });
        let t = f.get(12 * w + 12);
        assert!(
            t[1].abs() < 1e-9 && (t[0].abs() - 1.0).abs() < 1e-9,
            "{t:?}"
        );
    }
}
