//! Round and elliptical Kuwahara windows: eight overlapping sectors with
//! smooth polynomial weights (after Kyprianidis et al., "Anisotropic Kuwahara
//! filtering with polynomial weighting functions"), so the brush marks are
//! round instead of square, or follow the image's edges (anisotropic).
//!
//! - [`Shape`]: maps a pixel offset into the unit disc (a circle, or an
//!   ellipse along a direction) and lists the offsets to visit. Large windows
//!   are sampled on a coarser grid (at most [`MAX_TAP_RADIUS`] steps from the
//!   centre per axis) so the cost per pixel stays bounded.
//! - [`sector_weights`]: the eight sector weights of a unit-disc point; they
//!   sum to the radial falloff `(1 - r^2)^2`, which is 0 at the rim, so the
//!   result changes continuously with the radius.
//! - [`sector_kuwahara`]: weighted channel means of the eight sectors, mixed by
//!   [`crate::kuwahara::blend`] like the square quadrants.
//! - [`orientations`]: per-pixel edge direction and anisotropy from the
//!   smoothed structure tensor (Sobel gradients, box-smoothed twice).
//!
//! Only +, -, *, / and sqrt (exactly rounded in IEEE 754): bit-identical on
//! every platform. No libm calls (no exp, atan2, sin or cos).

#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use crate::kuwahara::{blend, Sat};
use ae_plugin_kit::parallel::for_each_row_chunk;

/// Offset of the sector parabolas (unit-disc units): how much the sectors
/// overlap around the centre.
pub const ZETA: f64 = 0.15;
/// Parabola curvature: a sector's weight reaches 0 at 3/8 pi from its axis on
/// the rim, `(ZETA + cos(3pi/8)) / sin^2(3pi/8)`.
pub const ETA: f64 = 0.624_077_460_456_036_7;
const SQRT_HALF: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Largest number of sampling steps from the centre per axis.
pub const MAX_TAP_RADIUS: isize = 16;
/// The window's long axis is at most this many times the radius
/// (anisotropic windows: `a = r (1 + A)`, `b = r / (1 + A)`, `A` in [0, 1]).
pub const MAX_ELONGATION: f64 = 2.0;

/// The eight sector weights of unit-disc point `(x, y)`, or `None` outside the
/// disc. They sum to `(1 - x^2 - y^2)^2`.
#[inline]
pub fn sector_weights(x: f64, y: f64) -> Option<[f64; 8]> {
    let r2 = x * x + y * y;
    if !(r2 < 1.0) {
        return None;
    }
    let falloff = (1.0 - r2) * (1.0 - r2);
    // Same parabolas on the axes rotated by 45 degrees.
    let (u, v) = ((x - y) * SQRT_HALF, (x + y) * SQRT_HALF);
    let p = |along: f64, across: f64| {
        let z = (along + ZETA - ETA * across * across).max(0.0);
        z * z
    };
    let mut z = [
        p(y, x),
        p(-y, x),
        p(x, y),
        p(-x, y),
        p(v, u),
        p(-v, u),
        p(u, v),
        p(-u, v),
    ];
    let total: f64 = z.iter().sum();
    if !(total > 0.0) {
        return None;
    }
    let k = falloff / total;
    for w in &mut z {
        *w *= k;
    }
    Some(z)
}

/// A window: pixel offset `(dx, dy)` maps to the unit-disc point
/// `m * (dx, dy)`; offsets visited are multiples of `step` within `bx`, `by`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    m: [f64; 4],
    bx: isize,
    by: isize,
    step: isize,
}

impl Shape {
    /// Ellipse with semi-axes `a` along unit direction `(c, s)` and `b` across
    /// it, in full-resolution pixels; `ds` = rendered pixels per
    /// full-resolution pixel (x, y). `None` when no neighbour is reached (the
    /// result is then the pixel itself).
    pub fn ellipse(a: f64, b: f64, c: f64, s: f64, ds: (f64, f64)) -> Option<Shape> {
        if !(a > 0.0 && b > 0.0) {
            return None;
        }
        let (dx, dy) = ds;
        let bx = (dx * (a * a * c * c + b * b * s * s).sqrt()).floor();
        let by = (dy * (a * a * s * s + b * b * c * c).sqrt()).floor();
        if !(bx.is_finite() && by.is_finite()) || (bx < 1.0 && by < 1.0) {
            return None;
        }
        let (bx, by) = (bx as isize, by as isize);
        let reach = bx.max(by);
        let step = (reach + MAX_TAP_RADIUS - 1) / MAX_TAP_RADIUS;
        Some(Shape {
            m: [c / (a * dx), s / (a * dy), -s / (b * dx), c / (b * dy)],
            bx,
            by,
            step: step.max(1),
        })
    }

    /// Circle of radius `r` full-resolution pixels.
    pub fn circle(r: f64, ds: (f64, f64)) -> Option<Shape> {
        Shape::ellipse(r, r, 1.0, 0.0, ds)
    }

    /// Ellipse of "radius" `r` along direction `(c, s)` with anisotropy `A` in
    /// [0, 1]: semi-axes `r (1 + A)` and `r / (1 + A)` (same area as the circle).
    pub fn oriented(r: f64, o: Orientation, ds: (f64, f64)) -> Option<Shape> {
        let e = 1.0 + o.anisotropy.clamp(0.0, MAX_ELONGATION - 1.0);
        Shape::ellipse(r * e, r / e, o.c, o.s, ds)
    }

    /// Largest offset reached, per axis (input margin a render needs).
    pub fn reach(&self) -> (isize, isize) {
        (self.bx, self.by)
    }
}

/// Something that visits a window's offsets with their sector weights.
pub trait Taps {
    /// Largest offset reached, per axis.
    fn reach(&self) -> (isize, isize);
    /// Sum of each sector's weights over all taps (in tap order), if known.
    fn totals(&self) -> Option<[f64; 8]> {
        None
    }
    /// Calls `f(dx, dy, weights)` for every visited offset inside the window
    /// (row by row, the same order every time).
    fn for_each_tap(&self, f: impl FnMut(isize, isize, &[f64; 8]));
}

impl Taps for Shape {
    fn reach(&self) -> (isize, isize) {
        (self.bx, self.by)
    }

    #[inline]
    fn for_each_tap(&self, mut f: impl FnMut(isize, isize, &[f64; 8])) {
        let (kx, ky) = (self.bx / self.step, self.by / self.step);
        for j in -ky..=ky {
            let dy = j * self.step;
            for i in -kx..=kx {
                let dx = i * self.step;
                let (fx, fy) = (dx as f64, dy as f64);
                let x = self.m[0] * fx + self.m[1] * fy;
                let y = self.m[2] * fx + self.m[3] * fy;
                if let Some(w) = sector_weights(x, y) {
                    f(dx, dy, &w);
                }
            }
        }
    }
}

/// The taps of one [`Shape`], computed once (for windows shared by many
/// pixels). Gives exactly the same taps as the shape.
pub struct Kernel {
    taps: Vec<(isize, isize, [f64; 8])>,
    reach: (isize, isize),
    totals: [f64; 8],
}

impl Kernel {
    pub fn new(shape: &Shape) -> Self {
        let mut taps = Vec::new();
        shape.for_each_tap(|dx, dy, w| taps.push((dx, dy, *w)));
        let mut totals = [0.0f64; 8];
        for (_, _, w) in &taps {
            for k in 0..8 {
                totals[k] += w[k];
            }
        }
        Self {
            taps,
            reach: shape.reach(),
            totals,
        }
    }
}

impl Taps for Kernel {
    fn reach(&self) -> (isize, isize) {
        self.reach
    }

    fn totals(&self) -> Option<[f64; 8]> {
        Some(self.totals)
    }

    #[inline]
    fn for_each_tap(&self, mut f: impl FnMut(isize, isize, &[f64; 8])) {
        for (dx, dy, w) in &self.taps {
            f(*dx, *dy, w);
        }
    }
}

/// Number of edge directions (over half a turn) and anisotropy levels the
/// oriented kernels are precomputed for.
pub const DIRECTIONS: usize = 32;
pub const ANISOTROPY_LEVELS: usize = 8;

/// `atan2(s, c)` folded to [0, pi), as a fraction of pi in [0, 1); an
/// odd polynomial (error < 1e-5 rad, far below a bin), deterministic.
fn half_turn(c: f64, s: f64) -> f64 {
    let (c, s) = if s < 0.0 || (s == 0.0 && c < 0.0) {
        (-c, -s)
    } else {
        (c, s)
    };
    // angle in [0, pi]
    let (ac, as_) = (c.abs(), s.abs());
    let (num, den, swap) = if as_ > ac {
        (ac, as_, true)
    } else {
        (as_, ac, false)
    };
    if !(den > 0.0) {
        return 0.0;
    }
    let t = num / den; // [0, 1]
    let t2 = t * t;
    // atan(t) on [0, 1]
    let a = t
        * (0.999_866_0
            + t2 * (-0.330_299_5 + t2 * (0.180_141_0 + t2 * (-0.085_133_0 + t2 * 0.020_835_1))));
    let a = if swap {
        std::f64::consts::FRAC_PI_2 - a
    } else {
        a
    };
    let a = if c < 0.0 { std::f64::consts::PI - a } else { a };
    (a / std::f64::consts::PI).clamp(0.0, 1.0)
}

/// Unit vector of direction bin `k` (`k pi / DIRECTIONS`), by repeated exact
/// rotation from literal constants (no libm).
fn direction(k: usize) -> (f64, f64) {
    // cos and sin of pi / 32
    const C: f64 = 0.995_184_726_672_196_9;
    const S: f64 = 0.098_017_140_329_560_6;
    let (mut c, mut s) = (1.0f64, 0.0f64);
    for _ in 0..k {
        (c, s) = (c * C - s * S, c * S + s * C);
    }
    (c, s)
}

/// Elliptical kernels of one size for every direction and anisotropy bin,
/// built on first use (safe to share between render threads).
pub struct OrientedKernels {
    size: f64,
    ds: (f64, f64),
    bins: Vec<std::sync::OnceLock<Option<Kernel>>>,
}

impl OrientedKernels {
    pub fn new(size: f64, ds: (f64, f64)) -> Self {
        Self {
            size,
            ds,
            bins: (0..DIRECTIONS * ANISOTROPY_LEVELS)
                .map(|_| std::sync::OnceLock::new())
                .collect(),
        }
    }

    /// The binned orientation [`Self::get`]'s kernel is built from (for
    /// the GPU mode, which builds the same ellipse on the device).
    pub fn binned(&self, o: Orientation) -> Orientation {
        let d = ((half_turn(o.c, o.s) * DIRECTIONS as f64).round() as usize) % DIRECTIONS;
        let levels = (ANISOTROPY_LEVELS - 1) as f64;
        let l = (o.anisotropy.clamp(0.0, 1.0) * levels).round() as usize;
        let (c, s) = direction(d);
        Orientation {
            c,
            s,
            anisotropy: l as f64 / levels,
        }
    }

    /// The kernel for an orientation (`None`: the window reaches no
    /// neighbour).
    pub fn get(&self, o: Orientation) -> Option<&Kernel> {
        let d = ((half_turn(o.c, o.s) * DIRECTIONS as f64).round() as usize) % DIRECTIONS;
        let levels = (ANISOTROPY_LEVELS - 1) as f64;
        let l = (o.anisotropy.clamp(0.0, 1.0) * levels).round() as usize;
        self.bins[d * ANISOTROPY_LEVELS + l]
            .get_or_init(|| {
                let (c, s) = direction(d);
                let o = Orientation {
                    c,
                    s,
                    anisotropy: l as f64 / levels,
                };
                Shape::oriented(self.size, o, self.ds).map(|sh| Kernel::new(&sh))
            })
            .as_ref()
    }
}

/// Round kernels for sizes that change from pixel to pixel, built on first
/// use (safe to share between render threads). Radii are rounded to 1/16 px
/// up to 16 px and to 1/4 px beyond (far below what can be seen).
pub struct CircleKernels {
    ds: (f64, f64),
    bins: Vec<std::sync::OnceLock<Option<Kernel>>>,
}

impl CircleKernels {
    const FINE: f64 = 16.0;
    const FINE_UP_TO: f64 = 16.0;
    const COARSE: f64 = 4.0;

    /// For radii up to `max_size` full-resolution pixels.
    pub fn new(max_size: f64, ds: (f64, f64)) -> Self {
        let bins = Self::bin(max_size.max(0.0)) + 1;
        Self {
            ds,
            bins: (0..bins).map(|_| std::sync::OnceLock::new()).collect(),
        }
    }

    fn bin(r: f64) -> usize {
        if r <= Self::FINE_UP_TO {
            (r * Self::FINE).round() as usize
        } else {
            (Self::FINE_UP_TO * Self::FINE + (r - Self::FINE_UP_TO) * Self::COARSE).round() as usize
        }
    }

    fn radius(bin: usize) -> f64 {
        let fine = (Self::FINE_UP_TO * Self::FINE) as usize;
        if bin <= fine {
            bin as f64 / Self::FINE
        } else {
            Self::FINE_UP_TO + (bin - fine) as f64 / Self::COARSE
        }
    }

    /// The binned radius [`Self::get`]'s kernel is built from (for the
    /// GPU mode); `None` for no window.
    pub fn binned_radius(&self, size: f64) -> Option<f64> {
        (size > 0.0).then(|| Self::radius(Self::bin(size).min(self.bins.len() - 1)))
    }

    /// The kernel for radius `size` (`None`: it reaches no neighbour).
    pub fn get(&self, size: f64) -> Option<&Kernel> {
        if !(size > 0.0) {
            return None;
        }
        let b = Self::bin(size).min(self.bins.len() - 1);
        self.bins[b]
            .get_or_init(|| Shape::circle(Self::radius(b), self.ds).map(|sh| Kernel::new(&sh)))
            .as_ref()
    }
}

/// Sector Kuwahara of pixel `(x, y)` of a `width x height` image; `value(i)`
/// gives the channels of pixel `i` (row-major). `taps` visits the window (a
/// [`Shape`] or a [`Kernel`]); offsets outside the image are skipped.
/// `variance(means)` gives a sector's variance from its weighted channel means.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sector_kuwahara<const CH: usize>(
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    sharpness: u32,
    taps: &impl Taps,
    value: impl Fn(usize) -> [f64; CH],
    variance: impl Fn(&[f64; CH]) -> f64,
) -> [f64; CH] {
    // acc[c][k]: channel c of sector k (laid out so the sector loop
    // vectorizes; every accumulator still adds in tap order).
    let mut acc = [[0.0f64; 8]; CH];
    let mut wsum = [0.0f64; 8];
    let mut add = |weights: &[f64; 8], v: [f64; CH]| {
        for c in 0..CH {
            let vc = v[c];
            for k in 0..8 {
                acc[c][k] += weights[k] * vc;
            }
        }
    };
    let (xi, yi, w, h) = (x as isize, y as isize, width as isize, height as isize);
    let (rx, ry) = taps.reach();
    let centre = yi * w + xi;
    let inside = xi >= rx && yi >= ry && xi + rx < w && yi + ry < h;
    match (inside, taps.totals()) {
        // The whole window is inside the image and its weight sums are
        // known (the same sums, added in the same order).
        (true, Some(totals)) => {
            wsum = totals;
            taps.for_each_tap(|dx, dy, weights| {
                add(weights, value((centre + dy * w + dx) as usize));
            });
        }
        (true, None) => taps.for_each_tap(|dx, dy, weights| {
            for k in 0..8 {
                wsum[k] += weights[k];
            }
            add(weights, value((centre + dy * w + dx) as usize));
        }),
        (false, _) => taps.for_each_tap(|dx, dy, weights| {
            let (xx, yy) = (xi + dx, yi + dy);
            if xx < 0 || yy < 0 || xx >= w || yy >= h {
                return;
            }
            for k in 0..8 {
                wsum[k] += weights[k];
            }
            add(weights, value((yy * w + xx) as usize));
        }),
    }
    let mut means = [[0.0f64; CH]; 8];
    let mut vars = [0.0f64; 8];
    let mut n = 0;
    for k in 0..8 {
        if wsum[k] > 0.0 {
            means[n] = std::array::from_fn(|c| acc[c][k] / wsum[k]);
            vars[n] = variance(&means[n]).max(0.0);
            n += 1;
        }
    }
    if n == 0 {
        // Unreachable for a window that contains its centre; keep the pixel.
        return value(y * width + x);
    }
    blend(&means[..n], &vars[..n], sharpness)
}

/// Popup "Window" shared by the Kuwahara plug-ins. Values are 1-based;
/// append only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Window {
    /// Four square quadrants (classic Kuwahara, summed-area tables: the cost
    /// does not depend on the size).
    Square = 1,
    /// Eight sectors of a disc: round brush marks.
    Circle = 2,
    /// Eight sectors of an ellipse along the local edge: brush marks follow
    /// the image's structure.
    Anisotropic = 3,
}

impl Window {
    pub const LABELS: [&'static str; 3] = ["Square", "Circle", "Anisotropic"];
    pub const DEFAULT: Window = Window::Square;

    pub fn from_popup(value: i32) -> Self {
        match value {
            2 => Self::Circle,
            3 => Self::Anisotropic,
            _ => Self::Square,
        }
    }
}

/// Structure tensor smoothing radius in full-resolution pixels.
pub const TENSOR_RADIUS: f64 = 2.0;

/// Smoothing radius in rendered pixels for a downsampling factor (>= 1).
pub fn tensor_radius(ds: f64) -> usize {
    ((TENSOR_RADIUS * ds).round() as usize).max(1)
}

/// Input margin (rendered pixels, x and y) a window of `size` full-resolution
/// pixels needs (anisotropic windows also need the structure tensor's reach).
pub fn window_margin(window: Window, size: f64, ds: (f64, f64)) -> (i32, i32) {
    let m = |d: f64, f: f64| ((size * f * d).floor() as i32).saturating_add(1);
    match window {
        // interpolation reaches floor(size) + 1
        Window::Square | Window::Circle => (m(ds.0, 1.0), m(ds.1, 1.0)),
        Window::Anisotropic => {
            let t = 1 + 2 * tensor_radius(ds.0.max(ds.1)) as i32;
            (
                m(ds.0, MAX_ELONGATION).max(t),
                m(ds.1, MAX_ELONGATION).max(t),
            )
        }
    }
}

/// Local edge direction (unit vector along the edge, `(c, s)`) and
/// anisotropy in [0, 1] (0 = no preferred direction).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orientation {
    pub c: f64,
    pub s: f64,
    pub anisotropy: f64,
}

impl Orientation {
    pub const NONE: Orientation = Orientation {
        c: 1.0,
        s: 0.0,
        anisotropy: 0.0,
    };

    /// From the structure tensor `[[e, f], [f, g]]`.
    pub fn from_tensor(e: f64, f: f64, g: f64) -> Self {
        let d = ((e - g) * (e - g) + 4.0 * f * f).sqrt();
        let l1 = 0.5 * (e + g + d);
        let l2 = 0.5 * (e + g - d);
        let (tx, ty) = (l1 - e, -f);
        let len = (tx * tx + ty * ty).sqrt();
        let (c, s) = if len > 0.0 {
            (tx / len, ty / len)
        } else if e > g {
            (0.0, 1.0)
        } else {
            (1.0, 0.0)
        };
        let anisotropy = if l1 + l2 > 0.0 {
            ((l1 - l2) / (l1 + l2)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if !(c.is_finite() && s.is_finite() && anisotropy.is_finite()) {
            return Self::NONE;
        }
        Orientation { c, s, anisotropy }
    }
}

/// Orientation of every pixel of `region` (`(x, y, width, height)` in image
/// coordinates), row-major. `value(i)` gives the channels (e.g. premultiplied
/// R, G, B) of image pixel `i`; gradients are Sobel (edge pixels repeated),
/// the tensor is box-smoothed twice with `radius` (clipped to the image).
/// Needs `1 + 2 * radius` pixels of input around the region.
pub fn orientations<const CH: usize>(
    width: usize,
    height: usize,
    region: (usize, usize, usize, usize),
    radius: usize,
    workers: usize,
    value: impl Fn(usize) -> [f64; CH] + Sync,
) -> Vec<Orientation> {
    let (rx, ry, rw, rh) = region;
    if width == 0 || height == 0 || rw == 0 || rh == 0 {
        return vec![Orientation::NONE; rw * rh];
    }
    let (w, h) = (width as isize, height as isize);
    let at = |x: isize, y: isize| value((y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize);
    let tensor = |i: usize| -> [f64; 3] {
        let (x, y) = ((i % width) as isize, (i / width) as isize);
        let (mut e, mut f, mut g) = (0.0, 0.0, 0.0);
        let p = [
            at(x - 1, y - 1),
            at(x, y - 1),
            at(x + 1, y - 1),
            at(x - 1, y),
            at(x + 1, y),
            at(x - 1, y + 1),
            at(x, y + 1),
            at(x + 1, y + 1),
        ];
        for c in 0..CH {
            let gx = (p[2][c] + 2.0 * p[4][c] + p[7][c]) - (p[0][c] + 2.0 * p[3][c] + p[5][c]);
            let gy = (p[5][c] + 2.0 * p[6][c] + p[7][c]) - (p[0][c] + 2.0 * p[1][c] + p[2][c]);
            let (gx, gy) = (gx * 0.25, gy * 0.25);
            e += gx * gx;
            f += gx * gy;
            g += gy * gy;
        }
        [e, f, g]
    };
    let r = radius as isize;
    let first = Sat::<3>::build_with_workers(width, height, workers, tensor);
    let box_mean = |sat: &Sat<3>, x: isize, y: isize| {
        let (s, n) = sat.sum(x - r, y - r, x + r, y + r);
        s.map(|v| v / n)
    };
    let second = Sat::<3>::build_with_workers(width, height, workers, |i| {
        box_mean(&first, (i % width) as isize, (i / width) as isize)
    });
    let mut out = vec![Orientation::NONE; rw * rh];
    for_each_row_chunk(&mut out, rw, workers, |first_row, chunk| {
        for (j, row) in chunk.chunks_exact_mut(rw).enumerate() {
            let y = (ry + first_row + j) as isize;
            for (i, o) in row.iter_mut().enumerate() {
                let t = box_mean(&second, (rx + i) as isize, y);
                *o = Orientation::from_tensor(t[0], t[1], t[2]);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_the_falloff_and_vanish_at_the_rim() {
        for &(x, y) in &[(0.0, 0.0), (0.3, -0.2), (-0.7, 0.1), (0.0, 0.99)] {
            let w = sector_weights(x, y).unwrap();
            let r2: f64 = x * x + y * y;
            let sum: f64 = w.iter().sum();
            assert!((sum - (1.0 - r2) * (1.0 - r2)).abs() < 1e-12);
            assert!(w.iter().all(|v| *v >= 0.0));
        }
        let c = sector_weights(0.0, 0.0).unwrap();
        assert!(c.iter().all(|v| (v - 0.125).abs() < 1e-15));
        assert!(sector_weights(1.0, 0.0).is_none());
        assert!(sector_weights(0.8, 0.8).is_none());
        // Along +y only the +y sector and its two diagonal neighbours count.
        let w = sector_weights(0.0, 0.9).unwrap();
        assert!(w[0] > 0.0 && w[1] == 0.0 && w[2] == 0.0 && w[3] == 0.0);
    }

    #[test]
    fn shapes() {
        assert!(Shape::circle(0.9, (1.0, 1.0)).is_none());
        let s = Shape::circle(3.5, (1.0, 1.0)).unwrap();
        assert_eq!(s.reach(), (3, 3));
        assert_eq!(s.step, 1);
        // half resolution halves the reach
        assert_eq!(Shape::circle(6.0, (0.5, 0.5)).unwrap().reach(), (3, 3));
        // large windows are sampled coarsely
        let big = Shape::circle(100.0, (1.0, 1.0)).unwrap();
        assert_eq!(big.step, 7);
        let mut taps = 0;
        big.for_each_tap(|_, _, _| taps += 1);
        assert!(taps < 33 * 33);
        // an ellipse along x reaches further in x
        let e = Shape::ellipse(8.0, 2.0, 1.0, 0.0, (1.0, 1.0)).unwrap();
        assert_eq!(e.reach(), (8, 2));
        let k = Kernel::new(&e);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        e.for_each_tap(|x, y, w| a.push((x, y, *w)));
        k.for_each_tap(|x, y, w| b.push((x, y, *w)));
        assert_eq!(a, b);
    }

    #[test]
    fn flat_image_is_unchanged_and_edges_stay_hard() {
        let (w, h) = (24, 16);
        let values: Vec<[f64; 2]> = (0..w * h)
            .map(|i| if i % w < 12 { [0.2, 0.04] } else { [0.9, 0.81] })
            .collect();
        let var = |m: &[f64; 2]| m[1] - m[0] * m[0];
        let shape = Shape::circle(5.0, (1.0, 1.0)).unwrap();
        for &(x, expect) in &[(3, 0.2), (20, 0.9), (11, 0.2), (12, 0.9)] {
            let r = sector_kuwahara(w, h, x, 8, 16, &shape, |i| values[i], var);
            assert!((r[0] - expect).abs() < 0.02, "x={x}: {r:?}");
        }
        // sharpness 0 on the edge mixes both sides
        let m = sector_kuwahara(w, h, 12, 8, 0, &shape, |i| values[i], var);
        assert!(m[0] > 0.3 && m[0] < 0.85, "{m:?}");
    }

    #[test]
    fn direction_bins() {
        for k in 0..DIRECTIONS {
            let (c, s) = direction(k);
            assert!((c * c + s * s - 1.0).abs() < 1e-12);
            let f = half_turn(c, s);
            assert!((f * DIRECTIONS as f64 - k as f64).abs() < 1e-3, "{k} {f}");
            // opposite directions are the same axis
            assert!((half_turn(-c, -s) - f).abs() < 1e-12 || k == 0);
        }
        assert!((direction(16).0).abs() < 1e-12 && (direction(16).1 - 1.0).abs() < 1e-12);
        let ks = OrientedKernels::new(5.0, (1.0, 1.0));
        let o = |c: f64, s: f64, anisotropy| Orientation { c, s, anisotropy };
        // the isotropic level along x is the circle; other directions cover
        // the same disc with rotated sectors
        let circle = Kernel::new(&Shape::circle(5.0, (1.0, 1.0)).unwrap());
        assert_eq!(ks.get(o(1.0, 0.01, 0.01)).unwrap().taps, circle.taps);
        let at = |k: &Kernel| k.taps.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>();
        assert_eq!(at(ks.get(o(0.3, 0.95, 0.01)).unwrap()), at(&circle));
        // along x: reaches (r * 2, r / 2)
        assert_eq!(ks.get(o(1.0, 0.0, 1.0)).unwrap().reach(), (10, 2));
        assert_eq!(ks.get(o(-1.0, 0.0, 1.0)).unwrap().reach(), (10, 2));
        assert!(OrientedKernels::new(0.5, (1.0, 1.0))
            .get(o(1.0, 0.0, 0.0))
            .is_none());
    }

    #[test]
    fn circle_kernel_bins() {
        let ks = CircleKernels::new(200.0, (1.0, 1.0));
        for &(r, b) in &[
            (0.0, 0),
            (1.0, 16),
            (5.03, 80),
            (16.0, 256),
            (20.1, 272),
            (200.0, 992),
        ] {
            assert_eq!(CircleKernels::bin(r), b, "{r}");
        }
        assert_eq!(CircleKernels::radius(272), 20.0);
        let exact = Kernel::new(&Shape::circle(5.0, (1.0, 1.0)).unwrap());
        assert_eq!(ks.get(5.01).unwrap().taps, exact.taps);
        assert!(ks.get(0.5).is_none() && ks.get(f64::NAN).is_none());
        assert!(ks.get(999.0).is_some());
    }

    #[test]
    fn orientation_follows_edges() {
        // vertical edge: tangent along y, strongly anisotropic
        let o = Orientation::from_tensor(4.0, 0.0, 0.0);
        assert_eq!((o.c, o.s, o.anisotropy), (0.0, 1.0, 1.0));
        let o = Orientation::from_tensor(0.0, 0.0, 4.0);
        assert_eq!((o.c, o.s), (1.0, 0.0));
        assert_eq!(Orientation::from_tensor(0.0, 0.0, 0.0).anisotropy, 0.0);
        // diagonal gradient (1, 1): tangent along (1, -1) / sqrt 2
        let o = Orientation::from_tensor(1.0, 1.0, 1.0);
        assert!((o.c.abs() - SQRT_HALF).abs() < 1e-12 && (o.c + o.s).abs() < 1e-12);

        let (w, h) = (20, 12);
        let img = |i: usize| [if i % w < 10 { 0.0 } else { 1.0 }];
        let all = orientations(w, h, (0, 0, w, h), 2, 1, img);
        let o = all[6 * w + 10];
        assert!(o.s.abs() > 0.99 && o.anisotropy > 0.99, "{o:?}");
        // a region gives the same values as the full image
        let part = orientations(w, h, (8, 3, 5, 4), 2, 3, img);
        for j in 0..4 {
            for i in 0..5 {
                assert_eq!(part[j * 5 + i], all[(3 + j) * w + 8 + i]);
            }
        }
    }
}
