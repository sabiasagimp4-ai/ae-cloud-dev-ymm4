//! Pucker & Bloat of one closed path, like Illustrator's effect.
//!
//! `amount` is -1..1. Positive (bloat): the anchors move toward the centre of
//! the shape and the handles are pushed away from it, so straight edges bulge
//! and a square turns round. Negative (pucker): the anchors move away from the
//! centre and the handles toward it, so edges cave in and a square turns into
//! a star. Zero changes nothing. Anchors on the image border stay where they
//! are (and keep their handles), so the canvas edge stays covered.

use super::trace::{Anchor, Pt};

/// Anchor travel toward the centre at `amount = 1`, as a fraction of the
/// distance to the centre.
pub const ANCHOR_PULL: f64 = 0.30;
/// Handle push away from the centre at `amount = 1`, same unit.
pub const HANDLE_PUSH: f64 = 0.40;

/// Area centroid of the polygon through the anchors (their mean if the
/// polygon is degenerate).
pub fn centroid(path: &[Anchor]) -> Pt {
    let n = path.len();
    let mut a2: f64 = 0.0;
    let (mut cx, mut cy) = (0.0, 0.0);
    for i in 0..n {
        let (p, q) = (path[i].p, path[(i + 1) % n].p);
        let cr = p[0] * q[1] - q[0] * p[1];
        a2 += cr;
        cx += (p[0] + q[0]) * cr;
        cy += (p[1] + q[1]) * cr;
    }
    if a2.abs() > 1e-9 {
        [cx / (3.0 * a2), cy / (3.0 * a2)]
    } else if n > 0 {
        let s = path
            .iter()
            .fold([0.0, 0.0], |s, a| [s[0] + a.p[0], s[1] + a.p[1]]);
        [s[0] / n as f64, s[1] / n as f64]
    } else {
        [0.0, 0.0]
    }
}

pub fn pucker_bloat(path: &mut [Anchor], amount: f64, pinned: impl Fn(Pt) -> bool) {
    if amount == 0.0 || path.len() < 3 {
        return;
    }
    let c = centroid(path);
    for a in path.iter_mut() {
        if pinned(a.p) {
            continue;
        }
        let d = [a.p[0] - c[0], a.p[1] - c[1]];
        a.p = [
            a.p[0] - ANCHOR_PULL * amount * d[0],
            a.p[1] - ANCHOR_PULL * amount * d[1],
        ];
        let push = [HANDLE_PUSH * amount * d[0], HANDLE_PUSH * amount * d[1]];
        a.hin = [a.hin[0] + push[0], a.hin[1] + push[1]];
        a.hout = [a.hout[0] + push[0], a.hout[1] + push[1]];
    }
}

/// Scale a closed path uniformly about its own centroid: every anchor moves
/// to `c + scale * (p - c)`, and each handle (stored as an offset from its
/// anchor) is multiplied by `scale`. This is the simplified Pucker from
/// Issue #1 (posterize, trace, scale each region's polygon about its
/// centroid): 1.3 expands a region by 30% (the praised look), 0.7 shrinks
/// it. Unlike Pucker & Bloat the shape is not bent, only resized, so
/// neighbouring regions open gaps (filled by Gap Fill) or overlap (the
/// larger region draws over the smaller one, as in the rasterizer's stacking
/// order). `scale = 1` changes nothing. Anchors on the image border stay
/// where they are (and keep their handles), so the canvas edge stays covered.
pub fn centroid_scale(path: &mut [Anchor], scale: f64, pinned: impl Fn(Pt) -> bool) {
    if scale == 1.0 || path.len() < 3 {
        return;
    }
    let c = centroid(path);
    for a in path.iter_mut() {
        if pinned(a.p) {
            continue;
        }
        a.p = [
            c[0] + scale * (a.p[0] - c[0]),
            c[1] + scale * (a.p[1] - c[1]),
        ];
        a.hin = [scale * a.hin[0], scale * a.hin[1]];
        a.hout = [scale * a.hout[0], scale * a.hout[1]];
    }
}
