//! Render geometry that does not depend on the host: which part of the input
//! to compute, and the host's downsampling.

/// The output rectangle, in input pixel coordinates.
///
/// A neighbourhood filter is handed a larger input than the output it must
/// produce (the input carries a margin, so windows are not cut off at the edge
/// of a partial render); it computes only these pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl Region {
    /// The whole `width x height` input.
    pub fn full(width: usize, height: usize) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    /// This region clipped to a `width x height` input.
    pub fn clipped(self, width: usize, height: usize) -> Self {
        let x = self.x.min(width);
        let y = self.y.min(height);
        Self {
            x,
            y,
            width: self.width.min(width - x),
            height: self.height.min(height - y),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Input index of output pixel `(ox, oy)`.
    #[inline]
    pub fn input_index(&self, input_width: usize, ox: usize, oy: usize) -> usize {
        (self.y + oy) * input_width + self.x + ox
    }
}

/// A rectangle in layer coordinates (right / bottom exclusive), like AE's
/// `PF_LRect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Rect {
    pub fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.left >= self.right || self.top >= self.bottom
    }

    /// The overlap (an empty rectangle at the overlap's corner if none).
    pub fn intersect(self, other: Rect) -> Rect {
        let left = self.left.max(other.left);
        let top = self.top.max(other.top);
        Rect {
            left,
            top,
            right: self.right.min(other.right).max(left),
            bottom: self.bottom.min(other.bottom).max(top),
        }
    }

    /// Grown by `mx`, `my` on each side (negative margins count as 0).
    pub fn grown(self, mx: i32, my: i32) -> Rect {
        let (mx, my) = (mx.max(0), my.max(0));
        Rect {
            left: self.left.saturating_sub(mx),
            top: self.top.saturating_sub(my),
            right: self.right.saturating_add(mx),
            bottom: self.bottom.saturating_add(my),
        }
    }

    /// Grown by a different amount on every side (negative margins
    /// count as 0). `grown_edges(EdgeMargins::symmetric(mx, my))` is
    /// exactly `grown(mx, my)`.
    pub fn grown_edges(self, m: EdgeMargins) -> Rect {
        Rect {
            left: self.left.saturating_sub(m.left.max(0)),
            top: self.top.saturating_sub(m.top.max(0)),
            right: self.right.saturating_add(m.right.max(0)),
            bottom: self.bottom.saturating_add(m.bottom.max(0)),
        }
    }
}

/// Per-side checkout margins in rendered pixels, for effects whose
/// read reach differs on every side — an inverse-transformed request
/// rect (a repeater's copies read further left than right, say), as
/// opposed to the symmetric halo a neighbourhood filter needs.
/// [`Rect::grown`] is the symmetric special case; see
/// [`EdgeMargins::symmetric`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdgeMargins {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl EdgeMargins {
    /// The same growth on both sides of each axis — the margins
    /// [`Rect::grown`] takes.
    pub fn symmetric(mx: i32, my: i32) -> Self {
        Self {
            left: mx,
            top: my,
            right: mx,
            bottom: my,
        }
    }
}

/// Where the checked-out input and the output sit in layer coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderGeometry {
    /// The input (its buffer's top-left pixel is at `input.left, input.top`).
    pub input: Rect,
    /// The output (result rect).
    pub output: Rect,
}

impl RenderGeometry {
    /// The output inside an `in_w x in_h` input buffer, at most `out_w x out_h`.
    pub fn region(&self, in_w: usize, in_h: usize, out_w: usize, out_h: usize) -> Region {
        let x = (self.output.left as i64 - self.input.left as i64).max(0) as usize;
        let y = (self.output.top as i64 - self.input.top as i64).max(0) as usize;
        Region {
            x,
            y,
            width: out_w,
            height: out_h,
        }
        .clipped(in_w, in_h)
    }
}

/// Host downsampling: rendered pixels per full-resolution pixel on each axis
/// (1 = full resolution, 0.5 = half). Distances set in pixels are multiplied by
/// these, so an effect looks the same at every preview resolution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Downsample {
    pub x: f64,
    pub y: f64,
}

impl Default for Downsample {
    fn default() -> Self {
        Self { x: 1.0, y: 1.0 }
    }
}

impl Downsample {
    pub fn uniform(f: f64) -> Self {
        Self { x: f, y: f }.sanitized()
    }

    /// From AE's rational factors (`num / den` per axis).
    pub fn from_ratio(x_num: i32, x_den: u32, y_num: i32, y_den: u32) -> Self {
        let f = |n: i32, d: u32| if d == 0 { 1.0 } else { n as f64 / d as f64 };
        Self {
            x: f(x_num, x_den),
            y: f(y_num, y_den),
        }
        .sanitized()
    }

    /// Finite factors in [1/1024, 1] (1 for anything else).
    pub fn sanitized(self) -> Self {
        let f = |v: f64| {
            if v.is_finite() && v > 0.0 {
                v.clamp(1.0 / 1024.0, 1.0)
            } else {
                1.0
            }
        };
        Self {
            x: f(self.x),
            y: f(self.y),
        }
    }

    /// A full-resolution distance in rendered pixels, per axis.
    pub fn scale(&self, distance: f64) -> (f64, f64) {
        (distance * self.x, distance * self.y)
    }

    /// The larger of the two factors.
    pub fn max(&self) -> f64 {
        self.x.max(self.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_clipping_and_indexing() {
        let r = Region {
            x: 3,
            y: 2,
            width: 10,
            height: 10,
        };
        assert_eq!(
            r.clipped(8, 5),
            Region {
                x: 3,
                y: 2,
                width: 5,
                height: 3
            }
        );
        assert!(r.clipped(2, 2).is_empty());
        assert_eq!(r.input_index(20, 1, 1), 3 * 20 + 4);
    }

    #[test]
    fn output_inside_a_grown_input() {
        let wanted = Rect::new(20, 10, 120, 60);
        let layer = Rect::new(0, 0, 1920, 1080);
        let input = wanted.grown(8, 8).intersect(layer);
        let g = RenderGeometry {
            input,
            output: input.intersect(wanted),
        };
        assert_eq!(
            g.region(116, 66, 100, 50),
            Region {
                x: 8,
                y: 8,
                width: 100,
                height: 50
            }
        );
        // at the layer's corner the input cannot be grown
        let wanted = Rect::new(0, 0, 50, 50);
        let input = wanted.grown(8, 8).intersect(layer);
        assert_eq!(input, Rect::new(0, 0, 58, 58));
        let g = RenderGeometry {
            input,
            output: input.intersect(wanted),
        };
        assert_eq!(g.region(58, 58, 50, 50), Region::full(50, 50));
        assert!(Rect::new(0, 0, 10, 10)
            .intersect(Rect::new(20, 20, 30, 30))
            .is_empty());
        assert_eq!(Rect::new(0, 0, 1, 1).grown(3, -2), Rect::new(-3, 0, 4, 1));
    }

    #[test]
    fn edge_margins_grow_each_side_independently() {
        let r = Rect::new(10, 20, 110, 70);
        assert_eq!(
            r.grown_edges(EdgeMargins {
                left: 1,
                top: 2,
                right: 3,
                bottom: 4
            }),
            Rect::new(9, 18, 113, 74)
        );
        // Zero margins are the identity, and a negative side counts
        // as 0 rather than shrinking the rect.
        assert_eq!(r.grown_edges(EdgeMargins::default()), r);
        assert_eq!(
            r.grown_edges(EdgeMargins {
                left: -5,
                top: 0,
                right: 0,
                bottom: 0
            }),
            r
        );
        // The symmetric case is exactly `grown`, including its
        // negative-margin clamp — the pre-existing checkout paths
        // keep their arithmetic.
        for (mx, my) in [(5, 7), (0, 0), (-3, 2), (4000, 1)] {
            assert_eq!(
                r.grown_edges(EdgeMargins::symmetric(mx, my)),
                r.grown(mx, my)
            );
        }
    }

    #[test]
    fn downsample_ratios() {
        assert_eq!(
            Downsample::from_ratio(1, 2, 1, 4),
            Downsample { x: 0.5, y: 0.25 }
        );
        assert_eq!(Downsample::from_ratio(1, 0, -1, 2), Downsample::default());
        assert_eq!(Downsample::uniform(f64::NAN), Downsample::default());
        assert_eq!(Downsample::uniform(0.5).scale(6.0), (3.0, 3.0));
    }
}
