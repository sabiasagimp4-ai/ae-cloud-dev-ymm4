//! A plain straight-RGBA image for host-independent render code.

use crate::geometry::Region;
use crate::pixels::Rgba;

#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// Straight RGBA, row-major.
    pub pixels: Vec<Rgba>,
}

impl Image {
    pub fn new(width: usize, height: usize, pixels: Vec<Rgba>) -> Self {
        assert_eq!(pixels.len(), width * height, "pixel count mismatch");
        Self {
            width,
            height,
            pixels,
        }
    }

    pub fn transparent(width: usize, height: usize) -> Self {
        Self::new(width, height, vec![[0.0; 4]; width * height])
    }

    /// The pixel at `(x, y)`, or `None` outside the image.
    pub fn get(&self, x: usize, y: usize) -> Option<Rgba> {
        (x < self.width && y < self.height).then(|| self.pixels[y * self.width + x])
    }

    /// Copy into a `width x height` canvas aligned at the top-left corner;
    /// uncovered pixels are transparent. (AE's output world may differ in
    /// size from the input.)
    pub fn fit(&self, width: usize, height: usize) -> Image {
        if width == self.width && height == self.height {
            return self.clone();
        }
        let mut out = Image::transparent(width, height);
        let cols = width.min(self.width);
        for y in 0..height.min(self.height) {
            out.pixels[y * width..y * width + cols]
                .copy_from_slice(&self.pixels[y * self.width..y * self.width + cols]);
        }
        out
    }

    /// The pixels of `region` (clipped to the image) as a new image.
    pub fn crop(&self, region: Region) -> Image {
        let r = region.clipped(self.width, self.height);
        let mut pixels = Vec::with_capacity(r.width * r.height);
        for y in 0..r.height {
            let start = r.input_index(self.width, 0, y);
            pixels.extend_from_slice(&self.pixels[start..start + r.width]);
        }
        Image::new(r.width, r.height, pixels)
    }

    /// Every `n x n` block averaged (in premultiplied space; a partial block at
    /// the right or bottom edge averages what it has), like a host rendering
    /// at 1/n resolution.
    pub fn downsampled(&self, n: usize) -> Image {
        let n = n.max(1);
        if n == 1 {
            return self.clone();
        }
        let (w, h) = (self.width.div_ceil(n), self.height.div_ceil(n));
        let mut out = Vec::with_capacity(w * h);
        for by in 0..h {
            for bx in 0..w {
                let mut acc = [0.0f64; 4];
                let mut count = 0.0;
                for y in by * n..((by + 1) * n).min(self.height) {
                    for x in bx * n..((bx + 1) * n).min(self.width) {
                        let p = self.pixels[y * self.width + x].map(finite_or_zero);
                        let a = p[3] as f64;
                        for c in 0..3 {
                            acc[c] += p[c] as f64 * a;
                        }
                        acc[3] += a;
                        count += 1.0;
                    }
                }
                let a = acc[3] / count;
                out.push(if a > 0.0 {
                    [
                        (acc[0] / acc[3]) as f32,
                        (acc[1] / acc[3]) as f32,
                        (acc[2] / acc[3]) as f32,
                        a as f32,
                    ]
                } else {
                    [0.0; 4]
                });
            }
        }
        Image::new(w, h, out)
    }
}

/// `v`, or 0 for NaN and infinities.
pub fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// `v`, or `fallback` for NaN and infinities.
pub fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// `value` clamped to `min..=max`, or `fallback` when it is not finite.
pub fn sanitize(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_aligns_top_left_and_pads_transparent() {
        let img = Image::new(2, 1, vec![[1.0; 4], [0.5; 4]]);
        let fitted = img.fit(3, 2);
        assert_eq!(fitted.pixels[..3], [[1.0; 4], [0.5; 4], [0.0; 4]]);
        assert_eq!(fitted.pixels[3], [0.0; 4]);
        assert_eq!(img.fit(1, 1).pixels, vec![[1.0; 4]]);
        assert_eq!(img.get(1, 0), Some([0.5; 4]));
        assert_eq!(img.get(2, 0), None);
        assert_eq!(img.get(0, 1), None);
    }

    #[test]
    fn crop_and_downsample() {
        let img = Image::new(3, 2, (0..6).map(|i| [i as f32, 0.0, 0.0, 1.0]).collect());
        let c = img.crop(Region {
            x: 1,
            y: 0,
            width: 2,
            height: 2,
        });
        assert_eq!(c.width, 2);
        assert_eq!(
            c.pixels.iter().map(|p| p[0]).collect::<Vec<_>>(),
            [1.0, 2.0, 4.0, 5.0]
        );
        let d = img.downsampled(2);
        assert_eq!((d.width, d.height), (2, 1));
        assert_eq!(d.pixels[0][0], 2.0); // (0 + 1 + 3 + 4) / 4
        assert_eq!(d.pixels[1][0], 3.5); // (2 + 5) / 2
                                         // transparent pixels do not lend their colour
        let t = Image::new(2, 1, vec![[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]]);
        assert_eq!(t.downsampled(2).pixels[0], [1.0, 1.0, 1.0, 0.5]);
    }

    #[test]
    fn helpers() {
        assert_eq!(finite_or_zero(f32::NAN), 0.0);
        assert_eq!(finite_or_zero(-2.5), -2.5);
        assert_eq!(finite_or(f32::NAN, 7.0), 7.0);
        assert_eq!(finite_or(f32::NEG_INFINITY, 7.0), 7.0);
        assert_eq!(finite_or(-2.5, 7.0), -2.5);
        assert_eq!(sanitize(f32::INFINITY, 0.0, 1.0, 0.5), 0.5);
        assert_eq!(sanitize(7.0, 0.0, 1.0, 0.5), 1.0);
    }
}
