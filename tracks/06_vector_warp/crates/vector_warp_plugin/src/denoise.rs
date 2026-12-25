//! Edge-preserving smoothing (a bilateral filter) applied before the colours
//! are reduced, so grain and halftone texture inside a flat area average out
//! and no longer split it into speckles, while strong edges (lines, outlines)
//! stay where they are.
//!
//! Each pixel becomes the average of its neighbours within `radius`, weighted
//! by distance and by how close their colour is. Only opaque pixels (alpha at
//! least 0.5) take part; transparent ones are left alone. Every pixel is
//! computed on its own with a fixed order of operations, so the result does
//! not depend on the number of threads.

use super::kernels as k;

/// Colour distance (Euclidean, 0..1 per channel) at which a neighbour still
/// counts for about 60 %. Larger smooths stronger differences too.
const RANGE_SIGMA: f32 = 0.08;
/// Squared distances up to this are looked up; farther neighbours weigh 0.
const D2_MAX: f32 = 16.0 * RANGE_SIGMA * RANGE_SIGMA;
const LUT: usize = 512;

/// Separable approximation (Pham & van Vliet, 2005): a one-dimensional
/// bilateral filter along the rows, then along the columns. It costs
/// `2 * (2r + 1)` instead of `(2r + 1)^2` taps per pixel and, for the grain and
/// halftone this is meant for, gives practically the same result.
#[cfg(test)]
pub fn bilateral(
    input: &ae_plugin_kit::image::Image,
    radius: usize,
    workers: usize,
) -> ae_plugin_kit::image::Image {
    if radius == 0 || input.pixels.is_empty() {
        return input.clone();
    }
    super::prepare::prepare(input, radius, false, true, workers)
        .smoothed
        .expect("asked for")
}

pub struct Weights {
    radius: usize,
    /// By distance, 0..=radius.
    spatial: Vec<f32>,
    range: [f32; LUT],
}

impl Weights {
    pub fn new(radius: usize) -> Self {
        assert!((1..=k::PAD).contains(&radius));
        let sigma_s = radius as f32 * 0.5 + 0.5;
        Self {
            radius,
            spatial: (0..=radius as i64)
                .map(|d| (-((d * d) as f32) / (2.0 * sigma_s * sigma_s)).exp())
                .collect(),
            range: std::array::from_fn(|i| {
                let d2 = (i as f32 + 0.5) * D2_MAX / LUT as f32;
                (-d2 / (2.0 * RANGE_SIGMA * RANGE_SIGMA)).exp()
            }),
        }
    }

    /// The filter for the rows from `first` on of a picture of `h` rows of
    /// `w` pixels, in planes of `s` values.
    pub fn band(&self, first: usize, h: usize, s: usize, w: usize) -> Band<'_> {
        let r = self.radius;
        Band {
            of: self,
            first,
            h,
            s,
            w,
            along: vec![0.0; (r + 1) * s],
            rows: vec![0.0; (2 * r + 1) * 4 * s],
            general: vec![false; 2 * r + 1],
            across: vec![0.0; ((r + 1) * r + 1) * s],
            nat: Vec::with_capacity(2 * r + 1),
            wat: Vec::with_capacity(2 * r + 1),
        }
    }

    fn pairs(
        &self,
        a: &[f32],
        at: usize,
        b: &[f32],
        bt: usize,
        s: usize,
        d: usize,
        out: &mut [f32],
    ) {
        let scale = LUT as f32 / D2_MAX;
        k::pair_weights(a, at, b, bt, s, &self.range, scale, self.spatial[d], out);
    }
}

/// Rows go in filtered along the row ([`Band::push`], in order, starting
/// `radius` rows before the first one wanted) and come out filtered along the
/// columns too ([`Band::pull`]).
///
/// The weight between two pixels is the same from both sides, so it is
/// computed once per pair and used twice.
pub struct Band<'a> {
    of: &'a Weights,
    first: usize,
    h: usize,
    s: usize,
    w: usize,
    /// Row `d`: the weights of the pairs `d` apart along the row (row 0: the
    /// weight of the pixel itself).
    along: Vec<f32>,
    /// A ring of the last `2r + 1` rows, filtered along the row.
    rows: Vec<f32>,
    /// Whether the row needs the general filter (see `kernels::filter_row`).
    general: Vec<bool>,
    /// The weights between a row and the ones `1..=r` below it, a ring of
    /// `r + 1` rows; then a row with the weight of the pixel itself.
    across: Vec<f32>,
    nat: Vec<usize>,
    wat: Vec<usize>,
}

impl Band<'_> {
    pub fn push(&mut self, y: usize, planes: &[f32], flags: u32) {
        let (r, s, w) = (self.of.radius, self.s, self.w);
        if self.along[0] == 0.0 {
            // A pixel is at distance 0 from itself.
            let own = self.of.spatial[0] * self.of.range[0];
            self.along[..s].fill(own);
            self.across[(r + 1) * r * s..].fill(own);
        }
        (self.nat.clear(), self.wat.clear());
        for d in (1..=r).rev().filter(|&d| d < w) {
            let out = &mut self.along[d * s + k::PAD..][..w - d];
            self.of.pairs(planes, k::PAD, planes, k::PAD + d, s, d, out);
            self.nat.push(k::PAD - d);
            self.wat.push(d * s + k::PAD - d);
        }
        self.nat.push(k::PAD);
        self.wat.push(k::PAD);
        for d in (1..=r).filter(|&d| d < w) {
            self.nat.push(k::PAD + d);
            self.wat.push(d * s + k::PAD);
        }
        let slot = y % (2 * r + 1);
        self.general[slot] = flags != 0;
        let out = &mut self.rows[slot * 4 * s..][..4 * s];
        k::filter_row(
            planes,
            &self.nat,
            &self.along,
            &self.wat,
            k::PAD,
            s,
            w,
            flags != 0,
            out,
        );
    }

    /// Row `y` into `out`. The rows up to `y + r` must be in.
    pub fn pull(&mut self, y: usize, out: &mut [f32]) {
        let (r, s, w) = (self.of.radius, self.s, self.w);
        let at = |y: usize| y % (2 * r + 1) * 4 * s + k::PAD;
        // Weights between row `y` and row `y + d`.
        let pair = |y: usize, d: usize| (y % (r + 1) * r + d - 1) * s;
        (self.nat.clear(), self.wat.clear());
        let mut general = self.general[y % (2 * r + 1)];
        for d in (1..=r.min(y)).rev() {
            // Pairs with rows above the band were not needed yet.
            if y - d < self.first {
                let out = &mut self.across[pair(y - d, d)..][..w];
                let rows = &self.rows;
                self.of.pairs(rows, at(y - d), rows, at(y), s, d, out);
            }
            self.nat.push(at(y - d));
            self.wat.push(pair(y - d, d));
            general |= self.general[(y - d) % (2 * r + 1)];
        }
        self.nat.push(at(y));
        self.wat.push((r + 1) * r * s);
        for d in (1..=r).filter(|d| y + d < self.h) {
            let out = &mut self.across[pair(y, d)..][..w];
            let rows = &self.rows;
            self.of.pairs(rows, at(y), rows, at(y + d), s, d, out);
            self.nat.push(at(y + d));
            self.wat.push(pair(y, d));
            general |= self.general[(y + d) % (2 * r + 1)];
        }
        k::filter_row(
            &self.rows,
            &self.nat,
            &self.across,
            &self.wat,
            at(y),
            s,
            w,
            general,
            out,
        );
    }
}
