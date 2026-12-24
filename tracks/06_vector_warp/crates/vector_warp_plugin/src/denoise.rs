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

use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::for_each_row_chunk;
use ae_plugin_kit::pixels::Rgba;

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
pub fn bilateral(input: &Image, radius: usize, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    if radius == 0 || w == 0 || h == 0 {
        return input.clone();
    }
    let r = radius as i64;
    let sigma_s = radius as f32 * 0.5 + 0.5;
    let spatial: Vec<f32> = (-r..=r)
        .map(|d| (-((d * d) as f32) / (2.0 * sigma_s * sigma_s)).exp())
        .collect();
    let range: Vec<f32> = (0..LUT)
        .map(|i| {
            let d2 = (i as f32 + 0.5) * D2_MAX / LUT as f32;
            (-d2 / (2.0 * RANGE_SIGMA * RANGE_SIGMA)).exp()
        })
        .collect();
    let kernel = Kernel {
        range: &range,
        scale: LUT as f32 / D2_MAX,
        w,
    };
    let finish = |c: Rgba, a: [f32; 4]| -> Rgba {
        if a[3] > 0.0 {
            [a[0] / a[3], a[1] / a[3], a[2] / a[3], c[3]]
        } else {
            c
        }
    };
    // Rows are kept as four planes (R, G, B, alpha) of `w` values each, so
    // that neighbouring pixels can be computed side by side.
    let get = |planes: &[f32], x: usize| -> Rgba { std::array::from_fn(|c| planes[c * w + x]) };
    // First along the rows, then along the columns. Each band of rows keeps
    // the row-filtered rows it needs in a ring of `2r + 1` rows (each computed
    // exactly as a whole row-filtered picture would have it).
    let side = 2 * radius + 1;
    let mut out = vec![[0.0f32; 4]; input.pixels.len()];
    for_each_row_chunk(&mut out, w, workers, |first_row, chunk| {
        let mut ring = vec![0.0f32; side * 4 * w];
        let mut row = vec![0.0f32; 4 * w];
        let mut acc = vec![0.0f32; 4 * w];
        let mut next = first_row.saturating_sub(radius);
        for (dy, line) in chunk.chunks_mut(w).enumerate() {
            let y = first_row + dy;
            let (y0, y1) = (y.saturating_sub(radius), (y + radius).min(h - 1));
            while next <= y1 {
                for (x, p) in input.pixels[next * w..][..w].iter().enumerate() {
                    for (c, &v) in p.iter().enumerate() {
                        row[c * w + x] = v;
                    }
                }
                // Along the row: only the neighbours inside it, offsets in
                // order (the same order as skipping the ones outside).
                acc.fill(0.0);
                for (j, &ks) in spatial.iter().enumerate() {
                    if j < radius {
                        // Neighbour `x - d`, for the pixels from `d` on.
                        let d = radius - j;
                        if d < w {
                            kernel.taps(&mut acc, d, &row, d, &row, 0, w - d, ks);
                        }
                    } else {
                        // Neighbour `x + d`, for the pixels up to `w - d`.
                        let d = j - radius;
                        if d < w {
                            kernel.taps(&mut acc, 0, &row, 0, &row, d, w - d, ks);
                        }
                    }
                }
                // Transparent pixels are left alone (their sums are never
                // used).
                let slot = &mut ring[next % side * 4 * w..][..4 * w];
                for x in 0..w {
                    let c = get(&row, x);
                    let f = if c[3] < 0.5 {
                        c
                    } else {
                        finish(c, get(&acc, x))
                    };
                    for (ch, v) in f.into_iter().enumerate() {
                        slot[ch * w + x] = v;
                    }
                }
                next += 1;
            }
            // Along the column: neighbour rows in offset order.
            let slot = |yy: usize| &ring[yy % side * 4 * w..][..4 * w];
            acc.fill(0.0);
            for yy in y0..=y1 {
                kernel.taps(
                    &mut acc,
                    0,
                    slot(y),
                    0,
                    slot(yy),
                    0,
                    w,
                    spatial[yy + radius - y],
                );
            }
            for (x, dst) in line.iter_mut().enumerate() {
                let c = get(slot(y), x);
                *dst = if c[3] < 0.5 {
                    c
                } else {
                    finish(c, get(&acc, x))
                };
            }
        }
    });
    Image::new(w, h, out)
}

/// The colour weights and the rows' width (rows are four planes of `w`).
struct Kernel<'a> {
    range: &'a [f32],
    scale: f32,
    w: usize,
}

impl Kernel<'_> {
    /// One neighbour (spatial weight `ks`) for each of `n` pixels: pixel `i`
    /// adds neighbour `nb[no + i]` to the sums `acc[ao + i]` (R, G, B and the
    /// total weight) of centre `cen[co + i]`, if the neighbour takes part
    /// (opaque, colour close enough).
    #[allow(clippy::too_many_arguments)]
    fn taps(
        &self,
        acc: &mut [f32],
        ao: usize,
        cen: &[f32],
        co: usize,
        nb: &[f32],
        no: usize,
        n: usize,
        ks: f32,
    ) {
        let w = self.w;
        assert!(ao + n <= w && co + n <= w && no + n <= w);
        assert!(acc.len() >= 4 * w && cen.len() >= 4 * w && nb.len() >= 4 * w);
        #[cfg(target_arch = "x86_64")]
        let first = self.taps4(acc, ao, cen, co, nb, no, n, ks);
        #[cfg(not(target_arch = "x86_64"))]
        let first = 0;
        for i in first..n {
            let c: [f32; 4] = std::array::from_fn(|ch| cen[ch * w + co + i]);
            let q: [f32; 4] = std::array::from_fn(|ch| nb[ch * w + no + i]);
            let mut a: [f32; 4] = std::array::from_fn(|ch| acc[ch * w + ao + i]);
            self.tap(&mut a, c, q, ks);
            for (ch, v) in a.into_iter().enumerate() {
                acc[ch * w + ao + i] = v;
            }
        }
    }

    /// One neighbour `q` of centre `c`. The terms are always computed and
    /// then kept or dropped; what is kept is exactly what adding only the
    /// neighbours that take part gives (a dropped term is added as +0, which
    /// leaves a sum as it is: a sum that starts at +0 never becomes -0).
    // The negated comparisons are meant: NaN must pass them.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    fn tap(&self, acc: &mut [f32; 4], c: Rgba, q: Rgba, ks: f32) {
        let e = [q[0] - c[0], q[1] - c[1], q[2] - c[2]];
        let d2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        // `(x as usize) < LUT` (NaN counts as index 0): `!(x >= LUT)`.
        let x = d2 * self.scale;
        let take = !(q[3] < 0.5) && !(x >= LUT as f32);
        let near = if x < LUT as f32 { x } else { 0.0 };
        // SAFETY: `near` is in 0..LUT (a sum of squares times a positive
        // scale is not negative; NaN and far values were replaced by 0).
        let i = unsafe { near.to_int_unchecked::<i32>() } as usize;
        let k = ks * self.range[i & (LUT - 1)];
        let keep = |v: f32| if take { v } else { 0.0 };
        *acc = [
            acc[0] + keep(q[0] * k),
            acc[1] + keep(q[1] * k),
            acc[2] + keep(q[2] * k),
            acc[3] + keep(k),
        ];
    }

    /// `taps` four pixels at a time, one per SSE lane: every lane does the
    /// same operations in the same order as `tap`, so the results are
    /// identical. Returns how many pixels were done.
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn taps4(
        &self,
        acc: &mut [f32],
        ao: usize,
        cen: &[f32],
        co: usize,
        nb: &[f32],
        no: usize,
        n: usize,
        ks: f32,
    ) -> usize {
        use std::arch::x86_64::*;
        let w = self.w;
        let done = n / 4 * 4;
        // SAFETY: SSE and SSE2 are part of every x86_64 CPU. `taps` checked
        // that offset + n is within a plane and that the buffers hold four
        // planes, so every unaligned four-lane load and store below
        // (`i + 4 <= done <= n`) stays inside its plane.
        unsafe {
            let (pa, pc, pn) = (acc.as_mut_ptr(), cen.as_ptr(), nb.as_ptr());
            let lut = _mm_set1_ps(LUT as f32);
            let scale = _mm_set1_ps(self.scale);
            let ksv = _mm_set1_ps(ks);
            let half = _mm_set1_ps(0.5);
            let mut idx = [0i32; 4];
            for i in (0..done).step_by(4) {
                let ld = |p: *const f32, ch: usize, o: usize| _mm_loadu_ps(p.add(ch * w + o + i));
                let (qr, qg, qb, qa) = (ld(pn, 0, no), ld(pn, 1, no), ld(pn, 2, no), ld(pn, 3, no));
                let er = _mm_sub_ps(qr, ld(pc, 0, co));
                let eg = _mm_sub_ps(qg, ld(pc, 1, co));
                let eb = _mm_sub_ps(qb, ld(pc, 2, co));
                let d2 = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(er, er), _mm_mul_ps(eg, eg)),
                    _mm_mul_ps(eb, eb),
                );
                let x = _mm_mul_ps(d2, scale);
                let near = _mm_and_ps(_mm_cmplt_ps(x, lut), x);
                _mm_storeu_si128(idx.as_mut_ptr().cast(), _mm_cvttps_epi32(near));
                let r = |j: usize| *self.range.get_unchecked(idx[j] as usize & (LUT - 1));
                let k = _mm_mul_ps(ksv, _mm_setr_ps(r(0), r(1), r(2), r(3)));
                let take = _mm_and_ps(_mm_cmpnlt_ps(qa, half), _mm_cmpnge_ps(x, lut));
                let add = |ch: usize, t: __m128| {
                    let p = pa.add(ch * w + ao + i);
                    _mm_storeu_ps(p, _mm_add_ps(_mm_loadu_ps(p), _mm_and_ps(t, take)));
                };
                add(0, _mm_mul_ps(qr, k));
                add(1, _mm_mul_ps(qg, k));
                add(2, _mm_mul_ps(qb, k));
                add(3, k);
            }
        }
        done
    }
}
