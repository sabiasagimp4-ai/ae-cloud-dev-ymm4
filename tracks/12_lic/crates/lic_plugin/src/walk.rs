//! The convolution of a row on AVX2, four streamlines per register and
//! sixteen at a time, with the bits of the pixel by pixel `Conv` in
//! `effect.rs`. Designed in blood/effects/12_lic/lic.blood.
//!
//! - `interior`: pixels further than the kernel from the edges. Their
//!   streamlines never leave the image and every step is `STEP` within a few
//!   ulp, so all of them take the same number of samples with the same
//!   weights ([`Weights`] proves that the ulps do not change them). Only the
//!   positions, the directions and the weighted texture are left to compute.
//! - `anywhere`: the general walk. Lanes that ended are frozen.

use super::{ConvCtx, Texture};
use ae_flow::x4::{turn, Grid, Pixels, Walk};
use ae_flow::{TangentField, STEP};
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
use std::arch::x86_64::*;

/// Registers of streamlines stepped alternately: the long divide and square
/// root chain of one is filled with the work of the others.
const GROUPS: usize = 4;
const PIXELS: usize = 4 * GROUPS;

/// The weights of all interior streamlines, in each of the two directions.
#[derive(Debug)]
pub(super) struct Weights {
    /// Samples per direction.
    samples: usize,
    /// Per channel: the weights of its samples.
    k: [Vec<f32>; 3],
    /// A bound of the (tiny) weight of the sample behind them, if only the
    /// ulps of the arc length decide whether it counts; else 0.
    bound: [f32; 3],
    /// Sums of the weights and of their squares over the whole streamline.
    wsum: [f32; 3],
    w2sum: [f32; 3],
    /// Interior pixels are at least this far from the edges.
    margin: usize,
}

impl Weights {
    /// `None` when the ulps could change a weight or a sum. All steps from
    /// the arc length to the weight are monotone, also as rounded, so the
    /// ends of the range of a sample's arc length bound its weight.
    pub(super) fn new(ctx: &ConvCtx, reach: f64) -> Option<Self> {
        let ulps = 1.0 / (1u64 << 48) as f64;
        let (short, long) = (STEP * (1.0 - ulps), STEP * (1.0 + ulps));
        let mut all = Self {
            samples: 0,
            k: Default::default(),
            bound: [0.0; 3],
            wsum: [1.0; 3],
            w2sum: [1.0; 3],
            margin: if reach > 0.0 {
                reach.ceil() as usize + 1
            } else {
                0
            },
        };
        let (mut lo, mut hi) = (short, long);
        while lo < reach {
            for c in 0..3 {
                let weight = |d: f64| {
                    let u = d * ctx.inv_lengths[c];
                    let q = 1.0 - u * u;
                    (q * q) as f32
                };
                if hi < ctx.lengths[c] {
                    let k = weight(lo);
                    if k != weight(hi) {
                        return None;
                    }
                    all.k[c].push(k);
                } else if lo < ctx.lengths[c] {
                    all.bound[c] = weight(lo).max(1e-28);
                    if 1.0 + all.bound[c] != 1.0 {
                        return None;
                    }
                }
            }
            all.samples += 1;
            lo += short;
            hi += long;
        }
        for c in 0..3 {
            for k in all.k[c].iter().chain(&all.k[c]) {
                all.wsum[c] += k;
                all.w2sum[c] += k * k;
            }
        }
        Some(all)
    }
}

/// What a row needs besides its input pixels.
pub(super) struct Row<'a> {
    pub ctx: &'a ConvCtx<'a>,
    /// `None` when no kernel reaches a neighbour.
    pub field: Option<&'a TangentField>,
    pub weights: Option<&'a Weights>,
    pub reach: f64,
    pub ds: (f64, f64),
    /// Lower bound of the arc length of a step (see `Tracer::new`).
    pub step_lo: f64,
    /// Row of the image.
    pub y: usize,
}

/// Four pixels' weighted sums: per channel the texture, its alpha, the
/// weights and their squares.
#[derive(Clone, Copy)]
struct Sums {
    acc: [__m128; 3],
    acc_a: [__m128; 3],
    wsum: [__m128; 3],
    w2sum: [__m128; 3],
}

/// Four streamlines that may end anywhere.
#[derive(Clone, Copy)]
struct Lanes {
    walk: Walk,
    /// Arc length so far.
    s: __m256d,
    /// All ones in the lanes still going.
    live: __m256d,
}

impl Row<'_> {
    /// The output of pixels `x0 ..` of the row; `input` are their inputs.
    pub(super) fn render(&self, x0: usize, input: &[[f32; 4]], out: &mut [[f32; 4]]) {
        let (w, h) = (self.ctx.w, self.ctx.h);
        assert_eq!(input.len(), out.len());
        assert!(x0 + out.len() <= w && self.y < h);
        let texels = (w + 2) * (h + 2);
        let image = self.ctx.texture == Texture::Image;
        assert_eq!(self.ctx.image.len(), if image { texels } else { 0 });
        assert_eq!(self.ctx.noise.len(), if image { 0 } else { texels });
        assert!(self.field.is_none_or(|f| (f.width(), f.height()) == (w, h)));
        assert!(self.field.is_some() || !(self.reach > 0.0));
        assert!(std::is_x86_feature_detected!("avx2"));
        // SAFETY: AVX2 was just checked, and so were the sizes of the tables
        // (the constructor of a field keeps its own).
        unsafe {
            if image {
                self.render_with::<true>(x0, input, out)
            } else {
                self.render_with::<false>(x0, input, out)
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn render_with<const IMAGE: bool>(
        &self,
        x0: usize,
        input: &[[f32; 4]],
        out: &mut [[f32; 4]],
    ) {
        let n = out.len();
        let mut x = 0;
        let mut texels = Vec::new();
        if let Some(weights) = self.weights {
            let m = weights.margin;
            let from = m.max(x0) - x0;
            let to = self.ctx.w.saturating_sub(m).min(x0 + n).saturating_sub(x0);
            if self.y >= m && self.y + m < self.ctx.h && to >= from + PIXELS {
                self.anywhere::<IMAGE>(x0, &input[..from], &mut out[..from]);
                if !IMAGE {
                    texels.resize(weights.samples, [0.0; PIXELS]);
                }
                x = from;
                while x < to {
                    // The last block may overlap the one before.
                    let at = x.min(to - PIXELS);
                    self.interior::<IMAGE>(
                        weights,
                        x0 + at,
                        input[at..at + PIXELS].try_into().unwrap(),
                        (&mut out[at..at + PIXELS]).try_into().unwrap(),
                        &mut texels,
                    );
                    x = at + PIXELS;
                }
            }
        }
        self.anywhere::<IMAGE>(x0 + x, &input[x..], &mut out[x..]);
    }

    /// Walks from the centres of pixels `x ..` along their tangents.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn start(&self, x: [usize; 4]) -> Walk {
        let w = self.ctx.w;
        let t = x.map(|x| self.field.map_or([1.0, 0.0], |f| f.get(self.y * w + x)));
        let x = x.map(|x| x as f64 + 0.5);
        Walk {
            x: _mm256_loadu_pd(x.as_ptr()),
            y: _mm256_set1_pd(self.y as f64 + 0.5),
            dx: _mm256_setr_pd(t[0][0], t[1][0], t[2][0], t[3][0]),
            dy: _mm256_setr_pd(t[0][1], t[1][1], t[2][1], t[3][1]),
        }
    }

    /// The sums of pixels `x`: their own texture with weight 1.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn centre<const IMAGE: bool>(&self, x: [usize; 4]) -> Sums {
        let row = (self.y + 1) * (self.ctx.w + 2) + 1;
        let one = _mm_set1_ps(1.0);
        let t = if IMAGE {
            transpose(x.map(|x| _mm_loadu_ps(self.ctx.image[row + x].as_ptr())))
        } else {
            let t = x.map(|x| self.ctx.noise[row + x]);
            let t = _mm_loadu_ps(t.as_ptr());
            [t, t, t, one]
        };
        Sums {
            acc: [t[0], t[1], t[2]],
            acc_a: [t[3]; 3],
            wsum: [one; 3],
            w2sum: [one; 3],
        }
    }

    /// Sixteen interior pixels, `x0 ..`.
    #[target_feature(enable = "avx2")]
    unsafe fn interior<const IMAGE: bool>(
        &self,
        weights: &Weights,
        x0: usize,
        input: &[[f32; 4]; PIXELS],
        out: &mut [[f32; 4]; PIXELS],
        texels: &mut [[f32; PIXELS]],
    ) {
        if input.iter().all(|p| !visible(p)) {
            for (o, p) in out.iter_mut().zip(input) {
                *o = [0.0, 0.0, 0.0, super::finite_or_zero(p[3])];
            }
            return;
        }
        let xs: [[usize; 4]; GROUPS] =
            std::array::from_fn(|g| std::array::from_fn(|k| x0 + 4 * g + k));
        let start = [0, 1, 2, 3].map(|g| self.start(xs[g]));
        let mut sums = [0, 1, 2, 3].map(|g| self.centre::<IMAGE>(xs[g]));
        // Whether the shared weights are certain to be exact.
        let mut exact = [true; GROUPS];
        if let Some(field) = self.field {
            let grid = Grid::new(field);
            let sign = _mm256_set1_pd(-0.0);
            for back in [false, true] {
                let mut walks = start;
                if back {
                    for w in &mut walks {
                        w.dx = _mm256_xor_pd(w.dx, sign);
                        w.dy = _mm256_xor_pd(w.dy, sign);
                    }
                }
                if IMAGE {
                    self.smear(weights, field, &grid, &mut walks, &mut sums, &mut exact);
                } else {
                    self.gather(field, &grid, &mut walks, &mut exact, texels);
                    average(weights, texels, &mut sums, &mut exact);
                }
            }
        }
        for g in 0..GROUPS {
            let pixels = input[4 * g..4 * g + 4].try_into().unwrap();
            let out = &mut out[4 * g..4 * g + 4];
            if exact[g] {
                let s = &mut sums[g];
                s.wsum = weights.wsum.map(|w| _mm_set1_ps(w));
                s.w2sum = weights.w2sum.map(|w| _mm_set1_ps(w));
                out.copy_from_slice(&self.finish::<IMAGE>(s, pixels));
            } else {
                self.anywhere::<IMAGE>(xs[g][0], pixels, out);
            }
        }
    }

    /// The noise under every sample of one direction.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather(
        &self,
        field: &TangentField,
        grid: &Grid,
        walks: &mut [Walk; GROUPS],
        exact: &mut [bool; GROUPS],
        texels: &mut [[f32; PIXELS]],
    ) {
        let noise = self.ctx.noise.as_ptr();
        let start = *walks;
        let last = texels.len().wrapping_sub(1);
        for (i, t) in texels.iter_mut().enumerate() {
            for g in 0..GROUPS {
                let w = &mut walks[g];
                advance(w);
                let cell = grid.cell(w.x, w.y);
                let near: Pixels<f32> = grid.nearest(&cell);
                for k in 0..4 {
                    t[4 * g + k] = *near.get(noise, k);
                }
                if i < last && !turn(field, w, &grid.first(&cell), &cell.weights()) {
                    // Back to the start: it must not leave the image.
                    exact[g] = false;
                    *w = start[g];
                }
            }
        }
    }

    /// Adds the image under every sample of one direction.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn smear(
        &self,
        weights: &Weights,
        field: &TangentField,
        grid: &Grid,
        walks: &mut [Walk; GROUPS],
        sums: &mut [Sums; GROUPS],
        exact: &mut [bool; GROUPS],
    ) {
        let start = *walks;
        for i in 0..weights.samples {
            for g in 0..GROUPS {
                let w = &mut walks[g];
                advance(w);
                let cell = grid.cell(w.x, w.y);
                let k = cell.weights();
                let t = self.texel(&grid.first(&cell), &k);
                let s = &mut sums[g];
                for c in 0..3 {
                    let add = |k: f32, to: __m128, t: __m128| {
                        _mm_add_ps(to, _mm_mul_ps(_mm_set1_ps(k), t))
                    };
                    if let Some(&k) = weights.k[c].get(i) {
                        s.acc[c] = add(k, s.acc[c], t[c]);
                        s.acc_a[c] = add(k, s.acc_a[c], t[3]);
                    } else if i == weights.k[c].len() && weights.bound[c] > 0.0 {
                        let k = weights.bound[c];
                        exact[g] &= same(s.acc[c], add(k, s.acc[c], t[c]))
                            && same(s.acc_a[c], add(k, s.acc_a[c], t[3]));
                    }
                }
                if i + 1 < weights.samples && !turn(field, w, &grid.first(&cell), &k) {
                    exact[g] = false;
                    *w = start[g];
                }
            }
        }
    }

    /// The bilinear samples of the image: four lanes of each channel.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn texel(&self, first: &Pixels<[f32; 4]>, k: &[__m256d; 4]) -> [__m128; 4] {
        let base = self.ctx.image.as_ptr();
        let stride = self.ctx.w + 2;
        // Two lanes per register.
        let pair = |a: usize, spread: __m256i| {
            let mut t = _mm256_setzero_ps();
            for (i, skip) in [0, 1, stride, stride + 1].into_iter().enumerate() {
                let p = |k: usize| _mm_loadu_ps(first.get(base, k).wrapping_add(skip).cast());
                let q = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(p(a)), p(a + 1));
                let k = _mm256_castps128_ps256(_mm256_cvtpd_ps(k[i]));
                t = _mm256_add_ps(t, _mm256_mul_ps(_mm256_permutevar8x32_ps(k, spread), q));
            }
            t
        };
        let a = pair(0, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));
        let b = pair(2, _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3));
        transpose([
            _mm256_castps256_ps128(a),
            _mm256_extractf128_ps::<1>(a),
            _mm256_castps256_ps128(b),
            _mm256_extractf128_ps::<1>(b),
        ])
    }

    /// Pixels `x0 ..`, wherever they are and however many.
    #[target_feature(enable = "avx2")]
    unsafe fn anywhere<const IMAGE: bool>(
        &self,
        x0: usize,
        input: &[[f32; 4]],
        out: &mut [[f32; 4]],
    ) {
        /// Four pixels under way.
        struct Group {
            first: usize,
            input: [[f32; 4]; 4],
            fwd: Lanes,
            /// The other direction, until it is taken.
            bwd: Option<Lanes>,
            sums: Sums,
        }
        let mut groups: [Option<Group>; GROUPS] = [const { None }; GROUPS];
        let mut next = 0;
        loop {
            let mut idle = true;
            for slot in &mut groups {
                if slot.is_none() && next < out.len() {
                    // Lanes behind the last pixel are dead from the start.
                    let mut four = [[0.0; 4]; 4];
                    let n = (out.len() - next).min(4);
                    four[..n].copy_from_slice(&input[next..next + n]);
                    let xs = std::array::from_fn(|k| x0 + next + k.min(n - 1));
                    let live = four.map(|p| if visible(&p) { -1i64 } else { 0 });
                    let fwd = Lanes {
                        walk: self.start(xs),
                        s: _mm256_setzero_pd(),
                        live: _mm256_loadu_pd(live.as_ptr().cast()),
                    };
                    let mut bwd = fwd;
                    let sign = _mm256_set1_pd(-0.0);
                    bwd.walk.dx = _mm256_xor_pd(bwd.walk.dx, sign);
                    bwd.walk.dy = _mm256_xor_pd(bwd.walk.dy, sign);
                    *slot = Some(Group {
                        first: next,
                        input: four,
                        fwd,
                        bwd: Some(bwd),
                        sums: self.centre::<IMAGE>(xs),
                    });
                    next += n;
                }
                let Some(g) = slot else { continue };
                idle = false;
                if self.step::<IMAGE>(&mut g.fwd, &mut g.sums) {
                    continue;
                }
                if let Some(bwd) = g.bwd.take() {
                    g.fwd = bwd;
                    continue;
                }
                let four = self.finish::<IMAGE>(&g.sums, &g.input);
                let n = (out.len() - g.first).min(4);
                out[g.first..g.first + n].copy_from_slice(&four[..n]);
                *slot = None;
            }
            if idle {
                return;
            }
        }
    }

    /// One step and sample of four streamlines (`Tracer::next_sample` and
    /// `Conv::add`); `false` when all have ended.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn step<const IMAGE: bool>(&self, l: &mut Lanes, sums: &mut Sums) -> bool {
        let Some(field) = self.field else {
            return false;
        };
        let (half, zero) = (_mm256_set1_pd(STEP), _mm256_setzero_pd());
        let reach = _mm256_set1_pd(self.reach);
        let (mut u, mut v) = (l.walk.dx, l.walk.dy);
        if self.ds != (1.0, 1.0) {
            u = _mm256_div_pd(u, _mm256_set1_pd(self.ds.0));
            v = _mm256_div_pd(v, _mm256_set1_pd(self.ds.1));
        }
        let len = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(u, u), _mm256_mul_pd(v, v)));
        let step = _mm256_mul_pd(half, len);
        let s = _mm256_add_pd(l.s, step);
        let mut to = l.walk;
        advance(&mut to);
        let all = |m: [__m256d; 6]| m.into_iter().fold(l.live, |a, m| _mm256_and_pd(a, m));
        let live = all([
            _mm256_cmp_pd::<_CMP_GT_OQ>(step, zero),
            _mm256_cmp_pd::<_CMP_LT_OQ>(s, reach),
            _mm256_cmp_pd::<_CMP_GE_OQ>(to.x, zero),
            _mm256_cmp_pd::<_CMP_GE_OQ>(to.y, zero),
            _mm256_cmp_pd::<_CMP_LT_OQ>(to.x, _mm256_set1_pd(self.ctx.w as f64)),
            _mm256_cmp_pd::<_CMP_LT_OQ>(to.y, _mm256_set1_pd(self.ctx.h as f64)),
        ]);
        if _mm256_movemask_pd(live) == 0 {
            return false;
        }
        // Dead lanes stay where they were, inside the image.
        l.walk.x = _mm256_blendv_pd(l.walk.x, to.x, live);
        l.walk.y = _mm256_blendv_pd(l.walk.y, to.y, live);
        l.s = s;
        let grid = Grid::new(field);
        let cell = grid.cell(l.walk.x, l.walk.y);
        let k = cell.weights();
        let t = if IMAGE {
            self.texel(&grid.first(&cell), &k)
        } else {
            let near = grid.nearest(&cell);
            let t: [f32; 4] = std::array::from_fn(|k| *near.get(self.ctx.noise.as_ptr(), k));
            [_mm_loadu_ps(t.as_ptr()); 4]
        };
        for c in 0..3 {
            let on = _mm256_cmp_pd::<_CMP_LT_OQ>(s, _mm256_set1_pd(self.ctx.lengths[c]));
            let on = _mm256_and_pd(on, live);
            let u = _mm256_mul_pd(s, _mm256_set1_pd(self.ctx.inv_lengths[c]));
            let q = _mm256_sub_pd(_mm256_set1_pd(1.0), _mm256_mul_pd(u, u));
            let k = _mm256_cvtpd_ps(_mm256_mul_pd(q, q));
            // The mask of four floats: the odd halves of the wide lanes.
            let on = _mm_shuffle_ps::<0b11_01_11_01>(
                _mm_castpd_ps(_mm256_castpd256_pd128(on)),
                _mm_castpd_ps(_mm256_extractf128_pd::<1>(on)),
            );
            let add = |to: &mut __m128, v: __m128| {
                *to = _mm_blendv_ps(*to, _mm_add_ps(*to, v), on);
            };
            add(&mut sums.acc[c], _mm_mul_ps(k, t[c]));
            if IMAGE {
                add(&mut sums.acc_a[c], _mm_mul_ps(k, t[3]));
            } else {
                add(&mut sums.wsum[c], k);
                add(&mut sums.w2sum[c], _mm_mul_ps(k, k));
            }
        }
        // When even the shortest next step ends the trace, its direction is
        // not needed.
        let more = _mm256_add_pd(s, _mm256_set1_pd(self.step_lo));
        l.live = _mm256_andnot_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(more, reach), live);
        if _mm256_movemask_pd(l.live) == 0 {
            return false;
        }
        turn(field, &mut l.walk, &grid.first(&cell), &k);
        true
    }

    /// `Conv::finish` of four pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish<const IMAGE: bool>(&self, s: &Sums, input: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let ctx = self.ctx;
        let one = _mm_set1_ps(1.0);
        let p = transpose([0, 1, 2, 3].map(|k| _mm_loadu_ps(input[k].as_ptr())));
        let p = [0, 1, 2, 3].map(|c| finite(p[c]));
        let eps = _mm_set1_ps(TRANSPARENT_EPSILON);
        let on = _mm_cmpgt_ps(p[3], eps);
        let mut o = [_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), p[3]];
        for c in 0..3 {
            let mut e = if !IMAGE {
                rescale(ctx, s.acc[c], s.wsum[c], s.w2sum[c])
            } else if ctx.lengths[c] == 0.0 {
                p[c]
            } else {
                _mm_and_ps(
                    _mm_div_ps(s.acc[c], s.acc_a[c]),
                    _mm_cmpgt_ps(s.acc_a[c], eps),
                )
            };
            if ctx.texture == Texture::NoiseOnImage {
                // `overlay`
                let two = _mm_set1_ps(2.0);
                let dark = _mm_mul_ps(_mm_mul_ps(two, p[c]), e);
                let light = _mm_mul_ps(_mm_mul_ps(two, _mm_sub_ps(one, p[c])), _mm_sub_ps(one, e));
                let is_dark = _mm_cmplt_ps(p[c], _mm_set1_ps(0.5));
                e = _mm_blendv_ps(_mm_sub_ps(one, light), dark, is_dark);
            }
            e = finite(e);
            if ctx.mix < 1.0 {
                let d = _mm_mul_ps(_mm_set1_ps(ctx.mix), _mm_sub_ps(e, p[c]));
                e = finite(_mm_add_ps(p[c], d));
            }
            o[c] = _mm_and_ps(e, on);
        }
        let o = transpose(o);
        let mut out = [[0.0; 4]; 4];
        for k in 0..4 {
            _mm_storeu_ps(out[k].as_mut_ptr(), o[k]);
        }
        out
    }
}

/// Whether the effect applies to an input pixel at all.
#[inline(always)]
fn visible(p: &[f32; 4]) -> bool {
    p[3].is_finite() && p[3] > TRANSPARENT_EPSILON
}

#[inline]
#[target_feature(enable = "avx2")]
fn advance(w: &mut Walk) {
    let half = _mm256_set1_pd(STEP);
    w.x = _mm256_add_pd(w.x, _mm256_mul_pd(half, w.dx));
    w.y = _mm256_add_pd(w.y, _mm256_mul_pd(half, w.dy));
}

/// Adds one direction's noise with the shared weights.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn average(
    weights: &Weights,
    texels: &[[f32; PIXELS]],
    sums: &mut [Sums; GROUPS],
    exact: &mut [bool; GROUPS],
) {
    for c in 0..3 {
        for h in 0..2 {
            let load = |t: &[f32; PIXELS]| _mm256_loadu_ps(t[8 * h..8 * h + 8].as_ptr());
            let mut acc = _mm256_set_m128(sums[2 * h + 1].acc[c], sums[2 * h].acc[c]);
            for (k, t) in weights.k[c].iter().zip(texels) {
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(*k), load(t)));
            }
            let (a, b) = (_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
            if weights.bound[c] > 0.0 {
                // The sample that may or may not count changes nothing,
                // except where nearly everything so far was 0.
                let t = load(&texels[weights.k[c].len()]);
                let with = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(weights.bound[c]), t));
                exact[2 * h] &= same(a, _mm256_castps256_ps128(with));
                exact[2 * h + 1] &= same(b, _mm256_extractf128_ps::<1>(with));
            }
            sums[2 * h].acc[c] = a;
            sums[2 * h + 1].acc[c] = b;
        }
    }
}

/// `rescale` of `effect.rs` for four pixels.
#[inline]
#[target_feature(enable = "avx2")]
fn rescale(ctx: &ConvCtx, acc: __m128, wsum: __m128, w2sum: __m128) -> __m128 {
    let (one, half) = (_mm256_set1_pd(1.0), _mm256_set1_pd(0.5));
    let wsum = _mm256_cvtps_pd(wsum);
    let n = _mm256_div_pd(_mm256_mul_pd(wsum, wsum), _mm256_cvtps_pd(w2sum));
    let n = _mm256_div_pd(n, _mm256_set1_pd((ctx.cell_max / STEP).max(1.0)));
    let root = _mm256_sqrt_pd(_mm256_max_pd(n, one));
    let lic = _mm256_sub_pd(_mm256_div_pd(_mm256_cvtps_pd(acc), wsum), half);
    let lic = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(ctx.contrast), lic), root);
    let v = _mm256_max_pd(_mm256_add_pd(half, lic), _mm256_setzero_pd());
    _mm256_cvtpd_ps(_mm256_min_pd(v, one))
}

/// `finite_or_zero`.
#[inline]
#[target_feature(enable = "avx2")]
fn finite(v: __m128) -> __m128 {
    let size = _mm_andnot_ps(_mm_set1_ps(-0.0), v);
    _mm_and_ps(v, _mm_cmple_ps(size, _mm_set1_ps(f32::MAX)))
}

/// Whether two registers hold the same bits.
#[inline]
#[target_feature(enable = "avx2")]
fn same(a: __m128, b: __m128) -> bool {
    let d = _mm_xor_si128(_mm_castps_si128(a), _mm_castps_si128(b));
    _mm_testz_si128(d, d) == 1
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose([mut a, mut b, mut c, mut d]: [__m128; 4]) -> [__m128; 4] {
    _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut c, &mut d);
    [a, b, c, d]
}
