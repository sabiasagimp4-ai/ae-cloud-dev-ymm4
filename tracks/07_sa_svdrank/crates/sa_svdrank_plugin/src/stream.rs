//! The render of images large enough for the reduced decomposition
//! (`MAX_SIDE`), with the bits of `render_matrices` in `effect.rs` but without
//! its full-size matrices: one pass over the rows adds them up into the
//! reduced matrices, one more projects a few rows at a time and writes their
//! pixels.

use super::{
    luma_of, mix_straight, spectrum, target, Channels, Settings, Source, Target, View, MAX_SIDE,
};
use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
use ae_plugin_kit::image::{finite_or_zero, sanitize, Image};
use ae_plugin_kit::parallel::{for_each_row_range, new_rows};
use ae_svd::{gram, reduce_factor, Mat, Projector, ReducedBasis};
use std::sync::Mutex;

/// Rows of the output handed to a worker at a time.
const BLOCK: usize = 8 * Projector::ROWS;
/// Columns whose means are summed at a time.
const BAND: usize = 256;

/// The premultiplied channels of some rows, apart: R, G, B and alpha of the
/// first row, then the next row.
type Planes = Vec<f64>;

/// One matrix, decomposed.
struct Part {
    sigma: Vec<f64>,
    rank: usize,
    /// What its rows are projected onto; `None`: the matrix itself is shown.
    onto: Option<Projector>,
}

struct Stream<'a> {
    s: &'a Settings,
    layout: &'a [Vec<Source>],
    input: &'a Image,
    workers: usize,
    /// Per matrix: the means of its columns, zeros without Center.
    means: Vec<Vec<f64>>,
}

/// The whole effect, or `None` where the matrices are not decomposed reduced.
pub(super) fn render(
    s: &Settings,
    layout: &[Vec<Source>],
    input: &Image,
    workers: usize,
) -> Option<Image> {
    let (w, h) = (input.width, input.height);
    let cols = w * layout[0].len();
    if h <= cols {
        reduce_factor(h, cols, MAX_SIDE)?;
        let mut stream = Stream::new(s, layout, input, workers);
        let (parts, range) = stream.decompose();
        Some(match s.view {
            View::Spectrum => graph(s, input, &parts, workers),
            _ => stream.output(&parts, range),
        })
    } else {
        // A tall matrix is decomposed transposed: turn the image instead.
        // (Not with Center, whose columns stay the columns.)
        if s.center || layout.iter().any(|l| l.len() > 1) {
            return None;
        }
        reduce_factor(w, h, MAX_SIDE)?;
        let turned = transposed(input, workers);
        let mut stream = Stream::new(s, layout, &turned, workers);
        let (parts, range) = stream.decompose();
        Some(match s.view {
            View::Spectrum => graph(s, input, &parts, workers),
            _ => transposed(&stream.output(&parts, range), workers),
        })
    }
}

fn graph(s: &Settings, input: &Image, parts: &[Part], workers: usize) -> Image {
    let dec: Vec<_> = parts.iter().map(|p| (&p.sigma[..], p.rank)).collect();
    spectrum(input, &dec, s, workers)
}

fn transposed(input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    // SAFETY: every pixel is written.
    let pixels = unsafe {
        new_rows(w * h, h, 16, workers, |x0, rows| {
            for y0 in (0..h).step_by(16) {
                for (x, row) in rows.chunks_exact_mut(h).enumerate() {
                    for (y, o) in (y0..).zip(&mut row[y0..(y0 + 16).min(h)]) {
                        *o = input.pixels[y * w + x0 + x];
                    }
                }
            }
        })
    };
    Image::new(h, w, pixels)
}

/// Rows of several matrices that different threads fill.
struct Shared(Vec<*mut f64>);
// SAFETY: see the uses: no two threads get the same row or column.
unsafe impl Sync for Shared {}

impl Shared {
    fn new<'a>(all: impl Iterator<Item = &'a mut Vec<f64>>) -> Self {
        Self(all.map(|v| v.as_mut_ptr()).collect())
    }

    /// Values `at .. at + n` of matrix `m`.
    ///
    /// # Safety
    /// They must exist and belong to one caller at a time.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, m: usize, at: usize, n: usize) -> &mut [f64] {
        std::slice::from_raw_parts_mut(self.0[m].add(at), n)
    }
}

impl<'a> Stream<'a> {
    fn new(s: &'a Settings, layout: &'a [Vec<Source>], input: &'a Image, workers: usize) -> Self {
        let cols = layout[0].len() * input.width;
        let mut stream = Stream {
            s,
            layout,
            input,
            workers,
            means: vec![vec![0.0; cols]; layout.len()],
        };
        if s.center {
            stream.means = stream.column_means();
        }
        stream
    }

    fn cols(&self) -> usize {
        self.layout[0].len() * self.input.width
    }

    /// The blocks of all matrices: matrix, first column, source.
    fn blocks(&self) -> impl Iterator<Item = (usize, usize, Source)> + '_ {
        let w = self.input.width;
        self.layout.iter().enumerate().flat_map(move |(m, l)| {
            l.iter()
                .enumerate()
                .map(move |(b, source)| (m, b * w, *source))
        })
    }

    /// Center: each column's mean, summed over the rows in order.
    fn column_means(&self) -> Vec<Vec<f64>> {
        let (w, h) = (self.input.width, self.input.height);
        let mut means = vec![vec![0.0; self.cols()]; self.layout.len()];
        let shared = Shared::new(means.iter_mut());
        for_each_row_range(w.div_ceil(BAND), self.workers, |bands| {
            let mut planes = vec![0.0; 4 * BAND];
            for x0 in bands.map(|b| b * BAND) {
                let n = (w - x0).min(BAND);
                for y in 0..h {
                    let src = &self.input.pixels[y * w + x0..][..n];
                    let planes = &mut planes[..4 * n];
                    premultiply(src, planes, None);
                    for (m, c0, source) in self.blocks() {
                        // SAFETY: each band has its own columns.
                        let sums = unsafe { shared.slice(m, c0 + x0, n) };
                        each(sums, planes, source, |sum, v, _| sum + v, &[]);
                    }
                }
                let inv = 1.0 / h as f64;
                for (m, c0, _) in self.blocks() {
                    // SAFETY: as above.
                    let sums = unsafe { shared.slice(m, c0 + x0, n) };
                    sums.iter_mut().for_each(|v| *v *= inv);
                }
            }
        });
        means
    }

    /// Decomposes all matrices; also the straight range of the input
    /// (`input_range`) for View = Result.
    fn decompose(&mut self) -> (Vec<Part>, ([f64; 3], [f64; 3])) {
        let (reduced, range) = self.reduce();
        // The Gram matrices one after the other on all threads; the rest is
        // mostly serial, so the matrices go side by side.
        let grams: Vec<Mat> = reduced.iter().map(|d| gram(d, self.workers)).collect();
        let each = (self.workers / reduced.len()).max(1);
        let s = self.s;
        let part = move |d: Mat, g: Mat| {
            let cols = d.cols;
            let basis = ReducedBasis::with_gram(d, g, each);
            let (rank, t) = target(s, basis.len(), basis.sigma2());
            let onto = match t {
                Target::Range(r) => {
                    let (vs, k) = basis.right_vectors(r);
                    Some(Projector::new(vs, k, cols))
                }
                Target::Matrix => None,
            };
            Part {
                sigma: basis.sigma2().iter().map(|l| l.sqrt()).collect(),
                rank,
                onto,
            }
        };
        let both = reduced.into_iter().zip(grams);
        let parts = if self.layout.len() > 1 && self.workers > 1 {
            std::thread::scope(|sc| {
                let jobs: Vec<_> = both.map(|(d, g)| sc.spawn(move || part(d, g))).collect();
                ae_plugin_kit::scoped::join_all(jobs)
            })
        } else {
            both.map(|(d, g)| part(d, g)).collect()
        };
        (parts, range)
    }

    /// The reduced matrices (`ae_svd::box_reduce` of each one).
    fn reduce(&self) -> (Vec<Mat>, ([f64; 3], [f64; 3])) {
        let (w, h, cols) = (self.input.width, self.input.height, self.cols());
        let f = reduce_factor(h, cols, MAX_SIDE).expect("checked by the caller");
        let groups = h.div_ceil(f);
        let mut all = vec![Mat::zeros(groups, cols); self.layout.len()];
        let shared = Shared::new(all.iter_mut().map(|d| &mut d.data));
        let range = Mutex::new(([0.0f32; 4], [1.0f32; 4]));
        for_each_row_range(groups, self.workers, |rows| {
            let mut planes = vec![0.0; 4 * w];
            let (mut lo, mut hi) = ([0.0f32; 4], [1.0f32; 4]);
            for g in rows {
                let (y0, y1) = (g * f, ((g + 1) * f).min(h));
                for y in y0..y1 {
                    let src = &self.input.pixels[y * w..][..w];
                    premultiply(src, &mut planes, Some((&mut lo, &mut hi)));
                    for (m, c0, source) in self.blocks() {
                        // SAFETY: each group has its own row.
                        let sums = unsafe { shared.slice(m, g * cols + c0, w) };
                        if self.s.center {
                            let means = &self.means[m][c0..][..w];
                            each(sums, &planes, source, |sum, v, m| sum + (v - m), means);
                        } else {
                            each(sums, &planes, source, |sum, v, _| sum + v, &[]);
                        }
                    }
                }
                let k = 1.0 / ((y1 - y0) as f64).sqrt();
                for m in 0..self.layout.len() {
                    // SAFETY: as above.
                    let row = unsafe { shared.slice(m, g * cols, cols) };
                    row.iter_mut().for_each(|v| *v *= k);
                }
            }
            let mut all = range.lock().expect("no panic while held");
            for c in 0..4 {
                all.0[c] = all.0[c].min(lo[c]);
                all.1[c] = all.1[c].max(hi[c]);
            }
        });
        let (lo, hi) = range.into_inner().expect("no panic while held");
        let rgb = |v: [f32; 4]| [v[0] as f64, v[1] as f64, v[2] as f64];
        (all, (rgb(lo), rgb(hi)))
    }

    fn output(&self, parts: &[Part], range: ([f64; 3], [f64; 3])) -> Image {
        let (w, h, cols) = (self.input.width, self.input.height, self.cols());
        // SAFETY: every pixel is written.
        let out = unsafe {
            new_rows(w * h, w, BLOCK, self.workers, |y0, rows| {
                let mut planes: Planes = vec![0.0; 4 * w * Projector::ROWS];
                let size = cols * Projector::ROWS * parts.len();
                // The rows of every matrix, and their approximations.
                let mut own = vec![0.0; size];
                let mut approx = vec![0.0; size];
                let mut scratch = Vec::new();
                for (i, rows) in rows.chunks_mut(w * Projector::ROWS).enumerate() {
                    let y0 = y0 + i * Projector::ROWS;
                    let n = rows.len() / w;
                    let src = &self.input.pixels[y0 * w..][..rows.len()];
                    for (r, src) in src.chunks_exact(w).enumerate() {
                        let planes = &mut planes[4 * w * r..][..4 * w];
                        premultiply(src, planes, None);
                        for (m, c0, source) in self.blocks() {
                            let to = &mut own[(m * Projector::ROWS + r) * cols + c0..][..w];
                            if self.s.center {
                                let means = &self.means[m][c0..][..w];
                                each(to, planes, source, |_, v, m| v - m, means);
                            } else {
                                each(to, planes, source, |_, v, _| v, &[]);
                            }
                        }
                    }
                    for (m, part) in parts.iter().enumerate() {
                        let at = m * Projector::ROWS * cols..;
                        let (own, to) = (&own[at.clone()][..n * cols], &mut approx[at][..n * cols]);
                        match &part.onto {
                            Some(onto) => onto.project(own, to, &mut scratch),
                            None => to.copy_from_slice(own),
                        }
                    }
                    for (r, (src, out)) in src
                        .chunks_exact(w)
                        .zip(rows.chunks_exact_mut(w))
                        .enumerate()
                    {
                        // The columns of a block in row r.
                        let line = |(m, c0): (usize, usize)| {
                            let from = (m * Projector::ROWS + r) * cols + c0;
                            from..from + w
                        };
                        let shown = [0, 1, 2].map(|c| self.shown(c));
                        let means = |(m, c0): (usize, usize)| &self.means[m][c0..][..w];
                        let row = Row {
                            src,
                            premul: &planes[4 * w * r..][..4 * w],
                            own: shown.map(|at| &own[line(at)]),
                            approx: shown.map(|at| &approx[line(at)]),
                            alpha: self.alpha().map(|at| (&approx[line(at)], means(at))),
                            means: shown.map(means),
                        };
                        match self.s.view {
                            View::Result => {
                                let luma = self.s.channels == Channels::Luma;
                                row.result(luma, range, self.s.mix as f64, out);
                            }
                            _ => row.diagnostic(self.s.view, self.s.mix, out),
                        }
                    }
                }
            })
        };
        Image::new(w, h, out)
    }

    /// The matrix and first column that channel `c` is shown from.
    fn shown(&self, c: usize) -> (usize, usize) {
        match self.s.channels {
            Channels::Separate => (c, 0),
            Channels::Luma => (0, 0),
            Channels::SideBySide => (0, c * self.input.width),
        }
    }

    /// Where the alpha is, if it is decomposed.
    fn alpha(&self) -> Option<(usize, usize)> {
        self.blocks()
            .find(|(_, _, source)| *source == Source::Channel(3))
            .map(|(m, c0, _)| (m, c0))
    }
}

/// `to = f(to, value of the source, extra)` for a row; `planes` are its
/// premultiplied channels. (`extra` may be empty if `f` ignores it.)
#[inline(always)]
fn each(
    to: &mut [f64],
    planes: &[f64],
    source: Source,
    f: impl Fn(f64, f64, f64) -> f64,
    extra: &[f64],
) {
    let n = to.len();
    let plane = |c: usize| &planes[c * n..][..n];
    ae_plugin_kit::simd::with_avx2(|| match source {
        Source::Channel(c) if extra.is_empty() => {
            for (to, v) in to.iter_mut().zip(plane(c)) {
                *to = f(*to, *v, 0.0);
            }
        }
        Source::Channel(c) => {
            for ((to, v), e) in to.iter_mut().zip(plane(c)).zip(extra) {
                *to = f(*to, *v, *e);
            }
        }
        Source::Luma => {
            let (r, g, b) = (plane(0), plane(1), plane(2));
            for x in 0..n {
                let e = extra.get(x).copied().unwrap_or(0.0);
                to[x] = f(to[x], luma_of([r[x], g[x], b[x]]), e);
            }
        }
    });
}

/// `premul` of the four channels of a row, one plane after the other. Also
/// widens a range `lo ..= hi` to the finite values of the channels.
pub(super) fn premultiply(
    src: &[[f32; 4]],
    planes: &mut [f64],
    range: Option<(&mut [f32; 4], &mut [f32; 4])>,
) {
    let n = src.len();
    assert_eq!(planes.len(), 4 * n);
    let (mut l, mut h) = Default::default();
    let (lo, hi) = range.unwrap_or((&mut l, &mut h));
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut from = 0;
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just checked, the length above.
        from = unsafe { x86::premultiply(src, planes, lo, hi) };
    }
    let (rgb, a) = planes.split_at_mut(3 * n);
    for x in from..n {
        let p = src[x].map(finite_or_zero);
        a[x] = sanitize(p[3], 0.0, 1.0, 0.0) as f64;
        for c in 0..3 {
            rgb[c * n + x] = p[c] as f64 * a[x];
        }
        for c in 0..4 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
}

/// What the output pixels of a row are made of; the values of the matrices
/// without the means of their columns.
struct Row<'a> {
    src: &'a [[f32; 4]],
    premul: &'a [f64],
    /// What the matrices hold for R, G, B, and its approximation.
    own: [&'a [f64]; 3],
    approx: [&'a [f64]; 3],
    /// The approximation of a decomposed alpha, and its means.
    alpha: Option<(&'a [f64], &'a [f64])>,
    means: [&'a [f64]; 3],
}

impl Row<'_> {
    /// View = Result: the approximation (Luma: the difference it makes added
    /// to the colour), mixed premultiplied and divided once, within the
    /// input's straight `range` so that dividing by a small alpha cannot blow
    /// up the approximation error.
    fn result(&self, luma: bool, range: ([f64; 3], [f64; 3]), m: f64, out: &mut [[f32; 4]]) {
        let n = out.len();
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut from = 0;
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just checked.
            from = unsafe { self.result_x4(luma, range, m, out) };
        }
        let (lo, hi) = range;
        for x in from..n {
            let p: [f64; 4] = std::array::from_fn(|c| self.premul[c * n + x]);
            let a = self
                .alpha
                .map_or(p[3], |(k, mean)| (k[x] + mean[x]).clamp(0.0, 1.0));
            let a = p[3] + (a - p[3]) * m;
            out[x] = [0.0; 4];
            if a > TRANSPARENT_EPSILON as f64 {
                let inv = 1.0 / a;
                for c in 0..3 {
                    let mean = self.means[c][x];
                    let k = self.approx[c][x] + mean;
                    let k = if luma {
                        p[c] + (k - (self.own[c][x] + mean))
                    } else {
                        k
                    };
                    let v = p[c] + (k - p[c]) * m;
                    out[x][c] = (v * inv).clamp(lo[c], hi[c]) as f32;
                }
                out[x][3] = a as f32;
            }
        }
    }

    /// View = Residual or Component: an opaque diagnostic image, 0.5 + value
    /// (premultiplied units).
    fn diagnostic(&self, view: View, mix: f32, out: &mut [[f32; 4]]) {
        ae_plugin_kit::simd::with_avx2(|| {
            for c in 0..3 {
                let (own, approx, means) = (self.own[c], self.approx[c], self.means[c]);
                if view == View::Residual {
                    for (((o, own), k), m) in out.iter_mut().zip(own).zip(approx).zip(means) {
                        o[c] = (0.5 + ((own + m) - (k + m))) as f32;
                    }
                } else {
                    for (o, k) in out.iter_mut().zip(approx) {
                        o[c] = (0.5 + k) as f32;
                    }
                }
            }
        });
        for (o, src) in out.iter_mut().zip(self.src) {
            o[3] = 1.0;
            *o = mix_straight(*src, *o, mix);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Row;
    use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose([mut a, mut b, mut c, mut d]: [__m128; 4]) -> [__m128; 4] {
        _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut c, &mut d);
        [a, b, c, d]
    }

    /// The whole groups of four pixels of `super::premultiply`; returns their
    /// number.
    ///
    /// # Safety
    /// `planes` must have four values per pixel.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn premultiply(
        src: &[[f32; 4]],
        planes: &mut [f64],
        lo: &mut [f32; 4],
        hi: &mut [f32; 4],
    ) -> usize {
        let n = src.len();
        let whole = n / 4 * 4;
        let to = planes.as_mut_ptr();
        let max = _mm_set1_ps(f32::MAX);
        let (mut l, mut h) = (_mm_loadu_ps(lo.as_ptr()), _mm_loadu_ps(hi.as_ptr()));
        for x in (0..whole).step_by(4) {
            // Rows are read once and long; asking early saves the wait at
            // every page. Past the end it does nothing.
            _mm_prefetch::<_MM_HINT_T0>(src.as_ptr().wrapping_add(x + 64).cast());
            let p = [0, 1, 2, 3].map(|k| {
                let v = _mm_loadu_ps(src[x + k].as_ptr());
                // Infinities and NaN become 0.
                let size = _mm_andnot_ps(_mm_set1_ps(-0.0), v);
                _mm_and_ps(v, _mm_cmple_ps(size, max))
            });
            for v in p {
                (l, h) = (_mm_min_ps(v, l), _mm_max_ps(v, h));
            }
            let p = transpose(p);
            // The second operand wins ties, so -0 stays.
            let a = _mm_max_ps(_mm_setzero_ps(), p[3]);
            let a = _mm256_cvtps_pd(_mm_min_ps(_mm_set1_ps(1.0), a));
            for c in 0..3 {
                let v = _mm256_mul_pd(_mm256_cvtps_pd(p[c]), a);
                _mm256_storeu_pd(to.add(c * n + x), v);
            }
            _mm256_storeu_pd(to.add(3 * n + x), a);
        }
        _mm_storeu_ps(lo.as_mut_ptr(), l);
        _mm_storeu_ps(hi.as_mut_ptr(), h);
        whole
    }

    impl Row<'_> {
        /// The whole groups of four pixels of `result`; returns their number.
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn result_x4(
            &self,
            luma: bool,
            range: ([f64; 3], [f64; 3]),
            m: f64,
            out: &mut [[f32; 4]],
        ) -> usize {
            let n = out.len();
            assert!(self.premul.len() == 4 * n && self.alpha.is_none_or(|a| a.0.len() == n));
            assert!(self.alpha.is_none_or(|a| a.1.len() == n));
            for c in 0..3 {
                assert!(self.own[c].len() == n && self.approx[c].len() == n);
                assert!(self.means[c].len() == n);
            }
            let whole = n / 4 * 4;
            let m = _mm256_set1_pd(m);
            let (zero, one) = (_mm256_setzero_pd(), _mm256_set1_pd(1.0));
            let eps = _mm256_set1_pd(TRANSPARENT_EPSILON as f64);
            let lo = range.0.map(|v| _mm256_set1_pd(v));
            let hi = range.1.map(|v| _mm256_set1_pd(v));
            // The second operand wins ties and is kept if it is NaN.
            let clamp = |v, lo, hi| _mm256_min_pd(hi, _mm256_max_pd(lo, v));
            for x in (0..whole).step_by(4) {
                let at = |v: &[f64]| _mm256_loadu_pd(v.as_ptr().add(x));
                let p = |c: usize| _mm256_loadu_pd(self.premul.as_ptr().add(c * n + x));
                let mixed = |p, v| _mm256_add_pd(p, _mm256_mul_pd(_mm256_sub_pd(v, p), m));
                let p3 = p(3);
                let a = match self.alpha {
                    Some((k, mean)) => clamp(_mm256_add_pd(at(k), at(mean)), zero, one),
                    None => p3,
                };
                let a = mixed(p3, a);
                let on = _mm256_cmp_pd::<_CMP_GT_OQ>(a, eps);
                let inv = _mm256_div_pd(one, a);
                let mut o = [_mm_setzero_ps(); 4];
                for c in 0..3 {
                    let (p, mean) = (p(c), at(self.means[c]));
                    let mut k = _mm256_add_pd(at(self.approx[c]), mean);
                    if luma {
                        let own = _mm256_add_pd(at(self.own[c]), mean);
                        k = _mm256_add_pd(p, _mm256_sub_pd(k, own));
                    }
                    let v = clamp(_mm256_mul_pd(mixed(p, k), inv), lo[c], hi[c]);
                    o[c] = _mm256_cvtpd_ps(_mm256_and_pd(v, on));
                }
                o[3] = _mm256_cvtpd_ps(_mm256_and_pd(a, on));
                for (k, v) in transpose(o).into_iter().enumerate() {
                    _mm_storeu_ps(out.as_mut_ptr().add(x + k).cast(), v);
                }
            }
            whole
        }
    }
}
