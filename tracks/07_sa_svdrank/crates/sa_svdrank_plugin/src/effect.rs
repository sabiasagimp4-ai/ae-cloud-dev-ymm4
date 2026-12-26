//! Sa_svdrank: the image as a matrix (rows = scanlines), redrawn from its
//! top singular values only (truncated SVD, the best low-rank approximation
//! by Eckart–Young). With few singular values the picture becomes a sum of a
//! few "row pattern x column pattern" products: soft horizontal and vertical
//! bands. Host independent (straight, normalized RGBA).
//!
//! Matrices (Channels):
//! - RGB Separate: one matrix per premultiplied channel (H x W each).
//! - Luma Only: one matrix of the premultiplied BT.709 luma; the colour
//!   difference to the original is kept (out = in + (Y_k - Y)).
//! - RGB Side by Side: R | G | B next to each other (H x 3W), so the three
//!   channels share their row patterns.
//!
//! Center subtracts each column's mean before the decomposition and adds it
//! back after (PCA with the rows as samples).
//!
//! Alpha contract (docs/alpha-contract.md): colours are decomposed
//! premultiplied (a transparent pixel's hidden colour adds nothing) and
//! divided once at the end. Alpha = Keep: the input's alpha is kept (the
//! shape does not change). Alpha = Decompose: alpha is decomposed too (its
//! own matrix; a fourth block side by side) and clamped to 0..1.
//!
//! The SVD depends on the whole image, so `render_region` always gets the
//! whole layer and crops; partial renders are pixel-identical to a full one.
//! Rank is a count of singular values, independent of the resolution: a
//! box-downsampled image's top-k approximation is close to the downsampled
//! top-k approximation of the full image, so the look holds at 1/2 or 1/4.
//!
//! Only +, -, *, / and sqrt; bit-identical for every worker count (svd.rs).

// Channel loops index several arrays at once.
// `!(x > y)` is deliberate (NaN goes to the safe branch).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use ae_plugin_kit::alpha::TRANSPARENT_EPSILON;
pub use ae_plugin_kit::geometry::Region;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{for_each_row_chunk, new_rows};
use ae_svd::{workers_for, Mat, Svd};

#[path = "stream.rs"]
mod stream;

pub const MAX_RANK: i32 = 4096;
pub const DEFAULT_RANK: i32 = 20;
pub const DEFAULT_ENERGY: f32 = 90.0;
/// Shorter side above which the singular vectors are found on a
/// box-reduced copy (ae_svd::Svd::new_reduced); output stays full
/// resolution. 1080p -> 360 rows: about 10x less Gram work, 27x less
/// tridiagonalization.
pub const MAX_SIDE: usize = 360;

/// Popup values are 1-based. Append only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankMode {
    Count = 1,
    Energy = 2,
}

impl RankMode {
    pub const LABELS: [&'static str; 2] = ["Count", "Energy %"];
    pub const DEFAULT: RankMode = RankMode::Count;

    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::Energy,
            _ => Self::Count,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Channels {
    Separate = 1,
    Luma = 2,
    SideBySide = 3,
}

impl Channels {
    pub const LABELS: [&'static str; 3] = ["RGB Separate", "Luma Only", "RGB Side by Side"];
    pub const DEFAULT: Channels = Channels::Separate;

    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::Luma,
            3 => Self::SideBySide,
            _ => Self::Separate,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum View {
    Result = 1,
    Residual = 2,
    Component = 3,
    Spectrum = 4,
}

impl View {
    pub const LABELS: [&'static str; 4] = [
        "Result",
        "Residual (Original - Result)",
        "Component k Only",
        "Singular Values",
    ];
    pub const DEFAULT: View = View::Result;

    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::Residual,
            3 => Self::Component,
            4 => Self::Spectrum,
            _ => Self::Result,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AlphaMode {
    Keep = 1,
    Decompose = 2,
}

impl AlphaMode {
    pub const LABELS: [&'static str; 2] = ["Keep", "Decompose"];
    pub const DEFAULT: AlphaMode = AlphaMode::Keep;

    pub fn from_popup(v: i32) -> Self {
        match v {
            2 => Self::Decompose,
            _ => Self::Keep,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub rank_mode: RankMode,
    /// Count mode: number of singular values; Component view: which one
    /// (1-based).
    pub rank: i32,
    /// Energy mode: share of Σσ² to keep, percent.
    pub energy: f32,
    pub channels: Channels,
    pub center: bool,
    pub view: View,
    /// 0..1
    pub mix: f32,
    pub alpha: AlphaMode,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            rank_mode: RankMode::DEFAULT,
            rank: DEFAULT_RANK,
            energy: DEFAULT_ENERGY,
            channels: Channels::DEFAULT,
            center: false,
            view: View::DEFAULT,
            mix: 1.0,
            alpha: AlphaMode::DEFAULT,
        }
    }
}

impl Settings {
    pub(crate) fn sanitized(mut self) -> Self {
        self.rank = self.rank.clamp(1, MAX_RANK);
        self.energy = sanitize(self.energy, 0.0, 100.0, DEFAULT_ENERGY);
        self.mix = sanitize(self.mix, 0.0, 1.0, 1.0);
        self
    }
}

/// Number of components that hold `percent` of the energy Σσ².
pub fn rank_for_energy(sigma2: &[f64], percent: f64) -> usize {
    let total: f64 = sigma2.iter().sum();
    if !(total > 0.0) {
        return 0;
    }
    if percent >= 100.0 {
        return sigma2.iter().take_while(|&&s| s > 0.0).count();
    }
    let goal = total * percent / 100.0;
    let mut acc = 0.0;
    for (i, s) in sigma2.iter().enumerate() {
        if acc >= goal {
            return i;
        }
        acc += s;
    }
    sigma2.len()
}

/// One decomposed matrix and what came out of it.
struct Decomposed {
    /// The SVD of the (centered) matrix; it keeps the matrix.
    svd: Svd,
    /// Column means added back (zeros without Center).
    means: Vec<f64>,
    /// Centered approximation (Result / Residual) or the component
    /// (Component view); `None` = the matrix itself (rank >= its size).
    approx: Option<Mat>,
    sigma: Vec<f64>,
    rank: usize,
}

impl Decomposed {
    #[inline]
    fn original(&self, r: usize, c: usize) -> f64 {
        self.svd.at(r, c) + self.means[c]
    }

    /// Approximation (means added back) at (r, c).
    #[inline]
    fn approx(&self, r: usize, c: usize) -> f64 {
        match &self.approx {
            Some(m) => m.at(r, c) + self.means[c],
            None => self.original(r, c),
        }
    }

    /// Component view: the component alone (no mean).
    #[inline]
    fn component(&self, r: usize, c: usize) -> f64 {
        self.approx.as_ref().map_or(0.0, |m| m.at(r, c))
    }
}

/// Center: subtracts each column's mean (summed over the rows in
/// order) and returns the means; zeros without Center.
pub(crate) fn center_columns(a: &mut Mat, s: &Settings, workers: usize) -> Vec<f64> {
    let mut means = vec![0.0; a.cols];
    if s.center && a.rows > 0 {
        let (rows, cols) = (a.rows, a.cols);
        let data = &a.data;
        // Column bands in parallel; each column still sums its rows in
        // order, so the means are the serial ones.
        let band = cols.div_ceil(workers.max(1)).max(1);
        let inv = 1.0 / rows as f64;
        ae_plugin_kit::scoped::scope(|sc| {
            for (bi, chunk) in means.chunks_mut(band).enumerate() {
                sc.spawn(move || {
                    let c0 = bi * band;
                    for r in 0..rows {
                        axpy_f64(
                            chunk,
                            1.0,
                            &data[r * cols + c0..r * cols + c0 + chunk.len()],
                        );
                    }
                    chunk.iter_mut().for_each(|m| *m *= inv);
                });
            }
        });
        let m = &means;
        for_each_row_chunk(&mut a.data, cols, workers, |_, chunk| {
            for row in chunk.chunks_exact_mut(cols) {
                for (v, m) in row.iter_mut().zip(m) {
                    *v -= m;
                }
            }
        });
    }
    means
}

/// What the views reconstruct from a decomposition of `n` components.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Target {
    /// Σ over these components.
    Range(std::ops::Range<usize>),
    /// Nothing to reconstruct: the matrix itself (rank >= its size),
    /// or Spectrum (which reads only the singular values).
    Matrix,
}

/// The rank and the reconstruction target for `s`.
pub(crate) fn target(s: &Settings, n: usize, sigma2: &[f64]) -> (usize, Target) {
    let rank = match s.rank_mode {
        RankMode::Count => (s.rank.max(1) as usize).min(n),
        RankMode::Energy => rank_for_energy(sigma2, s.energy as f64),
    };
    let t = match s.view {
        View::Component => {
            let j = (s.rank.max(1) as usize - 1).min(n.saturating_sub(1));
            Target::Range(j..j + 1)
        }
        View::Spectrum => Target::Matrix,
        _ if rank >= n => Target::Matrix,
        _ => Target::Range(0..rank),
    };
    (rank, t)
}

fn decompose(mut a: Mat, s: &Settings, workers: usize) -> Decomposed {
    let means = center_columns(&mut a, s, workers);
    let svd = Svd::new_reduced(a, workers, MAX_SIDE);
    let (rank, t) = target(s, svd.len(), svd.sigma2());
    let approx = match t {
        Target::Range(r) => Some(svd.reconstruct(r)),
        Target::Matrix => None,
    };
    let sigma = svd.singular_values();
    Decomposed {
        svd,
        means,
        approx,
        sigma,
        rank,
    }
}

fn axpy_f64(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

pub(crate) const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// Renders the whole image (the SVD needs all of it).
pub fn render(settings: Settings, input: &Image) -> Image {
    render_with_workers(settings, input, workers_for(input.height, input.width))
}

/// `region` of the result; `input` must be the whole layer.
#[allow(dead_code)] // the plug-in renders through gpu::render_region
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

/// What one block of a matrix holds: premultiplied channel 0..=3
/// (3 = alpha) or the premultiplied luma.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Channel(usize),
    Luma,
}

/// The matrices to decompose (`s` sanitized), as the sources of their
/// blocks side by side: one per premultiplied channel (+ alpha), the
/// luma (+ alpha), or the channels side by side.
pub(crate) fn matrix_layout(s: &Settings) -> Vec<Vec<Source>> {
    let decompose_alpha = s.alpha == AlphaMode::Decompose;
    let mut mats = Vec::new();
    match s.channels {
        Channels::Separate => {
            for c in 0..3 {
                mats.push(vec![Source::Channel(c)]);
            }
        }
        Channels::Luma => mats.push(vec![Source::Luma]),
        Channels::SideBySide => {
            let blocks = if decompose_alpha { 4 } else { 3 };
            mats.push((0..blocks).map(Source::Channel).collect());
        }
    }
    if decompose_alpha && s.channels != Channels::SideBySide {
        mats.push(vec![Source::Channel(3)]);
    }
    mats
}

/// The matrix with blocks `layout` (H x W per block), built row-parallel.
pub(crate) fn build_matrix(layout: &[Source], input: &Image, workers: usize) -> Mat {
    let (w, h) = (input.width, input.height);
    let px = &input.pixels;
    let blocks = layout.len();
    let mut m = Mat::zeros(h, w * blocks);
    for_each_row_chunk(&mut m.data, w * blocks, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_exact_mut(w * blocks).enumerate() {
            let src = &px[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (b, source) in layout.iter().enumerate() {
                let out = &mut row[b * w..(b + 1) * w];
                match *source {
                    Source::Channel(c) => {
                        for (o, p) in out.iter_mut().zip(src) {
                            *o = premul(p, c);
                        }
                    }
                    Source::Luma => {
                        for (o, p) in out.iter_mut().zip(src) {
                            *o = luma(p);
                        }
                    }
                }
            }
        }
    });
    m
}

/// Matrix entry of `source` for pixel `p` (what [`build_matrix`] stores).
#[inline]
pub(crate) fn source_value(p: &[f32; 4], source: Source) -> f64 {
    match source {
        Source::Channel(c) => premul(p, c),
        Source::Luma => luma(p),
    }
}

/// Premultiplied, finite value of channel `c` (3 = alpha) of a pixel.
#[inline]
fn premul(p: &[f32; 4], c: usize) -> f64 {
    let a = sanitize(p[3], 0.0, 1.0, 0.0) as f64;
    if c == 3 {
        a
    } else {
        finite_or_zero(p[c]) as f64 * a
    }
}

#[inline]
fn luma(p: &[f32; 4]) -> f64 {
    luma_of([premul(p, 0), premul(p, 1), premul(p, 2)])
}

/// The luma of premultiplied R, G, B.
#[inline(always)]
fn luma_of(p: [f64; 3]) -> f64 {
    LUMA[0] * p[0] + LUMA[1] * p[1] + LUMA[2] * p[2]
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    let layout = matrix_layout(&s);
    if let Some(out) = stream::render(&s, &layout, input, workers) {
        return out;
    }
    render_matrices(&s, &layout, input, workers)
}

/// The render for any size: every matrix is built, decomposed and
/// approximated as a whole.
fn render_matrices(s: &Settings, layout: &[Vec<Source>], input: &Image, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    let decompose_alpha = s.alpha == AlphaMode::Decompose;
    let px = &input.pixels;
    // The matrices are independent: build and decompose them
    // concurrently (much of an SVD is serial or barrier-bound, so one
    // matrix cannot fill the workers), splitting the workers between
    // them. Building and ae_svd are bit-identical for every worker
    // count, so the result does not depend on this.
    let dec: Vec<Decomposed> = if layout.len() > 1 && workers > 1 {
        let each = workers.div_ceil(layout.len());
        std::thread::scope(|sc| {
            let jobs: Vec<_> = layout
                .iter()
                .map(|l| sc.spawn(move || decompose(build_matrix(l, input, each), s, each)))
                .collect();
            ae_plugin_kit::scoped::join_all(jobs)
        })
    } else {
        layout
            .iter()
            .map(|l| decompose(build_matrix(l, input, workers), s, workers))
            .collect()
    };
    if s.view == View::Spectrum {
        let dec: Vec<_> = dec.iter().map(|d| (&d.sigma[..], d.rank)).collect();
        return spectrum(input, &dec, s, workers);
    }
    // Value of the decomposition `kind` at pixel (x, y): premultiplied
    // [R, G, B] and alpha (None when alpha is not decomposed).
    #[derive(Clone, Copy)]
    enum Kind {
        Original,
        Approx,
        Component,
    }
    let value = |kind: Kind, x: usize, y: usize| -> ([f64; 3], Option<f64>) {
        let get = |d: &Decomposed, c: usize| match kind {
            Kind::Original => d.original(y, c),
            Kind::Approx => d.approx(y, c),
            Kind::Component => d.component(y, c),
        };
        match s.channels {
            Channels::Separate => (
                [get(&dec[0], x), get(&dec[1], x), get(&dec[2], x)],
                decompose_alpha.then(|| get(&dec[3], x)),
            ),
            Channels::Luma => (
                [get(&dec[0], x); 3],
                decompose_alpha.then(|| get(&dec[1], x)),
            ),
            Channels::SideBySide => (
                [
                    get(&dec[0], x),
                    get(&dec[0], w + x),
                    get(&dec[0], 2 * w + x),
                ],
                decompose_alpha.then(|| get(&dec[0], 3 * w + x)),
            ),
        }
    };

    // Result: clamp to the input's straight range per channel, so dividing
    // by a small alpha cannot blow up the approximation error.
    let (lo, hi) = if s.view == View::Result {
        input_range(px, w, workers)
    } else {
        ([0.0; 3], [1.0; 3])
    };
    let mut out = vec![[0.0f32; 4]; w * h];
    for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
        for (dy, row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            for (x, o) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let src = &px[i];
                *o = match s.view {
                    View::Result => {
                        let (rgb_k, a_k) = value(Kind::Approx, x, y);
                        let p = [0, 1, 2, 3].map(|c| premul(src, c));
                        let mut prem = if s.channels == Channels::Luma {
                            let y0 = value(Kind::Original, x, y).0[0];
                            [0, 1, 2].map(|c| p[c] + (rgb_k[c] - y0))
                        } else {
                            rgb_k
                        };
                        let a = a_k.map_or(p[3], |a| a.clamp(0.0, 1.0));
                        // Mix in premultiplied space.
                        let m = s.mix as f64;
                        for c in 0..3 {
                            prem[c] = p[c] + (prem[c] - p[c]) * m;
                        }
                        let a = p[3] + (a - p[3]) * m;
                        if a > TRANSPARENT_EPSILON as f64 {
                            let inv = 1.0 / a;
                            [
                                (prem[0] * inv).clamp(lo[0], hi[0]) as f32,
                                (prem[1] * inv).clamp(lo[1], hi[1]) as f32,
                                (prem[2] * inv).clamp(lo[2], hi[2]) as f32,
                                a as f32,
                            ]
                        } else {
                            [0.0; 4]
                        }
                    }
                    View::Residual | View::Component => {
                        // Opaque diagnostic image: 0.5 + value (premultiplied units).
                        let rgb = if s.view == View::Residual {
                            let o = value(Kind::Original, x, y).0;
                            let k = value(Kind::Approx, x, y).0;
                            [0, 1, 2].map(|c| o[c] - k[c])
                        } else {
                            value(Kind::Component, x, y).0
                        };
                        mix_straight(
                            *src,
                            [
                                (0.5 + rgb[0]) as f32,
                                (0.5 + rgb[1]) as f32,
                                (0.5 + rgb[2]) as f32,
                                1.0,
                            ],
                            s.mix,
                        )
                    }
                    View::Spectrum => unreachable!("drawn above"),
                };
            }
        }
    });
    Image::new(w, h, out)
}

/// Per-channel straight range of the input, widened to include 0..1
/// (row bands in parallel; min / max are exact, so any split gives the
/// serial result).
pub(crate) fn input_range(px: &[[f32; 4]], w: usize, workers: usize) -> ([f64; 3], [f64; 3]) {
    let rows = px.len() / w.max(1);
    let mut parts = vec![([0.0f64; 3], [1.0f64; 3]); workers.clamp(1, rows.max(1))];
    let n = parts.len();
    let per = rows.div_ceil(n).max(1);
    for_each_row_chunk(&mut parts, 1, n, |i, part| {
        let (lo, hi) = &mut part[0];
        let end = ((i + 1) * per * w).min(px.len());
        for p in &px[(i * per * w).min(end)..end] {
            for c in 0..3 {
                let v = finite_or_zero(p[c]) as f64;
                lo[c] = lo[c].min(v);
                hi[c] = hi[c].max(v);
            }
        }
    });
    let (mut lo, mut hi) = ([0.0f64; 3], [1.0f64; 3]);
    for (l, h) in &parts {
        for c in 0..3 {
            lo[c] = lo[c].min(l[c]);
            hi[c] = hi[c].max(h[c]);
        }
    }
    (lo, hi)
}

/// Premultiplied mix of two straight pixels.
pub(crate) fn mix_straight(a: [f32; 4], b: [f32; 4], m: f32) -> [f32; 4] {
    if m >= 1.0 {
        return b;
    }
    let aa = sanitize(a[3], 0.0, 1.0, 0.0);
    let alpha = aa + (b[3] - aa) * m;
    if alpha <= TRANSPARENT_EPSILON {
        return [0.0; 4];
    }
    let mut o = [0.0f32; 4];
    for c in 0..3 {
        let pa = finite_or_zero(a[c]) * aa;
        let pb = b[c] * b[3];
        o[c] = (pa + (pb - pa) * m) / alpha;
    }
    o[3] = alpha;
    o
}

/// The singular values as a graph over the darkened image (opaque), mixed
/// with the input: one curve per matrix, height √(σ_i / σ_1), a vertical line
/// at the rank. `dec`: the singular values and the rank of each matrix.
fn spectrum(input: &Image, dec: &[(&[f64], usize)], s: &Settings, workers: usize) -> Image {
    let (w, h) = (input.width, input.height);
    let colors: &[[f32; 3]] = match s.channels {
        Channels::Separate => &[
            [1.0, 0.25, 0.25],
            [0.25, 1.0, 0.25],
            [0.35, 0.5, 1.0],
            [0.7, 0.7, 0.7],
        ],
        _ => &[[1.0, 1.0, 1.0], [0.7, 0.7, 0.7]],
    };
    let x0 = w / 20;
    let x1 = w - w / 20;
    let y_top = h / 12;
    let y_bot = h - h / 12;
    let shown = x1 > x0 && y_bot > y_top;
    let ph = y_bot.saturating_sub(y_top) as f64;
    let thick = (h / 270).max(1);

    /// One matrix: per column the rows under the curve and the ones of the
    /// curve, and the columns of the rank line.
    struct Curve {
        color: [f32; 3],
        columns: Vec<[std::ops::Range<usize>; 2]>,
        line: std::ops::Range<usize>,
    }
    let mut curves = Vec::new();
    for (di, &(sigma, rank)) in dec.iter().enumerate().filter(|_| shown) {
        let n = sigma.len();
        let s0 = sigma.first().copied().unwrap_or(0.0);
        if n == 0 || !(s0 > 0.0) {
            continue;
        }
        let pw = x1 - x0;
        let mut prev_y = None::<usize>;
        let columns = (x0..x1).map(|x| {
            let i = (x - x0) * n / pw;
            let height = ((sigma[i.min(n - 1)] / s0).max(0.0)).sqrt() * ph;
            let y = y_bot - (height as usize).min(y_bot - y_top);
            // Connected vertically to the previous column.
            let p = prev_y.replace(y).unwrap_or(y);
            let (a, b) = (p.min(y), p.max(y));
            let curve = a.saturating_sub(thick / 2)..(b + thick - thick / 2).min(h);
            [y..y_bot, curve]
        });
        let columns = columns.collect();
        let k = match s.view {
            View::Component => (s.rank.max(1) as usize - 1).min(n - 1),
            _ => rank.min(n),
        };
        let xk = x0 + (k * pw / n).min(pw - 1);
        curves.push(Curve {
            color: colors[di.min(colors.len() - 1)],
            columns,
            line: xk..(xk + thick.max(2)).min(w),
        });
    }

    let add = |p: &mut [f32; 4], c: [f32; 3], k: f32| {
        for i in 0..3 {
            p[i] += c[i] * k;
        }
    };
    // SAFETY: every pixel is written.
    let out = unsafe {
        new_rows(w * h, w, 8, workers, |first, rows| {
            let mut planes = vec![0.0; 4 * w];
            for (dy, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = first + dy;
                let src = &input.pixels[y * w..][..w];
                stream::premultiply(src, &mut planes, None);
                let (rg, b) = planes.split_at(2 * w);
                let (r, g) = rg.split_at(w);
                ae_plugin_kit::simd::with_avx2(|| {
                    for (((o, r), g), b) in row.iter_mut().zip(r).zip(g).zip(b) {
                        let q = |v: &f64| (v * 0.25) as f32;
                        *o = [q(r), q(g), q(b), 1.0];
                    }
                });
                if shown {
                    // The axis; rows beyond the image land on the last one.
                    for _ in (0..thick).filter(|t| (y_bot + t).min(h - 1) == y) {
                        for p in &mut row[x0..x1] {
                            add(p, [0.5, 0.5, 0.5], 1.0);
                        }
                    }
                }
                for c in &curves {
                    // The columns descend from left to right, so the ones that
                    // a row crosses are neighbours.
                    let plot = &mut row[x0..x1];
                    if y < y_bot {
                        let end = c.columns.partition_point(|[under, _]| under.start <= y);
                        for p in &mut plot[..end] {
                            add(p, c.color, 0.12);
                        }
                    }
                    let from = c.columns.partition_point(|[_, curve]| curve.end <= y);
                    let to = c.columns.partition_point(|[_, curve]| curve.start <= y);
                    for p in &mut plot[from.min(to)..to] {
                        add(p, c.color, 0.9);
                    }
                    if (y_top..y_bot).contains(&y) {
                        let [r, g, b] = c.color;
                        for p in &mut row[c.line.clone()] {
                            add(p, [r * 0.8, g * 0.7, b * 0.2], 0.8);
                        }
                    }
                }
                for (o, p) in row.iter_mut().zip(src) {
                    *o = mix_straight(*p, *o, s.mix);
                }
            }
        })
    };
    Image::new(w, h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: usize, h: usize) -> Image {
        Image::new(
            w,
            h,
            (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f32, (i / w) as f32);
                    let r = ((x * 0.37 + y * 0.11) % 1.0).abs();
                    let g = ((x * y * 0.013) % 1.0).abs();
                    let b = if (x as usize / 3 + y as usize / 5).is_multiple_of(2) {
                        0.9
                    } else {
                        0.1
                    };
                    [r, g, b, 1.0]
                })
                .collect(),
        )
    }

    fn photo(w: usize, h: usize) -> Image {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let n = (((x * 7919 + y * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.1;
                let r = (0.5 + 0.5 * (fx * 11.0 + fy * 3.0).sin() + n).clamp(0.0, 1.0);
                let g = (0.5 + 0.5 * (fy * 7.0 - fx * 5.0).cos() - n).clamp(0.0, 1.0);
                let b = ((x / 64 + y / 64) % 2) as f32 * 0.7 + 0.2 * fx;
                let a = if (x / 220 + y / 160) % 6 == 0 {
                    0.0
                } else if x % 89 < 12 {
                    0.4
                } else {
                    1.0
                };
                px.push([r, g, b, a]);
            }
        }
        Image::new(w, h, px)
    }

    #[test]
    #[ignore]
    fn zz_bench() {
        let img = photo(1920, 1080);
        let cases = [
            ("default", Settings::default()),
            (
                "luma center",
                with(|s| {
                    s.channels = Channels::Luma;
                    s.center = true;
                }),
            ),
            (
                "side alpha",
                with(|s| {
                    s.channels = Channels::SideBySide;
                    s.alpha = AlphaMode::Decompose;
                }),
            ),
            (
                "energy 99",
                with(|s| {
                    s.rank_mode = RankMode::Energy;
                    s.energy = 99.0;
                }),
            ),
            ("rank 200", with(|s| s.rank = 200)),
        ];
        for (name, s) in cases {
            let _ = render(s, &img);
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                let _ = render(s, &img);
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            use std::hash::{Hash, Hasher};
            let out = render(s, &img);
            let mut hh = std::collections::hash_map::DefaultHasher::new();
            for p in &out.pixels {
                for c in p {
                    c.to_bits().hash(&mut hh);
                }
            }
            eprintln!("ZZCPU {name}: {best:.1}ms {:016x}", hh.finish());
        }
    }

    fn with(f: impl FnOnce(&mut Settings)) -> Settings {
        let mut s = Settings::default();
        f(&mut s);
        s
    }

    fn sq_err(a: &Image, b: &Image) -> f64 {
        a.pixels
            .iter()
            .zip(&b.pixels)
            .map(|(p, q)| (0..3).map(|c| ((p[c] - q[c]) as f64).powi(2)).sum::<f64>())
            .sum()
    }

    #[test]
    fn outer_product_image_is_rank_one() {
        // Every channel is u(y) v(x): k = 1 restores it (up to f32).
        let (w, h) = (37, 23);
        let img = Image::new(
            w,
            h,
            (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let u = 0.2 + 0.03 * (y % 9) as f32;
                    let v = 0.5 + 0.04 * (x % 11) as f32;
                    [u * v, 0.5 * u * v, 0.0, 1.0]
                })
                .collect(),
        );
        for ch in [Channels::Separate, Channels::Luma, Channels::SideBySide] {
            let out = render(
                with(|s| {
                    s.rank = 1;
                    s.channels = ch;
                }),
                &img,
            );
            assert!(sq_err(&out, &img) < 1e-9, "{ch:?}");
        }
    }

    #[test]
    fn full_rank_is_the_original() {
        let img = pattern(31, 17);
        for ch in [Channels::Separate, Channels::Luma, Channels::SideBySide] {
            for center in [false, true] {
                // rank >= min(w, h): exact; rank = min(w, h) - 0 through the
                // projection path is covered in svd.rs
                let out = render(
                    with(|s| {
                        s.rank = 17;
                        s.channels = ch;
                        s.center = center;
                    }),
                    &img,
                );
                assert!(sq_err(&out, &img) < 1e-8, "{ch:?} center={center}");
                let out = render(
                    with(|s| {
                        s.rank_mode = RankMode::Energy;
                        s.energy = 100.0;
                        s.channels = ch;
                    }),
                    &img,
                );
                assert!(sq_err(&out, &img) < 1e-8);
            }
        }
    }

    #[test]
    fn error_shrinks_with_rank_and_matches_discarded_energy() {
        // Opaque, values well inside 0..1 so no clamping: the squared error
        // of the straight output = Σ discarded σ² of each channel.
        let (w, h) = (40, 28);
        let img = Image::new(
            w,
            h,
            pattern(w, h)
                .pixels
                .iter()
                .map(|p| [0.25 + 0.5 * p[0], 0.25 + 0.5 * p[1], 0.25 + 0.5 * p[2], 1.0])
                .collect(),
        );
        let mut last = f64::INFINITY;
        for k in [1, 2, 3, 5, 10, 20] {
            let out = render(with(|s| s.rank = k), &img);
            let err = sq_err(&out, &img);
            let mut tail = 0.0;
            for c in 0..3 {
                let m = Mat::from_fn(h, w, |y, x| img.pixels[y * w + x][c] as f64);
                let svd = Svd::new(m, 1);
                tail += svd.sigma2()[k as usize..].iter().sum::<f64>();
            }
            // f32 output rounding: ~1e-7 per value
            assert!(
                (err - tail).abs() < 1e-6 * (w * h) as f64 + 1e-6 * tail,
                "k={k}"
            );
            assert!(err <= last + 1e-9);
            last = err;
        }
    }

    #[test]
    fn energy_mode_picks_the_smallest_rank() {
        let s2 = [50.0, 30.0, 15.0, 5.0];
        assert_eq!(rank_for_energy(&s2, 0.0), 0);
        assert_eq!(rank_for_energy(&s2, 50.0), 1);
        assert_eq!(rank_for_energy(&s2, 50.1), 2);
        assert_eq!(rank_for_energy(&s2, 80.0), 2);
        assert_eq!(rank_for_energy(&s2, 95.0), 3);
        assert_eq!(rank_for_energy(&s2, 100.0), 4);
        assert_eq!(rank_for_energy(&[0.0, 0.0], 50.0), 0);
    }

    #[test]
    fn residual_plus_result_is_the_original() {
        let img = pattern(30, 20);
        let s = with(|s| s.rank = 3);
        let res = render(s, &img);
        let resid = render(
            with(|x| {
                *x = s;
                x.view = View::Residual;
            }),
            &img,
        );
        for ((r, d), o) in res.pixels.iter().zip(&resid.pixels).zip(&img.pixels) {
            for c in 0..3 {
                // inside 0..1 no clamping happened on most pixels; check the sum
                if r[c] > 0.0 && r[c] < 1.0 {
                    assert!((r[c] + d[c] - 0.5 - o[c]).abs() < 1e-5);
                }
            }
            assert_eq!(d[3], 1.0);
        }
    }

    #[test]
    fn components_sum_to_the_rank_k_result() {
        let img = pattern(26, 18);
        let k = 4;
        let res = render(with(|s| s.rank = k), &img);
        let mut sum = vec![[0.0f32; 3]; 26 * 18];
        for j in 1..=k {
            let c = render(
                with(|s| {
                    s.rank = j;
                    s.view = View::Component;
                }),
                &img,
            );
            for (acc, p) in sum.iter_mut().zip(&c.pixels) {
                for ch in 0..3 {
                    acc[ch] += p[ch] - 0.5;
                }
            }
        }
        for (r, s) in res.pixels.iter().zip(&sum) {
            for c in 0..3 {
                if r[c] > 0.0 && r[c] < 1.0 {
                    assert!((r[c] - s[c]).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn transparent_colour_does_not_leak_and_alpha_is_kept() {
        // Left half opaque white, right half transparent red: premultiplied
        // the right half is 0, so the matrix is rank 1 and k = 1 is exact.
        let (w, h) = (24, 16);
        let img = Image::new(
            w,
            h,
            (0..w * h)
                .map(|i| {
                    if i % w < w / 2 {
                        [1.0, 1.0, 1.0, 1.0]
                    } else {
                        [1.0, 0.0, 0.0, 0.0]
                    }
                })
                .collect(),
        );
        let out = render(with(|s| s.rank = 1), &img);
        for (o, i) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(o[3], i[3]);
            if i[3] > 0.0 {
                for c in 0..3 {
                    assert!((o[c] - 1.0).abs() < 1e-5);
                }
            } else {
                assert_eq!(*o, [0.0; 4]);
            }
        }
    }

    #[test]
    fn partial_alpha_follows_the_straight_contract() {
        let (w, h) = (20, 14);
        let img = Image::new(
            w,
            h,
            (0..w * h)
                .map(|i| {
                    let a = [0.0, 1.0 / 255.0, 0.125, 0.5, 1.0][i % 5];
                    [0.9, 0.8, 0.2, a]
                })
                .collect(),
        );
        // A flat straight colour: premultiplied = colour x alpha, so every
        // premultiplied channel is a multiple of the alpha matrix. At full
        // rank (and at any rank where alpha is exact) the colour stays.
        let out = render(with(|s| s.rank = 14), &img);
        for (o, i) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(o[3], i[3]);
            if i[3] > TRANSPARENT_EPSILON {
                for c in 0..3 {
                    assert!((o[c] - i[c]).abs() < 1e-4, "{o:?} {i:?}");
                }
            }
        }
        // Decompose: alpha comes from its own approximation, clamped 0..1
        let out = render(
            with(|s| {
                s.rank = 2;
                s.alpha = AlphaMode::Decompose;
            }),
            &img,
        );
        assert!(out.pixels.iter().all(|p| (0.0..=1.0).contains(&p[3])));
        let full = render(
            with(|s| {
                s.rank = 14;
                s.alpha = AlphaMode::Decompose;
            }),
            &img,
        );
        for (o, i) in full.pixels.iter().zip(&img.pixels) {
            assert!((o[3] - i[3]).abs() < 1e-5);
        }
    }

    #[test]
    fn mix_zero_is_the_input() {
        let img = pattern(18, 12);
        for view in [View::Result, View::Residual, View::Spectrum] {
            let out = render(
                with(|s| {
                    s.mix = 0.0;
                    s.rank = 2;
                    s.view = view;
                }),
                &img,
            );
            for (o, i) in out.pixels.iter().zip(&img.pixels) {
                for c in 0..4 {
                    assert!((o[c] - i[c]).abs() < 1e-6, "{view:?}");
                }
            }
        }
    }

    #[test]
    fn partial_render_equals_the_same_pixels_of_a_full_render() {
        let img = pattern(40, 30);
        let s = with(|s| s.rank = 5);
        let full = render(s, &img);
        let r = Region {
            x: 7,
            y: 3,
            width: 20,
            height: 11,
        };
        let part = render_region(s, &img, r);
        assert_eq!(part, full.crop(r));
    }

    #[test]
    fn bit_identical_for_every_worker_count() {
        let img = pattern(150, 120);
        for ch in [Channels::Separate, Channels::SideBySide] {
            let s = with(|s| {
                s.rank = 12;
                s.channels = ch;
                s.center = true;
            });
            let base = render_with_workers(s, &img, 1);
            for workers in [2, 3, 4, 8] {
                let out = render_with_workers(s, &img, workers);
                assert!(base
                    .pixels
                    .iter()
                    .flatten()
                    .zip(out.pixels.iter().flatten())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn hdr_nan_and_degenerate_sizes_stay_finite() {
        let mut img = pattern(9, 7);
        img.pixels[3] = [f32::NAN, f32::INFINITY, 4.0, 1.0];
        img.pixels[10] = [-2.0, 3.0, 0.5, f32::NAN];
        for view in [
            View::Result,
            View::Residual,
            View::Component,
            View::Spectrum,
        ] {
            for ch in [Channels::Separate, Channels::Luma, Channels::SideBySide] {
                let out = render(
                    with(|s| {
                        s.view = view;
                        s.channels = ch;
                        s.rank = 2;
                        s.alpha = AlphaMode::Decompose;
                    }),
                    &img,
                );
                assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
            }
        }
        for (w, h) in [(1, 1), (1, 9), (9, 1), (0, 0)] {
            let img = pattern(w, h);
            let out = render(Settings::default(), &img);
            assert_eq!((out.width, out.height), (w, h));
        }
        // a flat image: rank 1, everything else zero
        let flat = Image::new(10, 6, vec![[0.3, 0.6, 0.9, 1.0]; 60]);
        let out = render(with(|s| s.rank = 1), &flat);
        assert!(sq_err(&out, &flat) < 1e-10);
    }

    #[test]
    fn large_images_use_the_reduced_path_and_stay_exact_for_low_rank() {
        // 800 x 400: short side > MAX_SIDE. A rank-1 image is recovered.
        let (w, h) = (800, 400);
        let img = Image::new(
            w,
            h,
            (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let u = 0.2 + 0.03 * (y % 9) as f32;
                    let v = 0.5 + 0.04 * (x % 11) as f32;
                    [u * v, 0.5 * u * v, 0.25 * u * v, 1.0]
                })
                .collect(),
        );
        let s = with(|s| s.rank = 1);
        let out = render_with_workers(s, &img, 1);
        assert!(sq_err(&out, &img) < 1e-7);
        let out4 = render_with_workers(s, &img, 4);
        assert_eq!(out, out4);
    }

    /// The streamed render gives the bits of the one with whole matrices.
    #[test]
    fn streamed_render_matches_the_matrices() {
        let same = |s: Settings, img: &Image, must: bool| {
            let s = s.sanitized();
            let layout = matrix_layout(&s);
            let Some(a) = stream::render(&s, &layout, img, 3) else {
                assert!(!must);
                return;
            };
            let b = render_matrices(&s, &layout, img, 2);
            let bits = |i: &Image| -> Vec<u32> {
                i.pixels.iter().flatten().map(|v| v.to_bits()).collect()
            };
            assert!(bits(&a) == bits(&b), "{s:?}");
        };
        // More than MAX_SIDE rows (groups of 2, the last one short), and a
        // width that leaves rests for every kernel.
        let mut wide = pattern(383, 367);
        wide.pixels[5] = [f32::NAN, f32::INFINITY, -4.0, 1.0];
        wide.pixels[700] = [-0.0, 3.0, 0.5, f32::NAN];
        wide.pixels[701] = [-0.0, 0.25, 7.5, 0.0];
        let tall = Image::new(
            367,
            383,
            (0..367 * 383)
                .map(|i| wide.pixels[(i % 367) * 383 + i / 367])
                .collect(),
        );
        for view in [
            View::Result,
            View::Residual,
            View::Component,
            View::Spectrum,
        ] {
            for channels in [Channels::Separate, Channels::Luma, Channels::SideBySide] {
                for (center, mix, alpha) in [
                    (false, 1.0, AlphaMode::Keep),
                    (true, 0.3, AlphaMode::Decompose),
                ] {
                    let s = with(|s| {
                        s.view = view;
                        s.channels = channels;
                        s.center = center;
                        s.mix = mix;
                        s.alpha = alpha;
                        s.rank = 7;
                    });
                    same(s, &wide, true);
                    same(s, &tall, false);
                }
            }
        }
        // Everything kept: the matrices themselves are shown.
        same(with(|s| s.rank = 400), &wide, true);
    }

    #[test]
    fn hdr_values_survive_in_result() {
        let mut img = pattern(12, 8);
        for p in &mut img.pixels {
            p[0] *= 3.0;
        }
        let out = render(with(|s| s.rank = 8), &img);
        let max = out.pixels.iter().map(|p| p[0]).fold(0.0, f32::max);
        assert!(max > 2.0);
    }
}
