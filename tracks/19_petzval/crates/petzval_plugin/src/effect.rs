//! Petzval field curvature and tangential swirl.
//!
//! The base blur follows `fx_petzval` in `optical_daily_prototypes.py`:
//! sRGB is decoded to linear light; six isotropic Gaussian layers with
//! sigmas `[0, 1.5, 3.5, 6.5, 11, 17]` are interpolated by squared,
//! corner-normalized radius; then a polar angular blur is blended in with
//! `0.8 * smoothstep(0.10, 0.95, radius)`. The polar grid has 1440 angular
//! samples and integer-pixel radial samples, targeting an 8M-pixel memory
//! cap while retaining at least one angular sample per radius column.
//! If that cap thins the angle axis, angular sigma scales with its sample
//! count to preserve the same angular width. Gaussian kernels use scipy's
//! radius rule `floor(4 * sigma + 0.5)`, reflected edges for Cartesian
//! filtering, nearest-edge bilinear samples for polar unwrap, and wrapped
//! angles. All transcendental math uses `ae_detmath`.
//!
//! Input and output are straight RGBA. Internally the RGB is decoded to
//! linear light, multiplied by alpha, and filtered together with alpha;
//! before return the filtered RGB is divided by filtered alpha, while the
//! original (sanitized) per-pixel alpha is retained. This alpha-weighted
//! filtering is required to avoid color fringes at transparent edges. It is
//! a deliberate difference from the RGB-only Python prototype. Non-finite
//! RGB becomes zero and alpha is clamped to 0..1. Negative and ordinary HDR
//! RGB are preserved: negative linear values use the linear extension of
//! sRGB on encode, unlike the prototype's clip-to-zero, and there is no upper
//! clip. Extremely large finite linear values are capped at one quarter of
//! `f32::MAX` before filtering to leave accumulation headroom.
//!
//! `Swirl = 0` skips polar sampling and its stage. `Blur = 0` removes the
//! field-curvature stack. Both controls at zero return the sanitized input
//! exactly. Partial renders process the whole layer before cropping.

#![allow(clippy::needless_range_loop)]

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::is_opaque;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::light::{copy_bgra8, Frame, Rows};
use ae_plugin_kit::imaging::polar::{
    blur_theta_rows, polar_image, strips, theta_samples, widen, Columns, Grid, Spots, SPAN,
};
use ae_plugin_kit::imaging::weigh::{weigh_along, weigh_lines};
use ae_plugin_kit::imaging::{
    gaussian_kernel_ruled, linear_to_srgb_slice, reflect_index, smoothstep32, KernelRadius,
};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};

pub const MAX_SWIRL: f32 = 200.0;
pub const MAX_BLUR: f32 = 200.0;
pub const CENTER_MIN: f32 = -1000.0;
pub const CENTER_MAX: f32 = 2000.0;
pub const N_THETA: usize = 1440;
pub const POLAR_PIXEL_CAP: usize = 8_000_000;
pub const ANGULAR_SIGMA: f32 = 5.0;
pub(crate) const SIGMAS: [f32; 6] = [0.0, 1.5, 3.5, 6.5, 11.0, 17.0];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Tangential swirl gain, as percent (100 is the prototype's gain).
    pub swirl: f32,
    /// Field-curvature blur scale, as percent (100 is the prototype).
    pub blur: f32,
    /// Polar and radial center in percent of the frame dimensions.
    pub center_x: f32,
    pub center_y: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            swirl: 100.0,
            blur: 100.0,
            center_x: 50.0,
            center_y: 50.0,
        }
    }
}

impl Settings {
    pub fn sanitized(self) -> Self {
        let d = Self::default();
        Self {
            swirl: sanitize(self.swirl, 0.0, MAX_SWIRL, d.swirl),
            blur: sanitize(self.blur, 0.0, MAX_BLUR, d.blur),
            center_x: sanitize(self.center_x, CENTER_MIN, CENTER_MAX, d.center_x),
            center_y: sanitize(self.center_y, CENTER_MIN, CENTER_MAX, d.center_y),
        }
    }

    fn is_off(&self) -> bool {
        self.swirl == 0.0 && self.blur == 0.0
    }
}

/// The sRGB power can exceed f32 for extreme HDR input. Reserve headroom for
/// convolution rounding so that such a pixel cannot poison its neighbors.
const HEADROOM_LIMIT: f32 = f32::MAX * 0.25;

/// Linear to sRGB, without the plain pair's negative clip (this
/// track's local drift, kept): the linear segment is the plain
/// product, also below 0. Values that are not finite become 0.
fn linear_to_straight(src: &[[f32; 4]], out: &mut [[f32; 4]]) {
    out.copy_from_slice(src);
    linear_to_srgb_slice(out.as_flattened_mut());
    for (o, p) in out.iter_mut().zip(src) {
        for (o, &p) in o.iter_mut().zip(&p[..3]) {
            *o = finite_or_zero(if p <= 0.0 { p * 12.92 } else { *o });
        }
        o[3] = p[3];
    }
}

/// A sanitized input pixel.
fn sanitized(p: [f32; 4]) -> [f32; 4] {
    let [r, g, b, a] = p.map(finite_or_zero);
    [r, g, b, a.clamp(0.0, 1.0)]
}

pub fn render(settings: Settings, input: &Image) -> Image {
    let workers = workers_for(
        input.width.saturating_mul(input.height),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    );
    render_with_workers(settings, input, workers)
}

pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let full = render(settings, input);
    if region == Region::full(input.width, input.height) {
        full
    } else {
        full.crop(region)
    }
}

pub fn render_with_workers(settings: Settings, input: &Image, workers: usize) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    if w == 0 || h == 0 {
        return input.clone();
    }
    let mut out = vec![[0.0f32; 4]; w * h];
    if s.is_off() {
        for_each_row_chunk(&mut out, w, workers, |y0, chunk| {
            for (o, p) in chunk.iter_mut().zip(&input.pixels[y0 * w..]) {
                *o = sanitized(*p);
            }
        });
    } else {
        let rows = Rows {
            put: linear_to_straight,
            ..Rows::straight(&mut out, w)
        };
        let own = |x: usize, y: usize, out: &mut [[f32; 4]]| {
            out[0] = sanitized(input.pixels[y * w + x]);
        };
        let frame = Frame::Straight(&input.pixels);
        render_rows::<4, _>(&s, frame, w, h, workers, own, rows);
    }
    Image::new(w, h, out)
}

/// [`render`] of premultiplied BGRA8 rows (`w * 4` bytes, `stride` bytes
/// apart) into the like.
pub fn render_bgra8(
    settings: Settings,
    (data, stride): (&[u8], usize),
    w: usize,
    h: usize,
    (out, out_stride): (&mut [u8], usize),
) {
    let s = settings.sanitized();
    if w == 0 || h == 0 {
        return;
    }
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    if s.is_off() {
        par_rows(out, out_stride, 64, workers, |y0, rows| {
            for (y, row) in (y0..).zip(rows.chunks_mut(out_stride)) {
                copy_bgra8(&data[y * stride..][..w * 4], &mut row[..w * 4]);
            }
        });
        return;
    }
    let own = |x: usize, y: usize, out: &mut [u8]| {
        copy_bgra8(&data[y * stride + x * 4..][..4], out);
    };
    let rows = Rows::bgra8(out, out_stride);
    let frame = Frame::Bgra8 { data, stride };
    if is_opaque(data, stride, w, h) {
        render_rows::<3, _>(&s, frame, w, h, workers, own, rows);
    } else {
        render_rows::<4, _>(&s, frame, w, h, workers, own, rows);
    }
}

/// Rows handed to a thread at a time.
const ROWS: usize = 32;

/// Rows of the first stage filtered together.
const BLUR_ROWS: usize = 16;

/// `CH` is 4, or 3 to leave out the alpha of an opaque frame where it is
/// known. `own` writes an input pixel as it is.
fn render_rows<const CH: usize, T: Send>(
    s: &Settings,
    frame: Frame,
    w: usize,
    h: usize,
    workers: usize,
    own: impl Fn(usize, usize, &mut [T]) + Sync,
    rows: Rows<T>,
) {
    let cx = (w - 1) as f32 * s.center_x / 100.0;
    let cy = (h - 1) as f32 * s.center_y / 100.0;
    let dxm = cx.abs().max((cx - (w - 1) as f32).abs());
    let dym = cy.abs().max((cy - (h - 1) as f32).abs());
    let rmax = (dxm * dxm + dym * dym).sqrt();
    let nr = (rmax.ceil() as usize).saturating_add(1).max(1);
    let curvature = |lin| Curvature::<CH>::new(lin, w, h, [cx, cy, rmax], s.blur);

    let put = rows.put;
    let (row_len, per) = (rows.row_len, rows.per);
    // Writes the filtered pixels, whose colours are weighted with their
    // alpha, from (x, y) on.
    let finish = |x: usize, y: usize, px: &mut [[f32; 4]], out: &mut [T]| {
        let uncovered = divide_alpha(px);
        for (i, p) in px.iter_mut().enumerate() {
            p[3] = frame_alpha(&frame, w, x + i, y);
        }
        put(px, out);
        if uncovered {
            for (i, (p, out)) in px.iter().zip(out.chunks_exact_mut(per)).enumerate() {
                if p[0].is_nan() {
                    own(x + i, y, out);
                }
            }
        }
    };

    if s.swirl == 0.0 {
        // No unwrapping: the rows of the first stage are the result.
        let lin = weighted_linear::<CH>(frame, w, h, workers);
        let curvature = curvature(&lin);
        par_rows(rows.out, row_len, BLUR_ROWS, workers, |y0, chunk| {
            let mut buffers = Buffers::default();
            let mut px = vec![[0.0f32; 4]; chunk.len().div_ceil(row_len) * w];
            curvature.rows(y0, &mut buffers, &mut px);
            let rows = chunk.chunks_mut(row_len).zip(px.chunks_exact_mut(w));
            for (y, (row, px)) in (y0..).zip(rows) {
                finish(0, y, px, &mut row[..w * per]);
            }
        });
        return;
    }
    let base: Vec<[f32; 4]> = if s.blur == 0.0 {
        // No spatial stage.
        weighted_linear::<4>(frame, w, h, workers)
    } else {
        let lin = weighted_linear::<CH>(frame, w, h, workers);
        let curvature = curvature(&lin);
        // SAFETY: floats; `rows` writes every pixel.
        unsafe {
            new_rows(w * h, w, BLUR_ROWS, workers, |y0, rows| {
                curvature.rows(y0, &mut Buffers::default(), rows);
            })
        }
    };

    // When the polar grid is thinned, scale the sample sigma with its angular
    // resolution to preserve the same angular width in the image.
    let nt = theta_samples(nr, N_THETA, POLAR_PIXEL_CAP);
    let grid = Grid::new(w, h, cx, cy, nr, nt);
    let kernel = gaussian_kernel_ruled(
        (ANGULAR_SIGMA * (nt as f32 / N_THETA as f32)) as f64,
        KernelRadius::Sigma4Rounded,
    );
    let gain = s.swirl / 100.0;
    let weights: Vec<f32> = (0..nr)
        .map(|r| {
            let rrow = if nr > 1 {
                r as f32 / (nr - 1) as f32
            } else {
                0.0
            };
            (0.8 * smoothstep32(0.10, 0.95, rrow) * gain).clamp(0.0, 1.0)
        })
        .collect();
    // Around the centre the angular blur has no weight, which removes its
    // finite values.
    let swirled = weights.iter().position(|&v| v > 0.0).unwrap_or(nr);
    let used = grid.used();
    let read = widen(&used, kernel.len() / 2);
    let plain = polar_image(&read, nr, workers, |t0, rows| {
        grid.unwrap_rows(&base, t0, &read[t0..], rows, nr, |c| c);
    });
    drop(base);
    let blurred: Vec<(usize, usize)> = used.iter().map(|&(a, b)| (a.max(swirled), b)).collect();
    let polar = polar_image(&used, nr, workers, |t0, rows| {
        blur_theta_rows(&plain, nr, nt, &kernel, t0, &blurred[t0..], rows);
        for (t, row) in (t0..).zip(rows.chunks_exact_mut(nr)) {
            let (a, b) = used[t];
            let first = swirled.clamp(a, b.max(a));
            let plain = &plain[t * nr..][..nr];
            row[a..first].copy_from_slice(&plain[a..first]);
            if first < b {
                swirl_row(&plain[first..b], &weights[first..b], &mut row[first..b]);
            }
        }
    });
    let columns = Columns {
        pixels: &polar,
        from: 0,
        width: nr,
    };
    // Back, a tile at a time: its samples lie close together.
    par_rows(rows.out, row_len, ROWS, workers, |y0, chunk| {
        let count = chunk.len().div_ceil(row_len);
        let mut px = [[0.0f32; 4]; SPAN];
        for x0 in (0..w).step_by(SPAN) {
            let n = SPAN.min(w - x0);
            let ahead = |_, s: &Spots| columns.fetch(s, n);
            grid.walk(x0, n, y0..y0 + count, ahead, |y, spots| {
                let dy = y - y0;
                columns.all(spots, &mut px[..n]);
                let out = &mut chunk[dy * row_len + x0 * per..][..n * per];
                finish(x0, y, &mut px[..n], out);
            });
        }
    });
}

/// The frame in linear light, weighted with alpha (kept as the fourth value
/// if `CH` is 4).
fn weighted_linear<const CH: usize>(
    frame: Frame,
    w: usize,
    h: usize,
    workers: usize,
) -> Vec<[f32; CH]> {
    // SAFETY: floats; every pixel is written.
    unsafe {
        new_rows(w * h, w, ROWS, workers, |y0, rows| {
            let mut row = vec![[0.0f32; 4]; w];
            for (y, out) in (y0..).zip(rows.chunks_exact_mut(w)) {
                frame.linear_row(y, &mut row);
                for (o, p) in out.iter_mut().zip(&row) {
                    let a = p[3];
                    let v = |c: usize| p[c].min(HEADROOM_LIMIT) * a;
                    let v = [v(0), v(1), v(2), a];
                    *o = std::array::from_fn(|c| v[c]);
                }
            }
        })
    }
}

/// The input alpha at (x, y), finite and within 0..1.
#[inline(always)]
fn frame_alpha(frame: &Frame, w: usize, x: usize, y: usize) -> f32 {
    match frame {
        Frame::Bgra8 { data, stride } => data[y * stride + x * 4 + 3] as f32 / 255.0,
        Frame::Straight(pixels) => finite_or_zero(pixels[y * w + x][3]).clamp(0.0, 1.0),
    }
}

/// The first stage: every pixel is a mix of two of the frame's Gaussian
/// blurs, which two depends on its distance from the centre.
struct Curvature<'a, const CH: usize> {
    lin: &'a [[f32; CH]],
    w: usize,
    h: usize,
    /// Centre and radius of the farthest corner.
    circle: [f32; 3],
    kernels: Vec<Vec<f32>>,
    /// What each blur makes of an alpha of 1 everywhere.
    alphas: Vec<f32>,
}

/// Neighbouring pixels of a row.
#[derive(Clone, Copy)]
struct Span {
    /// Counted from the first row at work.
    row: usize,
    from: usize,
    to: usize,
}

/// Working memory of [`Curvature::rows`].
#[derive(Default)]
struct Buffers {
    /// Per pixel the first of its two layers, and the weight of the second.
    first: Vec<i32>,
    second: Vec<f32>,
    /// The pixels with the same first layer.
    spans: Vec<(Span, i32)>,
    /// Neighbouring spans of a layer, which are blurred together, and the
    /// index after the last of its spans.
    runs: Vec<(Span, usize)>,
    /// The columns that the horizontal pass reads for each run.
    reads: Vec<(usize, usize)>,
    /// The rows blurred vertically, with the kernel's radius on both sides.
    padded: Vec<f32>,
    layer: Vec<f32>,
}

impl<'a, const CH: usize> Curvature<'a, CH> {
    fn new(lin: &'a [[f32; CH]], w: usize, h: usize, circle: [f32; 3], blur: f32) -> Self {
        let kernels: Vec<Vec<f32>> = SIGMAS
            .iter()
            .map(|sigma| {
                let sigma = sigma * (blur / 100.0);
                gaussian_kernel_ruled(sigma as f64, KernelRadius::Sigma4Rounded)
            })
            .collect();
        let alphas = kernels
            .iter()
            .map(|k| {
                if k.len() == 1 {
                    return 1.0;
                }
                let sum = |v: f32| k.iter().fold(0.0f32, |acc, k| acc + k * v);
                sum(sum(1.0))
            })
            .collect();
        Self {
            lin,
            w,
            h,
            circle,
            kernels,
            alphas,
        }
    }

    /// The rows of the result from `y0` on.
    fn rows(&self, y0: usize, buf: &mut Buffers, out: &mut [[f32; 4]]) {
        let w = self.w;
        buf.first.resize(out.len(), 0);
        buf.second.resize(out.len(), 0.0);
        buf.layer.resize(w * CH, 0.0);
        buf.spans.clear();
        let rows = buf.first.chunks_exact_mut(w);
        for (row, (first, second)) in rows.zip(buf.second.chunks_exact_mut(w)).enumerate() {
            self.positions(y0 + row, first, second);
            let mut from = 0;
            for same in first.chunk_by(|a, b| a == b) {
                let to = from + same.len();
                buf.spans.push((Span { row, from, to }, same[0]));
                from = to;
            }
        }
        out.fill([0.0; 4]);
        for (layer, kernel) in self.kernels.iter().enumerate() {
            let r = kernel.len() / 2;
            buf.runs.clear();
            for (i, (span, first)) in buf.spans.iter().enumerate() {
                if *first != layer as i32 && first + 1 != layer as i32 {
                    continue;
                }
                match buf.runs.last_mut() {
                    Some((run, end)) if run.row == span.row && run.to == span.from => {
                        run.to = span.to;
                        *end = i + 1;
                    }
                    _ => buf.runs.push((*span, i + 1)),
                }
            }
            if r > 0 {
                self.blur_y(y0, kernel, buf);
            }
            for &(run, end) in &buf.runs {
                let y = y0 + run.row;
                let values: &[f32] = if r == 0 {
                    &self.lin[y * w..][run.from..run.to].as_flattened()
                } else {
                    // Column c is at c + r.
                    let row = w + 2 * r;
                    let padded = &mut buf.padded[run.row * row * CH..][..row * CH];
                    let (c0, c1) = (run.from.saturating_sub(r), (run.to + r).min(w));
                    // Mirroring at an edge only reaches columns already there.
                    for p in (run.from..c0 + r).chain(c1 + r..run.to + 2 * r) {
                        let from = (reflect_index(p as isize - r as isize, w) + r) * CH;
                        padded.copy_within(from..from + CH, p * CH);
                    }
                    let padded = &padded[run.from * CH..(run.to + 2 * r) * CH];
                    let values = &mut buf.layer[..(run.to - run.from) * CH];
                    weigh_along(padded, CH, kernel, values);
                    values
                };
                let spans = buf.spans[..end].iter().rev();
                for (span, first) in
                    spans.take_while(|(s, _)| s.row == run.row && s.from >= run.from)
                {
                    let pixels = y - y0;
                    let pixels = pixels * w + span.from..pixels * w + span.to;
                    add_layer::<CH>(
                        &values[(span.from - run.from) * CH..(span.to - run.from) * CH],
                        self.alphas[layer],
                        &buf.second[pixels.clone()],
                        *first != layer as i32,
                        &mut out[pixels],
                    );
                }
            }
        }
    }

    /// The columns of the rows from `y0` on that the runs need, convolved
    /// with `kernel` along y (mirrored at the edges).
    fn blur_y(&self, y0: usize, kernel: &[f32], buf: &mut Buffers) {
        let (w, h, r) = (self.w, self.h, kernel.len() / 2);
        let row = (w + 2 * r) * CH;
        let rows = buf.runs.last().map_or(0, |(run, _)| run.row + 1);
        if buf.padded.len() < rows * row {
            buf.padded.resize(rows * row, 0.0);
        }
        buf.reads.clear();
        let read = |(run, _): &(Span, usize)| (run.from.saturating_sub(r), (run.to + r).min(w));
        buf.reads.extend(buf.runs.iter().map(read));
        let lin = self.lin.as_flattened();
        let mut lines = Vec::with_capacity(kernel.len());
        strips(&buf.reads, 96, |i, a, b| {
            let at = buf.runs[i].0.row;
            lines.clear();
            lines.extend((0..kernel.len()).map(|k| {
                let y = (y0 + at + k) as isize - r as isize;
                &lin[(reflect_index(y, h) * w + a) * CH..][..(b - a) * CH]
            }));
            let out = &mut buf.padded[at * row + (a + r) * CH..][..(b - a) * CH];
            weigh_lines(&lines, kernel, out);
        });
    }

    /// Where the pixels of row `y` lie between the layers.
    fn positions(&self, y: usize, first: &mut [i32], second: &mut [f32]) {
        #[inline(always)]
        fn body([cx, cy, rmax]: [f32; 3], y: usize, first: &mut [i32], second: &mut [f32]) {
            let dy = y as f32 - cy;
            for (x, (first, second)) in first.iter_mut().zip(second).enumerate() {
                let dx = x as i32 as f32 - cx;
                let r = (dx * dx + dy * dy).sqrt();
                let rn = if rmax > 0.0 { r / rmax } else { 0.0 };
                let pos = rn * rn * (SIGMAS.len() - 1) as f32;
                // SAFETY: a small number, not negative.
                *first = unsafe { pos.to_int_unchecked::<i32>() };
                *second = pos - *first as f32;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            fn wide(circle: [f32; 3], y: usize, first: &mut [i32], second: &mut [f32]) {
                body(circle, y, first, second);
            }
            // SAFETY: AVX2 is present.
            return unsafe { wide(self.circle, y, first, second) };
        }
        body(self.circle, y, first, second);
    }
}

// ---------------------------------------------------------------------------
// Rows. Designed in blood/effects/19_petzval/petzval.blood.

/// Adds a layer: the pixels `values` (of `CH` channels, alpha is `alpha` if
/// `CH` is 3), weighted with `second`, or with `1 - second`.
fn add_layer<const CH: usize>(
    values: &[f32],
    alpha: f32,
    second: &[f32],
    is_second: bool,
    out: &mut [[f32; 4]],
) {
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::add_layer::<CH>(values, alpha, second, is_second, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let pixels = values.as_chunks::<CH>().0;
    for ((o, v), &t) in out.iter_mut().zip(pixels).zip(second).skip(done) {
        let weight = if is_second { t } else { 1.0 - t };
        for c in 0..4 {
            o[c] += v.get(c).copied().unwrap_or(alpha) * weight;
        }
    }
}

/// Mixes the angular blur (in `out`) with the unblurred polar pixels.
fn swirl_row(plain: &[[f32; 4]], weights: &[f32], out: &mut [[f32; 4]]) {
    #[inline(always)]
    fn body(plain: &[[f32; 4]], weights: &[f32], out: &mut [[f32; 4]]) {
        for ((o, p), &weight) in out.iter_mut().zip(plain).zip(weights) {
            for c in 0..4 {
                o[c] = (1.0 - weight) * p[c] + weight * o[c];
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn wide(plain: &[[f32; 4]], weights: &[f32], out: &mut [[f32; 4]]) {
            body(plain, weights, out);
        }
        // SAFETY: AVX2 is present.
        return unsafe { wide(plain, weights, out) };
    }
    body(plain, weights, out);
}

/// Divides the colours by the alpha. Pixels without any become NaN; whether
/// there are such.
fn divide_alpha(px: &mut [[f32; 4]]) -> bool {
    #[inline(always)]
    fn body(px: &mut [[f32; 4]]) -> bool {
        let mut all = true;
        for p in px {
            let a = p[3];
            let some = a > 1e-20;
            all &= some;
            let a = if some { a } else { f32::NAN };
            *p = [p[0] / a, p[1] / a, p[2] / a, p[3] / a];
        }
        !all
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn wide(px: &mut [[f32; 4]]) -> bool {
            body(px)
        }
        // SAFETY: AVX2 is present.
        return unsafe { wide(px) };
    }
    body(px)
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use ae_plugin_kit::imaging::polar::avx2::spread2;
    use std::arch::x86_64::*;

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub fn add_layer<const CH: usize>(
        values: &[f32],
        alpha: f32,
        second: &[f32],
        is_second: bool,
        out: &mut [[f32; 4]],
    ) -> usize {
        // The load of a pixel with three channels reads one value more.
        let n = out.len().min(second.len()).min(values.len() / CH);
        let n = if CH == 4 { n } else { n.saturating_sub(1) } / 2 * 2;
        let one = _mm256_set1_ps(1.0);
        for i in (0..n).step_by(2) {
            // SAFETY: two pixels at i, and the value after them if CH is 3.
            unsafe {
                let t = spread2(second.as_ptr().add(i));
                let weight = if is_second { t } else { _mm256_sub_ps(one, t) };
                let v = values.as_ptr().add(i * CH);
                let mut v = _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(_mm_loadu_ps(v)),
                    _mm_loadu_ps(v.add(CH)),
                );
                if CH == 3 {
                    v = _mm256_blend_ps::<0x88>(v, _mm256_set1_ps(alpha));
                }
                let to = out.as_mut_ptr().add(i).cast();
                let sum = _mm256_add_ps(_mm256_loadu_ps(to), _mm256_mul_ps(v, weight));
                _mm256_storeu_ps(to, sum);
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push(f(x, y));
            }
        }
        Image::new(w, h, pixels)
    }

    #[test]
    fn defaults_match_prototype_and_sanitize_settings() {
        assert_eq!(
            Settings::default(),
            Settings {
                swirl: 100.0,
                blur: 100.0,
                center_x: 50.0,
                center_y: 50.0
            }
        );
        let s = Settings {
            swirl: 300.0,
            blur: -10.0,
            center_x: f32::NAN,
            center_y: 9999.0,
        }
        .sanitized();
        assert_eq!(
            s,
            Settings {
                swirl: MAX_SWIRL,
                blur: 0.0,
                center_x: 50.0,
                center_y: CENTER_MAX
            }
        );
        assert_eq!(
            gaussian_kernel_ruled(1.0, KernelRadius::Sigma4Rounded).len(),
            9
        ); // (4 sigma + 0.5) radius
        assert_eq!(ANGULAR_SIGMA, 5.0);
    }

    #[test]
    fn both_controls_off_is_sanitized_identity() {
        let img = image(7, 5, |x, y| {
            [x as f32, f32::NAN, -2.0, if x == y { 1.2 } else { 0.25 }]
        });
        let out = render(
            Settings {
                swirl: 0.0,
                blur: 0.0,
                ..Settings::default()
            },
            &img,
        );
        for (p, src) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(p[0], finite_or_zero(src[0]));
            assert_eq!(p[1], 0.0);
            assert_eq!(p[2], -2.0);
            assert_eq!(p[3], src[3].clamp(0.0, 1.0));
        }
    }

    #[test]
    fn swirl_is_tangential_and_gain_is_bounded() {
        let (w, h) = (129, 129);
        let img = image(w, h, |x, y| {
            if (x, y) == (104, 64) {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let render_at = |swirl| {
            render(
                Settings {
                    swirl,
                    blur: 0.0,
                    ..Settings::default()
                },
                &img,
            )
        };
        let off = render_at(0.0);
        let on = render_at(200.0);
        let tangent = on.pixels[68 * w + 104][0];
        let radial = on.pixels[64 * w + 108][0];
        assert!(
            tangent > off.pixels[68 * w + 104][0] + 1e-4,
            "tangential spread: {tangent}"
        );
        assert!(tangent > radial, "tangent {tangent}, radial {radial}");
        assert!(on.pixels.iter().all(|p| p[0].is_finite() && p[0] <= 1.0));
        assert_ne!(render_at(125.0), on); // the 125..200 range still scales the blend
    }

    #[test]
    fn alpha_weighting_avoids_hidden_color_fringe_and_alpha_is_preserved() {
        let img = image(33, 25, |x, y| {
            if (11..20).contains(&x) && (8..17).contains(&y) {
                [0.2, 0.8, 0.4, 0.5]
            } else {
                [1.0, 0.0, 1.0, 0.0]
            }
        });
        let out = render(
            Settings {
                swirl: 0.0,
                blur: 100.0,
                ..Settings::default()
            },
            &img,
        );
        for (p, original) in out.pixels.iter().zip(&img.pixels) {
            assert_eq!(p[3], original[3]);
            if p[3] > 0.0 {
                assert!(p[0] < 0.21 && p[1] > 0.79 && p[2] < 0.41, "fringe at {p:?}");
            }
        }
    }

    #[test]
    fn partial_is_full_crop_and_worker_count_does_not_change_pixels() {
        let img = image(23, 17, |x, y| {
            [
                ((x * 7 + y * 3) % 19) as f32 / 18.0,
                x as f32 / 22.0,
                y as f32 / 16.0,
                (x % 4) as f32 / 3.0,
            ]
        });
        let s = Settings::default();
        let whole = render_with_workers(s, &img, 1);
        let crop = Region {
            x: 4,
            y: 3,
            width: 12,
            height: 9,
        };
        assert_eq!(render_region(s, &img, crop), whole.crop(crop));
        for workers in [2, 3, 8] {
            assert_eq!(render_with_workers(s, &img, workers), whole);
        }
    }

    #[test]
    fn hdr_nan_and_degenerate_dimensions_are_safe() {
        let img = image(5, 3, |x, y| match (x + y) % 3 {
            0 => [f32::NAN, 2.0, -1.0, 0.0],
            1 => [f32::INFINITY, 0.5, 1e8, 0.5],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 1.0],
        });
        let out = render(Settings::default(), &img);
        assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
        assert!(out.pixels.iter().all(|p| (0.0..=1.0).contains(&p[3])));
        let one = Image::new(1, 1, vec![[0.25, 2.0, -0.5, 0.5]]);
        let one_out = render(Settings::default(), &one);
        assert!(one_out.pixels[0].iter().all(|v| v.is_finite()));
        assert_eq!(one_out.pixels[0][3], 0.5);
        assert_eq!(
            render(Settings::default(), &Image::new(0, 0, vec![])),
            Image::new(0, 0, vec![])
        );
    }
}
