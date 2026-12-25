//! Spectral lateral chromatic aberration, following `fx_spectral` in
//! `optical_daily_prototypes2.py`. Each of thirteen wavelength bands is
//! magnified about a user-selected centre, then camera RGB sensitivities
//! reconstruct the output colour.
//!
//! Coordinates use bilinear sampling with nearest-edge extension. Colours
//! are decoded to linear light before splitting into bands and encoded back
//! to sRGB after reconstruction. Alpha stays straight and unchanged for
//! valid values. All nonlinear math uses `ae_detmath` for native/plug-in
//! consistency.

pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::is_opaque;
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::imaging::light::{copy_bgra8, Frame, Rows};
use ae_plugin_kit::parallel::{
    new_rows, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const BAND_COUNT: usize = 13;
const LAMBDA_MIN: f64 = 430.0;
const LAMBDA_STEP: f64 = 20.0;
const DISPERSION_OFFSET: f64 = 1.0 / (550.0 * 550.0);
const DISPERSION_NORMALIZER: f64 = 1.0 / (430.0 * 430.0) - DISPERSION_OFFSET;
const MAX_LINEAR: f32 = 1.0e30;

/// Largest dispersion, in percent.
pub const MAX_DISPERSION: f32 = 20.0;
pub const CENTER_MIN: f32 = 0.0;
pub const CENTER_MAX: f32 = 100.0;

/// Controls lateral chromatic aberration. Centre coordinates are percentages
/// of the image extent; 50% maps to `(dimension - 1) / 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Maximum fractional magnification difference, in percent.
    pub dispersion: f32,
    /// Optical centre as a percentage of image width.
    pub center_x: f32,
    /// Optical centre as a percentage of image height.
    pub center_y: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            dispersion: 1.6,
            center_x: 50.0,
            center_y: 50.0,
        }
    }
}

impl Settings {
    /// Clamp finite parameters to their supported ranges; non-finite values
    /// fall back to the defaults.
    pub fn sanitized(self) -> Self {
        let d = Self::default();
        Self {
            dispersion: sanitize(self.dispersion, 0.0, MAX_DISPERSION, d.dispersion),
            center_x: sanitize(self.center_x, CENTER_MIN, CENTER_MAX, d.center_x),
            center_y: sanitize(self.center_y, CENTER_MIN, CENTER_MAX, d.center_y),
        }
    }
}

/// Camera RGB response at wavelength index `k`, using the prototype's
/// Gaussian sensitivity curves (red 605/55, green 535/48, blue 460/42 nm).
pub(crate) fn response(k: usize) -> [f64; 3] {
    let wavelength = LAMBDA_MIN + LAMBDA_STEP * k as f64;
    let gaussian = |center: f64, sigma: f64| {
        let offset = (wavelength - center) / sigma;
        ae_detmath::exp(-0.5 * (offset * offset))
    };
    [
        gaussian(605.0, 55.0),
        gaussian(535.0, 48.0),
        gaussian(460.0, 42.0),
    ]
}

/// Inverse of RᵀR for the fixed 13-band response matrix. This tiny matrix is
/// calculated once per render using a fixed operation order.
pub(crate) fn normal_inverse(resp: &[[f64; 3]; BAND_COUNT]) -> [[f64; 3]; 3] {
    let mut a = [[0.0f64; 3]; 3];
    for response in resp {
        for (row, &left) in a.iter_mut().zip(response) {
            for (entry, &right) in row.iter_mut().zip(response) {
                *entry += left * right;
            }
        }
    }
    let d = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    [
        [
            (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / d,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / d,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / d,
        ],
        [
            (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / d,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / d,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / d,
        ],
        [
            (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / d,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / d,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d,
        ],
    ]
}

/// Magnification of band `k` about the centre.
pub(crate) fn band_scale(s: &Settings, k: usize) -> f64 {
    let wavelength = LAMBDA_MIN + LAMBDA_STEP * k as f64;
    let signed_cauchy =
        (1.0 / (wavelength * wavelength) - DISPERSION_OFFSET) / DISPERSION_NORMALIZER;
    1.0 + (s.dispersion as f64 / 100.0) * signed_cauchy
}

/// The frame in linear light: per row the red, green, blue and alpha values
/// one after the other. Values are limited to +-[`MAX_LINEAR`], which avoids
/// overflow for extreme finite inputs; alpha is clipped to 0..1.
struct Light {
    values: Vec<f32>,
    w: usize,
    /// Channels of a row in `values`: 3 if alpha is known to be 1.
    channels: usize,
    /// Whether every alpha is 1.
    opaque: bool,
}

impl Light {
    fn new(frame: Frame, w: usize, h: usize, workers: usize) -> Self {
        let opaque = AtomicBool::new(true);
        let channels = match frame {
            Frame::Bgra8 { data, stride } if is_opaque(data, stride, w, h) => 3,
            _ => 4,
        };
        // SAFETY: floats; every value of a row is written.
        let values = unsafe {
            new_rows(w * h * channels, w * channels, ROWS, workers, |y0, rows| {
                let mut row = vec![[0.0f32; 4]; w];
                for (y, out) in (y0..).zip(rows.chunks_exact_mut(w * channels)) {
                    frame.linear_row(y, &mut row);
                    if !split_channels(&row, out) {
                        opaque.store(false, Ordering::Relaxed);
                    }
                }
            })
        };
        Light {
            values,
            w,
            channels,
            opaque: opaque.into_inner(),
        }
    }

    /// Red, green and blue of row `y`, and alpha if it is there.
    fn row(&self, y: usize) -> ([&[f32]; 3], &[f32]) {
        let len = self.w * self.channels;
        let row = &self.values[y * len..][..len];
        let (rgb, a) = row.split_at(self.w * 3);
        (std::array::from_fn(|c| &rgb[c * self.w..][..self.w]), a)
    }
}

/// Writes the channels one after the other, alpha only if there is room;
/// whether every alpha is 1.
fn split_channels(row: &[[f32; 4]], out: &mut [f32]) -> bool {
    #[inline(always)]
    fn body(row: &[[f32; 4]], out: &mut [f32]) -> bool {
        let limit = |v: f32| v.clamp(-MAX_LINEAR, MAX_LINEAR);
        let (r, out) = out.split_at_mut(row.len());
        let (g, out) = out.split_at_mut(row.len());
        let (b, a) = out.split_at_mut(row.len());
        for (((p, r), g), b) in row.iter().zip(r).zip(g).zip(b) {
            (*r, *g, *b) = (limit(p[0]), limit(p[1]), limit(p[2]));
        }
        let mut opaque = true;
        for (p, a) in row.iter().zip(a) {
            *a = p[3];
            opaque &= p[3] == 1.0;
        }
        opaque
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn wide(row: &[[f32; 4]], out: &mut [f32]) -> bool {
            body(row, out)
        }
        // SAFETY: AVX2 is present.
        return unsafe { wide(row, out) };
    }
    body(row, out)
}

/// The bilinear samples of one axis: the sample before each position (the
/// one after it follows, or is the same at the end), and the position
/// between the two.
struct Axis {
    before: Vec<i32>,
    t: Vec<f64>,
}

impl Axis {
    /// Positions `centre + (i - centre) / scale` for `n` pixels from `first`
    /// on, limited to `len` samples.
    fn new(first: usize, n: usize, centre: f64, scale: f64, len: usize) -> Self {
        let mut axis = Axis {
            before: Vec::with_capacity(n),
            t: Vec::with_capacity(n),
        };
        for i in first..first + n {
            let d = i as f64 - centre;
            let x = (centre + d / scale).clamp(0.0, (len - 1) as f64);
            let x0 = x as i32;
            axis.before.push(x0);
            axis.t.push(x - x0 as f64);
        }
        axis
    }
}

/// One wavelength band: its camera response, and its magnification.
struct Band {
    response: [f64; 3],
    x: Axis,
    y: Axis,
}

/// A source row seen through a band: projected onto the response and
/// resampled at the band's x positions. The position within a row does not
/// depend on the output row, so neighbouring output rows share these.
struct Resampled {
    /// The source row, or `usize::MAX`.
    y: usize,
    /// The projected values (weighted with alpha if there is any).
    value: Vec<f64>,
    /// Alpha, if the frame is not opaque.
    alpha: Vec<f64>,
}

impl Resampled {
    fn new(n: usize) -> Self {
        Self {
            y: usize::MAX,
            value: vec![0.0; n],
            alpha: vec![0.0; n],
        }
    }

    /// `line` is a buffer of one value more than a source row has.
    fn fill(&mut self, light: &Light, y: usize, band: &Band, line: &mut [f64]) {
        let (rgb, a) = light.row(y);
        self.y = y;
        let w = light.w;
        if light.opaque {
            project_row(rgb, band.response, &mut line[..w]);
        } else {
            for (v, &a) in line.iter_mut().zip(a) {
                *v = a as f64;
            }
            line[w] = line[w - 1];
            resample_row(line, &band.x, &mut self.alpha);
            project_row(rgb, band.response, &mut line[..w]);
            for (v, &a) in line.iter_mut().zip(a) {
                *v *= a as f64;
            }
        }
        line[w] = line[w - 1];
        resample_row(line, &band.x, &mut self.value);
    }
}

// ---------------------------------------------------------------------------
// Rows. Designed in blood/effects/16_spectral/spectral.blood.

#[inline(always)]
fn project(p: [f32; 3], r: [f64; 3]) -> f64 {
    r[0] * p[0] as f64 + r[1] * p[1] as f64 + r[2] * p[2] as f64
}

#[inline(always)]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a * (1.0 - t) + b * t
}

/// The camera response to every pixel of a row.
fn project_row(row: [&[f32]; 3], response: [f64; 3], out: &mut [f64]) {
    #[inline(always)]
    fn body([r, g, b]: [&[f32]; 3], response: [f64; 3], out: &mut [f64]) {
        for (((o, &r), &g), &b) in out.iter_mut().zip(r).zip(g).zip(b) {
            *o = project([r, g, b], response);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn wide(row: [&[f32]; 3], response: [f64; 3], out: &mut [f64]) {
            body(row, response, out);
        }
        // SAFETY: AVX2 is present.
        return unsafe { wide(row, response, out) };
    }
    body(row, response, out);
}

/// `line` interpolated at the positions of `x`.
fn resample_row(line: &[f64], x: &Axis, out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::resample_row(line, x, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for ((o, &i), &t) in out.iter_mut().zip(&x.before).zip(&x.t).skip(done) {
        *o = lerp(line[i as usize], line[i as usize + 1], t);
    }
}

/// What one band adds to an output row.
#[derive(Clone, Copy)]
struct Lines<'a> {
    /// The resampled source rows above and below, and the place in between.
    top: &'a Resampled,
    bottom: &'a Resampled,
    t: f64,
    response: [f64; 3],
}

/// Sums the bands of a row and reconstructs linear RGB from the sums.
/// `here` is the source at the pixels themselves: what a transparent
/// surrounding falls back to (`None` if the frame is opaque). The alpha of
/// `out` is left alone.
fn reconstruct_row(
    bands: &[Lines; BAND_COUNT],
    inv: &[[f64; 3]; 3],
    here: Option<[&[f32]; 3]>,
    out: &mut [[f32; 4]],
) {
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { avx2::reconstruct_row(bands, inv, here, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (x, px) in out.iter_mut().enumerate().skip(done) {
        let mut sums = [0.0f64; 3];
        for band in bands {
            let at = |v: fn(&Resampled) -> &[f64]| lerp(v(band.top)[x], v(band.bottom)[x], band.t);
            let mut value = at(|r| &r.value);
            // Alpha-weighted values are divided by their coverage.
            // Transparent RGB is excluded from colour sampling; when no
            // covered sample contributes, the pixel's own straight colour is
            // used.
            if let Some(here) = here {
                let coverage = at(|r| &r.alpha);
                value = if coverage > 0.0 {
                    value / coverage
                } else {
                    project(here.map(|c| c[x]), band.response)
                };
            }
            for (sum, weight) in sums.iter_mut().zip(band.response) {
                *sum += value * weight;
            }
        }
        for (v, row) in px.iter_mut().zip(inv) {
            let sum = row[0] * sums[0] + row[1] * sums[1] + row[2] * sums[2];
            *v = sum.clamp(0.0, MAX_LINEAR as f64) as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Axis, Lines, Resampled, BAND_COUNT, MAX_LINEAR};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn lerp(a: __m256d, b: __m256d, t: __m256d, u: __m256d) -> __m256d {
        _mm256_add_pd(_mm256_mul_pd(a, u), _mm256_mul_pd(b, t))
    }

    /// `m[0] * v[0] + m[1] * v[1] + m[2] * v[2]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn dot(m: [f64; 3], v: [__m256d; 3]) -> __m256d {
        let term = |c: usize| _mm256_mul_pd(_mm256_set1_pd(m[c]), v[c]);
        _mm256_add_pd(_mm256_add_pd(term(0), term(1)), term(2))
    }

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub fn resample_row(line: &[f64], x: &Axis, out: &mut [f64]) -> usize {
        let n = out.len().min(x.before.len()).min(x.t.len()) / 4 * 4;
        let last = _mm_set1_epi32(line.len() as i32 - 2);
        for i in (0..n).step_by(4) {
            // SAFETY: four values at i; the sample indices are checked.
            unsafe {
                let at = _mm_loadu_si128(x.before.as_ptr().add(i).cast());
                let ok = _mm_cmpeq_epi32(_mm_min_epu32(at, last), at);
                assert!(_mm_movemask_epi8(ok) == 0xffff);
                let pair = |j: usize| {
                    _mm_loadu_pd(line.as_ptr().add(*x.before.get_unchecked(i + j) as usize))
                };
                let two = |j: usize| {
                    _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(pair(j)), pair(j + 2))
                };
                let (p, q) = (two(0), two(1));
                let t = _mm256_loadu_pd(x.t.as_ptr().add(i));
                let u = _mm256_sub_pd(_mm256_set1_pd(1.0), t);
                let v = lerp(_mm256_unpacklo_pd(p, q), _mm256_unpackhi_pd(p, q), t, u);
                _mm256_storeu_pd(out.as_mut_ptr().add(i), v);
            }
        }
        n
    }

    /// Returns the number of pixels done.
    #[target_feature(enable = "avx2")]
    pub fn reconstruct_row(
        bands: &[Lines; BAND_COUNT],
        inv: &[[f64; 3]; 3],
        here: Option<[&[f32]; 3]>,
        out: &mut [[f32; 4]],
    ) -> usize {
        let len = |r: &Resampled| r.value.len().min(r.alpha.len());
        let n = bands
            .iter()
            .fold(out.len(), |n, b| n.min(len(b.top)).min(len(b.bottom)));
        let n = here.iter().flatten().fold(n, |n, c| n.min(c.len())) / 4 * 4;
        let zero = _mm256_setzero_pd();
        for x in (0..n).step_by(4) {
            // SAFETY: four pixels at x are inside every row.
            unsafe {
                let load = |v: &[f64]| _mm256_loadu_pd(v.as_ptr().add(x));
                let mut sums = [zero; 3];
                for b in bands {
                    let t = _mm256_set1_pd(b.t);
                    let u = _mm256_set1_pd(1.0 - b.t);
                    let mut value = lerp(load(&b.top.value), load(&b.bottom.value), t, u);
                    if let Some(here) = here {
                        let coverage = lerp(load(&b.top.alpha), load(&b.bottom.alpha), t, u);
                        let covered = _mm256_cmp_pd::<_CMP_GT_OQ>(coverage, zero);
                        value = _mm256_div_pd(value, coverage);
                        if _mm256_movemask_pd(covered) != 15 {
                            let own =
                                here.map(|c| _mm256_cvtps_pd(_mm_loadu_ps(c.as_ptr().add(x))));
                            value = _mm256_blendv_pd(dot(b.response, own), value, covered);
                        }
                    }
                    for (sum, weight) in sums.iter_mut().zip(b.response) {
                        let weight = _mm256_set1_pd(weight);
                        *sum = _mm256_add_pd(*sum, _mm256_mul_pd(value, weight));
                    }
                }
                let limit = _mm256_set1_pd(MAX_LINEAR as f64);
                let [r, g, b] = inv.map(|row| {
                    let v = _mm256_max_pd(dot(row, sums), zero);
                    _mm256_cvtpd_ps(_mm256_min_pd(v, limit))
                });
                let to: *mut f32 = out.as_mut_ptr().add(x).cast();
                let a = _mm_setr_ps(*to.add(3), *to.add(7), *to.add(11), *to.add(15));
                let (rg0, rg1) = (_mm_unpacklo_ps(r, g), _mm_unpackhi_ps(r, g));
                let (ba0, ba1) = (_mm_unpacklo_ps(b, a), _mm_unpackhi_ps(b, a));
                _mm_storeu_ps(to, _mm_movelh_ps(rg0, ba0));
                _mm_storeu_ps(to.add(4), _mm_movehl_ps(ba0, rg0));
                _mm_storeu_ps(to.add(8), _mm_movelh_ps(rg1, ba1));
                _mm_storeu_ps(to.add(12), _mm_movehl_ps(ba1, rg1));
            }
        }
        n
    }
}

/// Rows handed to a thread at a time.
const ROWS: usize = 32;

pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

/// Render the requested output rectangle from the whole input layer. The
/// effect samples source pixels around each output coordinate, so a partial
/// render needs no extra halo when the complete layer is supplied.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let s = settings.sanitized();
    let (w, h) = (input.width, input.height);
    let region = region.clipped(w, h);
    if region.is_empty() {
        return Image::transparent(region.width, region.height);
    }
    if s.dispersion == 0.0 {
        let mut output = input.crop(region);
        for pixel in &mut output.pixels {
            *pixel = pixel.map(finite_or_zero);
        }
        return output;
    }
    let mut out = vec![[0.0f32; 4]; region.width * region.height];
    let rows = Rows::straight(&mut out, region.width);
    // The alpha of the result is not clipped.
    let alpha = |x: usize, y: usize| finite_or_zero(input.pixels[y * w + x][3]);
    render_rows(
        &s,
        Frame::Straight(&input.pixels),
        w,
        h,
        region,
        alpha,
        rows,
    );
    Image::new(region.width, region.height, out)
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
    if s.dispersion == 0.0 {
        let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
        par_rows(out, out_stride, 64, workers, |y0, rows| {
            for (y, row) in (y0..).zip(rows.chunks_mut(out_stride)) {
                copy_bgra8(&data[y * stride..][..w * 4], &mut row[..w * 4]);
            }
        });
        return;
    }
    let rows = Rows::bgra8(out, out_stride);
    let alpha = |x: usize, y: usize| data[y * stride + x * 4 + 3] as f32 / 255.0;
    let region = Region::full(w, h);
    render_rows(&s, Frame::Bgra8 { data, stride }, w, h, region, alpha, rows);
}

/// `region` of the frame's result, whose alpha is `alpha(x, y)`.
fn render_rows<T: Send>(
    s: &Settings,
    frame: Frame,
    w: usize,
    h: usize,
    region: Region,
    alpha: impl Fn(usize, usize) -> f32 + Sync,
    rows: Rows<T>,
) {
    let workers = |n: usize| workers_for(n, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    let light = Light::new(frame, w, h, workers(w * h));
    let resp: [[f64; 3]; BAND_COUNT] = std::array::from_fn(response);
    let inv = normal_inverse(&resp);
    let cx = (w - 1) as f64 * s.center_x as f64 / 100.0;
    let cy = (h - 1) as f64 * s.center_y as f64 / 100.0;
    let bands: [Band; BAND_COUNT] = std::array::from_fn(|k| {
        let scale = band_scale(s, k);
        Band {
            response: resp[k],
            x: Axis::new(region.x, region.width, cx, scale, w),
            y: Axis::new(region.y, region.height, cy, scale, h),
        }
    });
    let put = rows.put;
    let (row_len, per) = (rows.row_len, rows.per);
    let workers = workers(region.width * region.height);
    par_rows(rows.out, row_len, ROWS, workers, |first, rows| {
        let mut line = vec![0.0f64; w + 1];
        let mut out = vec![[1.0f32; 4]; region.width];
        // The two source rows each band needed last.
        let mut kept: [[Resampled; 2]; BAND_COUNT] =
            std::array::from_fn(|_| std::array::from_fn(|_| Resampled::new(region.width)));
        for (dy, row) in (first..).zip(rows.chunks_mut(row_len)) {
            for (band, kept) in bands.iter().zip(&mut kept) {
                let top = band.y.before[dy] as usize;
                let bottom = (top + 1).min(h - 1);
                if kept[1].y == top || kept[0].y == bottom {
                    kept.swap(0, 1);
                }
                for (y, kept) in [top, bottom].into_iter().zip(kept) {
                    if kept.y != y {
                        kept.fill(&light, y, band, &mut line);
                    }
                }
            }
            let lines: [Lines; BAND_COUNT] = std::array::from_fn(|k| Lines {
                top: &kept[k][0],
                bottom: &kept[k][1],
                t: bands[k].y.t[dy],
                response: bands[k].response,
            });
            let y = region.y + dy;
            let here =
                (!light.opaque).then(|| light.row(y).0.map(|c| &c[region.x..][..region.width]));
            if light.channels == 4 {
                for (x, p) in out.iter_mut().enumerate() {
                    p[3] = alpha(region.x + x, y);
                }
            }
            reconstruct_row(&lines, &inv, here, &mut out);
            put(&out, &mut row[..region.width * per]);
        }
    });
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
    fn defaults_and_sanitization() {
        assert_eq!(
            Settings::default(),
            Settings {
                dispersion: 1.6,
                center_x: 50.0,
                center_y: 50.0
            }
        );
        assert_eq!(
            Settings {
                dispersion: f32::NAN,
                center_x: -5.0,
                center_y: 120.0
            }
            .sanitized(),
            Settings {
                dispersion: 1.6,
                center_x: 0.0,
                center_y: 100.0
            }
        );
    }

    #[test]
    fn off_is_exact_for_valid_straight_rgba() {
        let img = image(19, 13, |x, y| {
            [
                x as f32 / 18.0,
                y as f32 / 12.0,
                0.37,
                ((x + y) % 5) as f32 * 0.5 - 0.5,
            ]
        });
        let out = render(
            Settings {
                dispersion: 0.0,
                ..Settings::default()
            },
            &img,
        );
        assert_eq!(out, img);
    }

    #[test]
    fn radial_fringe_grows_away_from_center_at_fixed_dispersion() {
        let settings = Settings::default();
        let make_dot = |px, py| {
            image(81, 61, |x, y| {
                if x == px && y == py {
                    [1.0, 1.0, 1.0, 1.0]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                }
            })
        };
        let fringe_energy = |img: &Image| {
            render(settings, img)
                .pixels
                .iter()
                .map(|p| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]))
                .sum::<f32>()
        };
        let near = make_dot(45, 33);
        let far = make_dot(75, 55);
        let near_energy = fringe_energy(&near);
        let far_energy = fringe_energy(&far);
        assert!(
            far_energy > near_energy * 1.5,
            "near={near_energy} far={far_energy}"
        );
    }

    #[test]
    fn alpha_is_exact_for_valid_values() {
        let img = image(23, 17, |x, y| {
            [
                ((x * y) % 11) as f32 / 10.0,
                0.25,
                0.8,
                ((x + y) % 5) as f32 * 0.5 - 0.5,
            ]
        });
        let out = render(Settings::default(), &img);
        assert!(out
            .pixels
            .iter()
            .zip(&img.pixels)
            .all(|(p, q)| p[3] == q[3]));
    }

    #[test]
    fn partial_equals_full_crop() {
        let img = image(51, 39, |x, y| {
            [
                ((x * y) % 17) as f32 / 16.0,
                x as f32 / 50.0,
                y as f32 / 38.0,
                1.0,
            ]
        });
        let full = render(Settings::default(), &img);
        let region = Region {
            x: 9,
            y: 7,
            width: 23,
            height: 21,
        };
        assert_eq!(
            render_region(Settings::default(), &img, region),
            full.crop(region)
        );
    }

    #[test]
    fn hdr_and_nan_stay_finite() {
        let img = image(12, 9, |x, y| match (x + y) % 4 {
            0 => [f32::NAN, 2.0, -1.0, 1.0],
            1 => [f32::INFINITY, 0.5, 1.0e9, f32::NAN],
            2 => [f32::MAX, 8.0, 8.0, 1.0],
            _ => [0.3, f32::NEG_INFINITY, 0.7, 0.5],
        });
        let out = render(Settings::default(), &img);
        assert!(out.pixels.iter().flatten().all(|v| v.is_finite()));
        assert!(out.pixels.iter().all(|p| (0.0..=1.0).contains(&p[3])));
        assert!(out
            .pixels
            .iter()
            .any(|p| p[0] > 1.0 || p[1] > 1.0 || p[2] > 1.0));
    }

    #[test]
    fn transparent_hidden_color_does_not_bleed_into_visible_pixels() {
        let make = |hidden| {
            image(41, 21, |x, _| {
                if x == 20 {
                    [0.7, 0.3, 0.1, 1.0]
                } else if x < 20 {
                    [0.0, 0.0, 0.0, 0.0]
                } else {
                    [hidden, 1.0 - hidden, 0.5, 0.0]
                }
            })
        };
        let a = render(Settings::default(), &make(0.0));
        let b = render(Settings::default(), &make(1.0));
        for i in 0..a.pixels.len() {
            if a.pixels[i][3] > 0.0 {
                assert_eq!(a.pixels[i], b.pixels[i], "pixel {i}");
            }
        }
    }

    #[test]
    fn least_squares_recovers_uniform_rgb_at_full_dispersion() {
        let color = [0.18, 0.71, 0.42, 1.0];
        let img = image(29, 19, |_, _| color);
        let out = render(
            Settings {
                dispersion: MAX_DISPERSION,
                ..Settings::default()
            },
            &img,
        );
        for pixel in out.pixels {
            for (actual, expected) in pixel.into_iter().zip(color) {
                assert!((actual - expected).abs() < 1.0e-6);
            }
        }
    }
}
