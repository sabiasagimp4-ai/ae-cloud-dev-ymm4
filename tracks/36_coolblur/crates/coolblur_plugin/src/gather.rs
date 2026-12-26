//! The disc gather (CoolBlur_Core.h gather_channel + bilinear_channel): every
//! pixel averages the disc of its own radius. Small discs use every pixel
//! under them, larger ones a Vogel spiral with bilinear taps.
//!
//! Tap positions, weights and bilinear fractions are the same for all
//! channels and computed once. With AVX2 eight neighbouring pixels walk
//! through their taps together, each with its own radius; per pixel these are
//! the operations of [`gather_one`] in the same order, so the bits are the
//! same (the tests compare them).
//!
//! Designed in blood/effects/36_coolblur/gather.blood.

#![allow(clippy::too_many_arguments)]

use std::sync::atomic::{AtomicBool, Ordering};

use super::{clampf, clampi, edge_weight, par_for, par_rows, Patterns, SyncPtr, WeightedSample};

/// Tap boxes up to this many pixels are summed exactly.
const EXACT_AREA: i32 = 169;
/// The widest half axis of such a box (the other one is at least 1).
const EXACT_REACH: i32 = 27;
/// Room for a vector that starts at the last pixel of a row.
const TAIL: usize = 8;

/// floor() for |x| < 2^31 without the libm call (the baseline x86-64
/// target has no rounding instruction); exact.
#[inline(always)]
fn floor_i32(x: f32) -> i32 {
    let t = x as i32;
    if (t as f32) > x {
        t - 1
    } else {
        t
    }
}

/// ceil() for small positive values, exact (see `floor_i32`).
#[inline(always)]
fn ceil_i32(x: f32) -> i32 {
    let t = x as i32;
    if (t as f32) < x {
        t + 1
    } else {
        t
    }
}

fn all_finite(row: &[f32]) -> bool {
    ae_plugin_kit::simd::with_avx2(|| {
        row.iter()
            .fold(true, |all, v| all & (v.abs() < f32::INFINITY))
    })
}

/// The picture to gather from.
pub struct Field {
    w: usize,
    h: usize,
    repeat: bool,
    /// The pixels, and one of zeros for everything outside.
    pixels: Vec<[f32; 4]>,
    /// The same as planes that continue `mx`, `my` pixels past the frame.
    planes: [Vec<f32>; 4],
    stride: usize,
    mx: usize,
    my: usize,
    /// No infinity and no NaN.
    finite: bool,
}

impl Field {
    /// `reach`: the largest half axes of any disc. An empty plane is zero.
    pub fn new(
        src: [&[f32]; 4],
        (w, h): (usize, usize),
        repeat: bool,
        reach: (f32, f32),
        workers: usize,
    ) -> Self {
        use ae_plugin_kit::parallel::new_rows;
        let margin = |r: f32| ceil_i32(r.max(0.5).min(EXACT_REACH as f32)) as usize;
        let (mx, my) = (margin(reach.0), margin(reach.1));
        let stride = w + 2 * mx + TAIL;
        let rows = h + 2 * my;
        let finite = AtomicBool::new(true);
        // SAFETY (both): every element is written and none is read.
        let planes = src.map(|s| unsafe {
            let rows = if s.is_empty() { 0 } else { rows };
            new_rows(stride * rows, stride, 32, workers, |first, out| {
                for (i, out) in out.chunks_exact_mut(stride).enumerate() {
                    let y = (first + i) as isize - my as isize;
                    let inside = (0..h as isize).contains(&y);
                    if !inside && !repeat {
                        out.fill(0.0);
                        continue;
                    }
                    let y = y.clamp(0, h as isize - 1) as usize;
                    let row = &s[y * w..(y + 1) * w];
                    let edge = |v: f32| if repeat { v } else { 0.0 };
                    if !all_finite(row) {
                        finite.store(false, Ordering::Relaxed);
                    }
                    out[..mx].fill(edge(row[0]));
                    out[mx..mx + w].copy_from_slice(row);
                    out[mx + w..].fill(edge(row[w - 1]));
                }
            })
        });
        // With AVX2 only the Vogel path reads them.
        let (irx, iry) = (reach.0.max(0.5).ceil(), reach.1.max(0.5).ceil());
        let exact = (2.0 * irx + 1.0) * (2.0 * iry + 1.0) <= EXACT_AREA as f32;
        let len = if exact && ae_detmath::x4::available() {
            0
        } else {
            w * h
        };
        let mut pixels = unsafe {
            new_rows(len, w, 32, workers, |first, out| {
                let at = first * w;
                let [r, g, b, a] = src.map(|s| s.get(at..at + out.len()));
                let (r, g, b) = (r.unwrap(), g.unwrap(), b.unwrap());
                for (i, p) in out.iter_mut().enumerate() {
                    *p = [r[i], g[i], b[i], a.map_or(0.0, |a| a[i])];
                }
            })
        };
        pixels.push([0.0; 4]);
        Self {
            w,
            h,
            repeat,
            pixels,
            planes,
            stride,
            mx,
            my,
            finite: finite.into_inner(),
        }
    }

    fn fetch(&self, x: i32, y: i32) -> [f32; 4] {
        let (wi, hi) = (self.w as i32, self.h as i32);
        if self.repeat {
            let (x, y) = (clampi(x, 0, wi - 1), clampi(y, 0, hi - 1));
            self.pixels[y as usize * self.w + x as usize]
        } else if x < 0 || x >= wi || y < 0 || y >= hi {
            [0.0; 4] // out of bounds = 0; the weight still counts (fade)
        } else {
            self.pixels[y as usize * self.w + x as usize]
        }
    }
}

/// The exact path's tap list for one radius (offsets and weights in the
/// original's raster order, non-positive weights dropped), kept while the
/// radius repeats: along a row of a Linear band at angle 0, over a whole
/// Uniform frame.
#[derive(Default)]
pub struct TapCache {
    key: Option<(u32, u32)>,
    taps: Vec<(i32, i32, f32)>,
    wsum: f32,
}

impl TapCache {
    fn prepare(&mut self, rx: f32, ry: f32, edge: f32) {
        let key = Some((rx.to_bits(), ry.to_bits()));
        if self.key == key {
            return;
        }
        self.key = key;
        self.taps.clear();
        self.wsum = 0.0;
        let (irx, iry) = (ceil_i32(rx), ceil_i32(ry));
        let aa_scale = rx.min(ry);
        for dy in -iry..=iry {
            let ny = dy as f32 / ry;
            for dx in -irx..=irx {
                let nx = dx as f32 / rx;
                let rn2 = nx * nx + ny * ny;
                if rn2 > 1.0 {
                    continue;
                }
                let rn = rn2.sqrt();
                let aa = clampf((1.0 - rn) * aa_scale, 0.0, 1.0);
                let wgt = edge_weight(edge, rn, rn2) * aa;
                if wgt <= 0.0 {
                    continue;
                }
                self.taps.push((dx, dy, wgt));
                self.wsum += wgt;
            }
        }
    }
}

/// The half axes of a disc.
fn axes(radius: f32, srt: f32) -> (f32, f32) {
    ((radius / srt).max(0.5), (radius * srt).max(0.5))
}

/// The kind of disc.
#[derive(Clone, Copy)]
pub struct Shape<'a> {
    pub srt: f32,
    pub edge: f32,
    pub patterns: &'a Patterns,
    /// Forces the Vogel sample count (the bokeh-emphasis highlight gather,
    /// whose HLSL original always uses the quality tier).
    pub samples: Option<usize>,
}

impl<'a> Shape<'a> {
    /// The Vogel pattern for a radius: density by size.
    fn pattern(&self, radius: f32) -> (&'a [WeightedSample], f32) {
        self.patterns.get(self.samples.unwrap_or(if radius <= 16.0 {
            64
        } else if radius <= 40.0 {
            128
        } else {
            256
        }))
    }
}

/// Elliptic disc gather with edge-shaped weights, normalized by
/// their own sum (a constant image is exactly preserved).
pub fn gather_one(
    f: &Field,
    x: usize,
    y: usize,
    radius: f32,
    shape: &Shape,
    cache: &mut TapCache,
) -> [f32; 4] {
    let own = f.pixels[y * f.w + x];
    if radius < 0.5 {
        return own;
    }
    let (rx, ry) = axes(radius, shape.srt);
    let (xi, yi) = (x as i32, y as i32);
    let mut acc = [0.0f32; 4];
    let wsum;
    if (2 * ceil_i32(rx) + 1) * (2 * ceil_i32(ry) + 1) <= EXACT_AREA {
        cache.prepare(rx, ry, shape.edge);
        wsum = cache.wsum;
        for &(dx, dy, wgt) in &cache.taps {
            let v = f.fetch(xi + dx, yi + dy);
            for c in 0..4 {
                acc[c] += v[c] * wgt;
            }
        }
    } else {
        let (samples, sum) = shape.pattern(radius);
        wsum = sum;
        let cx = x as f32 + 0.5;
        let cy = y as f32 + 0.5;
        for s in samples {
            let gx = (cx + s.u * rx) - 0.5;
            let gy = (cy + s.v * ry) - 0.5;
            let (x0, y0) = (floor_i32(gx), floor_i32(gy));
            let tx = gx - x0 as f32;
            let ty = gy - y0 as f32;
            let (a, b) = (f.fetch(x0, y0), f.fetch(x0 + 1, y0));
            let (c, d) = (f.fetch(x0, y0 + 1), f.fetch(x0 + 1, y0 + 1));
            for i in 0..4 {
                let top = a[i] + (b[i] - a[i]) * tx;
                let bot = c[i] + (d[i] - c[i]) * tx;
                acc[i] += (top + (bot - top) * ty) * s.wgt;
            }
        }
    }
    if wsum > 0.0 {
        acc.map(|v| v / wsum)
    } else {
        own
    }
}

/// Summed-area count of the pixels with a non-zero R, G or B — the
/// highlight gather's early-out: a gather whose whole footprint box
/// reads zeros is exactly zero.
pub struct ZeroSat {
    w1: usize,
    s: Vec<u32>,
}

impl ZeroSat {
    pub fn new(rgb: [&[f32]; 3], w: usize, h: usize, workers: usize) -> Self {
        let w1 = w + 1;
        let mut s = vec![0u32; (h + 1) * w1];
        // Along the rows, then down the columns, in blocks of them.
        par_rows(&mut s[w1..], w1, 32, workers, |first, out| {
            for (i, out) in out.chunks_exact_mut(w1).enumerate() {
                let at = (first + i) * w;
                let [r, g, b] = rgb.map(|p| &p[at..at + w]);
                let mut run = 0u32;
                for x in 0..w {
                    run += ((r[x] != 0.0) | (g[x] != 0.0) | (b[x] != 0.0)) as u32;
                    out[x + 1] = run;
                }
            }
        });
        const BLOCK: usize = 256;
        let p = SyncPtr::new(&mut s);
        par_for(
            w1.div_ceil(BLOCK),
            workers,
            || (),
            |_, item| {
                let x = item * BLOCK;
                let n = BLOCK.min(w1 - x);
                for y in 1..=h {
                    // SAFETY: these columns belong to this item only.
                    let (above, row) =
                        unsafe { (p.slice((y - 1) * w1 + x, n), p.slice(y * w1 + x, n)) };
                    row.iter_mut().zip(above).for_each(|(v, a)| *v += *a);
                }
            },
        );
        Self { w1, s }
    }

    /// True when no pixel that the box of columns x0..=x1 and rows y0..=y1
    /// reads is non-zero; what is outside the frame reads its edge.
    fn empty(&self, (x0, x1): (i32, i32), (y0, y1): (i32, i32)) -> bool {
        let w1 = self.w1;
        let (w, h) = (w1 as i32 - 1, (self.s.len() / w1) as i32 - 1);
        let x0 = x0.clamp(0, w - 1) as usize;
        let y0 = y0.clamp(0, h - 1) as usize;
        let x1 = x1.clamp(0, w - 1) as usize + 1;
        let y1 = y1.clamp(0, h - 1) as usize + 1;
        let s = &self.s;
        s[y1 * w1 + x1] + s[y0 * w1 + x0] == s[y0 * w1 + x1] + s[y1 * w1 + x0]
    }
}

/// Gathers a row: `out[c][x]` for the channels `c` in `channels`. Where
/// `radius[x]` is negative nobody wants the result, and it is anything.
/// `zeros` tells where only zeros are read.
pub fn gather_row(
    f: &Field,
    y: usize,
    radius: &[f32],
    shape: &Shape,
    channels: &[usize],
    zeros: Option<&ZeroSat>,
    cache: &mut TapCache,
    out: &mut [Vec<f32>; 4],
) {
    assert!(radius.len() == f.w && y < f.h);
    assert!(channels.iter().all(|&c| out[c].len() == f.w));
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature was checked above, the lengths too.
        return unsafe { x86::gather_row(f, y, radius, shape, channels, zeros, cache, out) };
    }
    for (x, &r) in radius.iter().enumerate() {
        let v = if r >= 0.0 && !unlit(zeros, x as i32, x as i32, y as i32, r, shape.srt) {
            gather_one(f, x, y, r, shape, cache)
        } else {
            [0.0; 4]
        };
        for &c in channels {
            out[c][x] = v[c];
        }
    }
}

/// Whether discs up to `radius` around the pixels x0..=x1 of row `y` read
/// zeros only.
fn unlit(zeros: Option<&ZeroSat>, x0: i32, x1: i32, y: i32, radius: f32, srt: f32) -> bool {
    zeros.is_some_and(|z| {
        let (rx, ry) = axes(radius, srt);
        let bx = ceil_i32(rx * 1.01) + 2;
        let by = ceil_i32(ry * 1.01) + 2;
        z.empty((x0 - bx, x1 + bx), (y - by, y + by))
    })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use ae_detmath::x4::avx2::exp;
    use ae_plugin_kit::imaging::avx2::in_f64;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn set(v: f32) -> __m256 {
        _mm256_set1_ps(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn array(v: __m256) -> [f32; 8] {
        let mut a = [0.0; 8];
        // SAFETY: eight values.
        unsafe { _mm256_storeu_ps(a.as_mut_ptr(), v) };
        a
    }

    /// `v / wsum`, or the pixel itself without any weight.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn normalised(v: __m256, wsum: __m256, own: __m256) -> __m256 {
        let some = _mm256_cmp_ps::<_CMP_GT_OQ>(wsum, _mm256_setzero_ps());
        _mm256_blendv_ps(own, _mm256_div_ps(v, wsum), some)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn gather_row(
        f: &Field,
        y: usize,
        radius: &[f32],
        shape: &Shape,
        channels: &[usize],
        zeros: Option<&ZeroSat>,
        cache: &mut TapCache,
        out: &mut [Vec<f32>; 4],
    ) {
        let w = f.w;
        let r0 = radius[0];
        if zeros.is_none() && r0 >= 0.5 && radius.iter().all(|r| r.to_bits() == r0.to_bits()) {
            let (rx, ry) = axes(r0, shape.srt);
            if (2 * ceil_i32(rx) + 1) * (2 * ceil_i32(ry) + 1) <= EXACT_AREA {
                cache.prepare(rx, ry, shape.edge);
                for &c in channels {
                    exact_run(f, c, y, cache, &mut out[c]);
                }
                return;
            }
        }
        let mut next = 0;
        while next < w {
            let x = next;
            next += 8;
            if zeros.is_none()
                && x + 16 <= w
                && exact_sixteen(f, x, y, radius, shape, channels, out)
            {
                next += 8;
                continue;
            }
            // Lanes past the end: no disc.
            let mut r = [-1.0f32; 8];
            let n = (w - x).min(8);
            r[..n].copy_from_slice(&radius[x..x + n]);
            let top = r.iter().fold(-1.0f32, |m, &r| m.max(r));
            let mut v = [_mm256_setzero_ps(); 4];
            let x7 = (x + n - 1) as i32;
            if top >= 0.0 && !unlit(zeros, x as i32, x7, y as i32, top, shape.srt) {
                gather_eight(f, x, y, &r, shape, channels, zeros, &mut v);
            }
            for &c in channels {
                let v = array(v[c]);
                out[c][x..x + n].copy_from_slice(&v[..n]);
            }
        }
    }

    /// Sixteen pixels if they all take the exact path; else `false`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn exact_sixteen(
        f: &Field,
        x: usize,
        y: usize,
        radius: &[f32],
        shape: &Shape,
        channels: &[usize],
        out: &mut [Vec<f32>; 4],
    ) -> bool {
        let r = &radius[x..x + 16];
        let hi = r.iter().fold(r[0], |m, &r| if r > m { r } else { m });
        let (rx, ry) = axes(hi, shape.srt);
        let (irx, iry) = (ceil_i32(rx), ceil_i32(ry));
        let r = [0, 8].map(|i| _mm256_loadu_ps(r.as_ptr().add(i)));
        let discs = r.map(|r| _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(r, set(0.5))));
        if discs != [0xff; 2] || (2 * irx + 1) * (2 * iry + 1) > EXACT_AREA {
            return false;
        }
        let half = set(0.5);
        let rx = r.map(|r| _mm256_max_ps(_mm256_div_ps(r, set(shape.srt)), half));
        let ry = r.map(|r| _mm256_max_ps(_mm256_mul_ps(r, set(shape.srt)), half));
        let mut v = [[_mm256_setzero_ps(); 4]; 2];
        for &c in channels {
            let at = f.planes[c].as_ptr().add((y + f.my) * f.stride + f.mx + x);
            (v[0][c], v[1][c]) = (_mm256_loadu_ps(at), _mm256_loadu_ps(at.add(8)));
        }
        let all = [_mm256_castsi256_ps(_mm256_set1_epi32(-1)); 2];
        exact_taps::<2>(
            f,
            x,
            y,
            rx,
            ry,
            (irx, iry),
            all,
            shape.edge,
            channels,
            &mut v,
        );
        for &c in channels {
            let to = out[c][x..x + 16].as_mut_ptr();
            _mm256_storeu_ps(to, v[0][c]);
            _mm256_storeu_ps(to.add(8), v[1][c]);
        }
        true
    }

    /// The exact path of a row with one radius.
    #[target_feature(enable = "avx2")]
    unsafe fn exact_run(f: &Field, c: usize, y: usize, cache: &TapCache, out: &mut [f32]) {
        let plane = &f.planes[c];
        assert!(cache.taps.iter().all(|&(dx, dy, _)| {
            dx.unsigned_abs() as usize <= f.mx && dy.unsigned_abs() as usize <= f.my
        }));
        let row = plane.as_ptr().add((y + f.my) * f.stride + f.mx);
        let wsum = set(cache.wsum);
        let w = out.len();
        let mut x = 0;
        while x < w {
            // Four vectors while the padded rows have them.
            let n = if x + 32 <= w + TAIL { 4 } else { 1 };
            let mut acc = [_mm256_setzero_ps(); 4];
            for &(dx, dy, wgt) in &cache.taps {
                let p = row.offset(dy as isize * f.stride as isize + dx as isize + x as isize);
                let wgt = set(wgt);
                if n == 4 {
                    for (i, a) in acc.iter_mut().enumerate() {
                        let v = _mm256_loadu_ps(p.add(8 * i));
                        *a = _mm256_add_ps(*a, _mm256_mul_ps(v, wgt));
                    }
                } else {
                    acc[0] = _mm256_add_ps(acc[0], _mm256_mul_ps(_mm256_loadu_ps(p), wgt));
                }
            }
            for (i, a) in acc.into_iter().take(n).enumerate() {
                let at = x + 8 * i;
                if at >= w {
                    break;
                }
                let own = _mm256_loadu_ps(row.add(at));
                let v = array(normalised(a, wsum, own));
                let k = (w - at).min(8);
                out[at..at + k].copy_from_slice(&v[..k]);
            }
            x += 8 * n;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_eight(
        f: &Field,
        x: usize,
        y: usize,
        r: &[f32; 8],
        shape: &Shape,
        channels: &[usize],
        zeros: Option<&ZeroSat>,
        out: &mut [__m256; 4],
    ) {
        let mut own = [_mm256_setzero_ps(); 4];
        for &c in channels {
            let at = (y + f.my) * f.stride + f.mx + x;
            own[c] = _mm256_loadu_ps(f.planes[c].as_ptr().add(at));
            out[c] = own[c];
        }
        // Which lanes take which path.
        let (mut exact, mut vogel) = ([0i32; 8], [0i32; 8]);
        let (mut irx, mut iry) = (0, 0);
        let (mut any_exact, mut any_vogel) = (false, false);
        // A lane that is not concerned gets a radius that is harmless.
        let (mut rx, mut ry) = ([0.5f32; 8], [0.5f32; 8]);
        for i in 0..8 {
            if r[i] >= 0.5 {
                (rx[i], ry[i]) = axes(r[i], shape.srt);
                let (ix, iy) = (ceil_i32(rx[i]), ceil_i32(ry[i]));
                if (2 * ix + 1) * (2 * iy + 1) <= EXACT_AREA {
                    exact[i] = -1;
                    any_exact = true;
                    (irx, iry) = (irx.max(ix), iry.max(iy));
                } else {
                    vogel[i] = -1;
                    any_vogel = true;
                }
            }
        }
        let (vrx, vry) = (_mm256_loadu_ps(rx.as_ptr()), _mm256_loadu_ps(ry.as_ptr()));
        if any_exact {
            let m = _mm256_loadu_ps(exact.as_ptr().cast());
            let mut v = own;
            let v1 = std::slice::from_mut(&mut v).try_into().expect("one");
            exact_taps::<1>(
                f,
                x,
                y,
                [vrx],
                [vry],
                (irx, iry),
                [m],
                shape.edge,
                channels,
                v1,
            );
            for &c in channels {
                out[c] = _mm256_blendv_ps(out[c], v[c], m);
            }
        }
        while any_vogel {
            // The lanes with the pattern of the first one left.
            let i = vogel.iter().position(|&m| m != 0).expect("some lane");
            let (samples, wsum) = shape.pattern(r[i]);
            let mut now = [0i32; 8];
            for k in 0..8 {
                if vogel[k] != 0 && std::ptr::eq(shape.pattern(r[k]).0, samples) {
                    now[k] = -1;
                    vogel[k] = 0;
                }
            }
            let m = _mm256_loadu_ps(now.as_ptr().cast());
            // The others stay out of the way at the first one's radius.
            let brx = _mm256_blendv_ps(set(rx[i]), vrx, m);
            let bry = _mm256_blendv_ps(set(ry[i]), vry, m);
            let v = vogel_eight(f, x, y, brx, bry, samples, zeros);
            for &c in channels {
                let v = normalised(v[c], set(wsum), own[c]);
                out[c] = _mm256_blendv_ps(out[c], v, m);
            }
            any_vogel = vogel.iter().any(|&m| m != 0);
        }
    }

    /// The exact path for `G` times eight radii. The box of the largest serves
    /// all: the taps outside a disc are masked anyway. `out` holds the pixels
    /// themselves before.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn exact_taps<const G: usize>(
        f: &Field,
        x: usize,
        y: usize,
        rx: [__m256; G],
        ry: [__m256; G],
        (irx, iry): (i32, i32),
        lanes: [__m256; G],
        edge: f32,
        channels: &[usize],
        out: &mut [[__m256; 4]; G],
    ) {
        assert!(irx as usize <= f.mx && iry as usize <= f.my);
        assert!((2 * irx + 1) * (2 * iry + 1) <= EXACT_AREA);
        let (zero, one) = (_mm256_setzero_ps(), set(1.0));
        // The weights of a quadrant, and which lanes have one; the taps of a
        // row reach as far as any lane has a weight.
        let side = irx as usize + 1;
        let mut taps = Taps {
            weights: [[[zero; 2]; G]; 64],
            side,
            rows: iry as usize + 1,
            ends: [-1; EXACT_REACH as usize + 1],
        };
        for g in 0..G {
            let aa_scale = _mm256_min_ps(rx[g], ry[g]);
            let mut nx2 = [zero; EXACT_REACH as usize + 1];
            for dx in 0..side {
                let nx = _mm256_div_ps(set(dx as f32), rx[g]);
                nx2[dx] = _mm256_mul_ps(nx, nx);
            }
            for dy in 0..taps.rows {
                let ny = _mm256_div_ps(set(dy as f32), ry[g]);
                let ny2 = _mm256_mul_ps(ny, ny);
                for dx in 0..side {
                    let rn2 = _mm256_add_ps(nx2[dx], ny2);
                    let inside = _mm256_cmp_ps::<_CMP_LE_OQ>(rn2, one);
                    let inside = _mm256_and_ps(inside, lanes[g]);
                    if _mm256_testz_ps(inside, inside) != 0 {
                        // The rest of the row is farther out.
                        break;
                    }
                    let rn = _mm256_sqrt_ps(rn2);
                    let aa = _mm256_mul_ps(_mm256_sub_ps(one, rn), aa_scale);
                    let aa = _mm256_min_ps(_mm256_max_ps(aa, zero), one);
                    let wgt = _mm256_mul_ps(edge_weight8(edge, rn, rn2), aa);
                    let counts = _mm256_cmp_ps::<_CMP_GT_OQ>(wgt, zero);
                    let counts = _mm256_and_ps(inside, counts);
                    if _mm256_testz_ps(counts, counts) == 0 {
                        taps.ends[dy] = taps.ends[dy].max(dx as isize);
                        taps.weights[dy * side + dx][g] = [_mm256_and_ps(wgt, counts), counts];
                    }
                }
            }
        }
        let at = |c: usize| f.planes[c].as_ptr().add((y + f.my) * f.stride + f.mx + x);
        // Two channels at a time.
        let mut wsum = [zero; G];
        for pair in channels.chunks(2) {
            let sums = match *pair {
                [a, b] => taps.sums::<2, 3>([at(a), at(b)], f),
                _ => {
                    let s = taps.sums::<1, 2>([at(pair[0])], f);
                    s.map(|[w, v]| [w, v, zero])
                }
            };
            for g in 0..G {
                wsum[g] = sums[g][0];
                for (i, &c) in pair.iter().enumerate() {
                    out[g][c] = normalised(sums[g][i + 1], wsum[g], out[g][c]);
                }
            }
        }
    }

    /// The taps of a quadrant of a disc, for `G` times eight radii.
    struct Taps<const G: usize> {
        /// Weight and mask by `dy * side + dx`.
        weights: [[[__m256; 2]; G]; 64],
        side: usize,
        rows: usize,
        /// The last `dx` of each `dy` with a weight in any lane.
        ends: [isize; EXACT_REACH as usize + 1],
    }

    impl<const G: usize> Taps<G> {
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn sums<const N: usize, const M: usize>(
            &self,
            at: [*const f32; N],
            f: &Field,
        ) -> [[__m256; M]; G] {
            // Adding a zero for a tap that does not count changes nothing: the
            // sums start at +0. Only infinities and NaN need the mask.
            if f.finite {
                self.masked::<N, M, false>(at, f.stride)
            } else {
                self.masked::<N, M, true>(at, f.stride)
            }
        }

        /// The sums, in raster order, of the weights and of the weighted
        /// pixels around `at` in `N` planes. Several sums at a time, as each
        /// has to wait for its last addition.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn masked<const N: usize, const M: usize, const MASK: bool>(
            &self,
            at: [*const f32; N],
            stride: usize,
        ) -> [[__m256; M]; G] {
            let mut sums = [[_mm256_setzero_ps(); M]; G];
            let iry = self.rows as isize - 1;
            for dy in -iry..=iry {
                let row = at.map(|p| p.offset(dy * stride as isize));
                let dy = dy.unsigned_abs();
                let (first, end) = (dy * self.side, self.ends[dy]);
                for dx in -end..=end {
                    let taps = self.weights.get_unchecked(first + dx.unsigned_abs());
                    for g in 0..G {
                        let [wgt, counts] = taps[g];
                        sums[g][0] = _mm256_add_ps(sums[g][0], wgt);
                        for i in 0..N {
                            let v = _mm256_loadu_ps(row[i].offset(dx + 8 * g as isize));
                            let mut v = _mm256_mul_ps(v, wgt);
                            if MASK {
                                v = _mm256_and_ps(v, counts);
                            }
                            sums[g][i + 1] = _mm256_add_ps(sums[g][i + 1], v);
                        }
                    }
                }
            }
            sums
        }
    }

    /// `edge_weight`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn edge_weight8(edge: f32, rn: __m256, rn2: __m256) -> __m256 {
        if edge == 0.0 {
            return set(1.0);
        }
        if edge > 0.0 {
            let p = _mm256_mul_ps(_mm256_mul_ps(set(0.85), rn), rn2);
            let p = _mm256_mul_ps(set(edge), _mm256_add_ps(set(0.15), p));
            return _mm256_add_ps(set(1.0 - edge), p);
        }
        let x = _mm256_mul_ps(_mm256_xor_ps(rn2, set(-0.0)), set(2.0));
        let e = in_f64(x, |x| exp(x));
        _mm256_sub_ps(set(1.0 + edge), _mm256_mul_ps(set(edge), e))
    }

    /// The weighted sums of the Vogel path for eight radii.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn vogel_eight(
        f: &Field,
        x: usize,
        y: usize,
        rx: __m256,
        ry: __m256,
        samples: &[WeightedSample],
        zeros: Option<&ZeroSat>,
    ) -> [__m256; 4] {
        let half = set(0.5);
        let steps = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let cx = _mm256_add_ps(_mm256_add_ps(set(x as f32), steps), half);
        let cy = set(y as f32 + 0.5);
        let range = |v: __m256| {
            let a = array(v);
            a.iter()
                .fold((a[0], a[0]), |(l, h), &v| (l.min(v), h.max(v)))
        };
        let ((rx0, rx1), (ry0, ry1)) = (range(rx), range(ry));
        let ones = _mm256_set1_epi32(1);
        let zero = _mm256_setzero_si256();
        let (wi, hi) = (_mm256_set1_epi32(f.w as i32), _mm256_set1_epi32(f.h as i32));
        let (wm, hm) = (_mm256_sub_epi32(wi, ones), _mm256_sub_epi32(hi, ones));
        let outside = _mm256_set1_epi32((f.w * f.h) as i32);
        assert_eq!(f.pixels.len(), f.w * f.h + 1);
        let pixels = f.pixels.as_ptr();
        // Pixels (0, 4), (1, 5), (2, 6), (3, 7).
        let mut acc = [_mm256_setzero_ps(); 4];
        for s in samples {
            if let Some(z) = zeros {
                // The bounds of the eight samples, a pixel wider.
                let span = |c: f32, more: f32, k: f32, r0: f32, r1: f32| {
                    let (a, b) = (k * r0, k * r1);
                    ((c + a.min(b)) as i32 - 2, (c + more + a.max(b)) as i32 + 2)
                };
                let xs = span(x as f32, 7.0, s.u, rx0, rx1);
                let ys = span(y as f32, 0.0, s.v, ry0, ry1);
                if z.empty(xs, ys) {
                    continue;
                }
            }
            let gx = _mm256_sub_ps(_mm256_add_ps(cx, _mm256_mul_ps(set(s.u), rx)), half);
            let gy = _mm256_sub_ps(_mm256_add_ps(cy, _mm256_mul_ps(set(s.v), ry)), half);
            let (fx, fy) = (_mm256_floor_ps(gx), _mm256_floor_ps(gy));
            let (tx, ty) = (_mm256_sub_ps(gx, fx), _mm256_sub_ps(gy, fy));
            let (x0, y0) = (_mm256_cvttps_epi32(fx), _mm256_cvttps_epi32(fy));
            let (x1, y1) = (_mm256_add_epi32(x0, ones), _mm256_add_epi32(y0, ones));
            let cxs = |v: __m256i| _mm256_min_epi32(_mm256_max_epi32(v, zero), wm);
            let cys = |v: __m256i| _mm256_min_epi32(_mm256_max_epi32(v, zero), hm);
            let (kx0, kx1, ky0, ky1) = (cxs(x0), cxs(x1), cys(y0), cys(y1));
            let (r0, r1) = (_mm256_mullo_epi32(ky0, wi), _mm256_mullo_epi32(ky1, wi));
            let mut at = [
                _mm256_add_epi32(r0, kx0),
                _mm256_add_epi32(r0, kx1),
                _mm256_add_epi32(r1, kx0),
                _mm256_add_epi32(r1, kx1),
            ];
            if !f.repeat {
                let ix0 = _mm256_cmpeq_epi32(kx0, x0);
                let ix1 = _mm256_cmpeq_epi32(kx1, x1);
                let iy0 = _mm256_cmpeq_epi32(ky0, y0);
                let iy1 = _mm256_cmpeq_epi32(ky1, y1);
                let ins = [
                    _mm256_and_si256(ix0, iy0),
                    _mm256_and_si256(ix1, iy0),
                    _mm256_and_si256(ix0, iy1),
                    _mm256_and_si256(ix1, iy1),
                ];
                for (a, i) in at.iter_mut().zip(ins) {
                    *a = _mm256_blendv_epi8(outside, *a, i);
                }
            }
            let mut idx = [[0i32; 8]; 4];
            for (i, a) in idx.iter_mut().zip(at) {
                _mm256_storeu_si256(i.as_mut_ptr().cast(), a);
            }
            let wgt = set(s.wgt);
            macro_rules! pair {
                ($i:literal, $all:literal) => {
                    let two = |c: usize| {
                        let lo = _mm_loadu_ps(pixels.add(idx[c][$i] as usize).cast());
                        let hi = _mm_loadu_ps(pixels.add(idx[c][$i + 4] as usize).cast());
                        _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi)
                    };
                    let (a, b, c, d) = (two(0), two(1), two(2), two(3));
                    let tx = _mm256_permute_ps::<$all>(tx);
                    let ty = _mm256_permute_ps::<$all>(ty);
                    let top = _mm256_add_ps(a, _mm256_mul_ps(_mm256_sub_ps(b, a), tx));
                    let bot = _mm256_add_ps(c, _mm256_mul_ps(_mm256_sub_ps(d, c), tx));
                    let v = _mm256_add_ps(top, _mm256_mul_ps(_mm256_sub_ps(bot, top), ty));
                    acc[$i] = _mm256_add_ps(acc[$i], _mm256_mul_ps(v, wgt));
                };
            }
            pair!(0, 0x00);
            pair!(1, 0x55);
            pair!(2, 0xaa);
            pair!(3, 0xff);
        }
        let ab0 = _mm256_unpacklo_ps(acc[0], acc[1]);
        let ab1 = _mm256_unpackhi_ps(acc[0], acc[1]);
        let cd0 = _mm256_unpacklo_ps(acc[2], acc[3]);
        let cd1 = _mm256_unpackhi_ps(acc[2], acc[3]);
        [
            _mm256_shuffle_ps::<0x44>(ab0, cd0),
            _mm256_shuffle_ps::<0xee>(ab0, cd0),
            _mm256_shuffle_ps::<0x44>(ab1, cd1),
            _mm256_shuffle_ps::<0xee>(ab1, cd1),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every path of the row gather gives what [`gather_one`] gives.
    #[test]
    fn rows_have_the_bits_of_single_pixels() {
        let mut rng = ae_detmath::SplitMix64::new(3);
        for (w, h) in [(1usize, 1usize), (7, 5), (45, 9)] {
            let mut planes: Vec<Vec<f32>> = (0..4)
                .map(|_| (0..w * h).map(|_| rng.next_f64() as f32).collect())
                .collect();
            for bad in [0.5, f32::NAN, f32::INFINITY] {
                planes[2][w * h / 2] = bad;
                let src = [0, 1, 2, 3].map(|c| &planes[c][..]);
                for (edge, srt, repeat) in [(0.0, 1.0, true), (0.7, 1.3, false), (-0.6, 0.8, true)]
                {
                    let patterns = Patterns::new(edge);
                    for samples in [None, Some(128)] {
                        let shape = Shape {
                            srt,
                            edge,
                            patterns: &patterns,
                            samples,
                        };
                        let reach = (45.0 / srt, 45.0 * srt);
                        let f = Field::new(src, (w, h), repeat, reach, 1);
                        for (lo, span) in [(4.0, 0.0), (0.0, 6.5), (5.0, 40.0)] {
                            let radius: Vec<f32> =
                                (0..w).map(|_| lo + span * rng.next_f64() as f32).collect();
                            let mut out: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0; w]);
                            let mut cache = TapCache::default();
                            let y = h / 2;
                            gather_row(
                                &f,
                                y,
                                &radius,
                                &shape,
                                &[0, 1, 2, 3],
                                None,
                                &mut cache,
                                &mut out,
                            );
                            for x in 0..w {
                                let v = gather_one(&f, x, y, radius[x], &shape, &mut cache);
                                for c in 0..4 {
                                    let same = |a: f32, b: f32| {
                                        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
                                    };
                                    assert!(same(out[c][x], v[c]), "{w}x{h} {x} {c}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
