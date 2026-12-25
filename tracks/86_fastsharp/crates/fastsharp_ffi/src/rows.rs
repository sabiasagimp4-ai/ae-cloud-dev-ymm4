use super::effect::{box_widths, Settings, LUMA, PASSTHROUGH_RADIUS, RESTART, RESTART_H};
use ae_plugin_kit::host_pixels::{from_bgra8, to_bgra8};
use ae_plugin_kit::parallel::{par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};

struct Frame<'a> {
    src: &'a [u8],
    stride: usize,
    w: usize,
    h: usize,
    simd: bool,
}
impl Frame<'_> {
    fn row(&self, y: usize) -> &[u8] {
        &self.src[y * self.stride..][..self.w * 4]
    }
    fn decode(&self, y: usize, rgb: &mut [f32]) {
        let src = self.row(y);
        let w = self.w;
        #[cfg(target_arch = "x86_64")]
        let done = if self.simd {
            unsafe { avx::decode(src, rgb, w) }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        for x in done..w {
            let p = from_bgra8(src[4 * x..][..4].try_into().unwrap());
            for c in 0..3 {
                rgb[c * w + x] = p[c];
            }
        }
    }
    fn finish(&self, y: usize, last: &mut Stage, s: Settings, row: &mut [u8]) {
        let w = self.w;
        let src = self.row(y);
        #[cfg(target_arch = "x86_64")]
        let done = if self.simd {
            if y % RESTART == 0 {
                unsafe { avx::finish::<false>(src, row, last, s, w, y, self.h) }
            } else {
                unsafe { avx::finish::<true>(src, row, last, s, w, y, self.h) }
            }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        if done > 0 && y % RESTART != 0 && done < w {
            let (a, b) = last.offsets(w, y, self.h);
            for c in 0..3 {
                for x in done..w {
                    let i = c * w + x;
                    last.sum[i] += last.ring[a + i] - last.ring[b + i];
                }
            }
        }
        let gate = |d: f32| if d.abs() > s.threshold { d } else { 0. };
        let lum = |v: [f32; 3]| LUMA[0] * v[0] + LUMA[1] * v[1] + LUMA[2] * v[2];
        for x in done..w {
            let mut p = from_bgra8(src[4 * x..][..4].try_into().unwrap());
            let b = std::array::from_fn(|c| last.sum[c * w + x] * last.inv);
            let dy = gate(lum([p[0], p[1], p[2]]) - lum(b));
            for c in 0..3 {
                p[c] += s.amount * if s.luma_only { dy } else { gate(p[c] - b[c]) };
            }
            row[4 * x..][..4].copy_from_slice(&to_bgra8(p));
        }
    }
}

fn horizontal(src: &[f32], dst: &mut [f32], r: usize, inv: f32) {
    assert_eq!(src.len(), dst.len());
    let w = src.len() / 3;
    let (red, gb) = src.split_at(w);
    let (green, blue) = gb.split_at(w);
    let (dr, gb) = dst.split_at_mut(w);
    let (dg, db) = gb.split_at_mut(w);
    for first in (0..w).step_by(RESTART_H) {
        let mut sum = [0.; 3];
        // Clamp only the two tails, preserving the ordered additions.
        let left = r.saturating_sub(first);
        let end = (first + r + 1).min(w);
        for _ in 0..left {
            sum[0] += red[0];
            sum[1] += green[0];
            sum[2] += blue[0];
        }
        for i in first.saturating_sub(r)..end {
            sum[0] += red[i];
            sum[1] += green[i];
            sum[2] += blue[i];
        }
        for _ in end..first + r + 1 {
            sum[0] += red[w - 1];
            sum[1] += green[w - 1];
            sum[2] += blue[w - 1];
        }
        dr[first] = sum[0] * inv;
        dg[first] = sum[1] * inv;
        db[first] = sum[2] * inv;
        let end = (first + RESTART_H).min(w);
        let lo = (first + 1).max(r + 1).min(end);
        let hi = w.saturating_sub(r).min(end).max(lo);

        macro_rules! slide {
            ($x:expr,$a:expr,$b:expr) => {{
                let (a, b) = ($a, $b);
                // All planes have width w. The interior excludes both clamped edges.
                unsafe {
                    sum[0] += *red.get_unchecked(a) - *red.get_unchecked(b);
                    sum[1] += *green.get_unchecked(a) - *green.get_unchecked(b);
                    sum[2] += *blue.get_unchecked(a) - *blue.get_unchecked(b);
                    *dr.get_unchecked_mut($x) = sum[0] * inv;
                    *dg.get_unchecked_mut($x) = sum[1] * inv;
                    *db.get_unchecked_mut($x) = sum[2] * inv;
                }
            }};
        }
        for x in first + 1..lo {
            slide!(x, (x + r).min(w - 1), 0);
        }
        for x in lo..hi {
            slide!(x, x + r, x - r - 1);
        }
        for x in hi..end {
            slide!(x, w - 1, x - r - 1);
        }
    }
}

struct Stage {
    r: usize,
    inv: f32,
    next: usize,
    loaded: usize,
    ring: Vec<f32>,
    sum: Vec<f32>,
}

impl Stage {
    fn offsets(&self, w: usize, y: usize, h: usize) -> (usize, usize) {
        let n = self.r * 2 + 2;
        let a = (y + self.r).min(h - 1) % n;
        let b = y.saturating_sub(self.r + 1) % n;
        (a * 3 * w, b * 3 * w)
    }
    fn new(width: usize, w: usize, first: usize) -> Self {
        let r = width / 2;
        Self {
            r,
            inv: 1. / width as f32,
            next: first,
            loaded: first.saturating_sub(r),
            ring: vec![0.; (width + 1) * w * 3],
            sum: vec![0.; w * 3],
        }
    }
}

// Start each halo at its own canonical restart.
fn advance(fuse: bool, stages: &mut [Stage], frame: &Frame, pending: &mut [f32], y: usize) {
    let (last, prev) = stages.split_last_mut().unwrap();
    let len = frame.w * 3;
    let r = last.r;
    let n = 2 * r + 2;
    while last.next <= y {
        let j = last.next;
        let bottom = (j + r).min(frame.h - 1);
        for sy in last.loaded..=bottom {
            if prev.is_empty() {
                frame.decode(sy, pending);
            } else {
                advance(false, prev, frame, pending, sy);
            }
            horizontal(pending, &mut last.ring[sy % n * len..][..len], r, last.inv);
        }
        last.loaded = bottom + 1;
        if j % RESTART == 0 {
            ae_plugin_kit::simd::with_avx2(|| {
                last.sum.fill(0.);
                for k in 0..=2 * r {
                    let sy = (j + k).saturating_sub(r).min(frame.h - 1);
                    for (s, v) in last.sum.iter_mut().zip(&last.ring[sy % n * len..][..len]) {
                        *s += v;
                    }
                }
                if !fuse && j == y {
                    for (p, &v) in pending.iter_mut().zip(&last.sum) {
                        *p = v * last.inv;
                    }
                }
            });
        } else if !fuse {
            // One extra slot retains the departing row.
            let a = &last.ring[bottom % n * len..][..len];
            let b = &last.ring[(j - 1).saturating_sub(r) % n * len..][..len];
            ae_plugin_kit::simd::with_avx2(|| {
                if j == y {
                    for (((s, a), b), v) in
                        last.sum.iter_mut().zip(a).zip(b).zip(pending.iter_mut())
                    {
                        *s += a - b;
                        *v = *s * last.inv;
                    }
                } else {
                    for ((s, a), b) in last.sum.iter_mut().zip(a).zip(b) {
                        *s += a - b;
                    }
                }
            });
        }
        last.next += 1;
    }
}

pub(super) fn render(
    s: Settings,
    src: &[u8],
    stride: usize,
    dst: &mut [u8],
    pitch: usize,
    w: usize,
    h: usize,
) {
    let s = s.sanitized();
    #[cfg(target_arch = "x86_64")]
    let simd = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    let frame = Frame {
        src,
        stride,
        w,
        h,
        simd,
    };
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    let widths = box_widths(s.radius);
    if s.amount == 0. || s.radius <= PASSTHROUGH_RADIUS || widths == [1; 3] {
        par_rows(dst, pitch, 64, workers, |y0, rows| {
            ae_plugin_kit::simd::with_avx2(|| {
                for (y, row) in (y0..h).zip(rows.chunks_mut(pitch)) {
                    for (p, q) in row.chunks_exact_mut(4).zip(frame.row(y).chunks_exact(4)) {
                        if q[3] == 0 {
                            p.fill(0);
                        } else {
                            p.copy_from_slice(q);
                        }
                    }
                }
            });
        });
        return;
    }
    let block = if widths[1] > 1 {
        h.div_ceil(workers * RESTART)
    } else {
        (h / workers / RESTART).max(1)
    } * RESTART;
    par_rows(dst, pitch, block, workers, |first, rows| {
        let mut y0 = first;
        let mut stages = Vec::with_capacity(3);
        for bw in widths.into_iter().rev().filter(|&x| x > 1) {
            stages.push(Stage::new(bw, w, y0));
            y0 = y0.saturating_sub(bw / 2) / RESTART * RESTART;
        }
        stages.reverse();
        let mut pending = vec![0.; w * 3];
        for (y, row) in (first..h).zip(rows.chunks_mut(pitch)) {
            advance(frame.simd && w >= 8, &mut stages, &frame, &mut pending, y);
            frame.finish(y, stages.last_mut().unwrap(), s, &mut row[..4 * w]);
        }
    });
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    fn unpack(px: __m256i) -> [__m256; 4] {
        let mask = _mm256_set1_epi32(255);
        let unit = |v| {
            _mm256_div_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(v, mask)),
                _mm256_set1_ps(255.),
            )
        };
        let mut rgb = [
            unit(_mm256_srli_epi32::<16>(px)),
            unit(_mm256_srli_epi32::<8>(px)),
            unit(px),
        ];
        let alpha = _mm256_srli_epi32::<24>(px);
        let a = if _mm256_testc_si256(alpha, mask) == 1 {
            _mm256_set1_ps(1.)
        } else {
            let a = unit(alpha);
            let keep = _mm256_cmp_ps::<_CMP_GT_OQ>(a, _mm256_setzero_ps());
            for v in &mut rgb {
                *v = _mm256_and_ps(keep, _mm256_div_ps(*v, a));
            }
            a
        };
        [rgb[0], rgb[1], rgb[2], a]
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decode(src: &[u8], dst: &mut [f32], w: usize) -> usize {
        let end = w / 8 * 8;
        for x in (0..end).step_by(8) {
            let px = unsafe { _mm256_loadu_si256(src[4 * x..4 * x + 32].as_ptr().cast()) };
            let colors = unpack(px);
            for c in 0..3 {
                unsafe { _mm256_storeu_ps(dst[c * w + x..][..8].as_mut_ptr(), colors[c]) };
            }
        }
        end
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn finish<const SLIDE: bool>(
        src: &[u8],
        dst: &mut [u8],
        last: &mut Stage,
        s: Settings,
        w: usize,
        y: usize,
        h: usize,
    ) -> usize {
        let (aoff, boff) = last.offsets(w, y, h);
        let end = w / 8 * 8;
        let f = _mm256_set1_ps;
        let lum = |v: [__m256; 3]| {
            _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(f(LUMA[0]), v[0]),
                    _mm256_mul_ps(f(LUMA[1]), v[1]),
                ),
                _mm256_mul_ps(f(LUMA[2]), v[2]),
            )
        };
        let gate = |d| {
            _mm256_and_ps(
                d,
                _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_andnot_ps(f(-0.), d), f(s.threshold)),
            )
        };
        // Validate complete planes once, including the two ring windows.
        assert!(src.len() >= 4 * w && dst.len() >= 4 * w && last.sum.len() >= 3 * w);
        assert!(!SLIDE || last.ring.len() >= aoff.max(boff) + 3 * w);
        for x in (0..end).step_by(8) {
            let px = unsafe { _mm256_loadu_si256(src.as_ptr().add(4 * x).cast()) };
            let [r, g, b, a] = unpack(px);
            let input = [r, g, b];
            let blur = std::array::from_fn(|c| {
                let i = c * w + x;
                let lane = unsafe { last.sum.as_mut_ptr().add(i) };
                let mut v = unsafe { _mm256_loadu_ps(lane) };
                if SLIDE {
                    let a = unsafe { _mm256_loadu_ps(last.ring.as_ptr().add(aoff + i)) };
                    let b = unsafe { _mm256_loadu_ps(last.ring.as_ptr().add(boff + i)) };
                    v = _mm256_add_ps(v, _mm256_sub_ps(a, b));
                    unsafe { _mm256_storeu_ps(lane, v) };
                }
                _mm256_mul_ps(v, f(last.inv))
            });
            let delta = if s.luma_only {
                [gate(_mm256_sub_ps(lum(input), lum(blur))); 3]
            } else {
                std::array::from_fn(|c| gate(_mm256_sub_ps(input[c], blur[c])))
            };
            let pack = |c: usize| {
                let v = _mm256_mul_ps(
                    _mm256_add_ps(input[c], _mm256_mul_ps(f(s.amount), delta[c])),
                    a,
                );
                let v = _mm256_min_ps(_mm256_max_ps(v, f(0.)), f(1.));
                _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(v, f(255.)), f(0.5)))
            };
            let result = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_slli_epi32::<16>(pack(0)),
                    _mm256_slli_epi32::<8>(pack(1)),
                ),
                _mm256_or_si256(pack(2), _mm256_and_si256(px, _mm256_set1_epi32(-16777216))),
            );
            unsafe {
                _mm256_storeu_si256(dst.as_mut_ptr().add(4 * x).cast(), result);
            }
        }
        end
    }
}
