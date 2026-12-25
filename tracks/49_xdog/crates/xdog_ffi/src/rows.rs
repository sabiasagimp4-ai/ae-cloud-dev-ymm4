use super::effect::{self, Settings, ALPHA_EPSILON};
use ae_plugin_kit::{
    host_pixels::{from_bgra8, to_bgra8},
    parallel::{par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS},
    simd::with_avx2,
};

struct Blur<'a> {
    k: &'a [f32],
    ring: Vec<f32>,
    row: Vec<f32>,
    second: Vec<f32>,
    slots: usize,
}
impl<'a> Blur<'a> {
    fn new(k: &'a [f32], w: usize, slots: usize) -> Self {
        Self {
            k,
            // Offset consecutive rows by one cache line.
            ring: vec![0.; slots * (w + 16)],
            row: vec![0.; w],
            second: vec![0.; w],
            slots,
        }
    }
    fn push(&mut self, y: usize, src: &[f32]) {
        let w = self.row.len();
        let dst = &mut self.ring[y % self.slots * (w + 16)..][..w];
        #[cfg(target_arch = "x86_64")]
        let start = if std::is_x86_feature_detected!("avx2") {
            unsafe { effect::convolve(src, self.k, dst) }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let start = 0;
        for (x, v) in dst.iter_mut().enumerate().skip(start) {
            *v = 0.;
            for (i, &weight) in self.k.iter().enumerate() {
                *v += weight * src[x + i];
            }
        }
    }
    fn vertical(&mut self, y: usize, h: usize) {
        let w = self.row.len();
        self.row.fill(0.);
        with_avx2(|| {
            for (j, &weight) in self.k.iter().enumerate() {
                let sy = (y + j).saturating_sub(self.k.len() / 2).min(h - 1);
                let line = &self.ring[sy % self.slots * (w + 16)..][..w];
                for (a, v) in self.row.iter_mut().zip(line) {
                    *a += weight * v;
                }
            }
        });
    }
}

fn luma(src: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    let start = if std::is_x86_feature_detected!("avx2") {
        unsafe { avx::luma(src, dst) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let start = 0;
    for (p, out) in src.chunks_exact(4).zip(dst).skip(start) {
        let [r, g, b, a] = from_bgra8(p.try_into().unwrap());
        *out = if a > ALPHA_EPSILON {
            0.2126 * r + 0.7152 * g + 0.0722 * b
        } else {
            0.
        };
    }
}

fn finish(s: Settings, src: &[u8], dst: &mut [u8], small: &[f32], large: &[f32]) {
    let amount = (s.amount / 100.) as f32;
    let tau = (s.tau / 100.) as f32;
    let epsilon = (s.epsilon / 100.) as f32;
    let opacity = (s.paper_opacity / 100.) as f32;
    let paper = s.paper_color.map(|v| v * opacity);
    #[cfg(target_arch = "x86_64")]
    let start = if std::is_x86_feature_detected!("avx2") {
        unsafe { avx::finish(s, src, dst, small, large) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let start = 0;
    for x in start..small.len() {
        let response = (1. + tau) * small[x] - tau * large[x];
        let ink = 1. - effect::threshold(response, epsilon, s.phi);
        let rgb: [f32; 3] = std::array::from_fn(|c| s.ink_color[c] * ink + paper[c] * (1. - ink));
        let a = (ink + opacity * (1. - ink)).clamp(0., 1.);
        let orig = if amount < 1. {
            from_bgra8(src[4 * x..][..4].try_into().unwrap())
        } else {
            [0.; 4]
        };
        let result = effect::composite([rgb[0], rgb[1], rgb[2], a], orig, amount);
        dst[4 * x..][..4].copy_from_slice(&to_bgra8(result));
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
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
    let input = |y: usize| &src[y * stride..][..w * 4];
    if s.amount == 0. {
        par_rows(dst, pitch, 64, workers, |y0, rows| {
            with_avx2(|| {
                for (y, row) in (y0..h).zip(rows.chunks_mut(pitch)) {
                    for (p, q) in row.chunks_exact_mut(4).zip(input(y).chunks_exact(4)) {
                        if q[3] == 0 {
                            p.fill(0);
                        } else {
                            p.copy_from_slice(q);
                        }
                    }
                }
            })
        });
        return;
    }
    let (k1, r1) = effect::kernel(s.sigma);
    let (k2, r2) = effect::kernel(s.sigma * effect::K);
    par_rows(dst, pitch, h.div_ceil(workers), workers, |first, rows| {
        // The narrow filter is fed early, so retain the larger halo in both rings.
        #[cfg(target_arch = "x86_64")]
        let pair = std::is_x86_feature_detected!("avx2") && w >= 32;
        #[cfg(not(target_arch = "x86_64"))]
        let pair = false;
        let slots = k2.len() + usize::from(pair);
        let mut narrow = Blur::new(&k1, w, slots);
        let mut wide = Blur::new(&k2, w, slots);
        let mut padded = vec![0.; w + 2 * r2];
        let mut next = first.saturating_sub(r2);
        for (y, row) in (first..h).zip(rows.chunks_mut(pitch)) {
            if pair && (y - first) % 2 == 1 {
                finish(s, input(y), &mut row[..4 * w], &narrow.second, &wide.second);
                continue;
            }
            while next <= (y + r2 + usize::from(pair)).min(h - 1) {
                luma(input(next), &mut padded[r2..][..w]);
                let (left, right) = (padded[r2], padded[r2 + w - 1]);
                padded[..r2].fill(left);
                padded[r2 + w..].fill(right);
                narrow.push(next, &padded[r2 - r1..]);
                wide.push(next, &padded);
                next += 1;
            }
            if pair {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    avx::two(&mut narrow, y, h);
                    avx::two(&mut wide, y, h);
                }
            } else {
                narrow.vertical(y, h);
                wide.vertical(y, h);
            }
            finish(s, input(y), &mut row[..4 * w], &narrow.row, &wide.row);
        }
    });
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::*;
    use ae_plugin_kit::host_pixels::lanes;
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2")]
    pub(super) fn luma(src: &[u8], dst: &mut [f32]) -> usize {
        let end = dst.len() / 8 * 8;
        let f = _mm256_set1_ps;
        for x in (0..end).step_by(8) {
            let [r, g, b, _] = lanes::decode(&src[4 * x..]);
            let y = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(f(0.2126), r), _mm256_mul_ps(f(0.7152), g)),
                _mm256_mul_ps(f(0.0722), b),
            );
            unsafe { _mm256_storeu_ps(dst[x..][..8].as_mut_ptr(), y) };
        }
        end
    }

    #[target_feature(enable = "avx2")]
    fn curve(x: __m128, bound: f32) -> __m128 {
        // Below the bound, the f32 ratio or the final gray byte is saturated.
        let saturated = _mm_cmple_ps(x, _mm_set1_ps(bound));
        if _mm_movemask_ps(_mm_or_ps(saturated, _mm_cmpeq_ps(x, _mm_setzero_ps()))) == 15 {
            return _mm_and_ps(saturated, _mm_set1_ps(-1.));
        }
        let e = ae_detmath::x4::avx2::exp(_mm256_mul_pd(_mm256_set1_pd(2.), _mm256_cvtps_pd(x)));
        let one = _mm256_set1_pd(1.);
        _mm256_cvtpd_ps(_mm256_div_pd(_mm256_sub_pd(e, one), _mm256_add_pd(e, one)))
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn finish(
        s: Settings,
        src: &[u8],
        dst: &mut [u8],
        small: &[f32],
        large: &[f32],
    ) -> usize {
        let end = small.len() / 8 * 8;
        let f = _mm256_set1_ps;
        let tau = (s.tau / 100.) as f32;
        let epsilon = f((s.epsilon / 100.) as f32);
        let opacity = (s.paper_opacity / 100.) as f32;
        let amount = (s.amount / 100.) as f32;
        let mono =
            opacity == 1. && amount == 1. && s.ink_color == [0.; 3] && s.paper_color == [1.; 3];
        let one = f(1.);
        let zero = f(0.);
        for x in (0..end).step_by(8) {
            let load = |v: &[f32]| unsafe { _mm256_loadu_ps(v[x..][..8].as_ptr()) };
            let u = _mm256_sub_ps(
                _mm256_mul_ps(f(1. + tau), load(small)),
                _mm256_mul_ps(f(tau), load(large)),
            );
            let d = _mm256_min_ps(_mm256_sub_ps(u, epsilon), zero);
            let z = _mm256_mul_ps(f(s.phi), d);
            let bound = if mono { -3.5 } else { -10. };
            let t = _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(curve(_mm256_castps256_ps128(z), bound)),
                curve(_mm256_extractf128_ps::<1>(z), bound),
            );
            let ink = _mm256_sub_ps(
                one,
                _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_add_ps(one, t))),
            );
            let paper = _mm256_sub_ps(one, ink);
            if mono {
                // ink + (1 - ink) rounds to one for every unit f32.
                let gray = _mm256_mullo_epi32(lanes::byte(paper), _mm256_set1_epi32(0x010101));
                unsafe {
                    _mm256_storeu_si256(
                        dst[x * 4..][..32].as_mut_ptr().cast(),
                        _mm256_or_si256(gray, _mm256_set1_epi32(-16777216)),
                    )
                };
                continue;
            }
            let mut mixed: [__m256; 4] = std::array::from_fn(|c| {
                if c == 3 {
                    _mm256_min_ps(one, _mm256_add_ps(ink, _mm256_mul_ps(f(opacity), paper)))
                } else {
                    _mm256_add_ps(
                        _mm256_mul_ps(f(s.ink_color[c]), ink),
                        _mm256_mul_ps(f(s.paper_color[c] * opacity), paper),
                    )
                }
            });
            if amount < 1. {
                let original = lanes::decode(&src[x * 4..]);
                for c in 0..4 {
                    let a = if c == 3 {
                        original[3]
                    } else {
                        _mm256_mul_ps(original[c], original[3])
                    };
                    mixed[c] =
                        _mm256_add_ps(a, _mm256_mul_ps(_mm256_sub_ps(mixed[c], a), f(amount)));
                }
            }
            let alpha = _mm256_min_ps(one, _mm256_max_ps(zero, mixed[3]));
            let keep = _mm256_cmp_ps::<_CMP_GT_OQ>(alpha, f(ALPHA_EPSILON));
            for c in &mut mixed[..3] {
                *c = _mm256_and_ps(keep, _mm256_div_ps(*c, alpha));
            }
            mixed[3] = alpha;
            lanes::encode(&mut dst[4 * x..], mixed);
        }
        end
    }

    // Consecutive outputs share every source row except the two ends.
    #[target_feature(enable = "avx2")]
    pub(super) fn two(b: &mut Blur, y: usize, h: usize) {
        let w = b.row.len();
        let mut offsets = [0usize; 130];
        let lines = &mut offsets[..b.k.len() + 1];
        for (j, o) in lines.iter_mut().enumerate() {
            *o = (y + j).saturating_sub(b.k.len() / 2).min(h - 1) % b.slots * (w + 16);
        }
        let end = w / 32 * 32;
        for x in (0..end).step_by(32) {
            let mut a = [_mm256_setzero_ps(); 4];
            let mut c = a;
            let mut prev = [_mm256_setzero_ps(); 4];
            for (i, p) in prev.iter_mut().enumerate() {
                *p = unsafe { _mm256_loadu_ps(b.ring[lines[0] + x..][..32].as_ptr().add(i * 8)) };
            }
            for (&start, &weight) in lines[1..].iter().zip(b.k) {
                let input = &b.ring[start + x..][..32];
                let k = _mm256_set1_ps(weight);
                for i in 0..4 {
                    let p = unsafe { _mm256_loadu_ps(input.as_ptr().add(i * 8)) };
                    a[i] = _mm256_add_ps(a[i], _mm256_mul_ps(k, prev[i]));
                    c[i] = _mm256_add_ps(c[i], _mm256_mul_ps(k, p));
                    prev[i] = p;
                }
            }
            for (row, acc) in [(&mut b.row, a), (&mut b.second, c)] {
                for (dst, v) in row[x..x + 32].chunks_exact_mut(8).zip(acc) {
                    unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) };
                }
            }
        }
        for (j, row) in [&mut b.row, &mut b.second].into_iter().enumerate() {
            row[end..].fill(0.);
            for (&start, &weight) in lines[j..].iter().zip(b.k) {
                for (v, &p) in row[end..].iter_mut().zip(&b.ring[start + end..]) {
                    *v += weight * p;
                }
            }
        }
    }
}
