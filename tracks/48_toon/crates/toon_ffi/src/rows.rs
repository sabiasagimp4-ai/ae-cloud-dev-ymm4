type Block = [[f32; 8]; 4];
use super::effect::{shade_pixel, Settings};
use ae_plugin_kit::{
    host_pixels::{from_bgra8, to_bgra8},
    parallel::{par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS},
    simd::with_avx2,
};

#[cfg(target_arch = "x86_64")]
fn vectorize(s: Settings) -> bool {
    // Collapsed smoothstep bounds require the scalar NaN handling.
    let soft = (s.band_softness / 100.) as f32;
    std::is_x86_feature_detected!("avx2") && (soft == 0. || 0.5 - soft * 0.5 < 0.5 + soft * 0.5)
}

fn luma(cache: &mut [Block], src: &[u8], dst: &mut [f32]) {
    let w = src.len() / 4;
    #[cfg(target_arch = "x86_64")]
    let end = if !cache.is_empty() && std::is_x86_feature_detected!("avx2") {
        unsafe { avx::luma(cache, src, &mut dst[1..w + 1]) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let end = {
        let _ = cache;
        0
    };
    for x in end..w {
        let [r, g, b, _] = from_bgra8(src[4 * x..][..4].try_into().unwrap());
        dst[x + 1] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    dst[0] = dst[1];
    dst[w + 1] = dst[w];
}

fn write(cache: &[Block], s: Settings, src: &[u8], dst: &mut [u8], lines: [&[f32]; 3]) {
    #[cfg(target_arch = "x86_64")]
    let end = if vectorize(s) {
        unsafe {
            if cache.is_empty() {
                avx::shade::<false>(cache, s, src, dst, lines)
            } else {
                avx::shade::<true>(cache, s, src, dst, lines)
            }
        }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let end = {
        let _ = cache;
        0
    };
    let [a, b, c] = lines;
    for x in end..src.len() / 4 {
        let p = from_bgra8(src[4 * x..][..4].try_into().unwrap());
        let q = if b.is_empty() {
            let [r, g, blue, _] = p;
            shade_pixel(s, p, 0.2126 * r + 0.7152 * g + 0.0722 * blue, 0.)
        } else {
            let gx = (a[x + 2] + 2. * b[x + 2] + c[x + 2]) - (a[x] + 2. * b[x] + c[x]);
            let gy = (c[x] + 2. * c[x + 1] + c[x + 2]) - (a[x] + 2. * a[x + 1] + a[x + 2]);
            shade_pixel(s, p, b[x + 1], (gx * gx + gy * gy).sqrt())
        };
        dst[4 * x..][..4].copy_from_slice(&to_bgra8(q));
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
    par_rows(dst, pitch, h.div_ceil(workers), workers, |first, rows| {
        if (s.edge_threshold / 100.) as f32 >= 1. {
            for (y, row) in (first..h).zip(rows.chunks_mut(pitch)) {
                write(&[], s, input(y), &mut row[..4 * w], [&[]; 3]);
            }
            return;
        }
        // Sobel still needs the third luma row after its color has been written.
        #[cfg(target_arch = "x86_64")]
        let blocks = if vectorize(s) { w / 8 } else { 0 };
        #[cfg(not(target_arch = "x86_64"))]
        let blocks = 0;
        let mut saved = [vec![[[0.; 8]; 4]; blocks], vec![[[0.; 8]; 4]; blocks]];
        let mut buffer = vec![0.; 3 * (w + 2)];
        let mut next = first.saturating_sub(1);
        for (y, row) in (first..h).zip(rows.chunks_mut(pitch)) {
            let bottom = (y + 1).min(h - 1);
            while next <= bottom {
                luma(
                    &mut saved[next % 2],
                    input(next),
                    &mut buffer[next % 3 * (w + 2)..][..w + 2],
                );
                next += 1;
            }
            let lines =
                [y.saturating_sub(1), y, bottom].map(|j| &buffer[j % 3 * (w + 2)..][..w + 2]);
            write(&saved[y % 2], s, input(y), &mut row[..4 * w], lines);
        }
    });
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::*;
    use ae_plugin_kit::host_pixels::lanes;
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2")]
    fn lum([r, g, b]: [__m256; 3]) -> __m256 {
        let f = _mm256_set1_ps;
        _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(f(0.2126), r), _mm256_mul_ps(f(0.7152), g)),
            _mm256_mul_ps(f(0.0722), b),
        )
    }
    #[target_feature(enable = "avx2")]
    pub(super) fn luma(cache: &mut [Block], src: &[u8], dst: &mut [f32]) -> usize {
        let end = dst.len() / 8 * 8;
        for x in (0..end).step_by(8) {
            let block = lanes::decode(&src[4 * x..]);
            cache[x / 8] = unsafe { std::mem::transmute(block) };
            let [r, g, b, _] = block;
            unsafe { _mm256_storeu_ps(dst[x..][..8].as_mut_ptr(), lum([r, g, b])) };
        }
        end
    }
    #[target_feature(enable = "avx2")]
    pub(super) fn shade<const INK: bool>(
        cache: &[Block],
        s: Settings,
        src: &[u8],
        dst: &mut [u8],
        [a, b, c]: [&[f32]; 3],
    ) -> usize {
        let end = src.len() / 32 * 8;
        let f = _mm256_set1_ps;
        let add = _mm256_add_ps;
        let mul = _mm256_mul_ps;
        let sub = _mm256_sub_ps;
        let div = _mm256_div_ps;
        let one = f(1.);
        let zero = f(0.);
        let half = f(0.5);
        let clamp = |v| _mm256_min_ps(one, _mm256_max_ps(zero, v));
        let lerp = |a, b, t| add(a, mul(sub(b, a), t));
        let smooth = |a: f32, b: f32, v| {
            let t = clamp(div(sub(v, f(a)), f(b - a)));
            mul(mul(t, t), sub(f(3.), mul(f(2.), t)))
        };
        let n = (s.levels - 1) as f32;
        let ids = _mm256_setr_ps(0., 1., 2., 3., 4., 5., 6., 7.);
        let low = div(ids, f(n));
        let step = sub(div(add(ids, one), f(n)), low);
        let soft = (s.band_softness / 100.) as f32;
        let sat = (s.saturation / 100.) as f32;
        let threshold = (s.edge_threshold / 100.) as f32;
        let edge = (s.edge_softness / 100.) as f32 * 8. + 1e-4;
        let amount = (s.amount / 100.) as f32;
        for x in (0..end).step_by(8) {
            let load = |row: &[f32], i| unsafe { _mm256_loadu_ps(row[x + i..][..8].as_ptr()) };
            let [r, g, blue, alpha] = if !INK {
                lanes::decode(&src[4 * x..])
            } else {
                unsafe { std::mem::transmute::<Block, [__m256; 4]>(cache[x / 8]) }
            };
            let source = [r, g, blue];
            let level = if INK { load(b, 1) } else { lum(source) };
            let scaled = mul(clamp(level), f(n));
            let i = _mm256_min_ps(_mm256_floor_ps(scaled), f(n - 1.));
            let frac = sub(scaled, i);
            let blend = if soft <= 0. {
                _mm256_and_ps(one, _mm256_cmp_ps::<_CMP_GE_OQ>(frac, half))
            } else {
                smooth(0.5 - soft * 0.5, 0.5 + soft * 0.5, frac)
            };
            let band = if n <= 8. {
                let index = _mm256_cvttps_epi32(i);
                add(
                    _mm256_permutevar8x32_ps(low, index),
                    mul(_mm256_permutevar8x32_ps(step, index), blend),
                )
            } else {
                lerp(div(i, f(n)), div(add(i, one), f(n)), blend)
            };
            let valid = _mm256_cmp_ps::<_CMP_GT_OQ>(level, f(1e-5));
            let gain = div(band, _mm256_blendv_ps(one, level, valid));
            let mut color = source.map(|v| _mm256_blendv_ps(band, mul(v, gain), valid));
            if sat != 1. {
                let gray = lum(color);
                color = color.map(|v| lerp(gray, v, f(sat)));
            }
            if INK {
                let triple = |l, m, r| add(add(l, mul(f(2.), m)), r);
                let tl = load(a, 0);
                let tr = load(a, 2);
                let bl = load(c, 0);
                let br = load(c, 2);
                let gx = sub(triple(tr, load(b, 2), br), triple(tl, load(b, 0), bl));
                let gy = sub(triple(bl, load(c, 1), br), triple(tl, load(a, 1), tr));
                let norm = add(mul(gx, gx), mul(gy, gy));
                let limit = threshold * 8.;
                // Strictly below the rounded square implies below the exact square.
                if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(norm, f(limit * limit))) != 255 {
                    let mag = _mm256_sqrt_ps(norm);
                    let t = smooth(threshold * 8., threshold * 8. + edge, mag);
                    for j in 0..3 {
                        color[j] = lerp(color[j], f(s.ink_color[j]), t);
                    }
                }
            }
            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(alpha, one)) != 255 {
                let keep = _mm256_cmp_ps::<_CMP_GT_OQ>(alpha, zero);
                for j in 0..3 {
                    let v = mul(color[j], alpha);
                    let v = if amount >= 1. {
                        v
                    } else {
                        lerp(mul(source[j], alpha), v, f(amount))
                    };
                    color[j] = _mm256_and_ps(keep, div(v, _mm256_blendv_ps(one, alpha, keep)));
                }
            } else if amount < 1. {
                for j in 0..3 {
                    color[j] = lerp(source[j], color[j], f(amount));
                }
            }
            lanes::encode(&mut dst[4 * x..], [color[0], color[1], color[2], alpha]);
        }
        end
    }
}
