//! Paint Texture (Hertzmann 2002): the heights that strokes leave, and the
//! light on them.

use super::raster::dist2_to_segment;
use super::{gradient_at, unpack, Noise, Rgb, Stroke};
use ae_plugin_kit::parallel::{new_rows, par_rows};
use ae_plugin_kit::simd::with_avx2;

/// Half the widths of the nested brush profile, and its heights: widest
/// first.
type Profile = [(f64, f32); 4];

const FULL: f32 = 255.0;
/// The height of the discs at both ends.
const END: f32 = 195.0 / FULL;

/// The profile's height at squared distances to a stroke; true if any of them
/// is so near an edge that single precision may be wrong.
#[inline(always)]
fn levels(near: &[f32], edges: [(f32, f32); 4], doubt: f32, out: &mut [f32]) -> bool {
    let mut close = 0u32;
    for (&d, v) in near.iter().zip(out) {
        let mut level = 0.0;
        for (edge, val) in edges {
            close |= ((d - edge).abs() < doubt) as u32;
            level = if d <= edge { val } else { level };
        }
        *v = level;
    }
    close != 0
}

/// Paint of these levels, modulated by the grain, on top of the heights.
#[inline(always)]
fn pile(heights: &mut [f32], levels: &[f32], noise: &[f32], (min, max): (f32, f32), scale: f32) {
    let range = max - min + 1e-9;
    for ((o, v), g) in heights.iter_mut().zip(levels).zip(noise) {
        let prof = v * (0.8 + 0.4 * (g - min) / range);
        let new = prof * scale + 0.45 * *o;
        *o = if prof > 0.01 { new } else { *o };
    }
}

/// Deposits the strokes' heights into the height field: the
/// nested brush profile (widest = faintest, drawn widest
/// first) plus the end discs, modulated by the grain (the noise brought
/// to 0.8..1.2); where the profile is visible the new height is
/// profile · hscale + 0.45 · existing (paint builds up).
pub fn heights(strokes: &[Stroke], w: usize, h: usize, noise: &Noise, workers: usize) -> Vec<f32> {
    const BAND: usize = 16;
    // Strokes per band of rows, in order: every row has one thread.
    let mut bands: Vec<Vec<u32>> = vec![Vec::new(); h.div_ceil(BAND)];
    for (i, st) in strokes.iter().enumerate() {
        let lo = st.pts.iter().fold(f64::INFINITY, |m, p| m.min(p.1)) - st.r - 1.0;
        let hi = st.pts.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.1)) + st.r + 1.0;
        if hi < 0.0 || lo >= h as f64 {
            continue;
        }
        for band in &mut bands[lo.max(0.0) as usize / BAND..=(hi as usize).min(h - 1) / BAND] {
            band.push(i as u32);
        }
    }
    let mut hmap = vec![0.0f32; w * h];
    par_rows(&mut hmap, w, BAND, workers, |first, rows| {
        with_avx2(|| {
            let mut room = (vec![f32::INFINITY; w], vec![0.0; w]);
            for &i in &bands[first / BAND] {
                strike(&strokes[i as usize], w, first, rows, noise, &mut room);
            }
        })
    });
    hmap
}

/// One stroke in the rows from `first` on. `near` is all infinite before and
/// after.
#[inline(always)]
fn strike(
    Stroke { pts, r }: &Stroke,
    w: usize,
    first: usize,
    rows: &mut [f32],
    noise: &Noise,
    (near, level): &mut (Vec<f32>, Vec<f32>),
) {
    let r = *r;
    let reach = r + 1.0;
    let hscale = (0.55 + 0.05 * r) as f32;
    let ends = [pts[0], pts[pts.len() - 1]];
    let end_r = r * 0.95;
    let halves: Profile = [(2.0f64, 80.0), (1.45, 140.0), (0.95, 195.0), (0.45, 255.0)]
        .map(|(wf, val): (f64, f32)| (((wf * r) as i64).max(1) as f64 / 2.0, val / FULL));
    let exact = |px: f64, py: f64| {
        let d = pts
            .windows(2)
            .map(|s| dist2_to_segment(px, py, s[0].0, s[0].1, s[1].0, s[1].1))
            .fold(f64::INFINITY, f64::min)
            .sqrt();
        halves
            .iter()
            .fold(0.0, |v, &(half, val)| if d <= half { val } else { v })
    };
    // Squared distances. Single precision tells on which side of a brush edge
    // nearly every pixel is; the few in doubt are measured again.
    let edges = halves.map(|(half, val)| ((half * half) as f32, val));
    let doubt = 1e-3 * (reach * reach) as f32;
    for (dy, row) in rows.chunks_mut(w).enumerate() {
        let y = first + dy;
        let py = y as f64;
        let (mut lo, mut hi) = (w, 0);
        for s in pts.windows(2) {
            let ((ax, ay), (bx, by)) = (s[0], s[1]);
            if py < ay.min(by) - reach || py > ay.max(by) + reach {
                continue;
            }
            let x0 = (ax.min(bx) - reach).max(0.0) as usize;
            let x1 = ((ax.max(bx) + reach).max(0.0) as usize + 1).min(w);
            if x0 >= x1 {
                continue;
            }
            (lo, hi) = (lo.min(x0), hi.max(x1));
            // Relative to a, so that nothing large is squared.
            let (dx, dy) = ((bx - ax) as f32, (by - ay) as f32);
            let (ox, oy) = ((x0 as f64 - ax) as f32, (py - ay) as f32);
            let len2 = dx * dx + dy * dy;
            let inv = if len2 > 0.0 { 1.0 / len2 } else { 0.0 };
            for (k, d) in near[x0..x1].iter_mut().enumerate() {
                let qx = ox + k as i32 as f32;
                let t = ((qx * dx + oy * dy) * inv).clamp(0.0, 1.0);
                let (ex, ey) = (qx - t * dx, oy - t * dy);
                *d = d.min(ex * ex + ey * ey);
            }
        }
        if lo >= hi {
            continue;
        }
        let near = &mut near[lo..hi];
        let level = &mut level[lo..hi];
        if levels(near, edges, doubt, level) {
            for (k, (d, v)) in near.iter().zip(level.iter_mut()).enumerate() {
                if edges.iter().any(|e| (d - e.0).abs() < doubt) {
                    *v = exact((lo + k) as f64, py);
                }
            }
        }
        near.fill(f32::INFINITY);
        for &(ex, ey) in &ends {
            let dy = py - ey;
            let left = end_r * end_r - dy * dy;
            if left < 0.0 {
                continue;
            }
            // The columns that can be inside, and one more on both sides.
            let half = left.sqrt() + 2.0;
            let a = ((ex - half).max(0.0) as usize).clamp(lo, hi);
            let b = ((ex + half).max(0.0) as usize).clamp(a, hi);
            for (k, v) in level[a - lo..b - lo].iter_mut().enumerate() {
                let dx = (a + k) as f64 - ex;
                if dx * dx + dy * dy <= end_r * end_r {
                    *v = END;
                }
            }
        }
        let noise_row = &noise.field[y * w + lo..y * w + hi];
        let span = (noise.min, noise.max);
        pile(&mut row[lo..hi], level, noise_row, span, hscale);
    }
}

/// How the relief is lit.
pub struct Light {
    pub strength: f32,
    pub ambient: f32,
    pub diffuse: f32,
    pub specular: f32,
}

/// Towards the light, and halfway between it and the viewer.
fn directions() -> [[f32; 3]; 2] {
    let unit = |v: [f64; 3]| {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|v| v / n)
    };
    let l = unit([-0.5, -0.72, 0.48]);
    [l, unit([l[0], l[1], l[2] + 1.0])].map(|v| v.map(|v| v as f32))
}

/// The colour `c` where the smoothed heights have the gradient (gx, gy).
#[inline(always)]
fn lit(c: Rgb, [gx, gy]: [f32; 2], light: &Light, [l, hv]: [[f32; 3]; 2]) -> Rgb {
    let (mut nx, mut ny, mut nz) = (-gx * light.strength, -gy * light.strength, 1.0f32);
    let nl = (nx * nx + ny * ny + nz * nz).sqrt();
    nx /= nl;
    ny /= nl;
    nz /= nl;
    let diff = (nx * l[0] + ny * l[1] + nz * l[2]).clamp(0.0, 1.0);
    let ndh = (nx * hv[0] + ny * hv[1] + nz * hv[2]).clamp(0.0, 1.0);
    let p2 = ndh * ndh;
    let p4 = p2 * p2;
    let p8 = p4 * p4;
    let p16 = p8 * p8;
    let spec = p16 * p8 * p2; // ndh^26
    let shade = light.ambient + light.diffuse * diff;
    let gloss = light.specular * spec;
    [
        (c[0] * shade + gloss).clamp(0.0, 1.0),
        (c[1] * shade + gloss).clamp(0.0, 1.0),
        (c[2] * shade + gloss).clamp(0.0, 1.0),
    ]
}

/// Light the painting from the (smoothed) height field (the
/// prototype's `_shade_relief`): normals from the
/// height gradient, fixed directional light, diffuse +
/// Blinn specular (the ^26 by repeated squaring — pure IEEE
/// multiplication, identical on every platform).
pub fn shade(
    colour: &[u32],
    heights: &[f32],
    w: usize,
    h: usize,
    light: &Light,
    workers: usize,
) -> Vec<Rgb> {
    let dirs = directions();
    let one = |i: usize| {
        let slope = gradient_at(heights, w, h, i % w, i / w);
        lit(unpack(colour[i]), slope, light, dirs)
    };
    // SAFETY: numbers, all written.
    unsafe {
        new_rows(w * h, w, 16, workers, |y0, chunk: &mut [Rgb]| {
            for (k, row) in chunk.chunks_mut(w).enumerate() {
                let y = y0 + k;
                #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
                let mut done = 0;
                #[cfg(target_arch = "x86_64")]
                if w > 9 && y > 0 && y + 1 < h && std::arch::is_x86_feature_detected!("avx2") {
                    row[0] = one(y * w);
                    done = 1 + (w - 2) / 8 * 8;
                    // SAFETY: AVX2 is present, all of these pixels have
                    // neighbours.
                    avx2::shade(colour, heights, (w, y), light, dirs, &mut row[1..done]);
                }
                for (x, o) in row.iter_mut().enumerate().skip(done) {
                    *o = one(y * w + x);
                }
            }
        })
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::super::frame::avx2::together;
    use super::{Light, Rgb};
    use std::arch::x86_64::*;

    /// [`super::lit`] for the pixels of row `y` from the second one on.
    ///
    /// # Safety
    /// Needs AVX2, a multiple of 8 pixels, and pixels all around them.
    #[target_feature(enable = "avx2")]
    pub unsafe fn shade(
        colour: &[u32],
        heights: &[f32],
        (w, y): (usize, usize),
        light: &Light,
        dirs: [[f32; 3]; 2],
        out: &mut [Rgb],
    ) {
        let (zero, one, half) = (
            _mm256_setzero_ps(),
            _mm256_set1_ps(1.0),
            _mm256_set1_ps(0.5),
        );
        // Not a number stays so.
        let clamp = |v| _mm256_min_ps(one, _mm256_max_ps(zero, v));
        let minus = _mm256_set1_ps(-0.0);
        let mul = |a, b| _mm256_mul_ps(a, b);
        let add = |a, b| _mm256_add_ps(a, b);
        let (strength, ambient) = (
            _mm256_set1_ps(light.strength),
            _mm256_set1_ps(light.ambient),
        );
        let (kd, ks) = (
            _mm256_set1_ps(light.diffuse),
            _mm256_set1_ps(light.specular),
        );
        let [l, hv] = dirs.map(|d| d.map(|v| _mm256_set1_ps(v)));
        for (k, o) in out.chunks_exact_mut(8).enumerate() {
            let i = y * w + 1 + 8 * k;
            let at = |i: usize| _mm256_loadu_ps(heights.as_ptr().add(i));
            let gx = mul(_mm256_sub_ps(at(i + 1), at(i - 1)), half);
            let gy = mul(_mm256_sub_ps(at(i + w), at(i - w)), half);
            let nx = mul(_mm256_xor_ps(gx, minus), strength);
            let ny = mul(_mm256_xor_ps(gy, minus), strength);
            let nl = _mm256_sqrt_ps(add(add(mul(nx, nx), mul(ny, ny)), one));
            let n = [
                _mm256_div_ps(nx, nl),
                _mm256_div_ps(ny, nl),
                _mm256_div_ps(one, nl),
            ];
            let dot =
                |v: [__m256; 3]| clamp(add(add(mul(n[0], v[0]), mul(n[1], v[1])), mul(n[2], v[2])));
            let (diff, ndh) = (dot(l), dot(hv));
            let p2 = mul(ndh, ndh);
            let p4 = mul(p2, p2);
            let p8 = mul(p4, p4);
            let p16 = mul(p8, p8);
            let gloss = mul(ks, mul(mul(p16, p8), p2));
            let shade = add(ambient, mul(kd, diff));
            let c = _mm256_loadu_si256(colour.as_ptr().add(i).cast());
            let part = |v| {
                let v = _mm256_and_si256(v, _mm256_set1_epi32(255));
                let v = _mm256_div_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(255.0));
                clamp(add(mul(v, shade), gloss))
            };
            let c = together([
                part(c),
                part(_mm256_srli_epi32::<8>(c)),
                part(_mm256_srli_epi32::<16>(c)),
            ]);
            for (k, c) in c.into_iter().enumerate() {
                _mm256_storeu_ps(o.as_mut_ptr().cast::<f32>().add(8 * k), c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shading_equals_the_pixel_formula() {
        let mut rng = ae_detmath::SplitMix64::new(5);
        let light = Light {
            strength: 5.2,
            ambient: 0.3,
            diffuse: 1.05,
            specular: 0.62,
        };
        for (w, h) in [(37, 9), (10, 3), (3, 30), (1, 1)] {
            let heights: Vec<f32> = (0..w * h).map(|_| rng.next_f64() as f32).collect();
            let colour: Vec<u32> = (0..w * h)
                .map(|_| (rng.next_f64() * (1 << 24) as f64) as u32)
                .collect();
            let got = shade(&colour, &heights, w, h, &light, 2);
            for (i, got) in got.into_iter().enumerate() {
                let slope = gradient_at(&heights, w, h, i % w, i / w);
                let want = lit(unpack(colour[i]), slope, &light, directions());
                assert_eq!(want.map(f32::to_bits), got.map(f32::to_bits), "{w}x{h} {i}");
            }
        }
    }

    /// The heights against the formula in double precision, pixel by pixel.
    #[test]
    fn heights_equal_the_plain_formula() {
        let (w, h) = (90, 70);
        let mut rng = ae_detmath::SplitMix64::new(11);
        let mut v = || rng.next_f64();
        let field: Vec<f32> = (0..w * h).map(|_| v() as f32 - 0.5).collect();
        let noise = Noise {
            field,
            min: -0.5,
            max: 0.5,
        };
        let strokes: Vec<Stroke> = (0..60)
            .map(|i| {
                let r = [2.0, 4.0, 8.0, 1.0, 5.5][i % 5];
                let (mut x, mut y) = (v() * 110.0 - 10.0, v() * 90.0 - 10.0);
                if i % 4 == 0 {
                    (x, y) = (x.round(), y.round());
                }
                let mut pts = vec![(x, y)];
                for _ in 0..1 + i % 6 {
                    (x, y) = (x + (v() - 0.3) * 2.0 * r, y + (v() - 0.5) * 2.0 * r);
                    pts.push((x, y));
                }
                Stroke { pts, r }
            })
            .collect();
        let got = heights(&strokes, w, h, &noise, 3);
        for (i, got) in got.into_iter().enumerate() {
            let (px, py) = ((i % w) as f64, (i / w) as f64);
            let grain = 0.8 + 0.4 * (noise.field[i] - noise.min) / (noise.max - noise.min + 1e-9);
            let mut want = 0.0f32;
            for Stroke { pts, r } in &strokes {
                let d = pts
                    .windows(2)
                    .map(|s| dist2_to_segment(px, py, s[0].0, s[0].1, s[1].0, s[1].1))
                    .fold(f64::INFINITY, f64::min)
                    .sqrt();
                let mut level = 0u8;
                for (wf, val) in [(2.0f64, 80), (1.45, 140), (0.95, 195), (0.45, 255)] {
                    if d <= ((wf * r) as i64).max(1) as f64 / 2.0 {
                        level = val;
                    }
                }
                for (ex, ey) in [pts[0], pts[pts.len() - 1]] {
                    let (dx, dy) = (px - ex, py - ey);
                    if dx * dx + dy * dy <= (r * 0.95) * (r * 0.95) {
                        level = 195;
                    }
                }
                let prof = (level as f32 / 255.0) * grain;
                if prof > 0.01 {
                    want = prof * (0.55 + 0.05 * r) as f32 + 0.45 * want;
                }
            }
            assert_eq!(want.to_bits(), got.to_bits(), "at {px} {py}");
        }
    }
}
