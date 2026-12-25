use super::effect::{Settings, BOKEH_SIGMA_Y, KNEE, STREAK_SHORT_RATIO, STREAK_SHORT_WEIGHT, TINT};
use super::streak::Streak;
use ae_plugin_kit::{
    host_pixels::{from_bgra8, to_u8},
    imaging::{
        gaussian_kernel, linear_to_srgb_slice, luma709, smoothstep32, srgb_to_linear,
        weigh::weigh_lines,
    },
    parallel::{par_rows, workers_for, DEFAULT_MIN_ELEMENTS},
};
use std::sync::OnceLock;

type Planes<'a> = [&'a mut [f32]; 3];

fn colors(a: u8) -> &'static [f32; 256] {
    static TABLE: [OnceLock<[f32; 256]>; 256] = [const { OnceLock::new() }; 256];
    TABLE[a as usize]
        .get_or_init(|| std::array::from_fn(|i| srgb_to_linear(from_bgra8([0, 0, i as u8, a])[0])))
}

struct Blur {
    taps: Vec<f32>,
    reverse: Vec<f32>,
}
impl Blur {
    fn new(sigma: f64) -> Self {
        let taps = gaussian_kernel(sigma);
        let reverse = taps.iter().rev().copied().collect();
        Self { taps, reverse }
    }
    fn apply(&self, src: &Planes, active: &[usize], dst: &mut Planes, pad: &mut [f32]) {
        let r = self.taps.len() / 2;
        let w = src[0].len();
        for c in 0..3 {
            let v = &*src[c];
            let out = &mut *dst[c];
            out.fill(0.);

            if r == 0 {
                out.copy_from_slice(v);
                continue;
            }
            if active.len() * 4 > w {
                pad[..r].fill(v[0]);
                pad[r..r + w].copy_from_slice(v);
                pad[r + w..w + 2 * r].fill(v[w - 1]);
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    unsafe { dense(pad, &self.taps, out) };
                    continue;
                }
                for (i, &k) in self.taps.iter().enumerate() {
                    accum(out, &pad[i..i + w], k)
                }
                continue;
            }
            // Increasing padded source positions preserve each output's tap order.
            // Left clamp contributions are prefixes of one ordered sum.
            if v[0] != 0. {
                let mut sum = 0.;
                for i in 0..r {
                    sum += self.taps[i] * v[0];
                    if r - i - 1 < w {
                        out[r - i - 1] = sum;
                    }
                }
            }
            let mut scatter = |p: usize, sample: f32| {
                let left = p.saturating_sub(2 * r);
                let right = (p + 1).min(w);
                let offset = 2 * r + left - p;
                accum(
                    &mut out[left..right],
                    &self.reverse[offset..offset + right - left],
                    sample,
                );
            };
            for &x in active {
                scatter(x + r, v[x]);
            }
            if v[w - 1] != 0. {
                for p in w + r..w + 2 * r {
                    scatter(p, v[w - 1]);
                }
            }
        }
    }
}

fn accum(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        unsafe { add_row(dst, src, scale) };
        return;
    }
    for (d, &v) in dst.iter_mut().zip(src) {
        *d += v * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn add_row(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    // Long spans benefit from LLVM's wider unrolled loop.
    if dst.len() >= 128 {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d += v * scale;
        }
        return;
    }
    let k = _mm256_set1_ps(scale);
    let n = src.len().min(dst.len());
    let end = n / 8 * 8;
    for i in (0..end).step_by(8) {
        unsafe {
            let d = dst.as_mut_ptr().add(i);
            let v = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(d, _mm256_add_ps(_mm256_loadu_ps(d), _mm256_mul_ps(v, k)));
        }
    }
    for i in end..n {
        dst[i] += src[i] * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dense(src: &[f32], k: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    assert!(src.len() >= dst.len() + k.len() - 1);
    let end = dst.len() / 96 * 96;
    for x in (0..end).step_by(96) {
        let mut sums = [_mm256_setzero_ps(); 12];
        for (i, &t) in k.iter().enumerate() {
            let scale = _mm256_set1_ps(t);
            for (j, sum) in sums.iter_mut().enumerate() {
                let v = unsafe { _mm256_loadu_ps(src.as_ptr().add(x + i + 8 * j)) };
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, v));
            }
        }
        for (j, sum) in sums.into_iter().enumerate() {
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(x + 8 * j), sum) };
        }
    }
    for (i, &t) in k.iter().enumerate() {
        add_row(&mut dst[end..], &src[end + i..], t);
    }
}

struct Glow<'a> {
    spans: Vec<std::ops::Range<usize>>,
    rgb: Planes<'a>,
    start: usize,
    end: usize,
}
struct Line<'a> {
    opaque: bool,
    start: usize,
    end: usize,
    lin: Planes<'a>,
    /// The streak, or the bright pass it is made of if `later`.
    add: Planes<'a>,
    later: bool,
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
    let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, 32);
    let input = |y: usize| &src[y * stride..][..w * 4];
    let streak = s.streak_intensity > 0.;
    let glow = s.bokeh_intensity > 0.;
    let long = Blur::new(if streak { s.streak_length as f64 } else { 0. });
    let short = Blur::new(if streak {
        s.streak_length as f64 * STREAK_SHORT_RATIO
    } else {
        0.
    });
    let fast = Streak::new(
        [
            s.streak_length as f64,
            s.streak_length as f64 * STREAK_SHORT_RATIO,
        ],
        &long.taps,
        &short.taps,
        STREAK_SHORT_WEIGHT,
    );
    let bx = Blur::new(if glow {
        BOKEH_SIGMA_Y * s.bokeh_aspect as f64
    } else {
        0.
    });
    let ky = if glow {
        gaussian_kernel(BOKEH_SIGMA_Y)
    } else {
        vec![]
    };
    let r = ky.len() / 2;
    par_rows(dst, pitch, h.div_ceil(workers), workers, |first, rows| {
        if !streak && !glow {
            for (y, row) in (first..h).zip(rows.chunks_mut(pitch)) {
                copy(input(y), &mut row[..4 * w]);
            }
            return;
        }
        let delay = (r + 1).min(h);
        let depth = ky.len().min(h);
        // The center row waits for r future rows. Only glow needs the past r rows.
        let mut work = vec![0.; 3 * w * (delay * (1 + usize::from(streak)) + depth + 2)];
        #[cfg(target_arch = "x86_64")]
        let mut marks = Vec::new();
        let mut chunks = work.chunks_exact_mut(w);
        let mut planes = || std::array::from_fn(|_| chunks.next().unwrap());
        let mut lines: Vec<_> = (0..delay)
            .map(|_| Line {
                opaque: false,
                start: w,
                end: 0,
                lin: planes(),
                add: if streak {
                    planes()
                } else {
                    std::array::from_fn(|_| &mut [][..])
                },
                later: false,
            })
            .collect();
        let mut ring: Vec<_> = (0..depth)
            .map(|_| Glow {
                rgb: planes(),
                spans: Vec::new(),
                start: w,
                end: 0,
            })
            .collect();
        let room = fast.as_ref().map_or(0, |f| f.room(w));
        let mut pad = vec![0.; room.max(w + long.taps.len().max(bx.taps.len()))];
        #[cfg(not(target_arch = "x86_64"))]
        let bp = planes();
        #[cfg(target_arch = "x86_64")]
        let mut bp = planes();
        let mut tmp = planes();
        let mut active = Vec::with_capacity(w);
        let mut next = first.saturating_sub(r);
        let last = first + rows.len().div_ceil(pitch);
        for (y, row) in (first..h).zip(rows.chunks_mut(pitch)) {
            while next <= (y + r).min(h - 1) {
                let slot = next % lines.len();
                let line = &mut lines[slot];
                active.clear();
                #[cfg(not(target_arch = "x86_64"))]
                let done = 0;
                #[cfg(target_arch = "x86_64")]
                let done = if std::is_x86_feature_detected!("avx2") {
                    unsafe { bright(s, input(next), &mut line.lin, &mut bp, &mut active) }
                } else {
                    0
                };
                line.opaque = done == w;
                for (x, p) in input(next).chunks_exact(4).enumerate().skip(done) {
                    let lut = colors(p[3]);
                    let rgb = [lut[p[2] as usize], lut[p[1] as usize], lut[p[0] as usize]];
                    let m = smoothstep32(s.threshold, s.threshold + KNEE, luma709(rgb));
                    if m != 0. {
                        active.push(x);
                    }
                    for c in 0..3 {
                        line.lin[c][x] = rgb[c];
                        bp[c][x] = rgb[c] * m;
                    }
                }
                if glow {
                    let slot = next % ring.len();
                    let g = &mut ring[slot];
                    if !active.is_empty() {
                        bx.apply(&bp, &active, &mut g.rgb, &mut pad);
                    }
                    g.set_spans(&active, bx.taps.len() / 2, w);
                }
                if streak && (first..last).contains(&next) {
                    let radius = long.taps.len() / 2;
                    line.start = active.first().map_or(w, |x| x.saturating_sub(radius));
                    line.end = active.last().map_or(0, |x| (x + radius + 1).min(w));
                    line.later = cfg!(target_arch = "x86_64")
                        && line.opaque
                        && fast.as_ref().is_some_and(|f| f.pays(active.len(), w));
                    if line.later {
                        for (add, bp) in line.add.iter_mut().zip(&bp) {
                            add.copy_from_slice(bp);
                        }
                    } else if !active.is_empty() {
                        long.apply(&bp, &active, &mut line.add, &mut pad);
                        short.apply(&bp, &active, &mut tmp, &mut pad);
                        for c in 0..3 {
                            let gain = s.streak_intensity * TINT[c];
                            for (a, b) in line.add[c][line.start..line.end]
                                .iter_mut()
                                .zip(&tmp[c][line.start..line.end])
                            {
                                *a = gain * (*a + STREAK_SHORT_WEIGHT * b);
                            }
                        }
                    }
                }
                next += 1;
            }
            let slot = y % lines.len();
            let line = &mut lines[slot];
            let mut lo = line.start;
            let mut hi = line.end;
            for i in 0..ky.len() {
                let g = &ring[(y + i).saturating_sub(r).min(h - 1) % ring.len()];
                lo = lo.min(g.start);
                hi = hi.max(g.end);
            }
            lo = lo.min(hi);
            let bytes = input(y);
            let dst = &mut row[..4 * w];
            copy(&bytes[..lo * 4], &mut dst[..lo * 4]);
            copy(&bytes[hi * 4..], &mut dst[hi * 4..]);
            if lo == hi {
                continue;
            }
            let light = line.start < line.end;
            // For dense rows keep one destination plane hot across all taps.
            let dense_glow = glow
                && ring[y % ring.len()]
                    .end
                    .saturating_sub(ring[y % ring.len()].start)
                    == w;
            if glow && !dense_glow {
                for channel in &mut tmp {
                    channel[lo..hi].fill(0.);
                }
                for (i, &k) in ky.iter().enumerate() {
                    let g = &ring[(y + i).saturating_sub(r).min(h - 1) % ring.len()];
                    for span in &g.spans {
                        for (out, input) in tmp.iter_mut().zip(&g.rgb) {
                            accum(&mut out[span.clone()], &input[span.clone()], k);
                        }
                    }
                }
            }
            // Rows without highlights keep what an earlier row left there.
            let near = || {
                let rows = ky.iter().enumerate();
                let rows = rows.map(|(i, k)| {
                    let g = &ring[(y + i).saturating_sub(r).min(h - 1) % ring.len()];
                    (g, *k)
                });
                rows.filter(|(g, _)| !g.spans.is_empty())
            };
            let weights: Vec<f32> = if dense_glow {
                near().map(|(_, k)| k).collect()
            } else {
                Vec::new()
            };
            for c in 0..3 {
                if dense_glow {
                    let rows: Vec<&[f32]> = near().map(|(g, _)| &*g.rgb[c]).collect();
                    weigh_lines(&rows, &weights, tmp[c]);
                }
                #[cfg(target_arch = "x86_64")]
                if let (true, Some(fast)) = (light && line.later, &fast) {
                    let gains = [s.streak_intensity * TINT[c], s.bokeh_intensity];
                    let glow = glow.then_some(&*tmp[c]);
                    let add = &mut *line.add[c];
                    // SAFETY: the whole row was decoded with AVX2.
                    unsafe {
                        fast.approach(gains[0], &mut pad, add);
                        fast.settle(table(), line.lin[c], glow, gains, &pad, &mut marks, add);
                    }
                }
                let chan = &mut line.lin[c];
                if glow {
                    if !light {
                        for (v, g) in chan[lo..hi].iter_mut().zip(&tmp[c][lo..hi]) {
                            *v += s.bokeh_intensity * g;
                        }
                    } else {
                        for ((v, a), g) in chan[lo..hi]
                            .iter_mut()
                            .zip(&line.add[c][lo..hi])
                            .zip(&tmp[c][lo..hi])
                        {
                            *v += *a + s.bokeh_intensity * g;
                        }
                    }
                } else {
                    for (v, a) in chan[lo..hi].iter_mut().zip(&line.add[c][lo..hi]) {
                        *v += *a;
                    }
                }
            }

            write(line, bytes, dst, lo, hi);
        }
    });
}

// Unmodified channels round-trip exactly except for hidden color at alpha zero.
fn copy(src: &[u8], dst: &mut [u8]) {
    for (p, q) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        if q[3] == 0 {
            p.fill(0)
        } else {
            p.copy_from_slice(q)
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn encode(rgb: &Planes, src: &[u8], dst: &mut [u8], mut x: usize, end: usize) -> usize {
    use ae_plugin_kit::host_pixels::lanes;
    use std::arch::x86_64::*;
    while x + 8 <= end {
        let px = unsafe { _mm256_loadu_si256(src[4 * x..][..32].as_ptr().cast()) };
        let a = _mm256_div_ps(
            _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(px)),
            _mm256_set1_ps(255.),
        );
        let load = |c: usize| unsafe { _mm256_loadu_ps(rgb[c][x..][..8].as_ptr()) };
        lanes::encode(&mut dst[4 * x..], [load(0), load(1), load(2), a]);
        x += 8;
    }
    x
}
#[test]
fn unchanged_channels_round_trip() {
    for a in 0..=255u8 {
        let mut linear = *colors(a);
        linear_to_srgb_slice(&mut linear);
        for (i, v) in linear.into_iter().enumerate() {
            assert_eq!(
                to_u8(v * (a as f32 / 255.)),
                if a == 0 { 0 } else { i as u8 }
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn bright(
    s: Settings,
    src: &[u8],
    lin: &mut Planes,
    bp: &mut Planes,
    active: &mut Vec<usize>,
) -> usize {
    use std::arch::x86_64::*;
    let lut = colors(255).as_ptr();
    let mask = _mm256_set1_epi32(255);
    let f = _mm256_set1_ps;
    let mul = _mm256_mul_ps;
    let add = _mm256_add_ps;
    let mut x = 0;
    while x + 8 <= src.len() / 4 {
        let px = unsafe { _mm256_loadu_si256(src[4 * x..][..32].as_ptr().cast()) };
        if _mm256_testc_si256(_mm256_srli_epi32::<24>(px), mask) == 0 {
            break;
        }
        let get = |v| unsafe { _mm256_i32gather_ps::<4>(lut, _mm256_and_si256(v, mask)) };
        let rgb = [
            get(_mm256_srli_epi32::<16>(px)),
            get(_mm256_srli_epi32::<8>(px)),
            get(px),
        ];
        let l = add(
            add(mul(f(0.2126), rgb[0]), mul(f(0.7152), rgb[1])),
            mul(f(0.0722), rgb[2]),
        );
        let t = _mm256_div_ps(
            _mm256_sub_ps(l, f(s.threshold)),
            f((s.threshold + KNEE) - s.threshold),
        );
        let t = _mm256_min_ps(f(1.), _mm256_max_ps(f(0.), t));
        let m = mul(mul(t, t), _mm256_sub_ps(f(3.), mul(f(2.), t)));
        let mut bits = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_OQ>(m, f(0.)));
        while bits != 0 {
            active.push(x + bits.trailing_zeros() as usize);
            bits &= bits - 1;
        }
        for c in 0..3 {
            unsafe {
                _mm256_storeu_ps(lin[c][x..][..8].as_mut_ptr(), rgb[c]);
                _mm256_storeu_ps(bp[c][x..][..8].as_mut_ptr(), mul(rgb[c], m));
            }
        }
        x += 8;
    }
    x
}

// Each bin covers 32768 consecutive positive f32 bit patterns.
// The high half stores the base byte, the low half the first changing offset.
// 2^-16 and 1 are already in the constant 0 and 255 regions.
const FIRST: i32 = 111 << 8;
const LAST: i32 = 127 << 8;
pub(super) struct Quantizer([i32; (LAST - FIRST + 1) as usize]);
fn table() -> &'static Quantizer {
    use ae_plugin_kit::imaging::linear_to_srgb;
    static DATA: OnceLock<Quantizer> = OnceLock::new();
    DATA.get_or_init(|| {
        Quantizer(std::array::from_fn(|i| {
            let start = ((FIRST + i as i32) << 15) as u32;
            let byte = |bits| to_u8(linear_to_srgb(f32::from_bits(bits)));
            let b = byte(start);
            let (mut a, mut z) = (0, 32768);
            if byte(start + 32767) != b {
                while z - a > 1 {
                    let mid = (a + z) / 2;
                    if byte(start + mid) == b {
                        a = mid
                    } else {
                        z = mid
                    }
                }
            }
            ((b as i32) << 16) | z as i32
        }))
    })
}
impl Quantizer {
    /// [`Self::byte`] of eight values.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn bytes(&self, v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        let bits = _mm256_castps_si256(v);
        let f = _mm256_set1_epi32;
        let idx = _mm256_sub_epi32(
            _mm256_max_epi32(
                f(FIRST),
                _mm256_min_epi32(f(LAST), _mm256_srli_epi32::<15>(bits)),
            ),
            f(FIRST),
        );
        // SAFETY: the index is within the table.
        let e = unsafe { _mm256_i32gather_epi32::<4>(self.0.as_ptr(), idx) };
        let before = _mm256_cmpgt_epi32(
            _mm256_and_si256(e, f(65535)),
            _mm256_and_si256(bits, f(32767)),
        );
        _mm256_add_epi32(_mm256_srli_epi32::<16>(e), _mm256_add_epi32(f(1), before))
    }
    fn byte(&self, v: f32) -> u8 {
        let bits = v.to_bits() as i32;
        let e = self.0[((bits >> 15).clamp(FIRST, LAST) - FIRST) as usize];
        ((e >> 16) + ((bits & 32767) >= (e & 65535)) as i32) as u8
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn encode_opaque(rgb: &Planes, dst: &mut [u8], mut x: usize, end: usize) -> usize {
    use std::arch::x86_64::*;
    let q = table();
    while x + 8 <= end {
        let load = |c: usize| unsafe { q.bytes(_mm256_loadu_ps(rgb[c][x..][..8].as_ptr())) };
        let px = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_slli_epi32::<16>(load(0)),
                _mm256_slli_epi32::<8>(load(1)),
            ),
            _mm256_or_si256(load(2), _mm256_set1_epi32(-16777216)),
        );
        unsafe { _mm256_storeu_si256(dst[4 * x..][..32].as_mut_ptr().cast(), px) };
        x += 8;
    }
    x
}
#[test]
#[ignore = "exhaustive release check"]
fn all_opaque_values() {
    use ae_plugin_kit::imaging::linear_to_srgb;
    let q = table();
    assert_eq!(q.byte(0.), 0);
    assert_eq!(q.byte(1.), 255);
    let mut a = [0.; 4096];
    for start in ((FIRST as u32) << 15..=(268435456f32).to_bits()).step_by(a.len()) {
        for (j, v) in a.iter_mut().enumerate() {
            *v = f32::from_bits(start + j as u32);
        }
        linear_to_srgb_slice(&mut a);
        for (j, &s) in a.iter().enumerate() {
            let v = f32::from_bits(start + j as u32);
            let b = q.byte(v);
            assert_eq!(b, to_u8(s), "{v}");
            assert_eq!(b, to_u8(linear_to_srgb(v)), "{v}");
        }
    }
}

impl Glow<'_> {
    fn set_spans(&mut self, active: &[usize], rx: usize, w: usize) {
        self.start = active.first().map_or(w, |x| x.saturating_sub(rx));
        self.end = active.last().map_or(0, |x| (x + rx + 1).min(w));
        self.spans.clear();
        if active.len() * 4 > w {
            self.spans.push(self.start..self.end);
        } else {
            for &x in active {
                let left = x.saturating_sub(rx);
                let right = (x + rx + 1).min(w);
                if let Some(prev) = self.spans.last_mut() {
                    if left <= prev.end + 32 {
                        prev.end = right;
                        continue;
                    }
                }
                self.spans.push(left..right);
            }
        }
    }
}

fn write(line: &mut Line, bytes: &[u8], dst: &mut [u8], lo: usize, hi: usize) {
    let opaque = line.opaque || bytes[lo * 4..hi * 4].chunks_exact(4).all(|px| px[3] == 255);
    if !opaque {
        for chan in &mut line.lin {
            linear_to_srgb_slice(&mut chan[lo..hi]);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let x = lo;
    #[cfg(target_arch = "x86_64")]
    let x = if std::is_x86_feature_detected!("avx2") {
        unsafe {
            if opaque {
                encode_opaque(&line.lin, dst, lo, hi)
            } else {
                encode(&line.lin, bytes, dst, lo, hi)
            }
        }
    } else {
        lo
    };
    for x in x..hi {
        let a = bytes[4 * x + 3];
        for c in 0..3 {
            dst[4 * x + 2 - c] = if opaque {
                table().byte(line.lin[c][x])
            } else {
                to_u8(line.lin[c][x] * (a as f32 / 255.))
            };
        }
        dst[4 * x + 3] = a;
    }
}

#[test]
fn sparse_edges_and_ring_reuse() {
    use ae_plugin_kit::host_pixels::{decode_bgra8, encode_bgra8};
    let (w, h) = (101, 99);
    let mut src = vec![0u8; w * h * 4];
    for (i, p) in src.chunks_exact_mut(4).enumerate() {
        let (x, y) = (i % w, i / w);
        let light = y % 7 == 0 && (x == 0 || x == w - 1 || x == 35);
        p.copy_from_slice(if light {
            &[255, 255, 255, 255]
        } else {
            &[7, 19, 31, 255]
        });
        if y == 30 && x == 15 {
            p[3] = 1;
        }
    }
    for s in [
        Settings::default(),
        Settings {
            streak_length: 500.,
            ..Settings::default()
        },
        Settings {
            streak_intensity: 0.,
            ..Settings::default()
        },
        Settings {
            threshold: 0.,
            ..Settings::default()
        },
    ] {
        let mut out = vec![0; src.len()];
        render(s, &src, w * 4, &mut out, w * 4, w, h);
        let mut expected = vec![0; src.len()];
        encode_bgra8(
            &super::effect::render(s, &decode_bgra8(&src, w * 4, w, h)),
            &mut expected,
            w * 4,
        );
        assert_eq!(out.iter().zip(expected).position(|(a, b)| *a != b), None);
    }
}
