//! The inner loops over pixels, eight lanes at a time where the CPU has AVX2
//! (chosen at run time) and one by one elsewhere: the same operations in the
//! same order for every value, so the results are bit-identical. Designed in
//! blood/effects/06_vector_warp.
//!
//! The smoothing works on rows of four planes (R, G, B, alpha) of `s` values;
//! pixel `x` is at `x + PAD` of each plane. The pads hold zeros, and the
//! weights that would reach them are zero too, so every pixel runs the same
//! taps without a border case.

// Four planes are walked by index side by side.
#![allow(clippy::too_many_arguments)]

pub const PAD: usize = 16;
/// Values per plane for a row of `w` pixels. Both pads, and room for the
/// lanes a last step takes past the row.
pub fn stride(w: usize) -> usize {
    w + 3 * PAD
}

/// A pixel that is not opaque (alpha below one half) is in the row.
pub const CLEAR: u32 = 1;
/// A colour value that is not finite is in the row.
pub const INFINITE: u32 = 2;
/// An opaque pixel has a colour outside 0..1.
pub const WIDE: u32 = 4;

/// Runs the AVX2 version where the CPU has it, else the plain one.
macro_rules! pick {
    ($name:ident ( $($arg:expr),* )) => {{
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { avx2::$name($($arg),*) };
        }
        plain::$name($($arg),*)
    }};
}

/// RGBA pixels to planes; returns the flags above.
pub fn split_row(px: &[[f32; 4]], planes: &mut [f32], s: usize) -> u32 {
    assert!(s >= stride(px.len()) && planes.len() >= 4 * s);
    pick!(split_row(px, planes, s))
}

/// The weight of the pair (pixel `i` of row `a`, pixel `i` of row `b`), 0
/// where the colours are too far apart. It is the same seen from both pixels,
/// so each pair is computed once. `at` / `bt`: where the first pixels are in
/// the red planes.
pub fn pair_weights(
    a: &[f32],
    at: usize,
    b: &[f32],
    bt: usize,
    s: usize,
    range: &[f32; 512],
    scale: f32,
    ks: f32,
    out: &mut [f32],
) {
    let n = out.len();
    assert!(a.len() >= at + 2 * s + n && b.len() >= bt + 2 * s + n);
    pick!(pair_weights(a, at, b, bt, s, range, scale, ks, out))
}

/// One filtered row: the taps in order, tap `j` taking the pixels from
/// `nat[j]` (in the red plane) of `nb` on with the weights from `wat[j]` of
/// `wt` on. `general` = false needs opaque pixels with colours in 0..1. The
/// row's own pixels are at `ct` of `nb`.
pub fn filter_row(
    nb: &[f32],
    nat: &[usize],
    wt: &[f32],
    wat: &[usize],
    ct: usize,
    s: usize,
    w: usize,
    general: bool,
    out: &mut [f32],
) {
    let end = w.next_multiple_of(8);
    assert!(nat.len() == wat.len() && out.len() >= PAD + 3 * s + end);
    assert!(ct + 3 * s + end <= nb.len());
    assert!(nat.iter().all(|&n| n + 3 * s + end <= nb.len()));
    assert!(wat.iter().all(|&n| n + end <= wt.len()));
    pick!(filter_row(nb, nat, wt, wat, ct, s, w, general, out))
}

/// 1 + the 6-bit-per-channel colour bin of every opaque pixel, 0 for the
/// others.
pub fn bins_row(p: &[f32], s: usize, out: &mut [u32]) {
    assert!(p.len() >= PAD + 3 * s + out.len());
    pick!(bins_row(p, s, out, 0))
}

/// Brightness of the opaque pixels, NaN for the others.
pub fn luma_row(p: &[f32], s: usize, out: &mut [f32]) {
    assert!(p.len() >= PAD + 3 * s + out.len());
    pick!(luma_row(p, s, out, 0))
}

/// One row of the thin-line test: two bitmaps, the pixels darker and the
/// pixels brighter than both sides (`k` pixels away) by `drop` in some
/// direction. `lum` holds the brightness, `at` the row's first value, `v` how
/// far the rows `k` above and below are (0: outside, only along the row).
pub fn line_row(
    lum: &[f32],
    at: usize,
    v: usize,
    w: usize,
    k: usize,
    drop: f32,
    dark: &mut [u64],
    bright: &mut [u64],
) {
    assert!(at >= v && at + v + w <= lum.len());
    assert!(dark.len() >= w.div_ceil(64) && bright.len() >= w.div_ceil(64));
    pick!(line_row(lum, at, v, w, k, drop, dark, bright))
}

/// Whether every opaque pixel's clamped colour is a whole multiple of
/// `1 / scale` (a power of two).
pub fn row_is_multiple(p: &[f32], s: usize, w: usize, scale: f32) -> bool {
    assert!(p.len() >= PAD + 3 * s + w);
    pick!(row_is_multiple(p, s, w, scale, 0))
}

/// Adds every pixel with `bins[i] != 0` to its bin's sums (R, G, B and the
/// count). `slot[bin]` is 1 + the place of the bin in `sums`; a new bin takes
/// the next place and goes to `keys`. Returns how many places are taken.
/// Needs colours in 0..1.
pub fn tally_row(
    px: &[[f32; 4]],
    bins: &[u32],
    slot: &mut [u32],
    keys: &mut [u32],
    sums: &mut [[f64; 4]],
    n: usize,
) -> usize {
    assert!(px.len() == bins.len());
    assert!(keys.len() >= n + px.len() && sums.len() >= n + px.len());
    pick!(tally_row(px, bins, slot, keys, sums, n))
}

/// Bit `x` of `out`: `a[x] == b[x]`. The bits past the end are set.
pub fn equal_bits(a: &[u16], b: &[u16], out: &mut [u64]) {
    assert!(a.len() == b.len());
    pick!(equal_bits(a, b, out, 0))
}

/// The label image that is voted on, with pads of `clear` around it.
pub struct Votes<'a> {
    pub src: &'a [u16],
    pub stride: usize,
    /// The window's whole-number weights, `side` squared of them.
    pub weight: &'a [u16],
    pub side: usize,
    /// The sum of the weights.
    pub total: u16,
    /// By how many votes a label must lead to surely lead in the real weights,
    /// of which the whole ones are the rounded ones.
    pub margin: u16,
    /// The label that has no vote.
    pub clear: u16,
}

/// The pixels of one row (first pixel at `at`) with a bit in `active`: those
/// where one of the labels at or next to them surely has the most votes get
/// that label in `line`; the others stay in `active`. Pixels without a vote
/// keep their label.
pub fn majority_row(v: &Votes, at: usize, active: &mut [u64], line: &mut [u16]) {
    let r = v.side / 2;
    assert!(v.weight.len() == v.side * v.side && at >= r * v.stride + r && r >= 1);
    assert!(at + r * v.stride + r + 64 * active.len() + 16 <= v.src.len());
    assert!(line.len() <= 64 * active.len());
    pick!(majority_row(v, at, active, line))
}

/// Label slots for [`vote`].
pub const SLOTS: usize = 8;

/// The vote for one pixel over `rows` rows of `n` labels: every slot adds
/// every tap, the tap's weight where it has the slot's label and +0 elsewhere
/// (which leaves a sum as it is), so each slot gets exactly the sum of its own
/// taps in window order. A new label takes the next slot (which has only added
/// +0 so far). Returns the label with the largest vote, the lowest one on a
/// tie; `None` if there are more than `SLOTS`.
pub fn vote(
    src: &[u16],
    stride: usize,
    weight: &[f32],
    side: usize,
    (n, rows): (usize, usize),
    clear: u16,
) -> Option<u16> {
    assert!(n > 0 && rows > 0);
    assert!((rows - 1) * stride + n <= src.len() && (rows - 1) * side + n <= weight.len());
    pick!(vote(src, stride, weight, side, (n, rows), clear))
}

/// The boundary edges at one row of pixel corners, from the region ids of the
/// pixel rows above (`up`) and below (`dn`), both with an extra `NONE` at
/// either end. Per corner: bit `d`, a boundary edge leaves it in direction `d`
/// (with the smaller id on its left; 0 = +x, 1 = +y, 2 = -x, 3 = -y); bit 4,
/// three or more edges meet there.
pub fn corner_row(up: &[u32], dn: &[u32], out: &mut [u8]) {
    assert!(up.len() == out.len() + 1 && dn.len() == out.len() + 1);
    pick!(corner_row(up, dn, out, 0))
}

/// The part of each column in the way from the output back to the picture
/// (see `CopyMap::column`).
#[derive(Default)]
pub struct Columns {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Columns {
    pub fn new(at: impl Iterator<Item = [f64; 2]>) -> Self {
        let (x, y) = at.map(|p| (p[0], p[1])).unzip();
        Self { x, y }
    }

    pub fn at(&self, i: usize) -> [f64; 2] {
        [self.x[i], self.y[i]]
    }
}

/// A colour that changes evenly: `colour` at `at`, `gx` / `gy` more per pixel.
pub struct Plane {
    pub colour: [f32; 4],
    pub at: [f64; 2],
    pub gx: [f32; 3],
    pub gy: [f32; 3],
}

/// The plane's colour, within 0..1, at the pixels from `x` on: the place of
/// pixel `i` is `centre + (cols.at(i) + row)`.
pub fn shade_run(
    cols: &Columns,
    x: usize,
    row: [f64; 2],
    centre: [f64; 2],
    plane: &Plane,
    out: &mut [[f32; 4]],
) {
    let (cx, cy) = (&cols.x[x..][..out.len()], &cols.y[x..][..out.len()]);
    pick!(shade_run(cx, cy, row, centre, plane, out))
}

/// The plane's colour, within 0..1, at the place `centre + (col + row)`.
#[inline(always)]
pub fn plane_at(col: [f64; 2], row: [f64; 2], centre: [f64; 2], g: &Plane) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: every x86-64 has SSE2; the arrays hold what is read.
        unsafe {
            let ld = |v: &[f64; 2]| _mm_loadu_pd(v.as_ptr());
            let at = _mm_add_pd(ld(&centre), _mm_add_pd(ld(&col), ld(&row)));
            let d = _mm_cvtpd_ps(_mm_sub_pd(at, ld(&g.at)));
            let (dx, dy) = (_mm_shuffle_ps::<0>(d, d), _mm_shuffle_ps::<0x55>(d, d));
            let slope = |v: &[f32; 3]| _mm_setr_ps(v[0], v[1], v[2], 0.0);
            let c = _mm_loadu_ps(g.colour.as_ptr());
            let v = _mm_add_ps(c, _mm_mul_ps(slope(&g.gx), dx));
            let v = _mm_add_ps(v, _mm_mul_ps(slope(&g.gy), dy));
            // The value second: NaN and -0 stay, as with `clamp`.
            let v = _mm_min_ps(_mm_set1_ps(1.0), _mm_max_ps(_mm_setzero_ps(), v));
            let mut out = [0.0f32; 4];
            _mm_storeu_ps(out.as_mut_ptr(), v);
            out[3] = g.colour[3];
            out
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let dx = (centre[0] + (col[0] + row[0]) - g.at[0]) as f32;
        let dy = (centre[1] + (col[1] + row[1]) - g.at[1]) as f32;
        let ch = |k: usize| (g.colour[k] + g.gx[k] * dx + g.gy[k] * dy).clamp(0.0, 1.0);
        [ch(0), ch(1), ch(2), g.colour[3]]
    }
}

/// Adds the pixels with `label` to `acc` in order: R, G, B and the column
/// (`x` is that of the first pixel). Returns how many there are.
pub fn sum_run(px: &[[f32; 4]], labels: &[u16], label: u16, x: f64, acc: &mut [f64; 4]) -> usize {
    assert!(px.len() == labels.len());
    pick!(sum_run(px, labels, label, x, acc))
}

/// Adds the pixels with `label` to the sums of a plane fit, in order. With
/// `v` = the colour (needs 0..1 here) and `dx`, the first three rows of `acc`
/// get `v`, `v * dx` and `v * dy`, the last one the squares of the colour and
/// `dy`. `x`: the column of the first pixel, less `cx`.
pub fn plane_run(
    px: &[[f32; 4]],
    labels: &[u16],
    label: u16,
    [x, cx, dy]: [f64; 3],
    acc: &mut [[f64; 4]; 4],
) {
    assert!(px.len() == labels.len());
    pick!(plane_run(px, labels, label, [x, cx, dy], acc))
}

/// Runs `body::$name`, compiled for AVX2 where the CPU has it: plain loops over
/// independent values that the compiler turns into wide ones.
macro_rules! wide {
    ($(#[$doc:meta])* pub fn $name:ident ( $($arg:ident : $t:ty),* $(,)? ) $(-> $r:ty)?) => {
        $(#[$doc])*
        pub fn $name($($arg: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                #[target_feature(enable = "avx2")]
                unsafe fn run($($arg: $t),*) $(-> $r)? {
                    body::$name($($arg),*)
                }
                // SAFETY: the CPU has AVX2.
                return unsafe { run($($arg),*) };
            }
            body::$name($($arg),*)
        }
    };
}

wide!(
    /// The point farthest from the segment `a`-`b` if any is farther than
    /// `start` (the first one on a tie), and how far that is.
    pub fn farthest(pts: &[[f64; 2]], a: [f64; 2], b: [f64; 2], start: f64) -> (f64, Option<usize>)
);
wide!(
    /// `out[i]`: the inner values of `v`, moved by `k` towards the middle of
    /// their two neighbours; those that are `fixed` stay.
    pub fn relax(v: &[f64], fixed: &[bool], k: f64, out: &mut [f64])
);
wide!(
    /// `out[i]`: the cosine of the turn at point `i + win` between the
    /// directions from `win` points before and to `win` points after.
    pub fn turns(x: &[f64], y: &[f64], win: usize, out: &mut [f64])
);
wide!(
    /// The distances between neighbouring points.
    pub fn steps(x: &[f64], y: &[f64], out: &mut [f64])
);
wide!(
    /// The sums of the normal equations for the two handle lengths of a cubic
    /// (see `trace::handle_lengths`), each in point order.
    pub fn normal_sums(x: &[f64], y: &[f64], u: &[f64], t1: [f64; 2], t2: [f64; 2]) -> [f64; 5]
);
wide!(
    /// The largest squared distance of the points from the cubic at their
    /// parameters, and the first point that has it (`None`: all are 0).
    pub fn bezier_error(x: &[f64], y: &[f64], u: &[f64], q: &[[f64; 2]; 4]) -> (f64, Option<usize>)
);
wide!(
    /// One Newton step of every parameter towards the nearest place on the
    /// cubic.
    pub fn reparameterize(x: &[f64], y: &[f64], q: &[[f64; 2]; 4], u: &mut [f64])
);

/// An edge of a polygon: the first sub-rows at or below its two points, and
/// the points.
pub type Edge = (u32, u32, [f64; 2], [f64; 2]);

/// Where edges cross the centres of a band's sub-rows.
pub struct Crossings {
    /// Sub-samples per pixel.
    ss: f64,
    /// Columns per row.
    limit: usize,
    /// The band's first sub-row, and the one after its last.
    first: usize,
    end: usize,
}

impl Crossings {
    pub fn new(ss: usize, limit: usize, first: usize, rows: usize) -> Self {
        assert!(limit < i32::MAX as usize);
        Self {
            ss: ss as f64,
            limit,
            first,
            end: first + rows,
        }
    }

    /// Adds to the band's rows, for every edge that crosses them, twice the
    /// first column whose centre is at or past the crossing, plus 1 for an edge
    /// that goes down.
    pub fn collect(&self, edges: impl Iterator<Item = Edge>, rows: &mut [Vec<u32>]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { self.collect_avx2(edges, rows) };
        }
        for e in edges {
            if let Some((sub, p, q, down)) = self.clip(e) {
                let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                for (r, row) in sub.clone().zip(&mut rows[sub.start - self.first..]) {
                    let yc = (r as f64 + 0.5) / self.ss;
                    let x = p[0] + (yc - p[1]) * dx / dy;
                    row.push(self.column(x) << 1 | down);
                }
            }
        }
    }

    /// The band's rows the edge crosses, its upper and its lower point (the
    /// rows are in the order of the points' y), and whether it goes down.
    #[inline(always)]
    fn clip(
        &self,
        (a, b, p, q): Edge,
    ) -> Option<(std::ops::Range<usize>, [f64; 2], [f64; 2], u32)> {
        let first = (a.min(b) as usize).max(self.first);
        let last = (a.max(b) as usize).min(self.end);
        if first >= last {
            None
        } else if a > b {
            Some((first..last, q, p, 0))
        } else {
            Some((first..last, p, q, 1))
        }
    }

    /// First column whose centre is at or past `x` (pixels), at most `limit`.
    #[inline(always)]
    fn column(&self, x: f64) -> u32 {
        let x = x * self.ss - 0.5;
        if x <= 0.0 {
            return 0;
        }
        let i = x as usize;
        if i >= self.limit {
            self.limit as u32
        } else {
            i as u32 + u32::from(x > i as f64)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn collect_avx2(&self, edges: impl Iterator<Item = Edge>, rows: &mut [Vec<u32>]) {
        use std::arch::x86_64::*;
        let k = |v: f64| _mm256_set1_pd(v);
        for e in edges {
            let Some((sub, p, q, down)) = self.clip(e) else {
                continue;
            };
            let (dx, dy) = (k(q[0] - p[0]), k(q[1] - p[1]));
            let mut r = _mm256_add_pd(k(sub.start as f64), _mm256_setr_pd(0.0, 1.0, 2.0, 3.0));
            for rows in rows[sub.start - self.first..sub.end - self.first].chunks_mut(4) {
                let yc = _mm256_div_pd(_mm256_add_pd(r, k(0.5)), k(self.ss));
                let rise = _mm256_mul_pd(_mm256_sub_pd(yc, k(p[1])), dx);
                let x = _mm256_add_pd(k(p[0]), _mm256_div_pd(rise, dy));
                // `column`: rounded up, within 0..=limit, 0 for NaN.
                let x = _mm256_sub_pd(_mm256_mul_pd(x, k(self.ss)), k(0.5));
                let x = _mm256_max_pd(x, _mm256_setzero_pd());
                let x = _mm256_ceil_pd(_mm256_min_pd(x, k(self.limit as f64)));
                let hit = _mm_or_si128(
                    _mm_slli_epi32::<1>(_mm256_cvttpd_epi32(x)),
                    _mm_set1_epi32(down as i32),
                );
                let mut hits = [0u32; 4];
                _mm_storeu_si128(hits.as_mut_ptr().cast(), hit);
                for (row, hit) in rows.iter_mut().zip(hits) {
                    row.push(hit);
                }
                r = _mm256_add_pd(r, k(4.0));
            }
        }
    }
}

/// Pixels per step of [`cover_span`].
pub const COVER_STEP: usize = 8;
wide!(
    /// Raises the coverage of pixels to that by the stroke of `edge`, which
    /// falls from 1 to 0 at the distance `reach`. `at`: the centre of the first
    /// pixel. Steps that are `full` (all 1) are left out.
    pub fn cover_span(
        at: [f64; 2],
        edge: ([f64; 2], [f64; 2]),
        reach: f64,
        cover: &mut [[f32; COVER_STEP]],
        full: &mut [bool],
    )
);

mod body {
    use super::COVER_STEP;

    #[inline(always)]
    pub fn cover_span(
        at: [f64; 2],
        (a, b): ([f64; 2], [f64; 2]),
        reach: f64,
        cover: &mut [[f32; COVER_STEP]],
        full: &mut [bool],
    ) {
        const PLACES: [f64; COVER_STEP] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        // `trace::seg_dist` for a row of points.
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dy * dy;
        let down = (at[1] - a[1]) * dy;
        for (i, (cover, full)) in cover.iter_mut().zip(full).enumerate() {
            if *full {
                continue;
            }
            let x0 = at[0] + (i * COVER_STEP) as f64;
            let mut c = [0.0f32; COVER_STEP];
            for (c, k) in c.iter_mut().zip(PLACES) {
                let x = x0 + k;
                let t = if len2 > 0.0 {
                    (((x - a[0]) * dx + down) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (qx, qy) = (a[0] + t * dx - x, a[1] + t * dy - at[1]);
                let d = (qx * qx + qy * qy).sqrt();
                *c = (reach - d).clamp(0.0, 1.0) as f32;
            }
            let mut all = true;
            for (cover, c) in cover.iter_mut().zip(c) {
                *cover = if c > *cover { c } else { *cover };
                all &= *cover == 1.0;
            }
            *full = all;
        }
    }

    /// Values computed at a time before something is done with them in order.
    const N: usize = 32;

    /// The first largest one of `d` above `best.0`.
    #[inline(always)]
    fn largest(d: &[f64], from: usize, best: &mut (f64, Option<usize>)) {
        for (i, &d) in d.iter().enumerate() {
            if d > best.0 {
                *best = (d, Some(from + i));
            }
        }
    }

    #[inline(always)]
    pub fn farthest(
        pts: &[[f64; 2]],
        a: [f64; 2],
        b: [f64; 2],
        start: f64,
    ) -> (f64, Option<usize>) {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dy * dy;
        let mut best = (start, None);
        let mut dist = [0.0; N];
        for (k, pts) in pts.chunks(N).enumerate() {
            for (d, p) in dist.iter_mut().zip(pts) {
                let t = if len2 > 0.0 {
                    (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (qx, qy) = (a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
                *d = (qx * qx + qy * qy).sqrt();
            }
            largest(&dist[..pts.len()], k * N, &mut best);
        }
        best
    }

    #[inline(always)]
    pub fn relax(v: &[f64], fixed: &[bool], k: f64, out: &mut [f64]) {
        let n = fixed.len();
        let (a, c, b, out) = (&v[..n], &v[1..][..n], &v[2..][..n], &mut out[..n]);
        for i in 0..n {
            let moved = c[i] + k * ((a[i] + b[i]) * 0.5 - c[i]);
            out[i] = if fixed[i] { c[i] } else { moved };
        }
    }

    #[inline(always)]
    pub fn turns(x: &[f64], y: &[f64], win: usize, out: &mut [f64]) {
        let n = out.len();
        let (px, py) = (&x[..n], &y[..n]);
        let (cx, cy) = (&x[win..][..n], &y[win..][..n]);
        let (qx, qy) = (&x[2 * win..][..n], &y[2 * win..][..n]);
        let unit = |x: f64, y: f64| {
            let l = (x * x + y * y).sqrt();
            let (ux, uy) = (x / l, y / l);
            if l > 1e-12 {
                (ux, uy)
            } else {
                (0.0, 0.0)
            }
        };
        for i in 0..n {
            let a = unit(cx[i] - px[i], cy[i] - py[i]);
            let b = unit(qx[i] - cx[i], qy[i] - cy[i]);
            out[i] = a.0 * b.0 + a.1 * b.1;
        }
    }

    #[inline(always)]
    pub fn steps(x: &[f64], y: &[f64], out: &mut [f64]) {
        let n = out.len();
        let (ax, bx) = (&x[..n], &x[1..][..n]);
        let (ay, by) = (&y[..n], &y[1..][..n]);
        for i in 0..n {
            let (dx, dy) = (bx[i] - ax[i], by[i] - ay[i]);
            out[i] = (dx * dx + dy * dy).sqrt();
        }
    }

    #[inline(always)]
    pub fn normal_sums(x: &[f64], y: &[f64], u: &[f64], t1: [f64; 2], t2: [f64; 2]) -> [f64; 5] {
        let n = x.len();
        let (p0, p3) = ([x[0], y[0]], [x[n - 1], y[n - 1]]);
        let mut sums = [0.0; 5];
        let mut terms = [[0.0; 5]; N];
        for ((x, y), u) in x.chunks(N).zip(y.chunks(N)).zip(u.chunks(N)) {
            let m = x.len();
            let (y, u) = (&y[..m], &u[..m]);
            for (i, v) in terms[..m].iter_mut().enumerate() {
                let t = u[i];
                let s = 1.0 - t;
                let (b0, b1, b2, b3) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
                let a1 = [t1[0] * b1, t1[1] * b1];
                let a2 = [t2[0] * b2, t2[1] * b2];
                let d = [
                    x[i] - (p0[0] * (b0 + b1) + p3[0] * (b2 + b3)),
                    y[i] - (p0[1] * (b0 + b1) + p3[1] * (b2 + b3)),
                ];
                *v = [
                    a1[0] * a1[0] + a1[1] * a1[1],
                    a1[0] * a2[0] + a1[1] * a2[1],
                    a2[0] * a2[0] + a2[1] * a2[1],
                    a1[0] * d[0] + a1[1] * d[1],
                    a2[0] * d[0] + a2[1] * d[1],
                ];
            }
            for v in &terms[..m] {
                for (s, v) in sums.iter_mut().zip(v) {
                    *s += v;
                }
            }
        }
        sums
    }

    #[inline(always)]
    fn bezier(q: &[[f64; 2]; 4], t: f64) -> (f64, f64) {
        let u = 1.0 - t;
        let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
        let at = |k: usize| w0 * q[0][k] + w1 * q[1][k] + w2 * q[2][k] + w3 * q[3][k];
        (at(0), at(1))
    }

    #[inline(always)]
    pub fn bezier_error(
        x: &[f64],
        y: &[f64],
        u: &[f64],
        q: &[[f64; 2]; 4],
    ) -> (f64, Option<usize>) {
        let mut best = (0.0, None);
        let mut dist = [0.0; N];
        for (k, ((x, y), u)) in x.chunks(N).zip(y.chunks(N)).zip(u.chunks(N)).enumerate() {
            let m = x.len();
            let (y, u, dist) = (&y[..m], &u[..m], &mut dist[..m]);
            for i in 0..m {
                let b = bezier(q, u[i]);
                let (dx, dy) = (b.0 - x[i], b.1 - y[i]);
                dist[i] = dx * dx + dy * dy;
            }
            largest(dist, k * N, &mut best);
        }
        best
    }

    #[inline(always)]
    pub fn reparameterize(x: &[f64], y: &[f64], q: &[[f64; 2]; 4], u: &mut [f64]) {
        let n = u.len();
        let (x, y) = (&x[..n], &y[..n]);
        let d = |a: usize, k: usize| q[a + 1][k] - q[a][k];
        let e = |a: usize, k: usize| q[a + 2][k] - 2.0 * q[a + 1][k] + q[a][k];
        for i in 0..n {
            let t = u[i];
            let s = 1.0 - t;
            let b = bezier(q, t);
            let v = [b.0 - x[i], b.1 - y[i]];
            let d1 = |k: usize| 3.0 * (s * s * d(0, k) + 2.0 * s * t * d(1, k) + t * t * d(2, k));
            let d2 = |k: usize| 6.0 * (s * e(0, k) + t * e(1, k));
            let (d1, d2) = ([d1(0), d1(1)], [d2(0), d2(1)]);
            let den = (d1[0] * d1[0] + d1[1] * d1[1]) + (v[0] * d2[0] + v[1] * d2[1]);
            let step = (t - (v[0] * d1[0] + v[1] * d1[1]) / den).clamp(0.0, 1.0);
            u[i] = if den.abs() < 1e-12 { t } else { step };
        }
    }
}

/// The nearest of some points in three dimensions, the first one on a tie:
/// eight are looked at side by side. The lanes left over at the end hold a
/// point that is too far away to be the nearest.
macro_rules! nearest_of {
    ($name:ident, $t:ty, $max:expr, $far_doc:literal, |$d:ident| $dist:expr) => {
        pub struct $name {
            at: Vec<[[$t; 8]; 3]>,
        }

        impl $name {
            #[doc = $far_doc]
            pub fn new(points: impl ExactSizeIterator<Item = [$t; 3]>, far: $t) -> Self {
                let mut at = vec![[[far; 8]; 3]; points.len().div_ceil(8)];
                for (i, p) in points.enumerate() {
                    for (c, v) in p.into_iter().enumerate() {
                        at[i / 8][c][i % 8] = v;
                    }
                }
                Self { at }
            }

            pub fn nearest(&self, c: [$t; 3]) -> usize {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    #[target_feature(enable = "avx2")]
                    unsafe fn wide(s: &$name, c: [$t; 3]) -> usize {
                        s.body(c)
                    }
                    // SAFETY: the CPU has AVX2.
                    return unsafe { wide(self, c) };
                }
                self.body(c)
            }

            #[inline(always)]
            fn body(&self, c: [$t; 3]) -> usize {
                let mut low = [$max; 8];
                let mut block = [0u32; 8];
                for (b, p) in self.at.iter().enumerate() {
                    for i in 0..8 {
                        let $d = [p[0][i] - c[0], p[1][i] - c[1], p[2][i] - c[2]];
                        let d = $dist;
                        let less = d < low[i];
                        low[i] = if less { d } else { low[i] };
                        block[i] = if less { b as u32 } else { block[i] };
                    }
                }
                let mut best = ($max, 0usize);
                for i in 0..8 {
                    let at = block[i] as usize * 8 + i;
                    if low[i] < best.0 || (low[i] == best.0 && at < best.1) {
                        best = (low[i], at);
                    }
                }
                best.1
            }
        }
    };
}

nearest_of!(
    Centroids8,
    i32,
    i32::MAX,
    "Fixed-point colours, weighted 2 : 4 : 3.",
    |d| 2 * d[0] * d[0] + 4 * d[1] * d[1] + 3 * d[2] * d[2]
);
nearest_of!(Palette, f32, f32::INFINITY, "Straight colours.", |d| d[0]
    * d[0]
    + d[1] * d[1]
    + d[2] * d[2]);

pub mod plain {
    use super::*;

    pub fn split_row(px: &[[f32; 4]], planes: &mut [f32], s: usize) -> u32 {
        split_from(px, planes, s, 0)
    }

    #[inline(always)]
    pub(super) fn split_from(px: &[[f32; 4]], planes: &mut [f32], s: usize, first: usize) -> u32 {
        let mut flags = 0;
        for (x, p) in px.iter().enumerate().skip(first) {
            for (c, &v) in p.iter().enumerate() {
                planes[c * s + PAD + x] = v;
            }
            let rgb = [p[0], p[1], p[2]];
            if p[3] >= 0.5 {
                if !rgb.iter().all(|&v| (0.0..=1.0).contains(&v)) {
                    flags |= WIDE;
                }
            } else {
                flags |= CLEAR;
            }
            if !rgb.iter().all(|v| v.is_finite()) {
                flags |= INFINITE;
            }
        }
        flags
    }

    pub fn pair_weights(
        a: &[f32],
        at: usize,
        b: &[f32],
        bt: usize,
        s: usize,
        range: &[f32; 512],
        scale: f32,
        ks: f32,
        out: &mut [f32],
    ) {
        for (i, o) in out.iter_mut().enumerate() {
            let e = |c: usize| b[bt + c * s + i] - a[at + c * s + i];
            let (r, g, b) = (e(0), e(1), e(2));
            let d = (r * r + g * g + b * b) * scale;
            // NaN counts as "near" (index 0).
            let near = if d < 512.0 { d } else { 0.0 };
            *o = if d >= 512.0 {
                0.0
            } else {
                ks * range[near as usize & 511]
            };
        }
    }

    pub fn filter_row(
        nb: &[f32],
        nat: &[usize],
        wt: &[f32],
        wat: &[usize],
        ct: usize,
        s: usize,
        w: usize,
        _general: bool,
        out: &mut [f32],
    ) {
        for x in 0..w {
            let mut sum = [0.0f32; 4];
            for (&n, &k) in nat.iter().zip(wat) {
                let mut k = wt[k + x];
                if nb[n + 3 * s + x] < 0.5 {
                    k = 0.0;
                }
                if k != 0.0 {
                    for c in 0..3 {
                        sum[c] += nb[n + c * s + x] * k;
                    }
                    sum[3] += k;
                }
            }
            let a = nb[ct + 3 * s + x];
            // Transparent pixels, and those without a neighbour, stay.
            let keep = a < 0.5 || sum[3] <= 0.0;
            for c in 0..3 {
                out[PAD + c * s + x] = if keep {
                    nb[ct + c * s + x]
                } else {
                    sum[c] / sum[3]
                };
            }
            out[PAD + 3 * s + x] = a;
        }
    }

    fn clamp01(v: f32) -> f32 {
        if v > 0.0 {
            v.min(1.0)
        } else {
            0.0
        }
    }

    pub fn bins_row(p: &[f32], s: usize, out: &mut [u32], first: usize) {
        let q = |v: f32| ((clamp01(v) * 255.0 + 0.5) as u32) >> 2;
        for (x, o) in out.iter_mut().enumerate().skip(first) {
            let at = |c: usize| p[c * s + PAD + x];
            *o = if at(3) >= 0.5 {
                (q(at(0)) << 12 | q(at(1)) << 6 | q(at(2))) + 1
            } else {
                0
            };
        }
    }

    pub fn luma_row(p: &[f32], s: usize, out: &mut [f32], first: usize) {
        for (x, o) in out.iter_mut().enumerate().skip(first) {
            let at = |c: usize| p[c * s + PAD + x];
            *o = if at(3) >= 0.5 {
                0.299 * at(0) + 0.587 * at(1) + 0.114 * at(2)
            } else {
                f32::NAN
            };
        }
    }

    /// 1 if `c` is below both sides by `drop`, 2 if above; a NaN side is
    /// skipped.
    fn side(c: f32, a: f32, b: f32, drop: f32) -> u64 {
        if a.min(b) - c >= drop {
            1
        } else if c - a.max(b) >= drop {
            2
        } else {
            0
        }
    }

    pub fn line_row(
        lum: &[f32],
        at: usize,
        v: usize,
        w: usize,
        k: usize,
        drop: f32,
        dark: &mut [u64],
        bright: &mut [u64],
    ) {
        for (word, x0) in (0..w).step_by(64).enumerate() {
            let (mut db, mut bb) = (0u64, 0u64);
            for x in x0..(x0 + 64).min(w) {
                let code = line_pixel(lum, at + x, v, x >= k && x + k < w, k, drop);
                db |= (code & 1) << (x - x0);
                bb |= (code >> 1) << (x - x0);
            }
            dark[word] = db;
            bright[word] = bb & !db;
        }
    }

    #[inline]
    pub(super) fn line_pixel(
        lum: &[f32],
        p: usize,
        v: usize,
        across: bool,
        k: usize,
        drop: f32,
    ) -> u64 {
        let c = lum[p];
        let mut code = 0;
        if across {
            code |= side(c, lum[p - k], lum[p + k], drop);
        }
        if v > 0 {
            code |= side(c, lum[p - v], lum[p + v], drop);
            if across {
                code |= side(c, lum[p - v - k], lum[p + v + k], drop);
                code |= side(c, lum[p + v - k], lum[p - v + k], drop);
            }
        }
        code
    }

    pub fn row_is_multiple(p: &[f32], s: usize, w: usize, scale: f32, first: usize) -> bool {
        (first..w).all(|x| {
            let at = |c: usize| p[c * s + PAD + x];
            !(at(3) >= 0.5)
                || (0..3).all(|c| {
                    let v = clamp01(at(c)) * scale;
                    v == v.trunc()
                })
        })
    }

    pub fn tally_row(
        px: &[[f32; 4]],
        bins: &[u32],
        slot: &mut [u32],
        keys: &mut [u32],
        sums: &mut [[f64; 4]],
        mut n: usize,
    ) -> usize {
        for (p, &b) in px.iter().zip(bins) {
            if b == 0 {
                continue;
            }
            let mut i = slot[b as usize] as usize;
            if i == 0 {
                keys[n] = b;
                sums[n] = [0.0; 4];
                n += 1;
                slot[b as usize] = n as u32;
                i = n;
            }
            let s = &mut sums[i - 1];
            for c in 0..3 {
                s[c] += p[c] as f64;
            }
            s[3] += 1.0;
        }
        n
    }

    pub fn equal_bits(a: &[u16], b: &[u16], out: &mut [u64], first: usize) {
        for (w, o) in out.iter_mut().enumerate().skip(first) {
            *o = u64::MAX;
            for (i, (a, b)) in a.iter().zip(b).skip(64 * w).take(64).enumerate() {
                *o ^= u64::from(a != b) << i;
            }
        }
    }

    pub fn majority_row(v: &Votes, at: usize, active: &mut [u64], line: &mut [u16]) {
        let (r, stride) = (v.side / 2, v.stride);
        for (w, bits) in active.iter_mut().enumerate() {
            let mut left = *bits;
            while left != 0 {
                let i = left.trailing_zeros() as usize;
                left &= left - 1;
                let c = at + 64 * w + i;
                let own = v.src[c];
                if own == v.clear {
                    *bits &= !(1 << i);
                    continue;
                }
                let next = [c - 1, c + 1, c - stride, c + stride];
                let other = next.into_iter().map(|p| v.src[p]).find(|&l| l != own);
                for label in [own, other.unwrap_or(own)] {
                    let mut sum = 0u16;
                    for (dy, k) in v.weight.chunks_exact(v.side).enumerate() {
                        let row = &v.src[c + dy * stride - r * stride - r..][..v.side];
                        for (&l, &k) in row.iter().zip(k) {
                            sum += if l == label { k } else { 0 };
                        }
                    }
                    if sum as u32 >= (v.total - sum) as u32 + v.margin as u32 && label != v.clear {
                        *bits &= !(1 << i);
                        line[64 * w + i] = label;
                        break;
                    }
                }
            }
        }
    }

    pub fn vote(
        src: &[u16],
        stride: usize,
        weight: &[f32],
        side: usize,
        (n, rows): (usize, usize),
        clear: u16,
    ) -> Option<u16> {
        let mut lab = [u32::MAX; SLOTS];
        let mut sum = [0.0f32; SLOTS];
        let mut used = 0;
        for y in 0..rows {
            let row = &src[y * stride..][..n];
            for (&l, &k) in row.iter().zip(&weight[y * side..]) {
                if l == clear {
                    continue;
                }
                let i = match lab[..used].iter().position(|&v| v == l as u32) {
                    Some(i) => i,
                    None if used == SLOTS => return None,
                    None => {
                        lab[used] = l as u32;
                        used += 1;
                        used - 1
                    }
                };
                sum[i] += k;
            }
        }
        Some(most(&lab, &sum, used))
    }

    /// The largest vote; equal votes go to the lowest label.
    pub(super) fn most(lab: &[u32; SLOTS], sum: &[f32; SLOTS], used: usize) -> u16 {
        let mut best = 0;
        for i in 1..used {
            if sum[i] > sum[best] || (sum[i] == sum[best] && lab[i] < lab[best]) {
                best = i;
            }
        }
        lab[best] as u16
    }

    pub fn corner_row(up: &[u32], dn: &[u32], out: &mut [u8], first: usize) {
        for (x, o) in out.iter_mut().enumerate().skip(first) {
            let (tl, tr, bl, br) = (up[x], up[x + 1], dn[x], dn[x + 1]);
            let deg =
                u8::from(tr != br) + u8::from(bl != br) + u8::from(tl != bl) + u8::from(tl != tr);
            *o = u8::from(tr < br)
                | u8::from(br < bl) << 1
                | u8::from(tl > bl) << 2
                | u8::from(tr > tl) << 3
                | u8::from(deg >= 3) << 4;
        }
    }

    pub fn shade_run(
        cx: &[f64],
        cy: &[f64],
        row: [f64; 2],
        centre: [f64; 2],
        g: &Plane,
        out: &mut [[f32; 4]],
    ) {
        for ((o, x), y) in out.iter_mut().zip(cx).zip(cy) {
            let dx = (centre[0] + (x + row[0]) - g.at[0]) as f32;
            let dy = (centre[1] + (y + row[1]) - g.at[1]) as f32;
            let ch = |k: usize| (g.colour[k] + g.gx[k] * dx + g.gy[k] * dy).clamp(0.0, 1.0);
            *o = [ch(0), ch(1), ch(2), g.colour[3]];
        }
    }

    pub fn sum_run(
        px: &[[f32; 4]],
        labels: &[u16],
        label: u16,
        x: f64,
        acc: &mut [f64; 4],
    ) -> usize {
        let mut n = 0;
        for (i, (v, _)) in px
            .iter()
            .zip(labels)
            .enumerate()
            .filter(|e| *e.1 .1 == label)
        {
            for c in 0..3 {
                acc[c] += v[c] as f64;
            }
            acc[3] += x + i as f64;
            n += 1;
        }
        n
    }

    /// Any colours: pixels that are not finite are left out, the others are
    /// clamped.
    pub fn plane_run(
        px: &[[f32; 4]],
        labels: &[u16],
        label: u16,
        [x, cx, dy]: [f64; 3],
        acc: &mut [[f64; 4]; 4],
    ) {
        for (i, (v, &l)) in px.iter().zip(labels).enumerate() {
            if l != label || !v[..3].iter().all(|v| v.is_finite()) {
                continue;
            }
            let dx = x + i as f64 - cx;
            let mut v = v.map(|v| v.clamp(0.0, 1.0) as f64);
            v[3] = dx;
            for c in 0..4 {
                acc[0][c] += v[c];
                acc[1][c] += v[c] * dx;
                acc[2][c] += v[c] * dy;
            }
            v[3] = dy;
            for c in 0..4 {
                acc[3][c] += v[c] * v[c];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    // SAFETY of all loads and stores here: the callers (the functions at the
    // top) checked that the slices hold what is read and written.

    /// Two pixels per register to four registers of one channel each.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_planes(p: *const f32) -> [__m256; 4] {
        // Pixels 0 and 4, 1 and 5, 2 and 6, 3 and 7.
        let q = |i: usize| {
            _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(_mm_loadu_ps(p.add(4 * i))),
                _mm_loadu_ps(p.add(4 * i + 16)),
            )
        };
        let (a, b, c, d) = (q(0), q(1), q(2), q(3));
        let (ab0, ab1) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
        let (cd0, cd1) = (_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
        [
            _mm256_shuffle_ps::<0x44>(ab0, cd0),
            _mm256_shuffle_ps::<0xee>(ab0, cd0),
            _mm256_shuffle_ps::<0x44>(ab1, cd1),
            _mm256_shuffle_ps::<0xee>(ab1, cd1),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn split_row(px: &[[f32; 4]], planes: &mut [f32], s: usize) -> u32 {
        let w = px.len();
        let (src, dst) = (px.as_ptr().cast::<f32>(), planes.as_mut_ptr());
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let half = _mm256_set1_ps(0.5);
        let ones = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        let (mut solid, mut finite, mut unit) = (ones, ones, ones);
        let mut x = 0;
        while x + 8 <= w {
            let v = load_planes(src.add(4 * x));
            let own = _mm256_cmp_ps::<_CMP_GE_OQ>(v[3], half);
            solid = _mm256_and_ps(solid, own);
            let mut inside = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for (c, &v) in v.iter().enumerate() {
                _mm256_storeu_ps(dst.add(c * s + PAD + x), v);
                if c < 3 {
                    let d = _mm256_sub_ps(v, v);
                    finite = _mm256_and_ps(finite, _mm256_cmp_ps::<_CMP_EQ_OQ>(d, zero));
                    inside = _mm256_and_ps(inside, _mm256_cmp_ps::<_CMP_GE_OQ>(v, zero));
                    inside = _mm256_and_ps(inside, _mm256_cmp_ps::<_CMP_LE_OQ>(v, one));
                }
            }
            unit = _mm256_and_ps(unit, _mm256_or_ps(inside, _mm256_andnot_ps(own, ones)));
            x += 8;
        }
        let flag = |m: __m256, f: u32| if _mm256_movemask_ps(m) == 0xff { 0 } else { f };
        flag(solid, CLEAR)
            | flag(finite, INFINITE)
            | flag(unit, WIDE)
            | plain::split_from(px, planes, s, x)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn pair_weights(
        a: &[f32],
        at: usize,
        b: &[f32],
        bt: usize,
        s: usize,
        range: &[f32; 512],
        scale: f32,
        ks: f32,
        out: &mut [f32],
    ) {
        let n = out.len();
        let (pa, pb) = (a.as_ptr().add(at), b.as_ptr().add(bt));
        let (sc, kv) = (_mm256_set1_ps(scale), _mm256_set1_ps(ks));
        let far = _mm256_set1_ps(512.0);
        let mut x = 0;
        while x + 8 <= n {
            let e = |c: usize| {
                let v = _mm256_sub_ps(
                    _mm256_loadu_ps(pb.add(c * s + x)),
                    _mm256_loadu_ps(pa.add(c * s + x)),
                );
                _mm256_mul_ps(v, v)
            };
            let d = _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(e(0), e(1)), e(2)), sc);
            // NaN counts as "near" (index 0).
            let near = _mm256_and_ps(d, _mm256_cmp_ps::<_CMP_LT_OQ>(d, far));
            let i = _mm256_and_si256(_mm256_cvttps_epi32(near), _mm256_set1_epi32(511));
            let k = _mm256_mul_ps(kv, _mm256_i32gather_ps::<4>(range.as_ptr(), i));
            let k = _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(d, far), k);
            _mm256_storeu_ps(out.as_mut_ptr().add(x), k);
            x += 8;
        }
        plain::pair_weights(a, at + x, b, bt + x, s, range, scale, ks, &mut out[x..]);
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_row(
        nb: &[f32],
        nat: &[usize],
        wt: &[f32],
        wat: &[usize],
        ct: usize,
        s: usize,
        w: usize,
        general: bool,
        out: &mut [f32],
    ) {
        if general {
            sums::<true>(nb, nat, wt, wat, ct, s, w, out);
        } else {
            sums::<false>(nb, nat, wt, wat, ct, s, w, out);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sums<const GENERAL: bool>(
        nb: &[f32],
        nat: &[usize],
        wt: &[f32],
        wat: &[usize],
        ct: usize,
        s: usize,
        w: usize,
        out: &mut [f32],
    ) {
        let (pn, pw, po) = (nb.as_ptr(), wt.as_ptr(), out.as_mut_ptr().add(PAD));
        let zero = _mm256_setzero_ps();
        let half = _mm256_set1_ps(0.5);
        // The last step may run into the pad (its values are never read).
        for x in (0..w).step_by(8) {
            let mut sum = [zero; 4];
            for (&n, &k) in nat.iter().zip(wat) {
                let q = pn.add(n + x);
                let mut k = _mm256_loadu_ps(pw.add(k + x));
                let mut on = zero;
                if GENERAL {
                    // Transparent neighbours do not count.
                    let clear = _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_loadu_ps(q.add(3 * s)), half);
                    k = _mm256_andnot_ps(clear, k);
                    on = _mm256_cmp_ps::<_CMP_NEQ_UQ>(k, zero);
                }
                for (c, sum) in sum.iter_mut().take(3).enumerate() {
                    let mut t = _mm256_mul_ps(_mm256_loadu_ps(q.add(c * s)), k);
                    if GENERAL {
                        // Nothing where the weight is 0, even times infinity.
                        t = _mm256_and_ps(t, on);
                    }
                    *sum = _mm256_add_ps(*sum, t);
                }
                sum[3] = _mm256_add_ps(sum[3], k);
            }
            let a = _mm256_loadu_ps(pn.add(ct + 3 * s + x));
            // Transparent pixels, and those without a neighbour, stay.
            let keep = _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(a, half),
                _mm256_cmp_ps::<_CMP_NGT_UQ>(sum[3], zero),
            );
            for c in 0..3 {
                let mut v = _mm256_div_ps(sum[c], sum[3]);
                if GENERAL {
                    v = _mm256_blendv_ps(v, _mm256_loadu_ps(pn.add(ct + c * s + x)), keep);
                }
                _mm256_storeu_ps(po.add(c * s + x), v);
            }
            _mm256_storeu_ps(po.add(3 * s + x), a);
        }
    }

    /// `clamp01`: NaN and what is not above 0 become 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn clamp01(v: __m256) -> __m256 {
        _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(1.0))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn bins_row(p: &[f32], s: usize, out: &mut [u32], _: usize) {
        let src = p.as_ptr().add(PAD);
        let mut x = 0;
        while x + 8 <= out.len() {
            let q = |c: usize| {
                let v = clamp01(_mm256_loadu_ps(src.add(c * s + x)));
                let v = _mm256_add_ps(_mm256_mul_ps(v, _mm256_set1_ps(255.0)), _mm256_set1_ps(0.5));
                _mm256_srli_epi32::<2>(_mm256_cvttps_epi32(v))
            };
            let rg = _mm256_or_si256(_mm256_slli_epi32::<12>(q(0)), _mm256_slli_epi32::<6>(q(1)));
            let bin = _mm256_add_epi32(_mm256_or_si256(rg, q(2)), _mm256_set1_epi32(1));
            let solid = _mm256_cmp_ps::<_CMP_GE_OQ>(
                _mm256_loadu_ps(src.add(3 * s + x)),
                _mm256_set1_ps(0.5),
            );
            _mm256_storeu_si256(
                out.as_mut_ptr().add(x).cast(),
                _mm256_and_si256(bin, _mm256_castps_si256(solid)),
            );
            x += 8;
        }
        plain::bins_row(p, s, out, x);
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn luma_row(p: &[f32], s: usize, out: &mut [f32], _: usize) {
        let src = p.as_ptr().add(PAD);
        let mut x = 0;
        while x + 8 <= out.len() {
            let v = |c: usize, k: f32| {
                _mm256_mul_ps(_mm256_set1_ps(k), _mm256_loadu_ps(src.add(c * s + x)))
            };
            let y = _mm256_add_ps(_mm256_add_ps(v(0, 0.299), v(1, 0.587)), v(2, 0.114));
            let solid = _mm256_cmp_ps::<_CMP_GE_OQ>(
                _mm256_loadu_ps(src.add(3 * s + x)),
                _mm256_set1_ps(0.5),
            );
            let y = _mm256_blendv_ps(_mm256_set1_ps(f32::NAN), y, solid);
            _mm256_storeu_ps(out.as_mut_ptr().add(x), y);
            x += 8;
        }
        plain::luma_row(p, s, out, x);
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn line_row(
        lum: &[f32],
        at: usize,
        v: usize,
        w: usize,
        k: usize,
        drop: f32,
        dark: &mut [u64],
        bright: &mut [u64],
    ) {
        let src = lum.as_ptr();
        let dv = _mm256_set1_ps(drop);
        // `f32::min` / `max`: a NaN side is skipped.
        let test = |c: __m256, a: __m256, b: __m256| {
            let nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(b, b);
            let lo = _mm256_blendv_ps(_mm256_min_ps(a, b), a, nan);
            let hi = _mm256_blendv_ps(_mm256_max_ps(a, b), a, nan);
            (
                _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_sub_ps(lo, c), dv),
                _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_sub_ps(c, hi), dv),
            )
        };
        for (word, x0) in (0..w).step_by(64).enumerate() {
            let end = (x0 + 64).min(w);
            let (mut db, mut bb) = (0u64, 0u64);
            let mut x = x0;
            while x < end {
                if x >= k && x + 8 + k <= w && x + 8 <= end {
                    let p = src.add(at + x);
                    let ld = |q: *const f32| _mm256_loadu_ps(q);
                    let c = ld(p);
                    let (mut dk, mut br) = test(c, ld(p.sub(k)), ld(p.add(k)));
                    if v > 0 {
                        let (u, d) = (p.sub(v), p.add(v));
                        for (a, b) in [(u, d), (u.sub(k), d.add(k)), (d.sub(k), u.add(k))] {
                            let (e, f) = test(c, ld(a), ld(b));
                            dk = _mm256_or_ps(dk, e);
                            br = _mm256_or_ps(br, f);
                        }
                    }
                    db |= (_mm256_movemask_ps(dk) as u64) << (x - x0);
                    bb |= (_mm256_movemask_ps(br) as u64) << (x - x0);
                    x += 8;
                } else {
                    let code = plain::line_pixel(lum, at + x, v, x >= k && x + k < w, k, drop);
                    db |= (code & 1) << (x - x0);
                    bb |= (code >> 1) << (x - x0);
                    x += 1;
                }
            }
            dark[word] = db;
            bright[word] = bb & !db;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn row_is_multiple(p: &[f32], s: usize, w: usize, scale: f32, _: usize) -> bool {
        let src = p.as_ptr().add(PAD);
        let sc = _mm256_set1_ps(scale);
        let mut x = 0;
        while x + 8 <= w {
            let whole = |c: usize| {
                let v = _mm256_mul_ps(clamp01(_mm256_loadu_ps(src.add(c * s + x))), sc);
                let t = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(v);
                _mm256_cmp_ps::<_CMP_EQ_OQ>(v, t)
            };
            let clear = _mm256_cmp_ps::<_CMP_NGE_UQ>(
                _mm256_loadu_ps(src.add(3 * s + x)),
                _mm256_set1_ps(0.5),
            );
            let all = _mm256_and_ps(_mm256_and_ps(whole(0), whole(1)), whole(2));
            if _mm256_movemask_ps(_mm256_or_ps(all, clear)) != 0xff {
                return false;
            }
            x += 8;
        }
        plain::row_is_multiple(p, s, w, scale, x)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn tally_row(
        px: &[[f32; 4]],
        bins: &[u32],
        slot: &mut [u32],
        keys: &mut [u32],
        sums: &mut [[f64; 4]],
        mut n: usize,
    ) -> usize {
        let one = _mm_set1_ps(1.0);
        for (p, &b) in px.iter().zip(bins) {
            if b == 0 {
                continue;
            }
            let mut i = slot[b as usize] as usize;
            if i == 0 {
                keys[n] = b;
                sums[n] = [0.0; 4];
                n += 1;
                slot[b as usize] = n as u32;
                i = n;
            }
            let s = sums[i - 1].as_mut_ptr();
            let v = _mm_blend_ps::<8>(_mm_loadu_ps(p.as_ptr()), one);
            _mm256_storeu_pd(s, _mm256_add_pd(_mm256_loadu_pd(s), _mm256_cvtps_pd(v)));
        }
        n
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn equal_bits(a: &[u16], b: &[u16], out: &mut [u64], _: usize) {
        let mut w = 0;
        while w < out.len() && 64 * w + 64 <= a.len() {
            let same = |i: usize| {
                let at = 64 * w + 16 * i;
                _mm256_cmpeq_epi16(
                    _mm256_loadu_si256(a.as_ptr().add(at).cast()),
                    _mm256_loadu_si256(b.as_ptr().add(at).cast()),
                )
            };
            let half = |i: usize| {
                let v = _mm256_packs_epi16(same(i), same(i + 1));
                _mm256_movemask_epi8(_mm256_permute4x64_epi64::<0b11_01_10_00>(v)) as u32 as u64
            };
            out[w] = half(0) | half(2) << 32;
            w += 1;
        }
        plain::equal_bits(a, b, out, w);
    }

    /// The votes for each of 16 pixels' `label`. `first` is the first pixel of
    /// the window of the first one.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn count(v: &Votes, first: *const u16, label: __m256i) -> __m256i {
        let mut sum = _mm256_setzero_si256();
        for (dy, k) in v.weight.chunks_exact(v.side).enumerate() {
            let row = first.add(dy * v.stride);
            for (dx, &k) in k.iter().enumerate() {
                let hit = _mm256_cmpeq_epi16(_mm256_loadu_si256(row.add(dx).cast()), label);
                sum = _mm256_add_epi16(sum, _mm256_and_si256(hit, _mm256_set1_epi16(k as i16)));
            }
        }
        sum
    }

    /// A bit per 16-bit lane of a mask.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn bits16(m: __m256i) -> u64 {
        let (lo, hi) = (_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
        _mm_movemask_epi8(_mm_packs_epi16(lo, hi)) as u32 as u64
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn majority_row(v: &Votes, at: usize, active: &mut [u64], line: &mut [u16]) {
        let (r, stride) = (v.side / 2, v.stride as isize);
        let clear = _mm256_set1_epi16(v.clear as i16);
        let margin = _mm256_set1_epi16(v.margin as i16);
        let near = [
            1,
            -1,
            stride,
            -stride,
            stride + 1,
            stride - 1,
            1 - stride,
            -1 - stride,
        ];
        let same = |a, b| _mm256_cmpeq_epi16(a, b);
        for (w, bits) in active.iter_mut().enumerate() {
            for q in 0..4 {
                let mut left = *bits >> (16 * q) & 0xffff;
                if left == 0 {
                    continue;
                }
                let c = v.src.as_ptr().add(at + 64 * w + 16 * q);
                let first = c.sub(r * v.stride + r);
                let own = _mm256_loadu_si256(c.cast());
                left &= !bits16(same(own, clear));
                // The leading label with its votes, the most votes of another
                // one, and those of the labels not looked at yet.
                let mut label = own;
                let mut best = count(v, first, own);
                let mut second = _mm256_setzero_si256();
                let mut rest = _mm256_sub_epi16(_mm256_set1_epi16(v.total as i16), best);
                let mut seen = [own; 9];
                let mut k = 0;
                loop {
                    let need = _mm256_adds_epu16(_mm256_max_epu16(second, rest), margin);
                    let mut won = left & bits16(same(_mm256_max_epu16(best, need), best));
                    left &= !won;
                    let mut to = [0u16; 16];
                    _mm256_storeu_si256(to.as_mut_ptr().cast(), label);
                    while won != 0 {
                        let i = won.trailing_zeros() as usize;
                        won &= won - 1;
                        line[64 * w + 16 * q + i] = to[i];
                    }
                    // The next label that some pixel left has not looked at.
                    let mut next = None;
                    while left != 0 && k < near.len() && next.is_none() {
                        let l = _mm256_loadu_si256(c.offset(near[k]).cast());
                        let mut old = same(l, own);
                        for &s in &seen[1..=k] {
                            old = _mm256_or_si256(old, same(l, s));
                        }
                        k += 1;
                        seen[k] = l;
                        if left & !bits16(old) != 0 {
                            next = Some((l, old));
                        }
                    }
                    let Some((l, old)) = next else {
                        break;
                    };
                    let votes = _mm256_andnot_si256(old, count(v, first, l));
                    rest = _mm256_sub_epi16(rest, votes);
                    let votes = _mm256_andnot_si256(same(l, clear), votes);
                    let ahead = _mm256_andnot_si256(
                        same(votes, best),
                        same(_mm256_max_epu16(votes, best), votes),
                    );
                    second = _mm256_max_epu16(second, _mm256_min_epu16(votes, best));
                    best = _mm256_max_epu16(best, votes);
                    label = _mm256_blendv_epi8(label, l, ahead);
                }
                *bits = *bits & !(0xffff << (16 * q)) | left << (16 * q);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn vote(
        src: &[u16],
        stride: usize,
        weight: &[f32],
        side: usize,
        (n, rows): (usize, usize),
        clear: u16,
    ) -> Option<u16> {
        let mut lab = [u32::MAX; SLOTS];
        let mut labels = _mm256_set1_epi32(-1);
        let mut sum = _mm256_setzero_ps();
        let mut used = 0;
        for y in 0..rows {
            let (s, k) = (src.as_ptr().add(y * stride), weight.as_ptr().add(y * side));
            for x in 0..n {
                let l = *s.add(x);
                let v = _mm256_set1_epi32(l as i32);
                let mut hit = _mm256_cmpeq_epi32(labels, v);
                if _mm256_testz_si256(hit, hit) != 0 {
                    if l == clear {
                        continue;
                    }
                    if used == SLOTS {
                        return None;
                    }
                    lab[used] = l as u32;
                    used += 1;
                    labels = _mm256_loadu_si256(lab.as_ptr().cast());
                    hit = _mm256_cmpeq_epi32(labels, v);
                }
                let k = _mm256_broadcast_ss(&*k.add(x));
                sum = _mm256_add_ps(sum, _mm256_and_ps(_mm256_castsi256_ps(hit), k));
            }
        }
        let mut votes = [0.0f32; SLOTS];
        _mm256_storeu_ps(votes.as_mut_ptr(), sum);
        Some(plain::most(&lab, &votes, used))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn corner_row(up: &[u32], dn: &[u32], out: &mut [u8], _: usize) {
        let (pu, pd) = (up.as_ptr(), dn.as_ptr());
        // Unsigned order through signed comparisons.
        let flip = _mm256_set1_epi32(i32::MIN);
        let one = |k: i32| _mm256_set1_epi32(k);
        let bytes = _mm256_setr_epi8(
            0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let mut x = 0;
        while x + 8 <= out.len() {
            let ld = |p: *const u32| _mm256_xor_si256(_mm256_loadu_si256(p.cast()), flip);
            let (tl, tr) = (ld(pu.add(x)), ld(pu.add(x + 1)));
            let (bl, br) = (ld(pd.add(x)), ld(pd.add(x + 1)));
            let same = |a, b| _mm256_cmpeq_epi32(a, b);
            // All ones (-1) where there is no edge.
            let (s0, s1, s2, s3) = (same(tr, br), same(bl, br), same(tl, bl), same(tl, tr));
            let none = _mm256_and_si256(_mm256_and_si256(s0, s1), _mm256_and_si256(s2, s3));
            let bits = if _mm256_movemask_epi8(none) == -1 {
                // Most corners lie inside a region.
                _mm256_setzero_si256()
            } else {
                let out = |a, b, k| _mm256_and_si256(_mm256_cmpgt_epi32(a, b), one(k));
                let o = _mm256_or_si256(
                    _mm256_or_si256(out(br, tr, 1), out(bl, br, 2)),
                    _mm256_or_si256(out(tl, bl, 4), out(tr, tl, 8)),
                );
                // Minus the edges missing: three or four edges leave -1 or 0.
                let missing = _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3));
                let junction = _mm256_cmpgt_epi32(missing, one(-2));
                _mm256_or_si256(o, _mm256_and_si256(junction, one(16)))
            };
            let b = _mm256_shuffle_epi8(bits, bytes);
            let v = _mm256_cvtsi256_si32(b) as u32 as u64
                | (_mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(b)) as u32 as u64) << 32;
            out.as_mut_ptr().add(x).cast::<u64>().write_unaligned(v);
            x += 8;
        }
        plain::corner_row(up, dn, out, x);
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn shade_run(
        cx: &[f64],
        cy: &[f64],
        row: [f64; 2],
        centre: [f64; 2],
        g: &Plane,
        out: &mut [[f32; 4]],
    ) {
        let n = out.len();
        let to = |c: *const f64, k: usize| {
            let (r, m, a) = (
                _mm256_set1_pd(row[k]),
                _mm256_set1_pd(centre[k]),
                _mm256_set1_pd(g.at[k]),
            );
            let half = |p: *const f64| {
                let v = _mm256_add_pd(m, _mm256_add_pd(_mm256_loadu_pd(p), r));
                _mm256_cvtpd_ps(_mm256_sub_pd(v, a))
            };
            _mm256_set_m128(half(c.add(4)), half(c))
        };
        let gx = g.gx.map(|v| _mm256_set1_ps(v));
        let gy = g.gy.map(|v| _mm256_set1_ps(v));
        let c = g.colour.map(|v| _mm256_set1_ps(v));
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let mut x = 0;
        while x + 8 <= n {
            let (dx, dy) = (to(cx.as_ptr().add(x), 0), to(cy.as_ptr().add(x), 1));
            let ch = |k: usize| {
                let v = _mm256_add_ps(c[k], _mm256_mul_ps(gx[k], dx));
                let v = _mm256_add_ps(v, _mm256_mul_ps(gy[k], dy));
                // The value second: NaN and -0 stay, as with `clamp`.
                _mm256_min_ps(one, _mm256_max_ps(zero, v))
            };
            let (r, g, b) = (ch(0), ch(1), ch(2));
            let (rg0, rg1) = (_mm256_unpacklo_ps(r, g), _mm256_unpackhi_ps(r, g));
            let (ba0, ba1) = (_mm256_unpacklo_ps(b, c[3]), _mm256_unpackhi_ps(b, c[3]));
            let q = [
                _mm256_shuffle_ps::<0x44>(rg0, ba0),
                _mm256_shuffle_ps::<0xee>(rg0, ba0),
                _mm256_shuffle_ps::<0x44>(rg1, ba1),
                _mm256_shuffle_ps::<0xee>(rg1, ba1),
            ];
            for (i, q) in q.into_iter().enumerate() {
                let to = out.as_mut_ptr().add(x + i).cast::<f32>();
                _mm_storeu_ps(to, _mm256_castps256_ps128(q));
                _mm_storeu_ps(to.add(16), _mm256_extractf128_ps::<1>(q));
            }
            x += 8;
        }
        plain::shade_run(&cx[x..], &cy[x..], row, centre, g, &mut out[x..]);
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sum_run(
        px: &[[f32; 4]],
        labels: &[u16],
        label: u16,
        x: f64,
        acc: &mut [f64; 4],
    ) -> usize {
        let mut sum = _mm256_loadu_pd(acc.as_ptr());
        let mut at = _mm256_set1_pd(x);
        let one = _mm256_set1_pd(1.0);
        let mut n = 0;
        for (v, &l) in px.iter().zip(labels) {
            if l == label {
                let v = _mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr()));
                sum = _mm256_add_pd(sum, _mm256_blend_pd::<8>(v, at));
                n += 1;
            }
            at = _mm256_add_pd(at, one);
        }
        _mm256_storeu_pd(acc.as_mut_ptr(), sum);
        n
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn plane_run(
        px: &[[f32; 4]],
        labels: &[u16],
        label: u16,
        [x, cx, dy]: [f64; 3],
        acc: &mut [[f64; 4]; 4],
    ) {
        let mut a = acc.map(|r| _mm256_loadu_pd(r.as_ptr()));
        let mut at = _mm256_set1_pd(x);
        let (one, cx, dy) = (_mm256_set1_pd(1.0), _mm256_set1_pd(cx), _mm256_set1_pd(dy));
        for (v, &l) in px.iter().zip(labels) {
            if l == label {
                let v = _mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr()));
                let dx = _mm256_sub_pd(at, cx);
                let (vx, vy) = (_mm256_blend_pd::<8>(v, dx), _mm256_blend_pd::<8>(v, dy));
                a[0] = _mm256_add_pd(a[0], vx);
                a[1] = _mm256_add_pd(a[1], _mm256_mul_pd(vx, dx));
                a[2] = _mm256_add_pd(a[2], _mm256_mul_pd(vx, dy));
                a[3] = _mm256_add_pd(a[3], _mm256_mul_pd(vy, vy));
            }
            at = _mm256_add_pd(at, one);
        }
        for (r, a) in acc.iter_mut().zip(a) {
            _mm256_storeu_pd(r.as_mut_ptr(), a);
        }
    }
}
