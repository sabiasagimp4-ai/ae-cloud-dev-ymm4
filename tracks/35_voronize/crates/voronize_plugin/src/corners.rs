//! Corner Smooth (whole-frame post pass)
//!
//! Scoped port of loilo-inc/smooth (Apache-2.0): its "up corner"
//! (mode 3) and "down corner" (mode 5), which are exactly the
//! 1px-staircase shape a Voronoi seam produces. Coverage comes
//! from the counted length of the flat run on each side of the
//! corner (a triangle-area ratio), not a fixed-radius blur. The
//! rarer single-pixel protrusion/notch cases of the original are
//! not ported — Voronoi seams are long diagonals, not spikes.
//! Works on straight RGBA; every blend reads the picture as it was.
//!
//! The runs only depend on which neighbouring pixels differ, so that is
//! worked out once for all of them (`Steps`). The corners are then looked at
//! by bands of rows side by side; what they blend is written afterwards, in
//! the order of the corners, because blends can overlap.

use ae_plugin_kit::parallel::{new_rows, par_map, par_rows};

#[derive(Clone, Copy, Default)]
struct CornerRun {
    start: f32,
    end: f32,
    length: i32,
    fill: i32,
}

/// Two pixels "differ" when their 4-channel straight delta
/// exceeds ~4% of the maximum — the original smooth tool's
/// default sensitivity. An exact-equality threshold would treat
/// near-identical neighbouring cells as separate flat regions,
/// fragmenting every run length to 0 and silently turning the
/// whole pass into a no-op on photographic content.
#[inline(always)]
fn pixels_differ(pa: &[f32; 4], pb: &[f32; 4]) -> bool {
    let d = (pa[0] - pb[0]).abs()
        + (pa[1] - pb[1]).abs()
        + (pa[2] - pb[2]).abs()
        + (pa[3] - pb[3]).abs();
    d > 0.04
}

/// The pixel differs from the next one (in memory).
const RIGHT: u8 = 1;
/// It differs from the one below.
const DOWN: u8 = 2;
/// On the first pixel of a row: not all of the row is opaque.
const CLEAR: u8 = 4;

/// Per pixel which of its neighbours it differs from.
struct Steps {
    width: i32,
    flags: Vec<u8>,
}

impl Steps {
    fn new(px: &[[f32; 4]], w: usize, h: usize, workers: usize) -> Self {
        // SAFETY: `steps_row` writes the whole row.
        let flags = unsafe {
            new_rows(w * h, w, BAND, workers, |first, rows| {
                for (y, out) in (first..).zip(rows.chunks_mut(w)) {
                    let at = y * w;
                    let row = &px[at..at + w];
                    let below = if y + 1 < h { &px[at + w..][..w] } else { row };
                    steps_row(row, px.get(at + w), below, out);
                }
            })
        };
        Self {
            width: w as i32,
            flags,
        }
    }
}

/// Eight pixels ahead of the walk along the corners of a row, so that their
/// surroundings are in the cache by then.
#[inline(always)]
fn fetch(px: &[[f32; 4]], at: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a hint; SSE is always there.
    unsafe {
        use std::arch::x86_64::*;
        _mm_prefetch::<_MM_HINT_T0>(px.as_ptr().wrapping_add(at).cast());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (px, at);
}

/// The flags of one row; `next` is the pixel after it in memory.
fn steps_row(row: &[[f32; 4]], next: Option<&[f32; 4]>, below: &[[f32; 4]], out: &mut [u8]) {
    assert!(below.len() == row.len() && out.len() == row.len());
    let (done, mut opaque) = steps_many(row, below, out);
    for i in done..row.len() {
        let after = row.get(i + 1).or(next).unwrap_or(&row[i]);
        out[i] = u8::from(pixels_differ(&row[i], after)) * RIGHT
            | u8::from(pixels_differ(&row[i], &below[i])) * DOWN;
        opaque &= row[i][3] == 1.0;
    }
    if !opaque {
        out[0] |= CLEAR;
    }
}

/// The part of `steps_row` that goes many pixels at a time, if this CPU can.
fn steps_many(row: &[[f32; 4]], below: &[[f32; 4]], out: &mut [u8]) -> (usize, bool) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { steps_wide(row, below, out) };
    }
    let _ = (row, below, out);
    (0, true)
}

/// `steps_row` eight pixels at a time; returns how many are
/// done and whether these are all opaque.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn steps_wide(row: &[[f32; 4]], below: &[[f32; 4]], out: &mut [u8]) -> (usize, bool) {
    use std::arch::x86_64::*;
    let none = _mm256_set1_ps(-0.0);
    // Bits of the pixels `a..a + 8` that differ from those from `b` on.
    let differ = |a: *const [f32; 4], b: *const [f32; 4]| {
        let gap = |i: usize| {
            let (a, b) = (a.add(i).cast::<f32>(), b.add(i).cast::<f32>());
            _mm256_andnot_ps(none, _mm256_sub_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)))
        };
        let half = |i: usize| {
            let (p, q) = (gap(i), gap(i + 2));
            let (lo, hi) = (_mm256_unpacklo_ps(p, q), _mm256_unpackhi_ps(p, q));
            (lo, hi)
        };
        let ((l0, h0), (l1, h1)) = (half(0), half(4));
        // Pixels 0 2 4 6 1 3 5 7 in every sum.
        let even =
            |a, b| _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(a), _mm256_castps_pd(b)));
        let odd =
            |a, b| _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(a), _mm256_castps_pd(b)));
        let sum = _mm256_add_ps(even(l0, l1), odd(l0, l1));
        let sum = _mm256_add_ps(sum, even(h0, h1));
        let sum = _mm256_add_ps(sum, odd(h0, h1));
        _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(sum, _mm256_set1_ps(0.04)))
    };
    let one = _mm256_set1_ps(1.0);
    let mut opaque = _mm256_cmp_ps::<_CMP_EQ_OQ>(one, one);
    let mut i = 0;
    // The last pixel's neighbour is not in the row.
    while i + 9 <= row.len() {
        let a = row.as_ptr().add(i);
        let right = _mm256_and_si256(differ(a, a.add(1)), _mm256_set1_epi32(RIGHT as i32));
        for k in 0..4 {
            let two = _mm256_loadu_ps(a.add(2 * k).cast());
            opaque = _mm256_and_ps(opaque, _mm256_cmp_ps::<_CMP_EQ_OQ>(two, one));
        }
        let down = _mm256_and_si256(
            differ(a, below.as_ptr().add(i)),
            _mm256_set1_epi32(DOWN as i32),
        );
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let flags = _mm256_permutevar8x32_epi32(_mm256_or_si256(right, down), order);
        let (lo, hi) = (
            _mm256_castsi256_si128(flags),
            _mm256_extracti128_si256::<1>(flags),
        );
        let bytes = _mm_packs_epi16(_mm_packs_epi32(lo, hi), _mm_setzero_si128());
        _mm_storel_epi64(out.as_mut_ptr().add(i).cast(), bytes);
        i += 8;
    }
    (i, _mm256_movemask_ps(opaque) & 0x88 == 0x88)
}

/// `b` is a neighbour of `a`: beside, above or below it.
#[inline(always)]
fn corner_differ(steps: &Steps, a: i32, b: i32) -> bool {
    let (first, flag) = if b == a + 1 {
        (a, RIGHT)
    } else if a == b + 1 {
        (b, RIGHT)
    } else {
        debug_assert_eq!((a - b).abs(), steps.width);
        (a.min(b), DOWN)
    };
    steps.flags[first as usize] & flag != 0
}

fn corner_same(steps: &Steps, a: i32, b: i32) -> bool {
    !corner_differ(steps, a, b)
}

/// Blended pixels: where they belong and their values, in the order in which
/// they are to be written, by bands of rows.
struct Writes {
    per_band: u32,
    bands: Vec<Vec<(u32, [f32; 4])>>,
}

/// Straight-colour blend of `target` toward `ref`, weighted by
/// ratio (1 = pure target), written at `out_target`. A
/// fully-transparent side contributes no colour, only coverage.
fn corner_blend_pixel(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    target: i32,
    ref_: i32,
    out_target: i32,
    ratio: f32,
) {
    let t = in_rgba[target as usize];
    let r = in_rgba[ref_ as usize];
    let inv = 1.0 - ratio;
    let mut o = [0.0; 4];
    if t[3] <= 0.0 {
        o[0] = r[0];
        o[1] = r[1];
        o[2] = r[2];
    } else if r[3] <= 0.0 {
        o[0] = t[0];
        o[1] = t[1];
        o[2] = t[2];
    } else {
        o[0] = t[0] * ratio + r[0] * inv;
        o[1] = t[1] * ratio + r[1] * inv;
        o[2] = t[2] * ratio + r[2] * inv;
    }
    o[3] = t[3] * ratio + r[3] * inv;
    let to = out_target as u32;
    out.bands[(to / out.per_band) as usize].push((to, o));
}

// ---- up corner: run lengths ----

#[allow(clippy::too_many_arguments)]
fn corner_up_left_count(
    buf: &Steps,
    width: i32,
    height: i32,
    i: i32,
    j: i32,
    in_target: i32,
    core: &mut [CornerRun; 4],
    recheck: bool,
) {
    let mut len = 1i32;
    loop {
        let ct = in_target - (len - 1);
        if corner_differ(buf, ct, ct - 1) {
            core[0].start = (i + 1) as f32;
            core[0].end = (i + 1) as f32 - len as f32;
            core[0].fill = 1;
            break;
        }
        let ct = in_target - width - (len - 1);
        if corner_differ(buf, ct, ct - 1) {
            core[0].start = (i + 1) as f32;
            core[0].end = (i + 1) as f32 - len as f32;
            if width - 2 > i
                && i > 2
                && height - 2 > j
                && j > 2
                && !recheck
                && corner_differ(buf, ct - 1, ct - 1 - width)
            {
                let mut sc = [CornerRun::default(); 4];
                let si = i - len;
                let sj = j - 1;
                corner_up_left_count(buf, width, height, si, sj, sj * width + si, &mut sc, true);
                if sc[0].length - len == 1 {
                    core[0].end -= 0.5;
                }
            }
            break;
        }
        len += 1;
        if i - len <= 1 {
            len = i - 1;
            core[0].start = (i + 1) as f32;
            core[0].end = (i + 1) as f32 - len as f32;
            break;
        }
    }
    core[0].length = len;
}

#[allow(clippy::too_many_arguments)]
fn corner_up_right_count(
    buf: &Steps,
    width: i32,
    height: i32,
    i: i32,
    j: i32,
    in_target: i32,
    core: &mut [CornerRun; 4],
    recheck: bool,
) {
    let mut len = 0i32;
    let ct = in_target + width;
    if corner_differ(buf, ct, ct + 1) && corner_same(buf, in_target + 1, in_target + 1 + width) {
        core[1].length = 0;
        return;
    }
    len += 1;
    if (i + 1) + len >= (width - 1) {
        len = width - 1 - (i + 1);
        core[1].start = (i + 1) as f32;
        core[1].end = (i + 1) as f32 + len as f32;
        core[1].length = len;
        return;
    }
    loop {
        let ct = in_target + len;
        if corner_differ(buf, ct, ct + 1) {
            core[1].start = (i + 1) as f32;
            core[1].end = (i + 1 + len) as f32;
            core[1].fill = 1;
            break;
        }
        let ct = in_target + width + len;
        if corner_differ(buf, ct, ct + 1) {
            core[1].start = (i + 1) as f32;
            core[1].end = (i + 1 + len) as f32;
            if width - 2 > i
                && i > 2
                && height - 2 > j
                && j > 2
                && !recheck
                && corner_differ(buf, ct, ct + 1)
            {
                let mut sc = [CornerRun::default(); 4];
                let si = i + len;
                let sj = j + 1;
                corner_up_right_count(buf, width, height, si, sj, sj * width + si, &mut sc, true);
                if len - sc[1].length == 1 && sc[1].length != 0 {
                    core[1].end -= 0.5;
                }
            }
            break;
        }
        len += 1;
        if (i + 1) + len >= (width - 1) {
            len = width - 1 - (i + 1);
            core[1].start = (i + 1) as f32;
            core[1].end = (i + 1) as f32 + len as f32;
            break;
        }
    }
    core[1].length = len;
}

#[allow(clippy::too_many_arguments)]
fn corner_up_top_count(
    buf: &Steps,
    width: i32,
    height: i32,
    i: i32,
    j: i32,
    in_target: i32,
    core: &mut [CornerRun; 4],
    recheck: bool,
) {
    let mut len = 0i32;
    let ct = in_target - 1;
    if corner_differ(buf, ct, ct - width)
        && corner_same(buf, in_target - width, in_target - 1 - width)
    {
        core[2].length = 0;
        core[2].start = j as f32;
        core[2].end = core[2].start;
        return;
    }
    len += 1;
    if j - len <= 1 {
        len = j - 1;
        core[2].start = j as f32;
        core[2].end = (j - len) as f32;
        core[2].length = len;
        return;
    }
    loop {
        let ct = in_target - len * width;
        if corner_differ(buf, ct, ct - width) {
            core[2].start = j as f32;
            core[2].end = (j - len) as f32;
            core[2].fill = 1;
            break;
        }
        let ct = in_target - len * width - 1;
        if corner_differ(buf, ct, ct - width) {
            core[2].start = j as f32;
            core[2].end = (j - len) as f32;
            if width - 2 > i
                && i > 2
                && height - 2 > j
                && j > 2
                && !recheck
                && corner_differ(buf, ct, ct + 1)
            {
                let mut sc = [CornerRun::default(); 4];
                let si = i - 1;
                let sj = j - len;
                corner_up_top_count(buf, width, height, si, sj, sj * width + si, &mut sc, true);
                if len - sc[2].length == 1 && sc[2].length != 0 {
                    core[2].end += 0.5;
                }
            }
            break;
        }
        len += 1;
        if j - len <= 1 {
            len = j - 1;
            core[2].start = j as f32;
            core[2].end = (j - len) as f32;
            break;
        }
    }
    core[2].length = len;
}

#[allow(clippy::too_many_arguments)]
fn corner_up_bottom_count(
    buf: &Steps,
    width: i32,
    height: i32,
    i: i32,
    j: i32,
    in_target: i32,
    core: &mut [CornerRun; 4],
    recheck: bool,
) {
    let mut len = 1i32;
    loop {
        let ct = in_target + (len - 1) * width;
        if corner_differ(buf, ct, ct + width) {
            core[3].start = j as f32;
            core[3].end = (j + len) as f32;
            core[3].fill = 1;
            break;
        }
        let ct = in_target + (len - 1) * width + 1;
        if corner_differ(buf, ct, ct + width) {
            core[3].start = j as f32;
            core[3].end = (j + len) as f32;
            if width - 2 > i
                && i > 2
                && height - 2 > j
                && j > 2
                && !recheck
                && corner_differ(buf, ct + width, ct + width + 1)
            {
                let mut sc = [CornerRun::default(); 4];
                let si = i + 1;
                let sj = j + len;
                corner_up_bottom_count(buf, width, height, si, sj, sj * width + si, &mut sc, true);
                if sc[3].length - len == 1 {
                    core[3].end += 0.5;
                }
            }
            break;
        }
        len += 1;
        if j + len >= height - 1 {
            len = height - 1 - j;
            core[3].start = j as f32;
            core[3].end = (j + len) as f32;
            break;
        }
    }
    core[3].length = len;
}

// ---- down corner: run lengths ----

#[allow(clippy::too_many_arguments)]
fn corner_down_left_count(
    buf: &Steps,
    width: i32,
    height: i32,
    i: i32,
    j: i32,
    in_target: i32,
    core: &mut [CornerRun; 4],
    recheck: bool,
) {
    let mut len = 1i32;
    loop {
        let ct = in_target - (len - 1);
        if corner_differ(buf, ct, ct - 1) {
            core[0].start = (i + 1) as f32;
            core[0].end = (i + 1) as f32 - len as f32;
            core[0].fill = 1;
            break;
        }
        let ct = in_target + width - (len - 1);
        if corner_differ(buf, ct, ct - 1) {
            core[0].start = (i + 1) as f32;
            core[0].end = (i + 1) as f32 - len as f32;
            if width - 2 > i
                && i > 2
                && height - 2 > j
                && j > 2
                && !recheck
                && corner_differ(buf, ct - 1, ct - 1 + width)
            {
                let mut sc = [CornerRun::default(); 4];
                let si = i - len;
                let sj = j + 1;
                corner_down_left_count(buf, width, height, si, sj, sj * width + si, &mut sc, true);
                if sc[0].length - len == 1 {
                    core[0].end -= 0.5;
                }
            }
            break;
        }
        len += 1;
        if i - len <= 1 {
            len = i - 1;
            core[0].start = (i + 1) as f32;
            core[0].end = (i + 1) as f32 - len as f32;
            break;
        }
    }
    core[0].length = len;
}

#[allow(clippy::too_many_arguments)]
fn corner_down_right_count(
    buf: &Steps,
    width: i32,
    height: i32,
    i: i32,
    j: i32,
    in_target: i32,
    core: &mut [CornerRun; 4],
    recheck: bool,
) {
    let mut len = 0i32;
    let ct = in_target - width;
    if corner_differ(buf, ct, ct + 1) && corner_same(buf, ct + 1, ct + 1 + width) {
        core[1].length = 0;
        return;
    }
    len += 1;
    if (i + 1) + len >= (width - 1) {
        len = width - 1 - (i + 1);
        core[1].start = (i + 1) as f32;
        core[1].end = (i + 1) as f32 + len as f32;
        core[1].length = len;
        return;
    }
    loop {
        let ct = in_target + len;
        if corner_differ(buf, ct, ct + 1) {
            core[1].start = (i + 1) as f32;
            core[1].end = (i + 1 + len) as f32;
            core[1].fill = 1;
            break;
        }
        let ct = in_target - width + len;
        if corner_differ(buf, ct, ct + 1) {
            core[1].start = (i + 1) as f32;
            core[1].end = (i + 1 + len) as f32;
            if width - 2 > i
                && i > 2
                && height - 2 > j
                && j > 2
                && !recheck
                && corner_differ(buf, ct, ct + 1)
            {
                let mut sc = [CornerRun::default(); 4];
                let si = i + len;
                let sj = j - 1;
                corner_down_right_count(buf, width, height, si, sj, sj * width + si, &mut sc, true);
                if len - sc[1].length == 1 && sc[1].length != 0 {
                    core[1].end -= 0.5;
                }
            }
            break;
        }
        len += 1;
        if (i + 1) + len >= (width - 1) {
            len = width - 1 - (i + 1);
            core[1].start = (i + 1) as f32;
            core[1].end = (i + 1) as f32 + len as f32;
            break;
        }
    }
    core[1].length = len;
}

#[allow(clippy::too_many_arguments)]
fn corner_down_top_count(
    buf: &Steps,
    width: i32,
    height: i32,
    i: i32,
    j: i32,
    in_target: i32,
    core: &mut [CornerRun; 4],
    recheck: bool,
) {
    let mut len = 1i32;
    loop {
        let ct = in_target - (len - 1) * width;
        if corner_differ(buf, ct, ct - width) {
            core[2].start = j as f32;
            core[2].end = (j - len) as f32;
            core[2].fill = 1;
            break;
        }
        let ct = in_target - (len - 1) * width + 1;
        if corner_differ(buf, ct, ct - width) {
            core[2].start = j as f32;
            core[2].end = (j - len) as f32;
            if width - 2 > i
                && i > 2
                && height - 2 > j
                && j > 2
                && !recheck
                && corner_differ(buf, ct - width, ct - width + 1)
            {
                let mut sc = [CornerRun::default(); 4];
                let si = i + 1;
                let sj = j - len;
                corner_down_top_count(buf, width, height, si, sj, sj * width + si, &mut sc, true);
                if len - sc[2].length == 1 {
                    core[2].end += 0.5;
                }
            }
            break;
        }
        len += 1;
        if (j + 1) - len <= 1 {
            len = j;
            core[2].start = j as f32;
            core[2].end = (j - len) as f32;
            break;
        }
    }
    core[2].length = len;
}

#[allow(clippy::too_many_arguments)]
fn corner_down_bottom_count(
    buf: &Steps,
    width: i32,
    height: i32,
    i: i32,
    j: i32,
    in_target: i32,
    core: &mut [CornerRun; 4],
    recheck: bool,
) {
    let mut len = 0i32;
    let ct = in_target - 1;
    if corner_differ(buf, ct, ct + width) && corner_same(buf, ct + width, ct + 1 + width) {
        core[3].length = 0;
        return;
    }
    len += 1;
    if (j + 1) + len >= height - 1 {
        len = height - 1 - (j + 1);
        core[3].start = j as f32;
        core[3].end = (j + len) as f32;
        core[3].length = len;
        return;
    }
    loop {
        let ct = in_target + (len - 1) * width;
        if corner_differ(buf, ct, ct + width) {
            core[3].start = j as f32;
            core[3].end = (j + len) as f32;
            core[3].fill = 1;
            break;
        }
        let ct = in_target + len * width - 1;
        if corner_differ(buf, ct, ct + width) {
            core[3].start = j as f32;
            core[3].end = (j + len) as f32;
            if width - 2 > i
                && i > 2
                && height - 2 > j
                && j > 2
                && !recheck
                && corner_differ(buf, ct, ct + 1)
            {
                let mut sc = [CornerRun::default(); 4];
                let si = i - 1;
                let sj = j + len;
                corner_down_bottom_count(
                    buf,
                    width,
                    height,
                    si,
                    sj,
                    sj * width + si,
                    &mut sc,
                    true,
                );
                if sc[3].length - len == 1 {
                    core[3].end += 0.5;
                }
            }
            break;
        }
        len += 1;
        if (j + 1) + len >= height - 1 {
            len = height - 1 - (j + 1);
            core[3].start = j as f32;
            core[3].end = (j + len) as f32;
            break;
        }
    }
    core[3].length = len;
}

/// End-value correction (leftover-half-pixel snap) + weight
/// application, shared between the up and down cases.
fn corner_adjust_ends(core: &mut [CornerRun; 4], line_weight: f32) {
    if core[0].length - core[1].length == 1 {
        core[0].start -= 0.5;
        core[1].start -= 0.5;
    }
    {
        let weight = if core[0].fill != 0 || core[1].fill != 0 {
            0.5
        } else {
            line_weight
        };
        core[0].end = core[0].start - (core[0].start - core[0].end) * weight;
        core[1].end = core[1].start + (core[1].end - core[1].start) * weight;
    }
    if core[3].length - core[2].length == 1 {
        core[2].start += 0.5;
        core[3].start += 0.5;
    }
    {
        let weight = if core[2].fill != 0 || core[3].fill != 0 {
            0.5
        } else {
            line_weight
        };
        core[2].end = core[2].start - (core[2].start - core[2].end) * weight;
        core[3].end = core[3].start + (core[3].end - core[3].start) * weight;
    }
}

// ---- blending ----

fn corner_up_left_blend(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    width: i32,
    i: i32,
    target: i32,
    core: &[CornerRun; 4],
) {
    let start = core[0].start;
    let end = core[0].end;
    let len = start - end;
    if len <= 0.0 {
        return;
    }
    let end_p = end as i32;
    let blend_count = ((i + 1) as f32 - end).ceil() as i32;
    let mut pre_ratio = 0.0f32;
    let mut bt = target - (blend_count - 1);
    for _t in 0..blend_count {
        let l = (end_p + 1) as f32 - end + _t as f32;
        let ratio = (l * l * 0.25) / len;
        corner_blend_pixel(in_rgba, out, bt, bt - width, bt, 1.0 - (ratio - pre_ratio));
        pre_ratio = ratio;
        bt += 1;
    }
}

fn corner_up_right_blend(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    width: i32,
    i: i32,
    target: i32,
    core: &[CornerRun; 4],
) {
    let start = core[1].start;
    let end = core[1].end;
    if core[1].length <= 0 {
        return;
    }
    let len = end - start;
    let end_p = (end - 0.000001) as i32;
    let blend_count = (end - (i + 1) as f32).ceil() as i32;
    let mut pre_ratio = 0.0f32;
    let mut bt = target + blend_count;
    for t in 0..blend_count {
        let l = end - (end_p - t) as f32;
        let ratio = (l * l * 0.25) / len;
        corner_blend_pixel(in_rgba, out, bt, bt + width, bt, 1.0 - (ratio - pre_ratio));
        pre_ratio = ratio;
        bt -= 1;
    }
}

fn corner_up_top_blend(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    width: i32,
    j: i32,
    target: i32,
    core: &[CornerRun; 4],
) {
    if core[2].length <= 0 {
        return;
    }
    let start = core[2].start;
    let end = core[2].end;
    let len = start - end;
    let end_p = end as i32;
    let blend_count = (j as f32 - end).ceil() as i32;
    let mut pre_ratio = 0.0f32;
    let mut bt = target - blend_count * width;
    for t in 0..blend_count {
        let l = (end_p + 1 + t) as f32 - end;
        let ratio = (l * l * 0.25) / len;
        corner_blend_pixel(in_rgba, out, bt, bt - 1, bt, 1.0 - (ratio - pre_ratio));
        pre_ratio = ratio;
        bt += width;
    }
}

fn corner_up_bottom_blend(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    width: i32,
    j: i32,
    target: i32,
    core: &[CornerRun; 4],
) {
    let start = core[3].start;
    let end = core[3].end;
    let len = end - start;
    let end_p = (end - 0.00001) as i32;
    let blend_count = (end - j as f32).ceil() as i32;
    let mut pre_ratio = 0.0f32;
    let mut bt = target + (blend_count - 1) * width;
    for t in 0..blend_count {
        let l = end - (end_p - t) as f32;
        let ratio = (l * l * 0.25) / len;
        corner_blend_pixel(in_rgba, out, bt, bt + 1, bt, 1.0 - (ratio - pre_ratio));
        pre_ratio = ratio;
        bt -= width;
    }
}

fn corner_down_left_blend(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    width: i32,
    i: i32,
    target: i32,
    core: &[CornerRun; 4],
) {
    let start = core[0].start;
    let end = core[0].end;
    let len = start - end;
    if len <= 0.0 {
        return;
    }
    let end_p = end as i32;
    let blend_count = ((i + 1) as f32 - end).ceil() as i32;
    let mut pre_ratio = 0.0f32;
    let mut bt = target - (blend_count - 1);
    for t in 0..blend_count {
        let l = (end_p + 1 + t) as f32 - end;
        let ratio = (l * l * 0.25) / len;
        corner_blend_pixel(in_rgba, out, bt, bt + width, bt, 1.0 - (ratio - pre_ratio));
        pre_ratio = ratio;
        bt += 1;
    }
}

fn corner_down_right_blend(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    width: i32,
    i: i32,
    target: i32,
    core: &[CornerRun; 4],
) {
    if core[1].length <= 0 {
        return;
    }
    let start = core[1].start;
    let end = core[1].end;
    let len = end - start;
    let end_p = (end - 0.000001) as i32;
    let blend_count = (end - (i + 1) as f32).ceil() as i32;
    let mut pre_ratio = 0.0f32;
    let mut bt = target + blend_count;
    for t in 0..blend_count {
        let l = end - (end_p - t) as f32;
        let ratio = (l * l * 0.25) / len;
        corner_blend_pixel(in_rgba, out, bt, bt - width, bt, 1.0 - (ratio - pre_ratio));
        pre_ratio = ratio;
        bt -= 1;
    }
}

fn corner_down_top_blend(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    width: i32,
    j: i32,
    target: i32,
    core: &[CornerRun; 4],
) {
    let start = core[2].start;
    let end = core[2].end;
    let len = start - end;
    let end_p = end as i32;
    let blend_count = (j as f32 - end).ceil() as i32;
    let mut pre_ratio = 0.0f32;
    let mut bt = target - (blend_count - 1) * width;
    for t in 0..blend_count {
        let l = (end_p + 1 + t) as f32 - end;
        let ratio = (l * l * 0.25) / len;
        corner_blend_pixel(in_rgba, out, bt, bt + 1, bt, 1.0 - (ratio - pre_ratio));
        pre_ratio = ratio;
        bt += width;
    }
}

fn corner_down_bottom_blend(
    in_rgba: &[[f32; 4]],
    out: &mut Writes,
    width: i32,
    j: i32,
    target: i32,
    core: &[CornerRun; 4],
) {
    if core[3].length <= 0 {
        return;
    }
    let start = core[3].start;
    let end = core[3].end;
    let len = end - start;
    let end_p = (end - 0.00001) as i32;
    let blend_count = (end - j as f32).ceil() as i32;
    let mut pre_ratio = 0.0f32;
    let mut bt = target + blend_count * width;
    for t in 0..blend_count {
        let l = end - (end_p - t) as f32;
        let ratio = (l * l * 0.25) / len;
        corner_blend_pixel(in_rgba, out, bt, bt - 1, bt, 1.0 - (ratio - pre_ratio));
        pre_ratio = ratio;
        bt -= width;
    }
}

/// Rows per band.
const BAND: usize = 32;

/// What the corners in the rows `rows` blend.
fn corner_rows(
    in_rgba: &[[f32; 4]],
    steps: &Steps,
    height: i32,
    rows: std::ops::Range<i32>,
    line_weight: f32,
    out: &mut Writes,
) {
    let width = steps.width;
    let w = width as usize;
    let differ = |a: i32, b: i32| pixels_differ(&in_rgba[a as usize], &in_rgba[b as usize]);
    let mut corners = vec![0u8; w];
    let mut places = Vec::with_capacity(w);
    for j in rows {
        // A pixel that differs from the one to its right and either from the
        // one above or from the one below, but not from the one to its left.
        let at = j as usize * w;
        let own = &steps.flags[at..at + w];
        let up = &steps.flags[at - w..at];
        let beside = own[..w - 2].iter().zip(&own[1..w - 1]);
        for (c, ((left, own), up)) in corners[1..].iter_mut().zip(beside.zip(&up[1..w - 1])) {
            *c = own & !left & ((own ^ up) >> 1) & 1;
        }
        places.clear();
        for (block, flags) in corners.chunks(16).enumerate() {
            if <[u8; 16]>::try_from(flags).is_ok_and(|f| u128::from_ne_bytes(f) == 0) {
                continue;
            }
            let places_here = flags.iter().enumerate().filter(|f| *f.1 != 0);
            places.extend(places_here.map(|(k, _)| block * 16 + k));
        }
        for (n, &i) in places.iter().enumerate() {
            if let Some(&ahead) = places.get(n + 8) {
                for row in [at - w, at, at + w] {
                    fetch(in_rgba, row + ahead);
                }
            }
            let i = i as i32;
            let t = j * width + i;
            let up = up[i as usize] & DOWN != 0;
            let mut core = [CornerRun::default(); 4];
            if up {
                if !differ(t - width, t + 1)
                    && differ(t - width + 1, t - width)
                    && differ(t - width + 1, t + 1)
                {
                    continue;
                }
                corner_up_left_count(steps, width, height, i, j, t, &mut core, false);
                corner_up_right_count(steps, width, height, i, j, t, &mut core, false);
                corner_up_top_count(steps, width, height, i, j, t, &mut core, false);
                corner_up_bottom_count(steps, width, height, i, j, t, &mut core, false);
                corner_adjust_ends(&mut core, line_weight);
                if core[1].length > 0 {
                    corner_up_left_blend(in_rgba, out, width, i, t, &core);
                    corner_up_right_blend(in_rgba, out, width, i, t, &core);
                    if core[2].length > 1 {
                        corner_up_top_blend(in_rgba, out, width, j, t, &core);
                        corner_up_bottom_blend(in_rgba, out, width, j, t, &core);
                    }
                } else if core[2].length > 0 {
                    corner_up_top_blend(in_rgba, out, width, j, t, &core);
                    corner_up_bottom_blend(in_rgba, out, width, j, t, &core);
                }
            } else {
                if !differ(t + width, t + 1)
                    && differ(t + width + 1, t + width)
                    && differ(t + width + 1, t + 1)
                {
                    continue;
                }
                corner_down_left_count(steps, width, height, i, j, t, &mut core, false);
                corner_down_right_count(steps, width, height, i, j, t, &mut core, false);
                corner_down_top_count(steps, width, height, i, j, t, &mut core, false);
                corner_down_bottom_count(steps, width, height, i, j, t, &mut core, false);
                corner_adjust_ends(&mut core, line_weight);
                if core[1].length > 0 {
                    corner_down_left_blend(in_rgba, out, width, i, t, &core);
                    corner_down_right_blend(in_rgba, out, width, i, t, &core);
                    if core[3].length > 1 {
                        corner_down_top_blend(in_rgba, out, width, j, t, &core);
                        corner_down_bottom_blend(in_rgba, out, width, j, t, &core);
                    }
                } else if core[3].length > 0 {
                    corner_down_top_blend(in_rgba, out, width, j, t, &core);
                    corner_down_bottom_blend(in_rgba, out, width, j, t, &core);
                }
            }
        }
    }
}

/// The Corner Smooth driver: remove the staircase along cell
/// boundaries over the whole completed frame. `finish` is then done to
/// every pixel; it must leave opaque ones alone.
pub fn corner_smooth(
    px: &mut [[f32; 4]],
    width: usize,
    height: usize,
    strength: f32,
    workers: usize,
    finish: impl Fn(&mut [[f32; 4]]) + Sync,
) {
    if strength <= 0.0 || width < 5 || height < 5 {
        return par_rows(px, width, BAND, workers, |_, rows| finish(rows));
    }
    let line_weight = strength * 0.5 + 0.5;
    let steps = Steps::new(px, width, height, workers);
    let bands = height.div_ceil(BAND);
    let read = &*px;
    let blends = par_map(bands, workers, |b| {
        let mut out = Writes {
            per_band: (BAND * width) as u32,
            bands: vec![Vec::new(); bands],
        };
        let rows = (b * BAND).max(1) as i32..((b + 1) * BAND).min(height - 1) as i32;
        corner_rows(read, &steps, height as i32, rows, line_weight, &mut out);
        out.bands
    });
    par_rows(px, width, BAND, workers, |first, rows| {
        for (y, row) in (first..).zip(rows.chunks_mut(width)) {
            if steps.flags[y * width] & CLEAR != 0 {
                finish(row);
            }
        }
        let base = first * width;
        for from in &blends {
            for &(to, value) in &from[first / BAND] {
                let to = &mut rows[to as usize - base];
                *to = value;
                finish(std::slice::from_mut(to));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flags eight pixels at a time are those of each pair of pixels.
    #[test]
    fn steps_match_single_pixels() {
        let (w, h) = (37, 6);
        let value = |i: usize| (i * i % 7) as f32 * 0.01;
        let px: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                [
                    value(i),
                    value(i + 3),
                    value(i / 2),
                    1.0 - value(i / w) * 0.5,
                ]
            })
            .collect();
        let steps = Steps::new(&px, w, h, 2);
        for (i, &flags) in steps.flags.iter().enumerate() {
            let to = |j: usize| px.get(j).is_some_and(|q| pixels_differ(&px[i], q));
            assert_eq!(flags & RIGHT != 0, to(i + 1), "{i}");
            assert_eq!(flags & DOWN != 0, to(i + w), "{i}");
            let row = &px[i / w * w..][..w];
            let clear = i % w == 0 && row.iter().any(|p| p[3] != 1.0);
            assert_eq!(flags & CLEAR != 0, clear, "{i}");
        }
    }
}
