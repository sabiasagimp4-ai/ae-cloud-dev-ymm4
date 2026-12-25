//! The inner loop of every separable blur here: weighted sums of lines.
//!
//! Every output is `((0 + k[0]*a) + k[1]*b) + ...` in kernel order, in f32
//! without fused operations. The sums of 96 neighbouring outputs stay in
//! registers while the kernel runs over them.

/// Outputs summed side by side.
pub const BLOCK: usize = 96;

/// `out[p] = sum over i of kernel[i] * src[p + i * step]`: a filter along a
/// padded row of `step` interleaved channels.
pub fn weigh_along(src: &[f32], step: usize, kernel: &[f32], out: &mut [f32]) {
    assert!(src.len() >= out.len() + kernel.len().saturating_sub(1) * step);
    // SAFETY: the last value read is checked above.
    unsafe { weigh::<false>(|i| src.as_ptr().add(i * step), kernel, out) }
}

/// [`weigh_along`] continued: the sums start from what is in `out`.
pub fn add_along(src: &[f32], step: usize, kernel: &[f32], out: &mut [f32]) {
    assert!(src.len() >= out.len() + kernel.len().saturating_sub(1) * step);
    // SAFETY: the last value read is checked above.
    unsafe { weigh::<true>(|i| src.as_ptr().add(i * step), kernel, out) }
}

/// `out[p] = sum over i of kernel[i] * lines[i][p]`: a filter across rows.
pub fn weigh_lines(lines: &[&[f32]], kernel: &[f32], out: &mut [f32]) {
    assert!(lines.len() == kernel.len() && lines.iter().all(|l| l.len() >= out.len()));
    // SAFETY: `i` is below `kernel.len()`, and every line is long enough.
    unsafe { weigh::<false>(|i| lines.get_unchecked(i).as_ptr(), kernel, out) }
}

/// The sums start from 0, or from `out` if `ADD`.
///
/// # Safety
/// `line(i)` must point to `out.len()` readable values for each `i` of the
/// kernel.
#[inline(always)]
unsafe fn weigh<const ADD: bool>(
    line: impl Fn(usize) -> *const f32,
    kernel: &[f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return avx2::<ADD>(line, kernel, out);
    }
    for (b, out) in out.chunks_mut(BLOCK).enumerate() {
        if !ADD {
            out.fill(0.0);
        }
        for (i, &k) in kernel.iter().enumerate() {
            let src = std::slice::from_raw_parts(line(i).add(b * BLOCK), out.len());
            for (acc, &v) in out.iter_mut().zip(src) {
                *acc += k * v;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2<const ADD: bool>(
    line: impl Fn(usize) -> *const f32,
    kernel: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn block<const N: usize, const ADD: bool>(
        line: &impl Fn(usize) -> *const f32,
        kernel: &[f32],
        at: usize,
        out: *mut f32,
    ) {
        let mut acc = [_mm256_setzero_ps(); N];
        if ADD {
            for (j, a) in acc.iter_mut().enumerate() {
                *a = _mm256_loadu_ps(out.add(at + j * 8));
            }
        }
        for (i, k) in kernel.iter().enumerate() {
            let k = _mm256_broadcast_ss(k);
            let src = line(i).add(at);
            for (j, a) in acc.iter_mut().enumerate() {
                *a = _mm256_add_ps(*a, _mm256_mul_ps(k, _mm256_loadu_ps(src.add(j * 8))));
            }
        }
        for (j, a) in acc.iter().enumerate() {
            _mm256_storeu_ps(out.add(at + j * 8), *a);
        }
    }

    let (n, to) = (out.len(), out.as_mut_ptr());
    let mut at = 0;
    while at + BLOCK <= n {
        block::<12, ADD>(&line, kernel, at, to);
        at += BLOCK;
    }
    while at + 32 <= n {
        block::<4, ADD>(&line, kernel, at, to);
        at += 32;
    }
    while at + 8 <= n {
        block::<1, ADD>(&line, kernel, at, to);
        at += 8;
    }
    if !ADD && n >= 8 && at < n {
        // The last eight once more: the same sums again.
        block::<1, false>(&line, kernel, n - 8, to);
        at = n;
    }
    for p in at..n {
        let mut acc = if ADD { *to.add(p) } else { 0.0 };
        for (i, &k) in kernel.iter().enumerate() {
            acc += k * *line(i).add(p);
        }
        *to.add(p) = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_length_equals_the_direct_sums() {
        let v = |i: usize| ((i * 37) % 101) as f32 * 0.31 - 12.7;
        for n in [1, 7, 8, 31, 40, 96, 100, 205] {
            for taps in [1, 2, 9] {
                let kernel: Vec<f32> = (0..taps).map(|i| 0.1 + i as f32 * 0.07).collect();
                for step in [1, 3, 4] {
                    let src: Vec<f32> = (0..n + taps * step).map(v).collect();
                    let sum = |from: f32, p: usize| {
                        let terms = kernel.iter().enumerate();
                        terms.fold(from, |acc, (i, k)| acc + k * src[p + i * step])
                    };
                    let mut out = vec![f32::NAN; n];
                    weigh_along(&src, step, &kernel, &mut out);
                    let want: Vec<f32> = (0..n).map(|p| sum(0.0, p)).collect();
                    assert_eq!(out, want);
                    let lines: Vec<&[f32]> = (0..taps).map(|i| &src[i * step..]).collect();
                    out.fill(f32::NAN);
                    weigh_lines(&lines, &kernel, &mut out);
                    assert_eq!(out, want);
                    out.iter_mut().enumerate().for_each(|(p, o)| *o = v(p));
                    add_along(&src, step, &kernel, &mut out);
                    let want: Vec<f32> = (0..n).map(|p| sum(v(p), p)).collect();
                    assert_eq!(out, want);
                }
            }
        }
    }
}
