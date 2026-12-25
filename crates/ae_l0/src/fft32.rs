//! The f32 twin of [`crate::fft`]: the same deterministic mixed-radix /
//! Bluestein FFT in single precision (the 2-D transform is in
//! [`crate::lanes`], which runs eight of these at a time). It exists for the L0 solver's filter step under the
//! programme's ~1 % approximation policy (2026-11-28): the transform is
//! the solver's dominant cost and f32 halves its memory traffic, while
//! the solver state, gradients and thresholds stay in f64 (see
//! [`crate::l0`]). Twiddles are still computed by
//! `ae_detmath::sin_cos_precise` in f64 and rounded to f32 once, and
//! every arithmetic op is IEEE +,-,*,/, so results are identical on
//! every platform and for every worker count — just not bit-identical
//! to the f64 path. The f64 module stays untouched for consumers that
//! need exactness (CoolBlur's engine, the crate's identity tests).

use std::ops::{Add, Mul, Neg, Sub};

use ae_detmath::sin_cos_precise;
#[cfg(test)]
use ae_plugin_kit::parallel::for_each_row_chunk;

/// A complex number in f32.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

impl Complex32 {
    pub const ZERO: Complex32 = Complex32 { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// `self * i`.
    #[inline]
    fn mul_i(self) -> Self {
        Self::new(-self.im, self.re)
    }

    #[inline]
    pub fn scale(self, k: f32) -> Self {
        Self::new(self.re * k, self.im * k)
    }
}

impl Add for Complex32 {
    type Output = Complex32;
    #[inline]
    fn add(self, o: Complex32) -> Complex32 {
        Complex32::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Complex32 {
    type Output = Complex32;
    #[inline]
    fn sub(self, o: Complex32) -> Complex32 {
        Complex32::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Complex32 {
    type Output = Complex32;
    #[inline]
    fn mul(self, o: Complex32) -> Complex32 {
        Complex32::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl Neg for Complex32 {
    type Output = Complex32;
    #[inline]
    fn neg(self) -> Complex32 {
        Complex32::new(-self.re, -self.im)
    }
}

/// `exp(-2 pi i k / n)`.
pub fn root(k: usize, n: usize) -> Complex32 {
    let k = k % n;
    let (s, c) = sin_cos_precise(-2.0 * std::f64::consts::PI * k as f64 / n as f64);
    Complex32::new(c as f32, s as f32)
}

/// Largest prime handled by the generic butterfly; lengths with a larger
/// prime factor go through Bluestein.
pub(crate) const MAX_RADIX: usize = 31;

pub(crate) enum Kind {
    /// Mixed-radix Stockham: one pass per radix.
    Stockham { passes: Vec<Pass> },
    /// Bluestein: a power-of-two FFT of length `m >= 2n - 1`, the chirp
    /// `exp(-pi i k^2 / n)` and the transformed kernel (already divided by m).
    Bluestein {
        inner: Box<Fft32>,
        chirp: Vec<Complex32>,
        kernel: Vec<Complex32>,
    },
}

/// An FFT plan for one length.
pub struct Fft32 {
    n: usize,
    pub(crate) kind: Kind,
}

impl Fft32 {
    pub fn new(n: usize) -> Self {
        let n_plan = n.max(1);
        match radices(n_plan) {
            Some(radices) => {
                let mut ns = 1;
                let passes = radices
                    .into_iter()
                    .map(|r| {
                        let pass = Pass::new(n_plan, ns, r);
                        ns *= r;
                        pass
                    })
                    .collect();
                Self {
                    n,
                    kind: Kind::Stockham { passes },
                }
            }
            None => Self::bluestein(n),
        }
    }

    fn bluestein(n: usize) -> Self {
        let m = (2 * n - 1).next_power_of_two();
        let inner = Box::new(Fft32::new(m));
        // k^2 mod 2n keeps the angle small and exact.
        let two_n = 2 * n as u64;
        let chirp: Vec<Complex32> = (0..n as u64)
            .map(|k| root(((k * k) % two_n) as usize, two_n as usize))
            .collect();
        let mut kernel = vec![Complex32::ZERO; m];
        kernel[0] = chirp[0].conj();
        for k in 1..n {
            kernel[k] = chirp[k].conj();
            kernel[m - k] = chirp[k].conj();
        }
        let mut scratch = Vec::new();
        inner.forward(&mut kernel, &mut scratch);
        let inv_m = 1.0 / m as f32;
        for k in &mut kernel {
            *k = k.scale(inv_m);
        }
        Self {
            n,
            kind: Kind::Bluestein {
                inner,
                chirp,
                kernel,
            },
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Elements a transform works on: more than the length for Bluestein.
    pub(crate) fn work_len(&self) -> usize {
        match &self.kind {
            Kind::Stockham { .. } => self.n,
            Kind::Bluestein { inner, .. } => inner.len(),
        }
    }

    /// In-place forward transform `X[k] = sum_j x[j] exp(-2 pi i j k / n)`.
    /// `scratch` is resized as needed (reuse it between calls).
    pub fn forward(&self, data: &mut [Complex32], scratch: &mut Vec<Complex32>) {
        assert_eq!(data.len(), self.n, "FFT length mismatch");
        if self.n <= 1 {
            return;
        }
        match &self.kind {
            Kind::Stockham { passes } => {
                scratch.resize(self.n, Complex32::ZERO);
                stockham(passes, data, &mut scratch[..self.n]);
            }
            Kind::Bluestein {
                inner,
                chirp,
                kernel,
            } => {
                let m = inner.len();
                scratch.resize(2 * m, Complex32::ZERO);
                let (a, inner_scratch) = scratch.split_at_mut(m);
                for k in 0..self.n {
                    a[k] = data[k] * chirp[k];
                }
                a[self.n..].fill(Complex32::ZERO);
                inner.stockham_in_place(a, inner_scratch);
                for (v, k) in a.iter_mut().zip(kernel) {
                    // conj(conj(a * K)) trick: the inverse is conj(FFT(conj))
                    *v = (*v * *k).conj();
                }
                inner.stockham_in_place(a, inner_scratch);
                for v in a.iter_mut() {
                    *v = v.conj();
                }
                for k in 0..self.n {
                    data[k] = a[k] * chirp[k];
                }
            }
        }
    }

    /// Forward transform of a mixed-radix plan with a caller-provided scratch
    /// slice of the same length.
    fn stockham_in_place(&self, data: &mut [Complex32], scratch: &mut [Complex32]) {
        match &self.kind {
            Kind::Stockham { passes } => stockham(passes, data, scratch),
            Kind::Bluestein { .. } => unreachable!("Bluestein's inner FFT is a power of two"),
        }
    }

    /// In-place inverse transform without the 1/n factor:
    /// `x[j] = sum_k X[k] exp(+2 pi i j k / n)`.
    pub fn inverse(&self, data: &mut [Complex32], scratch: &mut Vec<Complex32>) {
        for v in data.iter_mut() {
            *v = v.conj();
        }
        self.forward(data, scratch);
        for v in data.iter_mut() {
            *v = v.conj();
        }
    }
}

/// The radices of `n`, or `None` when a prime factor above [`MAX_RADIX`]
/// remains. Unlike the f64 module, composite radices come first (8, 9,
/// 4, one 6, then the primes): one Stockham pass of radix 8 or 9 moves
/// the data once instead of three or two times, and the working sizes
/// of the solver (1920 = 8·8·6·5, 1080 = 8·9·3·5) drop from six passes
/// to four. The 6 / 8 / 9 butterflies are exact Cooley–Tukey
/// compositions of the 2 / 3 / 4 ones, so this changes only roundoff,
/// not the transform.
fn radices(mut n: usize) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    while n.is_multiple_of(8) {
        out.push(8);
        n /= 8;
    }
    while n.is_multiple_of(9) {
        out.push(9);
        n /= 9;
    }
    while n.is_multiple_of(4) {
        out.push(4);
        n /= 4;
    }
    if n.is_multiple_of(6) {
        out.push(6);
        n /= 6;
    }
    let mut p = 2;
    while n > 1 && p <= MAX_RADIX {
        while n.is_multiple_of(p) {
            out.push(p);
            n /= p;
        }
        p += 1;
    }
    (n == 1).then_some(out)
}

/// One Stockham pass: radix `r` after sub-transforms of length `ns`.
pub(crate) struct Pass {
    pub(crate) r: usize,
    pub(crate) ns: usize,
    /// `exp(-2 pi i k q / (ns r))` at `k * (r - 1) + q - 1`, for k in
    /// `0..ns` and q in `1..r`.
    pub(crate) twiddles: Vec<Complex32>,
    /// `exp(-2 pi i q / r)` for q in `0..r` (generic butterfly).
    pub(crate) dft: Vec<Complex32>,
}

impl Pass {
    fn new(n: usize, ns: usize, r: usize) -> Self {
        let step = n / (ns * r);
        let mut twiddles = Vec::with_capacity(ns * (r - 1));
        for k in 0..ns {
            for q in 1..r {
                twiddles.push(root(k * q * step, n));
            }
        }
        Self {
            r,
            ns,
            twiddles,
            dft: (0..r).map(|q| root(q * (n / r), n)).collect(),
        }
    }
}

/// Stockham autosort FFT: each pass reads `src` with stride `n / r`, applies
/// the twiddles and an r-point DFT and writes `dst` in order. The result
/// ends up in `x`.
fn stockham(passes: &[Pass], x: &mut [Complex32], y: &mut [Complex32]) {
    let n = x.len();
    let mut in_x = true;
    let mut v = [Complex32::ZERO; MAX_RADIX];
    let mut t = [Complex32::ZERO; MAX_RADIX];
    for pass in passes {
        let (r, ns) = (pass.r, pass.ns);
        let (src, dst): (&[Complex32], &mut [Complex32]) =
            if in_x { (&*x, &mut *y) } else { (&*y, &mut *x) };
        let stride = n / r;
        for block in 0..stride / ns {
            let out = block * ns * r;
            for k in 0..ns {
                let j = block * ns + k;
                let tw = &pass.twiddles[k * (r - 1)..(k + 1) * (r - 1)];
                v[0] = src[j];
                for q in 1..r {
                    v[q] = src[j + q * stride] * tw[q - 1];
                }
                butterfly(r, &mut v, &mut t, &pass.dft);
                for q in 0..r {
                    dst[out + k + q * ns] = v[q];
                }
            }
        }
        in_x = !in_x;
    }
    if !in_x {
        x.copy_from_slice(y);
    }
}

/// 3-point DFT (`exp(-2 pi i / 3) = -1/2 - i sqrt(3)/2`), shared by the
/// radix 3, 6 and 9 butterflies.
#[inline]
fn dft3(a: Complex32, b: Complex32, c: Complex32) -> (Complex32, Complex32, Complex32) {
    const S: f32 = 0.866_025_4;
    let s = b + c;
    let m = a - s.scale(0.5);
    let d = (b - c).scale(S).mul_i();
    (a + s, m - d, m + d)
}

/// 4-point DFT, shared by the radix 4 and 8 butterflies.
#[inline]
fn dft4(
    a: Complex32,
    b: Complex32,
    c: Complex32,
    d: Complex32,
) -> (Complex32, Complex32, Complex32, Complex32) {
    let (s0, d0) = (a + c, a - c);
    let (s1, d1) = (b + d, (b - d).mul_i());
    (s0 + s1, d0 - d1, s0 - s1, d0 + d1)
}

/// In-place r-point DFT of `v[..r]`; `dft[q]` is `exp(-2 pi i q / r)`.
#[inline]
fn butterfly(
    r: usize,
    v: &mut [Complex32; MAX_RADIX],
    t: &mut [Complex32; MAX_RADIX],
    dft: &[Complex32],
) {
    match r {
        2 => {
            let (a, b) = (v[0], v[1]);
            v[0] = a + b;
            v[1] = a - b;
        }
        3 => {
            let (x, y, z) = dft3(v[0], v[1], v[2]);
            v[0] = x;
            v[1] = y;
            v[2] = z;
        }
        4 => {
            let (p, q, s, u) = dft4(v[0], v[1], v[2], v[3]);
            v[0] = p;
            v[1] = q;
            v[2] = s;
            v[3] = u;
        }
        6 => {
            // DIT: DFT3 of the evens and of the odds, combined with
            // W6^k (dft[1], dft[2]); X[k + 3] = E[k] - W6^k O[k].
            let (e0, e1, e2) = dft3(v[0], v[2], v[4]);
            let (o0, o1, o2) = dft3(v[1], v[3], v[5]);
            let (w1, w2) = (o1 * dft[1], o2 * dft[2]);
            v[0] = e0 + o0;
            v[1] = e1 + w1;
            v[2] = e2 + w2;
            v[3] = e0 - o0;
            v[4] = e1 - w1;
            v[5] = e2 - w2;
        }
        8 => {
            // DIT: DFT4 of the evens and of the odds, combined with
            // W8^k (dft[1], -i, dft[3]); X[k + 4] = E[k] - W8^k O[k].
            let (e0, e1, e2, e3) = dft4(v[0], v[2], v[4], v[6]);
            let (o0, o1, o2, o3) = dft4(v[1], v[3], v[5], v[7]);
            let w1 = o1 * dft[1];
            let w2 = Complex32::new(o2.im, -o2.re); // o2 * -i
            let w3 = o3 * dft[3];
            v[0] = e0 + o0;
            v[1] = e1 + w1;
            v[2] = e2 + w2;
            v[3] = e3 + w3;
            v[4] = e0 - o0;
            v[5] = e1 - w1;
            v[6] = e2 - w2;
            v[7] = e3 - w3;
        }
        9 => {
            // DIT by 3: DFT3 of each stride-3 subsequence, then for
            // each m a twiddled DFT3 over the subsequences gives
            // X[m], X[m + 3], X[m + 6] (twiddles W9^(j m): dft[m] and
            // dft[2 m] for j = 1, 2).
            let (g00, g01, g02) = dft3(v[0], v[3], v[6]);
            let (g10, g11, g12) = dft3(v[1], v[4], v[7]);
            let (g20, g21, g22) = dft3(v[2], v[5], v[8]);
            let (x0, x3, x6) = dft3(g00, g10, g20);
            let (x1, x4, x7) = dft3(g01, g11 * dft[1], g21 * dft[2]);
            let (x2, x5, x8) = dft3(g02, g12 * dft[2], g22 * dft[4]);
            v[0] = x0;
            v[1] = x1;
            v[2] = x2;
            v[3] = x3;
            v[4] = x4;
            v[5] = x5;
            v[6] = x6;
            v[7] = x7;
            v[8] = x8;
        }
        5 => {
            // The generic butterfly unrolled: for output k the twiddle
            // indices (q * k) % 5 over q = 1..5 are
            // k=0: 0,0,0,0  k=1: 1,2,3,4  k=2: 2,4,1,3
            // k=3: 3,1,4,2  k=4: 4,3,2,1
            // and the accumulation order (start at t[0], add q = 1..5 in
            // order) is unchanged, so the bits are unchanged.
            let (t0, t1, t2, t3, t4) = (v[0], v[1], v[2], v[3], v[4]);
            let (d0, d1, d2, d3, d4) = (dft[0], dft[1], dft[2], dft[3], dft[4]);
            v[0] = t0 + t1 * d0 + t2 * d0 + t3 * d0 + t4 * d0;
            v[1] = t0 + t1 * d1 + t2 * d2 + t3 * d3 + t4 * d4;
            v[2] = t0 + t1 * d2 + t2 * d4 + t3 * d1 + t4 * d3;
            v[3] = t0 + t1 * d3 + t2 * d1 + t3 * d4 + t4 * d2;
            v[4] = t0 + t1 * d4 + t2 * d3 + t3 * d2 + t4 * d1;
        }
        _ => {
            t[..r].copy_from_slice(&v[..r]);
            for k in 0..r {
                let mut acc = t[0];
                for q in 1..r {
                    acc = acc + t[q] * dft[(q * k) % r];
                }
                v[k] = acc;
            }
        }
    }
}

/// 2-D FFT of a real `w x h` plane (row-major) with periodic boundaries: the
/// scalar reference of the stages in [`crate::lanes`].
///
/// The spectrum is kept for `kx` in `0..=w/2` (the other half is its complex
/// conjugate) and stored column by column: `spectrum[kx * h + ky]`.
#[cfg(test)]
pub(crate) struct RealFft2F32 {
    w: usize,
    h: usize,
    row: Fft32,
    col: Fft32,
    /// Row spectra, `h` rounded up to even rows of `w / 2 + 1`.
    rows: Vec<Complex32>,
    /// Column-major half spectrum.
    spectrum: Vec<Complex32>,
    /// Output rows, `h` rounded up to even.
    out: Vec<f32>,
}

#[cfg(test)]
impl RealFft2F32 {
    pub fn new(w: usize, h: usize) -> Self {
        let hw = w / 2 + 1;
        let h2 = h.div_ceil(2) * 2;
        Self {
            w,
            h,
            row: Fft32::new(w),
            col: Fft32::new(h),
            rows: vec![Complex32::ZERO; h2 * hw],
            spectrum: vec![Complex32::ZERO; hw * h],
            out: vec![0.0; h2 * w],
        }
    }

    /// Replaces `plane` by `IFFT2(m(kx, ky) * FFT2(plane))` for a real
    /// multiplier with `m(kx, ky) = m(w - kx, h - ky)` (so the result is
    /// real). `kx` is in `0..=w/2`, `ky` in `0..h`.
    pub fn filter(
        &mut self,
        plane: &mut [f32],
        workers: usize,
        m: impl Fn(usize, usize) -> f32 + Sync,
    ) {
        self.transform(plane, workers, Some(&m));
        self.inverse_rows(plane, workers);
    }

    /// Row FFTs (two rows per complex FFT) and column FFTs; with a
    /// multiplier, also multiplies and transforms the columns back.
    fn transform(
        &mut self,
        plane: &[f32],
        workers: usize,
        m: Option<impl Fn(usize, usize) -> f32 + Sync>,
    ) {
        let (w, h) = (self.w, self.h);
        assert_eq!(plane.len(), w * h, "plane size mismatch");
        if w == 0 || h == 0 {
            return;
        }
        let hw = w / 2 + 1;
        let row = &self.row;
        for_each_row_chunk(&mut self.rows, 2 * hw, workers, |first_pair, chunk| {
            let mut z = vec![Complex32::ZERO; w];
            let mut scratch = Vec::new();
            for (p, pair) in chunk.chunks_exact_mut(2 * hw).enumerate() {
                let y0 = 2 * (first_pair + p);
                let r0 = &plane[y0 * w..(y0 + 1) * w];
                if y0 + 1 < h {
                    let r1 = &plane[(y0 + 1) * w..(y0 + 2) * w];
                    for x in 0..w {
                        z[x] = Complex32::new(r0[x], r1[x]);
                    }
                } else {
                    for x in 0..w {
                        z[x] = Complex32::new(r0[x], 0.0);
                    }
                }
                row.forward(&mut z, &mut scratch);
                let (a, b) = pair.split_at_mut(hw);
                for k in 0..hw {
                    let zk = z[k];
                    let zc = z[(w - k) % w].conj();
                    a[k] = (zk + zc).scale(0.5);
                    // (zk - zc) / (2i)
                    let d = zk - zc;
                    b[k] = Complex32::new(0.5 * d.im, -0.5 * d.re);
                }
            }
        });
        let (rows, col) = (&self.rows, &self.col);
        let m = m.as_ref();
        for_each_row_chunk(&mut self.spectrum, h, workers, |first_col, chunk| {
            let mut scratch = Vec::new();
            for (c, column) in chunk.chunks_exact_mut(h).enumerate() {
                let kx = first_col + c;
                for (y, v) in column.iter_mut().enumerate() {
                    *v = rows[y * hw + kx];
                }
                col.forward(column, &mut scratch);
                if let Some(m) = m {
                    for (ky, v) in column.iter_mut().enumerate() {
                        *v = v.scale(m(kx, ky));
                    }
                    col.inverse(column, &mut scratch);
                }
            }
        });
    }

    /// Rows back from column-transformed-back spectra (two rows per complex
    /// FFT), divided by `w * h`.
    fn inverse_rows(&mut self, plane: &mut [f32], workers: usize) {
        let (w, h) = (self.w, self.h);
        if w == 0 || h == 0 {
            return;
        }
        let hw = w / 2 + 1;
        let norm = 1.0 / (w as f32 * h as f32);
        let (spectrum, row) = (&self.spectrum, &self.row);
        for_each_row_chunk(&mut self.out, 2 * w, workers, |first_pair, chunk| {
            let mut z = vec![Complex32::ZERO; w];
            let mut scratch = Vec::new();
            for (p, pair) in chunk.chunks_exact_mut(2 * w).enumerate() {
                let y0 = 2 * (first_pair + p);
                let a = |k: usize| spectrum[k * h + y0];
                let b = |k: usize| {
                    if y0 + 1 < h {
                        spectrum[k * h + y0 + 1]
                    } else {
                        Complex32::ZERO
                    }
                };
                for (k, z) in z[..w].iter_mut().enumerate() {
                    *z = if k < hw {
                        // A + iB
                        let (a, b) = (a(k), b(k));
                        Complex32::new(a.re - b.im, a.im + b.re)
                    } else {
                        // conj(A[w-k]) + i conj(B[w-k])
                        let (a, b) = (a(w - k), b(w - k));
                        Complex32::new(a.re + b.im, b.re - a.im)
                    };
                }
                row.inverse(&mut z, &mut scratch);
                let (r0, r1) = pair.split_at_mut(w);
                for x in 0..w {
                    r0[x] = z[x].re * norm;
                    r1[x] = z[x].im * norm;
                }
            }
        });
        plane.copy_from_slice(&self.out[..w * h]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::RealFft2;

    fn naive_dft(x: &[Complex32]) -> Vec<Complex32> {
        let n = x.len();
        (0..n)
            .map(|k| {
                x.iter()
                    .enumerate()
                    .fold(Complex32::ZERO, |acc, (j, &v)| acc + v * root(j * k, n))
            })
            .collect()
    }

    fn signal(n: usize, salt: u64) -> Vec<Complex32> {
        (0..n as u64)
            .map(|i| {
                Complex32::new(
                    (ae_detmath::unit(salt, i * 2) - 0.5) as f32,
                    (ae_detmath::unit(salt, i * 2 + 1) - 0.5) as f32,
                )
            })
            .collect()
    }

    fn max_err(a: &[Complex32], b: &[Complex32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(p, q)| (p.re - q.re).abs().max((p.im - q.im).abs()))
            .fold(0.0, f32::max)
    }

    const LENGTHS: [usize; 26] = [
        1, 2, 3, 4, 5, 6, 8, 9, 12, 16, 18, 24, 25, 30, 36, 37, 48, 54, 60, 72, 97, 108, 120, 135,
        144, 240,
    ];

    #[test]
    fn working_sizes_use_composite_radices() {
        assert_eq!(radices(1920), Some(vec![8, 8, 6, 5]));
        assert_eq!(radices(1080), Some(vec![8, 9, 3, 5]));
        assert_eq!(radices(37), None); // Bluestein, as in the f64 module
    }

    #[test]
    fn matches_the_naive_dft_for_many_lengths() {
        for n in LENGTHS {
            let x = signal(n, n as u64);
            let mut y = x.clone();
            Fft32::new(n).forward(&mut y, &mut Vec::new());
            let err = max_err(&y, &naive_dft(&x));
            assert!(err < 2e-5 * n as f32, "n = {n}: error {err}");
        }
    }

    #[test]
    fn inverse_undoes_forward() {
        for n in LENGTHS {
            let x = signal(n, 3);
            let plan = Fft32::new(n);
            let mut y = x.clone();
            let mut scratch = Vec::new();
            plan.forward(&mut y, &mut scratch);
            plan.inverse(&mut y, &mut scratch);
            let y: Vec<Complex32> = y.iter().map(|v| v.scale(1.0 / n as f32)).collect();
            assert!(max_err(&x, &y) < 1e-5, "n = {n}");
        }
    }

    fn plane(w: usize, h: usize, salt: u64) -> Vec<f32> {
        (0..(w * h) as u64)
            .map(|i| (ae_detmath::unit(salt, i) - 0.5) as f32)
            .collect()
    }

    #[test]
    fn filter_with_one_is_the_identity_within_f32_roundoff() {
        for (w, h) in [(1, 1), (1, 4), (5, 1), (8, 6), (7, 5), (9, 10), (37, 4)] {
            let p = plane(w, h, 9);
            let mut q = p.clone();
            RealFft2F32::new(w, h).filter(&mut q, 3, |_, _| 1.0);
            let err = p
                .iter()
                .zip(&q)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(err < 1e-6, "{w}x{h}: {err}");
        }
    }

    /// The point of the module: at the solver's working size the f32
    /// filter tracks the f64 filter to ~1e-5, three orders of magnitude
    /// inside the programme's 1 % budget.
    #[test]
    fn filter_tracks_the_f64_filter() {
        let (w, h) = (64, 48);
        let p32 = plane(w, h, 11);
        let p64: Vec<f64> = p32.iter().map(|&v| v as f64).collect();
        let m = |kx: usize, ky: usize| 1.0 / (1.0 + 0.37 * (kx * kx + ky * ky) as f64);
        let mut a = p64.clone();
        RealFft2::new(w, h).filter(&mut a, 2, m);
        let mut b = p32.clone();
        RealFft2F32::new(w, h).filter(&mut b, 2, |kx, ky| m(kx, ky) as f32);
        let err = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - *y as f64).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-5, "max |f32 - f64| = {err}");
    }

    #[test]
    fn filter_bits_do_not_depend_on_the_worker_count() {
        let (w, h) = (45, 37);
        let p = plane(w, h, 5);
        let run = |workers| {
            let mut q = p.clone();
            RealFft2F32::new(w, h).filter(&mut q, workers, |kx, ky| {
                1.0 / (1.0 + (kx * kx + ky * ky) as f32)
            });
            q.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let one = run(1);
        for workers in [2, 3, 8] {
            assert_eq!(one, run(workers), "workers = {workers}");
        }
    }
}
