//! A deterministic FFT without libm.
//!
//! [`Fft`] transforms complex sequences of any length: lengths whose prime
//! factors are at most 31 use a mixed-radix Stockham FFT (radix 4, 2, 3 and a
//! generic odd-prime butterfly); other lengths use Bluestein's chirp-z
//! algorithm on a power-of-two FFT. Twiddles come from
//! `ae_detmath::sin_cos_precise` (about 1 ulp), so the bits do not depend on
//! the platform's libm.
//!
//! [`RealFft2`] is the 2-D transform of a real plane with periodic
//! boundaries, as needed by a solver that multiplies the spectrum by a real,
//! even function (`m(kx, ky) = m(-kx, -ky)`, e.g. a function of
//! `2 - 2 cos(omega)`): two rows are packed into one complex FFT, only the
//! `w / 2 + 1` non-redundant columns are transformed, and rows and columns
//! are spread over threads (each row and column is computed the same way
//! whatever the worker count, so the result is bit-identical).

// Butterfly and row loops index several arrays at once.
#![allow(clippy::needless_range_loop)]

use std::ops::{Add, Mul, Neg, Sub};

use ae_detmath::sin_cos_precise;
use ae_plugin_kit::parallel::for_each_row_chunk;

/// A complex number in f64.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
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
    pub fn scale(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }
}

impl Add for Complex {
    type Output = Complex;
    #[inline]
    fn add(self, o: Complex) -> Complex {
        Complex::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Complex {
    type Output = Complex;
    #[inline]
    fn sub(self, o: Complex) -> Complex {
        Complex::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Complex {
    type Output = Complex;
    #[inline]
    fn mul(self, o: Complex) -> Complex {
        Complex::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl Neg for Complex {
    type Output = Complex;
    #[inline]
    fn neg(self) -> Complex {
        Complex::new(-self.re, -self.im)
    }
}

/// `exp(-2 pi i k / n)`.
pub fn root(k: usize, n: usize) -> Complex {
    let k = k % n;
    let (s, c) = sin_cos_precise(-2.0 * std::f64::consts::PI * k as f64 / n as f64);
    Complex::new(c, s)
}

/// Largest prime handled by the generic butterfly; lengths with a larger
/// prime factor go through Bluestein.
const MAX_RADIX: usize = 31;

enum Kind {
    /// Mixed-radix Stockham: one pass per radix.
    Stockham { passes: Vec<Pass> },
    /// Bluestein: a power-of-two FFT of length `m >= 2n - 1`, the chirp
    /// `exp(-pi i k^2 / n)` and the transformed kernel (already divided by m).
    Bluestein {
        inner: Box<Fft>,
        chirp: Vec<Complex>,
        kernel: Vec<Complex>,
    },
}

/// An FFT plan for one length.
pub struct Fft {
    n: usize,
    kind: Kind,
}

impl Fft {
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
        let inner = Box::new(Fft::new(m));
        // k^2 mod 2n keeps the angle small and exact.
        let two_n = 2 * n as u64;
        let chirp: Vec<Complex> = (0..n as u64)
            .map(|k| root(((k * k) % two_n) as usize, two_n as usize))
            .collect();
        let mut kernel = vec![Complex::ZERO; m];
        kernel[0] = chirp[0].conj();
        for k in 1..n {
            kernel[k] = chirp[k].conj();
            kernel[m - k] = chirp[k].conj();
        }
        let mut scratch = Vec::new();
        inner.forward(&mut kernel, &mut scratch);
        let inv_m = 1.0 / m as f64;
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

    /// In-place forward transform `X[k] = sum_j x[j] exp(-2 pi i j k / n)`.
    /// `scratch` is resized as needed (reuse it between calls).
    pub fn forward(&self, data: &mut [Complex], scratch: &mut Vec<Complex>) {
        assert_eq!(data.len(), self.n, "FFT length mismatch");
        if self.n <= 1 {
            return;
        }
        match &self.kind {
            Kind::Stockham { passes } => {
                scratch.resize(self.n, Complex::ZERO);
                stockham(passes, data, &mut scratch[..self.n]);
            }
            Kind::Bluestein {
                inner,
                chirp,
                kernel,
            } => {
                let m = inner.len();
                scratch.resize(2 * m, Complex::ZERO);
                let (a, inner_scratch) = scratch.split_at_mut(m);
                for k in 0..self.n {
                    a[k] = data[k] * chirp[k];
                }
                a[self.n..].fill(Complex::ZERO);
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
    fn stockham_in_place(&self, data: &mut [Complex], scratch: &mut [Complex]) {
        match &self.kind {
            Kind::Stockham { passes } => stockham(passes, data, scratch),
            Kind::Bluestein { .. } => unreachable!("Bluestein's inner FFT is a power of two"),
        }
    }

    /// In-place inverse transform without the 1/n factor:
    /// `x[j] = sum_k X[k] exp(+2 pi i j k / n)`.
    pub fn inverse(&self, data: &mut [Complex], scratch: &mut Vec<Complex>) {
        for v in data.iter_mut() {
            *v = v.conj();
        }
        self.forward(data, scratch);
        for v in data.iter_mut() {
            *v = v.conj();
        }
    }
}

/// The radices of `n` (4s first, then 2, 3, 5, 7, ... up to [`MAX_RADIX`]),
/// or `None` when a larger prime factor remains.
fn radices(mut n: usize) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    while n.is_multiple_of(4) {
        out.push(4);
        n /= 4;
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
struct Pass {
    r: usize,
    ns: usize,
    /// `exp(-2 pi i k q / (ns r))` at `k * (r - 1) + q - 1`, for k in
    /// `0..ns` and q in `1..r`.
    twiddles: Vec<Complex>,
    /// `exp(-2 pi i q / r)` for q in `0..r` (generic butterfly).
    dft: Vec<Complex>,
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
fn stockham(passes: &[Pass], x: &mut [Complex], y: &mut [Complex]) {
    let n = x.len();
    let mut in_x = true;
    let mut v = [Complex::ZERO; MAX_RADIX];
    let mut t = [Complex::ZERO; MAX_RADIX];
    for pass in passes {
        let (r, ns) = (pass.r, pass.ns);
        let (src, dst): (&[Complex], &mut [Complex]) =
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

/// In-place r-point DFT of `v[..r]`; `dft[q]` is `exp(-2 pi i q / r)`.
#[inline]
fn butterfly(
    r: usize,
    v: &mut [Complex; MAX_RADIX],
    t: &mut [Complex; MAX_RADIX],
    dft: &[Complex],
) {
    match r {
        2 => {
            let (a, b) = (v[0], v[1]);
            v[0] = a + b;
            v[1] = a - b;
        }
        3 => {
            // exp(-2 pi i / 3) = -1/2 - i sqrt(3)/2
            const S: f64 = 0.866_025_403_784_438_6;
            let (a, b, c) = (v[0], v[1], v[2]);
            let s = b + c;
            let m = a - s.scale(0.5);
            let d = (b - c).scale(S).mul_i();
            v[0] = a + s;
            v[1] = m - d;
            v[2] = m + d;
        }
        4 => {
            let (a, b, c, d) = (v[0], v[1], v[2], v[3]);
            let (s0, d0) = (a + c, a - c);
            let (s1, d1) = (b + d, (b - d).mul_i());
            v[0] = s0 + s1;
            v[1] = d0 - d1;
            v[2] = s0 - s1;
            v[3] = d0 + d1;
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

/// 2-D FFT of a real `w x h` plane (row-major) with periodic boundaries.
///
/// The spectrum is kept for `kx` in `0..=w/2` (the other half is its complex
/// conjugate) and stored column by column: `spectrum[kx * h + ky]`.
pub struct RealFft2 {
    w: usize,
    h: usize,
    row: Fft,
    col: Fft,
    /// Row spectra, `h` rounded up to even rows of `w / 2 + 1`.
    rows: Vec<Complex>,
    /// Column-major half spectrum.
    spectrum: Vec<Complex>,
    /// Output rows, `h` rounded up to even.
    out: Vec<f64>,
}

impl RealFft2 {
    pub fn new(w: usize, h: usize) -> Self {
        let hw = w / 2 + 1;
        let h2 = h.div_ceil(2) * 2;
        Self {
            w,
            h,
            row: Fft::new(w),
            col: Fft::new(h),
            rows: vec![Complex::ZERO; h2 * hw],
            spectrum: vec![Complex::ZERO; hw * h],
            out: vec![0.0; h2 * w],
        }
    }

    /// Number of stored columns, `w / 2 + 1`.
    pub fn half_width(&self) -> usize {
        self.w / 2 + 1
    }

    /// The half spectrum of `plane` (`spectrum[kx * h + ky]`, unnormalized).
    pub fn forward(&mut self, plane: &[f64], workers: usize) -> Vec<Complex> {
        self.transform(plane, workers, None::<fn(usize, usize) -> f64>);
        self.spectrum.clone()
    }

    /// Replaces `plane` by `IFFT2(m(kx, ky) * FFT2(plane))` for a real
    /// multiplier with `m(kx, ky) = m(w - kx, h - ky)` (so the result is
    /// real). `kx` is in `0..=w/2`, `ky` in `0..h`.
    pub fn filter(
        &mut self,
        plane: &mut [f64],
        workers: usize,
        m: impl Fn(usize, usize) -> f64 + Sync,
    ) {
        self.transform(plane, workers, Some(&m));
        self.inverse_rows(plane, workers);
    }

    /// Row FFTs (two rows per complex FFT) and column FFTs; with a
    /// multiplier, also multiplies and transforms the columns back.
    fn transform(
        &mut self,
        plane: &[f64],
        workers: usize,
        m: Option<impl Fn(usize, usize) -> f64 + Sync>,
    ) {
        let (w, h) = (self.w, self.h);
        assert_eq!(plane.len(), w * h, "plane size mismatch");
        if w == 0 || h == 0 {
            return;
        }
        let hw = w / 2 + 1;
        let row = &self.row;
        for_each_row_chunk(&mut self.rows, 2 * hw, workers, |first_pair, chunk| {
            let mut z = vec![Complex::ZERO; w];
            let mut scratch = Vec::new();
            for (p, pair) in chunk.chunks_exact_mut(2 * hw).enumerate() {
                let y0 = 2 * (first_pair + p);
                let r0 = &plane[y0 * w..(y0 + 1) * w];
                if y0 + 1 < h {
                    let r1 = &plane[(y0 + 1) * w..(y0 + 2) * w];
                    for x in 0..w {
                        z[x] = Complex::new(r0[x], r1[x]);
                    }
                } else {
                    for x in 0..w {
                        z[x] = Complex::new(r0[x], 0.0);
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
                    b[k] = Complex::new(0.5 * d.im, -0.5 * d.re);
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
    fn inverse_rows(&mut self, plane: &mut [f64], workers: usize) {
        let (w, h) = (self.w, self.h);
        if w == 0 || h == 0 {
            return;
        }
        let hw = w / 2 + 1;
        let norm = 1.0 / (w as f64 * h as f64);
        let (spectrum, row) = (&self.spectrum, &self.row);
        for_each_row_chunk(&mut self.out, 2 * w, workers, |first_pair, chunk| {
            let mut z = vec![Complex::ZERO; w];
            let mut scratch = Vec::new();
            for (p, pair) in chunk.chunks_exact_mut(2 * w).enumerate() {
                let y0 = 2 * (first_pair + p);
                let a = |k: usize| spectrum[k * h + y0];
                let b = |k: usize| {
                    if y0 + 1 < h {
                        spectrum[k * h + y0 + 1]
                    } else {
                        Complex::ZERO
                    }
                };
                for k in 0..w {
                    z[k] = if k < hw {
                        // A + iB
                        let (a, b) = (a(k), b(k));
                        Complex::new(a.re - b.im, a.im + b.re)
                    } else {
                        // conj(A[w-k]) + i conj(B[w-k])
                        let (a, b) = (a(w - k), b(w - k));
                        Complex::new(a.re + b.im, b.re - a.im)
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

    fn naive_dft(x: &[Complex]) -> Vec<Complex> {
        let n = x.len();
        (0..n)
            .map(|k| {
                x.iter()
                    .enumerate()
                    .fold(Complex::ZERO, |acc, (j, &v)| acc + v * root(j * k, n))
            })
            .collect()
    }

    fn signal(n: usize, salt: u64) -> Vec<Complex> {
        (0..n as u64)
            .map(|i| {
                Complex::new(
                    ae_detmath::unit(salt, i * 2) - 0.5,
                    ae_detmath::unit(salt, i * 2 + 1) - 0.5,
                )
            })
            .collect()
    }

    fn max_err(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(p, q)| (p.re - q.re).abs().max((p.im - q.im).abs()))
            .fold(0.0, f64::max)
    }

    const LENGTHS: [usize; 24] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 25, 27, 30, 31, 32, 37, 49, 60, 61, 97, 120, 135,
    ];

    #[test]
    fn matches_the_naive_dft_for_many_lengths() {
        for n in LENGTHS {
            let x = signal(n, n as u64);
            let mut y = x.clone();
            Fft::new(n).forward(&mut y, &mut Vec::new());
            let err = max_err(&y, &naive_dft(&x));
            assert!(err < 1e-12 * n as f64, "n = {n}: error {err}");
        }
    }

    #[test]
    fn inverse_undoes_forward() {
        for n in LENGTHS {
            let x = signal(n, 3);
            let plan = Fft::new(n);
            let mut y = x.clone();
            let mut scratch = Vec::new();
            plan.forward(&mut y, &mut scratch);
            plan.inverse(&mut y, &mut scratch);
            let y: Vec<Complex> = y.iter().map(|v| v.scale(1.0 / n as f64)).collect();
            assert!(max_err(&x, &y) < 1e-13, "n = {n}");
        }
    }

    #[test]
    fn large_primes_use_bluestein_and_others_do_not() {
        assert!(radices(1920).is_some());
        assert!(radices(1080).is_some());
        assert!(radices(29 * 31).is_some());
        assert!(radices(37).is_none());
        assert!(matches!(Fft::new(1031).kind, Kind::Bluestein { .. }));
        assert!(matches!(Fft::new(1024).kind, Kind::Stockham { .. }));
    }

    fn plane(w: usize, h: usize, salt: u64) -> Vec<f64> {
        (0..(w * h) as u64)
            .map(|i| ae_detmath::unit(salt, i) - 0.5)
            .collect()
    }

    fn naive_dft2(p: &[f64], w: usize, h: usize, kx: usize, ky: usize) -> Complex {
        let mut acc = Complex::ZERO;
        for y in 0..h {
            for x in 0..w {
                let phase = root(kx * x, w) * root(ky * y, h);
                acc = acc + phase.scale(p[y * w + x]);
            }
        }
        acc
    }

    #[test]
    fn real_2d_forward_matches_the_naive_dft() {
        for (w, h) in [
            (1, 1),
            (1, 5),
            (6, 1),
            (8, 6),
            (7, 5),
            (5, 8),
            (12, 9),
            (37, 3),
        ] {
            let p = plane(w, h, (w * 31 + h) as u64);
            let spec = RealFft2::new(w, h).forward(&p, 2);
            for kx in 0..=w / 2 {
                for ky in 0..h {
                    let want = naive_dft2(&p, w, h, kx, ky);
                    let got = spec[kx * h + ky];
                    let err = (got.re - want.re).abs().max((got.im - want.im).abs());
                    assert!(err < 1e-11, "{w}x{h} ({kx}, {ky}): {got:?} vs {want:?}");
                }
            }
        }
    }

    #[test]
    fn filter_with_one_is_the_identity_and_a_shift_is_exact() {
        for (w, h) in [(1, 1), (1, 4), (5, 1), (8, 6), (7, 5), (9, 10), (37, 4)] {
            let p = plane(w, h, 9);
            let mut q = p.clone();
            let mut fft = RealFft2::new(w, h);
            fft.filter(&mut q, 3, |_, _| 1.0);
            let err = p
                .iter()
                .zip(&q)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-13, "{w}x{h}: {err}");
        }
    }

    #[test]
    fn filter_bits_do_not_depend_on_the_worker_count() {
        let (w, h) = (45, 37);
        let p = plane(w, h, 5);
        let run = |workers| {
            let mut q = p.clone();
            RealFft2::new(w, h).filter(&mut q, workers, |kx, ky| {
                1.0 / (1.0 + (kx * kx + ky * ky) as f64)
            });
            q.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let one = run(1);
        for workers in [2, 3, 8] {
            assert_eq!(one, run(workers), "workers = {workers}");
        }
    }
}
