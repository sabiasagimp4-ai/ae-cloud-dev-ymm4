//! Image smoothing via L0 gradient minimization (Xu, Lu, Xu and Jia, "Image
//! Smoothing via L0 Gradient Minimization", SIGGRAPH Asia 2011), host
//! independent.
//!
//! - [`fft`]: a deterministic complex FFT of any length (mixed radix 2 / 3 /
//!   4 / 5 / small primes, Bluestein for the rest) and the 2-D transform of a
//!   real plane ([`RealFft2`]).
//! - [`fft32`]: the f32 twin of [`fft`], used only for the solver's filter
//!   step under the ~1 % approximation policy (2026-11-28).
//! - [`lanes`]: eight [`fft32`] transforms side by side (AVX2 when the CPU has
//!   it) and the stages of the solver's 2-D filter.
//! - [`l0`]: the solver for one real plane ([`smooth`]) or several planes
//!   sharing their edges ([`smooth_planes`], the paper's colour version),
//!   with periodic boundaries; the forward differences [`gradient`] and
//!   their adjoint [`adjoint`] (D^T, applied in the spatial domain).
//!
//! Only +, -, *, / and the libm-free sine / cosine of `ae_detmath` are used.
//! The f64 path is bit-identical on every platform and for every worker
//! count; the solver's f32 filter is worker-count and platform independent
//! too, but sits ~1e-5 away from the f64 filter (measured in the `fft32`
//! tests), inside the programme's error budget.
//! L0Gradient uses it.

pub mod fft;
pub mod fft32;
pub mod l0;
pub mod lanes;

pub use fft::{Complex, Fft, RealFft2};
pub use fft32::{Complex32, Fft32};
pub use l0::{
    adjoint, gradient, smooth, smooth_planes, smooth_planes_with_workers, smooth_with_workers,
    Schedule,
};
