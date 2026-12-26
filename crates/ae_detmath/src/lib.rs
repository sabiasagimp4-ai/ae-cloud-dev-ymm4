//! Deterministic math for effects: the same inputs give the same bits on
//! every platform, compiler target and thread count, so a seed always paints
//! the same frame and a native preview matches the .aex pixel for pixel.
//!
//! - [`hash`]: SplitMix64 ([`mix64`]), uniform numbers drawn from a hash
//!   ([`unit`]) and a hash of an integer lattice point ([`hash3`]).
//! - [`noise`]: smooth value noise, 1-D ([`value1`], with a precomputed
//!   [`Lattice1`] for hot loops) and 3-D ([`value3`], [`value3_grad`]).
//! - [`trig`]: [`sin_cos`] without libm and the more accurate
//!   [`sin_cos_precise`], [`to_radians`] and [`floor_small`].
//! - [`elementary`]: [`ln`], [`exp`], [`pow`] / [`pow_signed`], [`atan`] and
//!   [`atan2`] without libm.
//! - [`x4`]: the same functions on four values at once (AVX2), same bits.
//!
//! Only integer operations, +, -, *, /, sqrt and floor are used (`f64::sin`, `exp`
//! and friends call the platform's libm, whose last bits differ between
//! Windows, macOS and Linux).
//!
//! Moved out of Sa_inshou (strokes, grain) and VectorWarp (Wiggle,
//! Turbulence); their outputs are unchanged.

pub mod elementary;
pub mod hash;
pub mod noise;
pub mod trig;
pub mod x4;

pub use elementary::{atan, atan2, exp, ln, pow, pow_signed, round_small};
pub use hash::{hash3, mix64, unit, SplitMix64};
pub use noise::{smoothstep, value1, value3, value3_grad, Lattice1};
pub use trig::{floor_small, sin_cos, sin_cos_precise, to_radians};
