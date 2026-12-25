//! Kuwahara-type filters with a per-pixel size, host independent (moved out
//! of `ae_plugin_kit`, which keeps the After Effects plumbing).
//!
//! - [`kuwahara`]: summed-area tables ([`Sat`]) and the classic square
//!   quadrants with a fractional size per pixel.
//! - [`sector`]: round and edge-following (anisotropic) windows with eight
//!   polynomial-weighted sectors, and the structure tensor.
//!
//! Both weigh their regions with [`blend`]. Only +, -, *, /, sqrt and integer
//! powers are used, so results are bit-identical on every platform and for
//! every worker count. ColorKuwahara, ChannelKuwahara and Sa_inshou use it.

pub mod fitted;
#[cfg(feature = "gpu")]
pub mod frame_gpu;
pub mod kuwahara;
pub mod lane;
pub mod pixels;
pub mod rounds;
pub mod sector;
#[cfg(feature = "gpu")]
pub mod sector_gpu;
pub mod squares;
pub mod tensor;
pub mod varied;

// The re-exports mirror the de-facto API: everything the tracks import
// through the `kuwahara::` / `sector::` module paths is also available at
// the crate root. (The module paths keep working; nothing was moved.)
pub use kuwahara::{blend, interpolate_size2, quadrants, Sat, EPS};
pub use sector::{
    orientations, sector_kuwahara, tensor_radius, window_margin, CircleKernels, Kernel,
    OrientedKernels, Shape, Window,
};
