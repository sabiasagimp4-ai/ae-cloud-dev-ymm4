//! Reusable building blocks for After Effects effect plug-ins written in Rust.
//!
//! Everything outside the `ae` feature is host-independent so it can be unit
//! tested on any CI runner (Windows, macOS arm64/x86_64) without After Effects.
//!
//! - [`world`]: validate world geometry (stride sign, alignment, NULL, overflow)
//!   before touching any pixel.
//! - [`pixels`]: decode/encode AE ARGB rows (8/16/32 bpc) to straight RGBA f32.
//! - [`alpha`]: premultiply helpers and a straight-alpha acceptance check.
//! - [`cleanup`]: always check layers back in on error and panic paths.
//! - [`image`]: a plain straight-RGBA image and value sanitizers.
//! - [`imaging`]: the small f32 helpers the effect tracks share (sRGB
//!   transfer, Rec. 709 luma, smoothstep, Gaussian kernels, separable
//!   blurs, bilinear sampling) — one copy, bit-identical to the per-track
//!   copies they replace.
//! - [`geometry`]: the output region inside a larger input, and the host's
//!   downsampling.
//! - [`parallel`]: bounded, deterministic row parallelism and work sharing
//!   (`for_each_row_chunk`, `for_each_row_range`, `par_map`, `par_rows`)
//!   without a global pool.
//! - [`simd`]: `with_avx2` for hot loops, and an example kernel with runtime
//!   CPU feature detection and a bit-identical scalar fallback.
//! - [`sdk`]: compare SDK integer fields whose types differ between the Windows
//!   and macOS headers.
//! - `ae` (feature): adapters for the pinned `after-effects` crate (layer
//!   decode/encode, spread over threads for large worlds, and SmartFX
//!   helpers — including the layer-parameter checkout pair
//!   `pre_render_with_margin_and_layer` / `smart_render_region_with_layer`
//!   for effects that read a second, reference layer beside their input,
//!   and the multi-time checkout pair `pre_render_with_margin_and_times` /
//!   `smart_render_region_with_frames` for temporal effects that check
//!   the input layer out at several times in one pre-render, and
//!   `pre_render_with_edge_margins` for effects whose input request
//!   grows by a different amount on every side).
//!
//! Image algorithms live in their own crates next to this one: `ae_kuwahara`
//! (Kuwahara filters), `ae_color` (colour spaces), `ae_detmath`
//! (deterministic hashing, noise and trigonometry) and `ae_svd` (truncated
//! SVD).

pub mod alpha;
pub mod cleanup;
pub mod frame_alloc;
pub mod geometry;
pub mod host_pixels;
pub mod image;
pub mod imaging;
pub mod parallel;
pub mod pixels;
pub mod pool;
pub mod scoped;
pub mod sdk;
pub mod separable;
pub mod simd;
pub mod sobel;
pub mod world;


pub use cleanup::{with_checkouts, with_render_cleanup, CheckinHost, CheckoutTracker};
pub use world::{checked_world_access, Depth, WorldAccessError, WorldLayout};
