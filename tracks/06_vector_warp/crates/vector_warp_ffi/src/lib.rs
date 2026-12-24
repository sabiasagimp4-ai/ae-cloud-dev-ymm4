//! Vector Warp for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`vector_warp_plugin`) and
//! the native preview (`vector_warp_preview`) compile. The first consumer
//! is the YMM4 video-effect plug-in in `tracks/06_vector_warp/ymm4/`; the
//! ABI is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16), `xdog_ffi` (Track 49) and
//! `pixelcomp_ffi` (Track 63) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is
//! safe to call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! Vector Warp traces the whole picture (regions depend on the whole
//! image), which matches the ABI's whole-frame shape: the FFI output
//! is `effect::render` of the full frame, bit for bit. The core's
//! alpha is binary (alpha >= 0.5 is opaque) and the output alpha is
//! computed by the core itself (region stacking + anti-aliased edges),
//! so comparisons against the ABI's premultiplied output are made
//! against the premultiplication of the core's straight output.
//!
//! A panic never crosses the boundary: `onmk_vector_warp_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_region`, `vectorize`/`draw` separately, the guided
// vectorize the preview's segmentation option uses); the FFI only
// needs `render`, so those are dead code in this crate. The file
// pulls its sibling modules (quantize, regions, trace, warp,
// shape_ops, raster, strokes, denoise) in through explicit `#[path]`
// attributes, exactly as the preview includes it.
#[allow(dead_code)]
#[path = "../../vector_warp_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{
    Composite, Downsample, Gap, Join, MergeMode, PathType, Points, Settings, ShapeOps, TrimMode,
    View, MAX_COLORS_PARAM, MAX_COPIES, MAX_DENOISE, MAX_EDGE_SMOOTH, MAX_EDGE_SNAP,
    MAX_KEEP_LINES, MAX_MIN_REGION, MAX_MIN_WIDTH, MAX_OUTLINE, MAX_POLAR_ANGLE, MAX_RIDGES,
    MAX_SMOOTHNESS, MAX_TURB_COMPLEXITY, MAX_WIGGLE_DETAIL,
};

/// ABI version returned by [`onmk_abi_version`]. Bump on any breaking
/// change to the exported signatures or the format/status constants.
pub const ONMK_ABI_VERSION: u32 = 1;

/// Pixel format: 8-bit BGRA, premultiplied alpha, 4 bytes per pixel.
/// This is Direct2D's `B8G8R8A8_UNorm` with premultiplied alpha mode.
pub const ONMK_FORMAT_BGRA8_PREMULT: i32 = 0;
/// Pixel format: 32-bit float RGBA, premultiplied alpha, 16 bytes per
/// pixel. Direct2D's `R32G32B32A32_Float` with premultiplied alpha mode.
pub const ONMK_FORMAT_RGBA32F_PREMULT: i32 = 1;

/// Success.
pub const ONMK_OK: i32 = 0;
/// A required pointer (image in/out) was null.
pub const ONMK_ERR_NULL_POINTER: i32 = -1;
/// Width/height out of range.
pub const ONMK_ERR_BAD_DIMENSIONS: i32 = -2;
/// Unknown pixel-format value.
pub const ONMK_ERR_BAD_FORMAT: i32 = -3;
/// Stride too small for the width/format, or (float format) not a
/// multiple of 4 bytes.
pub const ONMK_ERR_BAD_STRIDE: i32 = -4;
/// The effect panicked; the output buffer contents are unspecified.
pub const ONMK_ERR_PANIC: i32 = -100;

/// Number of `f64` slots in the flat parameter array, in the AE
/// plug-in's parameter order (see this crate's README for the full
/// table). The AE plug-in has 61 parameters; the one colour
/// (Outline Color) expands to three slots, so 63.
pub const PARAM_COUNT: usize = 63;

/// Largest width/height accepted (YMM4's own bitmap limit is 8192-ish;
/// this is a sanity bound against garbage inputs, not a product limit).
const MAX_DIMENSION: i32 = 1 << 15;

/// YMM4 renders one frame per call and has no Multi-Frame Rendering, so
/// unlike the AE build (where concurrent MFR frames share the cores
/// through the kit's render slots) the FFI build lets the effect core
/// use every CPU thread, whatever per-call cap the effect passes. Kit output is bit-identical
/// for any worker count, so this changes speed only, never pixels.
fn use_full_parallelism() {
    ae_plugin_kit::pool::enable();
    if let Ok(n) = std::thread::available_parallelism() {
        ae_plugin_kit::parallel::set_worker_cap_override(usize::from(n));
    }
}

/// Version of the `onmk_*` C ABI implemented by this library.
///
/// # C signature
/// `uint32_t onmk_abi_version(void)`
#[no_mangle]
pub extern "C" fn onmk_abi_version() -> u32 {
    ONMK_ABI_VERSION
}

/// Number of `f64` parameter slots [`onmk_vector_warp_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_vector_warp_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_vector_warp_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The slots
/// are in AE units: pixel lengths at full resolution, percents and
/// degrees as the AE sliders show them, popups as their 1-based AE
/// values, the colour as normalized RGB.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    let o = d.shape;
    [
        d.colors as f64,                         // 0  Posterize Levels
        d.smoothness as f64,                     // 1  Smoothness (px)
        d.min_region as f64,                     // 2  Min Region (px)
        d.pucker_bloat as f64,                   // 3  Pucker & Bloat (%)
        d.decimate as f64,                       // 4  Decimate (%)
        d.path_type as i32 as f64,               // 5  Path Type (popup)
        d.outline_width as f64,                  // 6  Outline Width (px)
        d.outline_color[0] as f64,               // 7  Outline Color R
        d.outline_color[1] as f64,               // 8  Outline Color G
        d.outline_color[2] as f64,               // 9  Outline Color B
        d.view as i32 as f64,                    // 10 View (popup)
        d.level as f64,                          // 11 Level (%)
        o.gap as i32 as f64,                     // 12 Gap Fill (popup)
        o.merge as i32 as f64,                   // 13 Merge Paths (popup)
        o.trim_start as f64,                     // 14 Trim Start (%)
        o.trim_end as f64,                       // 15 Trim End (%)
        o.trim_offset as f64,                    // 16 Trim Offset (deg)
        o.trim_mode as i32 as f64,               // 17 Trim Multiple Paths (popup)
        o.offset_amount as f64,                  // 18 Offset Amount (px)
        o.offset_join as i32 as f64,             // 19 Offset Line Join (popup)
        o.miter_limit as f64,                    // 20 Offset Miter Limit
        o.copies as f64,                         // 21 Repeater Copies
        o.copy_offset as f64,                    // 22 Repeater Offset
        o.rep_center[0] as f64,                  // 23 Repeater Center X (%)
        o.rep_center[1] as f64,                  // 24 Repeater Center Y (%)
        o.rep_position[0] as f64,                // 25 Repeater Position X (px)
        o.rep_position[1] as f64,                // 26 Repeater Position Y (px)
        o.rep_scale as f64,                      // 27 Repeater Scale (%)
        o.rep_rotation as f64,                   // 28 Repeater Rotation (deg)
        o.rep_start_opacity as f64,              // 29 Repeater Start Opacity (%)
        o.rep_end_opacity as f64,                // 30 Repeater End Opacity (%)
        o.rep_composite as i32 as f64,           // 31 Repeater Composite (popup)
        o.round_radius as f64,                   // 32 Round Corners Radius (px)
        o.twist_angle as f64,                    // 33 Twist Angle (deg)
        o.twist_center[0] as f64,                // 34 Twist Center X (%)
        o.twist_center[1] as f64,                // 35 Twist Center Y (%)
        o.wiggle_size as f64,                    // 36 Wiggle Size (px)
        o.wiggle_detail as f64,                  // 37 Wiggle Detail
        o.wiggle_points as i32 as f64,           // 38 Wiggle Points (popup)
        o.wiggle_correlation as f64,             // 39 Wiggle Correlation (%)
        o.wiggle_temporal as f64,                // 40 Wiggle Temporal Phase (deg)
        o.wiggle_spatial as f64,                 // 41 Wiggle Spatial Phase (deg)
        o.wiggle_seed as f64,                    // 42 Wiggle Seed
        o.zigzag_size as f64,                    // 43 Zig Zag Size (px)
        o.zigzag_ridges as f64,                  // 44 Zig Zag Ridges
        o.zigzag_points as i32 as f64,           // 45 Zig Zag Points (popup)
        d.min_width as f64,                      // 46 Min Width (px)
        d.denoise as f64,                        // 47 Denoise (px)
        d.keep_lines as f64,                     // 48 Keep Lines (%)
        d.edge_smooth as f64,                    // 49 Edge Smoothing (px)
        d.gradient as f64,                       // 50 Gradient Fill (%)
        d.edge_snap as f64,                      // 51 Edge Snap (px)
        if d.scale_to_size { 1.0 } else { 2.0 }, // 52 Size Scaling (popup)
        o.turb_amount as f64,                    // 53 Turbulence (px)
        o.turb_size as f64,                      // 54 Turbulence Size (px)
        o.turb_complexity as f64,                // 55 Turbulence Complexity
        o.turb_evolution as f64,                 // 56 Turbulence Evolution (deg)
        o.polar_amount as f64,                   // 57 Polar Warp (%)
        o.polar_angle as f64,                    // 58 Polar Angle (deg)
        o.polar_share as f64,                    // 59 Polar Share (%)
        o.polar_seed as f64,                     // 60 Polar Seed
        o.polar_spread as f64,                   // 61 Polar Center Spread (%)
        d.centroid_scale as f64,                 // 62 Centroid Scale (%)
    ]
}

/// Convert a complete slot array into the core settings. The
/// conversion mirrors the AE boundary (`vector_warp_plugin`'s
/// `settings`, and the native preview's `parse_settings`, which is
/// written to match it): float values are clamped to the AE valid
/// ranges and narrowed to f32, integer sliders are rounded then
/// clamped, popups go through the core's own `from_popup`. The core
/// has no `sanitized()`; the remaining non-finite handling lives
/// inside the core (`finite_or` at every use site).
fn settings_from_slots(v: &[f64; PARAM_COUNT]) -> Settings {
    let f = |i: usize, lo: f64, hi: f64| v[i].clamp(lo, hi) as f32;
    let n = |i: usize, lo: i32, hi: i32| (v[i].round() as i64).clamp(lo as i64, hi as i64) as i32;
    let shape = ShapeOps {
        gap: Gap::from_popup(v[12] as i32),
        merge: MergeMode::from_popup(v[13] as i32),
        trim_start: f(14, 0.0, 100.0),
        trim_end: f(15, 0.0, 100.0),
        trim_offset: f(16, -3600.0, 3600.0),
        trim_mode: TrimMode::from_popup(v[17] as i32),
        offset_amount: f(18, -100.0, 100.0),
        offset_join: Join::from_popup(v[19] as i32),
        miter_limit: f(20, 1.0, 20.0),
        copies: n(21, 1, MAX_COPIES),
        copy_offset: n(22, -MAX_COPIES, MAX_COPIES),
        rep_center: [f(23, -1000.0, 2000.0), f(24, -1000.0, 2000.0)],
        rep_position: [f(25, -4000.0, 4000.0), f(26, -4000.0, 4000.0)],
        rep_scale: f(27, 1.0, 1000.0),
        rep_rotation: f(28, -3600.0, 3600.0),
        rep_start_opacity: f(29, 0.0, 100.0),
        rep_end_opacity: f(30, 0.0, 100.0),
        rep_composite: Composite::from_popup(v[31] as i32),
        round_radius: f(32, 0.0, 500.0),
        twist_angle: f(33, -3600.0, 3600.0),
        twist_center: [f(34, -1000.0, 2000.0), f(35, -1000.0, 2000.0)],
        wiggle_size: f(36, 0.0, 500.0),
        wiggle_detail: n(37, 0, MAX_WIGGLE_DETAIL),
        wiggle_points: Points::from_popup(v[38] as i32),
        wiggle_correlation: f(39, 0.0, 100.0),
        wiggle_temporal: f(40, -100000.0, 100000.0),
        wiggle_spatial: f(41, -100000.0, 100000.0),
        wiggle_seed: n(42, 0, 10000),
        zigzag_size: f(43, 0.0, 500.0),
        zigzag_ridges: n(44, 1, MAX_RIDGES),
        zigzag_points: Points::from_popup(v[45] as i32),
        turb_amount: f(53, 0.0, 2000.0),
        turb_size: f(54, 1.0, 4000.0),
        turb_complexity: n(55, 1, MAX_TURB_COMPLEXITY),
        turb_evolution: f(56, -100000.0, 100000.0),
        polar_amount: f(57, 0.0, 100.0),
        polar_angle: f(58, 0.0, MAX_POLAR_ANGLE),
        polar_share: f(59, 0.0, 100.0),
        polar_seed: n(60, 0, 10000),
        polar_spread: f(61, 0.0, 1000.0),
    };
    Settings {
        colors: n(0, 1, MAX_COLORS_PARAM) as u32,
        smoothness: f(1, 0.0, MAX_SMOOTHNESS),
        min_region: f(2, 0.0, MAX_MIN_REGION),
        min_width: f(46, 0.0, MAX_MIN_WIDTH),
        denoise: f(47, 0.0, MAX_DENOISE),
        keep_lines: f(48, 0.0, MAX_KEEP_LINES),
        edge_smooth: f(49, 0.0, MAX_EDGE_SMOOTH),
        gradient: f(50, 0.0, 100.0),
        edge_snap: f(51, 0.0, MAX_EDGE_SNAP),
        scale_to_size: (v[52] as i32) != 2,
        pucker_bloat: f(3, -100.0, 100.0),
        centroid_scale: f(62, 0.0, 300.0),
        decimate: f(4, 0.0, 100.0),
        path_type: PathType::from_popup(v[5] as i32),
        outline_width: f(6, 0.0, MAX_OUTLINE),
        outline_color: [v[7] as f32, v[8] as f32, v[9] as f32],
        view: View::from_popup(v[10] as i32),
        level: f(11, 0.0, 100.0),
        shape,
        // The host's downsampling is not a parameter and the ABI has
        // none: hosts hand over full frames (AE's ds = 1 equivalent).
        downsample: Downsample::default(),
    }
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; extra entries are ignored.
///
/// One AE-boundary detail carries over: AE scales the pixel settings
/// by the host downsample factor `ds`. This ABI has no downsample —
/// hosts hand over full frames — so the values apply unscaled,
/// exactly as in an AE full-resolution render (`ds = 1`).
fn settings_from(params: *const f64, params_len: usize) -> Settings {
    let mut v = default_slots();
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to `params_len`
        // readable f64 values; we read at most PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    settings_from_slots(&v)
}

/// Run Vector Warp on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_vector_warp_process(
///     const uint8_t* in_ptr, int32_t in_stride,
///     uint8_t* out_ptr, int32_t out_stride,
///     int32_t width, int32_t height, int32_t format,
///     const double* params, size_t params_len);
/// ```
/// Strides are in bytes and may exceed the tight row size (padding is
/// skipped). `in_ptr` and `out_ptr` may be the same buffer (in-place).
/// `params` may be null, in which case every parameter takes its default.
///
/// # Safety
/// The caller must guarantee: `in_ptr`/`out_ptr` point to buffers of at
/// least `stride * (height - 1) + width * bytes_per_pixel` bytes with the
/// given strides, valid for reads/writes respectively for the duration of
/// the call; `params`, when non-null, points to `params_len` readable
/// `f64` values. The function is re-entrant and thread-safe.
#[no_mangle]
pub unsafe extern "C" fn onmk_vector_warp_process(
    in_ptr: *const u8,
    in_stride: i32,
    out_ptr: *mut u8,
    out_stride: i32,
    width: i32,
    height: i32,
    format: i32,
    params: *const f64,
    params_len: usize,
) -> i32 {
    use_full_parallelism();
    let run = AssertUnwindSafe(|| {
        // SAFETY: forwarded to process_inner under the caller's guarantees
        // documented above; all validation happens before any dereference
        // beyond those guarantees.
        unsafe {
            process_inner(
                in_ptr, in_stride, out_ptr, out_stride, width, height, format, params, params_len,
            )
        }
    });
    match catch_unwind(run) {
        Ok(code) => code,
        Err(_) => ONMK_ERR_PANIC,
    }
}

/// Validating body of [`onmk_vector_warp_process`].
///
/// # Safety
/// Same contract as [`onmk_vector_warp_process`].
#[allow(clippy::too_many_arguments)]
unsafe fn process_inner(
    in_ptr: *const u8,
    in_stride: i32,
    out_ptr: *mut u8,
    out_stride: i32,
    width: i32,
    height: i32,
    format: i32,
    params: *const f64,
    params_len: usize,
) -> i32 {
    if in_ptr.is_null() || out_ptr.is_null() {
        return ONMK_ERR_NULL_POINTER;
    }
    if !(1..=MAX_DIMENSION).contains(&width) || !(1..=MAX_DIMENSION).contains(&height) {
        return ONMK_ERR_BAD_DIMENSIONS;
    }
    let bytes_per_pixel: usize = match format {
        ONMK_FORMAT_BGRA8_PREMULT => 4,
        ONMK_FORMAT_RGBA32F_PREMULT => 16,
        _ => return ONMK_ERR_BAD_FORMAT,
    };
    let (w, h) = (width as usize, height as usize);
    let row_bytes = w * bytes_per_pixel;
    let valid_stride = |s: i32| -> Option<usize> {
        let s = usize::try_from(s).ok()?;
        if s < row_bytes || (bytes_per_pixel == 16 && s % 4 != 0) {
            None
        } else {
            Some(s)
        }
    };
    let (in_stride, out_stride) = match (valid_stride(in_stride), valid_stride(out_stride)) {
        (Some(i), Some(o)) => (i, o),
        _ => return ONMK_ERR_BAD_STRIDE,
    };
    let in_len = in_stride * (h - 1) + row_bytes;
    let out_len = out_stride * (h - 1) + row_bytes;
    // SAFETY: lengths and strides validated above; the caller guarantees
    // the buffers are at least this large (see the ABI contract).
    let input = unsafe { slice::from_raw_parts(in_ptr, in_len) };
    let settings = settings_from(params, params_len);
    let decoded = match format {
        ONMK_FORMAT_BGRA8_PREMULT => decode_bgra8(input, in_stride, w, h),
        _ => {
            // SAFETY: in_ptr is 4-byte aligned per the ABI contract for
            // the float format (Direct2D map pitch is 4-byte aligned, and
            // hosts must not pass unaligned buffers); length in f32 units
            // is in_len / 4, exact because strides are multiples of 4.
            let floats = unsafe { slice::from_raw_parts(in_ptr.cast::<f32>(), in_len / 4) };
            decode_rgba32f(floats, in_stride / 4, w, h)
        }
    };
    let rendered = effect::render(settings, &decoded);
    // SAFETY: same guarantee as the input buffer.
    let output = unsafe { slice::from_raw_parts_mut(out_ptr, out_len) };
    match format {
        ONMK_FORMAT_BGRA8_PREMULT => encode_bgra8(&rendered, output, out_stride),
        _ => {
            // SAFETY: same alignment contract as the input side.
            let floats = unsafe { slice::from_raw_parts_mut(out_ptr.cast::<f32>(), out_len / 4) };
            encode_rgba32f(&rendered, floats, out_stride / 4);
        }
    }
    ONMK_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::host_pixels::to_u8;
    use ae_plugin_kit::image::Image;
    use std::path::PathBuf;

    /// The default parameter array (AE order, AE units).
    fn defaults() -> [f64; PARAM_COUNT] {
        default_slots()
    }

    /// Reference settings for a slot array, through the very same
    /// conversion the FFI applies (shared `settings_from_slots`), so
    /// the reference renders below are built from the same values
    /// the FFI receives.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        settings_from_slots(slots)
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// Run the FFI float path on an opaque straight image and return
    /// the raw output floats. The output is premultiplied: at output
    /// alpha 1 it equals the core's straight output, and in general
    /// it is the premultiplication of it (Vector Warp computes its
    /// output alpha itself: region stacking + anti-aliased edges).
    fn ffi_float(img: &Image, params: &[f64], pad: usize) -> Vec<[f32; 4]> {
        let (w, h) = (img.width, img.height);
        let stride = w * 16 + pad;
        let mut input = vec![0u8; stride * h];
        for (i, px) in img.pixels.iter().enumerate() {
            let off = (i / w) * stride + (i % w) * 16;
            for (c, v) in px.iter().enumerate() {
                input[off + c * 4..off + c * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        let mut output = vec![0u8; stride * h];
        let code = unsafe {
            onmk_vector_warp_process(
                input.as_ptr(),
                stride as i32,
                output.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                ONMK_FORMAT_RGBA32F_PREMULT,
                params.as_ptr(),
                params.len(),
            )
        };
        assert_eq!(code, ONMK_OK);
        let mut pixels = Vec::with_capacity(w * h);
        for i in 0..w * h {
            let off = (i / w) * stride + (i % w) * 16;
            pixels.push(std::array::from_fn(|c| {
                f32::from_ne_bytes(output[off + c * 4..off + c * 4 + 4].try_into().unwrap())
            }));
        }
        pixels
    }

    /// Premultiply a straight image the way `encode_rgba32f` does
    /// (one f32 multiply per channel). FFI output lives in
    /// premultiplied space, so fixture comparisons happen there.
    fn premult(img: &Image) -> Vec<[f32; 4]> {
        img.pixels
            .iter()
            .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
            .collect()
    }

    /// One case: the defaults with the given slot edits.
    fn case(edits: &[(usize, f64)]) -> [f64; PARAM_COUNT] {
        let mut p = defaults();
        for &(slot, value) in edits {
            p[slot] = value;
        }
        p
    }

    /// The ABI output must equal the core's own `effect::render`
    /// bit-for-bit on the parity fixtures, through both a tight and a
    /// padded stride. The comparison is in premultiplied space (see
    /// `premult`). The first three cases are the parity TOML's
    /// (scripts/cloud/parity/vectorwarp.toml); the rest exercise the
    /// shape operators and views the TOML does not reach, on test01.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // Slot indices (see default_slots): 0 Colors, 3 Pucker &
        // Bloat, 4 Decimate, 5 Path Type, 6 Outline Width, 7..=9
        // Outline Color, 10 View, 11 Level, 12 Gap Fill, 13 Merge
        // Paths, 14/15 Trim Start/End, 18 Offset Amount, 21 Repeater
        // Copies, 25 Repeater Position X, 27 Repeater Scale,
        // 36 Wiggle Size, 42 Wiggle Seed, 52 Size Scaling,
        // 53 Turbulence, 54 Turbulence Size, 57 Polar Warp,
        // 62 Centroid Scale.
        let toml_cases: [(&str, [f64; PARAM_COUNT]); 3] = [
            ("default", case(&[])),
            ("centroid_scale_130", case(&[(62, 130.0)])),
            ("centroid_scale_70", case(&[(62, 70.0)])),
        ];
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            for (case_name, params) in &toml_cases {
                let expected = premult(&effect::render(settings_of(params), &img));
                for pad in [0usize, 64] {
                    let got = ffi_float(&img, params, pad);
                    assert_eq!(got, expected, "{name} case {case_name} pad {pad}");
                }
            }
        }
        let img = fixture("test01_1920x1080.png");
        let extra_cases: [(&str, [f64; PARAM_COUNT]); 10] = [
            ("pucker_60", case(&[(3, 60.0)])),
            ("decimate_polygon", case(&[(4, 40.0), (5, 2.0)])),
            (
                "outline_orange",
                case(&[(6, 6.0), (7, 1.0), (8, 0.5), (9, 0.0)]),
            ),
            ("view_paths", case(&[(10, 2.0)])),
            ("view_overlay", case(&[(10, 3.0)])),
            ("level_50", case(&[(11, 50.0)])),
            (
                "merge_add_offset_gap",
                case(&[(13, 2.0), (18, -10.0), (12, 2.0)]),
            ),
            ("trim_20_80", case(&[(14, 20.0), (15, 80.0)])),
            ("repeater_3", case(&[(21, 3.0), (25, 40.0), (27, 80.0)])),
            (
                "wiggle_turb_polar",
                case(&[(36, 20.0), (42, 7.0), (53, 120.0), (54, 300.0), (57, 60.0)]),
            ),
        ];
        for (case_name, params) in &extra_cases {
            let expected = premult(&effect::render(settings_of(params), &img));
            for pad in [0usize, 64] {
                let got = ffi_float(&img, params, pad);
                assert_eq!(got, expected, "test01 case {case_name} pad {pad}");
            }
        }
        // Size Scaling (slot 52) is exercised on the small frames of
        // `bgra8_matches_float_path_on_opaque_input`: at 1920x1080 the
        // size factor is 1 for both popup values, so a fixture case
        // here could not tell them apart.
    }

    fn synthetic_opaque(w: usize, h: usize) -> Image {
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push([
                    ((x * 7 + y * 3) % 256) as f32 / 255.0,
                    ((x * 5 + y * 11) % 256) as f32 / 255.0,
                    ((x * 13 + y * 17) % 256) as f32 / 255.0,
                    1.0,
                ]);
            }
        }
        Image::new(w, h, pixels)
    }

    fn run_bgra8(input: &[u8], w: usize, h: usize, params: &[f64]) -> (i32, Vec<u8>) {
        let stride = w * 4;
        let mut buf = input.to_vec();
        let code = unsafe {
            onmk_vector_warp_process(
                buf.as_ptr(),
                stride as i32,
                buf.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                ONMK_FORMAT_BGRA8_PREMULT,
                params.as_ptr(),
                params.len(),
            )
        };
        (code, buf)
    }

    /// Level 0 is Vector Warp's exact identity parameter set (the
    /// core returns the input itself), so the BGRA8 path must
    /// round-trip opaque input byte-for-byte under it.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let (code, got) = run_bgra8(&bytes, w, h, &case(&[(11, 0.0)]));
        assert_eq!(code, ONMK_OK);
        assert_eq!(got, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on opaque
    /// input: both decode to the same f32 image, so both encode the
    /// same core output (at alpha 1 the premultiplication is the
    /// identity).
    #[test]
    fn bgra8_matches_float_path_on_opaque_input() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        for params in [
            defaults(),
            // Centroid Scale + Pucker, and Fixed Pixels size scaling
            // (on a small frame the size factor differs per popup).
            case(&[(62, 130.0), (3, 40.0)]),
            case(&[(52, 2.0)]),
        ] {
            // Float path -> quantize with the shared byte conversion.
            let float_px = ffi_float(&img, &params, 0);
            let mut want = Vec::with_capacity(w * h * 4);
            for px in &float_px {
                want.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), to_u8(px[3])]);
            }
            // Byte path from the same source bytes.
            let mut bytes = Vec::with_capacity(w * h * 4);
            for px in &img.pixels {
                bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
            }
            let (code, got) = run_bgra8(&bytes, w, h, &params);
            assert_eq!(code, ONMK_OK);
            assert_eq!(got, want);
        }
    }

    /// Premultiplied round trip at alpha 1/2 (a power of two, so the
    /// divide/multiply are exact): feeding premultiplied data must
    /// yield the premultiplication of the core's straight output,
    /// bit-for-bit. The comparison is against premult(core output),
    /// not the input: Vector Warp computes its output alpha itself
    /// (binary region alpha + anti-aliased edges).
    #[test]
    fn float_premult_roundtrip_at_half_alpha_is_exact() {
        let (w, h) = (80, 50);
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                pixels.push([
                    ((x * 3 + y) % 256) as f32 / 255.0,
                    ((x + y * 7) % 256) as f32 / 255.0,
                    ((x * 11 + y * 5) % 256) as f32 / 255.0,
                    0.5,
                ]);
            }
        }
        let img = Image::new(w, h, pixels);
        let params = defaults();
        let expected = effect::render(settings_of(&params), &img);
        // Feed premultiplied data (colour halved), expect premult back.
        let premult = Image::new(
            w,
            h,
            img.pixels
                .iter()
                .map(|p| [p[0] * 0.5, p[1] * 0.5, p[2] * 0.5, 0.5])
                .collect(),
        );
        let got_premult = ffi_float(&premult, &params, 0);
        for (got, want) in got_premult.iter().zip(&expected.pixels) {
            assert_eq!(
                got,
                &[
                    want[0] * want[3],
                    want[1] * want[3],
                    want[2] * want[3],
                    want[3]
                ],
                "premultiplied FFI output must equal premult(core output) bit-for-bit"
            );
        }
    }

    #[test]
    fn parameter_defaults_and_errors() {
        assert_eq!(onmk_abi_version(), 1);
        assert_eq!(onmk_vector_warp_param_count(), PARAM_COUNT);
        // The slot defaults derive from `Settings::default()`; pin
        // the non-obvious ones (Wiggle Points defaults to Smooth = 2
        // while Zig Zag Points defaults to Corner = 1; Repeater
        // Composite defaults to Above = 2).
        let d = defaults();
        assert_eq!(d[0], 8.0, "Posterize Levels");
        assert_eq!(d[5], 1.0, "Path Type = Smooth");
        assert_eq!(d[31], 2.0, "Repeater Composite = Above");
        assert_eq!(d[38], 2.0, "Wiggle Points = Smooth");
        assert_eq!(d[45], 1.0, "Zig Zag Points = Corner");
        assert_eq!(d[52], 1.0, "Size Scaling = Scale to Layer Size");
        assert_eq!(d[62], 100.0, "Centroid Scale");
        // The conversion of the defaults is exactly the core default.
        assert_eq!(settings_from_slots(&d), Settings::default());
        let (w, h) = (16, 16);
        let img = synthetic_opaque(w, h);
        // Null params -> all defaults; must equal the default float run.
        let stride = w * 16;
        let mut input = vec![0u8; stride * h];
        for (i, px) in img.pixels.iter().enumerate() {
            for (c, v) in px.iter().enumerate() {
                input[i * 16 + c * 4..i * 16 + c * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        let run = |params: *const f64, len: usize| -> Vec<u8> {
            let mut out = vec![0u8; stride * h];
            let code = unsafe {
                onmk_vector_warp_process(
                    input.as_ptr(),
                    stride as i32,
                    out.as_mut_ptr(),
                    stride as i32,
                    w as i32,
                    h as i32,
                    ONMK_FORMAT_RGBA32F_PREMULT,
                    params,
                    len,
                )
            };
            assert_eq!(code, ONMK_OK);
            out
        };
        let out_null = run(std::ptr::null(), 0);
        let out_full = run(d.as_ptr(), PARAM_COUNT);
        assert_eq!(out_null, out_full);
        // A short array fills only the leading slots; the rest default.
        // Here the leading slot carries Posterize Levels = 2: the
        // output must equal the full-length array with the same
        // leading value, and differ from the defaults run.
        let lead = case(&[(0, 2.0)]);
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "2 levels differ from 8 levels");
        // Extra values are ignored.
        let mut extra = d.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_vector_warp_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
        };
        assert_eq!(
            base(std::ptr::null(), out.as_mut_ptr(), 16, 16, 1, stride as i32),
            ONMK_ERR_NULL_POINTER
        );
        assert_eq!(
            base(input.as_ptr(), out.as_mut_ptr(), 0, 16, 1, stride as i32),
            ONMK_ERR_BAD_DIMENSIONS
        );
        assert_eq!(
            base(input.as_ptr(), out.as_mut_ptr(), 16, 16, 7, stride as i32),
            ONMK_ERR_BAD_FORMAT
        );
        assert_eq!(
            base(input.as_ptr(), out.as_mut_ptr(), 16, 16, 1, 8),
            ONMK_ERR_BAD_STRIDE
        );
    }
}
