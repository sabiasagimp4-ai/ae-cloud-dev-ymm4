//! StepPrint for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`stepprint_plugin`) and
//! the native preview (`stepprint_preview`) compile. The first
//! consumer is the YMM4 video-effect plug-in in
//! `tracks/37_stepprint/ymm4/`; the ABI is documented in this crate's
//! `README.md`. The shape mirrors `spectral_ffi` (Track 16), with one
//! deliberate addition (see below).
//!
//! StepPrint is a temporal effect: an output frame composites a
//! window of past frames (the held base frame and up to
//! `Shutter Frames - 1` older ones). The core is the pure function
//! `effect::render_window(settings, frames, frame, workers)`, so the
//! ABI stays stateless — it just needs more than one input frame.
//! This crate therefore exports, beside the standard single-frame
//! `onmk_stepprint_process`, the extension entry point
//! `onmk_stepprint_process_window`, which takes the already-selected
//! window frames (the selection — step grid, base frame, shutter
//! count — is the caller's job, exactly as the AE plug-in's
//! PreRender computes it with `effect::window_frames`). Neither
//! entry point keeps any state: same inputs, same output, safe to
//! call from any thread, including concurrently.
//!
//! The single-frame `process` reproduces the AE plug-in's legacy
//! Render path: when the timeline frame in the appended frame slot
//! is itself a held (base) frame, the input composites as a
//! single-frame window; at any other frame the input passes through
//! unchanged (the original's seek-miss behaviour).
//!
//! A panic never crosses the boundary: both process entry points
//! catch unwinds and report `ONMK_ERR_PANIC`.

// `effect.rs` also carries helpers the FFI does not call on every
// path (`window_frames`, `grid_start`, `hash01` are used by the
// tests and by hosts' window selection, not by the process entries),
// so parts of it are dead code in this crate.
#[allow(dead_code)]
#[path = "../../stepprint_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::borrow::Cow;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use ae_plugin_kit::image::Image;
use effect::Settings;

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
/// A required pointer (image in/out, or the strides array for a
/// non-null window pointer array) was null, or the window entry
/// point was called without its base frame.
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

/// Number of `f64` slots in the flat parameter array: the 15 AE
/// parameters in AE plug-in order, plus one appended slot carrying
/// the timeline frame number (the glitchchroma precedent — the core
/// needs the frame for the held frame's shake hash and, in the
/// single-frame entry, for the base-frame test). No colours or
/// points, so nothing expands: 15 AE parameters, 16 f64 slots.
pub const PARAM_COUNT: usize = 16;

/// Index of the appended timeline-frame slot.
pub const FRAME_SLOT: usize = 15;

/// Past frames the window entry point can take (ages 1..=23): the
/// window is at most `MAX_SHUTTER_FRAMES` (24) frames including the
/// base frame.
pub const MAX_PAST_FRAMES: usize = 23;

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

/// Number of `f64` parameter slots the process entry points
/// understand. Hosts pass their values in the AE plug-in's parameter
/// order plus the appended frame slot, and may pass fewer (the rest
/// take the plug-in defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_stepprint_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_stepprint_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` through the same expressions the AE plug-in
/// registers (percent sliders as `fraction * 100` in f32, widened),
/// so the two can never drift apart. The frame slot defaults to 0.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.hold_frames as f64,
        d.shutter_frames as f64,
        effect::Method::DEFAULT as i32 as f64,
        effect::BlendMode::DEFAULT as i32 as f64,
        effect::StackOrder::DEFAULT as i32 as f64,
        (d.decay * 100.0) as f64,
        d.phase_offset as f64,
        (d.jitter * 100.0) as f64,
        d.seed as f64,
        (d.threshold * 100.0) as f64,
        effect::ThresholdTarget::DEFAULT as i32 as f64,
        (d.threshold_softness * 100.0) as f64,
        d.shake_position as f64,
        d.shake_rotation as f64,
        (d.shake_zoom * 100.0) as f64,
        0.0, // timeline frame
    ]
}

/// Build the core settings and the timeline frame from the flat
/// parameter array. Missing entries (short array or null pointer)
/// fall back to the AE plug-in defaults. The conversions mirror the
/// plug-in's `settings()` one for one: integer sliders truncate
/// toward zero and clamp to their valid ranges, percent sliders
/// divide by 100 in f64 and narrow to f32, popups go through the
/// core's own `from_popup`, shake values narrow unclamped. Unlike
/// the AE boundary there is no downsample factor here, and none of
/// StepPrint's parameters are resolution-scaled anyway.
fn settings_from(params: *const f64, params_len: usize) -> (Settings, i64) {
    let mut v = default_slots();
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to `params_len`
        // readable f64 values; we read at most PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    let s = Settings {
        hold_frames: (v[0] as i32).clamp(effect::MIN_HOLD_FRAMES, effect::MAX_HOLD_FRAMES),
        shutter_frames: (v[1] as i32).clamp(effect::MIN_SHUTTER_FRAMES, effect::MAX_SHUTTER_FRAMES),
        method: effect::Method::from_popup(v[2] as i32),
        blend_mode: effect::BlendMode::from_popup(v[3] as i32),
        stack_order: effect::StackOrder::from_popup(v[4] as i32),
        decay: (v[5] / 100.0) as f32,
        phase_offset: (v[6] as i32).clamp(effect::MIN_PHASE_OFFSET, effect::MAX_PHASE_OFFSET),
        jitter: (v[7] / 100.0) as f32,
        seed: (v[8] as i32).clamp(effect::MIN_SEED, effect::MAX_SEED),
        threshold: (v[9] / 100.0) as f32,
        threshold_target: effect::ThresholdTarget::from_popup(v[10] as i32),
        threshold_softness: (v[11] / 100.0) as f32,
        shake_position: v[12] as f32,
        shake_rotation: v[13] as f32,
        shake_zoom: (v[14] / 100.0) as f32,
    };
    (s, v[FRAME_SLOT] as i64)
}

/// Worker count for a frame, the plug-in's own rule.
fn workers_for(img: &Image) -> usize {
    ae_plugin_kit::parallel::workers_for(
        img.width * img.height,
        ae_plugin_kit::parallel::DEFAULT_MIN_ELEMENTS,
        ae_plugin_kit::parallel::DEFAULT_MAX_WORKERS,
    )
}

/// Decode one frame buffer (either format) into a straight image.
/// The caller has already validated dimensions, format and stride.
fn decode_frame(
    ptr: *const u8,
    stride: usize,
    w: usize,
    h: usize,
    format: i32,
    bytes_per_pixel: usize,
) -> Image {
    let row_bytes = w * bytes_per_pixel;
    let len = stride * (h - 1) + row_bytes;
    // SAFETY: lengths and strides validated by the caller; the caller
    // of the FFI guarantees the buffer is at least this large.
    let data = unsafe { slice::from_raw_parts(ptr, len) };
    match format {
        ONMK_FORMAT_BGRA8_PREMULT => decode_bgra8(data, stride, w, h),
        _ => {
            // SAFETY: 4-byte alignment contract for the float format,
            // as in `onmk_stepprint_process`; length in f32 units is
            // len / 4, exact because strides are multiples of 4.
            let floats = unsafe { slice::from_raw_parts(ptr.cast::<f32>(), len / 4) };
            decode_rgba32f(floats, stride / 4, w, h)
        }
    }
}

/// Encode a straight image into an output frame buffer (either
/// format). The caller has already validated dimensions and stride.
fn encode_frame(img: &Image, ptr: *mut u8, stride: usize, format: i32, bytes_per_pixel: usize) {
    let (w, h) = (img.width, img.height);
    let row_bytes = w * bytes_per_pixel;
    let len = stride * (h - 1) + row_bytes;
    // SAFETY: same guarantee as the input buffers.
    let out = unsafe { slice::from_raw_parts_mut(ptr, len) };
    match format {
        ONMK_FORMAT_BGRA8_PREMULT => encode_bgra8(img, out, stride),
        _ => {
            // SAFETY: same alignment contract as the input side.
            let floats = unsafe { slice::from_raw_parts_mut(ptr.cast::<f32>(), len / 4) };
            encode_rgba32f(img, floats, stride / 4);
        }
    }
}

/// Shared validation for both process entry points. Returns the
/// bytes-per-pixel for the format, or the error status to report.
fn validate_dims_format(width: i32, height: i32, format: i32) -> Result<usize, i32> {
    if !(1..=MAX_DIMENSION).contains(&width) || !(1..=MAX_DIMENSION).contains(&height) {
        return Err(ONMK_ERR_BAD_DIMENSIONS);
    }
    match format {
        ONMK_FORMAT_BGRA8_PREMULT => Ok(4),
        ONMK_FORMAT_RGBA32F_PREMULT => Ok(16),
        _ => Err(ONMK_ERR_BAD_FORMAT),
    }
}

/// A stride is valid when it covers a full row and, for the float
/// format, is a multiple of 4 bytes.
fn valid_stride(s: i32, row_bytes: usize, bytes_per_pixel: usize) -> Option<usize> {
    let s = usize::try_from(s).ok()?;
    if s < row_bytes || (bytes_per_pixel == 16 && s % 4 != 0) {
        None
    } else {
        Some(s)
    }
}

/// Run StepPrint on one frame: the AE plug-in's legacy Render path.
/// See this crate's `README.md` for the full ABI contract.
///
/// The frame number arrives in the appended parameter slot
/// (index 15). If that frame is a held (base) frame under the
/// current settings, the input is composited as a single-frame
/// window; otherwise the input bytes are copied to the output
/// unchanged.
///
/// # C signature
/// ```c
/// int32_t onmk_stepprint_process(
///     const uint8_t* in_ptr, int32_t in_stride,
///     uint8_t* out_ptr, int32_t out_stride,
///     int32_t width, int32_t height, int32_t format,
///     const double* params, size_t params_len);
/// ```
/// Strides are in bytes and may exceed the tight row size (padding is
/// skipped). `in_ptr` and `out_ptr` may be the same buffer (in-place).
/// `params` may be null, in which case every parameter takes its
/// default (frame 0 — a base frame, so the defaults composite the
/// single frame, which at default settings is the identity).
///
/// # Safety
/// The caller must guarantee: `in_ptr`/`out_ptr` point to buffers of
/// at least `stride * (height - 1) + width * bytes_per_pixel` bytes
/// with the given strides, valid for reads/writes respectively for
/// the duration of the call; `params`, when non-null, points to
/// `params_len` readable `f64` values. The function is re-entrant
/// and thread-safe.
#[no_mangle]
pub unsafe extern "C" fn onmk_stepprint_process(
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
        // SAFETY: forwarded to process_inner under the caller's
        // guarantees documented above; all validation happens before
        // any dereference beyond those guarantees.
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

/// Validating body of [`onmk_stepprint_process`].
///
/// # Safety
/// Same contract as [`onmk_stepprint_process`].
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
    let bytes_per_pixel = match validate_dims_format(width, height, format) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let (w, h) = (width as usize, height as usize);
    let row_bytes = w * bytes_per_pixel;
    let (in_stride, out_stride) = match (
        valid_stride(in_stride, row_bytes, bytes_per_pixel),
        valid_stride(out_stride, row_bytes, bytes_per_pixel),
    ) {
        (Some(i), Some(o)) => (i, o),
        _ => return ONMK_ERR_BAD_STRIDE,
    };
    let (settings, frame) = settings_from(params, params_len);
    if effect::base_frame(&settings, frame) != frame {
        // Legacy-path passthrough: the current frame is not the
        // held frame, so AE's legacy Render returns the input
        // untouched. Copy the raw rows (padding is not copied).
        // SAFETY: lengths and strides validated above; the caller
        // guarantees the buffers cover `stride * (h - 1) +
        // row_bytes` bytes. ptr::copy is memmove, so the buffers
        // may alias (in-place with differing strides included).
        for y in 0..h {
            unsafe {
                std::ptr::copy(
                    in_ptr.add(y * in_stride),
                    out_ptr.add(y * out_stride),
                    row_bytes,
                );
            }
        }
        return ONMK_OK;
    }
    if format == ONMK_FORMAT_BGRA8_PREMULT {
        if in_ptr == out_ptr && in_stride == out_stride {
            // SAFETY: the one buffer covers the frame.
            let data =
                unsafe { slice::from_raw_parts_mut(out_ptr, out_stride * (h - 1) + row_bytes) };
            effect::render_in_place_bgra8(&settings, frame, (data, out_stride), w, h);
            return ONMK_OK;
        }
        let past = [None; 0];
        // SAFETY: strides validated above, buffers guaranteed by the caller.
        unsafe {
            render_bytes(
                &settings,
                (in_ptr, in_stride),
                &past,
                frame,
                (out_ptr, out_stride),
                w,
                h,
            )
        };
        return ONMK_OK;
    }
    let decoded = decode_frame(in_ptr, in_stride, w, h, format, bytes_per_pixel);
    let workers = workers_for(&decoded);
    let rendered = effect::render_window(&settings, &[Some(&decoded)], frame, workers)
        .unwrap_or_else(|| decoded.clone());
    encode_frame(&rendered, out_ptr, out_stride, format, bytes_per_pixel);
    ONMK_OK
}

/// Run StepPrint on a whole shutter window (the ABI extension).
/// See this crate's `README.md` for the full contract.
///
/// `base_ptr` is the window's youngest frame (age 0 — the held base
/// frame, as selected by the caller's window computation, e.g.
/// `effect::window_frames`); `past_ptrs`/`past_strides` are parallel
/// arrays of [`MAX_PAST_FRAMES`] entries for ages 1..=23, a null
/// pointer marking a frame the host could not provide (skipped,
/// exactly like a failed AE time checkout). `past_ptrs` itself may
/// be null (no past frames at all). Entries at ages beyond the
/// current Shutter Frames setting are ignored. All frames share the
/// given width/height/format. The output has the base frame's size.
///
/// # C signature
/// ```c
/// int32_t onmk_stepprint_process_window(
///     const uint8_t* base_ptr, int32_t base_stride,
///     const uint8_t* const* past_ptrs, const int32_t* past_strides,
///     uint8_t* out_ptr, int32_t out_stride,
///     int32_t width, int32_t height, int32_t format,
///     const double* params, size_t params_len);
/// ```
///
/// # Safety
/// Same buffer guarantees as [`onmk_stepprint_process`], applied to
/// the base frame, every non-null past frame, and the output.
/// `past_ptrs`, when non-null, points to [`MAX_PAST_FRAMES`]
/// readable pointers and `past_strides` to [`MAX_PAST_FRAMES`]
/// readable `int32_t` values. The output may alias the base frame's
/// buffer (all inputs are fully decoded before anything is written).
/// The function is re-entrant and thread-safe.
#[no_mangle]
pub unsafe extern "C" fn onmk_stepprint_process_window(
    base_ptr: *const u8,
    base_stride: i32,
    past_ptrs: *const *const u8,
    past_strides: *const i32,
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
        // SAFETY: forwarded to process_window_inner under the
        // caller's guarantees documented above; all validation
        // happens before any dereference beyond those guarantees.
        unsafe {
            process_window_inner(
                base_ptr,
                base_stride,
                past_ptrs,
                past_strides,
                out_ptr,
                out_stride,
                width,
                height,
                format,
                params,
                params_len,
            )
        }
    });
    match catch_unwind(run) {
        Ok(code) => code,
        Err(_) => ONMK_ERR_PANIC,
    }
}

/// The BGRA8 frames of a window, straight into the output frame. Frames
/// that share memory with the output are read from a copy.
///
/// # Safety
/// Every pointer covers `h` rows of `w` pixels at its stride (which is at
/// least a row long), readable or, for `out`, writable.
unsafe fn render_bytes(
    settings: &Settings,
    base: (*const u8, usize),
    past: &[Option<(*const u8, usize)>],
    frame: i64,
    (out, out_stride): (*mut u8, usize),
    w: usize,
    h: usize,
) {
    let len = |stride: usize| stride * (h - 1) + w * 4;
    let end = out as usize + len(out_stride);
    let frames: Vec<Option<(Cow<[u8]>, usize)>> = std::iter::once(&Some(base))
        .chain(past)
        .map(|f| {
            let (ptr, stride) = (*f)?;
            // SAFETY: the caller's promise; a frame that the output overlaps
            // is not read after this copy.
            let data = unsafe { slice::from_raw_parts(ptr, len(stride)) };
            let shared = (ptr as usize) < end && (out as usize) < ptr as usize + data.len();
            let data = if shared {
                Cow::Owned(data.to_vec())
            } else {
                Cow::Borrowed(data)
            };
            Some((data, stride))
        })
        .collect();
    let refs: Vec<_> = frames
        .iter()
        .map(|f| f.as_ref().map(|(data, stride)| (&data[..], *stride)))
        .collect();
    // SAFETY: the caller's promise; no frame in `refs` overlaps it.
    let out = unsafe { slice::from_raw_parts_mut(out, len(out_stride)) };
    effect::render_window_bgra8(settings, &refs, frame, (out, out_stride), w, h);
}

/// Validating body of [`onmk_stepprint_process_window`].
///
/// # Safety
/// Same contract as [`onmk_stepprint_process_window`].
#[allow(clippy::too_many_arguments)]
unsafe fn process_window_inner(
    base_ptr: *const u8,
    base_stride: i32,
    past_ptrs: *const *const u8,
    past_strides: *const i32,
    out_ptr: *mut u8,
    out_stride: i32,
    width: i32,
    height: i32,
    format: i32,
    params: *const f64,
    params_len: usize,
) -> i32 {
    if base_ptr.is_null() || out_ptr.is_null() {
        return ONMK_ERR_NULL_POINTER;
    }
    if !past_ptrs.is_null() && past_strides.is_null() {
        return ONMK_ERR_NULL_POINTER;
    }
    let bytes_per_pixel = match validate_dims_format(width, height, format) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let (w, h) = (width as usize, height as usize);
    let row_bytes = w * bytes_per_pixel;
    let (base_stride, out_stride) = match (
        valid_stride(base_stride, row_bytes, bytes_per_pixel),
        valid_stride(out_stride, row_bytes, bytes_per_pixel),
    ) {
        (Some(i), Some(o)) => (i, o),
        _ => return ONMK_ERR_BAD_STRIDE,
    };
    let (settings, frame) = settings_from(params, params_len);
    // The window the caller selected has at most Shutter entries
    // (the AE glue passes exactly `window_frames(..).len()`); ages
    // beyond that are ignored, as are entries past the array.
    let window_len = (settings
        .shutter_frames
        .clamp(effect::MIN_SHUTTER_FRAMES, effect::MAX_SHUTTER_FRAMES)
        as usize)
        .min(MAX_PAST_FRAMES + 1);
    // Collect the past frames' pointers/strides for ages
    // 1..window_len, validating the stride of every provided frame.
    let mut past: Vec<Option<(*const u8, usize)>> = Vec::with_capacity(window_len - 1);
    for age in 1..window_len {
        let entry = if past_ptrs.is_null() {
            None
        } else {
            // SAFETY: the caller guarantees MAX_PAST_FRAMES readable
            // entries in both arrays; age - 1 < MAX_PAST_FRAMES here
            // because window_len <= MAX_PAST_FRAMES + 1.
            let ptr = unsafe { *past_ptrs.add(age - 1) };
            if ptr.is_null() {
                None
            } else {
                let stride = unsafe { *past_strides.add(age - 1) };
                match valid_stride(stride, row_bytes, bytes_per_pixel) {
                    Some(s) => Some((ptr, s)),
                    None => return ONMK_ERR_BAD_STRIDE,
                }
            }
        };
        past.push(entry);
    }
    if format == ONMK_FORMAT_BGRA8_PREMULT {
        // SAFETY: strides validated above, buffers guaranteed by the caller.
        unsafe {
            render_bytes(
                &settings,
                (base_ptr, base_stride),
                &past,
                frame,
                (out_ptr, out_stride),
                w,
                h,
            )
        };
        return ONMK_OK;
    }
    // Decode everything before writing anything (the output may
    // alias the base frame's buffer).
    let base = decode_frame(base_ptr, base_stride, w, h, format, bytes_per_pixel);
    let mut frames: Vec<Option<Image>> = Vec::with_capacity(window_len);
    frames.push(Some(base));
    for entry in &past {
        frames.push(
            entry.map(|(ptr, stride)| decode_frame(ptr, stride, w, h, format, bytes_per_pixel)),
        );
    }
    let refs: Vec<Option<&Image>> = frames.iter().map(|f| f.as_ref()).collect();
    let workers = workers_for(frames[0].as_ref().unwrap());
    // The base frame is always present and non-empty, so
    // render_window always returns Some; the fallback is the AE
    // glue's own (the current frame itself), kept defensively.
    let rendered = effect::render_window(&settings, &refs, frame, workers)
        .unwrap_or_else(|| frames[0].as_ref().unwrap().clone());
    encode_frame(&rendered, out_ptr, out_stride, format, bytes_per_pixel);
    ONMK_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::host_pixels::to_u8;
    use std::path::PathBuf;

    /// The default parameter array (AE order + frame slot), written
    /// out by hand so a drift in `default_slots()` is caught.
    const DEFAULTS: [f64; PARAM_COUNT] = [
        3.0, 3.0, // Hold Frames, Shutter Frames
        1.0, 2.0, 1.0, // Method=Average, Blend Mode=Add, Stack Order=Past on Top
        0.0, 0.0, 0.0, 0.0, // Decay %, Phase Offset, Jitter %, Seed
        0.0, 1.0, 10.0, // Threshold %, Threshold Target=Bright, Softness %
        0.0, 0.0, 0.0, // Shake Position, Shake Rotation, Shake Zoom %
        0.0, // Frame
    ];

    /// Build core settings from a full slot array, the way the test
    /// cases mean them (independent of `settings_from`'s default-fill
    /// and clamping, which the cases do not exercise).
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> (Settings, i64) {
        (
            Settings {
                hold_frames: slots[0] as i32,
                shutter_frames: slots[1] as i32,
                method: effect::Method::from_popup(slots[2] as i32),
                blend_mode: effect::BlendMode::from_popup(slots[3] as i32),
                stack_order: effect::StackOrder::from_popup(slots[4] as i32),
                decay: (slots[5] / 100.0) as f32,
                phase_offset: slots[6] as i32,
                jitter: (slots[7] / 100.0) as f32,
                seed: slots[8] as i32,
                threshold: (slots[9] / 100.0) as f32,
                threshold_target: effect::ThresholdTarget::from_popup(slots[10] as i32),
                threshold_softness: (slots[11] / 100.0) as f32,
                shake_position: slots[12] as f32,
                shake_rotation: slots[13] as f32,
                shake_zoom: (slots[14] / 100.0) as f32,
            },
            slots[FRAME_SLOT] as i64,
        )
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// Write an image's pixels as premultiplied float bytes (the
    /// test images are opaque or pre-multiplied by the caller, so
    /// the stored values are the pixel values verbatim).
    fn float_bytes(img: &Image, stride: usize) -> Vec<u8> {
        let mut buf = vec![0u8; stride * img.height];
        for (i, px) in img.pixels.iter().enumerate() {
            let off = (i / img.width) * stride + (i % img.width) * 16;
            for (c, v) in px.iter().enumerate() {
                buf[off + c * 4..off + c * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        buf
    }

    fn read_float_pixels(buf: &[u8], w: usize, h: usize, stride: usize) -> Vec<[f32; 4]> {
        let mut pixels = Vec::with_capacity(w * h);
        for i in 0..w * h {
            let off = (i / w) * stride + (i % w) * 16;
            pixels.push(std::array::from_fn(|c| {
                f32::from_ne_bytes(buf[off + c * 4..off + c * 4 + 4].try_into().unwrap())
            }));
        }
        pixels
    }

    /// Run the single-frame FFI float path and return the raw
    /// (premultiplied) output pixels.
    fn ffi_float(img: &Image, params: &[f64], pad: usize) -> Vec<[f32; 4]> {
        let (w, h) = (img.width, img.height);
        let stride = w * 16 + pad;
        let input = float_bytes(img, stride);
        let mut output = vec![0u8; stride * h];
        let code = unsafe {
            onmk_stepprint_process(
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
        read_float_pixels(&output, w, h, stride)
    }

    /// Run the window FFI float path. `past[i]` is the frame of age
    /// i+1 (None = unavailable). All frames share the base's size
    /// and are opaque; the returned pixels are the raw
    /// premultiplied output (compare via `premult_pixels`). Past
    /// frames get a different padding than the base to exercise
    /// per-frame strides.
    fn ffi_float_window(
        base: &Image,
        past: &[Option<&Image>],
        params: &[f64],
        pad: usize,
    ) -> Vec<[f32; 4]> {
        let (w, h) = (base.width, base.height);
        let stride = w * 16 + pad;
        let past_stride = stride + 16;
        let base_buf = float_bytes(base, stride);
        let past_bufs: Vec<Option<Vec<u8>>> = past
            .iter()
            .map(|f| f.map(|img| float_bytes(img, past_stride)))
            .collect();
        let mut ptrs: [*const u8; MAX_PAST_FRAMES] = [std::ptr::null(); MAX_PAST_FRAMES];
        let mut strides: [i32; MAX_PAST_FRAMES] = [0; MAX_PAST_FRAMES];
        for (i, buf) in past_bufs.iter().enumerate() {
            if let Some(b) = buf {
                ptrs[i] = b.as_ptr();
                strides[i] = past_stride as i32;
            }
        }
        let mut output = vec![0u8; stride * h];
        let code = unsafe {
            onmk_stepprint_process_window(
                base_buf.as_ptr(),
                stride as i32,
                ptrs.as_ptr(),
                strides.as_ptr(),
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
        read_float_pixels(&output, w, h, stride)
    }

    /// The parity TOML's cases as slot arrays (aexlo values: integer
    /// sliders as integers, float sliders as percents/values,
    /// popups 1-based), all at frame 0.
    fn parity_cases() -> [(&'static str, [f64; PARAM_COUNT]); 7] {
        let mut hold_shutter = DEFAULTS;
        hold_shutter[0] = 5.0;
        hold_shutter[1] = 5.0;
        hold_shutter[6] = 2.0;
        let mut avg_threshold = DEFAULTS;
        avg_threshold[9] = 40.0;
        let mut threshold_dark = DEFAULTS;
        threshold_dark[9] = 60.0;
        threshold_dark[10] = 2.0;
        threshold_dark[11] = 25.0;
        let mut stack_screen = DEFAULTS;
        stack_screen[2] = 2.0;
        stack_screen[3] = 4.0;
        let mut motion = DEFAULTS;
        motion[2] = 3.0;
        let mut shake = DEFAULTS;
        shake[12] = 8.0;
        shake[13] = 15.0;
        shake[14] = 10.0;
        shake[8] = 3.0;
        [
            ("default", DEFAULTS),
            ("hold_shutter_time0", hold_shutter),
            ("average_threshold", avg_threshold),
            ("threshold_dark", threshold_dark),
            ("stack_screen_single", stack_screen),
            ("motion_single", motion),
            ("shake_time0", shake),
        ]
    }

    /// At time 0 the shutter window is the single frame 0 (the
    /// aexlo coverage limit documented in the parity TOML), and the
    /// single-frame FFI process must reproduce the core bit-for-bit
    /// on the parity fixtures, through tight and padded strides.
    #[test]
    fn ffi_matches_core_on_parity_fixtures_at_time_zero() {
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            for (case, params) in parity_cases() {
                let (s, frame) = settings_of(&params);
                assert_eq!(frame, 0);
                let expected = effect::render_window(&s, &[Some(&img)], 0, 4).unwrap();
                for pad in [0usize, 64] {
                    let got = ffi_float(&img, &params, pad);
                    assert_eq!(
                        got,
                        premult_pixels(&expected),
                        "{name} case {case} pad {pad}"
                    );
                }
            }
        }
    }

    /// A synthetic sequence: frame g is a gradient plus a white
    /// block that moves with g (the core test's fixture, with a
    /// per-frame blue tint so frames differ everywhere).
    fn sequence_frame(g: i64) -> Image {
        let (w, h) = (24, 16);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let mut p = [
                    x as f32 / w as f32,
                    y as f32 / h as f32,
                    0.3 + 0.05 * (g % 5) as f32,
                    1.0,
                ];
                let bx = (g * 2) as usize % w;
                if (bx..bx + 4).contains(&x) && (4..8).contains(&y) {
                    p = [1.0, 1.0, 1.0, 1.0];
                }
                px.push(p);
            }
        }
        Image::new(w, h, px)
    }

    fn sequence() -> Vec<Image> {
        (0..16).map(sequence_frame).collect()
    }

    /// One window case, selected exactly the way the AE glue
    /// selects it (core `window_frames`), with an availability mask
    /// over the window positions (position 0 is the base frame and
    /// is always provided — the window entry point requires it).
    fn window_case(params: &[f64; PARAM_COUNT], f: i64, available: &[bool]) -> Vec<[f32; 4]> {
        let seq = sequence();
        let (s, frame) = settings_of(params);
        assert_eq!(frame, f, "the case's frame slot must carry f");
        let window = effect::window_frames(&s, f);
        assert!(!window.is_empty(), "frame {f} must have a window");
        assert_eq!(available.len(), window.len());
        assert!(available[0], "the base frame is always provided");
        let refs: Vec<Option<&Image>> = window
            .iter()
            .enumerate()
            .map(|(age, g)| {
                if available[age] {
                    Some(&seq[*g as usize])
                } else {
                    None
                }
            })
            .collect();
        let expected = effect::render_window(&s, &refs, f, 1).unwrap();
        let past: Vec<Option<&Image>> = refs[1..].to_vec();
        let got = ffi_float_window(&seq[window[0] as usize], &past, params, 0);
        assert_eq!(got, premult_pixels(&expected), "window at frame {f}");
        got
    }

    fn slots_with(edits: &[(usize, f64)], frame: f64) -> [f64; PARAM_COUNT] {
        let mut slots = DEFAULTS;
        for (i, v) in edits {
            slots[*i] = *v;
        }
        slots[FRAME_SLOT] = frame;
        slots
    }

    #[test]
    fn window_full_and_partial() {
        // Defaults (Average, Hold 3, Shutter 3): frame 7 holds
        // base 6, window [6, 5, 4].
        let p = slots_with(&[], 7.0);
        window_case(&p, 7, &[true, true, true]);
        // The middle frame missing: skipped, ages keep their
        // weights (the failed-checkout case in AE).
        window_case(&p, 7, &[true, false, true]);
        // Only the base frame (everything else missed).
        window_case(&p, 7, &[true, false, false]);
        // Frame 1: the window is [0] alone (negatives dropped).
        let p = slots_with(&[], 1.0);
        window_case(&p, 1, &[true]);
    }

    #[test]
    fn window_shutter_one_and_methods() {
        // Shutter 1: the base frame alone, however many are offered.
        let p = slots_with(&[(1, 1.0)], 7.0);
        window_case(&p, 7, &[true]);
        // Stack with Screen, Past on Top and Base on Top.
        let p = slots_with(&[(2, 2.0), (3, 4.0)], 7.0);
        window_case(&p, 7, &[true, true, true]);
        let p = slots_with(&[(2, 2.0), (3, 4.0), (4, 2.0)], 7.0);
        window_case(&p, 7, &[true, true, true]);
        // Stack with a non-commutative mode (Multiply) and Base on
        // Top, so the merge order actually matters.
        let p = slots_with(&[(2, 2.0), (3, 5.0), (4, 2.0)], 8.0);
        window_case(&p, 8, &[true, true, true]);
        // Motion (absolute difference) over the full window.
        let p = slots_with(&[(2, 3.0)], 7.0);
        window_case(&p, 7, &[true, true, true]);
    }

    #[test]
    fn window_decay_threshold_and_grid() {
        // Decay 50% with Shutter 5 at frame 8: window [6..2].
        let p = slots_with(&[(5, 50.0), (1, 5.0)], 8.0);
        window_case(&p, 8, &[true, true, true, true, true]);
        // Decay so steep the oldest layers fall under the weight
        // cutoff inside the core.
        let p = slots_with(&[(5, 99.0), (1, 5.0)], 8.0);
        window_case(&p, 8, &[true, true, true, true, true]);
        // Threshold mask over a multi-frame window.
        let p = slots_with(&[(9, 40.0)], 7.0);
        window_case(&p, 7, &[true, true, true]);
        // Phase-shifted grid (Hold 5, Phase 2): frame 4 holds
        // base 3, window [3, 2, 1, 0]; frame 2 holds base 0.
        let p = slots_with(&[(0, 5.0), (1, 5.0), (6, 2.0)], 4.0);
        window_case(&p, 4, &[true, true, true, true]);
        let p = slots_with(&[(0, 5.0), (1, 5.0), (6, 2.0)], 2.0);
        window_case(&p, 2, &[true]);
        // Jittered grid (Hold 5, Jitter 100%, Seed 42): the window
        // comes from the core's own grid computation, as in the
        // AE glue.
        let p = slots_with(&[(0, 5.0), (1, 4.0), (7, 100.0), (8, 42.0)], 13.0);
        let (s, _) = settings_of(&p);
        let n = effect::window_frames(&s, 13).len();
        window_case(&p, 13, &vec![true; n]);
    }

    #[test]
    fn window_shake_depends_on_the_frame_slot() {
        // Shake reads the held frame from the timeline frame, so
        // the same window content at a different grid cell must
        // match the core's render at that frame (and differ
        // between cells).
        let edits = &[(12, 8.0), (13, 15.0), (14, 10.0), (8, 3.0)];
        let p6 = slots_with(edits, 6.0);
        let out6 = window_case(&p6, 6, &[true, true, true]);
        let p9 = slots_with(edits, 9.0);
        let out9 = window_case(&p9, 9, &[true, true, true]);
        assert_ne!(out6, out9, "different held frames shake differently");
    }

    /// The FFI float path returns premultiplied pixels; the core
    /// returns straight ones. The premultiplication of the core's
    /// output (the same multiply `encode_rgba32f` performs) is the
    /// exact comparison target — at alpha 1 it is the identity.
    /// (Shake makes output alpha drop below 1 at the frame edges
    /// even for opaque input, so this matters.)
    fn premult_pixels(img: &Image) -> Vec<[f32; 4]> {
        img.pixels
            .iter()
            .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
            .collect()
    }

    #[test]
    fn window_ignores_past_frames_beyond_shutter() {
        // Defaults have Shutter 3: offering ages 3..=5 as well must
        // not change anything (the AE glue never passes them).
        let seq = sequence();
        let p = slots_with(&[], 7.0);
        let (s, _) = settings_of(&p);
        let window = effect::window_frames(&s, 7);
        assert_eq!(window, vec![6, 5, 4]);
        let refs: Vec<Option<&Image>> = window.iter().map(|g| Some(&seq[*g as usize])).collect();
        let expected = effect::render_window(&s, &refs, 7, 1).unwrap();
        let past: Vec<Option<&Image>> = [5i64, 4, 3, 2, 1]
            .iter()
            .map(|g| Some(&seq[*g as usize]))
            .collect();
        let got = ffi_float_window(&seq[6], &past, &p, 0);
        assert_eq!(got, premult_pixels(&expected));
    }

    #[test]
    fn window_bgra8_matches_core_on_opaque_input() {
        let seq = sequence();
        let p = slots_with(&[], 7.0);
        let (s, _) = settings_of(&p);
        let window = effect::window_frames(&s, 7);
        let (w, h) = (seq[0].width, seq[0].height);
        // The byte path decodes to c/255 values, so the expected
        // render runs on the decoded images, not the raw sequence.
        let decoded: Vec<Image> = window
            .iter()
            .map(|g| {
                let img = &seq[*g as usize];
                Image::new(
                    w,
                    h,
                    img.pixels
                        .iter()
                        .map(|px| {
                            [
                                to_u8(px[0]) as f32 / 255.0,
                                to_u8(px[1]) as f32 / 255.0,
                                to_u8(px[2]) as f32 / 255.0,
                                1.0,
                            ]
                        })
                        .collect(),
                )
            })
            .collect();
        let refs: Vec<Option<&Image>> = decoded.iter().map(Some).collect();
        let expected = effect::render_window(&s, &refs, 7, 1).unwrap();
        let stride = w * 4;
        let to_bgra8 = |img: &Image| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(stride * h);
            for px in &img.pixels {
                bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
            }
            bytes
        };
        let base_buf = to_bgra8(&seq[window[0] as usize]);
        let past_bufs: Vec<Vec<u8>> = window[1..]
            .iter()
            .map(|g| to_bgra8(&seq[*g as usize]))
            .collect();
        let mut ptrs: [*const u8; MAX_PAST_FRAMES] = [std::ptr::null(); MAX_PAST_FRAMES];
        let mut strides: [i32; MAX_PAST_FRAMES] = [0; MAX_PAST_FRAMES];
        for (i, b) in past_bufs.iter().enumerate() {
            ptrs[i] = b.as_ptr();
            strides[i] = stride as i32;
        }
        let mut output = vec![0u8; stride * h];
        let code = unsafe {
            onmk_stepprint_process_window(
                base_buf.as_ptr(),
                stride as i32,
                ptrs.as_ptr(),
                strides.as_ptr(),
                output.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                ONMK_FORMAT_BGRA8_PREMULT,
                p.as_ptr(),
                p.len(),
            )
        };
        assert_eq!(code, ONMK_OK);
        let mut want = Vec::with_capacity(stride * h);
        for px in &expected.pixels {
            let a = px[3];
            want.extend_from_slice(&[
                to_u8(px[2] * a),
                to_u8(px[1] * a),
                to_u8(px[0] * a),
                to_u8(a),
            ]);
        }
        assert_eq!(output, want);
    }

    #[test]
    fn window_errors_and_null_past_array() {
        let seq = sequence();
        let p = DEFAULTS;
        let (w, h) = (seq[0].width, seq[0].height);
        let stride = w * 16;
        let base_buf = float_bytes(&seq[6], stride);
        let mut output = vec![0u8; stride * h];
        // Base pointer null -> NULL error.
        let code = unsafe {
            onmk_stepprint_process_window(
                std::ptr::null(),
                stride as i32,
                std::ptr::null(),
                std::ptr::null(),
                output.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                ONMK_FORMAT_RGBA32F_PREMULT,
                p.as_ptr(),
                p.len(),
            )
        };
        assert_eq!(code, ONMK_ERR_NULL_POINTER);
        // Past pointers without the strides array -> NULL error.
        let ptrs: [*const u8; MAX_PAST_FRAMES] = [std::ptr::null(); MAX_PAST_FRAMES];
        let code = unsafe {
            onmk_stepprint_process_window(
                base_buf.as_ptr(),
                stride as i32,
                ptrs.as_ptr(),
                std::ptr::null(),
                output.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                ONMK_FORMAT_RGBA32F_PREMULT,
                p.as_ptr(),
                p.len(),
            )
        };
        assert_eq!(code, ONMK_ERR_NULL_POINTER);
        // A provided past frame with a bad stride -> STRIDE error.
        let past_buf = float_bytes(&seq[5], stride);
        let mut ptrs2: [*const u8; MAX_PAST_FRAMES] = [std::ptr::null(); MAX_PAST_FRAMES];
        let mut strides2: [i32; MAX_PAST_FRAMES] = [0; MAX_PAST_FRAMES];
        ptrs2[0] = past_buf.as_ptr();
        strides2[0] = 8;
        let code = unsafe {
            onmk_stepprint_process_window(
                base_buf.as_ptr(),
                stride as i32,
                ptrs2.as_ptr(),
                strides2.as_ptr(),
                output.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                ONMK_FORMAT_RGBA32F_PREMULT,
                p.as_ptr(),
                p.len(),
            )
        };
        assert_eq!(code, ONMK_ERR_BAD_STRIDE);
        // No past array at all: the base frame alone, exactly the
        // core's single-frame window (frame 7 with defaults —
        // the window entry does not apply the legacy base test).
        let (s, _) = settings_of(&p);
        let expected = effect::render_window(&s, &[Some(&seq[6])], 7, 1).unwrap();
        let mut p7 = DEFAULTS;
        p7[FRAME_SLOT] = 7.0;
        let code = unsafe {
            onmk_stepprint_process_window(
                base_buf.as_ptr(),
                stride as i32,
                std::ptr::null(),
                std::ptr::null(),
                output.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                ONMK_FORMAT_RGBA32F_PREMULT,
                p7.as_ptr(),
                p7.len(),
            )
        };
        assert_eq!(code, ONMK_OK);
        assert_eq!(
            read_float_pixels(&output, w, h, stride),
            premult_pixels(&expected)
        );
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
            onmk_stepprint_process(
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

    /// In-place BGRA8 at the defaults (frame 0) must return the
    /// input bytes exactly: the single-frame window at default
    /// settings is the identity (the core's own unit test), and for
    /// opaque pixels every conversion on the path is lossless.
    #[test]
    fn bgra8_identity_roundtrip_is_exact() {
        let (w, h) = (64, 48);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for i in 0..w * h {
            bytes.push((i % 256) as u8); // B
            bytes.push(((i / 256) % 256) as u8); // G
            bytes.push(((i * 37) % 256) as u8); // R
            bytes.push(255); // A
        }
        let (code, out) = run_bgra8(&bytes, w, h, &DEFAULTS);
        assert_eq!(code, ONMK_OK);
        assert_eq!(out, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on
    /// opaque input (both decode to the same f32 image).
    #[test]
    fn bgra8_matches_float_path_on_opaque_input() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let (_, stack_screen) = parity_cases()[4];
        for params in [DEFAULTS, stack_screen] {
            let float_px = ffi_float(&img, &params, 0);
            let mut want = Vec::with_capacity(w * h * 4);
            for px in &float_px {
                want.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), to_u8(px[3])]);
            }
            let mut bytes = Vec::with_capacity(w * h * 4);
            for px in &img.pixels {
                bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
            }
            let (code, got) = run_bgra8(&bytes, w, h, &params);
            assert_eq!(code, ONMK_OK);
            assert_eq!(got, want);
        }
    }

    /// Premultiplied round trip at alpha 1/2 (a power of two, so
    /// the divide/multiply are exact): feeding premultiplied data
    /// must yield the premultiplication of the core's straight
    /// output, bit-for-bit. (StepPrint composites in premultiplied
    /// space and un-premultiplies at the end; at default settings
    /// the single-frame window is the identity, but the comparison
    /// is against the core output, not the input.)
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
        let (s, _) = settings_of(&DEFAULTS);
        let expected = effect::render_window(&s, &[Some(&img)], 0, 1).unwrap();
        let premult = Image::new(
            w,
            h,
            img.pixels
                .iter()
                .map(|p| [p[0] * 0.5, p[1] * 0.5, p[2] * 0.5, 0.5])
                .collect(),
        );
        let got_premult = ffi_float(&premult, &DEFAULTS, 0);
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

    /// The legacy-path passthrough: at a frame that is not a held
    /// frame, the single-frame process copies the input unchanged
    /// (byte-for-byte in BGRA8, value-for-value in float), even
    /// with shake on; at the held frame it composites.
    #[test]
    fn single_frame_process_passes_through_off_grid_frames() {
        let (_, shake) = parity_cases()[6];
        let (w, h) = (64, 48);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for i in 0..w * h {
            bytes.push((i % 256) as u8);
            bytes.push(((i / 256) % 256) as u8);
            bytes.push(((i * 37) % 256) as u8);
            bytes.push(255);
        }
        // Hold is 3 (default): frames 1 and 2 are not held frames.
        for f in [1.0, 2.0] {
            let mut p = shake;
            p[FRAME_SLOT] = f;
            let (code, out) = run_bgra8(&bytes, w, h, &p);
            assert_eq!(code, ONMK_OK);
            assert_eq!(out, bytes, "frame {f} must pass through");
        }
        // Frame 3 is held: the shake applies and the picture moves.
        let mut p = shake;
        p[FRAME_SLOT] = 3.0;
        let (code, out) = run_bgra8(&bytes, w, h, &p);
        assert_eq!(code, ONMK_OK);
        assert_ne!(out, bytes, "frame 3 must composite (shake)");
        // And its float path equals the core's single-frame window
        // at frame 3.
        let img = synthetic_opaque(w, h);
        let (s, _) = settings_of(&p);
        let expected = effect::render_window(&s, &[Some(&img)], 3, 1).unwrap();
        assert_eq!(ffi_float(&img, &p, 0), premult_pixels(&expected));
    }

    #[test]
    fn parameter_defaults_and_errors() {
        assert_eq!(onmk_abi_version(), 1);
        assert_eq!(onmk_stepprint_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), DEFAULTS, "defaults derive from Settings");
        let (s, f) = settings_from(std::ptr::null(), 0);
        assert_eq!(s, Settings::default());
        assert_eq!(f, 0);
        let (w, h) = (16, 16);
        let img = synthetic_opaque(w, h);
        let stride = w * 16;
        let input = float_bytes(&img, stride);
        let run = |params: *const f64, len: usize| -> Vec<u8> {
            let mut out = vec![0u8; stride * h];
            let code = unsafe {
                onmk_stepprint_process(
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
        let out_full = run(DEFAULTS.as_ptr(), PARAM_COUNT);
        assert_eq!(out_null, out_full);
        // A short array fills only the leading slots; the rest
        // default. (Method = Motion changes the single-frame
        // output: it differences the frame against itself.)
        let mut lead = DEFAULTS;
        lead[2] = 3.0;
        let out_short = run(lead.as_ptr(), 3);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Motion must change the output");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_stepprint_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
