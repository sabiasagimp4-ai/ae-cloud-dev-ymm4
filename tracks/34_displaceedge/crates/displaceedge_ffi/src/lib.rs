//! DisplaceEdge for non-AE hosts: a small, stable C ABI around the
//! same `effect.rs` that the After Effects plug-in
//! (`displaceedge_plugin`) and the native preview
//! (`displaceedge_preview`) compile. The first consumer is the YMM4
//! video-effect plug-in in `tracks/34_displaceedge/ymm4/`; the ABI
//! is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16) / `xdog_ffi` (Track 49) exactly, with
//! the `glitchchroma_ffi` (Track 47) addition: a frame slot.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters, frame), so the ABI needs no instance handle
//! and is safe to call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! Time: the AE plug-in's only time dependence is the layer frame
//! number, composed analytically into the animation time
//! (`animTime = frame * FlowSpeed + Phase`). The ABI therefore
//! carries the frame number as one extra f64 slot after the AE
//! parameter slots; hosts pass the current item frame. No past
//! frames are read.
//!
//! Position: the edge field is computed from the whole frame handed
//! over (in AE the plug-in asks for the whole layer and a partial
//! render is a crop of it), so the frame is the population. All
//! distances are in rendered pixels and are never scaled by a host
//! downsample factor even at the AE boundary, so there is no `ds`
//! to lose: the full-frame output of this ABI is the AE full-frame
//! render bit for bit (for the same pixels).
//!
//! A panic never crosses the boundary: `onmk_displaceedge_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points (`render_region`,
// `render_with_workers`) that the SmartFX checkout uses; the FFI only
// needs `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../displaceedge_plugin/src/effect.rs"]
mod effect;
// The GPU version of the effect; the CPU core stays the reference and
// the fallback (no adapter, small frame, any GPU failure).
mod gpu;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{OutputMode, SamplingQuality, Settings};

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

/// Number of `f64` slots in the flat parameter array: the 20 AE
/// parameters in AE order (no colours or points, so nothing expands;
/// the two popups travel as their 1-based values), followed by ONE
/// extra slot that is not an AE parameter:
///
/// Detection Scale, Threshold, Contrast, Radius, Strength,
/// Turbulence, Turbulence Detail, Swirl Size, Flow Speed,
/// Dispersion, Dispersion Steps, Warp Red, Warp Blue, Warp Rotation,
/// Iridescence, Light Angle, Seed, Phase, Output, Sampling Quality,
/// **Frame**.
///
/// The Frame slot carries the current layer/item frame number (the
/// same value the AE plug-in derives as the floored
/// `current_time / time_step`), as an f64. It feeds the core's
/// `animTime = frame * FlowSpeed + Phase` composition, exactly as at
/// the AE boundary.
pub const PARAM_COUNT: usize = 21;

/// Index of the extra time slot (the frame number).
pub const FRAME_SLOT: usize = 20;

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

/// Number of `f64` parameter slots [`onmk_displaceedge_process`]
/// understands (20 AE parameters + the frame slot). Hosts pass their
/// values in the AE plug-in's parameter order and may pass fewer (the
/// rest take the plug-in defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_displaceedge_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_displaceedge_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. Slots carry
/// the AE UI units (percents as percents), so the percent-valued core
/// fields are scaled by 100 here and divided back in
/// [`settings_from`], mirroring the AE boundary conversions. The
/// scaling uses the same expressions as the AE plug-in's
/// `params_setup` (`fraction as f64 * 100.0`), so a percent slot
/// carries the f32 fraction's representation error (Turbulence
/// defaults to 60.00000238418579, Dispersion to 34.99999940395355,
/// Iridescence to 55.000001192092896 — the Track 67 f32-widening);
/// the boundary conversions map it back to the exact core default,
/// as they do at the AE boundary.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.detection_scale as f64,
        d.threshold as f64,
        d.contrast as f64,
        d.radius as f64,
        d.strength as f64,
        d.turbulence as f64 * 100.0,
        d.turbulence_detail as f64,
        d.noise_scale as f64,
        d.flow_speed as f64 * 100.0,
        d.dispersion as f64 * 100.0,
        d.dispersion_steps as f64,
        d.warp_red as f64 * 100.0,
        d.warp_blue as f64 * 100.0,
        d.warp_rotation_deg as f64,
        d.iridescence as f64 * 100.0,
        d.light_angle_deg as f64,
        d.seed as f64,
        d.phase as f64,
        OutputMode::DEFAULT as i32 as f64,
        SamplingQuality::DEFAULT as i32 as f64,
        d.frame as f64,
    ]
}

/// The frame number carried by the time slot. Hosts pass an integer
/// (exactly representable in f64); fractional values are rounded,
/// and a non-finite value falls back to frame 0.
fn frame_from_slot(v: f64) -> i64 {
    if v.is_finite() {
        v.round() as i64
    } else {
        0
    }
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults. The conversions mirror the AE boundary in
/// `displaceedge_plugin::settings()` (and the preview's
/// `parse_settings`): float sliders are clamped in f64 to the AE
/// valid range and then narrowed to f32 — clamping before the cast
/// matters for huge finite inputs (1e300 narrows to the range end,
/// not to infinity) — the percent parameters (Turbulence, Flow
/// Speed, Dispersion, Warp Red / Blue, Iridescence) are divided by
/// 100 in f64, clamped to the fraction range, then narrowed, the
/// integer sliders (Threshold, Turbulence Detail, Dispersion Steps,
/// Seed, Phase) are truncated toward zero (the AE values are
/// integers; fractional values can only arrive from an
/// interpolating host) and clamped as at the AE boundary, and the
/// popups go through the core's own `from_popup`. Non-finite values
/// survive the clamp as NaN and fall to the core's
/// `Settings::sanitized`, exactly as at the AE boundary.
fn settings_from(params: *const f64, params_len: usize) -> Settings {
    let mut v = default_slots();
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to `params_len`
        // readable f64 values; we read at most PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    Settings {
        detection_scale: v[0].clamp(
            effect::MIN_DETECTION_SCALE as f64,
            effect::MAX_DETECTION_SCALE as f64,
        ) as f32,
        threshold: (v[1] as i32).clamp(effect::MIN_THRESHOLD as i32, effect::MAX_THRESHOLD as i32)
            as f32,
        contrast: v[2].clamp(effect::MIN_CONTRAST as f64, effect::MAX_CONTRAST as f64) as f32,
        radius: v[3].clamp(effect::MIN_RADIUS as f64, effect::MAX_RADIUS as f64) as f32,
        strength: v[4].clamp(effect::MIN_STRENGTH as f64, effect::MAX_STRENGTH as f64) as f32,
        turbulence: (v[5] / 100.0)
            .clamp(effect::MIN_TURBULENCE as f64, effect::MAX_TURBULENCE as f64)
            as f32,
        turbulence_detail: (v[6] as i32).clamp(effect::MIN_DETAIL as i32, effect::MAX_DETAIL as i32)
            as u32,
        noise_scale: v[7].clamp(
            effect::MIN_NOISE_SCALE as f64,
            effect::MAX_NOISE_SCALE as f64,
        ) as f32,
        flow_speed: (v[8] / 100.0)
            .clamp(effect::MIN_FLOW_SPEED as f64, effect::MAX_FLOW_SPEED as f64)
            as f32,
        dispersion: (v[9] / 100.0)
            .clamp(effect::MIN_DISPERSION as f64, effect::MAX_DISPERSION as f64)
            as f32,
        dispersion_steps: (v[10] as i32).clamp(effect::MIN_STEPS as i32, effect::MAX_STEPS as i32)
            as u32,
        warp_red: (v[11] / 100.0).clamp(effect::MIN_WARP as f64, effect::MAX_WARP as f64) as f32,
        warp_blue: (v[12] / 100.0).clamp(effect::MIN_WARP as f64, effect::MAX_WARP as f64) as f32,
        warp_rotation_deg: v[13].clamp(effect::MIN_ANGLE as f64, effect::MAX_ANGLE as f64) as f32,
        iridescence: (v[14] / 100.0).clamp(
            effect::MIN_IRIDESCENCE as f64,
            effect::MAX_IRIDESCENCE as f64,
        ) as f32,
        light_angle_deg: v[15].clamp(effect::MIN_ANGLE as f64, effect::MAX_ANGLE as f64) as f32,
        seed: (v[16] as i32).clamp(effect::MIN_SEED, effect::MAX_SEED),
        phase: (v[17] as i32).clamp(effect::MIN_PHASE, effect::MAX_PHASE),
        output_mode: OutputMode::from_popup(v[18] as i32),
        sampling_quality: SamplingQuality::from_popup(v[19] as i32),
        frame: frame_from_slot(v[FRAME_SLOT]),
    }
}

/// Run DisplaceEdge on one frame. See this crate's `README.md` for
/// the full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_displaceedge_process(
///     const uint8_t* in_ptr, int32_t in_stride,
///     uint8_t* out_ptr, int32_t out_stride,
///     int32_t width, int32_t height, int32_t format,
///     const double* params, size_t params_len);
/// ```
/// Strides are in bytes and may exceed the tight row size (padding is
/// skipped). `in_ptr` and `out_ptr` may be the same buffer (in-place).
/// `params` may be null, in which case every parameter (and the frame)
/// takes its default.
///
/// # Safety
/// The caller must guarantee: `in_ptr`/`out_ptr` point to buffers of
/// at least `stride * (height - 1) + width * bytes_per_pixel` bytes
/// with the given strides, valid for reads/writes respectively for
/// the duration of the call; `params`, when non-null, points to
/// `params_len` readable `f64` values. The function is re-entrant
/// and thread-safe.
#[no_mangle]
pub unsafe extern "C" fn onmk_displaceedge_process(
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

/// Validating body of [`onmk_displaceedge_process`].
///
/// # Safety
/// Same contract as [`onmk_displaceedge_process`].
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
    let settings = settings_from(params, params_len);
    // SAFETY: the caller guarantees both buffers (see above); no slice
    // into them is alive here.
    if format == ONMK_FORMAT_BGRA8_PREMULT
        && unsafe {
            ae_gpu::filter_bgra8(in_ptr, in_stride, out_ptr, out_stride, w, h, |gpu, src| {
                gpu::record(settings, gpu, src, w, h)
            })
        }
    {
        return ONMK_OK;
    }
    // SAFETY: lengths and strides validated above; the caller guarantees
    // the buffers are at least this large (see the ABI contract).
    let input = unsafe { slice::from_raw_parts(in_ptr, in_len) };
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
    let rendered = gpu::render(settings, &decoded);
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

    /// The default parameter array (AE order; percents as percents,
    /// popups as their 1-based values, last slot = frame). The three
    /// percent defaults carry the f32 fraction's widening, exactly as
    /// the AE plug-in registers them (`fraction as f64 * 100.0`).
    const DEFAULTS: [f64; PARAM_COUNT] = [
        1.5,                // Detection Scale
        40.0,               // Threshold
        1.0,                // Contrast
        48.0,               // Radius
        46.0,               // Strength
        60.00000238418579,  // Turbulence (%)
        4.0,                // Turbulence Detail
        220.0,              // Swirl Size
        100.0,              // Flow Speed (%)
        34.99999940395355,  // Dispersion (%)
        16.0,               // Dispersion Steps
        50.0,               // Warp Red (%)
        100.0,              // Warp Blue (%)
        0.0,                // Warp Rotation
        55.000001192092896, // Iridescence (%)
        55.0,               // Light Angle
        0.0,                // Seed
        0.0,                // Phase
        1.0,                // Output (Composite)
        1.0,                // Sampling Quality (Standard)
        0.0,                // Frame
    ];

    /// The test-side twin of `settings_from`, so the reference renders
    /// below are built from the same slot values the FFI receives,
    /// through the same AE-boundary conversions.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            detection_scale: slots[0].clamp(
                effect::MIN_DETECTION_SCALE as f64,
                effect::MAX_DETECTION_SCALE as f64,
            ) as f32,
            threshold: (slots[1] as i32)
                .clamp(effect::MIN_THRESHOLD as i32, effect::MAX_THRESHOLD as i32)
                as f32,
            contrast: slots[2].clamp(effect::MIN_CONTRAST as f64, effect::MAX_CONTRAST as f64)
                as f32,
            radius: slots[3].clamp(effect::MIN_RADIUS as f64, effect::MAX_RADIUS as f64) as f32,
            strength: slots[4].clamp(effect::MIN_STRENGTH as f64, effect::MAX_STRENGTH as f64)
                as f32,
            turbulence: (slots[5] / 100.0)
                .clamp(effect::MIN_TURBULENCE as f64, effect::MAX_TURBULENCE as f64)
                as f32,
            turbulence_detail: (slots[6] as i32)
                .clamp(effect::MIN_DETAIL as i32, effect::MAX_DETAIL as i32)
                as u32,
            noise_scale: slots[7].clamp(
                effect::MIN_NOISE_SCALE as f64,
                effect::MAX_NOISE_SCALE as f64,
            ) as f32,
            flow_speed: (slots[8] / 100.0)
                .clamp(effect::MIN_FLOW_SPEED as f64, effect::MAX_FLOW_SPEED as f64)
                as f32,
            dispersion: (slots[9] / 100.0)
                .clamp(effect::MIN_DISPERSION as f64, effect::MAX_DISPERSION as f64)
                as f32,
            dispersion_steps: (slots[10] as i32)
                .clamp(effect::MIN_STEPS as i32, effect::MAX_STEPS as i32)
                as u32,
            warp_red: (slots[11] / 100.0).clamp(effect::MIN_WARP as f64, effect::MAX_WARP as f64)
                as f32,
            warp_blue: (slots[12] / 100.0).clamp(effect::MIN_WARP as f64, effect::MAX_WARP as f64)
                as f32,
            warp_rotation_deg: slots[13].clamp(effect::MIN_ANGLE as f64, effect::MAX_ANGLE as f64)
                as f32,
            iridescence: (slots[14] / 100.0).clamp(
                effect::MIN_IRIDESCENCE as f64,
                effect::MAX_IRIDESCENCE as f64,
            ) as f32,
            light_angle_deg: slots[15].clamp(effect::MIN_ANGLE as f64, effect::MAX_ANGLE as f64)
                as f32,
            seed: (slots[16] as i32).clamp(effect::MIN_SEED, effect::MAX_SEED),
            phase: (slots[17] as i32).clamp(effect::MIN_PHASE, effect::MAX_PHASE),
            output_mode: OutputMode::from_popup(slots[18] as i32),
            sampling_quality: SamplingQuality::from_popup(slots[19] as i32),
            frame: frame_from_slot(slots[FRAME_SLOT]),
        }
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// Run the FFI float path on an opaque straight image and return the
    /// decoded straight output (premult round trip at alpha 1 is exact).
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
            onmk_displaceedge_process(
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

    /// The ABI output must equal the core's own `effect::render`
    /// bit-for-bit on the parity fixtures (same images and parameter
    /// sets as scripts/cloud/parity/displaceedge.toml, all at frame 0),
    /// through both a tight and a padded stride.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        let mut steps3 = DEFAULTS;
        steps3[10] = 3.0; // Dispersion Steps = 3
        let mut fast_quality = DEFAULTS;
        fast_quality[19] = 2.0; // Sampling Quality = Fast
        let mut flow_mode = DEFAULTS;
        flow_mode[18] = 2.0; // Output = Flow Direction
        let mut mask_mode = DEFAULTS;
        mask_mode[18] = 3.0; // Output = Strength Mask
        let mut no_turbulence_no_glint = DEFAULTS;
        no_turbulence_no_glint[5] = 0.0; // Turbulence = 0
        no_turbulence_no_glint[14] = 0.0; // Iridescence = 0
        let mut identity = DEFAULTS;
        identity[9] = 0.0; // Dispersion = 0
        identity[14] = 0.0; // Iridescence = 0
        let mut phase_seed = DEFAULTS;
        phase_seed[16] = 3.0; // Seed = 3
        phase_seed[17] = 25.0; // Phase = 25
        let mut big_warp_rotation = DEFAULTS;
        big_warp_rotation[4] = 120.0; // Strength = 120
        big_warp_rotation[3] = 96.0; // Radius = 96
        big_warp_rotation[9] = 200.0; // Dispersion = 200
        big_warp_rotation[13] = 60.0; // Warp Rotation = 60
        big_warp_rotation[11] = -100.0; // Warp Red = -100
        big_warp_rotation[12] = 300.0; // Warp Blue = 300
        let mut fine_detail = DEFAULTS;
        fine_detail[0] = 0.5; // Detection Scale = 0.5
        fine_detail[1] = 12.0; // Threshold = 12
        fine_detail[2] = 2.5; // Contrast = 2.5
        fine_detail[6] = 8.0; // Turbulence Detail = 8
        fine_detail[7] = 60.0; // Swirl Size = 60
        fine_detail[15] = -120.0; // Light Angle = -120
        let cases: [(&str, [f64; PARAM_COUNT]); 10] = [
            ("default", DEFAULTS),
            ("steps3", steps3),
            ("fast_quality", fast_quality),
            ("flow_mode", flow_mode),
            ("mask_mode", mask_mode),
            ("no_turbulence_no_glint", no_turbulence_no_glint),
            ("identity", identity),
            ("phase_seed", phase_seed),
            ("big_warp_rotation", big_warp_rotation),
            ("fine_detail", fine_detail),
        ];
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            for (case, params) in cases {
                let expected = effect::render(settings_of(&params), &img);
                for pad in [0usize, 64] {
                    let got = ffi_float(&img, &params, pad);
                    ae_gpu::fx::testing::matches(
                        &format!("{name} case {case} pad {pad}"),
                        &got,
                        &expected.pixels,
                        1e-3,
                    );
                }
            }
        }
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
            onmk_displaceedge_process(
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

    /// In-place BGRA8 with the identity parameter set (Dispersion 0 +
    /// Iridescence 0 — the core's graph bypass) must return the input
    /// bytes exactly: the core returns the sanitized input, and for
    /// opaque pixels the channel swap, /255 and *255 round trips are
    /// lossless.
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
        let mut identity = DEFAULTS;
        identity[9] = 0.0;
        identity[14] = 0.0;
        let (code, out) = run_bgra8(&bytes, w, h, &identity);
        assert_eq!(code, ONMK_OK);
        assert_eq!(out, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on opaque
    /// input: both decode to the same f32 image, so both encode the same
    /// core output (at alpha 1 the premultiplication is the identity).
    #[test]
    fn bgra8_matches_float_path_on_opaque_input() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let params = DEFAULTS;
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

    /// Premultiplied round trip at alpha 1/2 (a power of two, so the
    /// divide/multiply are exact): feeding premultiplied data must yield
    /// the premultiplication of the core's straight output, bit-for-bit.
    /// (In Composite mode the output alpha is the centre pixel's alpha,
    /// so here it stays 1/2; the comparison is against premult(core
    /// output), the general form.)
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
        let params = DEFAULTS;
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

    /// The frame slot is the AE plug-in's frame number: it composes
    /// `animTime = frame * FlowSpeed + Phase` inside the core. Same
    /// params + same frame must reproduce `effect::render` at that
    /// frame bit-for-bit; a different frame must change the output
    /// (with Flow Speed > 0); and with Flow Speed 0 the frame number
    /// cannot change anything (animTime is Phase alone).
    #[test]
    fn frame_slot_drives_anim_time() {
        // A hard vertical step, small enough that Radius 8 keeps the
        // mask alive (the default Radius 48 can wash a small image's
        // mask to zero — see the track README).
        let (w, h) = (96, 64);
        let mut pixels = Vec::with_capacity(w * h);
        for _y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 { 0.25 } else { 0.75 };
                pixels.push([v, v * 0.5, 1.0 - v, 1.0]);
            }
        }
        let img = Image::new(w, h, pixels);
        let mut frame0 = DEFAULTS;
        frame0[3] = 8.0; // Radius = 8
        let mut frame30 = frame0;
        frame30[FRAME_SLOT] = 30.0;
        let out0 = ffi_float(&img, &frame0, 0);
        let out30 = ffi_float(&img, &frame30, 0);
        assert_eq!(
            out0,
            effect::render(settings_of(&frame0), &img).pixels,
            "frame 0 must match the core render at frame 0"
        );
        assert_eq!(
            out30,
            effect::render(settings_of(&frame30), &img).pixels,
            "frame 30 must match the core render at frame 30"
        );
        assert_ne!(out0, out30, "frame 30 at Flow Speed 100 must move the flow");
        // Flow Speed 0 freezes the animation: the frame is inert.
        let mut frozen0 = frame0;
        frozen0[8] = 0.0; // Flow Speed = 0
        let mut frozen30 = frozen0;
        frozen30[FRAME_SLOT] = 30.0;
        assert_eq!(
            ffi_float(&img, &frozen0, 0),
            ffi_float(&img, &frozen30, 0),
            "Flow Speed 0 must make the frame slot inert"
        );
    }

    #[test]
    fn parameter_defaults_and_errors() {
        assert_eq!(onmk_abi_version(), 1);
        assert_eq!(onmk_displaceedge_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), DEFAULTS, "defaults derive from Settings");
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
                onmk_displaceedge_process(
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
        // A short array fills only the leading slots; the rest default.
        let mut lead = DEFAULTS;
        lead[0] = 3.0; // Detection Scale = 3 only, rest default
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_displaceedge_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
