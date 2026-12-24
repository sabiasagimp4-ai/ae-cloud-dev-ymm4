//! CoolBlur for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`coolblur_plugin`) and
//! the native preview (`coolblur_preview`) compile. The first consumer
//! is the YMM4 video-effect plug-in in `tracks/36_coolblur/ymm4/`; the
//! ABI is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16) / `xdog_ffi` (Track 49) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is
//! safe to call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! Two AE parameters have no slot: the Depth Layer (a layer
//! parameter — a second image cannot travel over this ABI) is
//! dropped, so Focus Mode = Depth Map renders exactly as the AE
//! plug-in renders with the Depth Layer unset (no depth: the whole
//! frame stays sharp — the core's designed fallback, also used by
//! the plug-in's legacy Render path, which calls the same
//! `effect::render` entry this wrapper calls). Every other AE
//! parameter maps to slots in AE order.
//!
//! A panic never crosses the boundary: `onmk_coolblur_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.
//!
//! GPU mode: renders above a size threshold in the
//! configurations the layered FFT engine serves may run on
//! a wgpu compute port of the same pipeline (see `gpu.rs`).
//! The GPU path lives entirely in this crate — the AE
//! plug-in never links it, so the AE parity gate stays
//! bit-exact — and every GPU failure falls back to the CPU
//! core in this file, invisibly to the host. The CPU core
//! remains the reference; the GPU result is not
//! bit-identical to it (it is held to the user's
//! 1 %-of-full-scale bound against the CPU reference; the
//! measured values are in this crate's README).

// `effect.rs` also carries the AE-facing entry points
// (`render_region`, `render_with_depth`, `render_with_workers`)
// that the SmartFX checkout uses; the FFI only needs `render`, so
// those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../coolblur_plugin/src/effect.rs"]
mod effect;

mod gpu;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{FocusMode, Quality, Settings};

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
/// plug-in's parameter order, with the point parameter expanded to
/// two slots (frame pixels) and each colour expanded to its R, G, B
/// components: Focus Mode, Focus Center (X, Y), Focus Width,
/// Feather, Angle, Invert, Focus Distance, Focus Range,
/// Depth Feather, Max Radius, Bokeh Edge, Highlight Boost,
/// Highlight Threshold, Bokeh Emphasis, Dispersion,
/// Anamorphic Ratio, Show Focus Map, Quality,
/// Disperse Color 1 (R, G, B), Disperse Color 2 (R, G, B),
/// Disperse Color 3 (R, G, B), Edge Repeat, Linear Light.
/// (24 AE parameters, one of them — the Depth Layer — a layer
/// parameter with no slot: 30 f64 slots.)
pub const PARAM_COUNT: usize = 30;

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

/// Number of `f64` parameter slots [`onmk_coolblur_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order (point expanded to X, Y in frame pixels; colours expanded
/// to R, G, B) and may pass fewer (the rest take the plug-in
/// defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_coolblur_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_coolblur_param_count() -> usize {
    PARAM_COUNT
}

/// GPU-mode state of this process (additive export; the
/// ABI version stays 1 and existing hosts simply never
/// call it). 0 = CPU only (no adapter, initialisation
/// failed, or the device was lost), 1 = GPU ready on a
/// hardware adapter (renders above the size threshold in
/// `gpu.rs` engage it, in the configurations that port
/// implements), 2 = GPU ready on a software adapter (the
/// engine works, but automatic dispatch stays on the
/// CPU), 3 = disabled by the `ONMK_COOLBLUR_NO_GPU`
/// environment override. Calling this performs the same
/// one-time lazy initialisation the first render does.
/// A panic inside that initialisation is caught and reported
/// as 0 (no GPU), exactly like a failed initialisation —
/// a panic must never cross the FFI boundary.
///
/// # C signature
/// `int32_t onmk_coolblur_gpu_status(void)`
#[no_mangle]
pub extern "C" fn onmk_coolblur_gpu_status() -> i32 {
    match catch_unwind(AssertUnwindSafe(gpu::gpu_status)) {
        Ok(code) => code,
        Err(_) => 0,
    }
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The slots
/// are in AE units: percents stay percents (Bokeh Edge /
/// Highlight Boost / Bokeh Emphasis, multiplied by 100 in f32
/// exactly as the AE plug-in registers its slider defaults),
/// Dispersion stays in slider units (the core value divided by
/// `DISPERSION_SCALE` in f32, as registered), and the Focus Center
/// materialises the AE point default (50 %, 50 %) for the frame
/// being processed: `(width / 2, height / 2)` in frame pixels —
/// the same centre the native preview substitutes. Several
/// defaults are the f32 values widened to f64 (Focus Range 0.1,
/// Depth Feather 0.2, Highlight Threshold 0.8), exactly what the
/// AE host reports for its f32 `dephault` (the Track 67
/// host_default behaviour); they narrow back to the core's f32
/// defaults at the boundary.
fn default_slots(width: usize, height: usize) -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.focus_mode as i32 as f64,
        width as f64 * 0.5,
        height as f64 * 0.5,
        d.focus_width as f64,
        d.feather as f64,
        d.angle_deg as f64,
        d.invert as u8 as f64,
        d.focus_distance as f64,
        d.focus_range as f64,
        d.depth_feather as f64,
        d.max_radius as f64,
        (d.bokeh_edge * 100.0) as f64,
        (d.hi_boost * 100.0) as f64,
        d.hi_thresh as f64,
        (d.bokeh_emphasis * 100.0) as f64,
        (d.dispersion / effect::DISPERSION_SCALE) as f64,
        d.anamorphic as f64,
        d.show_map as u8 as f64,
        d.quality as i32 as f64,
        d.disperse_colors[0][0] as f64,
        d.disperse_colors[0][1] as f64,
        d.disperse_colors[0][2] as f64,
        d.disperse_colors[1][0] as f64,
        d.disperse_colors[1][1] as f64,
        d.disperse_colors[1][2] as f64,
        d.disperse_colors[2][0] as f64,
        d.disperse_colors[2][1] as f64,
        d.disperse_colors[2][2] as f64,
        d.edge_repeat as u8 as f64,
        d.linear_light as u8 as f64,
    ]
}

/// AE stores angle parameters as 16.16 fixed point, so the value
/// the plug-in reads back is the degrees snapped to a 1/65536 grid
/// (the same snap `sa_inshou_ffi` applies). Mirror it here so a
/// slot value lands on the same core value as in AE.
fn quantize_angle(degrees: f32) -> f32 {
    ((degrees as f64 * 65536.0).round() as i32 as f32) / 65536.0
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE
/// plug-in defaults; the conversions mirror the AE boundary in
/// `coolblur_plugin::settings()` (and the preview's
/// `parse_settings`): float sliders are clamped in f64 to the AE
/// valid range and then narrowed to f32, the percent parameters
/// (Bokeh Edge / Highlight Boost / Bokeh Emphasis) are divided by
/// 100 in f64 and narrowed, Dispersion is narrowed and then
/// multiplied by `DISPERSION_SCALE` in f32 (the plug-in's order),
/// the popups go through the core's own `from_popup`, the
/// checkboxes are any-nonzero, and the angle is snapped to AE's
/// 16.16 fixed-point grid. Three AE-boundary details carry over:
///
/// - The AE host scales Focus Width, Feather and Max Radius by
///   the downsample factor `ds` at parameter read. This ABI has
///   no downsample — hosts hand over full frames — so the values
///   apply unscaled, exactly as in an AE full-resolution render
///   (`ds = 1`).
/// - The Focus Center is in frame pixels with the frame's
///   top-left as origin, matching the core's absolute coordinates
///   for a frame rendered at origin (0, 0).
/// - This core has no `Settings::sanitized` (the AE host enforces
///   the valid ranges itself, so the plug-in never needs one).
///   A non-finite slot — which the AE host can never deliver —
///   therefore falls back to that slot's default here instead of
///   propagating into the render.
fn settings_from(params: *const f64, params_len: usize, width: usize, height: usize) -> Settings {
    let defaults = default_slots(width, height);
    let mut v = defaults;
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to `params_len`
        // readable f64 values; we read at most PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    for (slot, def) in v.iter_mut().zip(defaults.iter()) {
        if !slot.is_finite() {
            *slot = *def;
        }
    }
    Settings {
        focus_mode: FocusMode::from_popup(v[0] as i32),
        focus_center: (v[1] as f32, v[2] as f32),
        focus_width: v[3].clamp(
            effect::MIN_FOCUS_WIDTH as f64,
            effect::MAX_FOCUS_WIDTH as f64,
        ) as f32,
        feather: v[4].clamp(effect::MIN_FEATHER as f64, effect::MAX_FEATHER as f64) as f32,
        angle_deg: quantize_angle(v[5] as f32),
        invert: v[6] != 0.0,
        focus_distance: v[7].clamp(0.0, 1.0) as f32,
        focus_range: v[8].clamp(0.0, 1.0) as f32,
        depth_feather: v[9].clamp(0.0, 1.0) as f32,
        max_radius: v[10].clamp(effect::MIN_MAX_RADIUS as f64, effect::MAX_MAX_RADIUS as f64)
            as f32,
        bokeh_edge: (v[11].clamp(effect::MIN_BOKEH_EDGE as f64, effect::MAX_BOKEH_EDGE as f64)
            / 100.0) as f32,
        hi_boost: (v[12].clamp(effect::MIN_HI_BOOST as f64, effect::MAX_HI_BOOST as f64) / 100.0)
            as f32,
        hi_thresh: v[13].clamp(effect::MIN_HI_THRESH as f64, effect::MAX_HI_THRESH as f64) as f32,
        bokeh_emphasis: (v[14].clamp(
            effect::MIN_BOKEH_EMPHASIS as f64,
            effect::MAX_BOKEH_EMPHASIS as f64,
        ) / 100.0) as f32,
        dispersion: v[15].clamp(effect::MIN_DISPERSION as f64, effect::MAX_DISPERSION as f64)
            as f32
            * effect::DISPERSION_SCALE,
        anamorphic: v[16].clamp(effect::MIN_ANAMORPHIC as f64, effect::MAX_ANAMORPHIC as f64)
            as f32,
        show_map: v[17] != 0.0,
        quality: Quality::from_popup(v[18] as i32),
        disperse_colors: [
            [v[19] as f32, v[20] as f32, v[21] as f32],
            [v[22] as f32, v[23] as f32, v[24] as f32],
            [v[25] as f32, v[26] as f32, v[27] as f32],
        ],
        edge_repeat: v[28] != 0.0,
        linear_light: v[29] != 0.0,
    }
}

/// Run CoolBlur on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_coolblur_process(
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
/// The caller must guarantee: `in_ptr`/`out_ptr` point to buffers of
/// at least `stride * (height - 1) + width * bytes_per_pixel` bytes
/// with the given strides, valid for reads/writes respectively for
/// the duration of the call; `params`, when non-null, points to
/// `params_len` readable `f64` values. The function is re-entrant
/// and thread-safe.
#[no_mangle]
pub unsafe extern "C" fn onmk_coolblur_process(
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

/// Validating body of [`onmk_coolblur_process`].
///
/// # Safety
/// Same contract as [`onmk_coolblur_process`].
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
    let settings = settings_from(params, params_len, w, h);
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

    // Slot indices (see PARAM_COUNT docs).
    const S_FOCUS_MODE: usize = 0;
    const S_FOCUS_WIDTH: usize = 3;
    const S_FEATHER: usize = 4;
    const S_ANGLE: usize = 5;
    const S_INVERT: usize = 6;
    const S_MAX_RADIUS: usize = 10;
    const S_BOKEH_EDGE: usize = 11;
    const S_BOKEH_EMPHASIS: usize = 14;
    const S_DISPERSION: usize = 15;
    const S_ANAMORPHIC: usize = 16;
    const S_SHOW_MAP: usize = 17;
    const S_QUALITY: usize = 18;
    const S_EDGE_REPEAT: usize = 28;
    const S_LINEAR_LIGHT: usize = 29;

    /// The test-side twin of `settings_from`, so the reference
    /// renders below are built from the same slot values the FFI
    /// receives, through the same AE-boundary conversions.
    fn settings_of(slots: &[f64; PARAM_COUNT], w: usize, h: usize) -> Settings {
        settings_from(slots.as_ptr(), PARAM_COUNT, w, h)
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
            onmk_coolblur_process(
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
    /// sets as scripts/cloud/parity/coolblur.toml), through both a
    /// tight and a padded stride. The parity TOML's Depth Layer
    /// cases do not exist (aexlo cannot set a layer parameter);
    /// every case here runs without a depth layer, as the FFI does.
    /// The comparison is in premultiplied form — premult(core
    /// output) — because the core computes its own output alpha
    /// (the input alpha blurred at the mid-tap radius): even on an
    /// opaque fixture the FFT bin composite can land the output
    /// alpha one ulp off 1.0, where a straight comparison would
    /// report phantom 1-ulp colour differences. The FFI encode
    /// multiplies the same straight values by the same alpha, so
    /// the premultiplied comparison is exact.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // The 1080p fixtures are eligible for the approximate GPU path.
        // Exercise the CPU ABI in a child process so the override cannot
        // affect other tests, including the GPU tolerance tests.
        if std::env::var_os(gpu::NO_GPU_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "tests::ffi_matches_core_render_on_parity_fixtures",
                ])
                .env(gpu::NO_GPU_ENV, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "CPU parity test failed: {}",
                stdout.lines().take(16).collect::<Vec<_>>().join("\n")
            );
            return;
        }
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            let (w, h) = (img.width, img.height);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            let d = default_slots(w, h);
            let mut radial = d;
            radial[S_FOCUS_MODE] = 2.0;
            radial[S_FOCUS_WIDTH] = 300.0;
            radial[S_FEATHER] = 200.0;
            let mut uniform_fft_r60 = d;
            uniform_fft_r60[S_FOCUS_MODE] = 4.0;
            uniform_fft_r60[S_MAX_RADIUS] = 60.0;
            let mut gather_small_dispersion = d;
            gather_small_dispersion[S_MAX_RADIUS] = 5.0;
            gather_small_dispersion[S_DISPERSION] = 100.0;
            let mut dispersion_anamorphic_edge = d;
            dispersion_anamorphic_edge[S_DISPERSION] = -80.0;
            dispersion_anamorphic_edge[S_ANAMORPHIC] = 1.7;
            dispersion_anamorphic_edge[S_BOKEH_EDGE] = 60.0;
            dispersion_anamorphic_edge[S_MAX_RADIUS] = 35.0;
            let mut emphasis = d;
            emphasis[S_BOKEH_EMPHASIS] = 150.0;
            emphasis[S_MAX_RADIUS] = 30.0;
            let mut show_map = d;
            show_map[S_SHOW_MAP] = 1.0;
            let mut quality_high_no_edge_no_linear = d;
            quality_high_no_edge_no_linear[S_QUALITY] = 3.0;
            quality_high_no_edge_no_linear[S_EDGE_REPEAT] = 0.0;
            quality_high_no_edge_no_linear[S_LINEAR_LIGHT] = 0.0;
            quality_high_no_edge_no_linear[S_MAX_RADIUS] = 45.0;
            let mut invert_angled_band = d;
            invert_angled_band[S_INVERT] = 1.0;
            invert_angled_band[S_ANGLE] = 35.0;
            invert_angled_band[S_FOCUS_WIDTH] = 80.0;
            invert_angled_band[S_FEATHER] = 40.0;
            let cases: [(&str, [f64; PARAM_COUNT]); 9] = [
                ("default", d),
                ("radial", radial),
                ("uniform_fft_r60", uniform_fft_r60),
                ("gather_small_dispersion", gather_small_dispersion),
                ("dispersion_anamorphic_edge", dispersion_anamorphic_edge),
                ("emphasis", emphasis),
                ("show_map", show_map),
                (
                    "quality_high_no_edge_no_linear",
                    quality_high_no_edge_no_linear,
                ),
                ("invert_angled_band", invert_angled_band),
            ];
            for (case, params) in cases {
                let expected = effect::render(&settings_of(&params, w, h), &img);
                let expected_premult: Vec<[f32; 4]> = expected
                    .pixels
                    .iter()
                    .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
                    .collect();
                for pad in [0usize, 64] {
                    let got = ffi_float(&img, &params, pad);
                    assert_eq!(got, expected_premult, "{name} case {case} pad {pad}");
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
            onmk_coolblur_process(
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

    /// In-place BGRA8 with Max Radius = 0 and Linear Light off must
    /// return the input bytes exactly: the gather engine copies
    /// every pixel verbatim below a half-pixel radius, the linear
    /// conversion is skipped, and for opaque pixels the channel
    /// swap, /255 and *255 round trips are lossless. (Max Radius 0
    /// alone is only the identity to 1e-6 in the core's own tests,
    /// because the Linear Light round trip is not bit-exact.)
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
        let mut identity = default_slots(w, h);
        identity[S_MAX_RADIUS] = 0.0;
        identity[S_LINEAR_LIGHT] = 0.0;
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
        let params = default_slots(w, h);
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
    /// (CoolBlur computes its own output alpha — the input alpha
    /// blurred at the mid-tap radius — so the comparison is against
    /// premult(core output), not against the input alpha.)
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
        let params = default_slots(w, h);
        let expected = effect::render(&settings_of(&params, w, h), &img);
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

    /// The GPU-status export reports one of the documented
    /// codes (0 CPU-only, 1 hardware GPU, 2 software GPU,
    /// 3 disabled) and never unwinds: a panic inside the
    /// lazy engine initialisation is caught and reported
    /// as 0 (see `onmk_coolblur_gpu_status`).
    #[test]
    fn gpu_status_reports_a_valid_code() {
        assert!((0..=3).contains(&onmk_coolblur_gpu_status()));
    }

    #[test]
    fn parameter_defaults_and_errors() {
        assert_eq!(onmk_abi_version(), 1);
        assert_eq!(onmk_coolblur_param_count(), PARAM_COUNT);
        // The angle snap (AE's 16.16 fixed-point grid), as pinned by
        // sa_inshou_ffi.
        assert_eq!(quantize_angle(30.05), 30.0500030517578125);
        assert_eq!(quantize_angle(120.0), 120.0);
        // Defaults derive from Settings::default: the widened f32
        // defaults are pinned literally (the Track 67 host_default
        // behaviour), the centre materialises as the frame centre,
        // and the whole array converts back to the core default
        // (with the materialised centre).
        let (w, h) = (1920, 1080);
        let defaults = default_slots(w, h);
        assert_eq!(defaults[1], 960.0);
        assert_eq!(defaults[2], 540.0);
        assert_eq!(
            defaults[8], 0.10000000149011612,
            "Focus Range = 0.1f32 widened"
        );
        assert_eq!(
            defaults[9], 0.20000000298023224,
            "Depth Feather = 0.2f32 widened"
        );
        assert_eq!(
            defaults[13], 0.80000001192092896,
            "Highlight Threshold = 0.8f32 widened"
        );
        assert_eq!(
            settings_of(&defaults, w, h),
            Settings {
                focus_center: (960.0, 540.0),
                ..Settings::default()
            },
            "default slots must convert back to the core defaults"
        );
        // A Depth Map render without a depth layer is the core's
        // designed fallback (whole frame sharp); the FFI reaches it
        // through effect::render, the same entry as the AE legacy
        // path. Pin the mode conversion here; the sharpness itself
        // is the core's own tested property.
        let mut depth_mode = defaults;
        depth_mode[S_FOCUS_MODE] = 3.0;
        assert_eq!(
            settings_of(&depth_mode, w, h).focus_mode,
            FocusMode::DepthMap
        );

        let (w, h) = (16, 16);
        let img = synthetic_opaque(w, h);
        let defaults = default_slots(w, h);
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
                onmk_coolblur_process(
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
        let out_full = run(defaults.as_ptr(), PARAM_COUNT);
        assert_eq!(out_null, out_full);
        // A short array fills only the leading slots; the rest default.
        let mut lead = defaults;
        lead[S_FOCUS_MODE] = 4.0; // Focus Mode = Uniform only, rest default
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Uniform mode must change the output");
        // Extra values are ignored.
        let mut extra = defaults.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Non-finite slots fall back to their defaults.
        let mut nonfinite = defaults;
        nonfinite[S_MAX_RADIUS] = f64::NAN;
        nonfinite[S_FOCUS_WIDTH] = f64::INFINITY;
        assert_eq!(run(nonfinite.as_ptr(), PARAM_COUNT), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_coolblur_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
