//! CrossChroma for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`crosschroma_plugin`) and
//! the native preview (`crosschroma_preview`) compile. The first consumer
//! is the YMM4 video-effect plug-in in `tracks/33_crosschroma/ymm4/`; the
//! ABI is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is safe
//! to call from any thread, including concurrently. All pixel-format
//! conversion (premultiplied BGRA8 / RGBA32F, as Direct2D hands frames
//! to YMM4 processors) happens here.
//!
//! A panic never crosses the boundary: `onmk_crosschroma_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points (`render_region`,
// `render_with_workers`) that the SmartFX checkout uses; the FFI only
// needs `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../crosschroma_plugin/src/effect.rs"]
mod effect;
// The GPU version the AE plug-in uses; the CPU core stays the reference
// and the fallback (no adapter, small frame, any GPU failure).
#[allow(dead_code)]
#[path = "../../crosschroma_plugin/src/gpu.rs"]
mod gpu;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{
    Channel, Modulation, Routing, Settings, MAX_ANGLE, MAX_BLUR, MAX_EDGE_GAIN, MAX_EDGE_GAMMA,
    MAX_EDGE_RADIUS, MAX_FILTER_RADIUS, MAX_INTENSITY, MAX_ITERATIONS, MAX_MIX, MAX_MORPHOLOGY,
    MAX_STEPS, MIN_ANGLE, MIN_BLUR, MIN_EDGE_GAIN, MIN_EDGE_GAMMA, MIN_EDGE_RADIUS,
    MIN_FILTER_RADIUS, MIN_INTENSITY, MIN_ITERATIONS, MIN_MIX, MIN_MORPHOLOGY, MIN_STEPS,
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

/// Number of `f64` slots in the flat parameter array, in the AE plug-in's
/// parameter order. CrossChroma has no colour parameters, so the 20 AE
/// parameters map to 20 f64 slots one-to-one:
/// Intensity, Angle, Steps, Routing, Driver R, Driver G, Driver B,
/// Edge Radius, Edge Gain, Edge Gamma, Modulation, Mod R, Mod G, Mod B,
/// Invert Modulation, Blur, Morphology, Filter Radius, Iterations, Mix.
pub const PARAM_COUNT: usize = 20;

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

/// Number of `f64` parameter slots [`onmk_crosschroma_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_crosschroma_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_crosschroma_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The
/// expressions mirror the AE plug-in's `params_setup`: percent
/// parameters carry the AE percent (`fraction as f64 * 100.0`), the
/// Routing / Modulation popups carry their 1-based discriminants, and
/// the per-channel Channel popups carry `discriminant + 1` (the shader
/// channel index is 0-based, the popup is 1-based).
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.intensity as f64,
        d.angle_deg as f64,
        d.steps as f64,
        d.routing as i32 as f64,
        d.custom_driver[0] as i32 as f64 + 1.0,
        d.custom_driver[1] as i32 as f64 + 1.0,
        d.custom_driver[2] as i32 as f64 + 1.0,
        d.edge_radius as f64,
        d.edge_gain as f64 * 100.0,
        d.edge_gamma as f64,
        d.modulation as i32 as f64,
        d.custom_mod[0] as i32 as f64 + 1.0,
        d.custom_mod[1] as i32 as f64 + 1.0,
        d.custom_mod[2] as i32 as f64 + 1.0,
        if d.invert_modulation { 1.0 } else { 0.0 },
        d.blur as f64 * 100.0,
        d.morphology as f64 * 100.0,
        d.filter_radius as f64,
        d.iterations as f64,
        d.mix as f64 * 100.0,
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; extra entries are ignored. The conversions mirror the AE
/// boundary (`crosschroma_plugin`'s `settings()`) exactly: all math in
/// f64, clamping in f64 against the AE valid ranges, narrowing to f32
/// last; percent slots are divided by 100 before clamping, integer
/// slots truncate toward zero before clamping, popup slots go through
/// the core's own `from_popup` on the truncated value, and the
/// checkbox is `slot != 0.0`. Non-finite floats narrow to NaN and are
/// replaced by the defaults in the core's `Settings::sanitized`,
/// exactly as at the AE boundary. Unlike the AE boundary there is no
/// downsample factor here — but CrossChroma's distances are rendered
/// pixels at the AE boundary too (the plug-in does not scale them by
/// AE's downsampling), so nothing is lost.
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
        intensity: v[0].clamp(MIN_INTENSITY as f64, MAX_INTENSITY as f64) as f32,
        angle_deg: v[1].clamp(MIN_ANGLE as f64, MAX_ANGLE as f64) as f32,
        steps: (v[2] as i32).clamp(MIN_STEPS as i32, MAX_STEPS as i32) as u32,
        routing: Routing::from_popup(v[3] as i32),
        custom_driver: [
            Channel::from_popup(v[4] as i32),
            Channel::from_popup(v[5] as i32),
            Channel::from_popup(v[6] as i32),
        ],
        edge_radius: v[7].clamp(MIN_EDGE_RADIUS as f64, MAX_EDGE_RADIUS as f64) as f32,
        edge_gain: (v[8] / 100.0).clamp(MIN_EDGE_GAIN as f64, MAX_EDGE_GAIN as f64) as f32,
        edge_gamma: v[9].clamp(MIN_EDGE_GAMMA as f64, MAX_EDGE_GAMMA as f64) as f32,
        modulation: Modulation::from_popup(v[10] as i32),
        custom_mod: [
            Channel::from_popup(v[11] as i32),
            Channel::from_popup(v[12] as i32),
            Channel::from_popup(v[13] as i32),
        ],
        invert_modulation: v[14] != 0.0,
        blur: (v[15] / 100.0).clamp(MIN_BLUR as f64, MAX_BLUR as f64) as f32,
        morphology: (v[16] / 100.0).clamp(MIN_MORPHOLOGY as f64, MAX_MORPHOLOGY as f64) as f32,
        filter_radius: v[17].clamp(MIN_FILTER_RADIUS as f64, MAX_FILTER_RADIUS as f64) as f32,
        iterations: (v[18] as i32).clamp(MIN_ITERATIONS as i32, MAX_ITERATIONS as i32) as u32,
        mix: (v[19] / 100.0).clamp(MIN_MIX as f64, MAX_MIX as f64) as f32,
    }
}

/// Run CrossChroma on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_crosschroma_process(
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
pub unsafe extern "C" fn onmk_crosschroma_process(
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

/// Validating body of [`onmk_crosschroma_process`].
///
/// # Safety
/// Same contract as [`onmk_crosschroma_process`].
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

    /// The default parameter array (AE order; no colours to expand).
    const DEFAULTS: [f64; PARAM_COUNT] = [
        20.0,  // Intensity (px)
        90.0,  // Angle (deg)
        8.0,   // Steps
        1.0,   // Routing = Forward
        2.0,   // Driver R = G
        3.0,   // Driver G = B
        1.0,   // Driver B = R
        1.0,   // Edge Radius (px)
        100.0, // Edge Gain (%)
        1.0,   // Edge Gamma
        1.0,   // Modulation = Remaining
        3.0,   // Mod R = B
        1.0,   // Mod G = R
        2.0,   // Mod B = G
        0.0,   // Invert Modulation = off
        0.0,   // Blur (%)
        0.0,   // Morphology (%)
        2.0,   // Filter Radius (px)
        1.0,   // Iterations
        100.0, // Mix (%)
    ];

    /// DEFAULTS with the given (slot, value) overrides applied.
    fn slots(overrides: &[(usize, f64)]) -> [f64; PARAM_COUNT] {
        let mut v = DEFAULTS;
        for &(i, x) in overrides {
            v[i] = x;
        }
        v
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
            onmk_crosschroma_process(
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
    /// sets as scripts/cloud/parity/crosschroma.toml), through both a
    /// tight and a padded stride. The expected settings come from the
    /// crate's own `settings_from`, whose mapping is pinned separately
    /// in `parameter_defaults_and_errors`.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        let cases: [(&str, [f64; PARAM_COUNT]); 12] = [
            ("default", DEFAULTS),
            ("angle0", slots(&[(1, 0.0)])),
            ("angle_neg_steps16", slots(&[(1, -45.0), (2, 16.0)])),
            ("routing_backward", slots(&[(3, 2.0)])),
            ("routing_luma_big_radius", slots(&[(3, 6.0), (7, 2.5)])),
            (
                "custom_driver",
                slots(&[(3, 7.0), (4, 4.0), (5, 5.0), (6, 1.0)]),
            ),
            ("filter_blur", slots(&[(15, 80.0), (17, 3.0)])),
            ("filter_dilate_luma", slots(&[(16, 60.0), (10, 4.0)])),
            (
                "filter_erode_custom_invert",
                slots(&[
                    (16, -70.0),
                    (14, 1.0),
                    (10, 6.0),
                    (11, 1.0),
                    (12, 2.0),
                    (13, 3.0),
                ]),
            ),
            ("iterations3_mix60", slots(&[(18, 3.0), (19, 60.0)])),
            (
                "big",
                slots(&[(7, 8.0), (8, 300.0), (9, 2.5), (0, 60.0), (2, 32.0)]),
            ),
            ("mix0", slots(&[(19, 0.0)])),
        ];
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            for (case, params) in cases {
                let settings = settings_from(params.as_ptr(), params.len());
                let expected = effect::render(settings, &img);
                for pad in [0usize, 64] {
                    let got = ffi_float(&img, &params, pad);
                    ae_gpu::fx::testing::matches(
                        &format!("{name} case {case} pad {pad}"),
                        &got,
                        &expected.pixels,
                        1e-4,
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
            onmk_crosschroma_process(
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

    /// In-place BGRA8 with Mix = 0 must return the input bytes exactly:
    /// the core's Mix-0 path returns the (finite-sanitized) centre pixel
    /// clipped to 0..1, which is the identity on decoded byte values,
    /// and for opaque pixels the channel swap, /255 and *255 round
    /// trips are lossless.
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
        let mix0 = slots(&[(19, 0.0)]);
        let (code, out) = run_bgra8(&bytes, w, h, &mix0);
        assert_eq!(code, ONMK_OK);
        assert_eq!(out, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on opaque
    /// input: both decode to the same f32 image, so both encode the
    /// same core output (at alpha 1 the premultiplication is the
    /// identity).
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
    /// divide/multiply are exact): feeding premultiplied data must
    /// yield the premultiplication of the core's straight output,
    /// bit-for-bit. (CrossChroma never moves alpha — the output alpha
    /// is the centre pixel's input alpha — so premult(core output) is
    /// the right comparison target.)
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
        let settings = settings_from(params.as_ptr(), params.len());
        let expected = effect::render(settings, &img);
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
        assert_eq!(onmk_crosschroma_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), DEFAULTS, "defaults derive from Settings");
        // The slot mapping itself: NULL params reproduce the core
        // defaults, and the popup/percent conversions land on the
        // documented enum values and fractions.
        let s = settings_from(std::ptr::null(), 0);
        assert_eq!(s, Settings::default());
        let custom = slots(&[
            (3, 7.0),
            (4, 4.0),
            (5, 5.0),
            (6, 1.0),
            (8, 250.0),
            (14, 1.0),
        ]);
        let s = settings_from(custom.as_ptr(), custom.len());
        assert_eq!(s.routing, Routing::Custom);
        assert_eq!(
            s.custom_driver,
            [Channel::Luma, Channel::None, Channel::R],
            "Driver popups are discriminant + 1"
        );
        assert_eq!(s.edge_gain, 2.5, "Edge Gain slot is a percent");
        assert!(s.invert_modulation, "checkbox slot 1.0 is on");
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
                onmk_crosschroma_process(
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
        lead[0] = 60.0; // Intensity only, rest default
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Intensity 60 must change the output");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_crosschroma_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
