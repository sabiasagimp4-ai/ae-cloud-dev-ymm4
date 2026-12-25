//! Channel Kuwahara for non-AE hosts: a small, stable C ABI around the
//! same `effect.rs` that the After Effects plug-in
//! (`channel_kuwahara_plugin`) and the native preview
//! (`channel_kuwahara_preview`) compile. The first consumer is the YMM4
//! video-effect plug-in in `tracks/05_channel_kuwahara/ymm4/`; the ABI is
//! documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16) and `xdog_ffi` (Track 49).
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is safe
//! to call from any thread, including concurrently. All pixel-format
//! conversion (premultiplied BGRA8 / RGBA32F, as Direct2D hands frames
//! to YMM4 processors) happens here.
//!
//! The core keeps the input's alpha (the layer's shape does not change),
//! so the output alpha always equals the input alpha. The core also
//! works in premultiplied space internally and gives transparent pixels
//! a deterministic colour of 0, so the premultiplied decode here (which
//! drops hidden colour) cannot change visible output.
//!
//! A panic never crosses the boundary: `onmk_channel_kuwahara_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points (`render_region`,
// `render_with_workers`, `Settings::margin`) that the SmartFX checkout
// uses; the FFI only needs `render`, so those are dead code in this
// crate.
#[allow(dead_code)]
#[path = "../../channel_kuwahara_plugin/src/effect.rs"]
mod effect;
// The GPU version the AE plug-in uses; the CPU core stays the reference
// and the fallback (no adapter, small frame, any GPU failure).
mod frame;
#[allow(dead_code)]
#[path = "../../channel_kuwahara_plugin/src/gpu.rs"]
mod gpu;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{
    decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f, is_opaque,
};
use effect::{ColorSpace, Settings, View, Window, MAX_SHARPNESS};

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
/// parameter order: Color Space (popup), Size 1 (R/Y/L), Size 2 (G/Cb/a),
/// Size 3 (B/Cr/b), Size Scale (%), Window (popup), Sharpness, View
/// (popup). The AE plug-in has 8 parameters and no colour parameter.
/// Slot 9 is not in AE: Aspect (%), -100 to 100, 0 for windows as wide
/// as high.
pub const PARAM_COUNT: usize = 9;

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

/// Number of `f64` parameter slots [`onmk_channel_kuwahara_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_channel_kuwahara_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_channel_kuwahara_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The slots are
/// in AE units: sizes in pixels, Size Scale in percent (the core stores
/// it as a fraction; the conversion back is done in f32, as at the AE
/// boundary, so the slot carries the exact AE default 100).
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.space as i32 as f64,
        d.sizes[0] as f64,
        d.sizes[1] as f64,
        d.sizes[2] as f64,
        (d.scale * 100.0) as f64,
        d.window as i32 as f64,
        d.sharpness as f64,
        d.view as i32 as f64,
        (d.aspect * 100.0) as f64,
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; the conversion mirrors the AE boundary
/// (`channel_kuwahara_plugin`'s `settings`): popups go through the
/// core's own `from_popup`, Size Scale is divided by 100 in f32, and
/// Sharpness is clamped to 0..=16 before becoming a `u32`. Range
/// clamping of the sizes and the scale, and non-finite handling, then
/// happen in the core's `Settings::sanitized`, exactly as at the AE
/// boundary. Two AE-boundary details carry over:
///
/// - The AE host scales the sizes by the downsample factor `ds`; this
///   ABI has no downsample — hosts hand over full frames — so the sizes
///   apply unscaled, exactly as in an AE full-resolution render.
/// - The core's `downsample` field is not a parameter; it takes its
///   default (1, 1) here.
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
        space: ColorSpace::from_popup(v[0] as i32),
        sizes: [v[1] as f32, v[2] as f32, v[3] as f32],
        scale: v[4] as f32 / 100.0,
        window: Window::from_popup(v[5] as i32),
        sharpness: (v[6] as i32).clamp(0, MAX_SHARPNESS as i32) as u32,
        view: View::from_popup(v[7] as i32),
        downsample: effect::Downsample::default(),
        aspect: v[8] as f32 / 100.0,
    }
}

/// Run Channel Kuwahara on one frame. See this crate's `README.md` for
/// the full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_channel_kuwahara_process(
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
pub unsafe extern "C" fn onmk_channel_kuwahara_process(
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

/// Validating body of [`onmk_channel_kuwahara_process`].
///
/// # Safety
/// Same contract as [`onmk_channel_kuwahara_process`].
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
    // SAFETY: the caller guarantees the input buffer; the slice ends here.
    let opaque = format == ONMK_FORMAT_BGRA8_PREMULT
        && is_opaque(
            unsafe { slice::from_raw_parts(in_ptr, in_len) },
            in_stride,
            w,
            h,
        );
    // SAFETY: the caller guarantees both buffers (see above); no slice
    // into them is alive here.
    if format == ONMK_FORMAT_BGRA8_PREMULT
        && unsafe {
            ae_gpu::filter_bgra8(in_ptr, in_stride, out_ptr, out_stride, w, h, |gpu, src| {
                frame::record(settings, gpu, src, w, h, opaque)
            })
        }
    {
        return ONMK_OK;
    }
    // SAFETY: lengths and strides validated above; the caller guarantees
    // the buffers are at least this large (see the ABI contract).
    let input = unsafe { slice::from_raw_parts(in_ptr, in_len) };
    // Bytes to bytes without float images, unless the filter works in place
    // or a GPU takes over.
    let apart = {
        let (i, o) = (in_ptr as usize, out_ptr as usize);
        i + in_len <= o || o + out_len <= i
    };
    let on_cpu = settings.window == Window::Square || !ae_gpu::available();
    if format == ONMK_FORMAT_BGRA8_PREMULT && apart && on_cpu {
        // SAFETY: the caller guarantees the output buffer, and the two do not
        // overlap.
        unsafe {
            effect::render_bgra8(
                settings,
                (input, in_stride),
                (w, h),
                opaque,
                (out_ptr, out_stride),
            )
        };
        return ONMK_OK;
    }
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

    /// The default parameter array (AE order, AE units).
    const DEFAULTS: [f64; PARAM_COUNT] = [
        1.0, // Color Space = RGB
        3.0, 6.0, 9.0,   // Size 1 / 2 / 3 (px)
        100.0, // Size Scale (%)
        1.0,   // Window = Square
        4.0,   // Sharpness
        1.0,   // View = Result
        0.0,   // Aspect (%)
    ];

    /// The test-side twin of `settings_from`'s conversion, so the
    /// reference renders below are built from the same slot values
    /// the FFI receives.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            space: ColorSpace::from_popup(slots[0] as i32),
            sizes: [slots[1] as f32, slots[2] as f32, slots[3] as f32],
            scale: slots[4] as f32 / 100.0,
            window: Window::from_popup(slots[5] as i32),
            sharpness: (slots[6] as i32).clamp(0, MAX_SHARPNESS as i32) as u32,
            view: View::from_popup(slots[7] as i32),
            downsample: effect::Downsample::default(),
            aspect: slots[8] as f32 / 100.0,
        }
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// Run the FFI float path on an opaque straight image and return
    /// the raw output floats. The output is premultiplied, which on
    /// opaque input (alpha 1 throughout, and the core keeps alpha)
    /// equals the core's straight output.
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
            onmk_channel_kuwahara_process(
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

    /// One parity case: the defaults with the given slot edits.
    /// Slot indices: 0 Color Space, 1..=3 Sizes, 4 Size Scale,
    /// 5 Window, 6 Sharpness, 7 View.
    fn case(edits: &[(usize, f64)]) -> [f64; PARAM_COUNT] {
        let mut p = DEFAULTS;
        for &(slot, value) in edits {
            p[slot] = value;
        }
        p
    }

    /// The ABI output must equal the core's own `effect::render`
    /// bit-for-bit on the parity fixtures (same images and parameter
    /// sets as scripts/cloud/parity/channelkuwahara.toml), through
    /// both a tight and a padded stride. The fixtures are opaque and
    /// the core keeps the input alpha, so the premultiplied ABI output
    /// is the straight core output there.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        let cases: [(&str, [f64; PARAM_COUNT]); 13] = [
            ("default_3_6_9", case(&[])),
            ("reversed_9_6_3", case(&[(1, 9.0), (2, 6.0), (3, 3.0)])),
            (
                "blue_only_fractional",
                case(&[(1, 0.0), (2, 0.0), (3, 12.7)]),
            ),
            ("scale250_sharp16", case(&[(4, 250.0), (6, 16.0)])),
            ("sharp0", case(&[(6, 0.0), (1, 5.5)])),
            ("view_channel2", case(&[(7, 3.0)])),
            (
                "ycbcr_luma2_chroma12",
                case(&[(0, 2.0), (1, 2.0), (2, 12.0), (3, 12.0)]),
            ),
            ("lab_view_a", case(&[(0, 3.0), (7, 3.0)])),
            ("lab_result", case(&[(0, 3.0), (4, 150.0)])),
            ("circle", case(&[(5, 2.0)])),
            (
                "circle_large_coarse",
                case(&[(5, 2.0), (4, 300.0), (6, 8.0)]),
            ),
            ("anisotropic", case(&[(5, 3.0)])),
            (
                "anisotropic_ycbcr_fractional",
                case(&[(5, 3.0), (0, 2.0), (1, 1.5), (2, 7.3), (3, 9.9)]),
            ),
        ];
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            for (case_name, params) in cases {
                let expected = effect::render(settings_of(&params), &img);
                for pad in [0usize, 64] {
                    let got = ffi_float(&img, &params, pad);
                    ae_gpu::fx::testing::matches(
                        &format!("{name} case {case_name} pad {pad}"),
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
            onmk_channel_kuwahara_process(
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

    /// This effect has no Amount parameter; its identity parameter set
    /// is all sizes 0 (every channel kept, View = Result), under which
    /// the core returns the input unchanged. The BGRA8 path must then
    /// round-trip opaque input byte-for-byte.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let identity = case(&[(1, 0.0), (2, 0.0), (3, 0.0)]);
        let (code, got) = run_bgra8(&bytes, w, h, &identity);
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
    /// bit-for-bit. The core keeps the input alpha, so the output
    /// alpha is 1/2 throughout and the comparison is against
    /// premult(core output).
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

    /// Rows with padding, of which the last one has none, give the bytes of
    /// rows without; the padding of the output is left alone.
    #[test]
    fn padded_rows_match_tight_rows() {
        let run = |input: &[u8], (i, o): (usize, usize), w: usize, h: usize, p: &[f64]| {
            let mut out = vec![0xAB; o * (h - 1) + w * 4];
            // SAFETY: the buffers end with the last row's pixels.
            let code = unsafe {
                onmk_channel_kuwahara_process(
                    input.as_ptr(),
                    i as i32,
                    out.as_mut_ptr(),
                    o as i32,
                    w as i32,
                    h as i32,
                    ONMK_FORMAT_BGRA8_PREMULT,
                    p.as_ptr(),
                    p.len(),
                )
            };
            assert_eq!(code, ONMK_OK);
            out
        };
        for (w, h) in [(1, 1), (1, 7), (41, 4), (7, 90), (700, 301)] {
            let row = w * 4;
            let input: Vec<u8> = (0..row * h).map(|i| (i * 31 + i / 251) as u8).collect();
            for params in [[1.0, 3.0], [2.0, 0.0], [3.0, 2.0]] {
                let tight = run(&input, (row, row), w, h, &params);
                for (i, o) in [(row, row + 4), (row + 12, row), (row + 1, 3 * row + 7)] {
                    let mut padded = vec![0x5C; i * (h - 1) + row];
                    for (d, s) in padded.chunks_mut(i).zip(input.chunks(row)) {
                        d[..row].copy_from_slice(s);
                    }
                    let mut want = vec![0xAB; o * (h - 1) + row];
                    for (d, s) in want.chunks_mut(o).zip(tight.chunks(row)) {
                        d[..row].copy_from_slice(s);
                    }
                    assert!(
                        run(&padded, (i, o), w, h, &params) == want,
                        "{w}x{h} {i} {o}"
                    );
                }
            }
        }
    }

    #[test]
    fn parameter_defaults_and_errors() {
        assert_eq!(onmk_abi_version(), 1);
        assert_eq!(onmk_channel_kuwahara_param_count(), PARAM_COUNT);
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
                onmk_channel_kuwahara_process(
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
        // Here the leading slot carries Color Space = YCbCr: the output
        // must equal the full-length array with the same leading value,
        // and differ from the defaults run.
        let lead = case(&[(0, 2.0)]);
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "YCbCr output differs from RGB");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_channel_kuwahara_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
