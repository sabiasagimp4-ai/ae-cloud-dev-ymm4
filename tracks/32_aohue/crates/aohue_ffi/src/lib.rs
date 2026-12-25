//! AoHue for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`aohue_plugin`) and the
//! native preview (`aohue_preview`) compile. The first consumer is the
//! YMM4 video-effect plug-in in `tracks/32_aohue/ymm4/`; the ABI is
//! documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is safe to
//! call from any thread, including concurrently. All pixel-format
//! conversion (premultiplied BGRA8 / RGBA32F, as Direct2D hands frames to
//! YMM4 processors) happens here.
//!
//! A panic never crosses the boundary: `onmk_aohue_process` catches
//! unwinds and reports `ONMK_ERR_PANIC`.
//!
//! Alpha note: the core treats the input alpha as a *validity plane* —
//! the line/cavity fields are validity-weighted averages over straight
//! colour, so a fully transparent pixel's hidden colour never feeds the
//! mask (its weight is 0), and the composite passes alpha-0 pixels
//! through verbatim. Through this premultiplied ABI the hidden colour
//! itself is unrecoverable and decodes as 0; in Composite mode an
//! alpha-0 pixel's output is premultiplied by 0 either way, so the only
//! place the loss can surface is the `Lines` / `Lines Inverted` debug
//! modes, whose RGB is the mask (a function of the validity-weighted
//! field, recovered exactly) — the mask value at a transparent pixel
//! can therefore match AE only where AE's own field also ignores the
//! hidden colour, which it does by construction. Visible pixels
//! (alpha > 0) decode exactly.

// `effect.rs` also carries the AE-facing entry points (`render_region`,
// `render_with_workers`) that the SmartFX checkout uses; the FFI only
// needs `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../aohue_plugin/src/effect.rs"]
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
use effect::{
    OutputMode, Settings, MAX_AMOUNT, MAX_CONTRAST, MAX_RADIUS, MIN_AMOUNT, MIN_CONTRAST,
    MIN_RADIUS,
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
/// parameter order: Amount (%), Radius, Contrast, Output Mode (popup
/// value), Invert Lines (0/1), Line Threshold (%), RGB Encoding (popup
/// value). (7 AE parameters, 7 f64 slots — AoHue has no colour or point
/// parameters to expand.)
pub const PARAM_COUNT: usize = 7;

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

/// Number of `f64` parameter slots [`onmk_aohue_process`] understands.
/// Hosts pass their values in the AE plug-in's parameter order and may
/// pass fewer (the rest take the plug-in defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_aohue_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_aohue_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. Amount and
/// Line Threshold are stored by the core as fractions and exposed by
/// the AE plug-in (and therefore by this ABI) in percent; the popups
/// ride as their 1-based values and the checkbox as 0/1.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.amount as f64 * 100.0,
        d.radius as f64,
        d.contrast as f64,
        d.output_mode as i32 as f64,
        if d.invert_lines { 1.0 } else { 0.0 },
        d.line_threshold as f64 * 100.0,
        if d.linear { 2.0 } else { 1.0 },
    ]
}

/// Build the core settings from the flat parameter array. Missing entries
/// (short array or null pointer) fall back to the AE plug-in defaults.
/// The conversions mirror the AE boundary in `aohue_plugin::settings()`
/// exactly (percent sliders divided by 100 and clamped in f64, then
/// narrowed to f32; popups through the core's own `from_popup`; the
/// encoding popup is `linear` iff its value is 2); range clamping and
/// non-finite handling finish in the core's `Settings::sanitized`,
/// exactly as at the AE boundary. Unlike some tracks there is no
/// downsample factor at the AE boundary either: Radius is in rendered
/// pixels by design, so the ABI loses nothing.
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
        amount: (v[0] / 100.0).clamp(MIN_AMOUNT as f64, MAX_AMOUNT as f64) as f32,
        radius: v[1].clamp(MIN_RADIUS as f64, MAX_RADIUS as f64) as f32,
        contrast: v[2].clamp(MIN_CONTRAST as f64, MAX_CONTRAST as f64) as f32,
        output_mode: OutputMode::from_popup(v[3] as i32),
        invert_lines: v[4] != 0.0,
        line_threshold: (v[5] / 100.0).clamp(0.0, 1.0) as f32,
        linear: v[6] as i32 == 2,
    }
}

/// Run AoHue on one frame. See this crate's `README.md` for the full
/// ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_aohue_process(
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
pub unsafe extern "C" fn onmk_aohue_process(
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

/// Validating body of [`onmk_aohue_process`].
///
/// # Safety
/// Same contract as [`onmk_aohue_process`].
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
    let (in_at, out_at) = (in_ptr as usize, out_ptr as usize);
    let apart = in_at + in_len <= out_at || out_at + out_len <= in_at;
    if format == ONMK_FORMAT_BGRA8_PREMULT && apart {
        // The GPU has declined this frame already.
        // SAFETY: the caller guarantees the buffer; it does not overlap the
        // input.
        let output = unsafe { slice::from_raw_parts_mut(out_ptr, out_len) };
        let size = (w, h);
        if effect::render_opaque_bgra8(settings, input, in_stride, output, out_stride, size) {
            return ONMK_OK;
        }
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

    /// The default parameter array (AE order; popups as their 1-based
    /// values, the checkbox as 0/1). Every default is exact in both
    /// f32 and f64 (100 / 24 / 1 / 1 / 0 / 50 / 1), so no
    /// Track 67-style f32-widening applies here.
    const DEFAULTS: [f64; PARAM_COUNT] = [100.0, 24.0, 1.0, 1.0, 0.0, 50.0, 1.0];

    /// The same slot→Settings conversion as `settings_from`, for
    /// computing the expected core output in the fixture test.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            amount: (slots[0] / 100.0).clamp(MIN_AMOUNT as f64, MAX_AMOUNT as f64) as f32,
            radius: slots[1].clamp(MIN_RADIUS as f64, MAX_RADIUS as f64) as f32,
            contrast: slots[2].clamp(MIN_CONTRAST as f64, MAX_CONTRAST as f64) as f32,
            output_mode: OutputMode::from_popup(slots[3] as i32),
            invert_lines: slots[4] != 0.0,
            line_threshold: (slots[5] / 100.0).clamp(0.0, 1.0) as f32,
            linear: slots[6] as i32 == 2,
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
            onmk_aohue_process(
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
    /// bit-for-bit on the parity fixtures (same images and parameter sets
    /// as scripts/cloud/parity/aohue.toml), through both a tight and a
    /// padded stride.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        let mut amount0 = DEFAULTS;
        amount0[0] = 0.0; // Amount = 0
        let mut strong = DEFAULTS;
        strong[0] = 250.0; // Amount = 250
        strong[1] = 48.0; // Radius = 48
        strong[2] = 2.0; // Contrast = 2
        let mut lines = DEFAULTS;
        lines[3] = 2.0; // Output Mode = Lines
        let mut lines_inverted_invert = DEFAULTS;
        lines_inverted_invert[3] = 3.0; // Output Mode = Lines Inverted
        lines_inverted_invert[4] = 1.0; // Invert Lines = true
        let mut linear = DEFAULTS;
        linear[5] = 20.0; // Line Threshold = 20
        linear[6] = 2.0; // RGB Encoding = Linear sRGB
        let cases: [(&str, [f64; PARAM_COUNT]); 6] = [
            ("default", DEFAULTS),
            ("amount0", amount0),
            ("strong", strong),
            ("lines", lines),
            ("lines_inverted_invert", lines_inverted_invert),
            ("linear", linear),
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
            onmk_aohue_process(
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

    /// In-place BGRA8 with Amount = 0 must return the input bytes exactly:
    /// the core's Amount-0 Composite path returns the sanitized input
    /// verbatim, and for opaque pixels the channel swap, /255 and *255
    /// round trips are lossless.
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
        let mut amount0 = DEFAULTS;
        amount0[0] = 0.0;
        let (code, out) = run_bgra8(&bytes, w, h, &amount0);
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
    /// (AoHue passes the input alpha through, but the comparison is
    /// against premult(core output) as with every track, so it does not
    /// depend on that.)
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

    #[test]
    fn parameter_defaults_and_errors() {
        assert_eq!(onmk_abi_version(), 1);
        assert_eq!(onmk_aohue_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), DEFAULTS, "defaults derive from Settings");
        assert_eq!(
            settings_from(std::ptr::null(), 0),
            Settings::default(),
            "null params give the core defaults exactly"
        );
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
                onmk_aohue_process(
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
        lead[0] = 250.0; // Amount only, rest default
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Amount 250 must change the output");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_aohue_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
