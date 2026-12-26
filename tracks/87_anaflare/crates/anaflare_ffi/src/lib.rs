//! Anaflare for non-AE hosts: a small, stable C ABI around the
//! same `effect.rs` that the After Effects plug-in
//! (`anaflare_plugin`) and the native preview (`anaflare_preview`)
//! compile. The first consumer is the YMM4 video-effect plug-in
//! in `tracks/87_anaflare/ymm4/`; the ABI is documented in this
//! crate's `README.md`. The shape mirrors `spectral_ffi`
//! (Track 16), `xdog_ffi` (Track 49) and `sikiiti_ffi`
//! (Track 38) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function
//! of (image, parameters), so the ABI needs no instance handle
//! and is safe to call from any thread, including concurrently.
//! All pixel-format conversion (premultiplied BGRA8 / RGBA32F,
//! as Direct2D hands frames to YMM4 processors) happens here.
//!
//! A panic never crosses the boundary: `onmk_anaflare_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_region`, `render_with_workers`) that the plug-in and
// preview use; the FFI only needs `render`, so the rest is dead
// code in this crate.
#[allow(dead_code)]
#[path = "../../anaflare_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::Settings;

/// ABI version returned by [`onmk_abi_version`]. Bump on any
/// breaking change to the exported signatures or the
/// format/status constants.
pub const ONMK_ABI_VERSION: u32 = 1;

/// Pixel format: 8-bit BGRA, premultiplied alpha, 4 bytes per
/// pixel. This is Direct2D's `B8G8R8A8_UNorm` with premultiplied
/// alpha mode.
pub const ONMK_FORMAT_BGRA8_PREMULT: i32 = 0;
/// Pixel format: 32-bit float RGBA, premultiplied alpha,
/// 16 bytes per pixel. Direct2D's `R32G32B32A32_Float` with
/// premultiplied alpha mode.
pub const ONMK_FORMAT_RGBA32F_PREMULT: i32 = 1;

/// Success.
pub const ONMK_OK: i32 = 0;
/// A required pointer (image in/out) was null.
pub const ONMK_ERR_NULL_POINTER: i32 = -1;
/// Width/height out of range.
pub const ONMK_ERR_BAD_DIMENSIONS: i32 = -2;
/// Unknown pixel-format value.
pub const ONMK_ERR_BAD_FORMAT: i32 = -3;
/// Stride too small for the width/format, or (float format) not
/// a multiple of 4 bytes.
pub const ONMK_ERR_BAD_STRIDE: i32 = -4;
/// The effect panicked; the output buffer contents are
/// unspecified.
pub const ONMK_ERR_PANIC: i32 = -100;

/// Number of `f64` slots in the flat parameter array, in the AE
/// plug-in's parameter order: Threshold (percent), Intensity
/// (percent), Streak Length (percent), Streak Intensity
/// (percent), Ghost Intensity (percent), Squeeze (percent),
/// Sources (integer count, carried as f64).
/// (7 AE parameters, 7 f64 slots — no colour parameters.)
pub const PARAM_COUNT: usize = 7;

/// Largest width/height accepted (YMM4's own bitmap limit is
/// 8192-ish; this is a sanity bound against garbage inputs, not
/// a product limit).
const MAX_DIMENSION: i32 = 1 << 15;

/// YMM4 renders one frame per call and has no Multi-Frame
/// Rendering, so unlike the AE build (where concurrent MFR frames
/// share the cores through the kit's render slots) the FFI build
/// lets the effect core use every CPU thread, whatever per-call cap
/// the effect passes. Kit output is bit-identical for any worker count, so
/// this changes speed only, never pixels.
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

/// Number of `f64` parameter slots [`onmk_anaflare_process`]
/// understands. Hosts pass their values in the AE plug-in's
/// parameter order and may pass fewer (the rest take the
/// plug-in defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_anaflare_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_anaflare_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's
/// own `Settings::default` so the two can never drift apart.
/// Percent parameters are carried in AE units (percent), as at
/// the AE boundary, snapped to the whole percent the AE
/// plug-in registers (see [`pct_default`]).
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        pct_default(d.threshold),
        pct_default(d.intensity),
        pct_default(d.streak_len),
        pct_default(d.streak_intensity),
        pct_default(d.ghost_intensity),
        pct_default(d.squeeze),
        d.sources as f64,
    ]
}

/// The host-side default for a core fraction: the whole
/// percent, snapped from the f32-widened product — the same
/// value the AE plug-in registers as its slider default
/// (`anaflare_plugin`'s `pct_default`), so a host passing the
/// defaults gets exactly `Settings::default()` back out of
/// [`settings_from`]. (0.55f32 as f64 * 100 is
/// 55.000001192092896; the snap is the Track 67 lesson.)
fn pct_default(v: f32) -> f64 {
    (v as f64 * 100.0).round()
}

/// Build the core settings from the flat parameter array.
/// Missing entries (short array or null pointer) fall back to
/// the AE plug-in defaults; range clamping and non-finite
/// handling happen in the core's `Settings::sanitized`, exactly
/// as at the AE boundary. Percent slots are converted to the
/// core's fractions and Sources is truncated to an integer,
/// mirroring the AE plug-in's `settings()`.
fn settings_from(params: *const f64, params_len: usize) -> Settings {
    let mut v = default_slots();
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to
        // `params_len` readable f64 values; we read at most
        // PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    Settings {
        threshold: (v[0] / 100.0) as f32,
        intensity: (v[1] / 100.0) as f32,
        streak_len: (v[2] / 100.0) as f32,
        streak_intensity: (v[3] / 100.0) as f32,
        ghost_intensity: (v[4] / 100.0) as f32,
        squeeze: (v[5] / 100.0) as f32,
        sources: v[6] as i32,
    }
}

/// Run Anaflare on one frame. See this crate's `README.md` for
/// the full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_anaflare_process(
///     const uint8_t* in_ptr, int32_t in_stride,
///     uint8_t* out_ptr, int32_t out_stride,
///     int32_t width, int32_t height, int32_t format,
///     const double* params, size_t params_len);
/// ```
/// Strides are in bytes and may exceed the tight row size
/// (padding is skipped). `in_ptr` and `out_ptr` may be the same
/// buffer (in-place). `params` may be null, in which case every
/// parameter takes its default.
///
/// # Safety
/// The caller must guarantee: `in_ptr`/`out_ptr` point to
/// buffers of at least `stride * (height - 1) + width *
/// bytes_per_pixel` bytes with the given strides, valid for
/// reads/writes respectively for the duration of the call;
/// `params`, when non-null, points to `params_len` readable
/// `f64` values. The function is re-entrant and thread-safe.
#[no_mangle]
pub unsafe extern "C" fn onmk_anaflare_process(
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
        // guarantees documented above; all validation happens
        // before any dereference beyond those guarantees.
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

/// Validating body of [`onmk_anaflare_process`].
///
/// # Safety
/// Same contract as [`onmk_anaflare_process`].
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
    // SAFETY: lengths and strides validated above; the caller
    // guarantees the buffers are at least this large (see the
    // ABI contract).
    let input = unsafe { slice::from_raw_parts(in_ptr, in_len) };
    let settings = settings_from(params, params_len);
    if format == ONMK_FORMAT_BGRA8_PREMULT && in_stride % 4 == 0 && out_stride % 4 == 0 {
        // SAFETY: pixels are byte arrays, and both lengths are
        // multiples of 4.
        let pixels = unsafe { slice::from_raw_parts(in_ptr.cast::<[u8; 4]>(), in_len / 4) };
        let (from, to) = (in_ptr as usize, out_ptr as usize);
        // Two slices may not share memory, even though every
        // pixel is read before it is written.
        let copy = (from < to + out_len && to < from + in_len).then(|| pixels.to_vec());
        let pixels = copy.as_deref().unwrap_or(pixels);
        // SAFETY: same guarantee as the input buffer; `pixels`
        // is elsewhere.
        let out = unsafe { slice::from_raw_parts_mut(out_ptr.cast::<[u8; 4]>(), out_len / 4) };
        effect::render_bgra8(settings, (w, h), pixels, in_stride / 4, out, out_stride / 4);
        return ONMK_OK;
    }
    let decoded = match format {
        ONMK_FORMAT_BGRA8_PREMULT => decode_bgra8(input, in_stride, w, h),
        _ => {
            // SAFETY: in_ptr is 4-byte aligned per the ABI
            // contract for the float format (Direct2D map pitch
            // is 4-byte aligned, and hosts must not pass
            // unaligned buffers); length in f32 units is
            // in_len / 4, exact because strides are multiples
            // of 4.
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

    /// The default parameter array (AE order): Threshold 55 %,
    /// Intensity 100 %, Streak Length 55 %, Streak Intensity
    /// 100 %, Ghost Intensity 100 %, Squeeze 180 %, Sources 5.
    const DEFAULTS: [f64; PARAM_COUNT] = [55.0, 100.0, 55.0, 100.0, 100.0, 180.0, 5.0];

    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            threshold: (slots[0] / 100.0) as f32,
            intensity: (slots[1] / 100.0) as f32,
            streak_len: (slots[2] / 100.0) as f32,
            streak_intensity: (slots[3] / 100.0) as f32,
            ghost_intensity: (slots[4] / 100.0) as f32,
            squeeze: (slots[5] / 100.0) as f32,
            sources: slots[6] as i32,
        }
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// Run the FFI float path on an opaque straight image and
    /// return the decoded straight output (premult round trip
    /// at alpha 1 is exact).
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
            onmk_anaflare_process(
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
    /// bit-for-bit on the parity fixtures (same images and
    /// parameter sets as scripts/cloud/parity/anaflare.toml),
    /// through both a tight and a padded stride.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        let mut streak = DEFAULTS;
        streak[0] = 40.0; // Threshold
        streak[2] = 80.0; // Streak Length
        let mut ghosts = DEFAULTS;
        ghosts[4] = 150.0; // Ghost Intensity
        ghosts[6] = 8.0; // Sources
        let mut hot = DEFAULTS;
        hot[1] = 250.0; // Intensity
        hot[5] = 250.0; // Squeeze
        let cases: [(&str, [f64; PARAM_COUNT]); 4] = [
            ("default", DEFAULTS),
            ("threshold40_streak80", streak),
            ("ghost150_sources8", ghosts),
            ("intensity250_squeeze250", hot),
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
                    assert_eq!(got, expected.pixels, "{name} case {case} pad {pad}");
                }
            }
        }
    }

    /// A frame with a real light in it (black field, white
    /// block), so the flare is nonzero at the defaults.
    fn block_image(w: usize, h: usize) -> Image {
        let mut img = Image::new(w, h, vec![[0.0, 0.0, 0.0, 1.0]; w * h]);
        for y in h / 2 - 4..=h / 2 + 4 {
            for x in w / 4 - 4..=w / 4 + 4 {
                img.pixels[y * w + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        img
    }

    fn run_bgra8(input: &[u8], w: usize, h: usize, params: &[f64]) -> (i32, Vec<u8>) {
        let stride = w * 4;
        let mut buf = input.to_vec();
        let code = unsafe {
            onmk_anaflare_process(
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

    /// Anaflare has an exact identity parameter set (Intensity
    /// 0): the BGRA8 round trip at Intensity 0 is byte-exact for
    /// opaque pixels and for transparent-black pixels (whose
    /// hidden colour the premultiplied format cannot carry).
    #[test]
    fn bgra8_identity_roundtrip_is_exact() {
        let (w, h) = (64, 48);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for i in 0..w * h {
            if i % 3 == 0 {
                bytes.extend_from_slice(&[0, 0, 0, 0]); // transparent black
            } else {
                bytes.extend_from_slice(&[(i % 251) as u8, (i % 241) as u8, (i % 231) as u8, 255]);
            }
        }
        let mut identity = DEFAULTS;
        identity[1] = 0.0; // Intensity
        let (code, out) = run_bgra8(&bytes, w, h, &identity);
        assert_eq!(code, ONMK_OK);
        assert_eq!(out, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on
    /// opaque input: both decode to the same f32 image, so both
    /// encode the same core output (at alpha 1 the
    /// premultiplication is the identity). Note the core output
    /// can exceed 1.0 (additive flare); both paths clamp through
    /// the same `to_u8`, so they still agree byte-for-byte.
    #[test]
    fn bgra8_matches_float_path_on_opaque_input() {
        let (w, h) = (200, 120);
        let img = block_image(w, h);
        let params = DEFAULTS;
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

    /// Premultiplied round trip at alpha 1/2 (a power of two, so
    /// the divide/multiply are exact): feeding premultiplied
    /// data must yield the premultiplication of the core's
    /// straight output, bit-for-bit. Anaflare passes alpha
    /// through and computes the flare from the straight colours,
    /// which the a = 1/2 decode recovers exactly.
    #[test]
    fn float_premult_roundtrip_at_half_alpha_is_exact() {
        let (w, h) = (200, 120);
        let mut img = block_image(w, h);
        for px in img.pixels.iter_mut() {
            px[3] = 0.5;
        }
        let params = DEFAULTS;
        let expected = effect::render(settings_of(&params), &img);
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
        assert_eq!(onmk_anaflare_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), DEFAULTS, "defaults derive from Settings");
        let (w, h) = (200, 120);
        let img = block_image(w, h);
        // Null params -> all defaults; must equal the default
        // float run.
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
                onmk_anaflare_process(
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
        // default. Intensity 0 in slot 1 makes the render the
        // identity, which must differ from the default render
        // (the block image has a real flare at the defaults).
        let mut lead = DEFAULTS;
        lead[1] = 0.0; // Intensity only, rest default
        let out_short = run(lead.as_ptr(), 2);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Intensity 0 must change the output");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_anaflare_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
