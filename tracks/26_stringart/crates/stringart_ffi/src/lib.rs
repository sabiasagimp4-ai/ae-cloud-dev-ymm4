//! StringArt for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`stringart_plugin`) and
//! the native preview (`stringart_preview`) compile. The first consumer
//! is the YMM4 video-effect plug-in in `tracks/26_stringart/ymm4/`; the
//! ABI is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16) / `xdog_ffi` (Track 49) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is safe
//! to call from any thread, including concurrently. All pixel-format
//! conversion (premultiplied BGRA8 / RGBA32F, as Direct2D hands frames
//! to YMM4 processors) happens here.
//!
//! Position: the greedy thread layout depends on the whole frame in
//! both modes (Full Frame lays pins along the frame's perimeter;
//! Circle places its bounding square by Center / Radius percents of
//! the frame), so the full-frame output of this ABI is the AE
//! full-frame render bit for bit.
//!
//! A panic never crosses the boundary: `onmk_stringart_process` catches
//! unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points (`render_region`,
// `render_with_workers`) that the SmartFX checkout uses; the FFI only
// needs `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../stringart_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{
    decode_bgra8, decode_rgba32f, decode_row_bgra8, encode_bgra8, encode_rgba32f, encode_row_bgra8,
};
use effect::{
    Frame, Mode, Settings, CENTER_MAX, CENTER_MIN, MAX_LINES, MAX_OPACITY, MAX_PINS, MAX_RADIUS,
    MIN_PINS, MIN_RADIUS,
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
/// plug-in's parameter order. StringArt has no colour or point
/// parameters (Center X / Y are independent percent sliders), so the
/// 8 AE parameters map to 8 slots 1:1: Lines, Pins, Opacity, Mix,
/// Center X, Center Y, Radius, Mode.
pub const PARAM_COUNT: usize = 8;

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

/// Number of `f64` parameter slots [`onmk_stringart_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_stringart_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_stringart_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The float
/// fields widen from f32 exactly as the AE host reports them for
/// untouched sliders (Opacity is f32 0.145 widened to
/// 0.14499999582767487, not the f64 nearest to 0.145).
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.lines as f64,
        d.pins as f64,
        d.opacity as f64,
        d.mix as f64,
        d.center_x as f64,
        d.center_y as f64,
        d.radius as f64,
        d.mode as i32 as f64,
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults. The conversions mirror the AE boundary in
/// `stringart_plugin::settings()` exactly: the integer sliders are
/// truncated toward zero and clamped to their valid ranges, the float
/// sliders are clamped in f64 to the AE valid range and then narrowed
/// to f32, and the popup goes through the core's own `from_popup`;
/// non-finite handling then happens in the core's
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
        lines: (v[0] as i32).clamp(0, MAX_LINES as i32) as u32,
        pins: (v[1] as i32).clamp(MIN_PINS as i32, MAX_PINS as i32) as u32,
        opacity: v[2].clamp(0.0, MAX_OPACITY as f64) as f32,
        mix: v[3].clamp(0.0, 100.0) as f32,
        center_x: v[4].clamp(CENTER_MIN as f64, CENTER_MAX as f64) as f32,
        center_y: v[5].clamp(CENTER_MIN as f64, CENTER_MAX as f64) as f32,
        radius: v[6].clamp(MIN_RADIUS as f64, MAX_RADIUS as f64) as f32,
        mode: Mode::from_popup(v[7] as i32),
    }
}

/// Run StringArt on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_stringart_process(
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
pub unsafe extern "C" fn onmk_stringart_process(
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

/// Validating body of [`onmk_stringart_process`].
///
/// # Safety
/// Same contract as [`onmk_stringart_process`].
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
    let (from, to) = (in_ptr as usize, out_ptr as usize);
    let apart = from + in_len <= to || to + out_len <= from;
    let in_place = from == to && in_stride == out_stride;
    if format == ONMK_FORMAT_BGRA8_PREMULT && (apart || in_place) {
        // SAFETY: as the caller guarantees; both frames are apart or the same.
        unsafe { render_bgra8(settings, in_ptr, in_stride, out_ptr, out_stride, w, h) };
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

/// A BGRA8 frame without float images around the effect: rows are decoded
/// where they are needed and encoded as soon as they are done.
///
/// # Safety
/// The buffers must hold `h` rows of `w * 4` bytes at their strides, be
/// readable and writable, and either not overlap or be the same.
unsafe fn render_bgra8(
    settings: Settings,
    in_ptr: *const u8,
    in_stride: usize,
    out_ptr: *mut u8,
    out_stride: usize,
    w: usize,
    h: usize,
) {
    use ae_plugin_kit::parallel;
    let workers = parallel::workers_for(
        w * h,
        parallel::DEFAULT_MIN_ELEMENTS,
        parallel::DEFAULT_MAX_WORKERS,
    );
    // The addresses, for the worker threads.
    let (from, to) = (in_ptr as usize, out_ptr as usize);
    let read = |x: usize, y: usize, row: &mut [[f32; 4]]| {
        // SAFETY: inside the buffer; no reference to these bytes is alive.
        let bytes = unsafe {
            slice::from_raw_parts(
                (from as *const u8).add(y * in_stride + x * 4),
                row.len() * 4,
            )
        };
        decode_row_bgra8(bytes, row);
    };
    let frame = Frame::new(settings, w, h, workers, read);
    let block = frame.block(workers);
    let next = std::sync::atomic::AtomicUsize::new(0);
    ae_plugin_kit::pool::run(workers.min(h.div_ceil(block)), &|_| {
        let mut row = vec![[0.0f32; 4]; w];
        loop {
            let y0 = next.fetch_add(block, std::sync::atomic::Ordering::Relaxed);
            if y0 >= h {
                break;
            }
            let mut renderer = frame.renderer();
            for y in y0..(y0 + block).min(h) {
                // From here on only this row of the input is read, and it
                // before its bytes are written.
                read(0, y, &mut row);
                renderer.row(y, &mut row);
                // SAFETY: inside the buffer; this thread's row.
                let bytes = unsafe {
                    slice::from_raw_parts_mut((to as *mut u8).add(y * out_stride), w * 4)
                };
                encode_row_bgra8(&row, bytes);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::host_pixels::to_u8;
    use ae_plugin_kit::image::Image;
    use std::path::PathBuf;

    /// The default parameter array (AE order). Opacity carries the AE
    /// host's f32-widened default (f32 0.145 as f64), not the f64
    /// nearest to 0.145.
    const DEFAULTS: [f64; PARAM_COUNT] = [
        2400.0,              // Lines
        180.0,               // Pins
        0.14499999582767487, // Opacity (f32 0.145 widened)
        0.0,                 // Mix (%)
        50.0,                // Center X (%)
        50.0,                // Center Y (%)
        100.0,               // Radius (%)
        1.0,                 // Mode = Full Frame
    ];

    /// The test-side twin of `settings_from`, so the reference renders
    /// below are built from the same slot values the FFI receives.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            lines: (slots[0] as i32).clamp(0, MAX_LINES as i32) as u32,
            pins: (slots[1] as i32).clamp(MIN_PINS as i32, MAX_PINS as i32) as u32,
            opacity: slots[2].clamp(0.0, MAX_OPACITY as f64) as f32,
            mix: slots[3].clamp(0.0, 100.0) as f32,
            center_x: slots[4].clamp(CENTER_MIN as f64, CENTER_MAX as f64) as f32,
            center_y: slots[5].clamp(CENTER_MIN as f64, CENTER_MAX as f64) as f32,
            radius: slots[6].clamp(MIN_RADIUS as f64, MAX_RADIUS as f64) as f32,
            mode: Mode::from_popup(slots[7] as i32),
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
            onmk_stringart_process(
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
    /// bit-for-bit on the parity fixtures, through both a tight and a
    /// padded stride. The case list is scripts/cloud/parity/
    /// stringart.toml verbatim (default Full Frame / Circle default /
    /// Circle off / Circle strong / Circle half mix / Full Frame
    /// strong). The core's render cost is set by its fixed internal
    /// resolution, not by the fixture size, so the full-size fixtures
    /// stay affordable.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        let mut default_circle = DEFAULTS;
        default_circle[7] = 2.0; // Mode = Circle
        let mut off_circle = default_circle;
        off_circle[3] = 100.0; // Mix = 100 (identity)
        let mut strong_circle = default_circle;
        strong_circle[0] = 4000.0; // Lines
        strong_circle[1] = 240.0; // Pins
        strong_circle[2] = 0.22; // Opacity
        let mut half_mix_circle = default_circle;
        half_mix_circle[3] = 50.0; // Mix = 50
        let mut fullframe_strong = DEFAULTS;
        fullframe_strong[0] = 4000.0; // Lines
        fullframe_strong[1] = 240.0; // Pins
        fullframe_strong[2] = 0.22; // Opacity
        let cases: [(&str, [f64; PARAM_COUNT]); 6] = [
            ("default", DEFAULTS),
            ("default_circle", default_circle),
            ("off_circle", off_circle),
            ("strong_circle", strong_circle),
            ("half_mix_circle", half_mix_circle),
            ("fullframe_strong", fullframe_strong),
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
            onmk_stringart_process(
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

    /// In-place BGRA8 with Mix = 100 must return the input bytes
    /// exactly: the core's Mix-100 path returns the (finite-sanitized)
    /// input verbatim, and for opaque pixels the channel swap, /255
    /// and *255 round trips are lossless.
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
        let mut off = DEFAULTS;
        off[3] = 100.0; // Mix = 100
        let (code, out) = run_bgra8(&bytes, w, h, &off);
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
    /// bit-for-bit. (StringArt passes the input alpha through, so the
    /// core output's alpha is the input's; the comparison is against
    /// premult(core output) as in the other rollouts.)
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
        assert_eq!(onmk_stringart_param_count(), PARAM_COUNT);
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
                onmk_stringart_process(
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
        lead[0] = 100.0; // Lines = 100 only, rest default
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Lines 100 must change the output");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_stringart_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
