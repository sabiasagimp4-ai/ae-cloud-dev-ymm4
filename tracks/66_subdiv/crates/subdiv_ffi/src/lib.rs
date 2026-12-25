//! Sa_subdiv for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`subdiv_plugin`) and
//! the native preview (`subdiv_preview`) compile. The first consumer
//! is the YMM4 video-effect plug-in in `tracks/66_subdiv/ymm4/`; the
//! ABI is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16), `xdog_ffi` (Track 49) and
//! `hexpixel_ffi` (Track 45) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is
//! safe to call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! The root lattice is anchored to the frame's top-left corner here:
//! the ABI passes whole frames, so the FFI output is
//! `effect::render` of the full frame, bit for bit. The AE host
//! anchors the lattice to LAYER coordinates so partial checkouts
//! agree with the full render; a trimmed layer in AE can therefore
//! sit at a different lattice phase than the same picture here (see
//! the README).
//!
//! A panic never crosses the boundary: `onmk_subdiv_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_rect`, and `render_with_workers` under cfg(test)) —
// the region renders the SmartFX checkout uses; the FFI only
// needs `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../subdiv_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{
    DetailFrom, OutputMode, Settings, BORDER_MAX, CELL_FLOOR, CELL_MAX, DEPTH_MAX, DEPTH_MIN,
    GAP_MAX, THRESH_SCALE,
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
/// plug-in's parameter order: Detail From (popup, 1-based),
/// Threshold (%), Min Cell, Depth, Output (popup, 1-based),
/// Border Width (px), Border Color (R, G, B as three slots),
/// Gap (px), Amount (%). The AE plug-in has 9 parameters; the
/// colour expands to three slots, so 11.
pub const PARAM_COUNT: usize = 11;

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

/// Number of `f64` parameter slots [`onmk_subdiv_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_subdiv_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_subdiv_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The slots
/// are in AE units: the popups as their 1-based values, Threshold
/// and Amount at percent scale, the colour as normalized RGB.
/// The core is f64 end-to-end (Threshold's internal standard
/// deviation included), so no f32 widening is involved: Threshold's
/// default is the AE plug-in's own expression,
/// `0.08 / 0.5 * 100 = 16` exactly.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.from.popup() as f64,
        d.threshold / THRESH_SCALE * 100.0,
        d.min_cell as f64,
        d.depth as f64,
        d.output.popup() as f64,
        d.border,
        d.border_rgb[0],
        d.border_rgb[1],
        d.border_rgb[2],
        d.gap,
        d.amount * 100.0,
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; the unit conversion mirrors the AE boundary
/// (`subdiv_plugin`'s `settings`, the original's `sa_read_params`)
/// at full resolution:
///
/// - Threshold is a percentage on the UI and a standard deviation
///   inside: clamp the fraction to 0..1 first, then scale by
///   [`THRESH_SCALE`] (the original's order).
/// - Min Cell and Depth are integer sliders at the AE boundary:
///   truncated toward zero here, then clamped. Min Cell's clamp is
///   the post-downsample range (floor [`CELL_FLOOR`], not the
///   slider minimum 4), exactly as at the AE boundary and in the
///   core's `Settings::sanitized`.
/// - Border Width and Gap are clamped to their valid ranges.
/// - The AE host scales Min Cell, Border Width and Gap by the
///   downsample factor `ds`; this ABI has no downsample — hosts
///   hand over full frames — so the values apply unscaled, exactly
///   as in an AE full-resolution render. Depth is a count and is
///   not scaled at the AE boundary either.
/// - Range clamping and non-finite handling then happen again in
///   the core's `Settings::sanitized`, exactly as at the AE boundary.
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
        from: DetailFrom::from_popup(v[0] as i32),
        threshold: (v[1] / 100.0).clamp(0.0, 1.0) * THRESH_SCALE,
        min_cell: (v[2] as i32).clamp(CELL_FLOOR, CELL_MAX),
        depth: (v[3] as i32).clamp(DEPTH_MIN, DEPTH_MAX),
        output: OutputMode::from_popup(v[4] as i32),
        border: v[5].clamp(0.0, BORDER_MAX),
        border_rgb: [v[6], v[7], v[8]],
        gap: v[9].clamp(0.0, GAP_MAX),
        amount: (v[10] / 100.0).clamp(0.0, 1.0),
    }
}

/// Run Sa_subdiv on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_subdiv_process(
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
pub unsafe extern "C" fn onmk_subdiv_process(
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

/// Validating body of [`onmk_subdiv_process`].
///
/// # Safety
/// Same contract as [`onmk_subdiv_process`].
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
    let (from, to) = (in_ptr as usize, out_ptr as usize);
    let apart = from + in_len <= to || to + out_len <= from;
    if format == ONMK_FORMAT_BGRA8_PREMULT && apart {
        // SAFETY: same guarantee as the input buffer, which it does not touch.
        let output = unsafe { slice::from_raw_parts_mut(out_ptr, out_len) };
        effect::render_bgra8(settings, input, in_stride, output, out_stride, (w, h));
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
        [
            1.0,   // Detail From (popup: 1 = Luminance)
            16.0,  // Threshold (%)
            6.0,   // Min Cell (px)
            4.0,   // Depth
            2.0,   // Output (popup: 2 = Outlined)
            1.0,   // Border Width (px)
            0.0,   // Border Color R
            0.0,   // Border Color G
            0.0,   // Border Color B
            0.0,   // Gap (px)
            100.0, // Amount (%)
        ]
    }

    /// The test-side twin of `settings_from`'s conversion, so the
    /// reference renders below are built from the same slot values
    /// the FFI receives.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            from: DetailFrom::from_popup(slots[0] as i32),
            threshold: (slots[1] / 100.0).clamp(0.0, 1.0) * THRESH_SCALE,
            min_cell: (slots[2] as i32).clamp(CELL_FLOOR, CELL_MAX),
            depth: (slots[3] as i32).clamp(DEPTH_MIN, DEPTH_MAX),
            output: OutputMode::from_popup(slots[4] as i32),
            border: slots[5].clamp(0.0, BORDER_MAX),
            border_rgb: [slots[6], slots[7], slots[8]],
            gap: slots[9].clamp(0.0, GAP_MAX),
            amount: (slots[10] / 100.0).clamp(0.0, 1.0),
        }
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
    /// it is the premultiplication of it (Subdiv computes its output
    /// alpha itself — a leaf's mean alpha times the gap/border shape
    /// coverage — so with a Gap or in Wireframe mode the output
    /// alpha drops below 1 even on opaque input).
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
            onmk_subdiv_process(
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
    fn case(edits: &[(usize, f64)]) -> [f64; PARAM_COUNT] {
        let mut p = defaults();
        for &(slot, value) in edits {
            p[slot] = value;
        }
        p
    }

    /// The ABI output must equal the core's own `effect::render`
    /// bit-for-bit on the parity fixtures (same images and parameter
    /// sets as scripts/cloud/parity/subdiv.toml), through both a
    /// tight and a padded stride. The comparison is in premultiplied
    /// space, the FFI's output format.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // Slot indices: 0 Detail From, 1 Threshold, 2 Min Cell,
        // 3 Depth, 4 Output, 5 Border Width, 6..=8 Border Color,
        // 9 Gap, 10 Amount.
        let cases: [(&str, [f64; PARAM_COUNT]); 12] = [
            ("default", case(&[])),
            ("flat", case(&[(4, 1.0)])),
            (
                "wire_red",
                case(&[(4, 3.0), (5, 2.5), (6, 1.0), (7, 0.0), (8, 0.0)]),
            ),
            ("grid_gap", case(&[(4, 4.0), (9, 3.0), (5, 1.5)])),
            ("sat_detail", case(&[(0, 2.0)])),
            ("alpha_detail", case(&[(0, 3.0)])),
            ("amount50", case(&[(10, 50.0)])),
            ("deep_small", case(&[(2, 4.0), (3, 6.0)])),
            ("coarse", case(&[(2, 32.0), (3, 2.0), (1, 4.0)])),
            ("thresh_hi", case(&[(1, 50.0)])),
            ("cell64_depth6", case(&[(2, 64.0), (3, 6.0)])),
            (
                "gap_blue",
                case(&[(9, 6.0), (10, 70.0), (5, 3.0), (6, 0.0), (7, 0.0), (8, 1.0)]),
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
                // The FFI writes premultiplied data; compare against
                // the premultiplication of the core's straight output
                // (identical to it wherever the output alpha is 1).
                let expected_premult: Vec<[f32; 4]> = expected
                    .pixels
                    .iter()
                    .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
                    .collect();
                for pad in [0usize, 64] {
                    let got = ffi_float(&img, &params, pad);
                    assert_eq!(got, expected_premult, "{name} case {case_name} pad {pad}");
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
            onmk_subdiv_process(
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

    /// Amount 0 is Subdiv's exact identity parameter set (the core
    /// cross-fades toward the untouched original in premultiplied
    /// space — pinned by the core's own `amount_zero_is_a_verbatim_copy`
    /// test), so the BGRA8 path must round-trip opaque input
    /// byte-for-byte under it.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let (code, got) = run_bgra8(&bytes, w, h, &case(&[(10, 0.0)]));
        assert_eq!(code, ONMK_OK);
        assert_eq!(got, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on opaque
    /// input: both decode to the same f32 image, so both encode the
    /// same core output (at alpha 1 the premultiplication is the
    /// identity). The second case is Wireframe mode, whose output
    /// alpha is below 1 across most of the frame — the agreement
    /// must hold through the premultiplied encode too.
    #[test]
    fn bgra8_matches_float_path_on_opaque_input() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        for params in [
            defaults(),
            // Wireframe with a red border (the parity wire_red case).
            case(&[(4, 3.0), (5, 2.5), (6, 1.0), (7, 0.0), (8, 0.0)]),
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
    /// not the input: Subdiv computes its output alpha itself (leaf
    /// mean alpha times shape coverage, blended with the original by
    /// Amount), so the output is the subdivided picture, not the
    /// input itself.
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
        assert_eq!(onmk_subdiv_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), defaults(), "defaults derive from Settings");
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
                onmk_subdiv_process(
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
        let dflt = defaults();
        let out_null = run(std::ptr::null(), 0);
        let out_full = run(dflt.as_ptr(), PARAM_COUNT);
        assert_eq!(out_null, out_full);
        // A short array fills only the leading slots; the rest default.
        // Here the leading slots carry Min Cell = 32 (slot 2, so the
        // short array has length 3): the output must equal the
        // full-length array with the same leading values, and differ
        // from the defaults run.
        let lead = case(&[(2, 32.0)]);
        let out_short = run(lead.as_ptr(), 3);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(
            out_short, out_full,
            "cell 32 subdivides differently from cell 6"
        );
        // Extra values are ignored.
        let mut extra = dflt.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_subdiv_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
