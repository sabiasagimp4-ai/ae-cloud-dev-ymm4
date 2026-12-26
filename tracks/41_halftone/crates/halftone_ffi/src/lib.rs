//! Sa_halftone for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`halftone_plugin`) and the
//! native preview (`halftone_preview`) compile. The first consumer is the
//! YMM4 video-effect plug-in in `tracks/41_halftone/ymm4/`; the ABI is
//! documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16) and `xdog_ffi` (Track 49) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is safe to
//! call from any thread, including concurrently. All pixel-format
//! conversion (premultiplied BGRA8 / RGBA32F, as Direct2D hands frames to
//! YMM4 processors) happens here.
//!
//! Position: the halftone screen is anchored to layer coordinates. This
//! ABI is full-frame only — it has no origin parameter — so the screen
//! anchors to the handed frame's own top-left corner (sample positions
//! are frame coordinate + 0.5, exactly the core's `render` behaviour).
//! A host that crops a region out of a larger layer must hand over the
//! full frame if it wants the AE-side anchoring.
//!
//! A panic never crosses the boundary: `onmk_halftone_process` catches
//! unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points (`render_region`,
// `render_region_at`, `render_with_workers`) that the SmartFX checkout
// uses; the FFI only needs `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../halftone_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_rgba32f, encode_rgba32f};
use effect::{Channel, Settings, Shape};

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
/// parameter order, with each colour expanded to its R, G, B components:
/// Shape (popup value), Cell Size, Screen Angle, Edge Softness,
/// Channel (popup value), Ink Color (R, G, B), Paper Color (R, G, B),
/// Amount. (8 AE parameters, 12 f64 slots.)
pub const PARAM_COUNT: usize = 12;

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

/// Number of `f64` parameter slots [`onmk_halftone_process`] understands.
/// Hosts pass their values in the AE plug-in's parameter order (popups as
/// their 1-based AE values, colours expanded to R, G, B slots) and may
/// pass fewer (the rest take the plug-in defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_halftone_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_halftone_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. Amount is a
/// percent at the AE boundary (the core stores a fraction), so it is
/// scaled by 100 here.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.shape as i32 as f64,
        d.cell as f64,
        d.angle as f64,
        d.soft as f64,
        d.channel as i32 as f64,
        d.ink[0] as f64,
        d.ink[1] as f64,
        d.ink[2] as f64,
        d.paper[0] as f64,
        d.paper[1] as f64,
        d.paper[2] as f64,
        d.amount as f64 * 100.0,
    ]
}

/// Build the core settings from the flat parameter array. Missing entries
/// (short array or null pointer) fall back to the AE plug-in defaults;
/// range clamping and non-finite handling happen in the core's
/// `Settings::sanitized`, exactly as at the AE boundary. Popup slots go
/// through the core's own `from_popup`, so unknown values behave as at
/// the AE boundary (Shape: Dot; Channel: Luminance). Unlike the AE
/// boundary there is no downsample factor here: hosts hand over full
/// frames, so Cell Size and Edge Softness apply unscaled (the AE
/// plug-in's `ds = 1` case).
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
        shape: Shape::from_popup(v[0] as i32),
        cell: v[1] as f32,
        angle: v[2] as f32,
        soft: v[3] as f32,
        channel: Channel::from_popup(v[4] as i32),
        ink: [v[5] as f32, v[6] as f32, v[7] as f32],
        paper: [v[8] as f32, v[9] as f32, v[10] as f32],
        amount: (v[11] / 100.0) as f32,
    }
}

/// Run Sa_halftone on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_halftone_process(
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
pub unsafe extern "C" fn onmk_halftone_process(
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

/// Validating body of [`onmk_halftone_process`].
///
/// # Safety
/// Same contract as [`onmk_halftone_process`].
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
    if format == ONMK_FORMAT_BGRA8_PREMULT {
        // An in-place call reads from a copy: the output is written while
        // the input is still being read.
        let (from, to) = (in_ptr as usize, out_ptr as usize);
        let copy = (from < to + out_len && to < from + in_len).then(|| input.to_vec());
        // SAFETY: same guarantee as the input buffer, which is not read any
        // more if it overlaps.
        let output = unsafe { slice::from_raw_parts_mut(out_ptr, out_len) };
        let input = copy.as_deref().unwrap_or(input);
        effect::render_bgra8(settings, (input, in_stride), (output, out_stride), w, h);
        return ONMK_OK;
    }
    // SAFETY: in_ptr is 4-byte aligned per the ABI contract for the float
    // format (Direct2D map pitch is 4-byte aligned, and hosts must not pass
    // unaligned buffers); length in f32 units is in_len / 4, exact because
    // strides are multiples of 4.
    let floats = unsafe { slice::from_raw_parts(in_ptr.cast::<f32>(), in_len / 4) };
    let rendered = effect::render(settings, &decode_rgba32f(floats, in_stride / 4, w, h));
    // SAFETY: same guarantee and alignment contract as the input buffer.
    let floats = unsafe { slice::from_raw_parts_mut(out_ptr.cast::<f32>(), out_len / 4) };
    encode_rgba32f(&rendered, floats, out_stride / 4);
    ONMK_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::host_pixels::to_u8;
    use ae_plugin_kit::image::Image;
    use std::path::PathBuf;

    /// The default parameter array (AE order, popups as their 1-based
    /// values, colours expanded).
    const DEFAULTS: [f64; PARAM_COUNT] = [
        1.0,  // Shape = Dot
        8.0,  // Cell Size
        45.0, // Screen Angle
        1.0,  // Edge Softness
        1.0,  // Channel = Luminance
        0.0, 0.0, 0.0, // Ink Color = black
        1.0, 1.0, 1.0,   // Paper Color = white
        100.0, // Amount
    ];

    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            shape: Shape::from_popup(slots[0] as i32),
            cell: slots[1] as f32,
            angle: slots[2] as f32,
            soft: slots[3] as f32,
            channel: Channel::from_popup(slots[4] as i32),
            ink: [slots[5] as f32, slots[6] as f32, slots[7] as f32],
            paper: [slots[8] as f32, slots[9] as f32, slots[10] as f32],
            amount: (slots[11] / 100.0) as f32,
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
            onmk_halftone_process(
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
    /// as scripts/cloud/parity/halftone.toml), through both a tight and a
    /// padded stride. One extra case beyond the TOML exercises the colour
    /// slots, which aexlo cannot spell there.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        let mut line = DEFAULTS;
        line[0] = 2.0; // Shape = Line
        let mut cross_angle0 = DEFAULTS;
        cross_angle0[0] = 3.0; // Shape = Cross
        cross_angle0[2] = 0.0; // Screen Angle = 0
        let mut square_bigcell = DEFAULTS;
        square_bigcell[0] = 4.0; // Shape = Square
        square_bigcell[1] = 24.0; // Cell Size = 24
        let mut rgb_mode = DEFAULTS;
        rgb_mode[4] = 2.0; // Channel = RGB
        let mut rgb_line_angle = DEFAULTS;
        rgb_line_angle[4] = 2.0; // Channel = RGB
        rgb_line_angle[0] = 2.0; // Shape = Line
        rgb_line_angle[2] = -30.0; // Screen Angle = -30
        rgb_line_angle[1] = 12.0; // Cell Size = 12
        let mut hard_edge = DEFAULTS;
        hard_edge[3] = 0.0; // Edge Softness = 0
        let mut soft_edge = DEFAULTS;
        soft_edge[3] = 4.0; // Edge Softness = 4
        soft_edge[1] = 16.0; // Cell Size = 16
        let mut amount50 = DEFAULTS;
        amount50[11] = 50.0; // Amount = 50
        let mut amount0 = DEFAULTS;
        amount0[11] = 0.0; // Amount = 0
        let mut min_cell = DEFAULTS;
        min_cell[1] = 1.0; // Cell Size = 1
        min_cell[2] = 15.0; // Screen Angle = 15
        let mut ink_paper_colors = DEFAULTS;
        ink_paper_colors[5] = 0.25; // Ink Color = (0.25, 0.5, 0.75)
        ink_paper_colors[6] = 0.5;
        ink_paper_colors[7] = 0.75;
        ink_paper_colors[8] = 0.9; // Paper Color = (0.9, 0.8, 0.7)
        ink_paper_colors[9] = 0.8;
        ink_paper_colors[10] = 0.7;
        let cases: [(&str, [f64; PARAM_COUNT]); 12] = [
            ("default", DEFAULTS),
            ("line", line),
            ("cross_angle0", cross_angle0),
            ("square_bigcell", square_bigcell),
            ("rgb_mode", rgb_mode),
            ("rgb_line_angle", rgb_line_angle),
            ("hard_edge", hard_edge),
            ("soft_edge", soft_edge),
            ("amount50", amount50),
            ("amount0", amount0),
            ("min_cell", min_cell),
            ("ink_paper_colors", ink_paper_colors),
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

    /// The screen is anchored to the frame's top-left corner: rendering
    /// a frame and rendering a larger frame that contains it (same
    /// top-left) must agree on the overlap, bit-for-bit. This is the
    /// full-frame statement of the layer anchoring the AE side gets
    /// from `render_region_at`; the ABI has no origin parameter, so a
    /// cropped region cannot be re-anchored through it.
    #[test]
    fn screen_anchors_to_frame_origin() {
        let (bw, bh) = (128usize, 96usize);
        let mut pixels = Vec::with_capacity(bw * bh);
        for y in 0..bh {
            for x in 0..bw {
                pixels.push([
                    ((x * 7 + y * 3) % 256) as f32 / 255.0,
                    ((x * 5 + y * 11) % 256) as f32 / 255.0,
                    ((x * 13 + y * 17) % 256) as f32 / 255.0,
                    1.0,
                ]);
            }
        }
        let big = Image::new(bw, bh, pixels);
        let (sw, sh) = (64usize, 48usize);
        let mut small_pixels = Vec::with_capacity(sw * sh);
        for y in 0..sh {
            small_pixels.extend_from_slice(&big.pixels[y * bw..y * bw + sw]);
        }
        let small = Image::new(sw, sh, small_pixels);
        let params = DEFAULTS;
        let big_out = ffi_float(&big, &params, 0);
        let small_out = ffi_float(&small, &params, 0);
        for y in 0..sh {
            assert_eq!(
                &small_out[y * sw..(y + 1) * sw],
                &big_out[y * bw..y * bw + sw],
                "row {y} of the overlap must not depend on the frame size"
            );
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
            onmk_halftone_process(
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
    /// the core's Amount-0 path is the identity, and for opaque pixels the
    /// channel swap, /255 and *255 round trips are lossless.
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
        off[11] = 0.0;
        let (code, out) = run_bgra8(&bytes, w, h, &off);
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
    /// (Halftone never changes alpha — the output alpha is the input
    /// alpha — and its straight colour is a function of the recovered
    /// straight input, so the comparison is premult(core output).)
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
        assert_eq!(onmk_halftone_param_count(), PARAM_COUNT);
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
                onmk_halftone_process(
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
        lead[1] = 24.0; // Cell Size only, rest default
        let out_short = run(lead.as_ptr(), 2);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Cell Size 24 must change the output");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_halftone_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
