//! Sa_attractor for non-AE hosts: a small, stable C ABI around the
//! same `effect.rs` that the After Effects plug-in
//! (`attractor_plugin`) and the native preview (`attractor_preview`)
//! compile. The first consumer is the YMM4 video-effect plug-in in
//! `tracks/67_attractor/ymm4/`; the ABI is documented in this crate's
//! `README.md`. The shape mirrors `spectral_ffi` (Track 16),
//! `xdog_ffi` (Track 49) and `swirl_ffi` (Track 42) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is
//! safe to call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! Attractor is a full-frame flow warp: the AE host's partial
//! checkouts (layer-coordinate `render_rect` with the reach margin)
//! have no counterpart here — the FFI output is `effect::render` of
//! the full frame, bit for bit. The core `Settings` centre is `None`
//! for "the image centre"; the ABI always carries an explicit centre
//! in pixels, and the slot default materialises the frame centre for
//! the frame being processed, which the core resolves `None` to as
//! well.
//!
//! One AE-host subtlety is baked into the defaults: an untouched
//! float slider's default arrives through `PF_FloatSliderDef`'s
//! `dephault` field, which is f32 while the value is f64, so the
//! default the host actually delivers is the f32 default widened
//! back to f64. Of Attractor's defaults only C (-1.2) is not exactly
//! representable in f32 — it arrives as -1.2000000476837158. The
//! slot defaults reproduce that (see `host_default`), exactly as the
//! native preview models it, so a null-params run renders what an
//! untouched AE effect renders, bit for bit.
//!
//! A panic never crosses the boundary: `onmk_attractor_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_rect`, the layer-coordinate renders the SmartFX checkout
// uses, and `checkout_margin`); the FFI only needs `render`, so
// those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../attractor_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{
    Kind, Modulate, Output, Settings, SCALE_FLOOR, SCALE_MAX, STEPS_MAX, STEPS_MIN, STEP_MAX,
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
/// plug-in's parameter order: Attractor (popup, 1-based), A, B, C, D,
/// Center (X, Y as two slots, in frame pixels), Scale (px/unit),
/// Rotate Flow (degrees), Steps, Step Size (px), Modulate By (popup,
/// 1-based), Modulation (%), Output (popup, 1-based), Amount (%).
/// The AE plug-in has 14 parameters; the point expands to two slots,
/// so 15.
pub const PARAM_COUNT: usize = 15;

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

/// Number of `f64` parameter slots [`onmk_attractor_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_attractor_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_attractor_param_count() -> usize {
    PARAM_COUNT
}

/// The default a host actually delivers for an untouched float
/// slider: `PF_FloatSliderDef`'s `dephault` field is PF_FpShort
/// (f32) while the value is PF_FpLong (f64), so a freshly applied
/// effect runs with the f32 default widened back to f64 — for C
/// that is -1.2000000476837158, not -1.2. A value set explicitly is
/// stored as an exact f64. The native preview models the same rule
/// (its own `host_default`); of Attractor's float defaults only C
/// is not exactly representable in f32, the rest pass through
/// unchanged.
fn host_default(v: f64) -> f64 {
    (v as f32) as f64
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The slots
/// are in AE units: popups as their 1-based values, the centre in
/// frame pixels, Rotate Flow in degrees, Modulation and Amount in
/// percent. The float-slider defaults pass through
/// [`host_default`], so the array carries what the AE host delivers
/// for an untouched effect — C is -1.2000000476837158, not -1.2.
/// The core's default centre is `None` ("the image centre"), so the
/// centre slots materialise it for the frame being processed:
/// `(width / 2, height / 2)`, which the core resolves `None` to as
/// well — the renders are identical.
fn default_slots(width: usize, height: usize) -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.kind.popup() as f64,
        host_default(d.a),
        host_default(d.b),
        host_default(d.c),
        host_default(d.d),
        width as f64 * 0.5,
        height as f64 * 0.5,
        host_default(d.scale),
        // The AE angle parameter's default is 0 degrees.
        0.0,
        d.steps as f64,
        host_default(d.step_size),
        d.modulate.popup() as f64,
        host_default(d.modulation * 100.0),
        d.output.popup() as f64,
        host_default(d.amount * 100.0),
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; the conversion mirrors the AE boundary
/// (`attractor_plugin`'s `settings`) at full resolution, and
/// `Settings::sanitized` then applies the same non-finite handling
/// as there. AE-boundary details that carry over:
///
/// - The AE host scales Scale and Step Size by the downsample
///   factor `ds` (one factor, the average of the axes). This ABI has
///   no downsample — hosts hand over full frames — so the values
///   apply unscaled, exactly as in an AE full-resolution render
///   (`ds = 1`). Scale's clamp floor is a quarter of its slider
///   minimum ([`SCALE_FLOOR`]), as in the plug-in.
/// - Steps is a count and is never downsample-scaled, in AE or here.
///   The slot is an f64; the conversion truncates toward zero (the
///   C# side passes integral values), then clamps to the AE range.
/// - A..D are not clamped here: the plug-in does not clamp them on
///   read either (the host's valid range does), and `sanitized`
///   replaces non-finite values with the defaults.
/// - The centre is in frame pixels with the frame's top-left as
///   origin, matching the core's layer coordinates for a frame
///   rendered at origin (0, 0). A non-finite centre falls back to
///   the image centre via `sanitized`, as at the AE boundary.
fn settings_from(params: *const f64, params_len: usize, width: usize, height: usize) -> Settings {
    let mut v = default_slots(width, height);
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to `params_len`
        // readable f64 values; we read at most PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    Settings {
        kind: Kind::from_popup(v[0] as i32),
        a: v[1],
        b: v[2],
        c: v[3],
        d: v[4],
        center: Some((v[5], v[6])),
        scale: v[7].clamp(SCALE_FLOOR, SCALE_MAX),
        rotate: ae_detmath::to_radians(v[8]),
        steps: (v[9] as i32).clamp(STEPS_MIN, STEPS_MAX),
        step_size: v[10].clamp(0.0, STEP_MAX),
        modulate: Modulate::from_popup(v[11] as i32),
        modulation: (v[12] / 100.0).clamp(0.0, 1.0),
        output: Output::from_popup(v[13] as i32),
        amount: (v[14] / 100.0).clamp(0.0, 1.0),
    }
    .sanitized()
}

/// Run Sa_attractor on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_attractor_process(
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
pub unsafe extern "C" fn onmk_attractor_process(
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

/// Validating body of [`onmk_attractor_process`].
///
/// # Safety
/// Same contract as [`onmk_attractor_process`].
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

    /// The default parameter array for a frame of the given size
    /// (AE order, AE units) — what the AE host delivers for an
    /// untouched effect. The C slot is the host default: the f32
    /// `dephault` widened to f64, NOT the f64 literal -1.2. The
    /// centre slots are the frame centre, which is what the core's
    /// `None` centre resolves to.
    fn defaults_for(w: usize, h: usize) -> [f64; PARAM_COUNT] {
        [
            1.0,            // Attractor: De Jong (popup, 1-based)
            -2.0,           // A
            -2.0,           // B
            -1.2f32 as f64, // C — host default (f32 widened)
            2.0,            // D
            w as f64 * 0.5, // Center X (px)
            h as f64 * 0.5, // Center Y (px)
            300.0,          // Scale (px/unit)
            0.0,            // Rotate Flow (degrees)
            24.0,           // Steps
            2.0,            // Step Size (px)
            1.0,            // Modulate By: None (popup, 1-based)
            100.0,          // Modulation (%)
            1.0,            // Output: Warped (popup, 1-based)
            100.0,          // Amount (%)
        ]
    }

    /// The test-side twin of `settings_from`'s conversion, so the
    /// reference renders below are built from the same slot values
    /// the FFI receives.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            kind: Kind::from_popup(slots[0] as i32),
            a: slots[1],
            b: slots[2],
            c: slots[3],
            d: slots[4],
            center: Some((slots[5], slots[6])),
            scale: slots[7].clamp(SCALE_FLOOR, SCALE_MAX),
            rotate: ae_detmath::to_radians(slots[8]),
            steps: (slots[9] as i32).clamp(STEPS_MIN, STEPS_MAX),
            step_size: slots[10].clamp(0.0, STEP_MAX),
            modulate: Modulate::from_popup(slots[11] as i32),
            modulation: (slots[12] / 100.0).clamp(0.0, 1.0),
            output: Output::from_popup(slots[13] as i32),
            amount: (slots[14] / 100.0).clamp(0.0, 1.0),
        }
        .sanitized()
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// Run the FFI float path and return the raw output floats. The
    /// ABI's output is premultiplied, so the raw values are the
    /// premultiplied form of the core's straight output (identical
    /// to it wherever the output alpha is 1).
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
            onmk_attractor_process(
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

    /// One parity case: the host defaults for the fixture size with
    /// the given slot edits (explicitly set values are exact f64,
    /// as at the AE boundary).
    fn case(w: usize, h: usize, edits: &[(usize, f64)]) -> [f64; PARAM_COUNT] {
        let mut p = defaults_for(w, h);
        for &(slot, value) in edits {
            p[slot] = value;
        }
        p
    }

    /// Premultiply a straight image the way `encode_rgba32f` does
    /// (one f32 multiply per channel). FFI output lives in
    /// premultiplied space, so fixture comparisons happen there:
    /// Attractor's Warped/Streaks outputs sample the transparent
    /// surround past the frame edges, where the output alpha drops
    /// below 1 even on opaque input, and the straight and
    /// premultiplied forms genuinely differ.
    fn premult(img: &Image) -> Vec<[f32; 4]> {
        img.pixels
            .iter()
            .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
            .collect()
    }

    /// The ABI output must equal the core's own `effect::render`
    /// bit-for-bit on the parity fixtures (same images and parameter
    /// sets as scripts/cloud/parity/attractor.toml), through both a
    /// tight and a padded stride. The comparison is in premultiplied
    /// space (see `premult`). Unedited slots carry the host defaults
    /// — including C's f32 widening — exactly as the parity TOML's
    /// preview side does.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // Slot indices: 0 Attractor, 1 A, 2 B, 3 C, 4 D, 5 Center X,
        // 6 Center Y, 7 Scale, 8 Rotate Flow, 9 Steps, 10 Step Size,
        // 11 Modulate By, 12 Modulation, 13 Output, 14 Amount.
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            let (w, h) = (img.width, img.height);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            let cases: [(&str, [f64; PARAM_COUNT]); 13] = [
                ("default", case(w, h, &[])),
                (
                    "clifford",
                    case(w, h, &[(0, 2.0), (1, -1.7), (2, 1.3), (3, -0.6), (4, 1.9)]),
                ),
                ("svensson", case(w, h, &[(0, 3.0)])),
                (
                    "dream",
                    case(w, h, &[(0, 4.0), (1, 0.8), (2, -2.4), (3, 1.1), (4, -0.9)]),
                ),
                ("streaks", case(w, h, &[(13, 2.0), (9, 60.0), (10, 3.0)])),
                ("field", case(w, h, &[(13, 3.0), (8, 45.0)])),
                ("displace", case(w, h, &[(13, 4.0), (9, 40.0)])),
                ("rotate90", case(w, h, &[(8, 90.0)])),
                (
                    "center_off",
                    case(w, h, &[(5, 480.0), (6, 270.0), (7, 200.0)]),
                ),
                ("mod_bright", case(w, h, &[(11, 2.0), (12, 60.0)])),
                ("mod_alpha", case(w, h, &[(11, 5.0), (12, 80.0), (13, 2.0)])),
                ("strong", case(w, h, &[(9, 120.0), (10, 4.0), (7, 120.0)])),
                ("amount50", case(w, h, &[(14, 50.0)])),
            ];
            for (case_name, params) in cases {
                let expected = premult(&effect::render(settings_of(&params), &img));
                for pad in [0usize, 64] {
                    let got = ffi_float(&img, &params, pad);
                    assert_eq!(got, expected, "{name} case {case_name} pad {pad}");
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
            onmk_attractor_process(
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

    /// Amount 0 is Attractor's exact identity parameter (the core
    /// blends the untouched original in premultiplied space), so the
    /// BGRA8 path must round-trip opaque input byte-for-byte under it.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let params = case(w, h, &[(14, 0.0)]);
        let (code, got) = run_bgra8(&bytes, w, h, &params);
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
        for params in [
            defaults_for(w, h),
            // Clifford with explicit constants and a streak output.
            case(
                w,
                h,
                &[
                    (0, 2.0),
                    (1, -1.7),
                    (2, 1.3),
                    (3, -0.6),
                    (4, 1.9),
                    (13, 2.0),
                ],
            ),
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
    /// not the input: Attractor computes its output alpha itself
    /// (the walk samples the transparent surround past the frame
    /// edges, and the generated outputs write alpha 1).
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
        let params = defaults_for(w, h);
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
        assert_eq!(onmk_attractor_param_count(), PARAM_COUNT);
        // The slot defaults derive from `Settings::default()` through
        // the host's f32 `dephault` widening. C is the one default
        // that changes bits: -1.2f32 widened is not the f64 literal.
        assert_eq!(
            default_slots(16, 16),
            defaults_for(16, 16),
            "defaults derive from Settings through host_default"
        );
        assert_eq!(default_slots(16, 16)[3], -1.2f32 as f64);
        assert_ne!(default_slots(16, 16)[3], -1.2);
        // The frame must exceed the default walk's reach
        // (24 steps x 2 px = 48 px): on a frame smaller than that,
        // every pixel's walk leaves the frame and the (correct)
        // render is transparent black under ANY field, which would
        // make the Clifford difference check below meaningless.
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        // Null params -> all defaults; must equal the default float
        // run, and both must equal the core render at the settings an
        // untouched AE effect runs with: `Settings::default()` with C
        // replaced by its host (f32-widened) value and the `None`
        // centre resolving to this frame's centre.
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
                onmk_attractor_process(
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
        let defaults = defaults_for(w, h);
        let out_null = run(std::ptr::null(), 0);
        let out_full = run(defaults.as_ptr(), PARAM_COUNT);
        assert_eq!(out_null, out_full);
        let mut host = Settings::default();
        host.c = host_default(host.c);
        let core_default = effect::render(host, &img);
        let mut want = Vec::with_capacity(stride * h);
        for px in premult(&core_default) {
            for v in px {
                want.extend_from_slice(&v.to_ne_bytes());
            }
        }
        assert_eq!(out_null, want, "null params render the AE host defaults");
        // A short array fills only the leading slots; the rest default.
        // Here the leading slot carries Attractor = Clifford: the
        // output must equal the full-length array with the same
        // leading value, and differ from the De Jong defaults run
        // (the core's own tests show the four fields differ widely).
        let lead = case(w, h, &[(0, 2.0)]);
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Clifford differs from De Jong");
        // Extra values are ignored.
        let mut extra = defaults.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_attractor_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
