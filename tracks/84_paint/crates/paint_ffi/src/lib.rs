//! Sa_paint for non-AE hosts: a small, stable C ABI around the
//! same `effect.rs` that the After Effects plug-in
//! (`paint_plugin`) and the native preview (`paint_preview`)
//! compile. The first consumer is the YMM4 video-effect plug-in
//! in `tracks/84_paint/ymm4/`; the ABI is documented in this
//! crate's `README.md`. The shape mirrors `spectral_ffi`
//! (Track 16) and `xdog_ffi` (Track 49) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function
//! of (image, parameters). Every mode's stroke placement is a
//! seeded SplitMix64 stream whose seed derives from the Seed
//! parameter alone — no frame state, no time slot — so the ABI
//! needs no instance handle and is safe to call from any
//! thread, including concurrently. All pixel-format conversion
//! (premultiplied BGRA8 / RGBA32F, as Direct2D hands frames to
//! YMM4 processors) happens here.
//!
//! The ABI passes whole frames, so the FFI output is
//! `effect::render` of the full frame, bit for bit. The core
//! derives its pixel scale from the buffer it receives (the
//! prototypes scale their radii by max(width, height)/1000),
//! so a YMM4 frame is painted exactly as an AE frame of the
//! same size — there is no downsample factor anywhere in this
//! effect, hence nothing for the ABI to lose.
//!
//! A panic never crosses the boundary: `onmk_paint_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_region`, `render_with_workers` — the region render
// the SmartFX checkout uses); the FFI only needs `render`, so
// those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../paint_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{
    decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f, from_bgra8, write_bgra8,
};
use effect::{Mode, Settings};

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
/// plug-in's parameter order: Stroke Scale, Detail, Mix (%),
/// Relief, Swirl, Seed, Mode (popup, 1-based). No parameter is a
/// colour, so the slot count equals the AE parameter count: 7.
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

/// Number of `f64` parameter slots [`onmk_paint_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_paint_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_paint_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order (AE units), taken from the
/// core's own `Settings::default` so the two can never drift apart.
/// Mix is stored as a fraction in the core, so its slot is the f32
/// percent product (exactly 100.0). The Mode slot is the 1-based
/// popup value (`Mode` discriminants are 0-based). Every default
/// is exactly representable in f32 (1.0 / 100 / 0), so the slots
/// narrow back to the exact core defaults in
/// [`settings_from_slots`] (a test pins the round trip).
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.stroke_scale as f64,
        d.detail as f64,
        (d.mix * 100.0) as f64,
        d.relief as f64,
        d.swirl as f64,
        d.seed as f64,
        (d.mode as i32 + 1) as f64,
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE
/// plug-in defaults; the conversion mirrors the AE boundary
/// (`paint_plugin`'s `settings`): Mix is divided by 100 in f32,
/// Seed truncates to an integer, the Mode popup maps through
/// `Mode::from_popup`, and everything else passes through as
/// f32. Range clamping and non-finite fallbacks then happen
/// inside the core (`Settings::sanitized`, applied by `render`),
/// exactly as at the AE boundary.
fn settings_from(params: *const f64, params_len: usize) -> Settings {
    let mut v = default_slots();
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to `params_len`
        // readable f64 values; we read at most PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    settings_from_slots(&v)
}

/// The slot → `Settings` conversion proper (see [`settings_from`]).
fn settings_from_slots(v: &[f64; PARAM_COUNT]) -> Settings {
    Settings {
        stroke_scale: v[0] as f32,
        detail: v[1] as f32,
        mix: v[2] as f32 / 100.0,
        relief: v[3] as f32,
        swirl: v[4] as f32,
        seed: v[5] as i32,
        mode: Mode::from_popup(v[6] as i32),
    }
}

/// Run Sa_paint on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_paint_process(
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
pub unsafe extern "C" fn onmk_paint_process(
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

/// Validating body of [`onmk_paint_process`].
///
/// # Safety
/// Same contract as [`onmk_paint_process`].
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
        // Straight from and to the 8-bit frames, without float images.
        let get = |i: usize| {
            let p = i / w * in_stride + i % w * 4;
            from_bgra8([input[p], input[p + 1], input[p + 2], input[p + 3]])
        };
        let painting = effect::Painting::new(settings, w, h, effect::workers(w * h), get);
        // SAFETY: same guarantee as the input buffer, which is no longer
        // used (the two may be the same).
        let output = unsafe { slice::from_raw_parts_mut(out_ptr, out_len) };
        write_bgra8(output, out_stride, w, h, |i| painting.pixel(i));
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

    /// The default parameter array (AE order, AE units). Every
    /// default is a clean literal (1.0 / 100 / 0 / popup 1), so
    /// this equals `default_slots()` derived from
    /// `Settings::default` exactly.
    fn defaults() -> [f64; PARAM_COUNT] {
        [
            1.0,   // Stroke Scale
            1.0,   // Detail
            100.0, // Mix (%)
            1.0,   // Relief
            1.0,   // Swirl
            0.0,   // Seed
            1.0,   // Mode = Painterly
        ]
    }

    /// The test-side twin of `settings_from_slots`' conversion, so the
    /// reference renders below are built from the same slot values the
    /// FFI receives. Written out independently (mirroring the AE
    /// plug-in's `settings()`) so a conversion bug cannot cancel out
    /// between the two sides.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            stroke_scale: slots[0] as f32,
            detail: slots[1] as f32,
            mix: slots[2] as f32 / 100.0,
            relief: slots[3] as f32,
            swirl: slots[4] as f32,
            seed: slots[5] as i32,
            mode: Mode::from_popup(slots[6] as i32),
        }
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// The parity fixtures are 1920x1080, where the eight modes
    /// cost 1-50 s per render (Van Gogh's tensor smoothing alone
    /// is ~50 s) — running the whole case set at full size, three
    /// times per case (core + FFI tight + FFI padded), would take
    /// far too long for a wrapper test. The wrapper's job is to
    /// hand (image, parameters) to the core unchanged, which is
    /// size-independent: both sides below run identical code on
    /// identical pixels. So the fixture test uses the parity
    /// images box-averaged 4x4 down to 480x270 (the fieldline
    /// precedent; the 1080p AE <-> preview parity itself is
    /// already pinned 20/20 by scripts/cloud/parity.py).
    fn fixture_small(name: &str) -> Image {
        let img = fixture(name);
        assert!(
            img.pixels.iter().all(|p| p[3] == 1.0),
            "{name} fixture is opaque"
        );
        let (w, h) = (img.width / 4, img.height / 4);
        let mut pixels = vec![[0.0f32; 4]; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f64; 4];
                for dy in 0..4 {
                    for dx in 0..4 {
                        let p = img.pixels[(4 * y + dy) * img.width + (4 * x + dx)];
                        for (c, a) in acc.iter_mut().enumerate() {
                            *a += p[c] as f64;
                        }
                    }
                }
                pixels[y * w + x] = std::array::from_fn(|c| (acc[c] / 16.0) as f32);
            }
        }
        Image::new(w, h, pixels)
    }

    /// Run the FFI float path on an opaque straight image and return the
    /// raw output floats. The output is premultiplied: the core
    /// preserves the input alpha, so on opaque input it equals the
    /// core's straight output; in general it is the premultiplication
    /// of it.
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
            onmk_paint_process(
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
    /// sets as scripts/cloud/parity/paint.toml — all 10 cases: every
    /// mode at its defaults, plus Painterly with Stroke Scale 2 and
    /// Van Gogh with Swirl 2), through both a tight and a padded
    /// stride, at 480x270 (see `fixture_small`). The comparison is
    /// in premultiplied space: the FFI writes premultiplied data,
    /// compared against the premultiplication of the core's
    /// straight output (identical to it here — the fixtures are
    /// opaque and the core preserves the input alpha).
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // Slot indices: 0 Stroke Scale, 1 Detail, 2 Mix,
        // 3 Relief, 4 Swirl, 5 Seed, 6 Mode.
        let cases: [(&str, [f64; PARAM_COUNT]); 10] = [
            ("painterly_default", case(&[(6, 1.0)])),
            ("painttex_default", case(&[(6, 2.0)])),
            ("moments_default", case(&[(6, 3.0)])),
            ("artisticvision_default", case(&[(6, 4.0)])),
            ("impressionism_default", case(&[(6, 5.0)])),
            ("pointillism_default", case(&[(6, 6.0)])),
            ("vangogh_default", case(&[(6, 7.0)])),
            ("composition_default", case(&[(6, 8.0)])),
            ("painterly_big_strokes", case(&[(6, 1.0), (0, 2.0)])),
            ("vangogh_swirl2", case(&[(6, 7.0), (4, 2.0)])),
        ];
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture_small(name);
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
            onmk_paint_process(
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

    /// Mix 0 is the core's exact identity in every mode (the
    /// checked-out input is returned verbatim), so the BGRA8 path
    /// must round-trip opaque input byte-for-byte under it.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let (code, got) = run_bgra8(&bytes, w, h, &case(&[(2, 0.0)]));
        assert_eq!(code, ONMK_OK);
        assert_eq!(got, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on opaque
    /// input: both decode to the same f32 image, so both encode the
    /// same core output (at alpha 1 the premultiplication is the
    /// identity, and the core preserves the input alpha).
    #[test]
    fn bgra8_matches_float_path_on_opaque_input() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let params = defaults();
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
    /// bit-for-bit. The core preserves the input alpha and works in
    /// premultiplied space internally, so the decode restores
    /// exactly the image the core would have seen.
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
        assert_eq!(onmk_paint_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), defaults(), "defaults derive from Settings");
        // The slot array must convert back to the core's own default
        // settings exactly (this pins the percent round trip).
        assert_eq!(
            settings_from_slots(&defaults()),
            Settings::default(),
            "default slots must reproduce Settings::default()"
        );
        let (w, h) = (96, 64);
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
                onmk_paint_process(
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
        // Here the leading slot carries Stroke Scale = 2: the output must
        // equal the full-length array with the same leading value, and
        // differ from the defaults run (bigger strokes).
        let lead = case(&[(0, 2.0)]);
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Stroke Scale 2 must change the output");
        // Extra values are ignored.
        let mut extra = dflt.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_paint_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
