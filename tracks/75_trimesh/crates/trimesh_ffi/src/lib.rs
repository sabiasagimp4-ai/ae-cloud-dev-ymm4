//! Sa_trimesh for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`trimesh_plugin`) and
//! the native preview (`trimesh_preview`) compile. The first consumer
//! is the YMM4 video-effect plug-in in `tracks/75_trimesh/ymm4/`; the
//! ABI is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16), `xdog_ffi` (Track 49) and
//! `subdiv_ffi` (Track 66) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is
//! safe to call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! The mesh is global — it is built over the whole frame the ABI is
//! handed, exactly as the AE plug-in builds it over the whole layer
//! (its checkout margin is the whole layer by design). The analysis
//! scale is computed from the frame size here, mirroring the
//! plug-in's PreRender, which computes it from the layer size: the
//! two agree because the frame IS the layer here.
//!
//! A panic never crosses the boundary: `onmk_trimesh_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_rect`, and `render_with_workers` under cfg(test)) —
// the region renders the SmartFX checkout uses; the FFI only
// needs `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../trimesh_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_rgba32f, encode_rgba32f, from_bgra8, to_bgra8};
use effect::{
    Output, Settings, Space, COUNT_MAX, COUNT_MIN, DETAIL_MAX, DETAIL_MIN, SEED_MAX, WEIGHT_MAX,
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
/// plug-in's parameter order: Triangle Count, Detail,
/// Edge Importance (%), Luminance Importance (%),
/// Color Importance (%), Uniform (%), Random (%),
/// Color Space (popup, 1-based), Output (popup, 1-based),
/// Wire Color (R, G, B as three slots), Random Seed, Amount (%).
/// The AE plug-in has 12 parameters; the colour expands to three
/// slots, so 14.
pub const PARAM_COUNT: usize = 14;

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

/// Number of `f64` parameter slots [`onmk_trimesh_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_trimesh_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_trimesh_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The slots
/// are in AE units: the counts and seed as integers, the importances
/// and blends at percent scale, the popups as their 1-based values,
/// the colour as normalized RGB. The core is f64 end-to-end and
/// every float default (1.0, 100, 50, 50, 15, 0, 100) is exactly
/// representable in f32, so the AE host's f32 `dephault` widening
/// changes nothing here (the Track 67 trap does not fire on this
/// track; the preview models the widening and it is the identity).
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.count as f64,
        d.detail,
        d.w_edge * 100.0,
        d.w_luma * 100.0,
        d.w_color * 100.0,
        d.uniform * 100.0,
        d.random * 100.0,
        d.space.popup() as f64,
        d.output.popup() as f64,
        d.wire_color[0],
        d.wire_color[1],
        d.wire_color[2],
        d.seed as f64,
        d.amount * 100.0,
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; the unit conversion mirrors the AE boundary
/// (`trimesh_plugin`'s `settings`, the original's `sa_read_params`):
///
/// - Triangle Count and Random Seed are integer sliders at the AE
///   boundary: truncated toward zero here, then clamped to their
///   valid ranges (the seed's clamp is the host's — the core's
///   `Settings::sanitized` does not clamp it).
/// - The importances are percentages on the UI and fractions inside:
///   clamped to the valid 0..200 percent range, then divided by 100,
///   exactly as the preview's conversion does. Uniform, Random and
///   Amount are 0..100 percents, divided by 100 the same way.
/// - The analysis scale is computed from the frame size with the
///   clamped count, exactly as the plug-in's PreRender computes it
///   from the layer size (`analysis_scale`). No parameter is scaled
///   by a downsample factor at the AE boundary for this effect —
///   the resolution enters only through the frame dimensions
///   themselves — so a full-frame render here is bit-identical to
///   the AE full-frame render.
/// - Range clamping and non-finite handling then happen again in
///   the core's `Settings::sanitized`, exactly as at the AE boundary.
fn settings_from(params: *const f64, params_len: usize, width: i32, height: i32) -> Settings {
    let mut v = default_slots();
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to `params_len`
        // readable f64 values; we read at most PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    let count = (v[0] as i32).clamp(COUNT_MIN, COUNT_MAX);
    Settings {
        count,
        detail: v[1].clamp(DETAIL_MIN, DETAIL_MAX),
        w_edge: v[2].clamp(0.0, WEIGHT_MAX) / 100.0,
        w_luma: v[3].clamp(0.0, WEIGHT_MAX) / 100.0,
        w_color: v[4].clamp(0.0, WEIGHT_MAX) / 100.0,
        uniform: v[5].clamp(0.0, 100.0) / 100.0,
        random: v[6].clamp(0.0, 100.0) / 100.0,
        space: Space::from_popup(v[7] as i32),
        output: Output::from_popup(v[8] as i32),
        wire_color: [v[9], v[10], v[11]],
        seed: (v[12] as i32).clamp(0, SEED_MAX),
        amount: v[13].clamp(0.0, 100.0) / 100.0,
        ascale: effect::analysis_scale(width, height, count),
    }
}

/// Run Sa_trimesh on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_trimesh_process(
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
pub unsafe extern "C" fn onmk_trimesh_process(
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

/// Validating body of [`onmk_trimesh_process`].
///
/// # Safety
/// Same contract as [`onmk_trimesh_process`].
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
    let settings = settings_from(params, params_len, width, height);
    if format == ONMK_FORMAT_BGRA8_PREMULT {
        let (a, b) = (in_ptr as usize, out_ptr as usize);
        let copy = (a < b + out_len && b < a + in_len).then(|| input.to_vec());
        let src = copy.as_deref().unwrap_or(input);
        // Overlapping inputs were copied before acquiring the output.
        let dst = unsafe { slice::from_raw_parts_mut(out_ptr, out_len) };
        let unit: [f64; 256] = std::array::from_fn(|i| (i as f32 / 255.) as f64);
        let read = |x: i32, y: i32| {
            let i = y as usize * in_stride + x as usize * 4;
            let px = &src[i..i + 4];
            if px[3] == 255 {
                [
                    unit[px[2] as usize],
                    unit[px[1] as usize],
                    unit[px[0] as usize],
                    1.,
                ]
            } else {
                let [r, g, b, a] = from_bgra8(px.try_into().unwrap());
                let a = a as f64;
                [r as f64 * a, g as f64 * a, b as f64 * a, a]
            }
        };
        use ae_plugin_kit::parallel::{workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS};
        let workers = workers_for(w * h, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS);
        let init = |y0: usize, chunk: &mut [u8]| {
            ae_plugin_kit::simd::with_avx2(|| {
                for (y, row) in (y0..h).zip(chunk.chunks_mut(out_stride)) {
                    for (p, q) in row
                        .chunks_exact_mut(4)
                        .zip(src[y * in_stride..][..w * 4].chunks_exact(4))
                    {
                        if q[3] == 0 {
                            p.fill(0)
                        } else {
                            p.copy_from_slice(q)
                        }
                    }
                }
            });
            true
        };
        if settings.sanitized().amount == 0. {
            ae_plugin_kit::parallel::par_rows(dst, out_stride, 64, workers, |y, chunk| {
                init(y, chunk);
            });
            return ONMK_OK;
        }
        effect::render_into(
            settings.sanitized(),
            width,
            height,
            (0, 0),
            (0, 0),
            w,
            h,
            workers,
            read,
            dst,
            out_stride,
            to_bgra8,
            |row, x, v| row[4 * x..][..4].copy_from_slice(&v),
            init,
        );
        return ONMK_OK;
    }
    // Float buffers are aligned by the ABI contract.
    let floats = unsafe { slice::from_raw_parts(in_ptr.cast::<f32>(), in_len / 4) };
    let rendered = effect::render(settings, &decode_rgba32f(floats, in_stride / 4, w, h));
    let output = unsafe { slice::from_raw_parts_mut(out_ptr.cast::<f32>(), out_len / 4) };
    encode_rgba32f(&rendered, output, out_stride / 4);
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
            2000.0, // Triangle Count
            1.0,    // Detail
            100.0,  // Edge Importance (%)
            50.0,   // Luminance Importance (%)
            50.0,   // Color Importance (%)
            15.0,   // Uniform (%)
            0.0,    // Random (%)
            1.0,    // Color Space (popup: 1 = RGB)
            1.0,    // Output (popup: 1 = Flat)
            0.0,    // Wire Color R
            0.0,    // Wire Color G
            0.0,    // Wire Color B
            0.0,    // Random Seed
            100.0,  // Amount (%)
        ]
    }

    /// The test-side twin of `settings_from`'s conversion, so the
    /// reference renders below are built from the same slot values
    /// the FFI receives. The analysis scale follows the frame size,
    /// as at the AE boundary.
    fn settings_of(slots: &[f64; PARAM_COUNT], width: i32, height: i32) -> Settings {
        let count = (slots[0] as i32).clamp(COUNT_MIN, COUNT_MAX);
        Settings {
            count,
            detail: slots[1].clamp(DETAIL_MIN, DETAIL_MAX),
            w_edge: slots[2].clamp(0.0, WEIGHT_MAX) / 100.0,
            w_luma: slots[3].clamp(0.0, WEIGHT_MAX) / 100.0,
            w_color: slots[4].clamp(0.0, WEIGHT_MAX) / 100.0,
            uniform: slots[5].clamp(0.0, 100.0) / 100.0,
            random: slots[6].clamp(0.0, 100.0) / 100.0,
            space: Space::from_popup(slots[7] as i32),
            output: Output::from_popup(slots[8] as i32),
            wire_color: [slots[9], slots[10], slots[11]],
            seed: (slots[12] as i32).clamp(0, SEED_MAX),
            amount: slots[13].clamp(0.0, 100.0) / 100.0,
            ascale: effect::analysis_scale(width, height, count),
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
    /// it is the premultiplication of it (Trimesh computes its output
    /// alpha itself — the triangle average of the input alpha, with
    /// the wire taking its triangle's coverage — so in Wireframe
    /// mode, where non-wire pixels are empty, the output alpha drops
    /// below 1 even on opaque input).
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
            onmk_trimesh_process(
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
    /// sets as scripts/cloud/parity/trimesh.toml), through both a
    /// tight and a padded stride. The comparison is in premultiplied
    /// space, the FFI's output format.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // Slot indices: 0 Count, 1 Detail, 2 Edge, 3 Luma, 4 Color,
        // 5 Uniform, 6 Random, 7 Color Space, 8 Output,
        // 9..=11 Wire Color, 12 Seed, 13 Amount.
        let cases: [(&str, [f64; PARAM_COUNT]); 13] = [
            ("default", case(&[])),
            ("oklab", case(&[(7, 2.0)])),
            (
                "wireframe",
                case(&[(8, 2.0), (9, 1.0), (10, 0.0), (11, 0.0)]),
            ),
            ("flat_wire", case(&[(8, 3.0)])),
            ("few", case(&[(0, 200.0)])),
            ("many", case(&[(0, 8000.0)])),
            ("detail_hi", case(&[(1, 2.5)])),
            ("detail_lo", case(&[(1, 0.4)])),
            ("no_edge", case(&[(2, 0.0), (3, 150.0), (4, 150.0)])),
            ("uniform_hi", case(&[(5, 80.0)])),
            ("random_on", case(&[(6, 60.0), (12, 7.0)])),
            ("seed_other", case(&[(12, 123.0)])),
            ("amount50", case(&[(13, 50.0)])),
        ];
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            for (case_name, params) in cases {
                let expected = effect::render(
                    settings_of(&params, img.width as i32, img.height as i32),
                    &img,
                );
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
            onmk_trimesh_process(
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

    /// Amount 0 is Trimesh's exact identity parameter set (the core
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
        let (code, got) = run_bgra8(&bytes, w, h, &case(&[(13, 0.0)]));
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
            // Wireframe with a red wire (the parity wireframe case).
            case(&[(8, 2.0), (9, 1.0), (10, 0.0), (11, 0.0)]),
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
    /// not the input: Trimesh computes its output alpha itself (the
    /// triangle average of the input alpha, blended with the original
    /// by Amount), so the output is the meshed picture, not the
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
        let expected = effect::render(settings_of(&params, w as i32, h as i32), &img);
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
        assert_eq!(onmk_trimesh_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), defaults(), "defaults derive from Settings");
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
                onmk_trimesh_process(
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
        // Here the leading slots carry Triangle Count = 200 and
        // Detail = 2.5 (slots 0 and 1, so the short array has
        // length 2): the output must equal the full-length array
        // with the same leading values, and differ from the
        // defaults run.
        let lead = case(&[(0, 200.0), (1, 2.5)]);
        let out_short = run(lead.as_ptr(), 2);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(
            out_short, out_full,
            "count 200 / detail 2.5 meshes differently from the defaults"
        );
        // Extra values are ignored.
        let mut extra = dflt.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_trimesh_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
