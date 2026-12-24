//! CohDiffusion for non-AE hosts: a small, stable C ABI around
//! the same `effect.rs` that the After Effects plug-in
//! (`cohdiffusion_plugin`) and the native preview
//! (`cohdiffusion_preview`) compile. The first consumer is the
//! YMM4 video-effect plug-in in
//! `tracks/82_coherence_diffusion/ymm4/`; the ABI is documented
//! in this crate's `README.md`. The shape mirrors `spectral_ffi`
//! (Track 16) and `xdog_ffi` (Track 49) exactly.
//!
//! The wrapper is stateless: the effect core is a pure function
//! of (image, parameters). The diffusion has no time or frame
//! dependence — the structure tensor is built once from the
//! input frame and held fixed for all iterations — so the ABI
//! needs no instance handle, no time/frame slot, and is safe to
//! call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! The ABI passes whole frames and the diffusion is a
//! whole-frame, position-independent operation (nothing in the
//! core is anchored to absolute coordinates), so the FFI output
//! is `effect::render` of the full frame, bit for bit — no
//! anchoring or phase difference against the AE host arises.
//!
//! A panic never crosses the boundary:
//! `onmk_cohdiffusion_process` catches unwinds and reports
//! `ONMK_ERR_PANIC`.
//!
//! GPU mode: renders above a size threshold may run on a
//! wgpu compute port of the same pipeline (see `gpu.rs`).
//! The GPU path lives entirely in this crate — the AE
//! plug-in never links it, so the AE parity gate stays
//! bit-exact — and every GPU failure falls back to the CPU
//! core in this file, invisibly to the host. The CPU core
//! remains the reference; the GPU result is not
//! bit-identical to it (measured max |Δ| 0.0018 LSB at
//! 1080p, inside the user's 1 %-of-full-scale bound).

// `effect.rs` also carries the AE-facing entry points
// (`render_region_at`, and the test-only `render_with_workers`);
// the FFI only needs `render`, so those are dead code in this
// crate.
#[allow(dead_code)]
#[path = "../../cohdiffusion_plugin/src/effect.rs"]
mod effect;

/// The AE plug-in's GPU version: takes YMM4's 8-bit frames without a
/// detour through a float image. `gpu.rs` keeps the float format.
#[allow(dead_code)]
#[path = "../../cohdiffusion_plugin/src/gpu.rs"]
mod frame_gpu;
mod gpu;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{
    Settings, ALPHA_MAX, ALPHA_MIN, COHERENCE_MAX, COHERENCE_MIN, DT_MAX, DT_MIN, ITERATIONS_MAX,
    ITERATIONS_MIN,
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
/// plug-in's parameter order: Iterations, Time Step, Coherence,
/// Min Diffusion, Gradient Sigma, Integration Scale, Mix (%).
/// No parameter expands (no colours, no popups), so the slot
/// count equals the AE parameter count: 7.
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

/// Number of `f64` parameter slots [`onmk_cohdiffusion_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_cohdiffusion_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_cohdiffusion_param_count() -> usize {
    PARAM_COUNT
}

/// GPU-mode state of this process (additive export; the
/// ABI version stays 1 and existing hosts simply never
/// call it). 0 = CPU only (no adapter, initialisation
/// failed, or the device was lost), 1 = GPU ready on a
/// hardware adapter (renders above the size threshold in
/// `gpu.rs` engage it), 2 = GPU ready on a software
/// adapter (the engine works, but automatic dispatch
/// stays on the CPU), 3 = disabled by the
/// `ONMK_COHDIFFUSION_NO_GPU` environment override.
/// Calling this performs the same one-time lazy
/// initialisation the first render does. A panic inside
/// that initialisation is caught and reported as 0 (no
/// GPU), exactly like a failed initialisation — a panic
/// must never cross the FFI boundary.
///
/// # C signature
/// `int32_t onmk_cohdiffusion_gpu_status(void)`
#[no_mangle]
pub extern "C" fn onmk_cohdiffusion_gpu_status() -> i32 {
    match catch_unwind(AssertUnwindSafe(gpu::gpu_status)) {
        Ok(code) => code,
        Err(_) => 0,
    }
}

/// The default a host actually delivers for an untouched float
/// slider: `PF_FloatSliderDef`'s `dephault` field is PF_FpShort
/// (f32) while the value is PF_FpLong (f64), so a freshly applied
/// effect runs with the f32 default widened back to f64 — for
/// Time Step that is 0.15000000596046448, not 0.15, and for
/// Coherence / Min Diffusion 0.0010000000474974513, not 0.001.
/// A value set explicitly is stored as an exact f64. The native
/// preview models the same rule (its own `host_default`); of
/// CohDiffusion's float defaults only Time Step, Coherence and
/// Min Diffusion are not exactly representable in f32, the rest
/// pass through unchanged. (Track 67's finding.)
fn host_default(v: f64) -> f64 {
    (v as f32) as f64
}

/// The flat default array, in slot order (AE units), taken from
/// the core's own `Settings::default` so the two can never drift
/// apart. The float-slider defaults pass through
/// [`host_default`], so the array carries what the AE host
/// delivers for an untouched effect — Time Step is
/// 0.15000000596046448, not 0.15. Mix is the percent slot: the
/// preview's form, `host_default(d.mix) * 100.0`.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.iterations as f64,
        host_default(d.dt),
        host_default(d.coherence),
        host_default(d.min_diffusion),
        host_default(d.sigma),
        host_default(d.rho),
        host_default(d.mix) * 100.0,
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE
/// plug-in defaults; the conversion mirrors the AE boundary
/// (`cohdiffusion_plugin`'s `settings`): Iterations and Time
/// Step are a count and a rate, clamped to their valid ranges
/// and never resolution-scaled; Coherence and Min Diffusion are
/// clamped likewise; Mix is divided by 100 and clamped; the two
/// pixel scales (Gradient Sigma, Integration Scale) pass
/// through `Settings::scaled`, shared with the plug-in. One
/// AE-boundary detail carries over:
///
/// - The AE host scales the two pixel scales by the downsample
///   factor `ds` inside `scaled`; this ABI has no downsample —
///   hosts hand over full frames — so the factor is 1, exactly
///   as in an AE full-resolution render.
///
/// Non-finite handling is the core's: `render` sanitises, so a
/// NaN slot ends up as the field's default, exactly as at the
/// AE boundary.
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
        iterations: (v[0] as i32).clamp(ITERATIONS_MIN, ITERATIONS_MAX),
        dt: v[1].clamp(DT_MIN, DT_MAX),
        coherence: v[2].clamp(COHERENCE_MIN, COHERENCE_MAX),
        min_diffusion: v[3].clamp(ALPHA_MIN, ALPHA_MAX),
        sigma: v[4],
        rho: v[5],
        mix: (v[6] / 100.0).clamp(0.0, 1.0),
    }
    .scaled(1.0)
}

/// Run CohDiffusion on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_cohdiffusion_process(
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
pub unsafe extern "C" fn onmk_cohdiffusion_process(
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

/// Validating body of [`onmk_cohdiffusion_process`].
///
/// # Safety
/// Same contract as [`onmk_cohdiffusion_process`].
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
        && !gpu::disabled()
        && unsafe {
            ae_gpu::filter_bgra8(in_ptr, in_stride, out_ptr, out_stride, w, h, |gpu, src| {
                frame_gpu::record(settings, gpu, src, w, h)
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

    /// The default parameter array (AE order, AE units). Time
    /// Step, Coherence and Min Diffusion are the f32-widened host
    /// defaults `host_default` derives from `Settings::default`
    /// — not the clean decimals (see `defaults_match_the_ae_host`).
    fn defaults() -> [f64; PARAM_COUNT] {
        [
            250.0,                 // Iterations
            0.15000000596046448,   // Time Step (f32-widened 0.15)
            0.0010000000474974513, // Coherence (f32-widened 0.001)
            0.0010000000474974513, // Min Diffusion (f32-widened 0.001)
            1.0,                   // Gradient Sigma
            4.0,                   // Integration Scale
            100.0,                 // Mix (%)
        ]
    }

    /// The test-side twin of `settings_from_slots`' conversion, so the
    /// reference renders below are built from the same slot values the
    /// FFI receives. Written out independently (mirroring the AE
    /// plug-in's `settings()` with ds = 1) so a conversion bug cannot
    /// cancel out between the two sides.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            iterations: (slots[0] as i32).clamp(ITERATIONS_MIN, ITERATIONS_MAX),
            dt: slots[1].clamp(DT_MIN, DT_MAX),
            coherence: slots[2].clamp(COHERENCE_MIN, COHERENCE_MAX),
            min_diffusion: slots[3].clamp(ALPHA_MIN, ALPHA_MAX),
            sigma: slots[4],
            rho: slots[5],
            mix: (slots[6] / 100.0).clamp(0.0, 1.0),
        }
        .scaled(1.0)
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// The parity fixtures are 1920x1080, where a single
    /// CohDiffusion render costs ~64 s at the defaults (250
    /// explicit iterations couple every pixel to a wide
    /// neighbourhood) — running the case set at full size, twice
    /// per case (FFI + core), is out of the question for a unit
    /// test. The wrapper's job is to hand (image, parameters) to
    /// the core unchanged, which is size-independent: both sides
    /// below run identical code on identical pixels. So the
    /// fixture test uses the parity images box-averaged 4x4 down
    /// to 480x270 (the 1080p AE <-> preview parity itself is
    /// already pinned 26/26 by scripts/cloud/parity.py). The
    /// fieldline_ffi fixture reduction is the precedent.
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
    /// raw output floats. The output is premultiplied: at output alpha 1
    /// it equals the core's straight output, and in general it is the
    /// premultiplication of it (the core diffuses the alpha channel
    /// itself, so output alpha is the core's, not the input's).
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
            onmk_cohdiffusion_process(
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
    /// bit-for-bit on the parity fixtures reduced to 480x270 (see
    /// `fixture_small`): the defaults on both images through both a
    /// tight and a padded stride, plus one cranked case (Iterations
    /// 500 at the stability-limit Time Step, with Coherence and Min
    /// Diffusion pushed — the Round 7 boost's knobs) on test01
    /// through a tight stride. The 1080p case set itself lives in
    /// scripts/cloud/parity/cohdiffusion.toml. The comparison is in
    /// premultiplied space: the core computes its output alpha (the
    /// alpha channel is diffused and mixed like the colours), so the
    /// FFI's premultiplied output is compared against the
    /// premultiplication of the core's straight output (identical to
    /// it wherever the output alpha is 1 — everywhere, on these
    /// opaque fixtures).
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // Slot indices: 0 Iterations, 1 Time Step, 2 Coherence,
        // 3 Min Diffusion, 4 Gradient Sigma, 5 Integration Scale,
        // 6 Mix.
        let cranked = case(&[(0, 500.0), (1, 0.25), (2, 0.0001), (3, 0.01)]);
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture_small(name);
            let params = defaults();
            let expected = effect::render(settings_of(&params), &img);
            let expected_premult: Vec<[f32; 4]> = expected
                .pixels
                .iter()
                .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
                .collect();
            for pad in [0usize, 64] {
                let got = ffi_float(&img, &params, pad);
                assert_eq!(got, expected_premult, "{name} case default pad {pad}");
            }
        }
        let img = fixture_small("test01_1920x1080.png");
        let expected = effect::render(settings_of(&cranked), &img);
        let expected_premult: Vec<[f32; 4]> = expected
            .pixels
            .iter()
            .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
            .collect();
        let got = ffi_float(&img, &cranked, 0);
        assert_eq!(got, expected_premult, "test01 case cranked pad 0");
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
            onmk_cohdiffusion_process(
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

    /// Iterations 0 is the core's exact identity (the sanitised
    /// input is returned verbatim), so the BGRA8 path must
    /// round-trip opaque input byte-for-byte under it.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let (code, got) = run_bgra8(&bytes, w, h, &case(&[(0, 0.0)]));
        assert_eq!(code, ONMK_OK);
        assert_eq!(got, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on opaque
    /// input: both decode to the same f32 image, so both encode the
    /// same core output (at alpha 1 the premultiplication is the
    /// identity; the diffusion keeps a constant alpha plane constant).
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
    /// bit-for-bit. The comparison is against premult(core output),
    /// not the input: the core diffuses the alpha channel itself (a
    /// constant 1/2 plane stays 1/2 — its fluxes are zero) and the
    /// colours are read off the straight colour the decode restores
    /// exactly.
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

    /// The untouched-default pin (Track 67's f32-widening trap,
    /// confirmed for this track): the FFI's default slots must
    /// convert to exactly the settings the AE host builds for a
    /// freshly applied effect — Time Step 0.15000000596046448 and
    /// Coherence / Min Diffusion 0.0010000000474974513 — which are
    /// NOT `Settings::default()`'s clean literals. A host that
    /// passes the clean decimals gets the exact-f64 render
    /// instead; the two differ far below one 8-bit step, but only
    /// the widened array reproduces the AE untouched render.
    #[test]
    fn defaults_match_the_ae_host() {
        assert_eq!(default_slots(), defaults(), "defaults derive from Settings");
        let s = settings_from_slots(&defaults());
        let expected = Settings {
            iterations: 250,
            dt: 0.15000000596046448,
            coherence: 0.0010000000474974513,
            min_diffusion: 0.0010000000474974513,
            sigma: 1.0,
            rho: 4.0,
            mix: 1.0,
        };
        assert_eq!(
            s, expected,
            "default slots must reproduce the AE host settings"
        );
        let d = Settings::default();
        assert_ne!(s.dt, d.dt);
        assert_ne!(s.coherence, d.coherence);
        assert_ne!(s.min_diffusion, d.min_diffusion);
        assert_eq!(s.sigma, d.sigma);
        assert_eq!(s.rho, d.rho);
        // The clean literals convert to the clean settings instead.
        let clean = settings_from_slots(&[250.0, 0.15, 0.001, 0.001, 1.0, 4.0, 100.0]);
        assert_eq!(clean.dt, 0.15);
        assert_eq!(clean.coherence, 0.001);
        assert_ne!(clean, s);
    }

    /// The GPU-status export reports one of the documented
    /// codes (0 CPU-only, 1 hardware GPU, 2 software GPU,
    /// 3 disabled) and never unwinds: a panic inside the
    /// lazy engine initialisation is caught and reported
    /// as 0 (see `onmk_cohdiffusion_gpu_status`).
    #[test]
    fn gpu_status_reports_a_valid_code() {
        assert!((0..=3).contains(&onmk_cohdiffusion_gpu_status()));
    }

    #[test]
    fn parameter_defaults_and_errors() {
        assert_eq!(onmk_abi_version(), 1);
        assert_eq!(onmk_cohdiffusion_param_count(), PARAM_COUNT);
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
                onmk_cohdiffusion_process(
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
        // Here the leading slot carries Iterations = 40: the output must
        // equal the full-length array with the same leading value, and
        // differ from the defaults run (40 iterations diffuse less than
        // 250 on this busy image).
        let lead = case(&[(0, 40.0)]);
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "Iterations 40 must change the output");
        // Extra values are ignored.
        let mut extra = dflt.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_cohdiffusion_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
