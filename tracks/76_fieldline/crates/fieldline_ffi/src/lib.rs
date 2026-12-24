//! Sa_fieldline for non-AE hosts: a small, stable C ABI around the
//! same `effect.rs` that the After Effects plug-in
//! (`fieldline_plugin`) and the native preview (`fieldline_preview`)
//! compile. The first consumer is the YMM4 video-effect plug-in in
//! `tracks/76_fieldline/ymm4/`; the ABI is documented in this crate's
//! `README.md`. The shape mirrors `spectral_ffi` (Track 16),
//! `xdog_ffi` (Track 49) and `attractor_ffi` (Track 67) exactly.
//! Fittingly, the effect itself is a round trip: Sa_fieldline was
//! originally the author's own YMM4 effect (C# + HLSL), ported to
//! AE for Track 76, and this crate carries the same core back.
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters), so the ABI needs no instance handle and is
//! safe to call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! Fieldline's direction field is built from WHOLE-FRAME statistics
//! (three global RMS values and a global mean), which is why the AE
//! host checks out the whole layer and crops its partial renders
//! out of the full render. This ABI is full-frame only, so the FFI
//! output is `effect::render` of the whole frame, bit for bit —
//! the same pixels the AE host produces for a full-frame render.
//!
//! One AE-host subtlety is baked into the defaults: an untouched
//! float slider's default arrives through `PF_FloatSliderDef`'s
//! `dephault` field, which is f32 while the value is f64, so the
//! default the host actually delivers is the f32 default widened
//! back to f64. Of Fieldline's defaults only Line Grain (1.4) is
//! not exactly representable in f32 — it arrives as
//! 1.399999976158142. The slot defaults reproduce that (see
//! `host_default`), exactly as the native preview models it, so a
//! null-params run renders what an untouched AE effect renders,
//! bit for bit.
//!
//! A panic never crosses the boundary: `onmk_fieldline_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_rect`, the whole-layer checkout's crop path, and
// `checkout_margin`); the FFI only needs `render`, so those are
// dead code in this crate.
#[allow(dead_code)]
#[path = "../../fieldline_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::Settings;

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
/// plug-in's parameter order: Strength (%), Radius (px), Flow
/// Length (px), Curvature (%), Swirl (%), Attract (%), Edge
/// Threshold (%), Smoothness (%), Detail Scale (%), Stretch (%),
/// Stretch Gate (%), Stretch Width (px), Stretch Pick (px),
/// Stretch Swirl (%), Stretch Decay (%), Stretch Jitter (%),
/// Line Draw (%), Line Grain (px), Line Density (%), Glow (%),
/// Shade (%), Chroma (%), Preserve Original (%), Steps. The AE
/// plug-in has 24 parameters, all sliders (no colours or popups
/// to expand), so 24.
pub const PARAM_COUNT: usize = 24;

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

/// Number of `f64` parameter slots [`onmk_fieldline_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order and may pass fewer (the rest take the plug-in defaults) or
/// more (ignored).
///
/// # C signature
/// `size_t onmk_fieldline_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_fieldline_param_count() -> usize {
    PARAM_COUNT
}

/// The default a host actually delivers for an untouched float
/// slider: `PF_FloatSliderDef`'s `dephault` field is PF_FpShort
/// (f32) while the value is PF_FpLong (f64), so a freshly applied
/// effect runs with the f32 default widened back to f64 — for Line
/// Grain that is 1.399999976158142, not 1.4. A value set explicitly
/// is stored as an exact f64. The native preview models the same
/// rule (its own `host_default`); of Fieldline's float defaults
/// only Line Grain is not exactly representable in f32, the rest
/// pass through unchanged.
fn host_default(v: f64) -> f64 {
    (v as f32) as f64
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The slots
/// are in AE units: percentages at percent scale, pixel lengths in
/// pixels, Steps as a count. The float-slider defaults pass through
/// [`host_default`], exactly as the preview builds its defaults, so
/// the array carries what the AE host delivers for an untouched
/// effect — Line Grain is 1.399999976158142, not 1.4. (Steps is an
/// integer slider; its default is an exact integer and takes no
/// widening.)
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        host_default(d.strength * 100.0),
        host_default(d.radius),
        host_default(d.flow_length),
        host_default(d.curvature * 100.0),
        host_default(d.swirl * 100.0),
        host_default(d.attract * 100.0),
        host_default(d.threshold * 100.0),
        host_default(d.smoothness * 100.0),
        host_default(d.detail * 100.0),
        host_default(d.stretch * 100.0),
        host_default(d.gate * 100.0),
        host_default(d.stretch_width),
        host_default(d.pick),
        host_default(d.stretch_swirl * 100.0),
        host_default(d.decay * 100.0),
        host_default(d.jitter * 100.0),
        host_default(d.line_draw * 100.0),
        host_default(d.line_grain),
        host_default(d.line_density * 100.0),
        host_default(d.glow * 100.0),
        host_default(d.shade * 100.0),
        host_default(d.chroma * 100.0),
        host_default(d.preserve * 100.0),
        d.steps as f64,
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; the conversion mirrors the AE boundary
/// (`fieldline_plugin`'s `settings`) at full resolution, and
/// `Settings::sanitized` then applies the original processor's
/// read-time clamps and non-finite handling, as in the core's
/// render. AE-boundary details that carry over:
///
/// - The AE host scales the pixel lengths (Radius, Flow Length,
///   Stretch Width, Stretch Pick, Line Grain) by the downsample
///   factor `ds` (one factor, the average of the axes). This ABI
///   has no downsample — hosts hand over full frames — so the
///   values apply unscaled, exactly as in an AE full-resolution
///   render (`ds = 1`).
/// - Percentages are divided by 100, as at the AE boundary.
///   Strength and Curvature are read unclamped there (the host's
///   valid range does the clamping); `sanitized` mirrors the
///   original processor's read-time rules for every parameter.
/// - Steps is a count and is never downsample-scaled, in AE or
///   here. The slot is an f64; the conversion truncates toward
///   zero (the AE slider and the C# side both carry integral
///   values), then `sanitized` clamps to the AE range 8..512.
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
        strength: v[0] / 100.0,
        radius: v[1],
        flow_length: v[2],
        curvature: v[3] / 100.0,
        swirl: v[4] / 100.0,
        attract: v[5] / 100.0,
        threshold: v[6] / 100.0,
        smoothness: v[7] / 100.0,
        detail: v[8] / 100.0,
        stretch: v[9] / 100.0,
        gate: v[10] / 100.0,
        stretch_width: v[11],
        pick: v[12],
        stretch_swirl: v[13] / 100.0,
        decay: v[14] / 100.0,
        jitter: v[15] / 100.0,
        line_draw: v[16] / 100.0,
        line_grain: v[17],
        line_density: v[18] / 100.0,
        glow: v[19] / 100.0,
        shade: v[20] / 100.0,
        chroma: v[21] / 100.0,
        preserve: v[22] / 100.0,
        steps: v[23] as i32,
    }
    .sanitized()
}

/// Run Sa_fieldline on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_fieldline_process(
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
pub unsafe extern "C" fn onmk_fieldline_process(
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

/// Validating body of [`onmk_fieldline_process`].
///
/// # Safety
/// Same contract as [`onmk_fieldline_process`].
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

    /// The default parameter array (AE order, AE units) — what the
    /// AE host delivers for an untouched effect. The Line Grain slot
    /// is the host default: the f32 `dephault` widened to f64, NOT
    /// the f64 literal 1.4. Every other float default is exactly
    /// representable in f32 and passes through unchanged.
    fn defaults() -> [f64; PARAM_COUNT] {
        [
            60.0,          // Strength (%)
            150.0,         // Radius (px)
            140.0,         // Flow Length (px)
            100.0,         // Curvature (%)
            0.0,           // Swirl (%)
            0.0,           // Attract (%)
            10.0,          // Edge Threshold (%)
            40.0,          // Smoothness (%)
            50.0,          // Detail Scale (%)
            0.0,           // Stretch (%)
            35.0,          // Stretch Gate (%)
            0.0,           // Stretch Width (px)
            4.0,           // Stretch Pick (px)
            0.0,           // Stretch Swirl (%)
            60.0,          // Stretch Decay (%)
            0.0,           // Stretch Jitter (%)
            0.0,           // Line Draw (%)
            1.4f32 as f64, // Line Grain (px) — host default (f32 widened)
            100.0,         // Line Density (%)
            0.0,           // Glow (%)
            0.0,           // Shade (%)
            0.0,           // Chroma (%)
            0.0,           // Preserve Original (%)
            192.0,         // Steps
        ]
    }

    /// The test-side twin of `settings_from`'s conversion, so the
    /// reference renders below are built from the same slot values
    /// the FFI receives.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            strength: slots[0] / 100.0,
            radius: slots[1],
            flow_length: slots[2],
            curvature: slots[3] / 100.0,
            swirl: slots[4] / 100.0,
            attract: slots[5] / 100.0,
            threshold: slots[6] / 100.0,
            smoothness: slots[7] / 100.0,
            detail: slots[8] / 100.0,
            stretch: slots[9] / 100.0,
            gate: slots[10] / 100.0,
            stretch_width: slots[11],
            pick: slots[12],
            stretch_swirl: slots[13] / 100.0,
            decay: slots[14] / 100.0,
            jitter: slots[15] / 100.0,
            line_draw: slots[16] / 100.0,
            line_grain: slots[17],
            line_density: slots[18] / 100.0,
            glow: slots[19] / 100.0,
            shade: slots[20] / 100.0,
            chroma: slots[21] / 100.0,
            preserve: slots[22] / 100.0,
            steps: slots[23] as i32,
        }
        .sanitized()
    }

    fn fixture(name: &str) -> Image {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../testdata")
            .join(name);
        ae_preview::read_png(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// The parity fixtures are 1920x1080, where a single Fieldline
    /// render cost ~56 s at the defaults and ~600 s with the
    /// line/glow post when this size was chosen (~3.6 s / ~27 s CPU
    /// since the 2026-11-28 line_glow round) — running the
    /// whole case set at full size, twice per case (FFI + core),
    /// would take the better part of an hour. The wrapper's job is
    /// to hand (image, parameters) to the core unchanged, which is
    /// size-independent: both sides below run identical code on
    /// identical pixels. So the fixture test uses the parity images
    /// box-averaged 4x4 down to 480x270 (the 1080p AE <-> preview
    /// parity itself is already pinned by scripts/cloud/parity.py).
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
            onmk_fieldline_process(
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

    /// One parity case: the host defaults with the given slot edits
    /// (explicitly set values are exact f64, as at the AE boundary).
    fn case(edits: &[(usize, f64)]) -> [f64; PARAM_COUNT] {
        let mut p = defaults();
        for &(slot, value) in edits {
            p[slot] = value;
        }
        p
    }

    /// Premultiply a straight image the way `encode_rgba32f` does
    /// (one f32 multiply per channel). FFI output lives in
    /// premultiplied space, so fixture comparisons happen there:
    /// Fieldline computes its output alpha itself (the advect
    /// resamples the source alpha and the stretch composite pulls
    /// alpha toward 1), so the straight and premultiplied forms can
    /// genuinely differ where the output alpha is below 1.
    fn premult(img: &Image) -> Vec<[f32; 4]> {
        img.pixels
            .iter()
            .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
            .collect()
    }

    /// The ABI output must equal the core's own `effect::render`
    /// bit-for-bit on the parity cases (same parameter sets as
    /// scripts/cloud/parity/fieldline.toml). Coverage, reduced for
    /// the core's render cost (see `fixture_small`): ALL 11 cases
    /// on test01 at 480x270 through both a tight and a padded
    /// stride, and a representative subset (default / strong_flow /
    /// line_glow) on test02 at 480x270 through a tight stride. The
    /// comparison is in premultiplied space (see `premult`).
    /// Unedited slots carry the host defaults — including Line
    /// Grain's f32 widening — exactly as the parity TOML's preview
    /// side does.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // Slot indices: 0 Strength, 1 Radius, 2 Flow Length,
        // 3 Curvature, 4 Swirl, 5 Attract, 6 Edge Threshold,
        // 7 Smoothness, 8 Detail Scale, 9 Stretch, 10 Stretch Gate,
        // 11 Stretch Width, 12 Stretch Pick, 13 Stretch Swirl,
        // 14 Stretch Decay, 15 Stretch Jitter, 16 Line Draw,
        // 17 Line Grain, 18 Line Density, 19 Glow, 20 Shade,
        // 21 Chroma, 22 Preserve Original, 23 Steps.
        let cases: [(&str, [f64; PARAM_COUNT]); 11] = [
            ("default", case(&[])),
            ("identity", case(&[(0, 0.0)])),
            ("strong_flow", case(&[(0, 100.0), (2, 300.0)])),
            ("swirl_attract", case(&[(4, 60.0), (5, -40.0), (3, 200.0)])),
            (
                "stretch_on",
                case(&[(9, 80.0), (10, 20.0), (11, 6.0), (12, 10.0), (14, 40.0)]),
            ),
            ("line_glow", case(&[(16, 70.0), (19, 50.0), (17, 2.5)])),
            ("chroma_shade", case(&[(21, 80.0), (20, -60.0)])),
            ("preserve50", case(&[(0, 120.0), (22, 50.0)])),
            ("jitter", case(&[(9, 60.0), (10, 10.0), (15, 70.0)])),
            (
                "detail_smooth",
                case(&[(8, 90.0), (7, 80.0), (6, 25.0), (1, 300.0)]),
            ),
            ("steps_min", case(&[(23, 8.0), (2, 40.0)])),
        ];
        let img = fixture_small("test01_1920x1080.png");
        for (case_name, params) in &cases {
            let expected = premult(&effect::render(settings_of(params), &img));
            for pad in [0usize, 64] {
                let got = ffi_float(&img, params, pad);
                assert_eq!(got, expected, "test01 case {case_name} pad {pad}");
            }
        }
        let img = fixture_small("test02_1920x1080.png");
        for (case_name, params) in [
            ("default", cases[0].1),
            ("strong_flow", cases[2].1),
            ("line_glow", cases[5].1),
        ] {
            let expected = premult(&effect::render(settings_of(&params), &img));
            let got = ffi_float(&img, &params, 0);
            assert_eq!(got, expected, "test02 case {case_name}");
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
            onmk_fieldline_process(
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

    /// Strength 0 with the remaining defaults is Fieldline's exact
    /// identity parameter set (every feature is off, so the render
    /// reduces to the post pass's final clamp, which is a no-op on
    /// in-range opaque input), so the BGRA8 path must round-trip
    /// opaque input byte-for-byte under it.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let params = case(&[(0, 0.0)]);
        let (code, got) = run_bgra8(&bytes, w, h, &params);
        assert_eq!(code, ONMK_OK);
        assert_eq!(got, bytes);
    }

    /// The 8-bit path and the float path must agree exactly on opaque
    /// input: both decode to the same f32 image, so both encode the
    /// same core output.
    #[test]
    fn bgra8_matches_float_path_on_opaque_input() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        for params in [
            defaults(),
            // The stretch pipeline (priority + propagation + composite).
            case(&[(9, 80.0), (10, 20.0), (11, 6.0), (12, 10.0), (14, 40.0)]),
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
    /// not the input: Fieldline computes its output alpha itself
    /// (the advect resamples alpha; the post clamp bounds colour by
    /// alpha without changing it here).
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
        assert_eq!(onmk_fieldline_param_count(), PARAM_COUNT);
        // The slot defaults derive from `Settings::default()` through
        // the host's f32 `dephault` widening. Line Grain is the one
        // default that changes bits: 1.4f32 widened is not the f64
        // literal 1.4.
        assert_eq!(
            default_slots(),
            defaults(),
            "defaults derive from Settings through host_default"
        );
        assert_eq!(default_slots()[17], 1.4f32 as f64);
        assert_ne!(default_slots()[17], 1.4);
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        // Null params -> all defaults; must equal the default float
        // run, and both must equal the core render at the settings an
        // untouched AE effect runs with: `Settings::default()` with
        // Line Grain replaced by its host (f32-widened) value.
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
                onmk_fieldline_process(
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
        let mut host = Settings::default();
        host.line_grain = host_default(host.line_grain);
        let core_default = effect::render(host, &img);
        let mut want = Vec::with_capacity(stride * h);
        for px in premult(&core_default) {
            for v in px {
                want.extend_from_slice(&v.to_ne_bytes());
            }
        }
        assert_eq!(out_null, want, "null params render the AE host defaults");
        // A short array fills only the leading slots; the rest default.
        // Here the leading slot carries Strength = 120: the output
        // must equal the full-length array with the same leading
        // value, and differ from the defaults run.
        let lead = case(&[(0, 120.0)]);
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "strength 120 differs from 60");
        // Extra values are ignored.
        let mut extra = dflt.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_fieldline_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
