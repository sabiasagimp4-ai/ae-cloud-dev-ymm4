//! Voronize for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`voronize_plugin`) and
//! the native preview (`voronize_preview`) compile. The first consumer
//! is the YMM4 video-effect plug-in in `tracks/35_voronize/ymm4/`; the
//! ABI is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16), `xdog_ffi` (Track 49) and
//! `hexpixel_ffi` (Track 45) exactly.
//!
//! The wrapper is stateless: with no Map Layer chosen the effect core
//! is a pure function of (image, parameters) — the density map is the
//! frame itself, which is also the AE plug-in's behaviour when its
//! Map Layer parameter is unset (and the only behaviour its legacy
//! Render path has). The ABI therefore needs no instance handle and
//! no second image input, and is safe to call from any thread,
//! including concurrently. All pixel-format conversion
//! (premultiplied BGRA8 / RGBA32F, as Direct2D hands frames to YMM4
//! processors) happens here.
//!
//! The Voronoi grid is anchored at the centre of the frame here:
//! the ABI passes whole frames, so the FFI output is
//! `effect::render` of the full frame, bit for bit. The density
//! analysis, the scatter and Corner Smooth are whole-frame too, so
//! the population the effect sees is the frame the host hands over.
//!
//! A panic never crosses the boundary: `onmk_voronize_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_region`, `render_with_map`, `render_with_workers` — the
// region/layer renders the SmartFX checkout uses) and a ported math
// surface the renderer itself does not call; the FFI only needs
// `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../voronize_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{DensityMode, OutputMode, SampleMode, Settings, MAX_SEED, MIN_SEED};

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
/// plug-in's parameter order, with the Edge Color expanded to its
/// R, G, B components. The AE plug-in has 25 parameters; the Map
/// Layer parameter (index 9) is a layer reference and has no slot —
/// through this ABI the density map is always the frame itself, the
/// parameter's unset behaviour. The remaining 24 parameters, with
/// the colour at 3 slots, give 26 slots:
/// Cell Size, Independent Width/Height, Cell Width, Cell Height,
/// Jitter (%), Seed, Sample Mode, Density Mode, Invert Map,
/// Map Black Point (%), Map White Point (%), Map Gamma,
/// Density Strength (%), Min Density (%), Edge Detect Gain,
/// Show Outline, Edge Width, Edge Color (R, G, B), Edge Opacity (%),
/// Hard Edge, Output Mode, Amount (%), Corner Smooth (%),
/// Crop to Source Bounds.
pub const PARAM_COUNT: usize = 26;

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

/// Number of `f64` parameter slots [`onmk_voronize_process`]
/// understands. Hosts pass their values in the AE plug-in's parameter
/// order (the colour expanded to R, G, B slots) and may pass fewer
/// (the rest take the plug-in defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_voronize_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_voronize_param_count() -> usize {
    PARAM_COUNT
}

/// Checkbox default as a slot value, as the C# side passes it.
fn checkbox_slot(on: bool) -> f64 {
    if on {
        1.0
    } else {
        0.0
    }
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. Percent
/// slots are built with the AE registration's own expressions
/// (`(fraction * 100.0)` in f32, then widened), so each default is
/// the exact value the AE host registers — e.g. Min Density is
/// exactly 10, not an f64 widening of the f32 fraction 0.1.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.cell_size as f64,
        checkbox_slot(d.independent_size),
        d.cell_width as f64,
        d.cell_height as f64,
        (d.jitter * 100.0) as f64,
        d.seed as f64,
        SampleMode::DEFAULT as i32 as f64,
        DensityMode::DEFAULT as i32 as f64,
        checkbox_slot(d.invert_map),
        (d.levels_black * 100.0) as f64,
        (d.levels_white * 100.0) as f64,
        d.levels_gamma as f64,
        (d.density_strength * 100.0) as f64,
        (d.min_density * 100.0) as f64,
        d.edge_detect_gain as f64,
        checkbox_slot(d.edge_on),
        d.edge_width as f64,
        d.edge_color[0] as f64,
        d.edge_color[1] as f64,
        d.edge_color[2] as f64,
        (d.edge_opacity * 100.0) as f64,
        checkbox_slot(d.hard_edge),
        OutputMode::DEFAULT as i32 as f64,
        (d.amount * 100.0) as f64,
        (d.corner_smooth * 100.0) as f64,
        checkbox_slot(d.crop_to_source_bounds),
    ]
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; the unit conversion mirrors the AE boundary
/// (`voronize_plugin`'s `settings`): percents are divided by 100 in
/// f64 and narrowed to f32, popups go through the core's own
/// `from_popup`, checkboxes are `!= 0`, and Seed — an integer slider
/// at the AE boundary — is truncated toward zero and clamped to its
/// valid range. Two AE-boundary details carry over:
///
/// - Cell sizes and Edge Width are scaled there by the host
///   downsample factor; this ABI has no downsample — hosts hand over
///   full frames — so `downsample` is fixed at 1 and the sizes apply
///   unscaled, exactly as in an AE full-resolution render.
/// - There is no Map Layer slot: the core is called through
///   `effect::render`, which maps the frame onto itself, exactly
///   like the AE plug-in with its Map Layer parameter unset.
///   (Crop to Source Bounds has a slot for order fidelity; the core
///   never reads it — it is a no-op in the whole-layer model.)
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
        cell_size: v[0] as f32,
        independent_size: v[1] != 0.0,
        cell_width: v[2] as f32,
        cell_height: v[3] as f32,
        jitter: (v[4] / 100.0) as f32,
        seed: (v[5] as i32).clamp(MIN_SEED, MAX_SEED),
        sample_mode: SampleMode::from_popup(v[6] as i32),
        density_mode: DensityMode::from_popup(v[7] as i32),
        invert_map: v[8] != 0.0,
        levels_black: (v[9] / 100.0) as f32,
        levels_white: (v[10] / 100.0) as f32,
        levels_gamma: v[11] as f32,
        density_strength: (v[12] / 100.0) as f32,
        min_density: (v[13] / 100.0) as f32,
        edge_detect_gain: v[14] as f32,
        edge_on: v[15] != 0.0,
        edge_width: v[16] as f32,
        edge_color: [v[17] as f32, v[18] as f32, v[19] as f32],
        edge_opacity: (v[20] / 100.0) as f32,
        hard_edge: v[21] != 0.0,
        output_mode: OutputMode::from_popup(v[22] as i32),
        amount: (v[23] / 100.0) as f32,
        corner_smooth: (v[24] / 100.0) as f32,
        crop_to_source_bounds: v[25] != 0.0,
        downsample: 1.0,
    }
}

/// Run Voronize on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_voronize_process(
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
pub unsafe extern "C" fn onmk_voronize_process(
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

/// Validating body of [`onmk_voronize_process`].
///
/// # Safety
/// Same contract as [`onmk_voronize_process`].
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
    let rendered = effect::render(&settings, &decoded);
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

    /// The default parameter array (AE order, AE units; the Map
    /// Layer parameter has no slot). Slot indices:
    /// 0 Cell Size, 1 Independent Width/Height, 2 Cell Width,
    /// 3 Cell Height, 4 Jitter %, 5 Seed, 6 Sample Mode,
    /// 7 Density Mode, 8 Invert Map, 9 Map Black Point %,
    /// 10 Map White Point %, 11 Map Gamma, 12 Density Strength %,
    /// 13 Min Density %, 14 Edge Detect Gain, 15 Show Outline,
    /// 16 Edge Width, 17..19 Edge Color RGB, 20 Edge Opacity %,
    /// 21 Hard Edge, 22 Output Mode, 23 Amount %,
    /// 24 Corner Smooth %, 25 Crop to Source Bounds.
    const DEFAULTS: [f64; PARAM_COUNT] = [
        24.0,  // Cell Size (px)
        0.0,   // Independent Width/Height (off)
        24.0,  // Cell Width (px)
        24.0,  // Cell Height (px)
        100.0, // Jitter (%)
        1.0,   // Seed
        1.0,   // Sample Mode = Center
        1.0,   // Density Mode = Uniform
        0.0,   // Invert Map (off)
        0.0,   // Map Black Point (%)
        100.0, // Map White Point (%)
        1.0,   // Map Gamma
        100.0, // Density Strength (%)
        10.0,  // Min Density (%)
        10.0,  // Edge Detect Gain
        1.0,   // Show Outline (on)
        0.0,   // Edge Width (px)
        0.0, 0.0, 0.0,   // Edge Color = black
        100.0, // Edge Opacity (%)
        0.0,   // Hard Edge (off)
        1.0,   // Output Mode = Image
        100.0, // Amount (%)
        50.0,  // Corner Smooth (%)
        0.0,   // Crop to Source Bounds (off)
    ];

    /// The test-side twin of `settings_from`'s conversion, so the
    /// reference renders below are built from the same slot values
    /// the FFI receives.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        Settings {
            cell_size: slots[0] as f32,
            independent_size: slots[1] != 0.0,
            cell_width: slots[2] as f32,
            cell_height: slots[3] as f32,
            jitter: (slots[4] / 100.0) as f32,
            seed: (slots[5] as i32).clamp(MIN_SEED, MAX_SEED),
            sample_mode: SampleMode::from_popup(slots[6] as i32),
            density_mode: DensityMode::from_popup(slots[7] as i32),
            invert_map: slots[8] != 0.0,
            levels_black: (slots[9] / 100.0) as f32,
            levels_white: (slots[10] / 100.0) as f32,
            levels_gamma: slots[11] as f32,
            density_strength: (slots[12] / 100.0) as f32,
            min_density: (slots[13] / 100.0) as f32,
            edge_detect_gain: slots[14] as f32,
            edge_on: slots[15] != 0.0,
            edge_width: slots[16] as f32,
            edge_color: [slots[17] as f32, slots[18] as f32, slots[19] as f32],
            edge_opacity: (slots[20] / 100.0) as f32,
            hard_edge: slots[21] != 0.0,
            output_mode: OutputMode::from_popup(slots[22] as i32),
            amount: (slots[23] / 100.0) as f32,
            corner_smooth: (slots[24] / 100.0) as f32,
            crop_to_source_bounds: slots[25] != 0.0,
            downsample: 1.0,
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
    /// it is the premultiplication of it (Voronize takes each output
    /// pixel's alpha from its cell's sampled pixel — or writes 1 in
    /// the diagnostic Output Modes — so the output alpha varies).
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
            onmk_voronize_process(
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
        let mut p = DEFAULTS;
        for &(slot, value) in edits {
            p[slot] = value;
        }
        p
    }

    /// The ABI output must equal the core's own `effect::render`
    /// bit-for-bit on the parity fixtures (same images and parameter
    /// sets as scripts/cloud/parity/voronize.toml — all self-map
    /// cases, as aexlo cannot set the Map Layer either), through
    /// both a tight and a padded stride. The comparison is in
    /// premultiplied space, the FFI's output format.
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        let cases: [(&str, [f64; PARAM_COUNT]); 19] = [
            ("default", case(&[])),
            ("density_luminance", case(&[(7, 2.0)])),
            ("density_saturation", case(&[(7, 3.0)])),
            ("density_hue", case(&[(7, 4.0)])),
            ("density_edge", case(&[(7, 5.0)])),
            ("independent_size", case(&[(1, 1.0), (2, 40.0), (3, 12.0)])),
            (
                "independent_density",
                case(&[(1, 1.0), (2, 40.0), (3, 12.0), (7, 2.0)]),
            ),
            ("sample_average", case(&[(6, 2.0)])),
            ("output_borders", case(&[(22, 2.0)])),
            ("output_distance", case(&[(22, 3.0)])),
            ("output_seeds", case(&[(22, 4.0)])),
            ("hard_edge", case(&[(16, 3.0), (21, 1.0)])),
            ("soft_outline", case(&[(16, 2.0), (20, 60.0)])),
            (
                "levels_invert",
                case(&[(7, 2.0), (8, 1.0), (9, 10.0), (10, 90.0), (11, 2.0)]),
            ),
            ("amount_50", case(&[(23, 50.0)])),
            ("corner_off", case(&[(24, 0.0)])),
            ("seed_7", case(&[(5, 7.0)])),
            ("small_cells", case(&[(0, 8.0)])),
            ("big_cells", case(&[(0, 64.0)])),
        ];
        for name in ["test01_1920x1080.png", "test02_1920x1080.png"] {
            let img = fixture(name);
            assert!(
                img.pixels.iter().all(|p| p[3] == 1.0),
                "{name} fixture is opaque"
            );
            for (case_name, params) in cases {
                let expected = effect::render(&settings_of(&params), &img);
                // The FFI writes premultiplied data; compare against
                // the premultiplication of the core's straight output
                // (identical to it wherever the output alpha is 1;
                // cells whose site falls outside the frame sample
                // transparent and keep alpha 0 even on opaque input,
                // and the diagnostic modes write alpha 1 themselves).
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
            onmk_voronize_process(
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

    /// Amount 0 is Voronize's exact identity parameter set (the core
    /// cross-fades toward the untouched original in premultiplied
    /// space; its own unit test pins Amount 0 as bit-identical), so
    /// the BGRA8 path must round-trip opaque input byte-for-byte
    /// under it.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let (code, got) = run_bgra8(&bytes, w, h, &case(&[(23, 0.0)]));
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
        for params in [DEFAULTS, case(&[(7, 2.0), (16, 2.0), (20, 60.0)])] {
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
    /// not the input: each output pixel takes its colour AND alpha
    /// from its cell's sampled pixel (sites outside the frame sample
    /// transparent), so the output is a mosaic of the input, not the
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
        let params = DEFAULTS;
        let expected = effect::render(&settings_of(&params), &img);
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
        assert_eq!(onmk_voronize_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), DEFAULTS, "defaults derive from Settings");
        assert_eq!(
            settings_of(&DEFAULTS),
            Settings::default(),
            "the default slots convert back to the core defaults \
             (downsample is 1 on both sides)"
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
                onmk_voronize_process(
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
        // Here the leading slot carries Cell Size = 8 (small_cells):
        // the output must equal the full-length array with the same
        // leading value, and differ from the defaults run.
        let lead = case(&[(0, 8.0)]);
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "size 8 cells differ from size 24");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_voronize_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
