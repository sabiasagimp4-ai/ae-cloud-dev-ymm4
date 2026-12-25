//! Sa_inshou for non-AE hosts: a small, stable C ABI around the same
//! `effect.rs` that the After Effects plug-in (`sa_inshou_plugin`) and
//! the native preview (`sa_inshou_preview`) compile. The first consumer
//! is the YMM4 video-effect plug-in in `tracks/08_sa_inshou/ymm4/`; the
//! ABI is documented in this crate's `README.md`. The shape mirrors
//! `spectral_ffi` (Track 16) and `xdog_ffi` (Track 49).
//!
//! The wrapper is stateless: the effect core is a pure function of
//! (image, parameters, frame), so the ABI needs no instance handle and
//! is safe to call from any thread, including concurrently. All
//! pixel-format conversion (premultiplied BGRA8 / RGBA32F, as
//! Direct2D hands frames to YMM4 processors) happens here.
//!
//! Time: the core's only time dependence is the `Animate` option,
//! which re-seeds the stroke layout every `Hold` frames
//! (`frame.div_euclid(hold)` inside the core's plan). The ABI
//! therefore carries the frame number as one extra f64 slot after the
//! AE parameter slots (the `glitchchroma_ffi` / `filmkake_ffi`
//! precedent); hosts pass the current item frame. With `Animate` off
//! the frame is ignored, exactly as in AE. No past frames are read:
//! the AE plug-in itself renders each frame from that frame alone
//! (plus a margin of the same frame's layer).
//!
//! A panic never crosses the boundary: `onmk_sa_inshou_process`
//! catches unwinds and reports `ONMK_ERR_PANIC`.

// `effect.rs` also carries the AE-facing entry points
// (`render_region`, `render_region_at`, `render_with_workers`,
// `margin`) that the SmartFX checkout uses; the FFI only needs
// `render`, so those are dead code in this crate.
#[allow(dead_code)]
#[path = "../../sa_inshou_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::{decode_row_bgra8, encode_row_bgra8};
use ae_plugin_kit::pixels::Rgba;
use effect::{Settings, Shared};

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

/// Number of `f64` slots in the flat parameter array: the 15 AE
/// parameters in AE order (all scalars — this effect has no colours
/// or popups to expand; the checkbox is a 0/1 slot), followed by ONE
/// extra slot that is not an AE parameter:
///
/// Size (px), Length (x), Density (%), Detail (%), Follow (%),
/// Angle (degrees), Jitter (degrees), Split (%), Lightness (%),
/// Seed (int), Animate (0/1), Hold (int), Mix (%), Flatten (%),
/// Texture (%), **Frame**.
///
/// The Frame slot carries the current layer/item frame number (the
/// same value the AE plug-in derives from `current_time / time_step`,
/// floored). It only matters when Animate is on: the core re-seeds
/// every Hold frames from `frame.div_euclid(hold)`.
pub const PARAM_COUNT: usize = 16;

/// Index of the extra time slot (the frame number).
pub const FRAME_SLOT: usize = 15;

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

/// Number of `f64` parameter slots [`onmk_sa_inshou_process`]
/// understands (15 AE parameters + the frame slot). Hosts pass their
/// values in the AE plug-in's parameter order and may pass fewer (the
/// rest take the plug-in defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_sa_inshou_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_sa_inshou_param_count() -> usize {
    PARAM_COUNT
}

/// The flat default array, in slot order, taken from the core's own
/// `Settings::default` so the two can never drift apart. The slots are
/// in AE units: percents at percent scale (converted in f32, as at the
/// AE boundary, so the values are the exact AE defaults), the seed
/// and hold as integers, Animate as 0/1 and the frame as a count.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    [
        d.size as f64,
        d.length as f64,
        (d.density * 100.0) as f64,
        (d.detail * 100.0) as f64,
        (d.follow * 100.0) as f64,
        d.angle as f64,
        d.jitter as f64,
        (d.split * 100.0) as f64,
        (d.lightness * 100.0) as f64,
        d.seed as f64,
        if d.animate { 1.0 } else { 0.0 },
        d.hold as f64,
        (d.mix * 100.0) as f64,
        (d.flatten * 100.0) as f64,
        (d.texture * 100.0) as f64,
        d.frame as f64,
    ]
}

/// AE stores angle parameters as 16.16 fixed point, so the value the
/// plug-in reads back is the degrees snapped to a 1/65536 grid (the
/// native preview's `parse_settings` applies the same snap). Mirror
/// it here so a slot value lands on the same core value as in AE.
fn quantize_angle(degrees: f32) -> f32 {
    ((degrees as f64 * 65536.0).round() as i32 as f32) / 65536.0
}

/// The frame number carried by the time slot. Hosts pass an integer
/// (exactly representable in f64); fractional values are rounded and
/// a non-finite value falls back to frame 0.
fn frame_from_slot(v: f64) -> i64 {
    if v.is_finite() {
        v.round() as i64
    } else {
        0
    }
}

/// Build the core settings from the flat parameter array. Missing
/// entries (short array or null pointer) fall back to the AE plug-in
/// defaults; the unit conversion mirrors the AE boundary
/// (`sa_inshou_plugin`'s `settings`): percents are divided by 100 in
/// f32, the integer sliders truncate toward zero (the AE sliders are
/// integers already), the checkbox is any-nonzero, and the angle is
/// snapped to AE's 16.16 fixed-point grid. Range clamping and
/// non-finite handling then happen in the core's plan, exactly as at
/// the AE boundary. Two AE-boundary details carry over:
///
/// - The AE host scales the stroke geometry by the downsample factor
///   `ds`; this ABI has no downsample — hosts hand over full frames —
///   so `downsample` is fixed at (1, 1), exactly as in an AE
///   full-resolution render.
/// - The stroke grid is anchored to the layer's (0, 0); the ABI
///   passes whole frames, so the grid anchors to the frame's
///   top-left here (see the README for the phase difference).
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
        size: v[0] as f32,
        length: v[1] as f32,
        density: (v[2] as f32) / 100.0,
        detail: (v[3] as f32) / 100.0,
        follow: (v[4] as f32) / 100.0,
        angle: quantize_angle(v[5] as f32),
        jitter: v[6] as f32,
        split: (v[7] as f32) / 100.0,
        lightness: (v[8] as f32) / 100.0,
        seed: v[9] as i32,
        animate: v[10] != 0.0,
        hold: v[11] as i32,
        mix: (v[12] as f32) / 100.0,
        flatten: (v[13] as f32) / 100.0,
        texture: (v[14] as f32) / 100.0,
        frame: frame_from_slot(v[FRAME_SLOT]),
        downsample: effect::Downsample::default(),
    }
}

/// Run Sa_inshou on one frame. See this crate's `README.md` for the
/// full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_sa_inshou_process(
///     const uint8_t* in_ptr, int32_t in_stride,
///     uint8_t* out_ptr, int32_t out_stride,
///     int32_t width, int32_t height, int32_t format,
///     const double* params, size_t params_len);
/// ```
/// Strides are in bytes and may exceed the tight row size (padding is
/// skipped). `in_ptr` and `out_ptr` may be the same buffer (in-place).
/// `params` may be null, in which case every parameter (and the frame)
/// takes its default.
///
/// # Safety
/// The caller must guarantee: `in_ptr`/`out_ptr` point to buffers of
/// at least `stride * (height - 1) + width * bytes_per_pixel` bytes
/// with the given strides, valid for reads/writes respectively for
/// the duration of the call; `params`, when non-null, points to
/// `params_len` readable `f64` values. The function is re-entrant and
/// thread-safe.
#[no_mangle]
pub unsafe extern "C" fn onmk_sa_inshou_process(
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

/// Validating body of [`onmk_sa_inshou_process`].
///
/// # Safety
/// Same contract as [`onmk_sa_inshou_process`].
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
    let (from, to) = (Shared(in_ptr.cast_mut()), Shared(out_ptr));
    let settings = settings_from(params, params_len);
    let bytes = format == ONMK_FORMAT_BGRA8_PREMULT;
    // The rows are read before the first pixel is written, so both buffers may
    // be the same.
    let read = |y: usize, row: &mut [Rgba]| {
        // SAFETY: strides validated above; the caller guarantees the buffers
        // are large enough and, for the float format, aligned to 4 bytes (see
        // the ABI contract).
        let src = unsafe { slice::from_raw_parts(from.at(y * in_stride), w * bytes_per_pixel) };
        if bytes {
            return decode_row_bgra8(src, row);
        }
        // SAFETY: as above.
        let src = unsafe { slice::from_raw_parts(src.as_ptr().cast::<Rgba>(), w) };
        for (&[r, g, b, a], d) in src.iter().zip(row) {
            let straight = |c: f32| if a > 0.0 { c / a } else { 0.0 };
            *d = [straight(r), straight(g), straight(b), a];
        }
    };
    let write = |x: usize, y: usize, row: &[Rgba]| {
        let at = y * out_stride + x * bytes_per_pixel;
        // SAFETY: as for `read`; no two calls get the same pixels.
        let dst = unsafe { slice::from_raw_parts_mut(to.at(at), row.len() * bytes_per_pixel) };
        if bytes {
            return encode_row_bgra8(row, dst);
        }
        // SAFETY: as above.
        let dst = unsafe { slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Rgba>(), row.len()) };
        for (&[r, g, b, a], d) in row.iter().zip(dst) {
            *d = [r * a, g * a, b * a, a];
        }
    };
    let all = Region {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    let workers = effect::workers(w * h);
    effect::render_rows(settings, (w, h), all, (0, 0), workers, read, write);
    ONMK_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::host_pixels::to_u8;
    use ae_plugin_kit::image::Image;
    use std::path::PathBuf;

    /// The default parameter array (AE order, AE units; last slot =
    /// frame). Every percent default is exact in f32 (the fractions
    /// 1.0 / 0.5 / 0.8 / 0.35 / 0.1 scale back to whole percents), so
    /// the slots carry the clean AE values.
    const DEFAULTS: [f64; PARAM_COUNT] = [
        10.0,  // Size (px)
        2.5,   // Length (x)
        100.0, // Density (%)
        50.0,  // Detail (%)
        80.0,  // Follow (%)
        30.0,  // Angle (degrees)
        15.0,  // Jitter (degrees)
        35.0,  // Split (%)
        10.0,  // Lightness (%)
        1.0,   // Seed
        0.0,   // Animate (off)
        1.0,   // Hold (frames)
        100.0, // Mix (%)
        80.0,  // Flatten (%)
        50.0,  // Texture (%)
        0.0,   // Frame
    ];

    /// The test-side twin of `settings_from`: build the reference
    /// settings from a full slot array through the very same
    /// conversion the FFI applies.
    fn settings_of(slots: &[f64; PARAM_COUNT]) -> Settings {
        settings_from(slots.as_ptr(), PARAM_COUNT)
    }

    /// One parity case: the defaults with the given slot edits.
    fn case(edits: &[(usize, f64)]) -> [f64; PARAM_COUNT] {
        let mut p = DEFAULTS;
        for &(slot, value) in edits {
            p[slot] = value;
        }
        p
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
    /// it is the premultiplication of it.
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
            onmk_sa_inshou_process(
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
    /// bit-for-bit on the parity fixtures (same images and parameter
    /// sets as scripts/cloud/parity/inshou.toml), through both a
    /// tight and a padded stride. The comparison is in premultiplied
    /// space (identical to the straight output wherever the output
    /// alpha is 1).
    #[test]
    fn ffi_matches_core_render_on_parity_fixtures() {
        // Slot indices: 0 Size, 1 Length, 2 Density, 3 Detail,
        // 4 Follow, 5 Angle, 6 Jitter, 7 Split, 8 Lightness, 9 Seed,
        // 10 Animate, 11 Hold, 12 Mix, 13 Flatten, 14 Texture,
        // 15 Frame.
        let cases: [(&str, [f64; PARAM_COUNT]); 10] = [
            ("default", case(&[])),
            ("small_short", case(&[(0, 4.0), (1, 1.5)])),
            (
                "large_detail100_follow30",
                case(&[(0, 20.0), (3, 100.0), (4, 30.0)]),
            ),
            ("density60_nodetail", case(&[(2, 60.0), (3, 0.0)])),
            (
                "angle120_jitter45_fixed",
                case(&[(5, 120.0), (6, 45.0), (4, 0.0)]),
            ),
            (
                "split100_light40_seed7",
                case(&[(7, 100.0), (8, 40.0), (9, 7.0)]),
            ),
            ("nosplit_mix50", case(&[(7, 0.0), (8, 0.0), (12, 50.0)])),
            (
                "animate_hold3_seed42",
                case(&[(10, 1.0), (11, 3.0), (9, 42.0)]),
            ),
            ("raw_colour_no_texture", case(&[(13, 0.0), (14, 0.0)])),
            (
                "flat100_texture100_size6",
                case(&[(13, 100.0), (14, 100.0), (0, 6.0)]),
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

    /// The frame slot drives the Animate re-seeding exactly as the AE
    /// plug-in's frame number does: with Hold = 3, frames 0 and 2 sit
    /// in the same seed epoch (identical output), frame 3 opens the
    /// next epoch (different layout, bit-equal to the core render at
    /// frame 3), and with Animate off the frame cannot change
    /// anything.
    #[test]
    fn frame_slot_drives_the_animate_reseed() {
        let img = synthetic_opaque(128, 96);
        let base = case(&[(10, 1.0), (11, 3.0), (9, 42.0)]);
        let mut f2 = base;
        f2[FRAME_SLOT] = 2.0;
        let mut f3 = base;
        f3[FRAME_SLOT] = 3.0;
        let out0 = ffi_float(&img, &base, 0);
        assert_eq!(
            out0,
            effect::render(settings_of(&base), &img).pixels,
            "frame 0 must match the core render at frame 0"
        );
        assert_eq!(ffi_float(&img, &f2, 0), out0, "frames 0..2 share an epoch");
        let out3 = ffi_float(&img, &f3, 0);
        assert_eq!(
            out3,
            effect::render(settings_of(&f3), &img).pixels,
            "frame 3 must match the core render at frame 3"
        );
        assert_ne!(out3, out0, "frame 3 re-seeds the stroke layout");
        // Animate off: the frame slot is ignored.
        let mut off9 = case(&[]);
        off9[FRAME_SLOT] = 9.0;
        assert_eq!(
            ffi_float(&img, &off9, 0),
            ffi_float(&img, &DEFAULTS, 0),
            "with Animate off the frame must not matter"
        );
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
            onmk_sa_inshou_process(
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

    /// Mix = 0 is this effect's exact identity parameter (the core
    /// cross-fades toward the untouched original in premultiplied
    /// space; there is no Amount parameter), so the BGRA8 path must
    /// round-trip opaque input byte-for-byte under it.
    #[test]
    fn bgra8_identity_roundtrip_is_byte_exact() {
        let (w, h) = (96, 64);
        let img = synthetic_opaque(w, h);
        let mut bytes = Vec::with_capacity(w * h * 4);
        for px in &img.pixels {
            bytes.extend_from_slice(&[to_u8(px[2]), to_u8(px[1]), to_u8(px[0]), 255]);
        }
        let (code, got) = run_bgra8(&bytes, w, h, &case(&[(12, 0.0)]));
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
    /// bit-for-bit.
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
        assert_eq!(onmk_sa_inshou_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), DEFAULTS, "defaults derive from Settings");
        assert_eq!(
            settings_from(std::ptr::null(), 0),
            Settings::default(),
            "null params must rebuild the core defaults exactly"
        );
        // The angle snap: 30.05 degrees is not on AE's 16.16 grid.
        assert_eq!(quantize_angle(30.05), 30.0500030517578125);
        assert_eq!(quantize_angle(120.0), 120.0);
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
                onmk_sa_inshou_process(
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
        // Here the leading slot carries Size = 4 (small_short): the
        // output must equal the full-length array with the same
        // leading value, and differ from the defaults run.
        let lead = case(&[(0, 4.0)]);
        let out_short = run(lead.as_ptr(), 1);
        let out_lead = run(lead.as_ptr(), PARAM_COUNT);
        assert_eq!(out_short, out_lead);
        assert_ne!(out_short, out_full, "size 4 strokes differ from size 10");
        // Extra values are ignored.
        let mut extra = DEFAULTS.to_vec();
        extra.extend_from_slice(&[123.0, -45.0]);
        assert_eq!(run(extra.as_ptr(), extra.len()), out_full);
        // Error paths.
        let mut out = vec![0u8; stride * h];
        let base = |ip: *const u8, op: *mut u8, wd: i32, ht: i32, fmt: i32, is: i32| unsafe {
            onmk_sa_inshou_process(ip, is, op, is, wd, ht, fmt, std::ptr::null(), 0)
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
