//! Grain for YMM4: a small C ABI around `effect.rs`, in the same shape as
//! the other `*_ffi` crates (see `README.md`). There is no After Effects
//! version of this effect.
//!
//! Stateless and safe to call from any thread. A panic never crosses the
//! boundary: `onmk_grain_process` reports `ONMK_ERR_PANIC`.

mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{Blend, Preset, Settings};

/// ABI version returned by [`onmk_abi_version`]. Bump on any
/// breaking change to the exported signatures or the
/// format/status constants.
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

/// Number of `f64` slots in the flat parameter array; the table is in
/// this crate's `README.md`.
pub const PARAM_COUNT: usize = 29;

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

/// Number of `f64` parameter slots [`onmk_grain_process`] understands.
/// Hosts may pass fewer (the rest take the defaults) or more (ignored).
///
/// # C signature
/// `size_t onmk_grain_param_count(void)`
#[no_mangle]
pub extern "C" fn onmk_grain_param_count() -> usize {
    PARAM_COUNT
}

/// The defaults of the core, in slot order.
fn default_slots() -> [f64; PARAM_COUNT] {
    let d = Settings::default();
    let pc = |v: f32| (v * 100.0) as f64;
    let on = |v: bool| if v { 1.0 } else { 0.0 };
    let [r, g, b] = d.tint_color.map(f64::from);
    let [ir, ig, ib] = d.channel_intensity.map(pc);
    let [sr, sg, sb] = d.channel_size.map(pc);
    [
        d.preset as i32 as f64,
        pc(d.intensity),
        pc(d.size),
        pc(d.softness),
        pc(d.aspect),
        ir,
        ig,
        ib,
        sr,
        sg,
        sb,
        on(d.mono),
        pc(d.saturation),
        pc(d.tint),
        r,
        g,
        b,
        d.blend as i32 as f64,
        pc(d.shadows),
        pc(d.midtones),
        pc(d.highlights),
        pc(d.midpoint),
        d.time,
        on(d.smooth),
        d.seed as f64,
        pc(d.mix),
        d.origin[0] as f64,
        d.origin[1] as f64,
        pc(d.clump),
    ]
}

/// The core settings from the flat array. Missing entries take the
/// defaults; ranges and non-finite values are handled by
/// `Settings::sanitized`.
fn settings_from(params: *const f64, params_len: usize) -> Settings {
    let mut v = default_slots();
    if !params.is_null() {
        let n = params_len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `params` points to `params_len`
        // readable f64 values; we read at most PARAM_COUNT of them.
        let given = unsafe { slice::from_raw_parts(params, n) };
        v[..n].copy_from_slice(given);
    }
    let pc = |i: usize| (v[i] / 100.0) as f32;
    Settings {
        preset: Preset::from_popup(v[0] as i32),
        intensity: pc(1),
        size: pc(2),
        softness: pc(3),
        clump: pc(28),
        aspect: pc(4),
        channel_intensity: [pc(5), pc(6), pc(7)],
        channel_size: [pc(8), pc(9), pc(10)],
        mono: v[11] != 0.0,
        saturation: pc(12),
        tint: pc(13),
        tint_color: [v[14], v[15], v[16]].map(|c| c as f32),
        blend: Blend::from_popup(v[17] as i32),
        shadows: pc(18),
        midtones: pc(19),
        highlights: pc(20),
        midpoint: pc(21),
        time: v[22],
        smooth: v[23] != 0.0,
        seed: v[24] as i64 as u32,
        mix: pc(25),
        origin: [v[26] as i32, v[27] as i32],
    }
}

/// Run Sa_grain on one frame. See this crate's `README.md`
/// for the full ABI contract.
///
/// # C signature
/// ```c
/// int32_t onmk_grain_process(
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
pub unsafe extern "C" fn onmk_grain_process(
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

/// Validating body of [`onmk_grain_process`].
///
/// # Safety
/// Same contract as [`onmk_grain_process`].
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
    let rendered = effect::render(settings, decoded);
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

    fn run(
        params: &[f64],
        format: i32,
        w: usize,
        h: usize,
        data: &[u8],
        stride: usize,
    ) -> (i32, Vec<u8>) {
        let mut out = vec![0xCD; stride * h];
        // SAFETY: both buffers hold `h` rows of `stride` bytes.
        let code = unsafe {
            onmk_grain_process(
                data.as_ptr(),
                stride as i32,
                out.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                format,
                params.as_ptr(),
                params.len(),
            )
        };
        (code, out)
    }

    #[test]
    fn slots_and_defaults_agree() {
        let v = default_slots();
        assert_eq!(onmk_grain_param_count(), v.len());
        let from = |p: &[f64]| format!("{:?}", settings_from(p.as_ptr(), p.len()));
        assert_eq!(from(&v), format!("{:?}", Settings::default()));
        assert_eq!(from(&[]), from(&v));
        assert_eq!(onmk_abi_version(), ONMK_ABI_VERSION);
    }

    #[test]
    fn bytes_keep_alpha_padding_and_premultiplication() {
        let (w, h, stride) = (64, 40, 64 * 4 + 12);
        let mut data = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let a = (x * 4) as u8;
                data[y * stride + x * 4..][..4].copy_from_slice(&[a / 2, a / 2, a / 2, a]);
            }
        }
        let (code, out) = run(
            &[4.0, 300.0],
            ONMK_FORMAT_BGRA8_PREMULT,
            w,
            h,
            &data,
            stride,
        );
        assert_eq!(code, ONMK_OK);
        let mut changed = 0;
        for y in 0..h {
            for x in 0..w {
                let (p, q) = (
                    &data[y * stride + x * 4..][..4],
                    &out[y * stride + x * 4..][..4],
                );
                assert_eq!(p[3], q[3]);
                assert!(q[..3].iter().all(|&c| c <= q[3]));
                changed += usize::from(p != q);
            }
            assert!(out[y * stride + w * 4..(y + 1) * stride]
                .iter()
                .all(|&b| b == 0xCD));
        }
        assert!(changed > w * h / 2);
    }

    #[test]
    fn errors() {
        let d = [0u8; 64];
        assert_eq!(run(&[], 9, 4, 4, &d, 16).0, ONMK_ERR_BAD_FORMAT);
        assert_eq!(run(&[], 0, 0, 4, &d, 16).0, ONMK_ERR_BAD_DIMENSIONS);
        assert_eq!(run(&[], 0, 4, 4, &d, 8).0, ONMK_ERR_BAD_STRIDE);
        // SAFETY: null pointers are what is being tested.
        let code = unsafe {
            onmk_grain_process(
                std::ptr::null(),
                16,
                std::ptr::null_mut(),
                16,
                4,
                4,
                0,
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(code, ONMK_ERR_NULL_POINTER);
    }
}
