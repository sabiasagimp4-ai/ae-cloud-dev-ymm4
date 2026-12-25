//! Sa_hatching's C ABI for hosts outside After Effects. This wraps the same
//! renderer used by `hatching_plugin` and `hatching_preview`.

#[allow(dead_code)]
#[path = "../../hatching_plugin/src/effect.rs"]
mod effect;

/// Frame buffers are kept from one frame to the next.
#[global_allocator]
static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc =
    ae_plugin_kit::frame_alloc::FrameAlloc::new();

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use ae_plugin_kit::host_pixels::{decode_bgra8, decode_rgba32f, encode_bgra8, encode_rgba32f};
use effect::{Mode, Params};

pub const ONMK_ABI_VERSION: u32 = 1;
pub const ONMK_FORMAT_BGRA8_PREMULT: i32 = 0;
pub const ONMK_FORMAT_RGBA32F_PREMULT: i32 = 1;
pub const ONMK_OK: i32 = 0;
pub const ONMK_ERR_NULL_POINTER: i32 = -1;
pub const ONMK_ERR_BAD_DIMENSIONS: i32 = -2;
pub const ONMK_ERR_BAD_FORMAT: i32 = -3;
pub const ONMK_ERR_BAD_STRIDE: i32 = -4;
pub const ONMK_ERR_PANIC: i32 = -100;
pub const PARAM_COUNT: usize = 4;

const MAX_DIMENSION: i32 = 1 << 15;

#[no_mangle]
pub extern "C" fn onmk_abi_version() -> u32 {
    ONMK_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn onmk_hatching_param_count() -> usize {
    PARAM_COUNT
}

fn default_slots() -> [f64; PARAM_COUNT] {
    let p = Params::default();
    [
        p.scale as f64,
        p.misregistration as f64,
        p.seed as f64,
        (p.mode as i32 + 1) as f64,
    ]
}

fn params_from(slots: &[f64; PARAM_COUNT]) -> Params {
    Params {
        scale: slots[0] as f32,
        misregistration: slots[1] as f32,
        seed: slots[2] as i32,
        mode: Mode::from_popup(slots[3] as i32),
    }
}

fn settings_from(ptr: *const f64, len: usize) -> Params {
    let mut slots = default_slots();
    if !ptr.is_null() {
        let n = len.min(PARAM_COUNT);
        // SAFETY: the caller guarantees `ptr` references `len` readable f64s.
        let values = unsafe { slice::from_raw_parts(ptr, n) };
        slots[..n].copy_from_slice(values);
    }
    params_from(&slots)
}

/// Process a frame in premultiplied BGRA8 or RGBA32F format. Strides are in
/// bytes, may contain row padding, and input/output may alias.
///
/// # Safety
/// The caller must provide buffers large enough for the dimensions and strides;
/// for float pixels, both pointers must be 4-byte aligned. `params`, if non-null,
/// must point to `params_len` readable f64 values.
#[no_mangle]
pub unsafe extern "C" fn onmk_hatching_process(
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
    ae_plugin_kit::pool::enable();
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        process_inner(
            in_ptr, in_stride, out_ptr, out_stride, width, height, format, params, params_len,
        )
    })) {
        Ok(code) => code,
        Err(_) => ONMK_ERR_PANIC,
    }
}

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
    let bpp = match format {
        ONMK_FORMAT_BGRA8_PREMULT => 4usize,
        ONMK_FORMAT_RGBA32F_PREMULT => 16usize,
        _ => return ONMK_ERR_BAD_FORMAT,
    };
    let (w, h) = (width as usize, height as usize);
    let row_bytes = w * bpp;
    let stride = |s: i32| -> Option<usize> {
        let n = usize::try_from(s).ok()?;
        (n >= row_bytes && (bpp != 16 || n % 4 == 0)).then_some(n)
    };
    let (src_stride, dst_stride) = match (stride(in_stride), stride(out_stride)) {
        (Some(i), Some(o)) => (i, o),
        _ => return ONMK_ERR_BAD_STRIDE,
    };
    let src_len = src_stride * (h - 1) + row_bytes;
    let dst_len = dst_stride * (h - 1) + row_bytes;
    let (from, to) = (in_ptr as usize, out_ptr as usize);
    let apart = from + src_len <= to || to + dst_len <= from;
    let in_place = from == to && src_stride == dst_stride;
    if bpp == 4 && (apart || in_place) {
        let params = settings_from(params, params_len);
        // SAFETY: as the caller promises; both frames are apart or the same.
        unsafe { render_bgra8(params, in_ptr, src_stride, out_ptr, dst_stride, w, h) };
        return ONMK_OK;
    }
    // SAFETY: caller promises the buffers meet the validated lengths.
    let src = unsafe { slice::from_raw_parts(in_ptr, src_len) };
    let image = if bpp == 4 {
        decode_bgra8(src, src_stride, w, h)
    } else {
        // SAFETY: float-format pointers are required to be aligned by the ABI.
        decode_rgba32f(
            unsafe { slice::from_raw_parts(in_ptr.cast::<f32>(), src_len / 4) },
            src_stride / 4,
            w,
            h,
        )
    };
    // Core parameter values are sanitized by `render`; missing slots use AE defaults.
    let rendered = effect::render(settings_from(params, params_len), &image);
    // SAFETY: caller promises the output buffer meets the validated length.
    let dst = unsafe { slice::from_raw_parts_mut(out_ptr, dst_len) };
    if bpp == 4 {
        encode_bgra8(&rendered, dst, dst_stride);
    } else {
        // SAFETY: float-format pointers are required to be aligned by the ABI.
        encode_rgba32f(
            &rendered,
            unsafe { slice::from_raw_parts_mut(out_ptr.cast::<f32>(), dst_len / 4) },
            dst_stride / 4,
        );
    }
    ONMK_OK
}

/// A BGRA8 frame without float images around the effect: the rows are read
/// where the tone is needed, and only the alpha goes into the result.
///
/// # Safety
/// The buffers must hold `h` rows of `w * 4` bytes at their strides, be
/// readable and writable, and either not overlap or be the same.
unsafe fn render_bgra8(
    params: Params,
    in_ptr: *const u8,
    in_stride: usize,
    out_ptr: *mut u8,
    out_stride: usize,
    w: usize,
    h: usize,
) {
    let workers = effect::default_workers(w, h);
    // The addresses, for the worker threads.
    let (from, to) = (in_ptr as usize, out_ptr as usize);
    let drawing = effect::draw(params, w, h, workers, |y, plane, tone| {
        // SAFETY: inside the buffer, which nobody writes to yet.
        let row = unsafe { slice::from_raw_parts((from as *const u8).add(y * in_stride), w * 4) };
        effect::tone_row_bgra8(row, plane, tone);
    });
    ae_plugin_kit::parallel::for_each_row_range(h, workers, |rows| {
        for y in rows {
            // SAFETY: rows of the buffers; the output row belongs to this
            // thread, and it is the input row itself or apart from the input.
            let row = unsafe {
                let row = (to as *mut u8).add(y * out_stride);
                std::ptr::copy((from as *const u8).add(y * in_stride), row, w * 4);
                slice::from_raw_parts_mut(row, w * 4)
            };
            drawing.paint_row_bgra8(y, row);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_plugin_kit::host_pixels::to_u8;
    use ae_plugin_kit::image::Image;

    fn image() -> Image {
        let mut pixels = Vec::new();
        for y in 0..12 {
            for x in 0..16 {
                let a = if (x + y) % 5 == 0 { 0.5 } else { 1.0 };
                pixels.push([
                    x as f32 / 15.0,
                    y as f32 / 11.0,
                    ((x * 3 + y) % 16) as f32 / 15.0,
                    a,
                ]);
            }
        }
        Image::new(16, 12, pixels)
    }

    fn slots(mode: f64) -> [f64; PARAM_COUNT] {
        [1.0, 0.0, 0.0, mode]
    }

    #[test]
    fn abi_and_defaults_match_contract() {
        assert_eq!(onmk_abi_version(), ONMK_ABI_VERSION);
        assert_eq!(onmk_hatching_param_count(), PARAM_COUNT);
        assert_eq!(default_slots(), [1.0, 0.0, 0.0, 1.0]);
        let p = settings_from(std::ptr::null(), 0);
        assert_eq!(p.scale, Params::default().scale);
        assert_eq!(p.misregistration, Params::default().misregistration);
        assert_eq!(p.seed, Params::default().seed);
        assert_eq!(p.mode as i32, Params::default().mode as i32);
    }

    #[test]
    fn rgba32f_ffi_matches_core_for_both_modes_and_preserves_alpha() {
        let src = image();
        for mode in [1.0, 2.0] {
            let mut input = Vec::<f32>::new();
            for px in &src.pixels {
                input.extend([px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3]]);
            }
            for p in [slots(mode), [0.75, 3.0, 29.0, mode]] {
                let expected = effect::render(params_from(&p), &src);
                let mut output = vec![0.0f32; input.len()];
                let code = unsafe {
                    onmk_hatching_process(
                        input.as_ptr().cast(),
                        16 * 16,
                        output.as_mut_ptr().cast(),
                        16 * 16,
                        16,
                        12,
                        ONMK_FORMAT_RGBA32F_PREMULT,
                        p.as_ptr(),
                        PARAM_COUNT,
                    )
                };
                assert_eq!(code, ONMK_OK);
                for (i, px) in expected.pixels.iter().enumerate() {
                    assert_eq!(
                        &output[i * 4..i * 4 + 4],
                        &[px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3]]
                    );
                    assert_eq!(output[i * 4 + 3], src.pixels[i][3]);
                }
            }
        }
    }

    #[test]
    fn bgra8_padded_rows_keep_premultiplied_alpha_contract() {
        let src = image();
        let w = src.width;
        let h = src.height;
        let stride = w * 4 + 12;
        let mut input = vec![0u8; stride * h];
        for (i, px) in src.pixels.iter().enumerate() {
            let off = (i / w) * stride + (i % w) * 4;
            input[off..off + 4].copy_from_slice(&[
                to_u8(px[2] * px[3]),
                to_u8(px[1] * px[3]),
                to_u8(px[0] * px[3]),
                to_u8(px[3]),
            ]);
        }
        let p = slots(2.0);
        let mut output = vec![0u8; stride * h];
        let code = unsafe {
            onmk_hatching_process(
                input.as_ptr(),
                stride as i32,
                output.as_mut_ptr(),
                stride as i32,
                w as i32,
                h as i32,
                ONMK_FORMAT_BGRA8_PREMULT,
                p.as_ptr(),
                PARAM_COUNT,
            )
        };
        assert_eq!(code, ONMK_OK);
        for (i, px) in src.pixels.iter().enumerate() {
            let off = (i / w) * stride + (i % w) * 4;
            assert_eq!(output[off + 3], to_u8(px[3]));
            assert!(
                output[off] <= output[off + 3]
                    && output[off + 1] <= output[off + 3]
                    && output[off + 2] <= output[off + 3]
            );
        }
    }

    #[test]
    fn validation_returns_template_error_codes() {
        let mut out = [0u8; 4];
        assert_eq!(
            unsafe {
                onmk_hatching_process(
                    std::ptr::null(),
                    4,
                    out.as_mut_ptr(),
                    4,
                    1,
                    1,
                    0,
                    std::ptr::null(),
                    0,
                )
            },
            ONMK_ERR_NULL_POINTER
        );
        let input = [0u8; 4];
        assert_eq!(
            unsafe {
                onmk_hatching_process(
                    input.as_ptr(),
                    4,
                    out.as_mut_ptr(),
                    4,
                    0,
                    1,
                    0,
                    std::ptr::null(),
                    0,
                )
            },
            ONMK_ERR_BAD_DIMENSIONS
        );
        assert_eq!(
            unsafe {
                onmk_hatching_process(
                    input.as_ptr(),
                    4,
                    out.as_mut_ptr(),
                    4,
                    1,
                    1,
                    9,
                    std::ptr::null(),
                    0,
                )
            },
            ONMK_ERR_BAD_FORMAT
        );
        assert_eq!(
            unsafe {
                onmk_hatching_process(
                    input.as_ptr(),
                    3,
                    out.as_mut_ptr(),
                    4,
                    1,
                    1,
                    0,
                    std::ptr::null(),
                    0,
                )
            },
            ONMK_ERR_BAD_STRIDE
        );
    }
}
