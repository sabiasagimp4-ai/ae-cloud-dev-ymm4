//! GPU version for YMM4's 8-bit frames: every window shape, all on the
//! device. Used by the FFI only; float frames go through the plug-in's
//! `gpu.rs`.

use ae_gpu::{wgpu, wgsl, Gpu, Recorded};
use ae_kuwahara::frame_gpu::{Frame, Windows};

use crate::effect::{Settings, View};

/// `effect::size_for`; k: six hue sizes, grey size, threshold, scale.
const SIZE: &str = wgsl!(
    r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= u.w || g.y >= u.h) { return; }
    let i = g.y * u.w + g.x;
    let c = clamp(fz3(src[i].xyz), vec3<f32>(0.0), vec3<f32>(1.0));
    let top = max(c.x, max(c.y, c.z));
    let chroma = top - min(c.x, min(c.y, c.z));
    var size = k(6u);
    if (src[i].w > 1.0 / 65536.0 && chroma > 0.0) {
        var h = (c.x - c.y) / chroma + 4.0;
        if (top == c.x) {
            h = (c.y - c.z) / chroma;
            if (h < 0.0) { h += 6.0; }
        } else if (top == c.y) {
            h = (c.z - c.x) / chroma + 2.0;
        }
        if (h >= 6.0) { h = 0.0; }
        let n = u32(h);
        let hue = mix(k(n), k((n + 1u) % 6u), h - f32(n));
        size = mix(size, hue, select(min(chroma / max(k(7u), 1e-9), 1.0), 1.0, k(7u) <= 0.0));
    }
    dst[i] = vec4<f32>(clamp(size * k(8u), 0.0, 200.0), 0.0, 0.0, 0.0);
}
"#
);

/// Inside `ae_gpu::filter_bgra8` only.
pub fn record(
    settings: Settings,
    gpu: &mut Gpu,
    src: &wgpu::Buffer,
    w: usize,
    h: usize,
    opaque: bool,
) -> Recorded {
    let s = settings.sanitized();
    if s.view == View::SizeMap {
        return None;
    }
    let mut f = s.hue_sizes.to_vec();
    f.extend([s.gray_size, s.threshold, s.scale]);
    let u = gpu.block(w, h, [0; 2], &f);
    let sizes = gpu.plane("ck.sizes", w, h);
    let tmp = gpu.plane("ck.tmp", w, h);
    let mut enc = gpu.encoder();
    gpu.pass(&mut enc, SIZE, &[src, &sizes, &u], w, h);
    let (r, _) = s.smoothing_radius();
    if r > 0 {
        gpu.box_mean(&mut enc, &sizes, &tmp, &sizes, r as usize, w, h);
    }
    let windows = Windows {
        window: s.window,
        stretch: s.stretch(),
        sharpness: s.sharpness,
    };
    let frame = Frame { src, w, h, opaque };
    let dst = frame.per_pixel(gpu, &mut enc, &sizes, s.max_size() as f64, windows);
    Some((enc, dst))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect;
    use ae_plugin_kit::host_pixels::{decode_bgra8, encode_bgra8, is_opaque};
    use ae_plugin_kit::image::Image;

    /// An 8-bit frame through the GPU and through the reference.
    fn compare(name: &str, s: Settings, w: usize, h: usize, frame: &[u8], share: f64) {
        let mut gpu = vec![0u8; frame.len()];
        // SAFETY: both frames are `w * h * 4` bytes.
        if !unsafe {
            ae_gpu::filter_bgra8(
                frame.as_ptr(),
                w * 4,
                gpu.as_mut_ptr(),
                w * 4,
                w,
                h,
                |gpu, src| record(s, gpu, src, w, h, is_opaque(frame, w * 4, w, h)),
            )
        } {
            assert!(!ae_gpu::available(), "{name}: not taken by the GPU");
            return;
        }
        let mut cpu = vec![0u8; frame.len()];
        encode_bgra8(
            &effect::render(s, &decode_bgra8(frame, w * 4, w, h)),
            &mut cpu,
            w * 4,
        );
        let diffs: Vec<u8> = gpu
            .chunks(4)
            .zip(cpu.chunks(4))
            .map(|(a, b)| (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap())
            .collect();
        let max = *diffs.iter().max().unwrap();
        let over = diffs.iter().filter(|&&d| d > 2).count() as f64 / diffs.len() as f64;
        eprintln!("{name}: max {max} levels, >2: {:.4}%", over * 100.0);
        assert!(
            over <= share,
            "{name}: {:.4}% of the pixels differ by more than 2 levels",
            over * 100.0
        );
    }

    fn frame(w: usize, h: usize, opaque: bool) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 4];
        encode_bgra8(
            &Image::new(w, h, ae_gpu::fx::testing::frame(w, h, opaque)),
            &mut out,
            w * 4,
        );
        out
    }

    #[test]
    fn gpu_matches_cpu() {
        use ae_kuwahara::sector::Window::{Anisotropic, Circle, Square};
        let (w, h) = (700, 460);
        let d = Settings::default();
        let varied = Settings {
            hue_sizes: [2.0, 20.0, 0.0, 9.5, 3.3, 14.0],
            gray_size: 1.0,
            sharpness: 16,
            ..d
        };
        for opaque in [true, false] {
            let frame = frame(w, h, opaque);
            for window in [Square, Circle, Anisotropic] {
                for (name, s) in [
                    ("defaults", d),
                    ("varied sizes", varied),
                    (
                        "no smoothing, blunt",
                        Settings {
                            smoothing: 0.0,
                            sharpness: 0,
                            ..varied
                        },
                    ),
                    ("large", Settings { scale: 4.0, ..d }),
                    (
                        "huge",
                        Settings {
                            hue_sizes: [150.0; 6],
                            gray_size: 200.0,
                            ..d
                        },
                    ),
                    (
                        "wide",
                        Settings {
                            aspect: 0.7,
                            scale: 1.7,
                            ..d
                        },
                    ),
                    (
                        "tall",
                        Settings {
                            aspect: -0.45,
                            ..varied
                        },
                    ),
                    (
                        "a line",
                        Settings {
                            aspect: 1.0,
                            scale: 2.0,
                            ..d
                        },
                    ),
                ] {
                    compare(
                        &format!("{window:?} {name} opaque {opaque}"),
                        Settings { window, ..s },
                        w,
                        h,
                        &frame,
                        2e-3,
                    );
                }
            }
        }
    }
}
