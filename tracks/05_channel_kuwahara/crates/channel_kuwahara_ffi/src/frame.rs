//! GPU version for YMM4's 8-bit frames: every window shape, colour space
//! and view, all on the device. Used by the FFI only; float frames go
//! through the plug-in's `gpu.rs`.

use ae_gpu::{wgpu, Gpu, Recorded};
use ae_kuwahara::frame_gpu::{Frame, Space, Windows};

use crate::effect::{ColorSpace, Settings};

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
    let space = match s.space {
        ColorSpace::Rgb => Space::Rgb,
        ColorSpace::YCbCr => Space::YCbCr,
        ColorSpace::Lab => Space::Lab,
    };
    let windows = Windows {
        window: s.window,
        stretch: s.stretch(),
        sharpness: s.sharpness,
    };
    let sizes = [0, 1, 2].map(|c| s.size(c));
    let mut enc = gpu.encoder();
    let dst = Frame { src, w, h, opaque }.per_channel(
        gpu,
        &mut enc,
        space,
        sizes,
        s.view as u32 - 1,
        windows,
    );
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
        use crate::effect::View;
        use ae_kuwahara::sector::Window::{Anisotropic, Circle, Square};
        let (w, h) = (700, 460);
        let d = Settings::default();
        for opaque in [true, false] {
            let frame = frame(w, h, opaque);
            for window in [Square, Circle, Anisotropic] {
                for space in [ColorSpace::Rgb, ColorSpace::YCbCr, ColorSpace::Lab] {
                    for (name, s) in [
                        ("defaults", d),
                        (
                            "one kept, sharp",
                            Settings {
                                sizes: [0.0, 12.5, 1.0],
                                sharpness: 16,
                                ..d
                            },
                        ),
                        ("large", Settings { scale: 5.0, ..d }),
                        (
                            "wide",
                            Settings {
                                aspect: 0.7,
                                scale: 1.7,
                                ..d
                            },
                        ),
                        (
                            "tall, view 2",
                            Settings {
                                aspect: -0.45,
                                view: View::Channel2,
                                ..d
                            },
                        ),
                    ] {
                        let s = Settings { window, space, ..s };
                        compare(
                            &format!("{window:?} {space:?} {name} opaque {opaque}"),
                            s,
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
}
