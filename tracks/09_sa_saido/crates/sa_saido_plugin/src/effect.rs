//! Sa_saido: changes only the saturation of the layer, in a colour space of
//! your choice. Host independent (straight, normalized RGBA) so it can be
//! unit tested and previewed without After Effects.
//!
//! Each pixel goes to the chosen space ([`ae_color::Space`]), its chroma is
//! scaled there by 彩度 (100 % keeps it, 0 % gives the space's own gray), and
//! it comes back to RGB. The spaces differ in what they keep while the
//! colour changes: luma (YIQ, YUV, YCbCr), CIE lightness (CIELAB, CIELUV),
//! perceptual lightness (Oklab, Jzazbz, ICtCp), HSV value, HSL lightness,
//! the RGB mean, luminance Y (XYZ, xyY), so the same amount looks different
//! in each. See `ae_color::Space::saturate` for each space's rule.
//!
//! 入力のガンマ says how the layer's RGB is encoded: video and hue spaces
//! work on the encoded values as they are defined to; CIE and perceptual
//! spaces decode to linear light first. Choose Linear in a linearized
//! project.
//!
//! Alpha contract (docs/alpha-contract.md): a per-pixel colour operation on
//! straight RGB; alpha is copied. 彩度 100 % returns the input unchanged.
//!
//! Only +, -, *, /, sqrt and ae_detmath's functions: bit-identical on every
//! platform and for every worker count (scripts/cloud/parity.py saido
//! compares the preview with the .aex).
//!
//! Speed: with AVX2 eight pixels are computed at once (`effect_avx2.rs`, the
//! same bits), and BGRA8 frames go from bytes to bytes. The results of recent
//! colours (`Memo`, for the costly spaces) are remembered per worker, direct
//! mapped on the exact input bits, so that they change no result.

use ae_color::DecodeCache;
pub use ae_color::{Space, Transfer};
pub use ae_plugin_kit::geometry::Region;
use ae_plugin_kit::host_pixels::{from_bgra8, to_bgra8};
pub use ae_plugin_kit::image::Image;
use ae_plugin_kit::image::{finite_or_zero, sanitize};
use ae_plugin_kit::parallel::{
    for_each_row_chunk, par_rows, workers_for, DEFAULT_MAX_WORKERS, DEFAULT_MIN_ELEMENTS,
};
use ae_plugin_kit::pixels::Rgba;
use ae_plugin_kit::pool::pieces;

#[cfg(target_arch = "x86_64")]
#[path = "effect_avx2.rs"]
mod avx2;

/// Parameter names (in parameter order). Never rename after a release.
pub mod names {
    pub const SPACE: &str = "色空間";
    pub const SATURATION: &str = "彩度";
    pub const GAMMA: &str = "入力のガンマ";

    #[allow(dead_code)] // used by the tests
    pub const ALL: [&str; 3] = [SPACE, SATURATION, GAMMA];
}

/// Largest 彩度 (%).
pub const MAX_SATURATION: f32 = 400.0;
pub const DEFAULT_SATURATION: f32 = 100.0;

/// The 色空間 popup, 1-based. Append only: projects store the number.
pub const SPACES: [Space; 25] = [
    Space::Yiq,
    Space::Lab,
    Space::Hsv,
    Space::Rgb,
    Space::Xyz,
    Space::Hsl,
    Space::Hsi,
    Space::Hwb,
    Space::Yuv,
    Space::YDbDr,
    Space::YCbCr601,
    Space::YCbCr709,
    Space::YCbCr2020,
    Space::YCoCg,
    Space::XyY,
    Space::LchAb,
    Space::Luv,
    Space::LchUv,
    Space::Oklab,
    Space::Oklch,
    Space::Lms,
    Space::ICtCp,
    Space::Jzazbz,
    Space::LinearRgb,
    Space::Cmy,
];
/// Labels of [`SPACES`] (`Space::name`, checked by a test).
pub const SPACE_LABELS: [&str; 25] = [
    "YIQ",
    "CIELAB",
    "HSV",
    "RGB",
    "CIE XYZ",
    "HSL",
    "HSI",
    "HWB",
    "YUV (BT.601)",
    "YDbDr",
    "YCbCr (BT.601)",
    "YCbCr (BT.709)",
    "YCbCr (BT.2020)",
    "YCoCg",
    "CIE xyY",
    "CIE LCh(ab)",
    "CIELUV",
    "CIE LCh(uv)",
    "Oklab",
    "Oklch",
    "LMS",
    "ICtCp",
    "Jzazbz",
    "Linear RGB",
    "CMY",
];
/// CIELAB.
pub const DEFAULT_SPACE: i32 = 2;

/// The 入力のガンマ popup, 1-based. Append only.
pub const TRANSFERS: [Transfer; 5] = [
    Transfer::Srgb,
    Transfer::Linear,
    Transfer::Rec709,
    Transfer::Gamma22,
    Transfer::Gamma24,
];
pub const TRANSFER_LABELS: [&str; 5] = ["sRGB", "Linear", "Rec.709", "Gamma 2.2", "Gamma 2.4"];
/// sRGB.
pub const DEFAULT_TRANSFER: i32 = 1;

/// Popup value (1-based) to a space; unknown values (a newer project) fall
/// back to the default.
pub fn space_from_popup(value: i32) -> Space {
    let i = if (1..=SPACES.len() as i32).contains(&value) {
        value
    } else {
        DEFAULT_SPACE
    };
    SPACES[(i - 1) as usize]
}

pub fn transfer_from_popup(value: i32) -> Transfer {
    let i = if (1..=TRANSFERS.len() as i32).contains(&value) {
        value
    } else {
        DEFAULT_TRANSFER
    };
    TRANSFERS[(i - 1) as usize]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub space: Space,
    /// 彩度 as a factor (1 = unchanged).
    pub saturation: f32,
    pub transfer: Transfer,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            space: space_from_popup(DEFAULT_SPACE),
            saturation: DEFAULT_SATURATION / 100.0,
            transfer: transfer_from_popup(DEFAULT_TRANSFER),
        }
    }
}

/// What every worker needs to know.
struct Job {
    space: Space,
    /// The factor, 0 to 4.
    k: f64,
    tf: Transfer,
    /// Whether the space takes linear light.
    linear: bool,
    /// The bytes 0 to 255 decoded with `tf` (all 0 when not `linear`).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    table: Box<[f64; 256]>,
    #[cfg(target_arch = "x86_64")]
    bytes: Option<avx2::Bytes>,
}

impl Job {
    fn new(settings: Settings) -> Self {
        let (space, tf) = (settings.space, settings.transfer);
        let linear = space.is_linear_light();
        let mut table = Box::new([0.0; 256]);
        if linear {
            for (i, t) in table.iter_mut().enumerate() {
                *t = tf.decode((i as f32 / 255.0) as f64);
            }
        }
        Self {
            space,
            k: factor(settings),
            tf,
            linear,
            table,
            #[cfg(target_arch = "x86_64")]
            bytes: linear.then(|| avx2::Bytes::new(tf)).flatten(),
        }
    }
}

/// The sanitized 彩度.
fn factor(settings: Settings) -> f64 {
    sanitize(
        settings.saturation,
        0.0,
        MAX_SATURATION / 100.0,
        DEFAULT_SATURATION / 100.0,
    ) as f64
}

/// A job with one thread's cache of decoded values.
struct Worker<'a> {
    job: &'a Job,
    dec: DecodeCache,
}

/// One straight finite colour. Non-finite results keep the input channel.
fn colour(w: &mut Worker, p: [f32; 3]) -> [f32; 3] {
    let Job { space, k, .. } = *w.job;
    let rgb = p.map(|c| c as f64);
    let lin = if w.job.linear {
        w.dec.decode3(rgb)
    } else {
        rgb
    };
    let v = space.saturate(space.from_rgb_and_linear(rgb, lin), k);
    let out = space.to_rgb(v, w.job.tf);
    std::array::from_fn(|c| {
        let v = out[c] as f32;
        if v.is_finite() {
            v
        } else {
            p[c]
        }
    })
}

/// True when a pixel costs enough (pow, cube roots, atan2) that remembering
/// results pays off. The other spaces cost about as much as a cache lookup.
fn expensive(space: Space) -> bool {
    space.is_linear_light() || space == Space::Hsi
}

/// The bits of a colour as the key of a [`Memo`].
trait Key: Copy + PartialEq + Default {
    fn hash(self) -> u32;
}

impl Key for [u8; 4] {
    #[inline(always)]
    fn hash(self) -> u32 {
        u32::from_le_bytes(self).wrapping_mul(0x9E37_79B1)
    }
}

impl Key for [u32; 3] {
    #[inline(always)]
    fn hash(self) -> u32 {
        let h = (self[0] as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((self[1] as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
            .wrapping_add((self[2] as u64).wrapping_mul(0x1656_67b1_9e37_79f9));
        (h >> 32) as u32
    }
}

/// Pixels looked up before their missing colours are computed together.
const BLOCK: usize = 256;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Entry<K> {
    key: K,
    value: K,
}

/// Remembers the results of recent input colours (images repeat colours:
/// flat areas, 8 bpc gradients, graphics). Direct mapped and keyed by the
/// exact input bits, so a pixel always gets exactly its own result: the
/// output does not depend on the pixel order or the worker split.
struct Memo<K> {
    entries: Vec<Entry<K>>,
    shift: u32,
    /// The colours missed in this block, by hash: a colour and the running
    /// number of its miss. Repeats in a block are computed once.
    recent: Vec<(K, u32)>,
    misses: u32,
}

/// Writes the remembered results of the pixels `range` of `src` and lists the
/// pixels that have none in `missed`. Returns their number.
#[inline(always)]
fn recall<K: Key>(
    entries: &[Entry<K>],
    shift: u32,
    (src, dst): (&[K], &mut [K]),
    range: std::ops::Range<usize>,
    missed: &mut [u32],
) -> usize {
    let mut n = 0;
    for i in range {
        let e = entries[(src[i].hash() >> shift) as usize];
        dst[i] = e.value;
        missed[n] = i as u32;
        n += usize::from(e.key != src[i]);
    }
    n
}

impl<K: Key> Memo<K> {
    /// For about `n` pixels. `zero` is the result of the all-zero key, a
    /// valid entry of every slot.
    fn new(n: usize, zero: K) -> Self {
        let bits = n.next_power_of_two().ilog2().clamp(10, 17);
        let zero = Entry {
            key: K::default(),
            value: zero,
        };
        Self {
            entries: vec![zero; 1 << bits],
            shift: 32 - bits,
            recent: vec![(K::default(), 0); 512],
            misses: 1,
        }
    }

    /// The results of `src` in `dst`. `recall` is [`recall`] of a block;
    /// `compute` fills the results of a list of colours.
    #[inline(always)]
    fn map(
        &mut self,
        src: &[K],
        dst: &mut [K],
        recall: impl Fn(&[Entry<K>], u32, (&[K], &mut [K]), usize, &mut [u32; BLOCK + 8]) -> usize,
        mut compute: impl FnMut(&[K], &mut [K]),
    ) {
        let mut missed = [0u32; BLOCK + 8];
        let mut which = [0u32; BLOCK];
        let mut keys = [K::default(); BLOCK];
        let mut values = [K::default(); BLOCK];
        for start in (0..src.len()).step_by(BLOCK) {
            let count = recall(&self.entries, self.shift, (src, dst), start, &mut missed);
            if count == 0 {
                continue;
            }
            let first = self.misses;
            let mut new = 0;
            for (i, j) in missed[..count].iter().zip(&mut which) {
                let k = src[*i as usize];
                let r = &mut self.recent[(k.hash() >> 23) as usize];
                if r.0 != k || r.1 < first {
                    *r = (k, first + new as u32);
                    keys[new] = k;
                    new += 1;
                }
                *j = r.1 - first;
            }
            self.misses += new as u32;
            compute(&keys[..new], &mut values[..new]);
            for (&key, &value) in keys[..new].iter().zip(&values) {
                self.entries[(key.hash() >> self.shift) as usize] = Entry { key, value };
            }
            for (i, j) in missed[..count].iter().zip(&which) {
                dst[*i as usize] = values[*j as usize];
            }
        }
    }
}

/// `$run::<S>($args)` with the space's number as a constant.
#[cfg(target_arch = "x86_64")]
macro_rules! for_space {
    ($space:expr, $run:path, ($($a:expr),*)) => {
        for_space!($space, $run, ($($a),*),
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24)
    };
    ($space:expr, $run:path, $args:tt, $($s:literal)*) => {
        match $space as u8 {
            $($s => for_space!(@ $run, $s, $args),)*
            _ => unreachable!(),
        }
    };
    (@ $run:path, $s:literal, ($($a:expr),*)) => {{
        use $run as run;
        run::<$s>($($a),*)
    }};
}

/// Premultiplied BGRA8 pixels to their results.
fn compute_bgra8(w: &mut Worker, src: &[[u8; 4]], dst: &mut [[u8; 4]]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { for_space!(w.job.space, avx2::bgra8, (w.job, src, dst)) };
        return;
    }
    for (o, &px) in dst.iter_mut().zip(src) {
        let [r, g, b, a] = from_bgra8(px);
        let [r, g, b] = colour(w, [r, g, b]);
        *o = to_bgra8([r, g, b, a]);
    }
}

/// [`recall`] of a block of BGRA8 pixels.
fn recall_bgra8(
    entries: &[Entry<[u8; 4]>],
    shift: u32,
    pixels: (&[[u8; 4]], &mut [[u8; 4]]),
    start: usize,
    missed: &mut [u32; BLOCK + 8],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        return unsafe { avx2::recall(entries, shift, pixels, start, missed) };
    }
    let end = (start + BLOCK).min(pixels.0.len());
    recall(entries, shift, pixels, start..end, missed)
}

/// Bits of straight finite colours to those of their results.
fn compute_f32(w: &mut Worker, src: &[[u32; 3]], dst: &mut [[u32; 3]]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        unsafe { for_space!(w.job.space, avx2::f32x3, (w, src, dst)) };
        return;
    }
    for (o, p) in dst.iter_mut().zip(src) {
        *o = colour(w, p.map(f32::from_bits)).map(f32::to_bits);
    }
}

/// Threads for a `w` x `h` frame.
pub fn workers(w: usize, h: usize) -> usize {
    // Nonlinear spaces cost ~100 operations a pixel.
    workers_for(
        w.saturating_mul(h).saturating_mul(64),
        DEFAULT_MIN_ELEMENTS,
        DEFAULT_MAX_WORKERS,
    )
}

pub fn render(settings: Settings, input: &Image) -> Image {
    render_region(settings, input, Region::full(input.width, input.height))
}

/// Renders `region` of the input (the output is `region`-sized). Per-pixel,
/// so a region equals the same pixels of a full render.
pub fn render_region(settings: Settings, input: &Image, region: Region) -> Image {
    let workers = workers(region.width, region.height);
    render_with_workers(settings, input, region, workers)
}

pub fn render_with_workers(
    settings: Settings,
    input: &Image,
    region: Region,
    workers: usize,
) -> Image {
    let region = region.clipped(input.width, input.height);
    let mut out = input.crop(region);
    render_in_place(settings, &mut out, workers);
    out
}

/// [`render`] over the pixels themselves.
pub fn render_in_place(settings: Settings, image: &mut Image, workers: usize) {
    let width = image.width;
    if factor(settings) == 1.0 || width == 0 {
        return;
    }
    let job = Job::new(settings);
    for_each_row_chunk(&mut image.pixels, width, workers, |_, chunk| {
        let mut worker = Worker {
            job: &job,
            dec: DecodeCache::new(job.tf),
        };
        let w = &mut worker;
        let key = |p: Rgba| [p[0], p[1], p[2]].map(|c| finite_or_zero(c).to_bits());
        let put = |p: &mut Rgba, v: [u32; 3]| {
            let [r, g, b] = v.map(f32::from_bits);
            *p = [r, g, b, p[3]];
        };
        let mut memo = expensive(job.space).then(|| {
            let black = colour(w, [0.0; 3]).map(f32::to_bits);
            Memo::new((chunk.len() / 8).min(1 << 14), black)
        });
        let (mut keys, mut values) = ([[0u32; 3]; BLOCK], [[0u32; 3]; BLOCK]);
        for block in chunk.chunks_mut(BLOCK) {
            for (k, p) in keys.iter_mut().zip(block.iter()) {
                *k = key(*p);
            }
            let (keys, values) = (&keys[..block.len()], &mut values[..block.len()]);
            if let Some(memo) = &mut memo {
                let all = |e: &[_], shift, pixels: (&[_], &mut [_]), at, missed: &mut [_; _]| {
                    recall(e, shift, pixels, at..block.len(), missed)
                };
                memo.map(keys, values, all, |k, v| compute_f32(w, k, v));
            } else {
                compute_f32(w, keys, values);
            }
            for (p, v) in block.iter_mut().zip(values) {
                put(p, *v);
            }
        }
    });
}

/// A premultiplied BGRA8 frame of `w` pixels a row straight to the result:
/// the bytes of decoding it, [`render`] and encoding that, without the f32
/// images. Strides are in bytes; the last row may end after its pixels.
pub fn render_bgra8(
    settings: Settings,
    (input, in_stride): (&[u8], usize),
    (out, out_stride): (&mut [u8], usize),
    w: usize,
) {
    let job = Job::new(settings);
    let h = out.len().div_ceil(out_stride);
    let workers = workers(w, h).clamp(1, h.max(1));
    // `for_each_row_chunk` wants whole rows, padding after the last included.
    let block = h.div_ceil(pieces(workers));
    par_rows(out, out_stride, block, workers, |y0, rows| {
        let mut worker = Worker {
            job: &job,
            dec: DecodeCache::new(job.tf),
        };
        let same = job.k == 1.0;
        // Transparent black stays what it is.
        let mut memo = (expensive(job.space) && !same)
            .then(|| Memo::new(w * rows.len().div_ceil(out_stride), [0u8; 4]));
        for (y, row) in (y0..).zip(rows.chunks_mut(out_stride)) {
            let src = input[y * in_stride..][..w * 4].as_chunks::<4>().0;
            let dst = row[..w * 4].as_chunks_mut::<4>().0;
            if same {
                // Decoding and encoding BGRA8 keeps every pixel, except that
                // transparent ones become 0.
                for (d, s) in dst.iter_mut().zip(src) {
                    let px = u32::from_le_bytes(*s);
                    *d = (if px >> 24 == 0 { 0 } else { px }).to_le_bytes();
                }
            } else if let Some(memo) = &mut memo {
                memo.map(src, dst, recall_bgra8, |k, v| {
                    compute_bgra8(&mut worker, k, v);
                });
            } else {
                compute_bgra8(&mut worker, src, dst);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noisy(w: usize, h: usize) -> Image {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        let pixels = (0..w * h)
            .map(|i| {
                let a = if i % 7 == 0 {
                    0.0
                } else if i % 5 == 0 {
                    0.5
                } else {
                    1.0
                };
                [next(), next(), next(), a]
            })
            .collect();
        Image::new(w, h, pixels)
    }

    fn with(space: Space, saturation: f32) -> Settings {
        Settings {
            space,
            saturation,
            transfer: Transfer::Srgb,
        }
    }

    #[test]
    fn labels_and_popups() {
        for (space, label) in SPACES.iter().zip(SPACE_LABELS) {
            assert_eq!(space.name(), label);
        }
        let mut all = SPACES.to_vec();
        all.dedup();
        assert_eq!(all.len(), Space::ALL.len(), "every space is in the popup");
        for s in Space::ALL {
            assert!(SPACES.contains(&s));
        }
        assert_eq!(space_from_popup(1), Space::Yiq);
        assert_eq!(space_from_popup(2), Space::Lab);
        assert_eq!(space_from_popup(3), Space::Hsv);
        assert_eq!(space_from_popup(4), Space::Rgb);
        assert_eq!(space_from_popup(5), Space::Xyz);
        assert_eq!(space_from_popup(0), Space::Lab);
        assert_eq!(space_from_popup(99), Space::Lab);
        assert_eq!(transfer_from_popup(2), Transfer::Linear);
        assert_eq!(transfer_from_popup(-3), Transfer::Srgb);
        assert_eq!(Settings::default(), with(Space::Lab, 1.0));
    }

    #[test]
    fn parameter_names_and_labels_fit_ae() {
        // PF_ParamDef::name is 32 bytes including the terminating NUL; the
        // popup string joins the labels with '|'.
        for n in names::ALL {
            assert!(n.len() <= 31, "{n}: {} bytes", n.len());
        }
        let mut sorted = names::ALL.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names::ALL.len());
        for l in SPACE_LABELS.iter().chain(&TRANSFER_LABELS) {
            assert!(!l.contains('|') && l.is_ascii(), "{l}");
        }
    }

    #[test]
    fn hundred_percent_is_the_input() {
        let img = noisy(31, 17);
        for space in SPACES {
            assert_eq!(render(with(space, 1.0), &img).pixels, img.pixels);
        }
    }

    #[test]
    fn zero_percent_removes_the_colour_and_alpha_is_kept() {
        let img = noisy(23, 11);
        for space in SPACES {
            let out = render(with(space, 0.0), &img);
            let tol = match space {
                Space::Oklab | Space::Oklch => 3e-3,
                Space::ICtCp | Space::Jzazbz => 3e-2,
                _ => 1e-5,
            };
            for (o, p) in out.pixels.iter().zip(&img.pixels) {
                assert_eq!(o[3], p[3]);
                let spread = o[0].max(o[1]).max(o[2]) - o[0].min(o[1]).min(o[2]);
                assert!(spread < tol, "{space:?} {p:?} -> {o:?}");
            }
        }
    }

    #[test]
    fn more_saturation_spreads_the_channels() {
        let img = noisy(16, 16);
        let spread = |p: &Rgba| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
        let total = |i: &Image| i.pixels.iter().map(spread).sum::<f32>();
        for space in SPACES {
            let up = render(with(space, 1.5), &img);
            let down = render(with(space, 0.5), &img);
            assert!(
                total(&up) > total(&img) && total(&down) < total(&img),
                "{space:?}"
            );
        }
    }

    #[test]
    fn spaces_give_different_results() {
        let img = noisy(16, 16);
        let outs: Vec<Vec<Rgba>> = [Space::Yiq, Space::Lab, Space::Hsv, Space::Rgb, Space::Xyz]
            .iter()
            .map(|&s| render(with(s, 1.8), &img).pixels)
            .collect();
        for i in 0..outs.len() {
            for j in i + 1..outs.len() {
                assert_ne!(outs[i], outs[j], "{i} {j}");
            }
        }
    }

    #[test]
    fn the_gamma_choice_matters_only_for_linear_light_spaces() {
        let img = noisy(12, 9);
        for space in SPACES {
            let a = render(with(space, 0.3), &img);
            let b = render(
                Settings {
                    transfer: Transfer::Linear,
                    ..with(space, 0.3)
                },
                &img,
            );
            assert_eq!(a.pixels == b.pixels, !space.is_linear_light(), "{space:?}");
        }
    }

    #[test]
    fn the_caches_change_no_result() {
        // Many repeated colours (memo hits) and every pixel against the
        // uncached reference `ae_color::saturate_rgb`.
        let base = noisy(37, 23);
        let pixels: Vec<Rgba> = (0..base.pixels.len() * 3)
            .map(|i| base.pixels[(i * 7919) % base.pixels.len()])
            .collect();
        let img = Image::new(111, 23, pixels);
        for space in SPACES {
            for tf in [Transfer::Srgb, Transfer::Gamma24, Transfer::Linear] {
                let s = Settings {
                    space,
                    saturation: 1.7,
                    transfer: tf,
                };
                let out = render(s, &img);
                for (o, p) in out.pixels.iter().zip(&img.pixels) {
                    let rgb = [p[0], p[1], p[2]].map(|c| c as f64);
                    let want = ae_color::saturate_rgb(rgb, space, tf, 1.7f32 as f64);
                    for c in 0..3 {
                        assert_eq!(
                            o[c].to_bits(),
                            (want[c] as f32).to_bits(),
                            "{space:?} {tf:?}"
                        );
                    }
                    assert_eq!(o[3], p[3]);
                }
            }
        }
    }

    /// Bytes to bytes equals decoding, `render` and encoding, for every byte
    /// with every alpha, also the impossible ones above it.
    #[test]
    fn bgra8_frames_equal_the_f32_images() {
        let mut bytes: Vec<u8> = (0..65536usize)
            .flat_map(|i| [i as u8, (i * 7) as u8, (i / 3) as u8, (i >> 8) as u8])
            .collect();
        bytes.extend((0..3000usize).flat_map(|i| [(i / 9) as u8, (i * 5) as u8, 200, 255]));
        let w = 509;
        let h = bytes.len() / (w * 4);
        bytes.truncate(w * h * 4);
        let image = ae_plugin_kit::host_pixels::decode_bgra8(&bytes, w * 4, w, h);
        for space in SPACES {
            for saturation in [1.0, 0.0, 1.5] {
                let s = with(space, saturation);
                let mut want = vec![0; bytes.len()];
                let img = render(s, &image);
                ae_plugin_kit::host_pixels::encode_bgra8(&img, &mut want, w * 4);
                let mut got = vec![0; bytes.len()];
                render_bgra8(s, (&bytes, w * 4), (&mut got, w * 4), w);
                assert!(got == want, "{space:?} {saturation}");
            }
        }
    }

    #[test]
    fn a_region_equals_the_same_pixels_of_a_full_render() {
        let img = noisy(40, 30);
        let s = with(Space::Luv, 1.7);
        let full = render(s, &img);
        let r = Region {
            x: 7,
            y: 5,
            width: 19,
            height: 13,
        };
        assert_eq!(render_region(s, &img, r).pixels, full.crop(r).pixels);
    }

    #[test]
    fn bit_identical_for_any_worker_count() {
        let img = noisy(64, 48);
        let s = with(Space::Jzazbz, 2.5);
        let r = Region::full(64, 48);
        let one = render_with_workers(s, &img, r, 1);
        for w in [2, 3, 5, 8] {
            assert_eq!(render_with_workers(s, &img, r, w).pixels, one.pixels);
        }
    }

    #[test]
    fn hdr_and_bad_values_stay_finite() {
        let img = Image::new(
            4,
            1,
            vec![
                [f32::NAN, 0.5, 0.2, 1.0],
                [4.0, -0.5, 0.3, 1.0],
                [f32::INFINITY, 0.0, 0.0, 0.5],
                [1e30, 1e-30, 0.0, 1.0],
            ],
        );
        for space in SPACES {
            for k in [0.0, 0.5, 2.0, 4.0] {
                let out = render(with(space, k), &img);
                assert!(
                    out.pixels.iter().flatten().all(|v| v.is_finite()),
                    "{space:?} {k}"
                );
            }
        }
        // Saturation is clamped to 0..400 %; NaN means 100 %.
        let img = noisy(5, 5);
        assert_eq!(render(with(Space::Rgb, f32::NAN), &img).pixels, img.pixels);
        assert_eq!(
            render(with(Space::Rgb, 9.0), &img).pixels,
            render(with(Space::Rgb, 4.0), &img).pixels
        );
    }
}
