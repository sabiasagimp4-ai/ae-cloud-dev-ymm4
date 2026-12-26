//! Rows of pixels in and out of the filters: from a float picture or right
//! from the host's bytes.

use crate::lane::{run, Kernel, Lane};
use crate::squares::Pieces;
use ae_plugin_kit::host_pixels::{decode_row_bgra8, encode_row_bgra8};
use ae_plugin_kit::image::Image;
use ae_plugin_kit::parallel::par_map;

/// The input picture.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    Image(&'a Image),
    /// Rows of BGRA8 pixels: bytes, bytes per row, width, height.
    Bgra8(&'a [u8], usize, usize, usize),
}

/// Pixels converted at a time.
pub const PIECE: usize = 64;

impl Source<'_> {
    pub fn size(&self) -> (usize, usize) {
        match *self {
            Self::Image(i) => (i.width, i.height),
            Self::Bgra8(_, _, w, h) => (w, h),
        }
    }

    /// Calls `f(i, pixels)` for pieces of up to [`PIECE`] of the pixels
    /// `x..x + n` of row `y`, `i` counted from `x`.
    #[inline]
    pub fn pieces(&self, y: usize, x: usize, n: usize, mut f: impl FnMut(usize, &[[f32; 4]])) {
        match *self {
            Self::Image(image) => {
                let row = &image.pixels[y * image.width + x..][..n];
                for (i, piece) in row.chunks(PIECE).enumerate() {
                    f(i * PIECE, piece);
                }
            }
            Self::Bgra8(data, stride, ..) => {
                let row = &data[y * stride + 4 * x..][..4 * n];
                let mut pixels = [[0.0; 4]; PIECE];
                for (i, piece) in row.chunks(4 * PIECE).enumerate() {
                    let pixels = &mut pixels[..piece.len() / 4];
                    decode_row_bgra8(piece, pixels);
                    f(i * PIECE, pixels);
                }
            }
        }
    }

    /// Whether alpha is 1 everywhere; `None` if a value is not finite or so
    /// large that products of a few of them might not be.
    pub fn survey(&self, workers: usize) -> Option<bool> {
        let (w, h) = self.size();
        const ROWS: usize = 32;
        let parts = par_map(h.div_ceil(ROWS), workers, |i| {
            let (mut tame, mut opaque) = (true, true);
            for y in i * ROWS..((i + 1) * ROWS).min(h) {
                self.pieces(y, 0, w, |_, pixels| {
                    let (t, o) = run(Survey(pixels));
                    tame &= t;
                    opaque &= o;
                });
            }
            (tame, opaque)
        });
        let tame = parts.iter().all(|p| p.0);
        tame.then(|| parts.iter().all(|p| p.1))
    }
}

struct Survey<'a>(&'a [[f32; 4]]);
impl Kernel for Survey<'_> {
    type Out = (bool, bool);
    #[inline(always)]
    fn run<L: Lane>(self) -> (bool, bool) {
        let (mut wild, mut clear) = (0u32, 0u32);
        for p in self.0 {
            for v in p {
                // Not a number counts too.
                wild |= u32::from(!(v.abs() < 1e15));
            }
            clear |= u32::from(p[3] != 1.0);
        }
        (wild == 0, clear == 0)
    }
}

/// Pixels `i..i + 4`, empty ones after the last.
#[inline(always)]
pub fn four(pixels: &[[f32; 4]], i: usize) -> [[f32; 4]; 4] {
    match pixels.get(i..i + 4) {
        Some(p) => [p[0], p[1], p[2], p[3]],
        None => {
            let mut p = [[0.0; 4]; 4];
            p[..pixels.len() - i].copy_from_slice(&pixels[i..]);
            p
        }
    }
}

/// Stores the first `n` values from `out[at]` on.
#[inline(always)]
pub fn put<L: Lane>(v: L, out: &mut [f64], at: usize, n: usize) {
    if n >= 4 {
        let out = &mut out[at..at + 4];
        // SAFETY: four values.
        unsafe { v.store(out.as_mut_ptr()) };
    } else {
        let mut all = [0.0; 4];
        // SAFETY: four values.
        unsafe { v.store(all.as_mut_ptr()) };
        out[at..at + n].copy_from_slice(&all[..n]);
    }
}

/// Where rows of output pixels go.
pub trait Sink: Sync {
    /// # Safety
    /// Every pixel is written once.
    unsafe fn write(&self, y: usize, x: usize, pixels: &[[f32; 4]]);
}

impl Sink for Pieces<'_, [f32; 4]> {
    unsafe fn write(&self, y: usize, x: usize, pixels: &[[f32; 4]]) {
        // SAFETY: the caller's.
        unsafe { self.piece(y, x, pixels.len()) }.copy_from_slice(pixels);
    }
}

/// A BGRA8 picture.
pub struct Bytes {
    first: *mut u8,
    stride: usize,
    w: usize,
    h: usize,
}

// SAFETY: threads write different pixels (`Sink::write`).
unsafe impl Sync for Bytes {}

impl Bytes {
    /// # Safety
    /// `h` rows of `w` pixels, `stride` bytes apart, must be writable while
    /// this is used, and nothing else may refer to them.
    pub unsafe fn new(first: *mut u8, stride: usize, w: usize, h: usize) -> Self {
        Self {
            first,
            stride,
            w,
            h,
        }
    }
}

impl Sink for Bytes {
    unsafe fn write(&self, y: usize, x: usize, pixels: &[[f32; 4]]) {
        assert!(y < self.h && x + pixels.len() <= self.w);
        // SAFETY: inside the picture, and written by this call only.
        let row = unsafe {
            let first = self.first.add(y * self.stride + 4 * x);
            std::slice::from_raw_parts_mut(first, 4 * pixels.len())
        };
        encode_row_bgra8(pixels, row);
    }
}
