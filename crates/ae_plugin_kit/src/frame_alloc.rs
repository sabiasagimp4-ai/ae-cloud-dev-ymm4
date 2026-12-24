//! A global allocator that keeps frame-sized blocks for the next frame.
//!
//! Windows returns large blocks to the system when they are freed, and
//! touching fresh ones costs more than many filters do (about 2.5 ms per
//! 24 MB, with every core helping). A YMM4 effect asks for the same few
//! sizes every frame, so its library holds on to them:
//!
//! ```ignore
//! #[global_allocator]
//! static ALLOC: ae_plugin_kit::frame_alloc::FrameAlloc = FrameAlloc::new();
//! ```
//!
//! Only blocks of [`MIN_BYTES`] and more are kept, [`MAX_KEPT_BYTES`] in
//! total; the oldest go first. Everything else goes to the system.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{cell::UnsafeCell, ptr::null_mut};

/// Smaller blocks are cheap to get from the system.
pub const MIN_BYTES: usize = 1 << 20;
/// Memory held between frames.
pub const MAX_KEPT_BYTES: usize = 320 << 20;
const SLOTS: usize = 48;
const PAGE: usize = 4096;

#[derive(Clone, Copy)]
struct Block {
    ptr: *mut u8,
    bytes: usize,
}

struct Kept {
    /// Oldest first.
    blocks: [Block; SLOTS],
    len: usize,
    bytes: usize,
}

pub struct FrameAlloc {
    busy: AtomicBool,
    kept: UnsafeCell<Kept>,
}

// SAFETY: `kept` is only reached through `with`, which excludes others.
unsafe impl Sync for FrameAlloc {}

impl Default for FrameAlloc {
    fn default() -> Self {
        Self::new()
    }
}

/// Whole pages, so that nearly equal requests share blocks.
fn block_layout(layout: Layout) -> Option<Layout> {
    if layout.size() < MIN_BYTES || layout.align() > PAGE {
        return None;
    }
    let bytes = layout.size().checked_next_multiple_of(PAGE)?;
    Layout::from_size_align(bytes, PAGE).ok()
}

impl FrameAlloc {
    pub const fn new() -> Self {
        let none = Block {
            ptr: null_mut(),
            bytes: 0,
        };
        Self {
            busy: AtomicBool::new(false),
            kept: UnsafeCell::new(Kept {
                blocks: [none; SLOTS],
                len: 0,
                bytes: 0,
            }),
        }
    }

    /// `None` when another thread is inside (go to the system instead).
    fn with<R>(&self, f: impl FnOnce(&mut Kept) -> R) -> Option<R> {
        for _ in 0..64 {
            if self
                .busy
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                // SAFETY: `busy` makes this the only reference.
                let r = f(unsafe { &mut *self.kept.get() });
                self.busy.store(false, Ordering::Release);
                return Some(r);
            }
            std::hint::spin_loop();
        }
        None
    }

    fn take(&self, bytes: usize) -> Option<*mut u8> {
        self.with(|k| {
            let i = (0..k.len).rev().find(|&i| k.blocks[i].bytes == bytes)?;
            let ptr = k.blocks[i].ptr;
            k.blocks.copy_within(i + 1..k.len, i);
            k.len -= 1;
            k.bytes -= bytes;
            Some(ptr)
        })?
    }

    /// Keeps the block; returns what has to be freed for it.
    fn keep(&self, block: Block) -> [Block; SLOTS] {
        let none = Block {
            ptr: null_mut(),
            bytes: 0,
        };
        let mut drop = [none; SLOTS];
        drop[0] = block;
        if block.bytes > MAX_KEPT_BYTES {
            return drop;
        }
        self.with(|k| {
            let mut n = 0;
            while k.len - n == SLOTS || k.bytes + block.bytes > MAX_KEPT_BYTES {
                k.bytes -= k.blocks[n].bytes;
                n += 1;
            }
            drop[0] = none;
            drop[..n].copy_from_slice(&k.blocks[..n]);
            k.blocks.copy_within(n..k.len, 0);
            k.len -= n;
            k.blocks[k.len] = block;
            k.len += 1;
            k.bytes += block.bytes;
        });
        drop
    }
}

// SAFETY: every block comes from `System` with the layout given by
// `block_layout` (or unchanged), and goes back with the same one.
unsafe impl GlobalAlloc for FrameAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(block) = block_layout(layout) else {
            return System.alloc(layout);
        };
        self.take(block.size())
            .unwrap_or_else(|| System.alloc(block))
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some(block) = block_layout(layout) else {
            return System.alloc_zeroed(layout);
        };
        match self.take(block.size()) {
            Some(ptr) => {
                ptr.write_bytes(0, layout.size());
                ptr
            }
            None => System.alloc_zeroed(block),
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let Some(block) = block_layout(layout) else {
            return System.dealloc(ptr, layout);
        };
        for b in self.keep(Block {
            ptr,
            bytes: block.size(),
        }) {
            if !b.ptr.is_null() {
                System.dealloc(b.ptr, Layout::from_size_align_unchecked(b.bytes, PAGE));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_reused_zeroed_and_bounded() {
        let a = FrameAlloc::new();
        let big = Layout::from_size_align(5 << 20, 16).unwrap();
        let near = Layout::from_size_align((5 << 20) - 100, 4).unwrap();
        // SAFETY: plain use of the allocator with matching layouts.
        unsafe {
            let p = a.alloc(big);
            p.write_bytes(7, big.size());
            a.dealloc(p, big);
            let q = a.alloc_zeroed(near);
            assert_eq!(p, q, "same block");
            assert!(std::slice::from_raw_parts(q, near.size())
                .iter()
                .all(|&b| b == 0));
            a.dealloc(q, near);

            let sizes: Vec<Layout> = (0..80)
                .map(|i| Layout::from_size_align((i + 2) << 20, 8).unwrap())
                .collect();
            let ps: Vec<*mut u8> = sizes.iter().map(|&l| a.alloc(l)).collect();
            for (&p, &l) in ps.iter().zip(&sizes) {
                p.write(1);
                a.dealloc(p, l);
            }
            a.with(|k| {
                assert!(k.bytes <= MAX_KEPT_BYTES && k.len > 0);
                assert_eq!(
                    k.bytes,
                    k.blocks[..k.len].iter().map(|b| b.bytes).sum::<usize>()
                );
                for b in &k.blocks[..k.len] {
                    System.dealloc(b.ptr, Layout::from_size_align_unchecked(b.bytes, PAGE));
                }
                k.len = 0;
            });
        }
    }

    #[test]
    fn many_threads_never_share_a_block() {
        static A: FrameAlloc = FrameAlloc::new();
        std::thread::scope(|s| {
            for t in 0..8u8 {
                s.spawn(move || {
                    let l = Layout::from_size_align(MIN_BYTES, 8).unwrap();
                    for _ in 0..200 {
                        // SAFETY: as above.
                        unsafe {
                            let p = A.alloc(l);
                            p.write(t);
                            p.add(l.size() - 1).write(t);
                            std::thread::yield_now();
                            assert_eq!((p.read(), p.add(l.size() - 1).read()), (t, t));
                            A.dealloc(p, l);
                        }
                    }
                });
            }
        });
    }
}
