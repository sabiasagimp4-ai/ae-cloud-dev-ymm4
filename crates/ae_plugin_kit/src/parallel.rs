//! Bounded, deterministic row parallelism.
//!
//! - By default no global thread pool: every call starts threads and joins
//!   them before it returns ([`crate::scoped`]). `std::thread::scope` alone
//!   waits for the closures only; the threads themselves could still be
//!   running plug-in code when the host unloads the plug-in. Only libraries
//!   that are never unloaded may opt in to the pool ([`crate::pool`]).
//! - No render-global mutable state that affects pixels, so this is safe under
//!   AE Multi-Frame Rendering, where several frames render concurrently and
//!   each render thread may call into the plug-in.
//! - The worker count is capped, so N concurrent MFR renders spawn at most
//!   `N * max_workers` short-lived threads.
//! - Output rows are partitioned into contiguous chunks. As long as each output
//!   row is a pure function of the (shared, read-only) input, the result is
//!   bit-identical for every worker count, including 1.

use crate::pool;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Default cap. Concurrent AE MFR frames already divide the cores between
/// them in [`workers_for`] (see [`RenderSlot`]), so the default no longer
/// needs to stay small for MFR's sake: a frame rendering alone (an
/// interactive parameter change) may use the whole machine.
pub const DEFAULT_MAX_WORKERS: usize = 64;

/// Default amount of work below which threading costs more than it saves.
pub const DEFAULT_MIN_ELEMENTS: usize = 262_144;

/// Process-wide worker-cap override; 0 means no override.
///
/// Hosts that render one frame at a time (the YMM4 FFI builds) set this
/// to the machine's full thread count so a render can use every core.
/// Hosts with their own frame-level parallelism (After Effects' MFR)
/// never set it and keep the per-call cap ([`DEFAULT_MAX_WORKERS`]),
/// shared between concurrent renders (see [`workers_for`]).
/// The override replaces only the cap a caller passes to
/// [`workers_for`]; the minimum-work threshold is unaffected, and the
/// output is bit-identical for every worker count, so setting it changes
/// speed only, never pixels.
static WORKER_CAP_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Set the process-wide worker-cap override (0 clears it). Intended for
/// the host wrapper (e.g. an FFI entry point), not for per-render code.
pub fn set_worker_cap_override(cap: usize) {
    WORKER_CAP_OVERRIDE.store(cap, Ordering::Relaxed);
}

/// The current worker-cap override, or 0 when none is set.
pub fn worker_cap_override() -> usize {
    WORKER_CAP_OVERRIDE.load(Ordering::Relaxed)
}

/// The cap a worker decision actually uses: the override when one is
/// set, otherwise the caller-passed `max_workers`.
fn cap_with_override(override_cap: usize, max_workers: usize) -> usize {
    if override_cap > 0 {
        override_cap
    } else {
        max_workers.max(1)
    }
}

/// The machine's threads, asked once: on Linux the system call reads files.
pub fn cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from))
}

/// Pick a worker count for `elements` units of work.
///
/// The machine's threads are shared between the renders currently holding
/// a [`RenderSlot`] (the AE glue in `ae.rs` holds one per SmartRender /
/// Render call): one render alone may use every core, N concurrent
/// renders (AE Multi-Frame Rendering) get about `cores / N` each, so
/// concurrent frames no longer oversubscribe the machine N times. Hosts
/// that hold no slot (preview, FFI, tests) see one render, i.e. the plain
/// `min(cores, cap)`. The count is read at call time, so a render that
/// calls this per stage follows renders that start or finish meanwhile.
/// Output is bit-identical for every worker count, so this changes speed
/// only.
pub fn workers_for(elements: usize, min_elements: usize, max_workers: usize) -> usize {
    if elements < min_elements.max(1) {
        return 1;
    }
    fair_share(
        cores(),
        active_renders(),
        cap_with_override(worker_cap_override(), max_workers),
    )
}

/// `cores` divided between `active` renders (rounded up, so the cores stay
/// busy), within `1..=cap`.
fn fair_share(cores: usize, active: usize, cap: usize) -> usize {
    cores.div_ceil(active.max(1)).clamp(1, cap.max(1))
}

/// Number of renders currently holding a [`RenderSlot`] in this process.
static ACTIVE_RENDERS: AtomicUsize = AtomicUsize::new(0);

/// Marks one render as running for [`workers_for`]. Hold it for the
/// duration of a CPU render; dropping it (also on panic) releases it.
///
/// Under AE Multi-Frame Rendering several frames render at once. With a
/// fixed per-call cap every frame asks for all cores, so N concurrent
/// frames oversubscribe the machine N times. Renders that hold a slot
/// instead share the cores between them.
pub struct RenderSlot(());

impl RenderSlot {
    pub fn enter() -> Self {
        ACTIVE_RENDERS.fetch_add(1, Ordering::SeqCst);
        RenderSlot(())
    }
}

impl Drop for RenderSlot {
    fn drop(&mut self) {
        ACTIVE_RENDERS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Renders currently holding a [`RenderSlot`] (at least 1).
pub fn active_renders() -> usize {
    ACTIVE_RENDERS.load(Ordering::SeqCst).max(1)
}

/// Process `out` (a row-major buffer of `row_len` elements per row) in up to
/// `workers` contiguous row chunks. `run(first_row, chunk)` receives the index
/// of the first row in the chunk and a whole number of rows.
pub fn for_each_row_chunk<T: Send>(
    out: &mut [T],
    row_len: usize,
    workers: usize,
    run: impl Fn(usize, &mut [T]) + Sync,
) {
    if out.is_empty() || row_len == 0 {
        return;
    }
    assert_eq!(
        out.len() % row_len,
        0,
        "buffer is not a whole number of rows"
    );
    let rows = out.len() / row_len;
    let workers = workers.clamp(1, rows);
    if workers == 1 {
        run(0, out);
        return;
    }
    par_rows(
        out,
        row_len,
        rows.div_ceil(pool::pieces(workers)),
        workers,
        run,
    );
}

/// `run(rows)` over up to `workers` contiguous, non-overlapping ranges that
/// together cover `0..rows`, for writing rows that are not a Rust slice (a
/// host buffer reached through a raw pointer, say).
pub fn for_each_row_range(rows: usize, workers: usize, run: impl Fn(Range<usize>) + Sync) {
    if rows == 0 {
        return;
    }
    let workers = workers.clamp(1, rows);
    if workers == 1 {
        run(0..rows);
        return;
    }
    let per = rows.div_ceil(pool::pieces(workers));
    let next = AtomicUsize::new(0);
    pool::run(workers, &|_| loop {
        let start = next.fetch_add(per, Ordering::Relaxed);
        if start >= rows {
            break;
        }
        run(start..(start + per).min(rows));
    });
}

// Work sharing with uneven items: the items are handed out one at a time to
// whichever worker is free, and every item is computed on its own, so the
// results do not depend on the number of workers or on timing.

/// `f(0) .. f(n - 1)` in order, computed by up to `workers` threads that each
/// take the next index when they are done with one.
pub fn par_map<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let workers = workers.clamp(1, n.max(1));
    if workers == 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let parts: Mutex<Vec<Vec<(usize, T)>>> = Mutex::new(Vec::new());
    pool::run(workers, &|_| {
        let mut out = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            out.push((i, f(i)));
        }
        parts.lock().expect("no panic while held").push(out);
    });
    let parts = parts.into_inner().expect("no panic while held");
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for (i, v) in parts.into_iter().flatten() {
        slots[i] = Some(v);
    }
    slots
        .into_iter()
        .map(|v| v.expect("every item is computed"))
        .collect()
}

/// `f(first_row, rows)` over the blocks of `block` rows (of `row_len` items)
/// of `out`, handed out one block at a time to up to `workers` threads. For
/// rows whose cost varies a lot (work only near borders, say).
pub fn par_rows<T: Send>(
    out: &mut [T],
    row_len: usize,
    block: usize,
    workers: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let block = block.max(1);
    let blocks: Vec<Mutex<&mut [T]>> = out
        .chunks_mut(row_len.max(1) * block)
        .map(Mutex::new)
        .collect();
    let workers = workers.clamp(1, blocks.len().max(1));
    let run = |i: usize| {
        let mut rows = blocks[i].lock().expect("each block is taken once");
        f(i * block, &mut rows);
    };
    if workers == 1 {
        (0..blocks.len()).for_each(run);
        return;
    }
    let next = AtomicUsize::new(0);
    pool::run(workers, &|_| loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= blocks.len() {
            break;
        }
        run(i);
    });
}

/// A new `row_len`-wide buffer whose blocks of rows `f(first_row, rows)`
/// writes completely, in parallel. Unlike `vec![..]` followed by
/// [`par_rows`], nothing is cleared first.
///
/// # Safety
/// `f` must write every element it is given and read none before that,
/// and `T` must be valid for any bit pattern (floats, integers, arrays of
/// them).
pub unsafe fn new_rows<T: Copy + Send>(
    len: usize,
    row_len: usize,
    block: usize,
    workers: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(len);
    par_rows(
        &mut out.spare_capacity_mut()[..len],
        row_len,
        block,
        workers,
        |y, rows| {
            // SAFETY: same layout; the caller promises not to read it.
            let rows = unsafe { &mut *(rows as *mut [std::mem::MaybeUninit<T>] as *mut [T]) };
            f(y, rows)
        },
    );
    // SAFETY: every row was written.
    unsafe { out.set_len(len) };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(width: usize, height: usize, workers: usize) -> Vec<f32> {
        let input: Vec<f32> = (0..width * height).map(|i| (i as f32).sin()).collect();
        let mut out = vec![0.0; width * height];
        for_each_row_chunk(&mut out, width, workers, |first_row, chunk| {
            for (r, row) in chunk.chunks_exact_mut(width).enumerate() {
                let y = first_row + r;
                for (x, value) in row.iter_mut().enumerate() {
                    let above = input[y.saturating_sub(1) * width + x];
                    let below = input[(y + 1).min(height - 1) * width + x];
                    *value = input[y * width + x] * 0.5 + (above + below) * 0.25;
                }
            }
        });
        out
    }

    #[test]
    fn every_worker_count_is_bit_identical_to_serial() {
        for (w, h) in [(1, 1), (3, 7), (17, 5), (64, 33)] {
            let serial = render(w, h, 1);
            for workers in 2..=12 {
                let parallel = render(w, h, workers);
                assert!(
                    serial
                        .iter()
                        .zip(&parallel)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "w={w} h={h} workers={workers}"
                );
            }
        }
    }

    #[test]
    fn each_row_is_visited_exactly_once() {
        let mut out = vec![0u32; 13 * 4];
        for_each_row_chunk(&mut out, 4, 5, |first_row, chunk| {
            for (r, row) in chunk.chunks_exact_mut(4).enumerate() {
                row.iter_mut()
                    .for_each(|v| *v += (first_row + r) as u32 + 1);
            }
        });
        for (y, row) in out.chunks_exact(4).enumerate() {
            assert!(row.iter().all(|v| *v == y as u32 + 1));
        }
    }

    #[test]
    fn empty_inputs_and_small_work_are_serial() {
        let mut empty: Vec<u8> = Vec::new();
        for_each_row_chunk(&mut empty, 4, 8, |_, _| panic!("must not run"));
        assert_eq!(workers_for(10, DEFAULT_MIN_ELEMENTS, 8), 1);
        assert!(workers_for(usize::MAX, 1, 3) <= 3);
    }

    #[test]
    fn concurrent_renders_share_the_cores() {
        // One render: every core, within the cap.
        assert_eq!(fair_share(24, 1, 64), 24);
        assert_eq!(fair_share(24, 1, 8), 8);
        // N renders: about cores / N each, rounded up.
        assert_eq!(fair_share(24, 2, 64), 12);
        assert_eq!(fair_share(24, 5, 64), 5);
        assert_eq!(fair_share(24, 6, 64), 4);
        // More renders than cores: one worker each, never zero.
        assert_eq!(fair_share(24, 40, 64), 1);
        assert_eq!(fair_share(1, 0, 0), 1);
    }

    #[test]
    fn cap_with_override_prefers_a_set_override() {
        // No override: the caller-passed cap, clamped to at least 1.
        assert_eq!(cap_with_override(0, 8), 8);
        assert_eq!(cap_with_override(0, 3), 3);
        assert_eq!(cap_with_override(0, 0), 1);
        // A set override replaces the caller cap in both directions.
        assert_eq!(cap_with_override(64, 8), 64);
        assert_eq!(cap_with_override(2, 8), 2);
        assert_eq!(cap_with_override(24, 32), 24);
    }

    #[test]
    fn worker_cap_override_is_honoured_by_workers_for() {
        let avail = std::thread::available_parallelism().map_or(1, usize::from);
        // No override (the state every other test in this binary runs
        // under): the pre-override behaviour, divided between whatever
        // renders other tests (cleanup.rs) hold slots for right now.
        assert_eq!(worker_cap_override(), 0);
        let n = workers_for(usize::MAX, 1, DEFAULT_MAX_WORKERS);
        assert!((1..=avail.min(DEFAULT_MAX_WORKERS)).contains(&n), "{n}");
        // Only small override values are set live here: this test runs
        // concurrently with the others in the binary, and overrides of
        // 1 or 2 keep every other test's own cap assertions true
        // (workers_for can then only return less, never more).
        set_worker_cap_override(1);
        assert_eq!(worker_cap_override(), 1);
        assert_eq!(workers_for(usize::MAX, 1, DEFAULT_MAX_WORKERS), 1);
        // The minimum-work threshold still wins over the override.
        assert_eq!(
            workers_for(10, DEFAULT_MIN_ELEMENTS, DEFAULT_MAX_WORKERS),
            1
        );
        if avail > 2 {
            set_worker_cap_override(2);
            assert_eq!(workers_for(usize::MAX, 1, DEFAULT_MAX_WORKERS), 2);
            // ... where the unoverridden decision would have used more.
            assert!(avail.min(DEFAULT_MAX_WORKERS) > 2);
        }
        set_worker_cap_override(0);
        assert_eq!(worker_cap_override(), 0);
    }

    #[test]
    fn row_ranges_cover_every_row_once() {
        for rows in [0, 1, 5, 13, 64] {
            for workers in 1..=9 {
                let seen: Vec<AtomicUsize> = (0..rows).map(|_| AtomicUsize::new(0)).collect();
                for_each_row_range(rows, workers, |r| {
                    for y in r {
                        seen[y].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(
                    seen.iter().all(|c| c.load(Ordering::Relaxed) == 1),
                    "rows={rows} workers={workers}"
                );
            }
        }
    }

    #[test]
    fn par_map_keeps_index_order_for_every_worker_count() {
        let serial: Vec<u64> = (0..37u64).map(|i| i * i + 1).collect();
        for workers in 1..=12 {
            assert_eq!(
                par_map(37, workers, |i| (i as u64) * (i as u64) + 1),
                serial
            );
        }
        assert!(par_map(0, 4, |i| i).is_empty());
    }

    #[test]
    fn par_rows_visits_each_block_once() {
        for workers in 1..=9 {
            let mut out = vec![0u32; 13 * 4];
            par_rows(&mut out, 4, 3, workers, |first_row, rows| {
                for (r, row) in rows.chunks_exact_mut(4).enumerate() {
                    row.iter_mut()
                        .for_each(|v| *v += (first_row + r) as u32 + 1);
                }
            });
            for (y, row) in out.chunks_exact(4).enumerate() {
                assert!(row.iter().all(|v| *v == y as u32 + 1), "workers={workers}");
            }
        }
    }
}
