//! The FFT layer engine's transforms (f32, batched, split complex).
//!
//! The CPU perf round (tracks/36_coolblur/PERF_REPORT.md) replaced the
//! f64 complex-row transforms over `ae_l0::fft::Fft` with this
//! track-local engine:
//!
//! - [`Plan`]: a mixed-radix (4, 2, 3, 5) Stockham FFT that transforms a
//!   *batch* of `b` sequences at once in split re / im storage, element
//!   `j` of lane `l` at `re[j * b + l]`. Every butterfly is a loop over
//!   the lanes with one scalar twiddle, which the compiler vectorises;
//!   the inverse is the forward transform with re / im swapped.
//! - [`Rfft2`]: the 2-D transform of a real padded plane. Rows are
//!   transformed two at a time packed into one complex row (the real
//!   input trick) and only the `px / 2 + 1` non-redundant columns are
//!   kept; columns are transformed in cache-sized strips. Spectra are
//!   `[ky][kx]` row-major split planes.
//! - Kernel spectra are built from the disc's taps directly: the disc is
//!   even in x and in y, so its spectrum is real; the x direction is a
//!   short cosine sum over the kernel's own columns and the y direction
//!   one batched FFT of two packed real-even columns per lane.
//!
//! Determinism: twiddles come from `ae_l0::fft::root` (ae_detmath, f64)
//! rounded to f32, every operation is a plain IEEE add / mul (no FMA
//! contraction, no reassociation), and every row / strip is computed by
//! one worker from its own inputs, so the bits do not depend on the
//! worker count or the platform.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------
// Small parallel helpers: dynamic item claiming (hybrid P/E cores get
// balanced work), every item a pure function of shared inputs.
// ---------------------------------------------------------------------

/// A raw pointer that may cross threads; callers guarantee that the
/// regions handed out to different items are disjoint.
pub struct SyncPtr<T>(pub *mut T);
impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    pub fn new(s: &mut [T]) -> Self {
        Self(s.as_mut_ptr())
    }

    /// # Safety
    /// `off..off + len` must be in bounds and not aliased by any other
    /// live slice.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice<'a>(self, off: usize, len: usize) -> &'a mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(off), len)
    }
}

/// Run `f(state, item)` for every item in `0..n` on up to `workers`
/// threads; each thread builds its own scratch state with `init`.
/// Inside [`with_pool`] the render's pooled threads run it (no thread
/// creation per pass); otherwise scoped threads are spawned.
pub fn par_for<S>(
    n: usize,
    workers: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize) + Sync,
) {
    if n == 0 {
        return;
    }
    let workers = workers.clamp(1, n);
    let next = AtomicUsize::new(0);
    let job = || {
        let mut s = init();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(&mut s, i);
        }
    };
    if workers == 1 {
        job();
        return;
    }
    if POOL.with(|p| p.get().is_some()) {
        let pool = POOL.with(|p| p.get()).unwrap();
        // SAFETY: the pool outlives this call (it is installed for the
        // duration of `with_pool` on this thread) and `run` returns only
        // after every pooled thread has finished `job`.
        unsafe { (*pool).run(workers, &job) };
        return;
    }
    ae_plugin_kit::scoped::scope(|scope| {
        for _ in 1..workers {
            scope.spawn(job);
        }
        job();
    });
}

/// `run(first_row, rows)` over contiguous row chunks of `out` (`row_len`
/// elements per row), on the pool when one is installed.
pub fn par_rows<T: Send>(
    out: &mut [T],
    row_len: usize,
    rows_per_item: usize,
    workers: usize,
    run: impl Fn(usize, &mut [T]) + Sync,
) {
    if out.is_empty() || row_len == 0 {
        return;
    }
    let rows = out.len() / row_len;
    let p = SyncPtr::new(out);
    par_for(
        rows.div_ceil(rows_per_item),
        workers,
        || (),
        |_, item| {
            let y0 = item * rows_per_item;
            let y1 = (y0 + rows_per_item).min(rows);
            // SAFETY: rows y0..y1 belong to this item only.
            run(y0, unsafe { p.slice(y0 * row_len, (y1 - y0) * row_len) });
        },
    );
}

// ---------------------------------------------------------------------
// The render-scoped worker pool: threads are created once per render
// (not once per parallel pass — ~70 passes a frame) and end with it.
// No global pool and no state outlives the render, so concurrent
// Multi-Frame-Rendering calls each get their own.
// ---------------------------------------------------------------------

struct PoolState {
    generation: u64,
    job: Option<SyncJob>,
    /// Pooled threads that take part in the current job.
    wanted: usize,
    /// Pooled threads still running the current job.
    active: usize,
    panicked: bool,
    shutdown: bool,
}

#[derive(Clone, Copy)]
struct SyncJob(*const (dyn Fn() + Sync));
unsafe impl Send for SyncJob {}

pub struct Pool {
    state: std::sync::Mutex<PoolState>,
    start: std::sync::Condvar,
    done: std::sync::Condvar,
    threads: usize,
}

thread_local! {
    static POOL: std::cell::Cell<Option<*const Pool>> = const { std::cell::Cell::new(None) };
}

impl Pool {
    fn worker(&self, index: usize) {
        let mut seen = 0u64;
        loop {
            let job = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if st.shutdown {
                        return;
                    }
                    if st.generation != seen {
                        seen = st.generation;
                        if index < st.wanted {
                            break st.job.expect("pool job");
                        }
                    }
                    st = self.start.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            };
            // SAFETY: `run` keeps the job alive until `active` is 0.
            let ok =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job.0)() }))
                    .is_ok();
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.panicked |= !ok;
            st.active -= 1;
            if st.active == 0 {
                self.done.notify_all();
            }
        }
    }

    /// Run `job` on `workers - 1` pooled threads and the caller.
    ///
    /// # Safety
    /// Must be called on the thread that installed the pool.
    unsafe fn run(&self, workers: usize, job: &(dyn Fn() + Sync)) {
        let wanted = (workers - 1).min(self.threads);
        // Erase the borrow's lifetime: every pooled thread is done with
        // `job` before this function returns (we wait for `active == 0`).
        let ptr: *const (dyn Fn() + Sync + '_) = job;
        let ptr: *const (dyn Fn() + Sync) = std::mem::transmute(ptr);
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(SyncJob(ptr));
            st.wanted = wanted;
            st.active = wanted;
            st.generation += 1;
        }
        self.start.notify_all();
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.active > 0 {
            st = self.done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.job = None;
        let panicked = std::mem::take(&mut st.panicked);
        drop(st);
        if let Err(e) = mine {
            std::panic::resume_unwind(e);
        }
        assert!(!panicked, "a CoolBlur worker panicked");
    }
}

/// Run `f` with a pool of `workers - 1` threads installed on this
/// thread: every `par_for` / `par_rows` inside uses it.
pub fn with_pool<R>(workers: usize, f: impl FnOnce() -> R) -> R {
    if workers <= 1 || POOL.with(|p| p.get().is_some()) {
        return f();
    }
    let pool = Pool {
        state: std::sync::Mutex::new(PoolState {
            generation: 0,
            job: None,
            wanted: 0,
            active: 0,
            panicked: false,
            shutdown: false,
        }),
        start: std::sync::Condvar::new(),
        done: std::sync::Condvar::new(),
        threads: workers - 1,
    };
    struct Uninstall<'a>(&'a Pool);
    impl Drop for Uninstall<'_> {
        fn drop(&mut self) {
            POOL.with(|p| p.set(None));
            self.0
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .shutdown = true;
            self.0.start.notify_all();
        }
    }
    ae_plugin_kit::scoped::scope(|scope| {
        for index in 0..pool.threads {
            let pool = &pool;
            scope.spawn(move || pool.worker(index));
        }
        POOL.with(|p| p.set(Some(&pool as *const Pool)));
        let _guard = Uninstall(&pool);
        f()
    })
}

/// The FFT sample type: f32 (fast) or f64 (the original's precision).
pub trait Sample:
    Copy
    + Send
    + Sync
    + PartialEq
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Neg<Output = Self>
    + 'static
{
    const ZERO: Self;
    const HALF: Self;
    fn from_f64(v: f64) -> Self;
    fn from_f32(v: f32) -> Self;
    fn to_f32(self) -> f32;
}

impl Sample for f32 {
    const ZERO: Self = 0.0;
    const HALF: Self = 0.5;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}

impl Sample for f64 {
    const ZERO: Self = 0.0;
    const HALF: Self = 0.5;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v as f64
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
}

// ---------------------------------------------------------------------
// Batched split-complex Stockham FFT.
// ---------------------------------------------------------------------

struct Pass<T> {
    r: usize,
    ns: usize,
    /// exp(-2 pi i k q / (ns r)) at k * (r - 1) + q - 1.
    twr: Vec<T>,
    twi: Vec<T>,
}

/// A batched FFT plan for one length (factors 2, 3, 5 only).
pub struct Plan<T> {
    n: usize,
    passes: Vec<Pass<T>>,
}

impl<T: Sample> Plan<T> {
    pub fn new(n: usize) -> Self {
        let mut rad = Vec::new();
        let mut m = n.max(1);
        while m.is_multiple_of(4) {
            rad.push(4);
            m /= 4;
        }
        for p in [2usize, 3, 5] {
            while m.is_multiple_of(p) {
                rad.push(p);
                m /= p;
            }
        }
        assert_eq!(m, 1, "layer FFT length {n} must factor as 2^a 3^b 5^c");
        let mut passes = Vec::with_capacity(rad.len());
        let mut ns = 1;
        for r in rad {
            let len = ns * r;
            let mut twr = Vec::with_capacity(ns * (r - 1));
            let mut twi = Vec::with_capacity(ns * (r - 1));
            for k in 0..ns {
                for q in 1..r {
                    let c = ae_l0::fft::root(k * q, len);
                    twr.push(T::from_f64(c.re));
                    twi.push(T::from_f64(c.im));
                }
            }
            passes.push(Pass { r, ns, twr, twi });
            ns = len;
        }
        Self { n, passes }
    }

    /// Forward transform of `b` lanes in place (`re`, `im` hold
    /// `n * b` values); `sre`, `sim` are scratch of at least that size.
    pub fn forward(&self, re: &mut [T], im: &mut [T], sre: &mut [T], sim: &mut [T], b: usize) {
        let len = self.n * b;
        let (re, im) = (&mut re[..len], &mut im[..len]);
        let (sre, sim) = (&mut sre[..len], &mut sim[..len]);
        let mut in_main = true;
        for p in &self.passes {
            if in_main {
                run_pass(p, self.n, b, re, im, sre, sim);
            } else {
                run_pass(p, self.n, b, sre, sim, re, im);
            }
            in_main = !in_main;
        }
        if !in_main {
            re.copy_from_slice(sre);
            im.copy_from_slice(sim);
        }
    }

    /// Unnormalised inverse: the forward transform with re / im swapped.
    pub fn inverse(&self, re: &mut [T], im: &mut [T], sre: &mut [T], sim: &mut [T], b: usize) {
        self.forward(im, re, sim, sre, b);
    }
}

#[inline(always)]
fn lane<T>(s: &[T], j: usize, b: usize) -> &[T] {
    &s[j * b..j * b + b]
}

/// Mutable lane at element offset `o` (in elements of `b` lanes).
///
/// # Safety
/// Distinct calls in one butterfly must address distinct elements.
#[inline(always)]
#[allow(clippy::mut_from_ref)]
unsafe fn lane_mut<'a, T>(p: SyncPtr<T>, o: usize, b: usize) -> &'a mut [T] {
    std::slice::from_raw_parts_mut(p.0.add(o * b), b)
}

#[inline(always)]
fn run_pass<T: Sample>(
    p: &Pass<T>,
    n: usize,
    b: usize,
    sr: &[T],
    si: &[T],
    dr: &mut [T],
    di: &mut [T],
) {
    let r = p.r;
    let ns = p.ns;
    let stride = n / r;
    assert!(sr.len() >= n * b && si.len() >= n * b && dr.len() >= n * b && di.len() >= n * b);
    let pr = SyncPtr::new(dr);
    let pi = SyncPtr::new(di);
    for j in 0..stride {
        let k = j % ns;
        let o = (j / ns) * ns * r + k;
        let tw = k * (r - 1);
        // SAFETY: outputs o + q * ns for q < r are distinct elements in
        // 0..n (Stockham's output permutation), each b lanes long.
        unsafe {
            match r {
                2 => {
                    let (w1r, w1i) = (p.twr[tw], p.twi[tw]);
                    let (x0r, x0i) = (lane(sr, j, b), lane(si, j, b));
                    let (x1r, x1i) = (lane(sr, j + stride, b), lane(si, j + stride, b));
                    let y0r = lane_mut(pr, o, b);
                    let y0i = lane_mut(pi, o, b);
                    let y1r = lane_mut(pr, o + ns, b);
                    let y1i = lane_mut(pi, o + ns, b);
                    for l in 0..b {
                        let (ar, ai) = (x0r[l], x0i[l]);
                        let br = x1r[l] * w1r - x1i[l] * w1i;
                        let bi = x1r[l] * w1i + x1i[l] * w1r;
                        y0r[l] = ar + br;
                        y0i[l] = ai + bi;
                        y1r[l] = ar - br;
                        y1i[l] = ai - bi;
                    }
                }
                3 => {
                    let k_s: T = T::from_f64(0.866_025_403_784_438_6);
                    let (w1r, w1i, w2r, w2i) = (p.twr[tw], p.twi[tw], p.twr[tw + 1], p.twi[tw + 1]);
                    let (x0r, x0i) = (lane(sr, j, b), lane(si, j, b));
                    let (x1r, x1i) = (lane(sr, j + stride, b), lane(si, j + stride, b));
                    let (x2r, x2i) = (lane(sr, j + 2 * stride, b), lane(si, j + 2 * stride, b));
                    let y0r = lane_mut(pr, o, b);
                    let y0i = lane_mut(pi, o, b);
                    let y1r = lane_mut(pr, o + ns, b);
                    let y1i = lane_mut(pi, o + ns, b);
                    let y2r = lane_mut(pr, o + 2 * ns, b);
                    let y2i = lane_mut(pi, o + 2 * ns, b);
                    for l in 0..b {
                        let (ar, ai) = (x0r[l], x0i[l]);
                        let br = x1r[l] * w1r - x1i[l] * w1i;
                        let bi = x1r[l] * w1i + x1i[l] * w1r;
                        let cr = x2r[l] * w2r - x2i[l] * w2i;
                        let ci = x2r[l] * w2i + x2i[l] * w2r;
                        let (sr_, si_) = (br + cr, bi + ci);
                        let (mr, mi) = (ar - sr_ * T::HALF, ai - si_ * T::HALF);
                        // d = i * S * (b - c)
                        let (dr_, di_) = (-(bi - ci) * k_s, (br - cr) * k_s);
                        y0r[l] = ar + sr_;
                        y0i[l] = ai + si_;
                        y1r[l] = mr - dr_;
                        y1i[l] = mi - di_;
                        y2r[l] = mr + dr_;
                        y2i[l] = mi + di_;
                    }
                }
                4 => {
                    let (w1r, w1i) = (p.twr[tw], p.twi[tw]);
                    let (w2r, w2i) = (p.twr[tw + 1], p.twi[tw + 1]);
                    let (w3r, w3i) = (p.twr[tw + 2], p.twi[tw + 2]);
                    let (x0r, x0i) = (lane(sr, j, b), lane(si, j, b));
                    let (x1r, x1i) = (lane(sr, j + stride, b), lane(si, j + stride, b));
                    let (x2r, x2i) = (lane(sr, j + 2 * stride, b), lane(si, j + 2 * stride, b));
                    let (x3r, x3i) = (lane(sr, j + 3 * stride, b), lane(si, j + 3 * stride, b));
                    let y0r = lane_mut(pr, o, b);
                    let y0i = lane_mut(pi, o, b);
                    let y1r = lane_mut(pr, o + ns, b);
                    let y1i = lane_mut(pi, o + ns, b);
                    let y2r = lane_mut(pr, o + 2 * ns, b);
                    let y2i = lane_mut(pi, o + 2 * ns, b);
                    let y3r = lane_mut(pr, o + 3 * ns, b);
                    let y3i = lane_mut(pi, o + 3 * ns, b);
                    for l in 0..b {
                        let (ar, ai) = (x0r[l], x0i[l]);
                        let br = x1r[l] * w1r - x1i[l] * w1i;
                        let bi = x1r[l] * w1i + x1i[l] * w1r;
                        let cr = x2r[l] * w2r - x2i[l] * w2i;
                        let ci = x2r[l] * w2i + x2i[l] * w2r;
                        let dr_ = x3r[l] * w3r - x3i[l] * w3i;
                        let di_ = x3r[l] * w3i + x3i[l] * w3r;
                        let (s0r, s0i) = (ar + cr, ai + ci);
                        let (d0r, d0i) = (ar - cr, ai - ci);
                        let (s1r, s1i) = (br + dr_, bi + di_);
                        // d1 = i * (b - d)
                        let (d1r, d1i) = (-(bi - di_), br - dr_);
                        y0r[l] = s0r + s1r;
                        y0i[l] = s0i + s1i;
                        y1r[l] = d0r - d1r;
                        y1i[l] = d0i - d1i;
                        y2r[l] = s0r - s1r;
                        y2i[l] = s0i - s1i;
                        y3r[l] = d0r + d1r;
                        y3i[l] = d0i + d1i;
                    }
                }
                5 => {
                    let k_c1: T = T::from_f64(0.309_016_994_374_947_45);
                    let k_c2: T = T::from_f64(-0.809_016_994_374_947_5);
                    let k_s1: T = T::from_f64(0.951_056_516_295_153_6);
                    let k_s2: T = T::from_f64(0.587_785_252_292_473_1);
                    let w = |q: usize| (p.twr[tw + q - 1], p.twi[tw + q - 1]);
                    let ((w1r, w1i), (w2r, w2i), (w3r, w3i), (w4r, w4i)) = (w(1), w(2), w(3), w(4));
                    let (x0r, x0i) = (lane(sr, j, b), lane(si, j, b));
                    let (x1r, x1i) = (lane(sr, j + stride, b), lane(si, j + stride, b));
                    let (x2r, x2i) = (lane(sr, j + 2 * stride, b), lane(si, j + 2 * stride, b));
                    let (x3r, x3i) = (lane(sr, j + 3 * stride, b), lane(si, j + 3 * stride, b));
                    let (x4r, x4i) = (lane(sr, j + 4 * stride, b), lane(si, j + 4 * stride, b));
                    let y0r = lane_mut(pr, o, b);
                    let y0i = lane_mut(pi, o, b);
                    let y1r = lane_mut(pr, o + ns, b);
                    let y1i = lane_mut(pi, o + ns, b);
                    let y2r = lane_mut(pr, o + 2 * ns, b);
                    let y2i = lane_mut(pi, o + 2 * ns, b);
                    let y3r = lane_mut(pr, o + 3 * ns, b);
                    let y3i = lane_mut(pi, o + 3 * ns, b);
                    let y4r = lane_mut(pr, o + 4 * ns, b);
                    let y4i = lane_mut(pi, o + 4 * ns, b);
                    for l in 0..b {
                        let (ar, ai) = (x0r[l], x0i[l]);
                        let br = x1r[l] * w1r - x1i[l] * w1i;
                        let bi = x1r[l] * w1i + x1i[l] * w1r;
                        let cr = x2r[l] * w2r - x2i[l] * w2i;
                        let ci = x2r[l] * w2i + x2i[l] * w2r;
                        let dr_ = x3r[l] * w3r - x3i[l] * w3i;
                        let di_ = x3r[l] * w3i + x3i[l] * w3r;
                        let er = x4r[l] * w4r - x4i[l] * w4i;
                        let ei = x4r[l] * w4i + x4i[l] * w4r;
                        let (t1r, t1i) = (br + er, bi + ei);
                        let (t2r, t2i) = (cr + dr_, ci + di_);
                        let (t3r, t3i) = (br - er, bi - ei);
                        let (t4r, t4i) = (cr - dr_, ci - di_);
                        let (m1r, m1i) =
                            (ar + k_c1 * t1r + k_c2 * t2r, ai + k_c1 * t1i + k_c2 * t2i);
                        let (m2r, m2i) =
                            (ar + k_c2 * t1r + k_c1 * t2r, ai + k_c2 * t1i + k_c1 * t2i);
                        let (n1r, n1i) = (k_s1 * t3r + k_s2 * t4r, k_s1 * t3i + k_s2 * t4i);
                        let (n2r, n2i) = (k_s2 * t3r - k_s1 * t4r, k_s2 * t3i - k_s1 * t4i);
                        y0r[l] = ar + t1r + t2r;
                        y0i[l] = ai + t1i + t2i;
                        // X1 = m1 - i n1, X4 = m1 + i n1 (-i n = (n.i, -n.r))
                        y1r[l] = m1r + n1i;
                        y1i[l] = m1i - n1r;
                        y4r[l] = m1r - n1i;
                        y4i[l] = m1i + n1r;
                        y2r[l] = m2r + n2i;
                        y2i[l] = m2i - n2r;
                        y3r[l] = m2r - n2i;
                        y3i[l] = m2i + n2r;
                    }
                }
                _ => unreachable!(),
            }
        }
    }
}

// ---------------------------------------------------------------------
// 2-D real transforms.
// ---------------------------------------------------------------------

/// Complex rows per row batch (two real rows each).
pub const ROW_BATCH: usize = 8;
/// Columns per column strip.
pub const COL_STRIP: usize = 16;

/// A half spectrum, `[ky][kx]` row-major, kx in `0..hw`.
pub struct Spectrum<T> {
    pub re: Vec<T>,
    pub im: Vec<T>,
}

/// Per-thread scratch of the row / column passes.
pub struct Scratch<T> {
    zr: Vec<T>,
    zi: Vec<T>,
    sr: Vec<T>,
    si: Vec<T>,
    pub row: Vec<T>,
}

pub struct Rfft2<T> {
    pub px: usize,
    pub py: usize,
    pub hw: usize,
    row: Plan<T>,
    col: Plan<T>,
}

impl<T: Sample> Rfft2<T> {
    pub fn new(px: usize, py: usize) -> Self {
        Self {
            px,
            py,
            hw: px / 2 + 1,
            row: Plan::new(px),
            col: Plan::new(py),
        }
    }

    pub fn scratch(&self) -> Scratch<T> {
        let n = (self.px * ROW_BATCH).max(self.py * COL_STRIP);
        Scratch {
            zr: vec![T::ZERO; n],
            zi: vec![T::ZERO; n],
            sr: vec![T::ZERO; n],
            si: vec![T::ZERO; n],
            row: vec![T::ZERO; self.px],
        }
    }

    pub fn row_items(&self, rows: usize) -> usize {
        rows.div_ceil(2 * ROW_BATCH)
    }

    pub fn strips(&self, width: usize) -> usize {
        width.div_ceil(COL_STRIP)
    }

    /// Forward transform of the real padded plane whose row `y`
    /// (`0..py`) `fetch(y, buf)` writes into `buf` (`px` values).
    pub fn forward(&self, fetch: impl Fn(usize, &mut [T]) + Sync, workers: usize) -> Spectrum<T> {
        let (px, py, hw) = (self.px, self.py, self.hw);
        let mut re = vec![T::ZERO; py * hw];
        let mut im = vec![T::ZERO; py * hw];
        let (pre, pim) = (SyncPtr::new(&mut re), SyncPtr::new(&mut im));
        const B: usize = ROW_BATCH;
        // Rows: two real rows per complex lane.
        par_for(
            self.row_items(py),
            workers,
            || self.scratch(),
            |s, item| {
                let y0 = item * 2 * B;
                for l in 0..B {
                    for (part, ya) in [(0usize, y0 + 2 * l), (1, y0 + 2 * l + 1)] {
                        let dst = if part == 0 { &mut s.zr } else { &mut s.zi };
                        if ya < py {
                            fetch(ya, &mut s.row);
                            for x in 0..px {
                                dst[x * B + l] = s.row[x];
                            }
                        } else {
                            for x in 0..px {
                                dst[x * B + l] = T::ZERO;
                            }
                        }
                    }
                }
                self.row
                    .forward(&mut s.zr, &mut s.zi, &mut s.sr, &mut s.si, B);
                for l in 0..B {
                    let (ya, yb) = (y0 + 2 * l, y0 + 2 * l + 1);
                    if ya >= py {
                        break;
                    }
                    // SAFETY: rows ya, yb belong to this item only.
                    let (ar, ai) = unsafe { (pre.slice(ya * hw, hw), pim.slice(ya * hw, hw)) };
                    for kx in 0..hw {
                        let m = if kx == 0 { 0 } else { px - kx };
                        let (zr, zi) = (s.zr[kx * B + l], s.zi[kx * B + l]);
                        let (mr, mi) = (s.zr[m * B + l], s.zi[m * B + l]);
                        ar[kx] = (zr + mr) * T::HALF;
                        ai[kx] = (zi - mi) * T::HALF;
                    }
                    if yb < py {
                        let (br, bi) = unsafe { (pre.slice(yb * hw, hw), pim.slice(yb * hw, hw)) };
                        for kx in 0..hw {
                            let m = if kx == 0 { 0 } else { px - kx };
                            let (zr, zi) = (s.zr[kx * B + l], s.zi[kx * B + l]);
                            let (mr, mi) = (s.zr[m * B + l], s.zi[m * B + l]);
                            br[kx] = (zi + mi) * T::HALF;
                            bi[kx] = (mr - zr) * T::HALF;
                        }
                    }
                }
            },
        );
        // Columns, in strips.
        par_for(
            self.strips(hw),
            workers,
            || self.scratch(),
            |s, item| {
                let kx0 = item * COL_STRIP;
                let b = COL_STRIP.min(hw - kx0);
                for y in 0..py {
                    unsafe { s.zr[y * b..y * b + b].copy_from_slice(pre.slice(y * hw + kx0, b)) };
                    unsafe { s.zi[y * b..y * b + b].copy_from_slice(pim.slice(y * hw + kx0, b)) };
                }
                self.col
                    .forward(&mut s.zr, &mut s.zi, &mut s.sr, &mut s.si, b);
                for y in 0..py {
                    // SAFETY: columns kx0..kx0 + b belong to this item only.
                    unsafe {
                        pre.slice(y * hw + kx0, b)
                            .copy_from_slice(&s.zr[y * b..y * b + b]);
                        pim.slice(y * hw + kx0, b)
                            .copy_from_slice(&s.zi[y * b..y * b + b]);
                    }
                }
            },
        );
        Spectrum { re, im }
    }

    /// Column pass of the inverse for one strip: multiply by the real
    /// kernel spectrum `kern` (`[ky][kx]`, full height), inverse along
    /// y, and store the padded rows listed in `rows` into the compact
    /// `t_re` / `t_im` planes (row `p` of the plane is `rows[p]`).
    pub fn inverse_cols_strip(
        &self,
        spec: &Spectrum<T>,
        kern: &[T],
        strip: usize,
        rows: &[usize],
        t_re: SyncPtr<T>,
        t_im: SyncPtr<T>,
        s: &mut Scratch<T>,
    ) {
        let (py, hw) = (self.py, self.hw);
        let kx0 = strip * COL_STRIP;
        let b = COL_STRIP.min(hw - kx0);
        for y in 0..py {
            let o = y * hw + kx0;
            let (sr, si, k) = (&spec.re[o..o + b], &spec.im[o..o + b], &kern[o..o + b]);
            let (zr, zi) = (&mut s.zr[y * b..y * b + b], &mut s.zi[y * b..y * b + b]);
            for l in 0..b {
                zr[l] = sr[l] * k[l];
                zi[l] = si[l] * k[l];
            }
        }
        self.col
            .inverse(&mut s.zr, &mut s.zi, &mut s.sr, &mut s.si, b);
        for (p, &y) in rows.iter().enumerate() {
            // SAFETY: columns kx0..kx0 + b of the compact planes belong
            // to this strip only.
            unsafe {
                t_re.slice(p * hw + kx0, b)
                    .copy_from_slice(&s.zr[y * b..y * b + b]);
                t_im.slice(p * hw + kx0, b)
                    .copy_from_slice(&s.zi[y * b..y * b + b]);
            }
        }
    }

    /// Row pass of the inverse for compact rows `2 * ROW_BATCH * item ..`
    /// of `t_re` / `t_im` (`n_rows` rows in all): rebuilds each row's
    /// Hermitian half, inverse transforms two rows per lane, normalises
    /// by `1 / (px * py)` and calls `sink(p, row)` with the full real
    /// row (`px` values) of compact row `p`.
    pub fn inverse_rows_item(
        &self,
        t_re: &[T],
        t_im: &[T],
        n_rows: usize,
        item: usize,
        s: &mut Scratch<T>,
        mut sink: impl FnMut(usize, &[T]),
    ) {
        let (px, hw) = (self.px, self.hw);
        const B: usize = ROW_BATCH;
        let p0 = item * 2 * B;
        for l in 0..B {
            let (pa, pb) = (p0 + 2 * l, p0 + 2 * l + 1);
            let zero = [T::ZERO; 0];
            let (ar, ai): (&[T], &[T]) = if pa < n_rows {
                (&t_re[pa * hw..pa * hw + hw], &t_im[pa * hw..pa * hw + hw])
            } else {
                (&zero, &zero)
            };
            let (br, bi): (&[T], &[T]) = if pb < n_rows {
                (&t_re[pb * hw..pb * hw + hw], &t_im[pb * hw..pb * hw + hw])
            } else {
                (&zero, &zero)
            };
            let get = |r: &[T], i: &[T], kx: usize| -> (T, T) {
                if r.is_empty() {
                    (T::ZERO, T::ZERO)
                } else if kx < hw {
                    (r[kx], i[kx])
                } else {
                    (r[px - kx], -i[px - kx])
                }
            };
            for kx in 0..px {
                let (a_r, a_i) = get(ar, ai, kx);
                let (b_r, b_i) = get(br, bi, kx);
                // Z = A + i B
                s.zr[kx * B + l] = a_r - b_i;
                s.zi[kx * B + l] = a_i + b_r;
            }
        }
        self.row
            .inverse(&mut s.zr, &mut s.zi, &mut s.sr, &mut s.si, B);
        let norm = T::from_f64(1.0 / (self.px as f64 * self.py as f64));
        for l in 0..B {
            for part in 0..2 {
                let p = p0 + 2 * l + part;
                if p >= n_rows {
                    break;
                }
                let src = if part == 0 { &s.zr } else { &s.zi };
                let mut row = std::mem::take(&mut s.row);
                for x in 0..px {
                    row[x] = src[x * B + l] * norm;
                }
                sink(p, &row);
                s.row = row;
            }
        }
    }

    /// The real spectrum `[ky][kx]` (full height) of a kernel that is
    /// even in x and in y, given its quadrant `quad[dy][dx]` for
    /// `dy in 0..=iry`, `dx in 0..=irx` (wrapped placement, DC at 0).
    pub fn kernel_spectrum(&self, quad: &[Vec<f32>], workers: usize) -> Vec<T> {
        let (px, py, hw) = (self.px, self.py, self.hw);
        let iry = quad.len() - 1;
        assert!(2 * iry < py && 2 * (quad[0].len() - 1) < px);
        // x direction: R[dy][kx] = sum_dx k(dx, dy) cos(2 pi kx dx / px).
        let cos_x: Vec<f64> = (0..px).map(|m| ae_l0::fft::root(m, px).re).collect();
        let mut rows = vec![T::ZERO; (iry + 1) * hw];
        {
            let prow = SyncPtr::new(&mut rows);
            par_for(
                iry + 1,
                workers,
                || (),
                |_, dy| {
                    let q = &quad[dy];
                    // SAFETY: row dy belongs to this item only.
                    let out = unsafe { prow.slice(dy * hw, hw) };
                    for kx in 0..hw {
                        let mut acc = q[0] as f64;
                        let mut m = 0usize;
                        for &v in &q[1..] {
                            m += kx;
                            if m >= px {
                                m -= px;
                            }
                            acc += 2.0 * v as f64 * cos_x[m];
                        }
                        out[kx] = T::from_f64(acc);
                    }
                },
            );
        }
        // y direction: two real-even columns per complex lane.
        let mut kern = vec![T::ZERO; py * hw];
        let pk = SyncPtr::new(&mut kern);
        let pair = 2 * COL_STRIP;
        par_for(
            hw.div_ceil(pair),
            workers,
            || self.scratch(),
            |s, item| {
                let kx0 = item * pair;
                let n_lo = COL_STRIP.min(hw - kx0);
                let n_hi = COL_STRIP.min(hw.saturating_sub(kx0 + COL_STRIP));
                let b = COL_STRIP;
                for y in 0..py {
                    let dy = y.min(py - y);
                    let (zr, zi) = (&mut s.zr[y * b..y * b + b], &mut s.zi[y * b..y * b + b]);
                    zr.fill(T::ZERO);
                    zi.fill(T::ZERO);
                    if dy <= iry {
                        let r = &rows[dy * hw..dy * hw + hw];
                        zr[..n_lo].copy_from_slice(&r[kx0..kx0 + n_lo]);
                        if n_hi > 0 {
                            zi[..n_hi].copy_from_slice(&r[kx0 + COL_STRIP..kx0 + COL_STRIP + n_hi]);
                        }
                    }
                }
                self.col
                    .forward(&mut s.zr, &mut s.zi, &mut s.sr, &mut s.si, b);
                for y in 0..py {
                    // SAFETY: columns kx0..kx0 + 2 * COL_STRIP belong to this item.
                    unsafe {
                        pk.slice(y * hw + kx0, n_lo)
                            .copy_from_slice(&s.zr[y * b..y * b + n_lo]);
                        if n_hi > 0 {
                            pk.slice(y * hw + kx0 + COL_STRIP, n_hi)
                                .copy_from_slice(&s.zi[y * b..y * b + n_hi]);
                        }
                    }
                }
            },
        );
        kern
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft(re: &[f64], im: &[f64], inverse: bool) -> (Vec<f64>, Vec<f64>) {
        let n = re.len();
        let sgn = if inverse { 1.0 } else { -1.0 };
        let mut or = vec![0.0; n];
        let mut oi = vec![0.0; n];
        for k in 0..n {
            for j in 0..n {
                let a = sgn * 2.0 * std::f64::consts::PI * (j * k % n) as f64 / n as f64;
                or[k] += re[j] * a.cos() - im[j] * a.sin();
                oi[k] += re[j] * a.sin() + im[j] * a.cos();
            }
        }
        (or, oi)
    }

    /// The render pool runs every item exactly once, is reusable
    /// across passes, and turns a worker panic into a panic of the
    /// caller (never a hang): the FFI boundary catches it.
    #[test]
    fn pool_runs_items_and_propagates_panics() {
        let hits: Vec<AtomicUsize> = (0..1000).map(|_| AtomicUsize::new(0)).collect();
        with_pool(4, || {
            for _ in 0..3 {
                par_for(
                    1000,
                    4,
                    || (),
                    |_, i| {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    },
                );
            }
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 3));
        let r = std::panic::catch_unwind(|| {
            with_pool(4, || {
                par_for(
                    64,
                    4,
                    || (),
                    |_, i| {
                        if i == 40 {
                            panic!("boom");
                        }
                    },
                );
            })
        });
        assert!(r.is_err());
        // The pool is gone with the render; a new one works.
        with_pool(3, || par_for(10, 3, || (), |_, _| {}));
    }

    #[test]
    fn batched_plan_matches_naive_dft() {
        for n in [
            1usize, 2, 3, 4, 5, 6, 8, 9, 12, 15, 16, 20, 25, 27, 30, 45, 60, 64, 75, 120,
        ] {
            let b = 3;
            let plan = Plan::new(n);
            let mut re = vec![0.0f32; n * b];
            let mut im = vec![0.0f32; n * b];
            for j in 0..n {
                for l in 0..b {
                    re[j * b + l] = ((j * 7 + l * 3) % 11) as f32 / 11.0 - 0.4;
                    im[j * b + l] = ((j * 5 + l * 13) % 7) as f32 / 7.0 - 0.5;
                }
            }
            for inverse in [false, true] {
                let (mut r, mut i) = (re.clone(), im.clone());
                let (mut s1, mut s2) = (vec![0.0; n * b], vec![0.0; n * b]);
                if inverse {
                    plan.inverse(&mut r, &mut i, &mut s1, &mut s2, b);
                } else {
                    plan.forward(&mut r, &mut i, &mut s1, &mut s2, b);
                }
                for l in 0..b {
                    let xr: Vec<f64> = (0..n).map(|j| re[j * b + l] as f64).collect();
                    let xi: Vec<f64> = (0..n).map(|j| im[j * b + l] as f64).collect();
                    let (er, ei) = naive_dft(&xr, &xi, inverse);
                    for k in 0..n {
                        assert!(
                            (r[k * b + l] as f64 - er[k]).abs() < 1e-4 * n as f64,
                            "n {n}"
                        );
                        assert!(
                            (i[k * b + l] as f64 - ei[k]).abs() < 1e-4 * n as f64,
                            "n {n}"
                        );
                    }
                }
            }
        }
    }

    /// Forward + kernel multiply + inverse equals the direct circular
    /// convolution with an even kernel, on odd and even sizes.
    #[test]
    fn real_2d_convolution_matches_direct() {
        for &(px, py) in &[(20usize, 15usize), (16, 9), (45, 32), (12, 25)] {
            let f = Rfft2::new(px, py);
            let plane: Vec<f32> = (0..px * py)
                .map(|i| ((i * 37 + (i / px) * 11) % 17) as f32 / 17.0)
                .collect();
            let (irx, iry) = (3usize, 2usize);
            let quad: Vec<Vec<f32>> = (0..=iry)
                .map(|dy| {
                    (0..=irx)
                        .map(|dx| 1.0 / (1.0 + (dx * dx + 2 * dy * dy) as f32))
                        .collect()
                })
                .collect();
            let spec = f.forward(
                |y, buf| buf.copy_from_slice(&plane[y * px..(y + 1) * px]),
                3,
            );
            let kern = f.kernel_spectrum(&quad, 2);
            let rows: Vec<usize> = (0..py).collect();
            let mut tr = vec![0.0f32; py * f.hw];
            let mut ti = vec![0.0f32; py * f.hw];
            let (ptr, pti) = (SyncPtr::new(&mut tr), SyncPtr::new(&mut ti));
            let mut s = f.scratch();
            for strip in 0..f.strips(f.hw) {
                f.inverse_cols_strip(&spec, &kern, strip, &rows, ptr, pti, &mut s);
            }
            let mut out = vec![0.0f32; px * py];
            for item in 0..f.row_items(py) {
                f.inverse_rows_item(&tr, &ti, py, item, &mut s, |p, row| {
                    out[rows[p] * px..rows[p] * px + px].copy_from_slice(row);
                });
            }
            for y in 0..py {
                for x in 0..px {
                    let mut acc = 0.0f64;
                    for dy in -(iry as i32)..=iry as i32 {
                        for dx in -(irx as i32)..=irx as i32 {
                            let k =
                                quad[dy.unsigned_abs() as usize][dx.unsigned_abs() as usize] as f64;
                            let sx = (x as i32 - dx).rem_euclid(px as i32) as usize;
                            let sy = (y as i32 - dy).rem_euclid(py as i32) as usize;
                            acc += k * plane[sy * px + sx] as f64;
                        }
                    }
                    let got = out[y * px + x] as f64;
                    assert!(
                        (got - acc).abs() < 2e-5 * acc.abs().max(1.0),
                        "{px}x{py} ({x},{y}): {got} vs {acc}"
                    );
                }
            }
        }
    }
}
