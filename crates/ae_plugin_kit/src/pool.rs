//! Threads that stay alive between parallel loops.
//!
//! Starting 24 threads takes 0.6 ms on Windows, and an effect runs dozens
//! of parallel loops per frame. With the pool a loop starts in a few
//! microseconds.
//!
//! The pool is opt-in ([`enable`]) because its threads never end: only a
//! library that stays loaded until the process exits may use it. YMM4
//! keeps its native libraries; After Effects may unload a plug-in, so the
//! `.aex` files start threads per loop.

use std::collections::VecDeque;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// How long an idle thread looks for the next loop before it sleeps.
const SPIN: Duration = Duration::from_micros(60);

/// From now on [`run`] uses the pool.
pub fn enable() {
    ENABLED.store(true, Ordering::Relaxed);
}

type Task = dyn Fn(usize) + Sync + 'static;

struct Job {
    /// Valid while `done < n`: `run` does not return before that.
    task: *const Task,
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
    lock: Mutex<()>,
    finished: Condvar,
}

// SAFETY: `task` is `Sync` and is only used while its owner waits.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn open(&self) -> bool {
        self.next.load(Ordering::Relaxed) < self.n
    }

    /// Takes indices until none is left.
    fn help(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            // SAFETY: index `i` is not done, so the owner still waits.
            let task = unsafe { &*self.task };
            if catch_unwind(AssertUnwindSafe(|| task(i))).is_err() {
                self.panicked.store(true, Ordering::Relaxed);
            }
            if self.done.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
                let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                self.finished.notify_all();
            }
        }
    }
}

#[derive(Default)]
struct Pool {
    jobs: Mutex<VecDeque<Arc<Job>>>,
    /// Counts the jobs ever queued: what spinning threads watch.
    queued: AtomicUsize,
    wake: Condvar,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    static STARTED: OnceLock<()> = OnceLock::new();
    let pool = POOL.get_or_init(Pool::default);
    STARTED.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, usize::from) - 1;
        for _ in 0..threads {
            // Without threads the caller does all the work itself.
            let _ = std::thread::Builder::new()
                .name("effect worker".into())
                .spawn(move || worker(pool));
        }
    });
    pool
}

fn worker(pool: &'static Pool) {
    loop {
        let seen = pool.queued.load(Ordering::Acquire);
        let job = {
            let mut jobs = pool.jobs.lock().unwrap_or_else(|e| e.into_inner());
            while jobs.front().is_some_and(|j| !j.open()) {
                jobs.pop_front();
            }
            jobs.iter().find(|j| j.open()).cloned()
        };
        if let Some(job) = job {
            job.help();
            continue;
        }
        let idle = || pool.queued.load(Ordering::Acquire) == seen;
        let start = Instant::now();
        while idle() && start.elapsed() < SPIN {
            std::hint::spin_loop();
        }
        if idle() {
            let mut jobs = pool.jobs.lock().unwrap_or_else(|e| e.into_inner());
            while idle() {
                jobs = pool.wake.wait(jobs).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

/// Calls `task(0..n)`, each index once, on up to `n` threads including
/// this one. Returns when all are done; a panic in one is passed on.
pub fn run(n: usize, task: &(dyn Fn(usize) + Sync)) {
    if n <= 1 {
        if n == 1 {
            task(0);
        }
        return;
    }
    if !ENABLED.load(Ordering::Relaxed) {
        run_scoped(n, task);
        return;
    }
    let pool = pool();
    // SAFETY: only the lifetime changes; see `Job::task`.
    let task: *const Task =
        unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static Task>(task) };
    let job = Arc::new(Job {
        task,
        n,
        next: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        panicked: AtomicBool::new(false),
        lock: Mutex::new(()),
        finished: Condvar::new(),
    });
    {
        // Counted under the lock, so that no thread goes to sleep on it.
        let mut jobs = pool.jobs.lock().unwrap_or_else(|e| e.into_inner());
        jobs.push_back(job.clone());
        pool.queued.fetch_add(1, Ordering::Release);
    }
    pool.wake.notify_all();
    job.help();
    let start = Instant::now();
    while job.done.load(Ordering::Acquire) < n && start.elapsed() < SPIN {
        std::hint::spin_loop();
    }
    if job.done.load(Ordering::Acquire) < n {
        let mut guard = job.lock.lock().unwrap_or_else(|e| e.into_inner());
        while job.done.load(Ordering::Acquire) < n {
            guard = job.finished.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
    if job.panicked.load(Ordering::Relaxed) {
        resume_unwind(Box::new("a parallel task panicked"));
    }
}

/// [`run`] without the pool: `n` threads that have ended when this returns
/// (see [`crate::scoped`]), so that the host may unload the plug-in.
pub(crate) fn run_scoped(n: usize, task: &(dyn Fn(usize) + Sync)) {
    crate::scoped::scope(|scope| {
        for i in 0..n {
            scope.spawn(move || task(i));
        }
    });
}

/// Whether loops should be cut finer than one piece per thread: cheap
/// with the pool, and it evens out cores of different speed.
pub fn pieces(workers: usize) -> usize {
    if workers > 1 && ENABLED.load(Ordering::Relaxed) {
        workers * 3
    } else {
        workers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_index_runs_once_also_nested_and_from_many_threads() {
        enable();
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    for round in 0..200 {
                        let n = 1 + round % 9;
                        let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                        let inner = AtomicUsize::new(0);
                        run(n, &|i| {
                            hits[i].fetch_add(1, Ordering::Relaxed);
                            run(3, &|_| {
                                inner.fetch_add(1, Ordering::Relaxed);
                            });
                        });
                        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
                        assert_eq!(inner.load(Ordering::Relaxed), 3 * n);
                    }
                });
            }
        });
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_survives() {
        enable();
        let r = catch_unwind(|| run(8, &|i| assert!(i != 5, "expected in this test")));
        assert!(r.is_err());
        let sum = AtomicUsize::new(0);
        run(8, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 28);
    }
}
