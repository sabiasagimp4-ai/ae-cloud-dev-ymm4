//! Scoped threads that are really gone when the scope returns.
//!
//! `std::thread::scope` returns once every closure has finished, but a
//! thread runs a little longer than its closure: it still has to return
//! from the call that woke the scope's owner and to run its thread-local
//! destructors. That code is part of the plug-in, and a host may unload the
//! plug-in as soon as the render returns. The thread then continues in
//! unmapped memory (access violation 0xC0000005). Joining a thread waits
//! for the operating system's thread to end, so plug-in code must join
//! every thread it starts: with [`scope`], or with [`join_all`] when the
//! threads return something.

use std::any::Any;
use std::cell::RefCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::thread::ScopedJoinHandle;

/// Joins every thread, then returns their results in order. If any
/// panicked, the first panic is passed on, but only after all have ended.
pub fn join_all<'scope, T: 'scope>(
    handles: impl IntoIterator<Item = ScopedJoinHandle<'scope, T>>,
) -> Vec<T> {
    let mut results = Vec::new();
    let mut panic: Option<Box<dyn Any + Send>> = None;
    for handle in handles {
        match handle.join() {
            Ok(result) => results.push(result),
            Err(e) => {
                panic.get_or_insert(e);
            }
        }
    }
    if let Some(e) = panic {
        resume_unwind(e);
    }
    results
}

/// What [`scope`] gives its closure to start threads with.
pub struct Scope<'scope, 'env: 'scope> {
    inner: &'scope std::thread::Scope<'scope, 'env>,
    handles: RefCell<Vec<ScopedJoinHandle<'scope, ()>>>,
}

impl<'scope> Scope<'scope, '_> {
    /// Starts a thread that [`scope`] joins.
    pub fn spawn(&self, f: impl FnOnce() + Send + 'scope) {
        let handle = self.inner.spawn(f);
        self.handles.borrow_mut().push(handle);
    }
}

/// `std::thread::scope`, except that every thread is joined before this
/// returns or passes on a panic (of `f`, else the first one of a thread).
pub fn scope<'env, T>(f: impl for<'scope> FnOnce(&Scope<'scope, 'env>) -> T) -> T {
    std::thread::scope(|inner| {
        let scope = Scope {
            inner,
            handles: RefCell::new(Vec::new()),
        };
        let result = catch_unwind(AssertUnwindSafe(|| f(&scope)));
        let joined = catch_unwind(AssertUnwindSafe(|| join_all(scope.handles.into_inner())));
        match (result, joined) {
            (Ok(value), Ok(_)) => value,
            (Err(e), _) | (_, Err(e)) => resume_unwind(e),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// Counts itself when its thread has all but ended: thread-local
    /// destructors run after the closure, where `std::thread::scope` no
    /// longer waits.
    struct AtExit(&'static AtomicUsize);

    impl Drop for AtExit {
        fn drop(&mut self) {
            std::thread::sleep(Duration::from_millis(50));
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    thread_local! {
        static AT_EXIT: RefCell<Option<AtExit>> = const { RefCell::new(None) };
    }

    fn count_exit(ended: &'static AtomicUsize) {
        AT_EXIT.with(|slot| *slot.borrow_mut() = Some(AtExit(ended)));
    }

    #[test]
    fn scope_waits_for_the_threads_not_just_their_closures() {
        static ENDED: AtomicUsize = AtomicUsize::new(0);
        scope(|s| {
            for _ in 0..4 {
                s.spawn(|| count_exit(&ENDED));
            }
        });
        assert_eq!(ENDED.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn pool_run_waits_for_the_threads_too() {
        static ENDED: AtomicUsize = AtomicUsize::new(0);
        // Whether another test enabled the pool must not matter here.
        crate::pool::run_scoped(4, &|_| count_exit(&ENDED));
        assert_eq!(ENDED.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn a_thread_panic_is_passed_on_after_all_threads_ended() {
        static ENDED: AtomicUsize = AtomicUsize::new(0);
        let r = catch_unwind(|| {
            scope(|s| {
                for i in 0..4 {
                    s.spawn(move || {
                        count_exit(&ENDED);
                        assert!(i != 0, "expected in this test");
                    });
                }
            })
        });
        let message = r.expect_err("passed on");
        assert_eq!(
            message.downcast_ref::<&str>(),
            Some(&"expected in this test")
        );
        assert_eq!(ENDED.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn a_panic_of_the_caller_still_joins_the_threads() {
        static ENDED: AtomicUsize = AtomicUsize::new(0);
        let r = catch_unwind(|| {
            scope(|s| {
                s.spawn(|| count_exit(&ENDED));
                panic!("expected in this test");
            })
        });
        assert!(r.is_err());
        assert_eq!(ENDED.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn join_all_keeps_the_order_and_joins_past_a_panic() {
        static ENDED: AtomicUsize = AtomicUsize::new(0);
        let squares = std::thread::scope(|s| {
            let handles: Vec<_> = (0..5).map(|i| s.spawn(move || i * i)).collect();
            join_all(handles)
        });
        assert_eq!(squares, [0, 1, 4, 9, 16]);
        let ended = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|i| {
                    s.spawn(move || {
                        count_exit(&ENDED);
                        assert!(i != 0, "expected in this test");
                    })
                })
                .collect();
            let r = catch_unwind(AssertUnwindSafe(|| join_all(handles)));
            assert!(r.is_err());
            ENDED.load(Ordering::SeqCst)
        });
        assert_eq!(ended, 4);
    }
}
