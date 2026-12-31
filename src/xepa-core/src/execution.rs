//! Bounded execution and cooperative cancellation for native solvers.
//! Bind a token to the duration of a synchronous solve. At a parallel
//! boundary explicitly propagate it into each worker with with_stop.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};
pub type Stop = Arc<AtomicBool>;
thread_local! {
    static CURRENT: RefCell<Option<Stop>> = const { RefCell::new(None) };
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

pub(crate) fn install_worker_stop(stop: Stop) {
    CURRENT.set(Some(stop));
}
pub fn token() -> Option<Stop> {
    CURRENT.with_borrow(Clone::clone)
}
#[inline]
pub fn cancelled() -> bool {
    CURRENT.with_borrow(|v| v.as_ref().is_some_and(|s| s.load(Ordering::Relaxed)))
}
#[inline]
pub fn in_worker() -> bool {
    WORKER.get()
}
pub fn with_worker<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            WORKER.set(self.0);
        }
    }
    let _guard = Restore(WORKER.replace(true));
    f()
}
pub fn with_stop<T>(stop: Option<Stop>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Stop>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.set(self.0.take());
        }
    }
    let _guard = Restore(CURRENT.replace(stop));
    f()
}

/// Reuse a cached Rayon pool per thread count, avoiding per-call OS thread churn.
pub fn run<T: Send>(
    threads: usize,
    f: impl FnOnce() -> T + Send,
) -> Result<T, rayon::ThreadPoolBuildError> {
    let parent = token();
    let count = threads.max(1);
    let cache = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let pool = {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(&count).cloned()
    };
    let pool = match pool {
        Some(existing) => existing,
        None => {
            let built = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(count).build()?);
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.entry(count).or_insert_with(|| built.clone()).clone()
        }
    };
    Ok(pool.install(|| with_stop(parent, f)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accepted_result_stops_the_running_loser() {
        run(2, || {
            let started = AtomicBool::new(false);
            let end = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let winner = crate::orchestrator::first_verified(2, move |i, _| {
                if i == 0 {
                    started.store(true, Ordering::Release);
                    while !cancelled() && std::time::Instant::now() < end {
                        std::thread::yield_now();
                    }
                    assert!(cancelled());
                    None
                } else {
                    while !started.load(Ordering::Acquire) && std::time::Instant::now() < end {
                        std::thread::yield_now();
                    }
                    assert!(started.load(Ordering::Acquire));
                    Some(42)
                }
            });
            assert_eq!(winner, Some(42));
            assert!(!cancelled());
        })
        .unwrap();
    }
    #[test]
    fn stop_is_scoped() {
        with_stop(Some(Arc::new(AtomicBool::new(true))), || {
            assert!(cancelled());
            with_stop(None, || assert!(!cancelled()));
            assert!(cancelled());
        });
        assert!(!cancelled());
    }
    #[test]
    fn rejected_candidate_does_not_cancel() {
        run(1, || {
            assert_eq!(
                crate::orchestrator::first_verified(3, |i, _| {
                    assert!(i < 2);
                    (i == 1).then_some(i)
                }),
                Some(1)
            );
            assert!(!cancelled());
        })
        .unwrap();
    }
}
