//! Independent solver lanes. The caller owns publication and validation
//! belongs to the attempt. No losing lane borrows a caller's stack.
use crate::execution::{self, Stop};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::Duration;

pub fn first_verified<T: Send + 'static>(
    count: usize,
    attempt: impl Fn(usize, &AtomicBool) -> Option<T> + Sync + Send + 'static,
) -> Option<T> {
    if count == 0 || execution::cancelled() {
        return None;
    }
    let parent = execution::token();
    let stop = Stop::default();
    let attempt = Arc::new(attempt);
    let total = rayon::current_num_threads();
    let lanes = count.min(total);
    let (tx, rx) = mpsc::channel();
    for lane in 0..lanes {
        let threads = total / lanes + usize::from(lane < total % lanes);
        let attempt = attempt.clone();
        let tx = tx.clone();
        let token = stop.clone();
        let workers = token.clone();
        // A private pool prevents nested factorization work from stealing
        // another lane's only thread. Pool lifetime follows the job.
        let Ok(pool) = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .start_handler(move |_| execution::install_worker_stop(workers.clone()))
            .build()
        else {
            continue;
        };
        pool.spawn(move || {
            for i in (lane..count).step_by(lanes) {
                if token.load(Ordering::Acquire) {
                    break;
                }
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| attempt(i, &token)));
                if let Ok(Some(value)) = result {
                    let _ = tx.send(value);
                    token.store(true, Ordering::Release);
                    break;
                }
            }
        });
    }
    drop(tx);
    let winner = loop {
        if parent.as_ref().is_some_and(|p| p.load(Ordering::Acquire)) {
            break None;
        }
        match rx.recv_timeout(Duration::from_millis(2)) {
            Ok(value) => break Some(value),
            Err(mpsc::RecvTimeoutError::Disconnected) => break None,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    };
    stop.store(true, Ordering::Release);
    winner.filter(|_| !execution::cancelled())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn publication_does_not_join_a_blocked_loser() {
        let (done, rx) = mpsc::channel();
        let release = Arc::new(std::sync::Barrier::new(2));
        let blocker = release.clone();
        let (won, result) = mpsc::channel();
        std::thread::spawn(move || {
            let answer = execution::run(2, move || {
                let ready = std::sync::Barrier::new(2);
                first_verified(2, move |i, _| {
                    ready.wait();
                    if i == 0 {
                        blocker.wait();
                        done.send(execution::cancelled()).unwrap();
                        None
                    } else {
                        Some(7)
                    }
                })
            })
            .unwrap();
            won.send(answer).unwrap();
        });
        let answer = result.recv_timeout(Duration::from_secs(3));
        release.wait();
        assert_eq!(answer.unwrap(), Some(7));
        assert!(rx.recv_timeout(Duration::from_secs(3)).unwrap());
    }

    #[test]
    fn nested_workers_see_parent_cancellation_without_a_winner() {
        let parent = Stop::default();
        let external = parent.clone();
        execution::with_stop(Some(parent), || {
            let result = execution::run(2, move || {
                first_verified(1, move |_, _| {
                    external.store(true, Ordering::Release);
                    let until = std::time::Instant::now() + Duration::from_secs(2);
                    while !execution::cancelled() && std::time::Instant::now() < until {
                        std::thread::yield_now();
                    }
                    Some(7)
                })
            })
            .unwrap();
            assert_eq!(result, None);
        });
    }
}
