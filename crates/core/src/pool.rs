//! Worker threads shared by ingestion, matching, walking and grepping.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Cooperative cancellation flag. Clones share the flag.
#[derive(Clone, Default)]
pub struct Cancel(Arc<AtomicBool>);
impl Cancel {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed)
    }
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

pub struct Pool {
    threads: usize,
}

impl Pool {
    /// `threads == 0` means one per available CPU.
    pub fn new(threads: usize) -> Arc<Pool> {
        let threads = if threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            threads
        };
        Arc::new(Pool { threads })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `f(worker, task)` for every task in `0..tasks`, handing tasks out
    /// in increasing order, and returns when all have finished. `worker` is
    /// `< threads()` and no two concurrent calls share a worker number. The
    /// caller's thread takes part as a worker.
    // Placeholder: spawns per call. The core owner replaces it with parked threads.
    pub fn run<F: Fn(usize, usize) + Sync>(&self, tasks: usize, f: F) {
        let next = AtomicUsize::new(0);
        let work = |w: usize| {
            loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= tasks {
                    break;
                }
                f(w, t);
            }
        };
        let n = self.threads.min(tasks);
        if n <= 1 {
            return work(0);
        }
        std::thread::scope(|s| {
            for w in 1..n {
                let work = &work;
                s.spawn(move || work(w));
            }
            work(0);
        });
    }
}
