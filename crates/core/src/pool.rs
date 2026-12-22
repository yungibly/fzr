//! Worker threads shared by ingestion, matching, walking and grepping.
//!
//! A pool of `n` threads owns `n - 1` helpers; the thread that asks for work
//! is always the n-th. Helpers start when first needed and sleep between jobs.
//! A job lives on the stack of the thread that posted it. Every helper that
//! enters a job is counted, and the poster leaves only when that count is back
//! to zero, which is what makes it sound to lend helpers borrowed closures.
use std::any::Any;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// Cooperative cancellation flag. Clones share the flag.
#[derive(Clone, Default)]
pub struct Cancel(Arc<CancelInner>);

#[derive(Default)]
struct CancelInner {
    flag: AtomicBool,
    /// Readable once cancelled; exists only if somebody waits on it.
    #[cfg(unix)]
    pipe: OnceLock<Option<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)>>,
}

impl Cancel {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        // SeqCst pairs with `fd`: either this sees the pipe, or `fd`'s caller
        // sees the flag.
        self.0.flag.store(true, Ordering::SeqCst);
        #[cfg(unix)]
        if let Some(Some((_, w))) = self.0.pipe.get() {
            let _ = rustix::io::write(w, &[1]);
        }
    }
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.0.flag.load(Ordering::Relaxed)
    }
    /// A descriptor that becomes readable on cancellation, for use with
    /// `poll`. Check [`Cancel::is_cancelled`] after calling this and before
    /// blocking. `None` if the system has no descriptors left.
    #[cfg(unix)]
    pub fn fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        use std::os::fd::AsFd;
        let p = self.0.pipe.get_or_init(|| {
            let (r, w) = std::io::pipe().ok()?;
            // So that no number of `cancel` calls can block.
            rustix::io::ioctl_fionbio(&w, true).ok()?;
            Some((r.into(), w.into()))
        });
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.0.flag.load(Ordering::SeqCst)
            && let Some((_, w)) = p
        {
            // `cancel` may have run before the pipe existed.
            let _ = rustix::io::write(w, &[1]);
        }
        p.as_ref().map(|(r, _)| r.as_fd())
    }
}

/// How long a helper looks for the next job before it goes to sleep. Waking a
/// sleeping thread costs both sides tens of microseconds.
const SPIN: Duration = Duration::from_micros(50);

pub struct Pool {
    threads: usize,
    shared: Arc<Shared>,
}

struct Shared {
    state: Mutex<State>,
    work: Condvar,
    /// Sum of `Job::wanted`, readable without the lock by spinning helpers.
    wanted: AtomicUsize,
    /// Helpers that would notice `wanted` without being woken.
    spinning: AtomicUsize,
    max_helpers: usize,
    spin: Duration,
}

#[derive(Default)]
struct State {
    jobs: Vec<JobRef>,
    started: usize,
    idle: usize,
    shutdown: bool,
}

#[derive(Clone, Copy, PartialEq)]
struct JobRef(*const Job<'static>);
// SAFETY: a `Job` is `Sync` (all of its fields are), and `JobRef`s are used
// only while the job is registered or its `active` count is above zero.
unsafe impl Send for JobRef {}

struct Job<'a> {
    /// Called once by each helper that joins, with its worker number.
    body: &'a (dyn Fn(usize) + Sync),
    /// How many more helpers may join. Changed only under `Shared::state`.
    wanted: AtomicUsize,
    /// Helpers inside `body`. Changed only under `Shared::state`.
    active: AtomicUsize,
    /// Signalled, under `Shared::state`, when `active` drops to zero.
    done: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl<'a> Job<'a> {
    fn new(body: &'a (dyn Fn(usize) + Sync), wanted: usize) -> Self {
        Job {
            body,
            wanted: AtomicUsize::new(wanted),
            active: AtomicUsize::new(0),
            done: Condvar::new(),
            panic: Mutex::new(None),
        }
    }
    fn to_ref(&self) -> JobRef {
        JobRef((self as *const Job<'a>).cast())
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Gets enough helpers for all wanted places to look at the job list.
    fn call_helpers(self: &Arc<Self>, g: MutexGuard<'_, State>) {
        let wanted = self.wanted.load(Ordering::Relaxed);
        let missing = wanted.saturating_sub(self.spinning.load(Ordering::Relaxed));
        let (idle, can_start) = (g.idle, g.started < self.max_helpers);
        drop(g);
        if missing == 0 {
        } else if missing >= idle {
            if idle > 0 {
                self.work.notify_all();
            }
            if missing > idle && can_start {
                self.start_helper();
            }
        } else {
            (0..missing).for_each(|_| self.work.notify_one());
        }
    }

    /// Starts one more thread. Each new thread starts two more while there is
    /// need, so a job's poster pays for one start only.
    fn start_helper(self: &Arc<Self>) {
        let worker = {
            let mut g = self.lock();
            if g.started >= self.max_helpers {
                return;
            }
            g.started += 1;
            g.started
        };
        let shared = self.clone();
        let started = std::thread::Builder::new()
            .name("fzr-worker".into())
            .spawn(move || shared.helper(worker));
        if started.is_err() {
            // Out of threads: posters do the work themselves. Numbers must stay
            // unique, so give this one back only if it is still the last.
            let mut g = self.lock();
            if g.started == worker {
                g.started -= 1;
            }
        }
    }

    fn helper(self: Arc<Self>, worker: usize) {
        for _ in 0..2 {
            let need = {
                let g = self.lock();
                g.started < self.max_helpers && self.wanted.load(Ordering::Relaxed) > g.idle + 1
            };
            if need {
                self.start_helper();
            }
        }
        let mut g = self.lock();
        loop {
            if g.shutdown {
                return;
            }
            let job = g
                .jobs
                .iter()
                .copied()
                // SAFETY: jobs in the list are alive while the lock is held.
                .filter(|j| unsafe { &*j.0 }.wanted.load(Ordering::Relaxed) > 0)
                .min_by_key(|j| unsafe { &*j.0 }.active.load(Ordering::Relaxed));
            if let Some(j) = job {
                // SAFETY: the job is registered now, and from the increment of
                // `active` until its decrement below the poster cannot leave.
                let job = unsafe { &*j.0 };
                job.wanted.fetch_sub(1, Ordering::Relaxed);
                self.wanted.fetch_sub(1, Ordering::Relaxed);
                job.active.fetch_add(1, Ordering::Relaxed);
                drop(g);
                if let Err(p) = catch_unwind(AssertUnwindSafe(|| (job.body)(worker))) {
                    job.panic.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(p);
                }
                g = self.lock();
                if job.active.fetch_sub(1, Ordering::Release) == 1 {
                    job.done.notify_all();
                }
                continue;
            }
            // Spin for a moment, then sleep. `wanted` only rises under the
            // lock, so the check above cannot miss work before the wait.
            self.spinning.fetch_add(1, Ordering::Relaxed);
            drop(g);
            let found = spin_until(self.spin, || self.wanted.load(Ordering::Relaxed) > 0);
            g = self.lock();
            self.spinning.fetch_sub(1, Ordering::Relaxed);
            if !found && self.wanted.load(Ordering::Relaxed) == 0 && !g.shutdown {
                g.idle += 1;
                g = self.work.wait(g).unwrap_or_else(|e| e.into_inner());
                g.idle -= 1;
            }
        }
    }

    fn register(self: &Arc<Self>, job: &Job) {
        let n = job.wanted.load(Ordering::Relaxed);
        let mut g = self.lock();
        g.jobs.push(job.to_ref());
        self.wanted.fetch_add(n, Ordering::Relaxed);
        if n > 0 {
            self.call_helpers(g);
        }
    }

    /// Lets `more` further helpers into a registered job, up to `limit`
    /// waiting to join.
    fn want(self: &Arc<Self>, job: &Job, more: usize, limit: usize) {
        let g = self.lock();
        let have = job.wanted.load(Ordering::Relaxed);
        let more = more.min(limit.saturating_sub(have));
        if more > 0 {
            job.wanted.fetch_add(more, Ordering::Relaxed);
            self.wanted.fetch_add(more, Ordering::Relaxed);
            self.call_helpers(g);
        }
    }

    /// Closes the job to new helpers and waits for those inside. The job may
    /// be freed after this.
    fn retire(&self, job: &Job) {
        let mut g = self.lock();
        let left = job.wanted.swap(0, Ordering::Relaxed);
        self.wanted.fetch_sub(left, Ordering::Relaxed);
        let r = job.to_ref();
        g.jobs.retain(|j| *j != r);
        if job.active.load(Ordering::Relaxed) > 0 {
            drop(g);
            // Helpers usually finish their last task within microseconds.
            spin_until(self.spin, || job.active.load(Ordering::Acquire) == 0);
            g = self.lock();
            while job.active.load(Ordering::Relaxed) > 0 {
                g = job.done.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

fn spin_until(limit: Duration, ready: impl Fn() -> bool) -> bool {
    if ready() {
        return true;
    }
    if limit.is_zero() {
        return false;
    }
    let start = Instant::now();
    loop {
        for _ in 0..32 {
            std::hint::spin_loop();
            if ready() {
                return true;
            }
        }
        if start.elapsed() >= limit {
            return false;
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.lock().shutdown = true;
        self.shared.work.notify_all();
    }
}

impl Pool {
    /// `threads == 0` means one per available CPU.
    pub fn new(threads: usize) -> Arc<Pool> {
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        let threads = if threads == 0 { cpus } else { threads };
        let shared = Shared {
            state: Mutex::default(),
            work: Condvar::new(),
            wanted: AtomicUsize::new(0),
            spinning: AtomicUsize::new(0),
            max_helpers: threads - 1,
            // With more threads than CPUs, spinning takes time from the
            // thread being waited for.
            spin: if threads <= cpus { SPIN } else { Duration::ZERO },
        };
        Arc::new(Pool { threads, shared: Arc::new(shared) })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `f(worker, task)` for every task in `0..tasks`, handing tasks out
    /// in increasing order, and returns when all have finished. `worker` is
    /// `< threads()` and no two concurrent calls share a worker number. The
    /// caller's thread takes part as a worker.
    ///
    /// Several threads may call `run` on one pool, and `f` may call it again:
    /// each run numbers its own workers and makes progress on its caller's
    /// thread alone if the helpers are busy. If `f` panics, no further tasks
    /// start and the panic continues in the caller.
    pub fn run<F: Fn(usize, usize) + Sync>(&self, tasks: usize, f: F) {
        let helpers = (self.threads - 1).min(tasks.saturating_sub(1));
        if helpers == 0 {
            return (0..tasks).for_each(|t| f(0, t));
        }
        let next = AtomicUsize::new(0);
        self.team(helpers, &|w| {
            /// Ends the run if `f` unwinds.
            struct Stop<'a>(&'a AtomicUsize, usize);
            impl Drop for Stop<'_> {
                fn drop(&mut self) {
                    if std::thread::panicking() {
                        self.0.store(self.1, Ordering::Relaxed);
                    }
                }
            }
            let _stop = Stop(&next, tasks);
            loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= tasks {
                    break;
                }
                f(w, t);
            }
        });
    }

    /// Runs `body(0)` here and `body(w)` on up to `helpers` helpers.
    fn team(&self, helpers: usize, body: &(dyn Fn(usize) + Sync)) {
        let job = Job::new(body, helpers);
        self.shared.register(&job);
        let mine = catch_unwind(AssertUnwindSafe(|| body(0)));
        self.shared.retire(&job);
        finish(mine, job);
    }

    /// Calls `f` with a [`Scope`] that accepts tasks while `f` goes on, for
    /// work that turns up bit by bit. Returns when `f` and all tasks are done.
    /// Helpers are taken only while tasks are waiting.
    pub fn scope<'env, R>(&self, f: impl FnOnce(&Scope<'_, 'env>) -> R) -> R {
        let tasks = Tasks { queue: Mutex::default(), len: AtomicUsize::new(0) };
        let body = |w: usize| while tasks.run_one(w) {};
        let job = Job::new(&body, 0);
        self.shared.register(&job);
        let scope = Scope { pool: self, job: &job, tasks: &tasks, _env: PhantomData };
        let mut value = catch_unwind(AssertUnwindSafe(|| f(&scope)));
        if value.is_err() {
            tasks.clear();
        } else if let Err(p) = catch_unwind(AssertUnwindSafe(|| body(0))) {
            tasks.clear();
            value = Err(p);
        }
        self.shared.retire(&job);
        finish(value, job)
    }
}

/// Hands on the outcome of the poster's part, or the first panic.
fn finish<R>(mine: std::thread::Result<R>, job: Job) -> R {
    let theirs = job.panic.into_inner().unwrap_or_else(|e| e.into_inner());
    match (mine, theirs) {
        (Ok(r), None) => r,
        (Err(p), _) | (Ok(_), Some(p)) => resume_unwind(p),
    }
}

type Task<'env> = Box<dyn FnOnce(usize) + Send + 'env>;

struct Tasks<'env> {
    queue: Mutex<VecDeque<Task<'env>>>,
    len: AtomicUsize,
}

impl Tasks<'_> {
    fn run_one(&self, worker: usize) -> bool {
        let task = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let t = q.pop_front();
            self.len.store(q.len(), Ordering::Relaxed);
            t
        };
        task.map(|t| t(worker)).is_some()
    }
    fn clear(&self) {
        let q = std::mem::take(&mut *self.queue.lock().unwrap_or_else(|e| e.into_inner()));
        self.len.store(0, Ordering::Relaxed);
        drop(q);
    }
}

/// See [`Pool::scope`].
pub struct Scope<'s, 'env> {
    pool: &'s Pool,
    job: &'s Job<'s>,
    tasks: &'s Tasks<'env>,
    /// Keeps the scope on the thread that opened it, where worker 0 lives.
    _env: PhantomData<(std::cell::Cell<&'env ()>, *const ())>,
}

impl<'env> Scope<'_, 'env> {
    /// Queues a task; it gets its worker number, numbered as in [`Pool::run`].
    /// The thread that opened the scope is worker 0 and runs tasks only in
    /// [`Scope::help`] and at the end.
    pub fn spawn(&self, task: impl FnOnce(usize) + Send + 'env) {
        let waiting = {
            let mut q = self.tasks.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back(Box::new(task));
            self.tasks.len.store(q.len(), Ordering::Relaxed);
            q.len()
        };
        let helpers = self.pool.threads - 1;
        if helpers > 0 {
            self.pool.shared.want(self.job, 1, waiting.min(helpers));
        }
    }
    /// Tasks that nobody has started yet.
    pub fn waiting(&self) -> usize {
        self.tasks.len.load(Ordering::Relaxed)
    }
    /// Runs the oldest waiting task on this thread; false if there was none.
    pub fn help(&self) -> bool {
        self.tasks.run_one(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once_and_workers_do_not_overlap() {
        let pool = Pool::new(4);
        for tasks in [0, 1, 2, 3, 7, 1000] {
            let hits: Vec<_> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            let busy: Vec<_> = (0..4).map(|_| AtomicBool::new(false)).collect();
            for _ in 0..50 {
                pool.run(tasks, |w, t| {
                    assert!(!busy[w].swap(true, Ordering::SeqCst), "worker {w} used twice");
                    hits[t].fetch_add(1, Ordering::Relaxed);
                    std::hint::black_box((0..t % 50).sum::<usize>());
                    busy[w].store(false, Ordering::SeqCst);
                });
            }
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 50));
        }
    }

    #[test]
    fn tasks_are_handed_out_in_order() {
        let pool = Pool::new(4);
        let last: Vec<_> = (0..4).map(|_| Mutex::new(None)).collect();
        pool.run(5000, |w, t| {
            let prev = last[w].lock().unwrap().replace(t);
            assert!(prev.is_none_or(|p| p < t));
        });
    }

    #[test]
    fn really_runs_in_parallel() {
        // Each task waits until all four are running at once.
        let pool = Pool::new(4);
        for _ in 0..20 {
            let barrier = std::sync::Barrier::new(4);
            pool.run(4, |_, _| {
                barrier.wait();
            });
        }
    }

    #[test]
    fn concurrent_and_nested_runs() {
        let pool = Pool::new(3);
        let sum = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..200 {
                        pool.run(5, |_, t| {
                            pool.run(3, |w, u| {
                                assert!(w < 3);
                                sum.fetch_add(t * u, Ordering::Relaxed);
                            })
                        });
                    }
                });
            }
        });
        assert_eq!(sum.into_inner(), 4 * 200 * 10 * 3);
    }

    #[test]
    fn panics_reach_the_caller_and_the_pool_survives() {
        let pool = Pool::new(4);
        for bad in [0, 1, 50, 99] {
            let ran = AtomicUsize::new(0);
            let r = catch_unwind(AssertUnwindSafe(|| {
                pool.run(100, |_, t| {
                    if t == bad {
                        panic!("task {t}");
                    }
                    ran.fetch_add(1, Ordering::Relaxed);
                })
            }));
            assert_eq!(*r.unwrap_err().downcast::<String>().unwrap(), format!("task {bad}"));
            assert!(ran.into_inner() < 100);
        }
        let n = AtomicUsize::new(0);
        pool.run(100, |_, _| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.into_inner(), 100);
    }

    #[test]
    fn scope_tasks_borrow_and_finish() {
        for threads in [1, 2, 4] {
            let pool = Pool::new(threads);
            let sum = AtomicUsize::new(0);
            for round in 0..200usize {
                let r = pool.scope(|s| {
                    for i in 0..20 {
                        let sum = &sum;
                        s.spawn(move |w| {
                            assert!(w < threads);
                            sum.fetch_add(i, Ordering::Relaxed);
                        });
                        if i % 7 == 0 {
                            s.help();
                        }
                    }
                    round
                });
                assert_eq!(r, round);
            }
            assert_eq!(sum.into_inner(), 200 * 190);
        }
    }

    #[test]
    fn scope_uses_helpers_while_the_opener_is_busy() {
        let pool = Pool::new(2);
        pool.scope(|s| {
            for _ in 0..10 {
                let (tx, rx) = std::sync::mpsc::channel();
                s.spawn(move |w| tx.send(w).unwrap());
                assert_eq!(rx.recv_timeout(Duration::from_secs(20)), Ok(1));
            }
        });
    }

    #[test]
    fn scope_panics_propagate() {
        let pool = Pool::new(2);
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.scope(|s| s.spawn(|_| panic!("in a task")));
        }));
        assert!(r.is_err());
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.scope(|s| {
                s.spawn(|_| {});
                panic!("in the opener")
            })
        }));
        assert!(r.is_err());
        pool.run(10, |_, _| {});
    }

    #[test]
    fn helpers_end_with_the_pool() {
        let pool = Pool::new(4);
        pool.run(100, |_, _| std::thread::sleep(Duration::from_micros(100)));
        let shared = Arc::downgrade(&pool.shared);
        drop(pool);
        let start = Instant::now();
        while shared.strong_count() > 0 {
            assert!(start.elapsed() < Duration::from_secs(20), "helpers still running");
            std::thread::yield_now();
        }
    }

    #[cfg(unix)]
    #[test]
    fn cancel_wakes_a_poller() {
        use rustix::event::{PollFd, PollFlags, poll};
        for before in [false, true] {
            let c = Cancel::new();
            if before {
                c.cancel();
            }
            let t = (!before).then(|| {
                let c = c.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(20));
                    c.cancel();
                })
            });
            let fd = c.fd().unwrap();
            let mut p = [PollFd::new(&fd, PollFlags::IN)];
            let limit = rustix::event::Timespec { tv_sec: 20, tv_nsec: 0 };
            assert_eq!(poll(&mut p, Some(&limit)), Ok(1));
            assert!(c.is_cancelled());
            t.into_iter().for_each(|t| t.join().unwrap());
        }
    }
}
