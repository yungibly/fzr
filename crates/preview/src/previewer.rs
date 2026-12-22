//! Threads that load documents, and what they are asked to do.
use crate::cache::{Cache, Garbage};
use crate::doc::{Doc, Kind, Request};
use crate::load::{Loaded, Loader};
use crate::plain;
use crate::source::Ident;
use crate::theme::Theme;
use fzr_core::Cancel;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;

#[derive(Clone, Debug)]
pub struct PreviewOptions {
    pub theme: Theme,
    /// Columns between tab stops.
    pub tabstop: usize,
    /// About how many lines are on show at once. It decides how much is read
    /// ahead; a wrong guess costs a little time and nothing else.
    pub rows: usize,
    /// Memory for documents not on show.
    pub cache_bytes: usize,
    /// Bytes shown of each line. A remark says how much is left out.
    pub max_line: usize,
}

impl Default for PreviewOptions {
    fn default() -> Self {
        PreviewOptions {
            theme: Theme::default(),
            tabstop: 4,
            rows: 64,
            cache_bytes: 32 << 20,
            max_line: 8 << 10,
        }
    }
}

/// Loads documents on its own threads, which start when first needed.
pub struct Previewer(Arc<Shared>);

/// Most threads for what is on show, and for what might be next. One of each
/// can do all the work. A thread stuck in a read, as happens on dead network
/// mounts, must not hold up other files, so requests that find none idle get
/// another.
const THREADS: [usize; 2] = [4, 2];

struct Shared {
    state: Mutex<State>,
    /// One for each `Side`.
    signals: [Condvar; 2],
    loader: Loader,
    notify: Box<dyn Fn() + Send + Sync>,
}

struct State {
    cache: Cache,
    wanted: Option<Request>,
    /// The first window of `wanted`.
    first: Option<Arc<Doc>>,
    /// Whether `wanted` still has to be loaded, or checked for changes.
    load: bool,
    /// The lines of `wanted` on show, if the user has scrolled.
    lines: Option<Range<usize>>,
    /// The window for `lines`, if the first one does not hold them.
    view: Option<Arc<Doc>>,
    /// Whether `view` has to be made anew.
    scroll: bool,
    /// Whether the number of lines in `wanted` should be found out.
    count: bool,
    neighbours: VecDeque<Request>,
    running: Vec<Running>,
    ids: u64,
    threads: [usize; 2],
    idle: [usize; 2],
    closed: bool,
}

struct Running {
    id: u64,
    request: Request,
    job: Job,
    side: Side,
    cancel: Cancel,
}

#[derive(Clone)]
enum Job {
    Load,
    Scroll(Arc<Doc>, Range<usize>),
    Count(Arc<Doc>),
}

#[derive(Clone, Copy, PartialEq)]
enum Side {
    Front = 0,
    Back = 1,
}

/// Whether to call `notify`, and what to free once the lock is released.
type Outcome = (bool, Garbage);

impl Previewer {
    /// `notify` runs on one of the previewer's threads. It should do no more
    /// than wake the caller's event loop. It may still run once while the
    /// previewer is being dropped.
    pub fn new(opts: PreviewOptions, notify: Box<dyn Fn() + Send + Sync>) -> Self {
        Previewer(Arc::new(Shared {
            state: Mutex::new(State {
                cache: Cache::new(opts.cache_bytes),
                wanted: None,
                first: None,
                load: false,
                lines: None,
                view: None,
                scroll: false,
                count: false,
                neighbours: VecDeque::new(),
                running: Vec::new(),
                ids: 0,
                threads: [0; 2],
                idle: [0; 2],
                closed: false,
            }),
            signals: [Condvar::new(), Condvar::new()],
            loader: Loader {
                theme: opts.theme,
                tabstop: opts.tabstop,
                rows: opts.rows.max(1),
                max_line: opts.max_line.max(1),
            },
            notify,
        }))
    }

    /// What is ready now. Never blocks. A cached document is returned even
    /// before it has been checked against the file; should it turn out to be
    /// stale, the new one replaces it and `notify` runs.
    pub fn get(&self, r: &Request) -> Option<Arc<Doc>> {
        let mut state = self.0.lock();
        if state.wanted.as_ref() == Some(r) {
            return state.view.as_ref().or(state.first.as_ref()).cloned();
        }
        state.cache.get(r)
    }

    /// Load `wanted` first, then `neighbours`, nearest first. Replaces the
    /// previous call's unfinished work. `notify` runs when `wanted` becomes
    /// ready; it does not if `get` already returns it and it is still
    /// current. Call this when the selection moves, and again when the file
    /// may have changed, but not on every draw.
    pub fn want(&self, wanted: &Request, neighbours: &[Request]) {
        let mut state = self.0.lock();
        let s = &mut *state;
        let mut old = (None, None);
        if s.wanted.as_ref() != Some(wanted) {
            s.wanted = Some(wanted.clone());
            old = (std::mem::replace(&mut s.first, s.cache.get(wanted)), s.view.take());
            s.lines = None;
            s.scroll = false;
            s.count = false;
        }
        s.neighbours.clear();
        s.neighbours.extend(neighbours.iter().filter(|n| *n != wanted).cloned());
        s.load = true;
        for job in &s.running {
            let useful = match (&job.job, job.side) {
                (Job::Load, Side::Back) => {
                    // Already under way, so there is no need to queue it.
                    let queued = s.neighbours.iter().position(|n| *n == job.request);
                    queued.is_some_and(|i| s.neighbours.remove(i).is_some())
                }
                _ => job.request == *wanted,
            };
            if !useful {
                job.cancel.cancel();
            } else if job.side == Side::Front && matches!(job.job, Job::Load) && !job.cancel.is_cancelled() {
                s.load = false;
            }
        }
        if s.load {
            self.0.start(state, Side::Front);
        } else {
            drop(state);
        }
        drop(old);
    }

    /// Says which lines of `r`, counting from 0, are on show, so that `get`
    /// returns a window that holds them. `notify` runs when the window has
    /// moved; until then `get` returns the old one. Lines past the end stand
    /// for the last ones: `usize::MAX - rows..usize::MAX` jumps to the end,
    /// after which `Doc::total` is known. Cheap enough to call on every draw.
    /// Does nothing unless `r` is what `want` was last called with.
    pub fn scroll(&self, r: &Request, lines: Range<usize>) {
        let mut state = self.0.lock();
        let s = &mut *state;
        if s.wanted.as_ref() != Some(r) || s.lines.as_ref() == Some(&lines) {
            return;
        }
        s.lines = Some(lines.clone());
        let old = s.settle(self.0.loader.margin());
        let mut under_way = false;
        for job in &s.running {
            if let Job::Scroll(_, target) = &job.job {
                // What it makes may do for the new lines too.
                if s.scroll && lines.start <= target.end && target.start <= lines.end {
                    under_way |= !job.cancel.is_cancelled();
                } else {
                    job.cancel.cancel();
                }
            }
        }
        if s.scroll && under_way {
            // It looks at `lines` again when it is done.
            s.scroll = false;
        }
        if s.scroll {
            self.0.start(state, Side::Front);
        } else {
            drop(state);
        }
        drop(old);
    }
}

impl Drop for Previewer {
    /// Does not wait for the threads, which may be stuck in a read.
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.closed = true;
        state.running.iter().for_each(|job| job.cancel.cancel());
        self.0.signals.iter().for_each(Condvar::notify_all);
    }
}

impl State {
    /// Sets `scroll` to whether `lines` need a new window. Returns the
    /// current one if there is no more need of it.
    fn settle(&mut self, margin: usize) -> Option<Arc<Doc>> {
        self.scroll = false;
        let (Some(first), Some(lines)) = (&self.first, &self.lines) else {
            // Once there is a first window, this is asked again.
            return None;
        };
        if first.facts.is_none() || holds(first, lines, margin) {
            return self.view.take();
        }
        let fits = |v: &Arc<Doc>| same_version(v, first) && holds(v, lines, margin);
        self.scroll = !self.view.as_ref().is_some_and(fits);
        None
    }

    fn next(&mut self, side: Side) -> Option<(Request, Job)> {
        if side == Side::Back {
            if self.busy() {
                return None;
            }
            if let Some(next) = self.neighbours.pop_front() {
                return Some((next, Job::Load));
            }
            let count = std::mem::take(&mut self.count);
            return Some((self.wanted.clone()?, Job::Count(self.first.clone().filter(|_| count)?)));
        }
        let wanted = self.wanted.clone()?;
        if std::mem::take(&mut self.load) {
            return Some((wanted, Job::Load));
        }
        if std::mem::take(&mut self.scroll) {
            return Some((wanted, Job::Scroll(self.first.clone()?, self.lines.clone()?)));
        }
        None
    }

    /// Whether the first window of what is on show is still to come. Nothing
    /// else is started until then.
    fn busy(&self) -> bool {
        let loading = |j: &Running| {
            j.side == Side::Front && matches!(j.job, Job::Load) && !j.cancel.is_cancelled()
        };
        self.load || self.running.iter().any(loading)
    }

    /// Takes over a document for `request`. Returns whether it is on show and
    /// differs from the one it replaces.
    fn accept(&mut self, request: &Request, doc: Doc, ident: Option<Ident>) -> Outcome {
        let shown = self.wanted.as_ref() == Some(request);
        let old = if shown { self.first.clone() } else { None };
        let changed = !old.is_some_and(|old| same(&old, &doc));
        let doc = Arc::new(doc);
        if shown {
            self.first = Some(doc.clone());
        }
        (shown && changed, self.cache.insert(request, doc, ident))
    }
}

/// Whether `doc` has all of `lines` that exist, with some to spare.
fn holds(doc: &Doc, lines: &Range<usize>, margin: usize) -> bool {
    (doc.first == 0 || lines.start >= doc.first + margin)
        && (!doc.truncated || lines.end.saturating_add(margin) <= doc.end())
}

/// Whether two documents are windows of the same version of a file.
fn same_version(a: &Doc, b: &Doc) -> bool {
    matches!((&a.facts, &b.facts), (Some(a), Some(b)) if Arc::ptr_eq(a, b))
}

/// Whether two documents look the same.
fn same(a: &Doc, b: &Doc) -> bool {
    a.first == b.first
        && a.focus == b.focus
        && a.truncated == b.truncated
        && a.kind == b.kind
        && a.lines == b.lines
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Gets a thread to look for work, a new one if need be.
    fn start(self: &Arc<Self>, mut state: MutexGuard<'_, State>, side: Side) {
        let i = side as usize;
        if state.idle[i] > 0 {
            drop(state);
            self.signals[i].notify_one();
            return;
        }
        if state.threads[i] == THREADS[i] {
            // One of them will look when it is done.
            return;
        }
        state.threads[i] += 1;
        drop(state);
        let shared = self.clone();
        let name = if side == Side::Front { "preview" } else { "preview-ahead" };
        let spawned = thread::Builder::new().name(name.into()).spawn(move || shared.work(side));
        if let Err(e) = spawned {
            let mut state = self.lock();
            state.threads[i] -= 1;
            // Other threads will get to it, if there are any.
            let wanted = state.wanted.clone().filter(|_| side == Side::Front && state.threads[i] == 0);
            if let Some(wanted) = wanted {
                let text = format!("cannot start a thread: {e}");
                let doc = plain::remark(Kind::Error, &text, &self.loader.theme);
                let (_, garbage) = state.accept(&wanted, doc, None);
                drop(state);
                drop(garbage);
                (self.notify)();
            }
        }
    }

    fn work(self: Arc<Self>, side: Side) {
        if side == Side::Back {
            lower_priority();
        }
        let i = side as usize;
        let mut state = self.lock();
        while !state.closed {
            let Some((request, job)) = state.next(side) else {
                state.idle[i] += 1;
                state = self.signals[i].wait(state).unwrap_or_else(PoisonError::into_inner);
                state.idle[i] -= 1;
                continue;
            };
            let known = state.cache.ident(&request);
            state.ids += 1;
            let id = state.ids;
            let cancel = Cancel::new();
            let running =
                Running { id, request: request.clone(), job: job.clone(), side, cancel: cancel.clone() };
            state.running.push(running);
            drop(state);

            let (changed, garbage) = match job {
                Job::Load => self.load(id, &request, known, &cancel),
                Job::Scroll(doc, lines) => self.scroll(id, &request, &doc, lines, &cancel),
                Job::Count(doc) => {
                    let count = |facts| self.loader.count(&request.path, facts, &cancel);
                    let counted = doc.facts.as_deref().is_some_and(count);
                    let state = self.finish(id);
                    (counted && state.wanted.as_ref() == Some(&request), Garbage::default())
                }
            };
            if changed {
                (self.notify)();
            }
            drop(garbage);

            state = self.lock();
            // The other side holds back while this one is busy.
            let waiting = state.count || !state.neighbours.is_empty();
            if side == Side::Front && waiting && !state.busy() && !state.closed {
                self.start(state, Side::Back);
                state = self.lock();
            }
        }
        state.threads[i] -= 1;
    }

    fn finish(&self, id: u64) -> MutexGuard<'_, State> {
        let mut state = self.lock();
        state.running.retain(|j| j.id != id);
        state
    }

    fn load(&self, id: u64, request: &Request, known: Option<Ident>, cancel: &Cancel) -> Outcome {
        // A file that is still being written may change unseen.
        let loaded = self.loader.load(request, known.filter(|ident| !ident.is_fresh()), cancel);
        let mut state = self.finish(id);
        let s = &mut *state;
        let mut outcome = (false, Garbage::default());
        match loaded {
            Loaded::Cancelled => return outcome,
            Loaded::Same => {}
            // Something newer has come in while this one was held up.
            Loaded::New(..) if cancel.is_cancelled() && s.cache.ident(request) != known => return outcome,
            Loaded::New(doc, ident) => outcome = s.accept(request, doc, ident),
        }
        if s.wanted.as_ref() == Some(request) {
            if s.first.is_none() {
                s.first = s.cache.get(request);
                outcome.0 = s.first.is_some();
            }
            let old = s.settle(self.loader.margin());
            outcome.1.add(old);
            s.count = s.first.as_ref().is_some_and(|d| d.facts.as_ref().is_some_and(|f| f.countable()));
        }
        outcome
    }

    fn scroll(
        &self,
        id: u64,
        request: &Request,
        doc: &Doc,
        lines: Range<usize>,
        cancel: &Cancel,
    ) -> Outcome {
        let Some(facts) = &doc.facts else { return (false, Garbage::default()) };
        let moved = self.loader.scroll(request, facts, lines.clone(), cancel);
        let mut state = self.finish(id);
        let s = &mut *state;
        let mut outcome = (false, Garbage::default());
        if s.wanted.as_ref() != Some(request) {
            return outcome;
        }
        if let Some((doc, ident)) = moved.first {
            outcome = s.accept(request, doc, ident);
        }
        // Another thread may have found the file changed in the meantime.
        let current = |view: &Doc| s.first.as_ref().is_some_and(|first| same_version(view, first));
        let stale = moved.view.as_ref().is_some_and(|view| !current(view));
        if let Some(view) = moved.view.filter(|_| !stale && !cancel.is_cancelled()) {
            outcome.0 = true;
            outcome.1.add(s.view.replace(Arc::new(view)));
        }
        // Not for the same lines again: no window may be able to hold them.
        if stale || s.lines.as_ref() != Some(&lines) {
            let old = s.settle(self.loader.margin());
            outcome.1.add(old);
        }
        outcome
    }
}

/// Keeps work done ahead of time out of the way of everything else.
fn lower_priority() {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // On Linux this affects only the calling thread. Failure is harmless.
        let _ = rustix::process::setpriority_process(None, 10);
    }
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: the call only changes the calling thread's scheduling class
        // and takes no pointers.
        unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0) };
    }
}
