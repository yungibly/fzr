//! Threads that load documents, and what they are asked to do.
use crate::cache::{Cache, Garbage};
use crate::doc::{Doc, Request};
use crate::load::{Loaded, Loader};
use crate::plain;
use crate::{Kind, Theme};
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
            max_line: 4 << 10,
        }
    }
}

/// Loads documents on its own threads, which start when first needed.
pub struct Previewer(Arc<Shared>);

/// Threads for what is on show. One does all the work unless it hangs, as
/// reads from a dead network mount do; then the next request gets another.
const FRONT: usize = 4;
/// Threads for what might be on show next.
const BACK: usize = 2;

struct Shared {
    state: Mutex<State>,
    front: Condvar,
    back: Condvar,
    loader: Loader,
    notify: Box<dyn Fn() + Send + Sync>,
}

struct State {
    cache: Cache,
    wanted: Option<Request>,
    /// Whether `wanted` still has to be loaded, or checked for changes.
    load: bool,
    /// The lines of `wanted` on show, if the user has scrolled.
    lines: Option<Range<usize>>,
    /// Whether no window has been made for `lines` that needs one.
    scroll: bool,
    /// The window for `lines`, if the first one does not hold them.
    view: Option<Arc<Doc>>,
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

impl Previewer {
    /// `notify` runs on one of the previewer's threads. It should do no more
    /// than wake the caller's event loop.
    pub fn new(opts: PreviewOptions, notify: Box<dyn Fn() + Send + Sync>) -> Self {
        Previewer(Arc::new(Shared {
            state: Mutex::new(State {
                cache: Cache::new(opts.cache_bytes),
                wanted: None,
                load: false,
                lines: None,
                scroll: false,
                view: None,
                count: false,
                neighbours: VecDeque::new(),
                running: Vec::new(),
                ids: 0,
                threads: [0; 2],
                idle: [0; 2],
                closed: false,
            }),
            front: Condvar::new(),
            back: Condvar::new(),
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
        if state.wanted.as_ref() == Some(r)
            && let Some(view) = &state.view
        {
            return Some(view.clone());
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
        if s.wanted.as_ref() != Some(wanted) {
            s.wanted = Some(wanted.clone());
            s.lines = None;
            s.scroll = false;
            s.count = false;
        }
        let mut garbage = None;
        if s.lines.is_none() {
            garbage = s.view.take();
        }
        s.neighbours.clear();
        s.neighbours.extend(neighbours.iter().filter(|n| *n != wanted).cloned());
        s.load = true;
        for job in &s.running {
            let useful = match job.side {
                Side::Front => job.request == *wanted,
                Side::Back if job.request == *wanted => !matches!(job.job, Job::Load),
                Side::Back => {
                    // Already under way, so there is no need to queue it.
                    let queued = s.neighbours.iter().position(|n| *n == job.request);
                    queued.is_some_and(|i| s.neighbours.remove(i).is_some())
                }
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
        drop(garbage);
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
        s.scroll = s.settle(self.0.loader.margin());
        let mut useful = false;
        for job in &s.running {
            if let Job::Scroll(_, target) = &job.job {
                let near = lines.start <= target.end && target.start <= lines.end;
                if near && s.scroll {
                    useful = true;
                } else {
                    job.cancel.cancel();
                }
            }
        }
        if s.scroll && !useful && !s.load {
            self.0.start(state, Side::Front);
        }
    }
}

impl Drop for Previewer {
    /// Does not wait for the threads, which may be stuck in a read.
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.closed = true;
        state.running.iter().for_each(|job| job.cancel.cancel());
        self.0.front.notify_all();
        self.0.back.notify_all();
    }
}

impl State {
    /// Picks the window for `lines`. True if a new one has to be made.
    fn settle(&mut self, margin: usize) -> bool {
        let (Some(wanted), Some(lines)) = (&self.wanted, &self.lines) else { return false };
        let Some(first) = self.cache.get(wanted) else {
            // Loading comes first, and then this is asked again.
            return false;
        };
        if holds(&first, lines, margin) {
            self.view = None;
            return false;
        }
        first.facts.is_some() && !self.view.as_ref().is_some_and(|v| holds(v, lines, margin))
    }

    fn next(&mut self, side: Side) -> Option<(Request, Job)> {
        if side == Side::Front {
            let wanted = self.wanted.clone()?;
            if std::mem::take(&mut self.load) {
                return Some((wanted, Job::Load));
            }
            if std::mem::take(&mut self.scroll) {
                let doc = self.cache.get(&wanted)?;
                return Some((wanted, Job::Scroll(doc, self.lines.clone()?)));
            }
            return None;
        }
        if self.busy() {
            return None;
        }
        if let Some(next) = self.neighbours.pop_front() {
            return Some((next, Job::Load));
        }
        if std::mem::take(&mut self.count) {
            let wanted = self.wanted.clone()?;
            let doc = self.cache.get(&wanted)?;
            return Some((wanted, Job::Count(doc)));
        }
        None
    }

    /// Whether what is on show still needs work, which goes first.
    fn busy(&self) -> bool {
        self.load
            || self.running.iter().any(|j| {
                j.side == Side::Front && matches!(j.job, Job::Load) && !j.cancel.is_cancelled()
            })
    }
}

/// Whether `doc` has all of `lines` that exist, with some to spare.
fn holds(doc: &Doc, lines: &Range<usize>, margin: usize) -> bool {
    (doc.first == 0 || lines.start >= doc.first + margin)
        && (!doc.truncated || lines.end.saturating_add(margin) <= doc.end())
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Gets a thread to look for work, a new one if need be.
    fn start(self: &Arc<Self>, mut state: MutexGuard<'_, State>, side: Side) {
        let (signal, most) = match side {
            Side::Front => (&self.front, FRONT),
            Side::Back => (&self.back, BACK),
        };
        let i = side as usize;
        if state.idle[i] > 0 {
            drop(state);
            signal.notify_one();
            return;
        }
        if state.threads[i] == most {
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
            if state.threads[i] == 0
                && side == Side::Front
                && let Some(wanted) = state.wanted.clone()
            {
                let text = format!("cannot start a thread: {e}");
                let doc = plain::remark(Kind::Error, &text, &self.loader.theme);
                let garbage = state.cache.insert(&wanted, Arc::new(doc), None);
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
        let signal = if side == Side::Front { &self.front } else { &self.back };
        let mut state = self.lock();
        while !state.closed {
            let Some((request, job)) = state.next(side) else {
                state.idle[i] += 1;
                state = signal.wait(state).unwrap_or_else(PoisonError::into_inner);
                state.idle[i] -= 1;
                continue;
            };
            let known = state.cache.ident(&request);
            state.ids += 1;
            let id = state.ids;
            let cancel = Cancel::new();
            let running = Running { id, request: request.clone(), job: job.clone(), side, cancel: cancel.clone() };
            state.running.push(running);
            drop(state);
            let (changed, garbage) = match job {
                Job::Load => self.load(id, &request, known, &cancel),
                Job::Scroll(doc, lines) => self.scroll(id, &request, doc, lines, &cancel),
                Job::Count(doc) => {
                    let counted = doc
                        .facts
                        .as_ref()
                        .is_some_and(|facts| self.loader.count(&request.path, facts, &cancel));
                    let state = self.finish(id);
                    (counted && state.wanted.as_ref() == Some(&request), Garbage::default())
                }
            };
            if changed && !cancel.is_cancelled() {
                (self.notify)();
            }
            drop(garbage);
            state = self.lock();
            // Work for the other side may have been waiting for this.
            if !state.busy() && (state.count || !state.neighbours.is_empty()) && side == Side::Front {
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

    /// Returns whether what is on show has changed, and what to free.
    fn load(
        &self,
        id: u64,
        request: &Request,
        known: Option<crate::source::Ident>,
        cancel: &Cancel,
    ) -> (bool, Garbage) {
        // A file that is still being written may change unseen.
        let known = known.filter(|ident| !ident.is_fresh());
        let loaded = self.loader.load(request, known, cancel);
        let mut state = self.finish(id);
        let s = &mut *state;
        let shown = s.wanted.as_ref() == Some(request);
        let mut garbage = Garbage::default();
        let mut changed = false;
        match loaded {
            Loaded::Cancelled => return (false, garbage),
            Loaded::Same => {}
            Loaded::New(doc, ident) => {
                let old = s.cache.get(request);
                changed = !old.is_some_and(|old| same(&old, &doc));
                if changed || ident.is_some() {
                    garbage = s.cache.insert(request, Arc::new(doc), ident);
                }
                if shown && changed {
                    s.view = None;
                }
            }
        }
        if shown {
            s.scroll = s.settle(self.loader.margin());
            let doc = s.cache.get(request);
            s.count = doc.is_some_and(|d| d.truncated && d.facts.as_ref().is_some_and(|f| f.countable()));
        }
        (shown && changed, garbage)
    }

    fn scroll(
        &self,
        id: u64,
        request: &Request,
        doc: Arc<Doc>,
        lines: Range<usize>,
        cancel: &Cancel,
    ) -> (bool, Garbage) {
        let moved = doc.facts.as_ref().and_then(|facts| self.loader.scroll(request, facts, lines, cancel));
        let mut state = self.finish(id);
        let s = &mut *state;
        if s.wanted.as_ref() != Some(request) {
            return (false, Garbage::default());
        }
        let Some(moved) = moved else {
            // Without having been told to stop: the file is not what it was.
            s.load |= !cancel.is_cancelled();
            return (false, Garbage::default());
        };
        let old = s.view.replace(Arc::new(moved));
        // The user may have scrolled on in the meantime.
        if s.lines.is_some() {
            let target = s.running.iter().any(|j| matches!(j.job, Job::Scroll(..)));
            s.scroll |= !target && s.settle(self.loader.margin()) && false;
        }
        drop(state);
        drop(old);
        (true, Garbage::default())
    }
}

/// Whether two documents look the same.
fn same(a: &Doc, b: &Doc) -> bool {
    a.first == b.first && a.focus == b.focus && a.truncated == b.truncated && a.lines == b.lines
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
