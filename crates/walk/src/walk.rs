//! The walk: a queue of directories, and workers that read them or find that
//! they have not changed.
//!
//! What is listed follows fzf's reader (see NOTICE); which links are entered
//! follows what its fastwalk package does.
use crate::hash::mix;
use crate::ignore::{RuleSet, Verdict};
use crate::index::Tracked;
use crate::roots::{Repos, Root, Scope};
use crate::seed::{ASKED_GIT, CHUNK_TEXT, EXCLUDED, HAS_ANY, HAS_GIT, HAS_GITIGNORE, HAS_IGNORE};
use crate::seed::{Names, Publisher, Seed, SeedDir, Text};
use crate::sys::{self, Dir, Entries, Id, Kind, Stamp};
use crate::{Filter, WalkOptions, WalkStats, git};
use fzr_core::{Cancel, Chunk};
use rustix::io::Errno;
use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, OsStr};
use std::ops::Range;
use std::os::fd::{AsFd, BorrowedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Items wait at most this long for their chunk to fill up.
const FLUSH: Duration = Duration::from_millis(8);
/// Directories handled per turn at the queue.
const BATCH: usize = 16;
/// Known directories per task.
const RANGE: u32 = 64;
/// The queue goes breadth first up to this length, then depth first, which
/// keeps it from growing much further.
const LONG_QUEUE: usize = 1 << 16;
/// Directories the calling thread handles before it asks for help.
const ALONE: usize = 32;

pub struct Input<'a> {
    pub opts: &'a WalkOptions,
    pub filter: &'a Filter,
    pub repos: &'a Repos<'a>,
    pub roots: &'a [Root],
    pub seed: &'a Seed,
    pub publish: &'a Publisher<'a>,
    pub cancel: &'a Cancel,
    /// Set if the walk is to be recorded for saving: directories that changed
    /// after this time may change again without a trace.
    pub racy_from: Option<i64>,
}

pub struct Walk<'a> {
    input: Input<'a>,
    queue: Queue,
    /// Directories have numbers: those of the seed, then new ones.
    next_node: AtomicU32,
    /// `Seed::indexes` as a map.
    indexes: HashMap<u64, u64>,
}

/// What a worker did, for the list to be saved.
#[derive(Default)]
pub struct Record {
    pub read: Vec<ReadDir>,
    /// Items and subdirectories of `read`, back to back.
    pub runs: Vec<Run>,
    pub children: Vec<u32>,
    /// Seed directories that had not changed.
    pub reused: Vec<Range<u32>>,
    pub chunks: Vec<Arc<Chunk>>,
}

/// A directory that was read.
pub struct ReadDir {
    pub node: u32,
    /// None for directories of the seed.
    pub path: Option<Box<[u8]>>,
    /// See [`SeedDir`].
    pub key: u64,
    pub tracked: u64,
    pub flags: u32,
    /// Items found besides the seed's that are still alive.
    pub runs: Range<u32>,
    pub children: Range<u32>,
}

/// Consecutive items of a chunk.
pub struct Run {
    pub chunk: u32,
    pub first: u32,
    pub len: u32,
}

enum Task {
    New {
        scope: Arc<Scope>,
        path: Box<[u8]>,
        node: u32,
    },
    /// Directories of the seed.
    Known {
        scope: Arc<Scope>,
        dirs: Range<u32>,
    },
}

#[derive(Default)]
struct Queue {
    state: Mutex<QueueState>,
    ready: Condvar,
    idle: AtomicUsize,
}

#[derive(Default)]
struct QueueState {
    tasks: VecDeque<Task>,
    /// Workers that hold tasks, and may add more.
    busy: usize,
    over: bool,
}

enum Turn {
    Work,
    /// Nothing came in time.
    Wait,
    Over,
}

impl Queue {
    fn put(&self, new: &mut Vec<Task>) {
        let mut s = self.state.lock().unwrap();
        let n = new.len();
        s.tasks.extend(new.drain(..));
        drop(s);
        self.wake(n);
    }

    fn wake(&self, tasks: usize) {
        for _ in 0..tasks.min(self.idle.load(Ordering::Relaxed)) {
            self.ready.notify_one();
        }
    }

    /// Hands in the tasks found while working on the last batch, if `held`
    /// says there was one, and takes the next batch.
    fn turn(
        &self,
        new: &mut Vec<Task>,
        held: &mut bool,
        batch: &mut Vec<Task>,
        workers: usize,
        wait: Duration,
    ) -> Turn {
        let mut s = self.state.lock().unwrap();
        s.tasks.extend(new.drain(..));
        s.busy -= std::mem::take(held) as usize;
        let mut waited = false;
        loop {
            if s.over {
                return Turn::Over;
            }
            let len = s.tasks.len();
            if len > 0 {
                let n = (len / (2 * workers)).clamp(1, BATCH);
                if len > LONG_QUEUE {
                    batch.extend(s.tasks.drain(len - n..));
                } else {
                    batch.extend(s.tasks.drain(..n));
                }
                s.busy += 1;
                *held = true;
                drop(s);
                self.wake(len - n);
                return Turn::Work;
            }
            if s.busy == 0 {
                s.over = true;
                self.ready.notify_all();
                return Turn::Over;
            }
            if waited {
                return Turn::Wait;
            }
            self.idle.fetch_add(1, Ordering::Relaxed);
            s = self.ready.wait_timeout(s, wait).unwrap().0;
            self.idle.fetch_sub(1, Ordering::Relaxed);
            waited = true;
        }
    }

    fn stop(&self) {
        self.state.lock().unwrap().over = true;
        self.ready.notify_all();
    }
}

impl<'a> Walk<'a> {
    pub fn new(input: Input<'a>) -> Walk<'a> {
        let mut tasks = VecDeque::new();
        let known = input.seed.dirs.len();
        for (i, root) in input.roots.iter().enumerate() {
            let (scope, node) = (root.scope.clone(), i as u32);
            tasks.push_back(if known > 0 {
                Task::Known { scope, dirs: node..node + 1 }
            } else {
                Task::New { scope, path: root.print.clone().into(), node }
            });
        }
        Walk {
            queue: Queue {
                state: Mutex::new(QueueState { tasks, ..Default::default() }),
                ..Default::default()
            },
            next_node: AtomicU32::new(known.max(input.roots.len()) as u32),
            indexes: input.seed.indexes.iter().map(|&[name, stamp]| (name, stamp)).collect(),
            input,
        }
    }

    /// Returns the statistics, how many directories a list saved now would
    /// have in a better state than the seed, and the workers' records.
    pub fn run(&self) -> (WalkStats, usize, Vec<Record>) {
        let pool = self.input.publish.pool;
        let workers: Vec<_> = (0..pool.threads()).map(|_| Mutex::new(Worker::new(self))).collect();
        if !workers[0].lock().unwrap().run(ALONE) {
            pool.run(workers.len(), |_, i| {
                workers[i].lock().unwrap().run(usize::MAX);
            });
        }
        let mut stats = WalkStats::default();
        let (mut stale, mut records) = (0, Vec::new());
        for w in workers {
            let w = w.into_inner().unwrap();
            stats.added += w.stats.added;
            stats.removed += w.stats.removed;
            stats.dirs_read += w.stats.dirs_read;
            stats.dirs_reused += w.stats.dirs_reused;
            stale += w.stale;
            records.push(w.record);
        }
        (stats, stale, records)
    }

    fn index_is_unchanged(&self, repo: &git::Repo) -> bool {
        self.indexes.get(&repo.name()) == Some(&repo.index_stamp.hash())
    }
}

struct Worker<'a> {
    walk: &'a Walk<'a>,
    stats: WalkStats,
    stale: usize,
    record: Record,
    /// Tasks found.
    out: Vec<Task>,
    text: Text,
    /// First item of the current directory in `text`.
    run_start: usize,
    flushed: Instant,

    // Scratch space.
    path: Vec<u8>,
    abs: Vec<u8>,
    folded: Vec<u8>,
    names: Names,
    /// Items of the known directory being read, and which entries of `names`
    /// turned up again: items first, then subdirectories.
    old: Vec<(&'a Chunk, u32)>,
    seen: Vec<bool>,
    /// Devices, and whether directory times can be relied on there.
    devices: Vec<(u64, bool)>,
}

/// The directory being read.
struct Here<'t> {
    root: &'t Root,
    scope: &'t Arc<Scope>,
    /// As printed, with its slash.
    path: &'t [u8],
    known: Option<&'t SeedDir>,
    /// Made when first needed: the scope of ignored subdirectories.
    excluded: Option<Arc<Scope>>,
    /// Entries of git's index below the directory, when first needed.
    tracked: Option<Range<usize>>,
    asked_git: bool,
    has_links: bool,
    /// The directory, those above it up to the root, and `Root::outer`.
    chain: Option<Vec<Id>>,
    changed: bool,
}

/// The directory `rel` below `root` as arguments for system calls. `rel` ends
/// in a slash or is empty.
fn locate<'r>(root: &'r Root, rel: &[u8], buf: &'r mut Vec<u8>) -> (BorrowedFd<'r>, &'r CStr) {
    let (base, prefix) = root.base();
    buf.clear();
    buf.extend_from_slice(prefix);
    buf.extend_from_slice(rel);
    match &buf[..] {
        [] => buf.push(b'.'),
        b"/" => {}
        _ => buf.truncate(buf.len() - 1),
    }
    buf.push(0);
    (base, CStr::from_bytes_until_nul(buf).unwrap_or(c""))
}

impl<'a> Worker<'a> {
    fn new(walk: &'a Walk<'a>) -> Worker<'a> {
        Worker {
            walk,
            stats: WalkStats::default(),
            stale: 0,
            record: Record::default(),
            out: Vec::new(),
            text: Text::new(),
            run_start: 0,
            flushed: Instant::now(),
            path: Vec::new(),
            abs: Vec::new(),
            folded: Vec::new(),
            names: Names::default(),
            old: Vec::new(),
            seen: Vec::new(),
            devices: Vec::new(),
        }
    }

    /// Works until nothing is left, or for about `limit` directories. Returns
    /// whether nothing is left.
    fn run(&mut self, limit: usize) -> bool {
        let queue = &self.walk.queue;
        let workers = self.walk.input.publish.pool.threads();
        let mut buf = Entries::new();
        let (mut batch, mut held) = (Vec::new(), false);
        loop {
            match queue.turn(&mut self.out, &mut held, &mut batch, workers, FLUSH) {
                Turn::Over => break,
                Turn::Work => {}
                Turn::Wait => {
                    self.flush();
                    if self.walk.input.cancel.is_cancelled() {
                        queue.stop();
                    }
                    continue;
                }
            }
            for task in batch.drain(..) {
                self.step(&mut buf, task);
                if self.out.len() >= BATCH || queue.idle.load(Ordering::Relaxed) > 0 && !self.out.is_empty() {
                    queue.put(&mut self.out);
                }
            }
            if self.walk.input.cancel.is_cancelled() {
                queue.stop();
            }
            if self.stats.dirs_read + self.stats.dirs_reused >= limit {
                let mut s = queue.state.lock().unwrap();
                s.tasks.extend(self.out.drain(..));
                s.busy -= 1;
                if !s.tasks.is_empty() {
                    return false;
                }
                break;
            }
        }
        self.flush();
        true
    }

    fn step(&mut self, buf: &mut Entries, task: Task) {
        let walk = self.walk;
        let cancelled = || walk.input.cancel.is_cancelled();
        match task {
            Task::New { scope, path, node } => {
                if !cancelled() {
                    self.read(buf, &scope, &path, None, node);
                    if let Some(r) = self.record.read.last_mut().filter(|r| r.node == node) {
                        r.path = Some(path);
                    }
                }
            }
            Task::Known { scope, dirs } => {
                let seed = walk.input.seed;
                for n in dirs {
                    if cancelled() {
                        break;
                    }
                    let dir = &seed.dirs[n as usize];
                    let mut inner = None;
                    if self.is_unchanged(&scope, dir, &mut inner) {
                        self.stats.dirs_reused += 1;
                        if walk.input.racy_from.is_some() {
                            match self.record.reused.last_mut() {
                                Some(r) if r.end == n => r.end += 1,
                                _ => self.record.reused.push(n..n + 1),
                            }
                        }
                        self.push_children(inner.as_ref().unwrap_or(&scope), dir);
                    } else {
                        self.read(buf, &scope, seed.path(dir), Some(dir), n);
                    }
                }
            }
        }
    }

    /// Queues the subdirectories of an unchanged directory, whose entries have
    /// this scope.
    fn push_children(&mut self, scope: &Arc<Scope>, dir: &SeedDir) {
        let mut rest = dir.child_range();
        if scope.rules.repo.is_none() || scope.rules.excluded {
            return self.push_known(scope, rest);
        }
        let dirs = &self.walk.input.seed.dirs;
        let is_excluded = |n: u32| dirs[n as usize].flags & EXCLUDED != 0;
        let mut excluded = None;
        while !rest.is_empty() {
            let out = is_excluded(rest.start);
            let end = rest.clone().find(|&n| is_excluded(n) != out).unwrap_or(rest.end);
            let scope = if out { excluded.get_or_insert_with(|| scope.excluded()) } else { scope };
            self.push_known(scope, rest.start..end);
            rest.start = end;
        }
    }

    fn push_known(&mut self, scope: &Arc<Scope>, mut dirs: Range<u32>) {
        if let Some(Task::Known { scope: s, dirs: last }) = self.out.last_mut()
            && last.end == dirs.start
            && Arc::ptr_eq(s, scope)
        {
            let n = (RANGE - last.len() as u32).min(dirs.len() as u32);
            last.end += n;
            dirs.start += n;
        }
        while !dirs.is_empty() {
            let end = dirs.end.min(dirs.start + RANGE);
            self.out.push(Task::Known { scope: scope.clone(), dirs: dirs.start..end });
            dirs.start = end;
        }
    }

    /// Whether reading a directory again would list the same. If ignore files
    /// or a repository begin in it, `inner` receives its entries' scope.
    fn is_unchanged(&mut self, scope: &Arc<Scope>, dir: &SeedDir, inner: &mut Option<Arc<Scope>>) -> bool {
        let input = &self.walk.input;
        if dir.key == 0 || !input.seed.is_whole(dir) {
            return false;
        }
        let root = &input.roots[scope.root];
        let rel = &input.seed.path(dir)[root.print.len()..];
        let (base, path) = locate(root, rel, &mut self.path);
        let Ok(st) = sys::stat_at(base, path, input.opts.follow) else { return false };
        if dir.flags & HAS_ANY != 0 {
            let (base, prefix) = root.base();
            *inner = self.enter(scope, root, rel, dir.flags, base, &[prefix, rel].concat());
        }
        let scope = inner.as_ref().unwrap_or(scope);
        if key(&Stamp::new(&st), scope) != dir.key {
            return false;
        }
        if dir.flags & ASKED_GIT == 0 {
            return true;
        }
        let Some(repo) = &scope.rules.repo else { return false };
        if self.walk.index_is_unchanged(repo) {
            return true;
        }
        let Some(index) = repo.index(self.walk.input.publish.pool) else { return false };
        self.abs.clear();
        self.abs.extend_from_slice(&root.real);
        self.abs.extend_from_slice(rel);
        let below = &self.abs[repo.top..];
        index.listing_id(index.under(below), below) == dir.tracked
    }

    /// The scope of a directory's entries if it differs from the directory's
    /// own. `rel` is its path from the root; `has` tells which names it has.
    /// Its files are opened as `prefix` + name from `base`.
    fn enter(
        &mut self,
        scope: &Arc<Scope>,
        root: &Root,
        rel: &[u8],
        has: u32,
        base: BorrowedFd,
        prefix: &[u8],
    ) -> Option<Arc<Scope>> {
        let mut rules = None;
        self.abs.clear();
        self.abs.extend_from_slice(&root.real);
        self.abs.extend_from_slice(rel);
        if has & HAS_GIT != 0
            && let Some(repo) = self.walk.input.repos.at(&self.abs)
        {
            let r = rules.get_or_insert_with(|| scope.rules.clone());
            (r.git, r.repo, r.excluded) = (Vec::new(), Some(repo), false);
        }
        let len = self.abs.len();
        let read = |name: &str, fold: Option<bool>| {
            let path = [prefix, name.as_bytes()].concat();
            let path = Path::new(OsStr::from_bytes(&path));
            let text = sys::read_file(base, path, fold.is_none(), git::MAX_RULES)?;
            let set = RuleSet::parse(&text, len, fold.unwrap_or(false));
            (!set.is_empty()).then(|| Arc::new(set))
        };
        let current = rules.as_ref().unwrap_or(&scope.rules);
        if has & HAS_GITIGNORE != 0
            && !current.excluded
            && let Some(repo) = &current.repo
            && let Some(set) = read(".gitignore", Some(repo.fold))
        {
            rules.get_or_insert_with(|| scope.rules.clone()).git.push(set);
        }
        if has & HAS_IGNORE != 0
            && let Some(set) = read(".ignore", None)
        {
            rules.get_or_insert_with(|| scope.rules.clone()).dot.push(set);
        }
        rules.map(|r| Scope::new(scope.root, r))
    }

    fn read(
        &mut self,
        buf: &mut Entries,
        scope: &Arc<Scope>,
        path: &[u8],
        known: Option<&SeedDir>,
        node: u32,
    ) {
        let walk = self.walk;
        let root = &walk.input.roots[scope.root];
        let rel = &path[root.print.len()..];
        self.stats.dirs_read += 1;
        if !self.text.items.is_empty() && self.flushed.elapsed() >= FLUSH {
            self.flush();
        }
        self.run_start = self.text.items.len();
        let first_run = self.record.runs.len() as u32;
        let first_child = self.record.children.len() as u32;
        if let Some(dir) = known {
            self.recall(dir, path);
        }
        let inner;
        let mut here = Here {
            root,
            scope,
            path,
            known,
            excluded: None,
            tracked: None,
            asked_git: false,
            has_links: false,
            chain: None,
            changed: known.is_none(),
        };
        if walk.input.opts.dirs && !path.is_empty() {
            self.item(&mut here, b"");
        }
        let flags = if scope.rules.excluded { EXCLUDED } else { 0 };
        let mut done = ReadDir { node, path: None, key: 0, tracked: 0, flags, runs: 0..0, children: 0..0 };
        let (base, at) = locate(root, rel, &mut self.path);
        let opened = match at.to_bytes() {
            b"." => Dir::duplicate(base),
            _ => Dir::open(base, at, walk.input.opts.follow),
        };
        if let Ok(mut dir) = opened {
            // Taken before reading: later changes then show.
            let racy_from = walk.input.racy_from;
            let stamp = racy_from.and_then(|t| Some((sys::fd_stamp(dir.as_fd()).ok()?, t)));
            let ignoring = walk.input.opts.ignore_files;
            buf.clear();
            let mut more = fill(buf, &mut dir);
            if ignoring {
                let has = if more == Ok(true) { HAS_ANY } else { special_names(buf) };
                done.flags |= has;
                if has != 0 {
                    inner = self.enter(scope, root, rel, has, dir.as_fd(), b"");
                    here.scope = inner.as_ref().unwrap_or(scope);
                }
                self.abs.clear();
                self.abs.extend_from_slice(&root.real);
                self.abs.extend_from_slice(rel);
            }
            loop {
                for (name, kind) in buf.iter() {
                    self.entry(&mut here, &dir, name, kind);
                }
                if more != Ok(true) || walk.input.cancel.is_cancelled() {
                    break;
                }
                if self.out.len() >= BATCH {
                    walk.queue.put(&mut self.out);
                }
                buf.clear();
                more = fill(buf, &mut dir);
            }
            if let Some((stamp, racy_from)) = stamp
                && more == Ok(false)
                && !here.has_links
                && !stamp.is_racy(racy_from)
                && self.is_reliable(stamp.dev, dir.as_fd())
            {
                done.key = key(&stamp, here.scope);
            }
            if here.asked_git {
                done.flags |= ASKED_GIT;
                match self.tracked_here(&mut here) {
                    Some((index, below, range)) => done.tracked = index.listing_id(range, below),
                    None => done.key = 0,
                }
            }
        }
        if walk.input.cancel.is_cancelled() {
            // What was not seen may well be there.
            return;
        }
        if let Some(dir) = known {
            self.forget_missing(&mut here, dir);
        }
        self.stale += (here.changed || done.key != 0) as usize;
        if walk.input.racy_from.is_some() {
            self.end_run();
            done.runs = first_run..self.record.runs.len() as u32;
            done.children = first_child..self.record.children.len() as u32;
            self.record.read.push(done);
        }
    }

    fn entry(&mut self, here: &mut Here, dir: &Dir, name: &CStr, mut kind: Kind) {
        let opts = self.walk.input.opts;
        let bytes = name.to_bytes();
        if kind == Kind::Unknown {
            let Ok(st) = sys::stat_at(dir.as_fd(), name, false) else { return };
            kind = Kind::of(&st);
        }
        let mut is_dir = kind == Kind::Dir;
        let mut is_loop = false;
        if kind == Kind::Link {
            here.has_links = true;
            if let Ok(st) = sys::stat_at(dir.as_fd(), name, true)
                && Kind::of(&st) == Kind::Dir
            {
                let id = Stamp::new(&st).id();
                if !opts.follow || here.root.above.contains(&id) {
                    return;
                }
                is_dir = true;
                is_loop = self.chain(here).contains(&id);
            }
        }
        if opts.ignore_files && bytes == b".git" {
            return;
        }
        if is_dir && !self.walk.input.filter.keeps(here.path, bytes) || !is_dir && !opts.files {
            return;
        }
        let mut excluded = false;
        let rules = &here.scope.rules;
        if !rules.is_empty() {
            let len = self.abs.len();
            self.abs.extend_from_slice(bytes);
            let verdict = rules.check(&self.abs, bytes.len(), is_dir, &mut self.folded);
            let shown = match verdict {
                Verdict::Show => true,
                Verdict::Hide => false,
                Verdict::GitIgnored => match self.ask_git(here, len) {
                    Tracked::No => false,
                    // A followed link: git knows nothing about what is in it.
                    Tracked::File if is_dir => {
                        excluded = true;
                        kind == Kind::Link
                    }
                    Tracked::Dir => {
                        excluded = true;
                        is_dir
                    }
                    Tracked::File | Tracked::Repo => true,
                },
            };
            self.abs.truncate(len);
            if !shown {
                return;
            }
        }
        if !is_dir {
            self.item(here, bytes);
        } else if !is_loop {
            self.child(here, bytes, excluded);
        } else if opts.dirs {
            self.item(here, &[bytes, b"/"].concat());
        }
    }

    /// Looks up `self.abs`, an entry of a directory whose own path has length
    /// `len`.
    fn ask_git(&mut self, here: &mut Here, len: usize) -> Tracked {
        here.asked_git = true;
        let Some(repo) = &here.scope.rules.repo else { return Tracked::No };
        let Some(index) = repo.index(self.walk.input.publish.pool) else { return Tracked::No };
        let range = here.tracked.get_or_insert_with(|| index.under(&self.abs[repo.top..len]));
        index.find(range.clone(), &self.abs[repo.top..])
    }

    /// The index, the directory's path in it, and its entries there.
    fn tracked_here<'h>(
        &'h self,
        here: &'h mut Here,
    ) -> Option<(&'h crate::index::Index, &'h [u8], Range<usize>)> {
        let repo = here.scope.rules.repo.as_ref()?;
        let index = repo.index(self.walk.input.publish.pool)?;
        let below = &self.abs[repo.top..];
        let range = here.tracked.get_or_insert_with(|| index.under(below));
        Some((index, below, range.clone()))
    }

    fn chain<'h>(&mut self, here: &'h mut Here) -> &'h [Id] {
        here.chain.get_or_insert_with(|| {
            let mut ids = here.root.outer.clone();
            let rel = &here.path[here.root.print.len()..];
            for (end, _) in rel.iter().enumerate().filter(|(_, b)| **b == b'/') {
                let (base, path) = locate(here.root, &rel[..end + 1], &mut self.path);
                let id = match sys::stat_at(base, path, true) {
                    Err(Errno::NAMETOOLONG) => {
                        Dir::open(base, path, true).and_then(|d| sys::fd_stamp(d.as_fd()))
                    }
                    st => st.map(|st| Stamp::new(&st)),
                };
                ids.extend(id.map(|s| s.id()));
            }
            ids
        })
    }

    fn is_reliable(&mut self, dev: u64, fd: BorrowedFd) -> bool {
        if let Some(d) = self.devices.iter().find(|d| d.0 == dev) {
            return d.1;
        }
        let reliable = sys::has_reliable_times(fd);
        self.devices.push((dev, reliable));
        reliable
    }

    /// Lists `name` in the current directory, unless the seed did.
    fn item(&mut self, here: &mut Here, name: &[u8]) {
        if here.known.is_some() {
            let old = &self.old;
            let is =
                |i: usize| old.get(i).is_some_and(|&(c, at)| &c.text(at as usize)[here.path.len()..] == name);
            if let Some(i) = self.names.find(name, is) {
                self.seen[i] = true;
                return;
            }
            here.changed = true;
        }
        self.text.push(here.path, name);
        if self.text.text.len() >= CHUNK_TEXT {
            self.flush();
        }
    }

    /// Queues the subdirectory `name`.
    fn child(&mut self, here: &mut Here, name: &[u8], excluded: bool) {
        let scope = if excluded && !here.scope.rules.excluded {
            here.excluded.get_or_insert_with(|| here.scope.excluded())
        } else {
            here.scope
        };
        let node = if let Some(dir) = here.known
            && let Some(i) = self.names.find(name, |i| {
                let Some(n) = i.checked_sub(self.old.len()) else { return false };
                let seed = self.walk.input.seed;
                child_name(seed, dir, n as u32) == name
            }) {
            self.seen[i] = true;
            let node = dir.first_child + (i - self.old.len()) as u32;
            self.push_known(&scope.clone(), node..node + 1);
            node
        } else {
            here.changed = true;
            let node = self.walk.next_node.fetch_add(1, Ordering::Relaxed);
            let mut path = Vec::with_capacity(here.path.len() + name.len() + 1);
            path.extend_from_slice(here.path);
            path.extend_from_slice(name);
            path.push(b'/');
            self.out.push(Task::New { scope: scope.clone(), path: path.into(), node });
            node
        };
        if self.walk.input.racy_from.is_some() {
            self.record.children.push(node);
        }
    }

    /// Prepares `names` and `seen` for reading a known directory again.
    fn recall(&mut self, dir: &SeedDir, path: &[u8]) {
        let seed = self.walk.input.seed;
        self.old.clear();
        for i in dir.item_range() {
            if let Some((chunk, at)) = seed.locate(i) {
                self.old.push((chunk, at as u32));
            }
        }
        let n = self.old.len() + dir.children as usize;
        self.names.reset(n);
        for (i, &(chunk, at)) in self.old.iter().enumerate() {
            self.names.insert(&chunk.text(at as usize)[path.len()..], i);
        }
        for n in 0..dir.children {
            self.names.insert(child_name(seed, dir, n), self.old.len() + n as usize);
        }
        self.seen.clear();
        self.seen.resize(n, false);
    }

    /// Kills what the seed had in this directory and is no longer there.
    fn forget_missing(&mut self, here: &mut Here, dir: &SeedDir) {
        let before = self.stats.removed;
        for (i, &(chunk, at)) in self.old.iter().enumerate() {
            if !self.seen[i] {
                chunk.kill(at as usize);
                self.stats.removed += 1;
            }
        }
        let seed = self.walk.input.seed;
        let mut gone: Vec<u32> = (0..dir.children)
            .filter(|&n| !self.seen[self.old.len() + n as usize])
            .map(|n| dir.first_child + n)
            .collect();
        here.changed |= !gone.is_empty();
        while let Some(n) = gone.pop() {
            let d = &seed.dirs[n as usize];
            for (chunk, at) in d.item_range().filter_map(|i| seed.locate(i)) {
                chunk.kill(at);
                self.stats.removed += 1;
            }
            gone.extend(d.child_range());
        }
        if self.stats.removed > before {
            here.changed = true;
            (self.walk.input.publish.progress)();
        }
    }

    fn end_run(&mut self) {
        let (first, end) = (self.run_start, self.text.items.len());
        if end > first && self.walk.input.racy_from.is_some() {
            let chunk = self.record.chunks.len() as u32;
            self.record.runs.push(Run { chunk, first: first as u32, len: (end - first) as u32 });
        }
        self.run_start = end;
    }

    fn flush(&mut self) {
        self.flushed = Instant::now();
        if self.text.items.is_empty() {
            return;
        }
        self.end_run();
        self.run_start = 0;
        let text = std::mem::replace(&mut self.text, Text::new());
        self.stats.added += text.items.len();
        let chunk = self.walk.input.publish.store.push(text.into_builder());
        if self.walk.input.racy_from.is_some() {
            self.record.chunks.push(chunk);
        }
        (self.walk.input.publish.progress)();
    }
}

fn child_name<'s>(seed: &'s Seed, dir: &SeedDir, n: u32) -> &'s [u8] {
    let path = seed.path(&seed.dirs[(dir.first_child + n) as usize]);
    path.get(dir.path_len as usize..path.len() - 1).unwrap_or_default()
}

/// Never 0.
fn key(stamp: &Stamp, scope: &Scope) -> u64 {
    mix(stamp.hash(), scope.id).max(1)
}

/// Reads entries until the buffer is full (true) or none are left (false).
fn fill(buf: &mut Entries, dir: &mut Dir) -> Result<bool, Errno> {
    while !buf.is_full() {
        if !buf.read(dir)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Which of the names that change the rules are there: `seed::HAS_...`.
fn special_names(buf: &Entries) -> u32 {
    let flag = |name: &CStr| match name.to_bytes() {
        b".git" => HAS_GIT,
        b".gitignore" => HAS_GITIGNORE,
        b".ignore" => HAS_IGNORE,
        _ => 0,
    };
    buf.iter().fold(0, |a, (name, _)| a | flag(name))
}
