//! The session: background loading, and the course of a search.
use fzr_core::{Cancel, Chunk, ChunkBuilder, Pool, Store};
use std::collections::HashSet;
use std::io;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::files::{Context, Loaded, Names, Slot};
use crate::items::{Batch, Done, Output};
use crate::lines::{Hit, Line, Scan};
use crate::memo::{Bases, Entry, Memo};
use crate::query::{Cache, Plan, Relation};
use crate::text::Unit;
use crate::{GrepError, GrepOptions, GrepStats};

/// Files in the first slots and in later ones. Small ones give early results
/// while files are still being read, large ones cost less to manage.
const SLOT_FILES: [usize; 24] = {
    let mut v = [256; 24];
    let mut i = 0;
    while i < v.len() {
        v[i] = if i < 8 { 16 } else { 64 };
        i += 1;
    }
    v
};
const LATER_SLOT_FILES: usize = 256;

const DEFAULT_MAX_ITEMS: usize = 1_000_000;

/// Looking at one known line takes about as long as searching this many bytes.
const LINE_COST: usize = 128;

/// Checking all files for changes takes at most about 1/10 of the time of a
/// user who types all day. If a check is this quick, it is always done.
const QUICK_CHECK: Duration = Duration::from_millis(2);
const CHECK_INTERVAL: u32 = 10;
const MAX_CHECK_AGE: Duration = Duration::from_secs(10);

/// Files are listed again, to find new ones, once the last list is this old
/// and this many times older than it took to make.
const MIN_LIST_AGE: Duration = Duration::from_secs(1);
const LIST_INTERVAL: u32 = 20;

/// Lines between two looks at the cancel flag.
const CANCEL_STRIDE: usize = 512;

/// A file list and the files' contents, searched again for every keystroke.
///
/// Any thread may search. Dropping the session stops its background work.
pub struct GrepSession(Arc<Inner>);

struct Inner {
    ctx: Context,
    pool: Arc<Pool>,
    files: Mutex<Files>,
    /// Signalled when `files` changes.
    changed: Condvar,
    stop: Cancel,
    memo: Mutex<Memo>,
    max_items: AtomicUsize,
    /// How old a check may be to count as recent, in microseconds.
    check_age: AtomicU64,
}

#[derive(Default)]
struct Files {
    slots: Vec<Arc<Slot>>,
    /// Files that do not fill a slot yet.
    rest: Option<Names>,
    /// Chunks of the list that have been looked at.
    chunks: usize,
    listed: bool,
    error: Option<String>,
    /// Whether a new list is wanted or being made, and when it may be.
    relist: bool,
    relist_from: Option<Instant>,
    /// Next slot for the background threads, which rest during searches.
    next: usize,
    searches: usize,
}

/// Appends paths to the store and calls the function after each append. It is
/// used again, with an empty store, to find out about new files.
pub type Lister = Box<dyn FnMut(&Store, &Cancel, &(dyn Fn() + Sync)) -> io::Result<()> + Send>;

impl GrepSession {
    /// Starts listing and reading files. Contents beyond `memory_budget` bytes
    /// are read from disk again by every search that needs them. `walk.files`
    /// and `walk.dirs` are ignored.
    pub fn new(walk: fzr_walk::WalkOptions, pool: Arc<Pool>, memory_budget: usize) -> GrepSession {
        let walk = fzr_walk::WalkOptions { files: true, dirs: false, ..walk };
        let follow = walk.follow;
        let list = move |store: &Store, cancel: &Cancel, progress: &(dyn Fn() + Sync)| {
            fzr_walk::list(&walk, store, cancel, progress).map(drop)
        };
        Self::with_list(Box::new(list), follow, pool, memory_budget)
    }

    /// Like `new`, with the files that `list` appends to the store it is given.
    /// Unless `follow` is set, symbolic links are not searched.
    pub fn with_list(
        list: Lister,
        follow: bool,
        pool: Arc<Pool>,
        memory_budget: usize,
    ) -> GrepSession {
        let inner = Arc::new(Inner {
            ctx: Context::new(memory_budget, follow),
            files: Mutex::default(),
            changed: Condvar::new(),
            stop: Cancel::new(),
            memo: Mutex::default(),
            max_items: AtomicUsize::new(DEFAULT_MAX_ITEMS),
            check_age: AtomicU64::new(0),
            pool,
        });
        let spawn = |name: &str, f: Box<dyn FnOnce(&Inner) + Send>| {
            let inner = inner.clone();
            let run = move || f(&inner);
            std::thread::Builder::new().name(name.into()).spawn(run).expect("cannot start a thread")
        };
        spawn("grep-list", Box::new(|i| i.list(list)));
        for _ in 0..inner.pool.threads() {
            spawn("grep-load", Box::new(|i| i.load_all()));
        }
        GrepSession(inner)
    }

    /// Searches end after about this many matches; one million at first.
    pub fn set_max_items(&self, n: usize) {
        self.0.max_items.store(n, Ordering::Relaxed);
    }

    /// Whether every file has been read.
    pub fn is_loaded(&self) -> bool {
        let f = self.0.files.lock().unwrap();
        f.listed && f.slots.iter().all(|s| s.ready().is_some())
    }

    /// Memory held by file contents and their indexes, in bytes.
    pub fn memory(&self) -> usize {
        self.0.ctx.budget.used()
    }

    /// Appends items reading `path:line:column:text`, coloured through
    /// `Chunk::colors`, and calls `progress` after each append. The items
    /// follow the order of the file list, then of lines. A line longer than
    /// 512 bytes is shown in part; `Chunk::output` has up to 64 KB of it.
    /// An empty query matches nothing.
    ///
    /// Results come from memory first. Before returning, the call looks for
    /// files that have changed on disk; it kills their items and appends new
    /// ones at the end. Files that have been created come last. If there are
    /// so many files that looking takes long, it is left out when somebody
    /// looked a moment ago.
    ///
    /// After `cancel` the call returns within a few milliseconds. Do not
    /// reuse `store` before it has.
    pub fn search(
        &self,
        query: &str,
        opts: &GrepOptions,
        store: &Store,
        cancel: &Cancel,
        progress: &(dyn Fn() + Sync),
    ) -> Result<GrepStats, GrepError> {
        let Some(plan) = Plan::new(query, opts)? else { return Ok(GrepStats::default()) };
        let inner = &*self.0;
        inner.files.lock().unwrap().searches += 1;
        let bases = inner.memo.lock().unwrap().bases(&plan);
        let max_per_file = opts.max_per_file.unwrap_or(usize::MAX);
        let max_items = inner.max_items.load(Ordering::Relaxed);
        let search = Search {
            inner,
            plan: Arc::new(plan),
            bases,
            max_per_file,
            cancel,
            out: Output::new(store, cancel, progress, max_items, max_per_file),
            workers: (0..inner.pool.threads()).map(|_| Mutex::default()).collect(),
            found: Mutex::default(),
        };
        let start = inner.ctx.now();
        let mut seen = Vec::new();
        search.contents(&mut seen);
        // Asked for only now, so that it does not slow down the results.
        let listing = inner.want_list(cancel);
        search.correct(&mut seen, start);
        if listing && inner.wait_for_list(cancel) {
            search.contents(&mut seen);
            search.correct(&mut seen, start);
        }
        let (matches, limited) = search.out.outcome();
        let stats = GrepStats {
            matches,
            files: seen.iter().map(|(_, l)| l.files()).sum(),
            limited,
            cancelled: cancel.is_cancelled(),
        };
        let found = search.found.into_inner().unwrap();
        inner.memo.lock().unwrap().add(Entry::new(search.plan, inner.ctx.units(), found));

        let mut files = inner.files.lock().unwrap();
        files.searches -= 1;
        inner.changed.notify_all();
        match &files.error {
            Some(e) if files.slots.is_empty() => Err(GrepError::List(e.clone())),
            _ => Ok(stats),
        }
    }
}

impl Drop for GrepSession {
    fn drop(&mut self) {
        self.0.stop.cancel();
        // With the lock, no thread is between looking at `stop` and waiting.
        let _files = self.0.files.lock().unwrap();
        self.0.changed.notify_all();
    }
}

impl Inner {
    /// Background thread: makes the list, and new ones when wanted.
    fn list(&self, mut list: Lister) {
        let store = Store::new();
        let mut begin = Instant::now();
        let mut result = list(&store, &self.stop, &|| self.take_names(&store));
        loop {
            self.take_names(&store);
            let mut f = self.files.lock().unwrap();
            if let Some(names) = f.rest.take() {
                f.slots.push(Slot::new(names));
            }
            f.listed = true;
            f.error = result.err().map(|e| e.to_string());
            f.relist = false;
            f.relist_from =
                Some(Instant::now() + (begin.elapsed() * LIST_INTERVAL).max(MIN_LIST_AGE));
            self.changed.notify_all();
            while !f.relist && !self.stop.is_cancelled() {
                f = self.changed.wait(f).unwrap();
            }
            drop(f);
            if self.stop.is_cancelled() {
                return;
            }
            begin = Instant::now();
            let fresh = Store::new();
            result = list(&fresh, &self.stop, &|| ());
            if result.is_ok() && !self.stop.is_cancelled() {
                update_list(&store, &fresh);
            }
        }
    }

    /// Divides new files of the list into slots.
    fn take_names(&self, store: &Store) {
        let mut f = self.files.lock().unwrap();
        let chunks = store.snapshot().chunks;
        for chunk in &chunks[f.chunks..] {
            let mut item = 0;
            while item < chunk.len() {
                let mut names = f.rest.take().unwrap_or_else(Names::new);
                let full = *SLOT_FILES.get(f.slots.len()).unwrap_or(&LATER_SLOT_FILES);
                let n = full.saturating_sub(names.len()).max(1).min(chunk.len() - item);
                names.push(chunk, item as u32..(item + n) as u32);
                item += n;
                if names.len() >= full {
                    f.slots.push(Slot::new(names));
                } else {
                    f.rest = Some(names);
                }
            }
        }
        f.chunks = chunks.len();
        self.changed.notify_all();
    }

    /// Background thread: loads slot after slot.
    fn load_all(&self) {
        let mut f = self.files.lock().unwrap();
        while !self.stop.is_cancelled() {
            if f.searches > 0 {
                f = self.changed.wait(f).unwrap();
                continue;
            }
            let next = f.next;
            if let Some(slot) = f.slot(next) {
                f.next += 1;
                drop(f);
                slot.load(&self.ctx, &self.stop);
                f = self.files.lock().unwrap();
            } else if f.listed {
                return;
            } else {
                f = self.changed.wait(f).unwrap();
            }
        }
    }

    /// Asks for a new list if it is time for one. True if one is being made.
    fn want_list(&self, cancel: &Cancel) -> bool {
        let mut f = self.files.lock().unwrap();
        let due = f.relist_from.is_some_and(|t| Instant::now() >= t);
        if due && !f.relist && !cancel.is_cancelled() {
            f.relist = true;
            self.changed.notify_all();
        }
        f.relist
    }

    /// Waits until the new list is there. False after a cancel.
    fn wait_for_list(&self, cancel: &Cancel) -> bool {
        let mut f = self.files.lock().unwrap();
        while f.relist && !cancel.is_cancelled() {
            f = self.changed.wait_timeout(f, Duration::from_millis(1)).unwrap().0;
        }
        !cancel.is_cancelled()
    }

    /// The slots from `next` on, waiting until there is one. Empty at the end
    /// of the list and after a cancel.
    fn wait_for_slots(&self, next: usize, cancel: &Cancel) -> Vec<Arc<Slot>> {
        let mut f = self.files.lock().unwrap();
        loop {
            if cancel.is_cancelled() {
                return Vec::new();
            }
            if f.slot(next).is_some() || f.listed {
                return f.slots[next..].to_vec();
            }
            // `cancel` cannot signal anything.
            f = self.changed.wait_timeout(f, Duration::from_millis(1)).unwrap().0;
        }
    }
}

impl Files {
    /// Slot `i`, made from less than its share of files if they are wanted.
    fn slot(&mut self, i: usize) -> Option<Arc<Slot>> {
        if i == self.slots.len() {
            self.slots.push(Slot::new(self.rest.take()?));
        }
        self.slots.get(i).cloned()
    }
}

/// Appends to `store` what only `fresh` has, and kills what only `store` has.
fn update_list(store: &Store, fresh: &Store) {
    let (old, new) = (store.snapshot().chunks, fresh.snapshot().chunks);
    fn live(chunks: &[Arc<Chunk>]) -> impl Iterator<Item = (&Chunk, usize)> {
        let all = chunks.iter().flat_map(|c| (0..c.len()).map(move |i| (&**c, i)));
        all.filter(|(c, i)| !c.is_dead(*i))
    }
    let names = |chunks| live(chunks).map(|(c, i)| c.text(i)).collect::<HashSet<_>>();
    let (known, current) = (names(&old), names(&new));
    live(&old).filter(|(c, i)| !current.contains(c.text(*i))).for_each(|(c, i)| c.kill(i));
    let mut added = ChunkBuilder::new();
    live(&new)
        .filter(|(c, i)| !known.contains(c.text(*i)))
        .for_each(|(c, i)| added.push(c.text(i)));
    store.push(added);
}

type Contents = (Arc<Slot>, Arc<Loaded>);

struct Search<'a> {
    inner: &'a Inner,
    plan: Arc<Plan>,
    bases: Bases,
    max_per_file: usize,
    cancel: &'a Cancel,
    out: Output<'a>,
    /// By worker number.
    workers: Vec<Mutex<Worker>>,
    /// Matching lines by unit id.
    found: Mutex<Vec<(usize, Box<[Hit]>)>>,
}

#[derive(Default)]
struct Worker {
    cache: Option<Cache>,
    batch: Batch,
    /// Text of units that are not in memory.
    text: Vec<u8>,
}

impl Search<'_> {
    /// Searches what `seen` does not have yet, as it was last read, or reads
    /// it.
    fn contents(&self, seen: &mut Vec<Contents>) {
        let (ctx, pool) = (&self.inner.ctx, &self.inner.pool);
        let mut at_once = pool.threads();
        while !self.out.full.load(Ordering::Relaxed) {
            let slots = self.inner.wait_for_slots(seen.len(), self.cancel);
            if slots.is_empty() {
                break;
            }
            let ready = |s: &Arc<Slot>| Some((s.clone(), s.ready()?));
            let mut group: Vec<Contents> = slots.iter().map_while(ready).collect();
            if group.is_empty() {
                let slots = &slots[..at_once.min(slots.len())];
                let loaded: Vec<OnceLock<Contents>> =
                    slots.iter().map(|_| OnceLock::new()).collect();
                pool.run(slots.len(), |_, i| {
                    if let Some(l) = slots[i].load(ctx, self.cancel) {
                        let _ = loaded[i].set((slots[i].clone(), l));
                    }
                });
                group = loaded.into_iter().map_while(|l| l.into_inner()).collect();
                at_once = (at_once * 2).min(pool.threads() * 4);
            }
            let units = group.iter().flat_map(|(s, l)| l.units.iter().map(move |u| (s, l, u)));
            self.units(units.collect());
            seen.extend(group);
        }
    }

    /// Finds files that have changed since they were read, unless that was
    /// checked recently before `start`, and corrects the results.
    fn correct(&self, seen: &mut [Contents], start: u64) {
        let (ctx, pool) = (&self.inner.ctx, &self.inner.pool);
        // Never 0, which is how slots say that they must be checked.
        let since = start.saturating_sub(self.inner.check_age.load(Ordering::Relaxed)).max(1);
        let stale: Vec<usize> =
            (0..seen.len()).filter(|&i| seen[i].0.unchecked_since(since)).collect();
        let changed: Mutex<Vec<(usize, Arc<Loaded>)>> = Mutex::default();
        let (begin, done) = (Instant::now(), AtomicUsize::new(0));
        pool.run(stale.len(), |_, k| {
            let (slot, old) = &seen[stale[k]];
            if let Some(new) = slot.refresh(ctx, self.cancel) {
                done.fetch_add(1, Ordering::Relaxed);
                if !Arc::ptr_eq(old, &new) {
                    changed.lock().unwrap().push((stale[k], new));
                }
            }
        });
        let mut changed = changed.into_inner().unwrap();
        let done = done.into_inner();
        // Reading changed files again says nothing about the cost of a check.
        if done > 0 && changed.is_empty() {
            let cost = begin.elapsed().mul_f64(seen.len() as f64 / done as f64);
            let age = if cost < QUICK_CHECK { Duration::ZERO } else { cost * CHECK_INTERVAL };
            let age = age.min(MAX_CHECK_AGE).as_micros() as u64;
            self.inner.check_age.store(age, Ordering::Relaxed);
        }
        if self.cancel.is_cancelled() || changed.is_empty() {
            return;
        }
        changed.sort_by_key(|(i, _)| *i);
        let has = |l: &Loaded, id: usize| l.units.iter().any(|u| u.id == id);
        let mut gone = Vec::new();
        for (i, new) in &changed {
            gone.extend(seen[*i].1.units.iter().map(|u| u.id).filter(|&id| !has(new, id)));
        }
        self.out.withdraw(|unit| gone.contains(&unit));
        let mut added = Vec::new();
        for (i, new) in &changed {
            let (slot, old) = &seen[*i];
            added.extend(new.units.iter().filter(|u| !has(old, u.id)).map(|u| (slot, new, u)));
        }
        self.units(added);
        for (i, new) in changed {
            seen[i].1 = new;
        }
    }

    /// Searches units and puts out their results in order.
    fn units(&self, mut units: Vec<(&Arc<Slot>, &Arc<Loaded>, &Arc<Unit>)>) {
        units.retain(|(_, _, u)| {
            let nothing = matches!(self.bases.lines(u.id), Some((_, [])));
            if nothing {
                self.found.lock().unwrap().push((u.id, Box::default()));
            }
            !nothing
        });
        self.inner.pool.run(units.len(), |worker, i| {
            let stop = self.cancel.is_cancelled() || self.out.full.load(Ordering::Relaxed);
            if !stop {
                let (slot, loaded, unit) = units[i];
                let mut worker = self.workers[worker].lock().unwrap();
                self.out.done(i, self.unit(&mut worker, slot, loaded, unit));
            }
        });
        self.out.finish();
    }

    fn unit(&self, worker: &mut Worker, slot: &Slot, loaded: &Loaded, unit: &Unit) -> Done {
        let Worker { cache, batch, text } = worker;
        let plan = &*self.plan;
        let known = match self.bases.lines(unit.id) {
            Some((Relation::Same, lines)) => Some(lines),
            // Without the text in memory, fewer files to read always pays.
            Some((_, lines)) if unit.text.is_none() || lines.len() * LINE_COST < unit.len => {
                Some(lines)
            }
            _ => None,
        };
        let piece = self.max_per_file < usize::MAX && unit.parts.len() == 1;
        let piece_of = piece.then(|| (slot as *const Slot as usize, unit.parts[0].file));
        let mut ranges = vec![(0, unit.len)];
        let text = match &unit.text {
            Some(text) => &**text,
            None => {
                let wanted = self.wanted_parts(unit, known, &mut ranges);
                let source = slot.source(&self.inner.ctx);
                if !unit.reread(&source, &loaded.stamps, &|p| wanted[p], text) {
                    // `correct` will find out what happened.
                    slot.distrust();
                    return Done { unit: unit.id, items: batch.take(piece), piece_of };
                }
                text
            }
        };
        let mut hits = Vec::new();
        let (mut part, mut shown, mut cancelled) = (usize::MAX, 0, false);
        let each = |scan: &mut Scan, line: Line| {
            if hits.len() % CANCEL_STRIDE == 0 {
                cancelled |= self.cancel.is_cancelled();
            }
            hits.push(line.hit);
            if line.part != part {
                (part, shown) = (line.part, 0);
            }
            shown += 1;
            if shown <= self.max_per_file && !cancelled {
                batch.push(slot.names.name(unit.parts[part].file), scan, line);
            }
        };
        let mut scan = Scan { plan, unit, text, cache };
        match known {
            Some(lines) => scan.among(lines, each),
            None => scan.all(&ranges, each),
        }
        self.found.lock().unwrap().push((unit.id, hits.into()));
        Done { unit: unit.id, items: batch.take(piece), piece_of }
    }

    /// The parts of a unit that have to be read from disk. Reduces `ranges` to
    /// the text to search in them.
    fn wanted_parts(
        &self,
        unit: &Unit,
        known: Option<&[Hit]>,
        ranges: &mut Vec<(usize, usize)>,
    ) -> Vec<bool> {
        let mut wanted = vec![false; unit.parts.len()];
        if let Some(lines) = known {
            for l in lines {
                wanted[unit.part_at(l.start as usize)] = true;
            }
            return wanted;
        }
        if let (Some(cells), Some(literal)) = (&unit.cells, &self.plan.literal)
            && Scan::literal_holds(&self.plan, unit)
        {
            *ranges = match &unit.parts[..] {
                [_] if !cells.candidates(literal.bytes()).is_empty() => vec![(0, unit.len)],
                [_] => Vec::new(),
                _ => cells.candidates(literal.bytes()),
            };
        }
        for (want, p) in wanted.iter_mut().zip(&unit.parts) {
            *want = ranges.iter().any(|&(a, b)| (a..b).contains(&(p.start as usize)));
        }
        wanted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fzr_core::ChunkBuilder;

    /// Contents that are not kept are read again by each search, which then
    /// notices a change even while no check is due.
    #[test]
    fn a_failed_read_makes_a_check_due() {
        let path = std::env::temp_dir().join(format!("fzr-grep-check-{}", std::process::id()));
        std::fs::write(&path, "needle one\n").unwrap();
        std::thread::sleep(Duration::from_millis(40));
        let name = path.to_str().unwrap().to_string();
        let list = move |store: &Store, _: &Cancel, _: &(dyn Fn() + Sync)| {
            let mut b = ChunkBuilder::new();
            b.push(name.as_bytes());
            store.push(b);
            Ok(())
        };
        let s = GrepSession::with_list(Box::new(list), false, Pool::new(2), 0);
        let found = || -> Vec<String> {
            let store = Store::default();
            s.search("needle", &GrepOptions::default(), &store, &Cancel::new(), &|| ()).unwrap();
            let chunks = store.snapshot().chunks;
            let live = chunks.iter().flat_map(|c| (0..c.len()).map(move |i| (c, i)));
            live.filter(|(c, i)| !c.is_dead(*i))
                .map(|(c, i)| String::from_utf8_lossy(&c.text(i)[path.as_os_str().len()..]).into())
                .collect()
        };
        assert_eq!(found(), [":1:1:needle one"]);
        // As if checking all files took very long.
        s.0.check_age.store(3_600_000_000, Ordering::Relaxed);
        std::fs::write(&path, "\nneedle two\n").unwrap();
        assert_eq!(found(), [":2:1:needle two"]);
        std::fs::remove_file(&path).unwrap();
    }
}
