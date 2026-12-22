//! The search thread. It follows the current load and the query, and hands
//! over results as they are found. A newer request cancels an older one.
use crate::items::{Derived, Items, View};
use crate::source::Load;
use fzr_core::{Cancel, Chunk, ChunkBuilder, Pool, Snapshot, Span, Store};
use fzr_matcher::{Options, Results, Searcher};
use std::collections::HashSet;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Least time between searches caused by new items alone.
const PAUSE: Duration = Duration::from_millis(16);
/// Header lines worth keeping; no screen has more rows.
const MAX_HEADER: u32 = 10_000;

/// What to search, and how.
#[derive(Clone)]
pub struct Request {
    /// The load to show, as soon as it is ready.
    pub load: Load,
    pub query: String,
    pub options: Arc<Options>,
    /// `None` unless `--with-nth` is given.
    pub view: Option<Arc<View>>,
    /// Leading items that are shown elsewhere.
    pub header_lines: u32,
    /// Keep only this many of the latest items; 0 for all.
    pub tail: u32,
    /// Items the user removed, and the load they belong to.
    pub excluded: (u64, Arc<Vec<u32>>),
    /// How many of the best results are needed at once.
    pub rows: usize,
}

pub type HeaderLine = (Vec<u8>, Vec<Span>);

/// All items in their original order, for raw mode. Those that the user
/// excluded no longer match anything, but are still there.
#[derive(Clone, Default)]
pub struct Everything {
    others: Option<Arc<Results>>,
    /// Ranks and indexes of the excluded ones, in order.
    excluded: Vec<(usize, u32)>,
}

impl Everything {
    fn new(others: Arc<Results>, excluded: &[u32], tac: bool) -> Everything {
        let mut excluded = excluded.to_vec();
        excluded.sort_unstable();
        if tac {
            excluded.reverse();
        }
        let ranked = excluded.into_iter().enumerate().map(|(before, index)| {
            let (mut low, mut high) = (0, others.len());
            while low < high {
                let middle = (low + high) / 2;
                let found = others.get(middle).expect("it is in range");
                if (found < index) != tac { low = middle + 1 } else { high = middle }
            }
            (low + before, index)
        });
        Everything { excluded: ranked.collect(), others: Some(others) }
    }
    pub fn len(&self) -> usize {
        self.others.as_ref().map_or(0, |o| o.len()) + self.excluded.len()
    }
    pub fn get(&self, rank: usize) -> Option<u32> {
        let before = self.excluded.partition_point(|e| e.0 < rank);
        match self.excluded.get(before) {
            Some(e) if e.0 == rank => Some(e.1),
            _ => self.others.as_ref()?.get(rank - before),
        }
    }
    pub fn rank_of(&self, index: u32) -> Option<usize> {
        if let Some(e) = self.excluded.iter().find(|e| e.1 == index) {
            return Some(e.0);
        }
        let mut rank = self.others.as_ref()?.rank_of(index)?;
        for e in &self.excluded {
            rank += (e.0 <= rank) as usize;
        }
        Some(rank)
    }
}

/// The outcome of one search.
#[derive(Clone)]
pub struct Found {
    /// The number `submit` returned for the request.
    pub request: u64,
    /// The load the items are from.
    pub load: u64,
    pub items: Items,
    pub matches: Arc<Results>,
    pub all: Everything,
    pub header: Arc<Vec<HeaderLine>>,
    /// Number of items, without header lines.
    pub count: usize,
    /// All items were there.
    pub complete: bool,
    pub limited: bool,
    pub error: Option<String>,
}

#[derive(Default)]
struct Shared {
    request: Option<Request>,
    number: u64,
    /// For the search under way.
    cancel: Cancel,
    /// There may be new items.
    data: bool,
    stop: bool,
    /// Results nobody needs any more. Freeing them can take a while.
    trash: Vec<Found>,
}

#[derive(Default)]
struct Gate {
    shared: Mutex<Shared>,
    changed: Condvar,
}

impl Gate {
    fn lock(&self) -> MutexGuard<'_, Shared> {
        self.shared.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub struct Search {
    gate: Arc<Gate>,
}

impl Search {
    /// `deliver` is called from the search thread.
    pub fn start(pool: Arc<Pool>, deliver: Box<dyn Fn(Found) + Send>) -> Search {
        let gate = Arc::new(Gate::default());
        let search = Search { gate: gate.clone() };
        let run = move || run(&gate, pool, deliver);
        std::thread::Builder::new().name("search".into()).spawn(run).expect("cannot start a thread");
        search
    }

    /// Tells that a load has changed.
    pub fn notify(&self) -> impl Fn() + Send + Sync + 'static {
        let gate = self.gate.clone();
        move || {
            let mut g = gate.lock();
            if !g.data {
                g.data = true;
                drop(g);
                gate.changed.notify_one();
            }
        }
    }

    /// Replaces the last request. Returns its number.
    pub fn submit(&self, request: Request) -> u64 {
        let mut g = self.gate.lock();
        g.request = Some(request);
        g.number += 1;
        std::mem::take(&mut g.cancel).cancel();
        let number = g.number;
        drop(g);
        self.gate.changed.notify_one();
        number
    }

    pub fn discard(&self, found: Found) {
        self.gate.lock().trash.push(found);
    }
}

impl Drop for Search {
    fn drop(&mut self) {
        let mut g = self.gate.lock();
        g.stop = true;
        g.cancel.cancel();
        drop(g);
        self.gate.changed.notify_one();
    }
}

fn run(gate: &Gate, pool: Arc<Pool>, deliver: Box<dyn Fn(Found) + Send>) {
    let mut worker = Worker::new(pool);
    let mut seen = 0;
    let mut current: Option<Request> = None;
    // Searches caused by new items leave most of the time to others.
    let mut next_start = Instant::now();
    loop {
        let (number, cancel, trash) = {
            let mut g = gate.lock();
            loop {
                if g.stop {
                    return;
                }
                if g.number != seen {
                    current = g.request.clone();
                    break;
                }
                let now = Instant::now();
                if g.data && (now >= next_start || current.as_ref().is_some_and(|r| r.load.done())) {
                    break;
                }
                g = if g.data {
                    gate.changed.wait_timeout(g, next_start - now).unwrap_or_else(|e| e.into_inner()).0
                } else {
                    gate.changed.wait(g).unwrap_or_else(|e| e.into_inner())
                };
            }
            g.data = false;
            seen = g.number;
            (g.number, g.cancel.clone(), std::mem::take(&mut g.trash))
        };
        drop(trash);
        let Some(request) = &current else { continue };
        let start = Instant::now();
        if let Some(found) = worker.search(request, number, &cancel) {
            deliver(found);
        }
        next_start = start + PAUSE.max(4 * start.elapsed());
    }
}

struct Worker {
    pool: Arc<Pool>,
    options: Arc<Options>,
    searcher: Searcher,
    /// Lists all items for raw mode.
    lister: Searcher,
    load: Option<Load>,
    raw: Snapshot,
    view: Option<Arc<View>>,
    derived: Option<Derived>,
    /// Items as searched, after the view and with the leading chunks replaced
    /// where kills had to be undone.
    shown: Snapshot,
    replaced: Vec<Arc<Chunk>>,
    header_lines: u32,
    /// Items below this index are dead because they are header lines or fell
    /// off the end of `--tail`.
    skipped: u32,
    excluded: usize,
    /// Excluded items that would be there otherwise. They still count.
    missing: Vec<u32>,
    /// Dead items of each raw chunk that are dead in the derived one too.
    mirrored: Vec<usize>,
    header: Arc<Vec<HeaderLine>>,
}

fn same_view(a: &Option<Arc<View>>, b: &Option<Arc<View>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (a, b) => a.is_none() && b.is_none(),
    }
}

impl Worker {
    fn new(pool: Arc<Pool>) -> Worker {
        let options = Arc::new(Options::default());
        let lister = Options { sort: false, ..Options::default() };
        Worker {
            searcher: Searcher::new((*options).clone(), pool.clone()),
            lister: Searcher::new(lister, pool.clone()),
            options,
            pool,
            load: None,
            raw: Snapshot::default(),
            view: None,
            derived: None,
            shown: Snapshot::default(),
            replaced: Vec::new(),
            header_lines: 0,
            skipped: 0,
            excluded: 0,
            missing: Vec::new(),
            mirrored: Vec::new(),
            header: Arc::default(),
        }
    }

    /// Forgets everything about the items.
    fn reset(&mut self) {
        self.raw = Snapshot::default();
        self.start_over();
    }

    /// Forgets what was derived from the raw items.
    fn start_over(&mut self) {
        self.derived = self.view.as_ref().map(|v| Derived::new((**v).clone()));
        self.shown = Snapshot::default();
        self.replaced.clear();
        self.skipped = 0;
        self.excluded = 0;
        self.missing.clear();
        self.mirrored.clear();
        self.header = Arc::default();
    }

    fn search(&mut self, r: &Request, number: u64, cancel: &Cancel) -> Option<Found> {
        if self.load.as_ref().is_none_or(|l| l.id != r.load.id) && (self.load.is_none() || r.load.ready()) {
            self.load = Some(r.load.clone());
            self.reset();
        }
        let load = self.load.clone()?;
        // Whether that was all has to be known before looking.
        let complete = load.done() && load.id == r.load.id;
        if load.id == r.load.id && !load.ready() {
            return None;
        }
        if !Arc::ptr_eq(&self.options, &r.options) {
            self.options = r.options.clone();
            self.searcher.set_options((*r.options).clone());
            let lister = Options { sort: false, tac: r.options.tac, ..Options::default() };
            self.lister.set_options(lister);
        }
        if !same_view(&self.view, &r.view) {
            self.view = r.view.clone();
            self.start_over();
        }
        if r.header_lines != self.header_lines {
            let covered = self.header_lines.max(r.header_lines).max(self.skipped);
            self.header_lines = r.header_lines;
            self.header = Arc::default();
            if self.skipped > 0 {
                self.revive(covered, r, load.id);
            }
        }
        load.store.refresh(&mut self.raw);
        self.follow();
        self.kill(r, load.id);

        let matches = self.searcher.search(&self.shown, &r.query, cancel)?;
        let others = self.lister.search(&self.shown, "", cancel)?;
        let all = Everything::new(others, &self.missing, r.options.tac);
        // Ranks the best results here rather than while drawing.
        if r.rows > 0 {
            matches.get(r.rows - 1);
        }
        let dead: usize = self.shown.chunks.iter().map(|c| c.dead_count()).sum();
        let len: usize = self.shown.chunks.iter().map(|c| c.len()).sum();
        let raw = self.view.is_some().then(|| self.raw.clone());
        Some(Found {
            request: number,
            load: load.id,
            items: Items {
                shown: self.shown.clone(),
                raw,
                ansi: self.view.as_ref().is_some_and(|v| v.ansi),
            },
            matches,
            all,
            header: self.header.clone(),
            count: len - dead + self.missing.len(),
            complete,
            limited: load.limited(),
            error: load.error().map(str::to_owned),
        })
    }

    /// Brings `shown` up to date with `raw`.
    fn follow(&mut self) {
        let base = match &mut self.derived {
            Some(d) => {
                d.follow(&self.raw, &self.pool);
                d.snapshot()
            }
            None => self.raw.clone(),
        };
        if self.derived.is_some() {
            // The walker can take back raw items.
            self.mirrored.resize(base.chunks.len(), 0);
            for ((raw, chunk), seen) in self.raw.chunks.iter().zip(&base.chunks).zip(&mut self.mirrored) {
                let dead = raw.dead_count();
                if dead != *seen {
                    *seen = dead;
                    (0..raw.len()).filter(|&i| raw.is_dead(i)).for_each(|i| chunk.kill(i));
                }
            }
        }
        self.shown = base;
        for (chunk, new) in self.shown.chunks.iter_mut().zip(&self.replaced) {
            *chunk = new.clone();
        }
    }

    /// Takes items out of the list: header lines, those beyond `--tail`, and
    /// those the user excluded.
    fn kill(&mut self, r: &Request, load: u64) {
        let total = self.shown.total;
        let header = self.header_lines.min(total);
        if self.header.len() < header.min(MAX_HEADER) as usize {
            let line = |i: u32| {
                let (chunk, n) = self.shown.locate(i);
                (chunk.text(n).to_vec(), chunk.colors(n).to_vec())
            };
            self.header = Arc::new((0..header.min(MAX_HEADER)).map(line).collect());
        }
        let first = if r.tail > 0 { header.max(total.saturating_sub(r.tail)) } else { header };
        if first > self.skipped {
            for chunk in &self.shown.chunks {
                let end = chunk.base() + chunk.len() as u32;
                if end > self.skipped {
                    (self.skipped.max(chunk.base())..first.min(end)).for_each(|i| chunk.kill((i - chunk.base()) as usize));
                }
                if end >= first {
                    break;
                }
            }
            self.skipped = first;
        }
        if r.excluded.0 == load {
            for &index in r.excluded.1.iter().skip(self.excluded).filter(|&&i| i < total) {
                let (chunk, i) = self.shown.locate(index);
                if !chunk.is_dead(i) {
                    chunk.kill(i);
                    self.missing.push(index);
                }
            }
            self.excluded = r.excluded.1.len();
        }
        self.missing.retain(|i| *i >= first);
        if r.tail > 0 {
            // The searcher does not have to know them.
            let gone = self.shown.chunks.partition_point(|c| c.base() + c.len() as u32 <= first);
            self.shown.chunks.drain(..gone);
        }
    }

    /// Replaces the chunks with the first `covered` items by copies in which
    /// nothing is dead that `kill` would not kill again.
    fn revive(&mut self, covered: u32, r: &Request, load: u64) {
        self.follow();
        let store = Store::new();
        for chunk in self.shown.chunks.iter().take_while(|c| c.base() < covered) {
            let mut b = ChunkBuilder::with_capacity(chunk.raw().len(), chunk.len());
            for i in 0..chunk.len() {
                b.push_colored(chunk.text(i), chunk.colors(i));
            }
            store.push(b);
        }
        let new = store.snapshot().chunks;
        if self.derived.is_none() {
            // The walker's removals have to survive.
            let excluded: &[u32] = if r.excluded.0 == load { &r.excluded.1[..self.excluded] } else { &[] };
            let excluded: HashSet<u32> = excluded.iter().copied().collect();
            for (old, new) in self.shown.chunks.iter().zip(&new) {
                for i in (0..old.len()).filter(|&i| old.is_dead(i)) {
                    let index = old.base() + i as u32;
                    if index >= self.skipped && !excluded.contains(&index) {
                        new.kill(i);
                    }
                }
            }
        }
        self.mirrored.iter_mut().take(new.len()).for_each(|n| *n = 0);
        self.replaced = new;
        self.skipped = 0;
        self.excluded = 0;
        self.missing.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::Shell;
    use crate::source::{Input, Job, Reading};
    use fzr_matcher::fields::{Delimiter, Template};
    use std::sync::mpsc::{Receiver, channel};

    struct Bench {
        search: Search,
        found: Receiver<Found>,
        reading: Reading,
    }

    impl Bench {
        fn new() -> Bench {
            let pool = Pool::new(2);
            let (send, found) = channel();
            let search = Search::start(pool.clone(), Box::new(move |f| send.send(f).unwrap()));
            Bench { search, found, reading: Reading { delimiter: b'\n', ansi: false, shell: Shell::new("sh -c"), pool } }
        }
        fn load(&self, command: &str, sync: bool) -> Load {
            let job = Input::Command(Job::new(command.into()));
            Load::start(job, sync, &self.reading, Arc::new(self.search.notify()))
        }
        fn request(&self, command: &str) -> Request {
            Request {
                load: self.load(command, false),
                query: String::new(),
                options: Arc::new(Options::default()),
                view: None,
                header_lines: 0,
                tail: 0,
                excluded: (0, Arc::default()),
                rows: 10,
            }
        }
        /// The final results of the request.
        fn ask(&self, r: &Request) -> Found {
            let number = self.search.submit(r.clone());
            loop {
                let f = self.found.recv_timeout(Duration::from_secs(10)).expect("no results");
                if f.request == number && f.complete {
                    return f;
                }
            }
        }
    }

    fn texts(f: &Found) -> Vec<String> {
        list(f, &f.matches)
    }
    fn list(f: &Found, m: &Results) -> Vec<String> {
        (0..m.len()).map(|i| String::from_utf8_lossy(f.items.text(m.get(i).unwrap())).into_owned()).collect()
    }

    #[test]
    fn header_lines_can_grow_and_shrink() {
        let b = Bench::new();
        let mut r = b.request("seq 6");
        r.header_lines = 2;
        let f = b.ask(&r);
        assert_eq!((texts(&f), f.count), (vec!["3".to_owned(), "4".into(), "5".into(), "6".into()], 4));
        assert_eq!(f.header.iter().map(|h| h.0.clone()).collect::<Vec<_>>(), [b"1", b"2"]);
        r.excluded = (r.load.id, Arc::new(vec![4]));
        r.header_lines = 3;
        assert_eq!(texts(&b.ask(&r)), ["4", "6"]);
        r.header_lines = 0;
        let f = b.ask(&r);
        assert_eq!(texts(&f), ["1", "2", "3", "4", "6"]);
        assert_eq!((f.count, f.header.len()), (6, 0), "excluded items still count");
    }

    #[test]
    fn a_view_changes_what_is_searched() {
        let b = Bench::new();
        let mut r = b.request("printf 'a x\\nb y\\nc x\\n'");
        let view = |t: &str| {
            Some(Arc::new(View { template: Some(Template::parse(t).unwrap()), delimiter: Delimiter::Awk, ansi: false }))
        };
        r.view = view("2");
        r.query = "x".into();
        let f = b.ask(&r);
        assert_eq!(texts(&f), ["x", "x"]);
        assert_eq!(&*f.items.output(f.matches.get(1).unwrap()), b"c x");
        r.view = view("1");
        r.query = "b".into();
        assert_eq!(texts(&b.ask(&r)), ["b"]);
        r.view = None;
        r.query = "y".into();
        assert_eq!(texts(&b.ask(&r)), ["b y"]);
    }

    #[test]
    fn tail_keeps_the_latest() {
        let b = Bench::new();
        let mut r = b.request("seq 100000");
        r.tail = 3;
        r.header_lines = 1;
        let f = b.ask(&r);
        assert_eq!((texts(&f), f.count), (vec!["99998".to_owned(), "99999".into(), "100000".into()], 3));
        assert_eq!(f.header[0].0, b"1");
        assert_eq!(f.matches.get(0), Some(99997), "items keep their indexes");
    }

    #[test]
    fn raw_mode_lists_everything() {
        let b = Bench::new();
        let mut r = b.request("seq 6");
        r.query = "2".into();
        let all = |f: &Found| (0..f.all.len()).map(|n| f.all.get(n).unwrap() + 1).collect::<Vec<_>>();
        let f = b.ask(&r);
        assert_eq!((all(&f), texts(&f)), (vec![1, 2, 3, 4, 5, 6], vec!["2".into()]));
        r.excluded = (r.load.id, Arc::new(vec![5, 1, 2]));
        for tac in [false, true] {
            r.options = Arc::new(Options { tac, ..Options::default() });
            let f = b.ask(&r);
            let mut expected = [1, 2, 3, 4, 5, 6];
            if tac {
                expected.reverse();
            }
            assert_eq!((all(&f), f.count, f.matches.len()), (expected.to_vec(), 6, 0));
            assert!((0..6).all(|n| f.all.rank_of(f.all.get(n).unwrap()) == Some(n)));
            assert_eq!((f.all.get(6), f.all.rank_of(6)), (None, None));
        }
    }

    #[test]
    fn old_items_stay_until_new_ones_arrive() {
        let b = Bench::new();
        let mut r = b.request("seq 3");
        b.ask(&r);
        for (sync, command) in [(false, "sleep 0.5; echo new"), (true, "echo new; sleep 0.5; echo two")] {
            r.load = b.load(command, sync);
            r.query = String::new();
            b.search.submit(r.clone());
            r.query = "e".into();
            let number = b.search.submit(r.clone());
            let mut first = b.found.recv_timeout(Duration::from_secs(5)).unwrap();
            while first.request != number {
                first = b.found.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            assert!(first.load < r.load.id && !first.complete, "{command}");
            let f = b.ask(&r);
            assert_eq!(texts(&f)[0], "new");
            r.query = String::new();
        }
    }
}
