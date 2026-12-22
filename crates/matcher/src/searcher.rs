//! Runs queries over a growing list of items and remembers what it found.
use crate::chunk::{self, Part, View, Worker};
use crate::query::{Config, Query};
use crate::rank::{self, Histogram, Key, Matches};
use crate::results::{HEAD, Order, Results};
use crate::Options;
use fzr_core::{Cancel, Chunk, Pool, Snapshot};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Memory that matches of earlier queries may take up.
const MATCHES_LIMIT: usize = 64 << 20;
/// How many queries are remembered. Each search looks through all of them.
const SEEN_LIMIT: usize = 64;
/// Memory that the fields selected by `--nth` may take up. Chunks beyond it
/// are split anew for each query.
const VIEWS_LIMIT: usize = 512 << 20;

pub struct Searcher {
    config: Arc<Config>,
    pool: Arc<Pool>,
    workers: Vec<Mutex<(Worker, Histogram)>>,
    /// The chunks everything below is about.
    chunks: Vec<Arc<Chunk>>,
    views: Vec<OnceLock<View>>,
    views_size: AtomicUsize,
    /// Earlier queries, the most recent one last.
    seen: Vec<Seen>,
    /// The query that `positions` was last asked about.
    highlighted: Mutex<Option<(String, Arc<Query>)>>,
}

/// What is known about a query.
struct Seen {
    query: Arc<Query>,
    /// By chunk. Missing where the search was cancelled, or has not been.
    parts: Vec<Option<Arc<Part>>>,
    /// Covers all of `parts`.
    scores: Arc<Histogram>,
    /// The best matches among the first `ranked` chunks.
    head: Vec<Key>,
    ranked: usize,
    /// Results for exactly the current chunks.
    results: Option<Arc<Results>>,
}

impl Seen {
    fn bytes(&self) -> usize {
        self.parts.iter().flatten().map(|p| p.bytes()).sum()
    }

    fn drop_front(&mut self, chunks: usize) {
        let scores = Arc::make_mut(&mut self.scores);
        let chunks = chunks.min(self.parts.len());
        self.parts.drain(..chunks).flatten().for_each(|p| scores.remove(&p));
        self.rank_anew();
    }

    fn rank_anew(&mut self) {
        (self.head, self.ranked, self.results) = (Vec::new(), 0, None);
    }
}

impl Searcher {
    pub fn new(opts: Options, pool: Arc<Pool>) -> Searcher {
        Searcher {
            config: Arc::new(Config::new(opts)),
            workers: (0..pool.threads()).map(|_| Mutex::default()).collect(),
            pool,
            chunks: Vec::new(),
            views: Vec::new(),
            views_size: AtomicUsize::new(0),
            seen: Vec::new(),
            highlighted: Mutex::new(None),
        }
    }

    /// Changes the options, for instance to sort or not to sort.
    pub fn set_options(&mut self, opts: Options) {
        *self = Searcher::new(opts, self.pool.clone());
    }

    /// Finds the items that match `query`. Returns `None` if cancelled.
    /// Repeated calls reuse earlier work: chunks already searched for this
    /// query, and the matches of any query that this one narrows.
    pub fn search(&mut self, items: &Snapshot, query: &str, cancel: &Cancel) -> Option<Arc<Results>> {
        self.follow(items);
        if cancel.is_cancelled() {
            return None;
        }
        let query = Arc::new(Query::new(&self.config, query));
        if query.pattern.is_empty() {
            let parts = self.chunks.iter().map(|c| alive(c)).collect();
            let results = Results::original(query, self.pool.clone(), self.chunks.clone(), parts);
            return Some(Arc::new(results));
        }
        let mut seen = match self.seen.iter().position(|s| s.query.pattern == query.pattern) {
            Some(i) => self.seen.remove(i),
            None => Seen {
                query,
                parts: Vec::new(),
                scores: Arc::default(),
                head: Vec::new(),
                ranked: 0,
                results: None,
            },
        };
        let found = self.update(&mut seen, cancel);
        self.seen.iter_mut().for_each(|s| s.results = None);
        self.seen.push(seen);
        self.forget();
        found
    }

    /// Byte ranges of `text` to highlight, sorted and disjoint.
    pub fn positions(&self, query: &str, text: &[u8]) -> Vec<(u32, u32)> {
        let mut last = self.highlighted.lock().unwrap();
        if last.as_ref().is_none_or(|(q, _)| q != query) {
            *last = Some((query.into(), Arc::new(Query::new(&self.config, query))));
        }
        let query = last.as_ref().unwrap().1.clone();
        drop(last);
        query.positions(text)
    }

    /// Notes which chunks there are now. What is known about chunks that are
    /// still there is kept if only leading ones have gone and new ones come
    /// after them.
    fn follow(&mut self, items: &Snapshot) {
        let first = |c: &Arc<Chunk>| items.chunks.first().is_some_and(|f| Arc::ptr_eq(c, f));
        let gone = self.chunks.iter().position(first).unwrap_or(self.chunks.len());
        let kept = &self.chunks[gone..];
        let continues = kept.len() <= items.chunks.len()
            && kept.iter().zip(&items.chunks).all(|(a, b)| Arc::ptr_eq(a, b));
        let gone = if continues { gone } else { self.chunks.len() };
        if gone == self.chunks.len() {
            self.seen.clear();
        }
        if gone > 0 {
            self.chunks.drain(..gone);
            let views = self.views.drain(..gone).filter_map(|v| v.into_inner());
            *self.views_size.get_mut() -= views.map(|v| v.bytes()).sum::<usize>();
            self.seen.iter_mut().for_each(|s| s.drop_front(gone));
        }
        self.chunks.extend_from_slice(&items.chunks[self.chunks.len()..]);
        self.views.resize_with(self.chunks.len(), OnceLock::new);
    }

    /// Drops the oldest matches until the rest fits into the limit.
    fn forget(&mut self) {
        let mut size = 0;
        let latest = self.seen.len() - 1;
        let keep = self.seen.iter().enumerate().rev().take_while(|(i, s)| {
            size += s.bytes();
            size <= MATCHES_LIMIT && latest - i < SEEN_LIMIT || *i == latest
        });
        let keep = keep.count();
        self.seen.drain(..self.seen.len() - keep);
    }

    /// Searches the chunks that `seen` does not cover yet.
    fn update(&self, seen: &mut Seen, cancel: &Cancel) -> Option<Arc<Results>> {
        seen.parts.resize(self.chunks.len(), None);
        let stale = |c: &usize| {
            seen.parts[*c].as_ref().is_none_or(|p| p.dead != self.chunks[*c].dead_count())
        };
        let todo: Vec<usize> = (0..self.chunks.len()).filter(stale).collect();
        if todo.is_empty()
            && let Some(results) = &seen.results
            && results.chunks.len() == self.chunks.len()
        {
            return Some(results.clone());
        }
        let found = self.run(seen, &todo, cancel);
        let mut scores = std::mem::take(Arc::make_mut(&mut seen.scores));
        for w in &self.workers {
            let new = &mut w.lock().unwrap().1;
            scores.merge(new);
            new.clear();
        }
        for (c, part) in todo.iter().zip(found) {
            if let Some(part) = part.into_inner()
                && let Some(old) = seen.parts[*c].replace(part)
            {
                // Killed items were counted, and may be in the head.
                scores.remove(&old);
                seen.rank_anew();
            }
        }
        seen.scores = Arc::new(scores);
        if cancel.is_cancelled() || seen.parts.iter().any(|p| p.is_none()) {
            return None;
        }
        let (query, pool) = (seen.query.clone(), self.pool.clone());
        let results = if query.is_ranked() {
            let parts: Vec<Arc<Part>> = seen.parts.iter().flatten().cloned().collect();
            let m = Matches { query: &query, chunks: &self.chunks, parts: &parts, views: &self.views };
            let ranked = seen.ranked;
            let done = |c| c < ranked;
            seen.head = rank::best(&m, &seen.head, &done, &seen.scores, HEAD, &pool, cancel)?;
            seen.ranked = parts.len();
            Results {
                len: parts.iter().map(|p| p.count as usize).sum(),
                order: Order::Ranked {
                    parts,
                    scores: seen.scores.clone(),
                    head: seen.head.clone(),
                    more: OnceLock::new(),
                    all: OnceLock::new(),
                },
                query,
                pool,
                chunks: self.chunks.clone(),
            }
        } else {
            Results::original(query, pool, self.chunks.clone(), seen.parts.clone())
        };
        seen.results = Some(Arc::new(results));
        seen.results.clone()
    }

    /// Computes the parts of `seen` for the chunks in `todo`, except those
    /// that are not reached before the search is cancelled.
    fn run(&self, seen: &Seen, todo: &[usize], cancel: &Cancel) -> Vec<OnceLock<Arc<Part>>> {
        let query = &seen.query;
        // Queries whose matches include all of this one's.
        let wider: Vec<&Seen> =
            self.seen.iter().filter(|s| query.pattern.narrows(&s.query.pattern)).collect();
        // Queries that consist of one of this one's sets.
        let sets: Vec<Option<&Seen>> = if query.sets.len() > 1 && query.is_ranked() {
            let alone = |set| {
                self.seen.iter().find(move |s| std::slice::from_ref(set) == &s.query.pattern.sets[..])
            };
            query.pattern.sets.iter().map(alone).collect()
        } else {
            Vec::new()
        };
        fn part(s: &Seen, c: usize) -> Option<&Part> {
            s.parts.get(c)?.as_deref()
        }
        let found: Vec<OnceLock<Arc<Part>>> = todo.iter().map(|_| OnceLock::new()).collect();
        self.pool.run(todo.len(), |worker, t| {
            if cancel.is_cancelled() {
                return;
            }
            let (worker, scores) = &mut *self.workers[worker].lock().unwrap();
            let c = todo[t];
            let chunk = &*self.chunks[c];
            let new = if let Some(old) = part(seen, c) {
                Some(old.without_dead(chunk))
            } else {
                let base = wider.iter().filter_map(|s| part(s, c)).min_by_key(|p| p.count);
                let known: Vec<_> =
                    sets.iter().map(|s| part((*s)?, c).filter(|p| !p.inexact)).collect();
                self.with_view(c, query, cancel, |view| {
                    chunk::search(query, chunk, view, base, &known, worker, cancel)
                })
            };
            if let Some(new) = new {
                scores.add(&new);
                let _ = found[t].set(Arc::new(new));
            }
        });
        found
    }

    /// Calls `f` with what there is to know about a chunk, unless cancelled.
    fn with_view<R>(
        &self,
        c: usize,
        query: &Query,
        cancel: &Cancel,
        f: impl FnOnce(&View) -> Option<R>,
    ) -> Option<R> {
        if let Some(view) = self.views[c].get() {
            return f(view);
        }
        let view = View::new(&self.chunks[c], query, cancel)?;
        let size = view.bytes();
        if self.views_size.fetch_add(size, Ordering::Relaxed) + size > VIEWS_LIMIT {
            self.views_size.fetch_sub(size, Ordering::Relaxed);
            return f(&view);
        }
        f(self.views[c].get_or_init(|| view))
    }
}

/// The items of a chunk that have not been killed, or `None` for all of them.
fn alive(chunk: &Chunk) -> Option<Arc<Part>> {
    let dead = chunk.dead_count();
    if dead == 0 {
        return None;
    }
    let mut bits = vec![0u64; chunk.len().div_ceil(64)];
    (0..chunk.len()).filter(|&i| !chunk.is_dead(i)).for_each(|i| bits[i / 64] |= 1 << (i % 64));
    Some(Arc::new(Part {
        count: bits.iter().map(|w| w.count_ones()).sum(),
        bits: bits.into(),
        dead,
        ..Part::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fzr_core::{ChunkBuilder, Store};

    fn search(s: &mut Searcher, items: &Snapshot, query: &str) -> usize {
        s.search(items, query, &Cancel::new()).unwrap().len()
    }

    fn store(chunks: usize) -> Arc<Store> {
        let store = Store::new();
        for c in 0..chunks {
            let mut b = ChunkBuilder::new();
            (0..100).for_each(|i| b.push(format!("{c}/{i}").as_bytes()));
            store.push(b);
        }
        store
    }

    #[test]
    fn forgets_old_queries() {
        let items = store(2).snapshot();
        let mut s = Searcher::new(Options::default(), Pool::new(1));
        (0..500).for_each(|i| _ = search(&mut s, &items, &i.to_string()));
        assert_eq!(s.seen.len(), SEEN_LIMIT);
        assert_eq!(s.seen.last().unwrap().query.pattern, Query::new(&s.config, "499").pattern);
    }

    /// Items that go away at the front, or are killed, do not cause the rest
    /// to be searched again.
    #[test]
    fn keeps_what_is_still_there() {
        let store = store(4);
        let mut items = store.snapshot();
        let mut s = Searcher::new(Options::default(), Pool::new(2));
        assert_eq!(search(&mut s, &items, "1"), 100 + 3 * 19);
        let parts = s.seen[0].parts.clone();
        let same = |s: &Searcher| -> Vec<bool> {
            let now = &s.seen[0].parts;
            now.iter().zip(&parts[4 - now.len()..]).map(|(a, b)| {
                Arc::ptr_eq(a.as_ref().unwrap(), b.as_ref().unwrap())
            }).collect()
        };
        items.chunks.remove(0);
        items.chunks[1].kill(1);
        assert_eq!(search(&mut s, &items, "1"), 100 + 19 + 18);
        assert_eq!(same(&s), [true, false, true]);
        items.chunks.drain(..2);
        assert_eq!(search(&mut s, &items, "1"), 19);
        assert_eq!(same(&s), [true]);
        assert_eq!(s.views.len(), 1);
        let kept: usize = s.views.iter().filter_map(|v| v.get()).map(|v| v.bytes()).sum();
        assert_eq!(*s.views_size.get_mut(), kept);
        items.chunks.clear();
        assert_eq!((search(&mut s, &items, "1"), *s.views_size.get_mut()), (0, 0));
    }
}
