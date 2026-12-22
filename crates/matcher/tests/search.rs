//! What a `Searcher` remembers must never show in its results: they are
//! compared with those of a new one, over random sequences of queries.
use fzr_core::{Cancel, ChunkBuilder, Pool, Snapshot, Store};
use fzr_matcher::fields::parse_ranges;
use fzr_matcher::{Case, Criterion, Delimiter, Options, Results, Scheme, Searcher};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        ((self.0 >> 33) as usize) % n
    }
    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.below(from.len())]
    }
}

const PIECES: &[&str] =
    &["a", "b", "c", "ab", "foo", "Foo", "bar", "test", "/", "/", "\\", "_", "-", ".", " ", "1", "é", "日", "ⅳ", "Ⅳ"];

fn line(r: &mut Rng) -> String {
    let n = r.below(12);
    // Mostly ASCII, as people's files are.
    let pieces = if r.below(5) == 0 { PIECES } else { &PIECES[..16] };
    (0..n).map(|_| r.pick(pieces)).collect()
}

fn push(store: &Store, r: &mut Rng, n: usize) {
    let mut b = ChunkBuilder::new();
    (0..n).for_each(|_| b.push(line(r).as_bytes()));
    store.push(b);
}

fn options(r: &mut Rng) -> Options {
    let scheme = [Scheme::Default, Scheme::Path, Scheme::History][r.below(3)];
    let mut opts = Options {
        scheme,
        tiebreak: Criterion::defaults(scheme),
        exact: r.below(8) == 0,
        extended: r.below(8) != 0,
        literal: r.below(8) == 0,
        algo_v1: r.below(8) == 0,
        sort: r.below(8) != 0,
        tac: r.below(4) == 0,
        case: [Case::Smart, Case::Smart, Case::Ignore, Case::Respect][r.below(4)],
        ..Options::default()
    };
    if r.below(3) == 0 {
        opts.tiebreak = Criterion::parse_list(r.pick(&["chunk,begin,end", "end", "begin,length", "pathname", "index"])).unwrap();
    }
    if r.below(4) == 0 {
        opts.nth = parse_ranges(r.pick(&["1", "2..", "-1", "2,1"])).unwrap();
        opts.delimiter = Delimiter::parse(r.pick(&["/", "_", "[/.]"]));
    }
    opts
}

/// Checks that all ways to read the results agree, and returns the order.
fn read(results: &Results, items: &Snapshot, r: &mut Rng) -> Vec<u32> {
    let mut first = Vec::new();
    // Before anything is sorted in full.
    for rank in 0..results.len().min(700) {
        first.push(results.get(rank).unwrap());
    }
    let mut order = Vec::new();
    results.write_sorted(&mut |i| order.push(i));
    assert_eq!(first, order[..first.len()]);
    assert_eq!(order.len(), results.len());
    assert_eq!(results.is_empty(), order.is_empty());
    assert_eq!(results.get(order.len()), None);
    for _ in 0..5.min(order.len()) {
        let rank = r.below(order.len());
        assert_eq!(results.get(rank), Some(order[rank]));
        assert_eq!(results.rank_of(order[rank]), Some(rank));
    }
    let mut is_match = vec![false; items.total as usize];
    order.iter().for_each(|&i| is_match[i as usize] = true);
    for i in 0..items.total {
        assert_eq!(results.contains(i), is_match[i as usize]);
        assert!(is_match[i as usize] || results.rank_of(i).is_none());
    }
    assert!(!results.contains(items.total));
    order
}

/// What is in the store, except for some leading chunks: the way `--tail`
/// takes items away.
fn snapshot(store: &Store, gone: usize) -> Snapshot {
    let mut items = store.snapshot();
    items.chunks.drain(..gone.min(items.chunks.len()));
    items
}

#[test]
fn history_does_not_matter() {
    let mut r = Rng(3);
    let pool = Pool::new(3);
    let mut matches = 0;
    for _ in 0..60 {
        let store = Store::new();
        (0..r.below(4)).for_each(|_| push(&store, &mut r, 300));
        let mut opts = options(&mut r);
        let mut searcher = Searcher::new(opts.clone(), pool.clone());
        let mut query = String::new();
        let mut gone = 0;
        for _ in 0..40 {
            match r.below(26) {
                // Type, delete, or start anew.
                0..=9 => query += r.pick(&["a", "b", "o", "f", "F", "t", "/", " ", " ", "'", "^", "$", " | ", "!", "é", "ⅳ", "1"]),
                10..=14 => _ = query.pop(),
                15 => query = line(&mut r),
                16 => query = format!("{} {query}", r.pick(&["a", "'b", "!foo", "^a"])),
                17..=19 => {
                    let n = [1, 64, 200, 1000][r.below(4)];
                    push(&store, &mut r, n);
                }
                20 | 21 => {
                    // Kill some items.
                    let items = snapshot(&store, gone);
                    for _ in 0..r.below(20).min(items.chunks.len() * 20) {
                        let c = &items.chunks[r.below(items.chunks.len())];
                        c.kill(r.below(c.len()));
                    }
                }
                22 => {
                    store.clear();
                    gone = 0;
                }
                23 | 24 => gone += r.below(2),
                _ => {
                    // Interrupted before or while it runs.
                    let cancel = Cancel::new();
                    if r.below(2) == 0 {
                        cancel.cancel();
                        assert!(searcher.search(&snapshot(&store, gone), &query, &cancel).is_none());
                    } else {
                        let delay = Duration::from_micros(r.below(300) as u64);
                        std::thread::scope(|s| {
                            s.spawn(|| {
                                std::thread::sleep(delay);
                                cancel.cancel();
                            });
                            searcher.search(&snapshot(&store, gone), &query, &cancel);
                        });
                    }
                    if r.below(4) == 0 {
                        opts = options(&mut r);
                        searcher.set_options(opts.clone());
                    }
                }
            }
            let items = snapshot(&store, gone);
            let results = searcher.search(&items, &query, &Cancel::new()).unwrap();
            let fresh = Searcher::new(opts.clone(), pool.clone())
                .search(&items, &query, &Cancel::new())
                .unwrap();
            let order = read(&results, &items, &mut r);
            assert_eq!(order, read(&fresh, &items, &mut r), "{query:?} {opts:?}");
            let alive = |&i: &u32| {
                let (c, i) = items.locate(i);
                !c.is_dead(i)
            };
            assert!(order.iter().all(alive));
            matches += order.len();
        }
    }
    assert!(matches > 100_000, "{matches}");
}

/// Two items per rank up to the point where everything has to be sorted.
#[test]
fn deep_ranks() {
    let store = Store::new();
    let mut r = Rng(5);
    for _ in 0..8 {
        push(&store, &mut r, 8000);
    }
    let items = store.snapshot();
    for tac in [false, true] {
        for scheme in [Scheme::Default, Scheme::Path, Scheme::History] {
            let opts = Options { tac, scheme, tiebreak: Criterion::defaults(scheme), ..Options::default() };
            let mut searcher = Searcher::new(opts, Pool::new(2));
            let ranks = [0, 511, 512, 5000, 16383, 16384, 20000];
            let results = searcher.search(&items, "a", &Cancel::new()).unwrap();
            let early = ranks.map(|n| results.get(n));
            let mut order = Vec::new();
            results.write_sorted(&mut |i| order.push(i));
            assert_eq!(early, ranks.map(|n| Some(order[n])));
        }
    }
}

#[test]
fn empty_query_and_no_items() {
    let store = Store::new();
    for tac in [false, true] {
        let opts = Options { tac, ..Options::default() };
        let mut searcher = Searcher::new(opts, Pool::new(1));
        for query in ["", "a", "!a", "   "] {
            let results = searcher.search(&store.snapshot(), query, &Cancel::new()).unwrap();
            assert_eq!((results.len(), results.get(0), results.contains(0)), (0, None, false));
            assert_eq!(results.rank_of(0), None);
        }
    }
    let mut b = ChunkBuilder::new();
    ["b", "", "a"].iter().for_each(|l| b.push(l.as_bytes()));
    store.push(b);
    let mut searcher = Searcher::new(Options::default(), Pool::new(1));
    let mut all = |query| read(&searcher.search(&store.snapshot(), query, &Cancel::new()).unwrap(), &store.snapshot(), &mut Rng(1));
    assert_eq!(all(""), [0, 1, 2]);
    assert_eq!(all("!a"), [0, 1]);
    assert_eq!(all("!a !b"), [1]);
}

/// Results stay as they were while the searcher and the list move on.
#[test]
fn results_are_independent() {
    let store = Store::new();
    let mut r = Rng(9);
    push(&store, &mut r, 3000);
    let items = store.snapshot();
    let mut searcher = Searcher::new(Options::default(), Pool::new(2));
    let old = searcher.search(&items, "a", &Cancel::new()).unwrap();
    let len = old.len();
    push(&store, &mut r, 3000);
    let new = searcher.search(&store.snapshot(), "a", &Cancel::new()).unwrap();
    store.clear();
    searcher.search(&store.snapshot(), "b", &Cancel::new()).unwrap();
    drop(searcher);
    assert!(new.len() > len && old.len() == len);
    assert_eq!(read(&old, &items, &mut r).len(), len);
    // The same query on the same items is answered from memory.
    let mut searcher = Searcher::new(Options::default(), Pool::new(2));
    let first = searcher.search(&items, "a", &Cancel::new()).unwrap();
    let second = searcher.search(&items, "a", &Cancel::new()).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
}

/// A generous bound; `examples/bench` measures the real delay.
#[test]
fn cancelling_is_quick() {
    let store = Store::new();
    let mut r = Rng(11);
    let long: String = (0..60_000).map(|_| r.pick(PIECES)).collect();
    for _ in 0..100 {
        let mut b = ChunkBuilder::new();
        (0..2).for_each(|_| b.push(long.as_bytes()));
        store.push(b);
    }
    let items = store.snapshot();
    let nth = Options { nth: parse_ranges("2..").unwrap(), ..Options::default() };
    let v1 = Options { tiebreak: Criterion::parse_list("chunk").unwrap(), ..Options::default() };
    for opts in [Options::default(), nth, v1] {
        let mut searcher = Searcher::new(opts, Pool::new(2));
        let cancel = Cancel::new();
        let late = std::thread::scope(|s| {
            let stopped = s.spawn(|| {
                std::thread::sleep(Duration::from_millis(5));
                cancel.cancel();
                Instant::now()
            });
            let found = searcher.search(&items, "foobarfootestbarfoo", &cancel);
            let end = Instant::now();
            found.map_or(end - stopped.join().unwrap(), |_| Duration::ZERO)
        });
        assert!(late < Duration::from_millis(100), "{late:?}");
    }
}

/// Items over fzf's limit of 102,400 cells get the score of the first match in
/// the direction of the search, not of the best. The orders are fzf's.
#[test]
fn long_items_score_by_other_rules() {
    let long = |n: usize| format!("x{}x", "a".repeat(n - 2));
    let store = Store::new();
    let mut b = ChunkBuilder::new();
    [long(102_401), long(102_400), "a_x".into()].iter().for_each(|l| b.push(l.as_bytes()));
    store.push(b);
    let items = store.snapshot();
    for (tiebreak, exact, want) in [
        ("end", false, [1, 2, 0]),
        ("pathname", false, [1, 2, 0]),
        ("length", false, [0, 1, 2]),
        ("end", true, [0, 1, 2]),
    ] {
        for scheme in [Scheme::Default, Scheme::Path] {
            let tiebreak = Criterion::parse_list(tiebreak).unwrap();
            let opts = Options { tiebreak, exact, scheme, ..Options::default() };
            for query in ["x", "x | y", "x x", "!y x"] {
                let results = Searcher::new(opts.clone(), Pool::new(1))
                    .search(&items, query, &Cancel::new())
                    .unwrap();
                assert_eq!(read(&results, &items, &mut Rng(1)), want, "{query:?} {opts:?}");
            }
        }
    }
}
