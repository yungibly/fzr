//! Times searches over a file of lines.
//!
//!     bench FILE [queries|options|typing|growing|cancelling]
//!     bench FILE -q QUERY...
//!
//! `THREADS` in the environment sets the number of threads.
use fzr_core::ingest::{IngestOptions, read_fd};
use fzr_core::{Cancel, Pool, Snapshot, Store};
use fzr_matcher::fields::parse_ranges;
use fzr_matcher::{Criterion, Delimiter, Options, Scheme, Searcher};
use std::os::fd::AsFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn best_of(runs: usize, mut f: impl FnMut() -> f64) -> f64 {
    (0..runs).map(|_| f()).fold(f64::MAX, f64::min)
}

/// Times a query run by a new `Searcher`, by one that has run others before,
/// and sorting all it finds.
fn report(name: &str, opts: &Options, items: &Snapshot, pool: &Arc<Pool>, query: &str) {
    let cancel = Cancel::new();
    let mut found = 0;
    let new = || Searcher::new(opts.clone(), pool.clone());
    let mut search = |mut s: Searcher| {
        let t = Instant::now();
        found = s.search(items, query, &cancel).unwrap().len();
        ms(t)
    };
    let first = best_of(5, || search(new()));
    let later = best_of(7, || {
        let mut s = new();
        for other in ["9o", "eoaiu", "'~", "é"] {
            s.search(items, other, &cancel);
        }
        search(s)
    });
    // Sorting happens once per result, so each run needs a new one.
    let sort = best_of(3, || {
        let r = new().search(items, query, &cancel).unwrap();
        let t = Instant::now();
        let mut n = 0u64;
        r.write_sorted(&mut |i| n += i as u64);
        std::hint::black_box(n);
        ms(t)
    });
    println!("{name:<32}{found:>9}{first:>10.2}{later:>10.2}{sort:>10.2}");
}

/// How long a search goes on after it was cancelled, at moments spread evenly
/// over the time it takes.
fn cancelling(opts: &Options, items: &Snapshot, pool: &Arc<Pool>, query: &str) {
    let search = |s: &mut Searcher| s.search(items, query, &Cancel::new()).unwrap().len();
    let mut found = 0;
    let all = best_of(3, || {
        let t = Instant::now();
        found = search(&mut Searcher::new(opts.clone(), pool.clone()));
        ms(t)
    });
    let mut late = Vec::new();
    for i in 0..100 {
        let mut s = Searcher::new(opts.clone(), pool.clone());
        let cancel = Cancel::new();
        std::thread::scope(|scope| {
            let stopped = scope.spawn(|| {
                std::thread::sleep(Duration::from_secs_f64(all / 1e3 * i as f64 / 100.0));
                cancel.cancel();
                Instant::now()
            });
            let results = s.search(items, query, &cancel);
            let end = Instant::now();
            let stopped = stopped.join().unwrap();
            if results.is_none() {
                late.push(end.saturating_duration_since(stopped).as_secs_f64() * 1e3);
            }
        });
        assert_eq!(search(&mut s), found, "wrong results after a cancelled search");
    }
    late.sort_by(f64::total_cmp);
    let n = late.len();
    println!(
        "{:<8}{query:<22}{all:>8.1} ms; cancelled {n} times, late by {:.2} ms (median), {:.2} ms (90%), {:.2} ms (most)",
        format!("{:?}", opts.scheme), late[n / 2], late[n * 9 / 10], late[n - 1]
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let file = args.next().expect("usage: bench FILE [WHAT]");
    let what = args.next().unwrap_or("queries".into());
    let queries: Vec<String> = args.collect();
    let pool = Pool::new(std::env::var("THREADS").map_or(0, |n| n.parse().unwrap()));
    let store = Store::new();
    let input = std::fs::File::open(&file).expect("cannot open the file");
    read_fd(input.as_fd(), &store, &IngestOptions::default(), &pool, &Cancel::new(), &|| ())
        .expect("cannot read the file");
    let items = store.snapshot();
    println!("{file}: {} items, {} chunks, {} threads", items.total, items.chunks.len(), pool.threads());
    let opts = Options::default();
    let path = Options {
        scheme: Scheme::Path,
        tiebreak: Criterion::defaults(Scheme::Path),
        ..opts.clone()
    };
    let title = || println!("{:<32}{:>9}{:>10}{:>10}{:>10}", "query", "matches", "first ms", "later ms", "sort ms");
    match &what[..] {
        "-q" => {
            title();
            for q in &queries {
                report(q, &opts, &items, &pool, q);
                report(&format!("path: {q}"), &path, &items, &pool, q);
            }
        }
        "queries" => {
            title();
            for q in ["", "a", "src", "chrbrowsui", "webkitlayouttest", "'a", "'e", "'src", "'test",
                      "'content/browser", "^chromium", "^linux/drivers", ".c$", "test.html$", "'render'",
                      "!test", "!src !test", "src test", "src !test .cc$", "browser render frame",
                      "'src 'test", "net | gpu", "zzzzqqq", "'zzzzqqq", "é"] {
                report(q, &opts, &items, &pool, q);
            }
        }
        "options" => {
            title();
            for q in ["a", "src", "chrbrowsui", "webkitlayouttest", "'test", "src test"] {
                report(&format!("path: {q}"), &path, &items, &pool, q);
            }
            let tiebreak = Criterion::parse_list("begin,end,chunk").unwrap();
            report("begin,end,chunk: src", &Options { tiebreak, ..opts.clone() }, &items, &pool, "src");
            let v1 = Options { algo_v1: true, ..opts.clone() };
            report("v1: src", &v1, &items, &pool, "src");
            let delimiter = Delimiter::parse("/");
            let nth = Options { nth: parse_ranges("-1").unwrap(), delimiter, ..opts };
            for q in ["test", "^index", "test $"] {
                report(&format!("nth -1: {q}"), &nth, &items, &pool, q);
            }
        }
        // Types a query, then takes it back, with one Searcher.
        "typing" => {
            for full in ["webkitlayouttest", "src test browser", "'content !test .cc$"] {
                for opts in [&opts, &path] {
                    let mut s = Searcher::new(opts.clone(), pool.clone());
                    let mut line = String::new();
                    let ends = (1..=full.len()).chain((1..full.len()).rev());
                    for (i, end) in ends.enumerate() {
                        if i == full.len() {
                            line.push_str(" |");
                        }
                        let t = Instant::now();
                        s.search(&items, &full[..end], &Cancel::new()).unwrap();
                        line.push_str(&format!(" {:.1}", ms(t)));
                    }
                    println!("typing {full:?} {:?}:{line}", opts.scheme);
                }
            }
        }
        "cancelling" => {
            for q in ["a", "src", "webkitlayouttest", "'test", "src test"] {
                cancelling(&opts, &items, &pool, q);
                cancelling(&path, &items, &pool, q);
            }
        }
        // The same query while the list grows by one chunk at a time.
        "growing" => {
            let mut s = Searcher::new(opts, pool);
            let mut growing = Snapshot { chunks: Vec::new(), ..items.clone() };
            let t = Instant::now();
            for c in &items.chunks {
                growing.chunks.push(c.clone());
                growing.total = c.base() + c.len() as u32;
                s.search(&growing, "'src", &Cancel::new()).unwrap();
            }
            println!("\"'src\" after each of {} chunks: {:.1} ms in total", items.chunks.len(), ms(t));
        }
        _ => panic!("cannot measure {what:?}"),
    }
}
