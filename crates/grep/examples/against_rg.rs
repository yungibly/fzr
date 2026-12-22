//! Compares a session with running `rg` for every keystroke: the results, and
//! the time they take. Needs `rg` on the PATH.
//!
//! against_rg [--check] [--budget MB] DIR [QUERY...]
use fzr_core::{Cancel, ChunkBuilder, Pool, Store};
use fzr_grep::{Case, GrepOptions, GrepSession, GrepStats, Lister};
use fzr_walk::WalkOptions;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const QUERIES: &[&str] = &["funcmap", "unsafe fn", "error message", "zzyzx", "e", "Self::new("];
const REGEXES: &[&str] =
    &[r"fn \w+_to_\w+\(", r"impl.*for\s+Vec", "foo|barrier", r"^\s*return$", r"\d{4}-\d\d", r"e\d"];

struct Timing {
    first: Option<Duration>,
    shown: Option<Duration>,
    total: Duration,
}

fn search(s: &GrepSession, q: &str, o: &GrepOptions) -> (Store, GrepStats, Timing) {
    let store = Store::default();
    let start = Instant::now();
    let seen = Mutex::new((None, None));
    let stats = s
        .search(q, o, &store, &Cancel::new(), &|| {
            let mut g = seen.lock().unwrap();
            g.0.get_or_insert_with(|| start.elapsed());
            g.1 = Some(start.elapsed());
        })
        .unwrap();
    let total = start.elapsed();
    let (first, shown) = seen.into_inner().unwrap();
    (store, stats, Timing { first, shown, total })
}

fn rg(dir: &str, q: &str, o: &GrepOptions) -> Command {
    let mut c = Command::new("rg");
    c.args(["--no-config", "--no-heading", "--line-number", "--column", "--color=never"]);
    c.arg(match o.case {
        Case::Smart => "--smart-case",
        Case::Ignore => "--ignore-case",
        Case::Respect => "--case-sensitive",
    });
    if !o.regex {
        c.arg("--fixed-strings");
    }
    if o.word {
        c.arg("--word-regexp");
    }
    c.args(["-e", q, dir]).stderr(Stdio::null());
    c
}

/// Divides `path:line:column:text`. Paths with a colon are not expected.
fn split(line: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let colon = line.iter().enumerate().filter(|(_, b)| **b == b':').nth(2).unwrap().0;
    (line[..colon].to_vec(), line[colon + 1..].to_vec())
}

/// All live items as printed.
fn items(store: &Store) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut v = Vec::new();
    for c in &store.snapshot().chunks {
        v.extend((0..c.len()).filter(|&i| !c.is_dead(i)).map(|i| split(c.output(i))));
    }
    v
}

fn check(s: &GrepSession, dir: &str, q: &str, o: &GrepOptions) -> bool {
    let (store, stats, _) = search(s, q, o);
    let mut ours = items(&store);
    let out = rg(dir, q, o).output().unwrap().stdout;
    let mut theirs: Vec<_> = out
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty() && !l.starts_with(b"WARNING: "))
        .map(|l| split(l.strip_suffix(b"\r").unwrap_or(l)))
        .collect();
    ours.sort_unstable();
    theirs.sort_unstable();
    // Only the shown part of extremely long lines is kept.
    let same = |a: &(Vec<u8>, Vec<u8>), b: &(Vec<u8>, Vec<u8>)| {
        a.0 == b.0 && (a.1 == b.1 || b.1.len() > 64 << 10)
    };
    let good = stats.matches == ours.len()
        && ours.len() == theirs.len()
        && ours.iter().zip(&theirs).all(|(a, b)| same(a, b));
    let flags = format!(
        "{:?}{}{}",
        o.case,
        if o.word { " word" } else { "" },
        if o.regex { " regex" } else { "" }
    );
    println!(
        "{} {q:24} {flags:16} {:>8} {:>8}",
        if good { "ok  " } else { "DIFF" },
        ours.len(),
        theirs.len()
    );
    if !good {
        let first = ours.iter().zip(&theirs).position(|(a, b)| !same(a, b));
        let i = first.unwrap_or(ours.len().min(theirs.len()));
        for (name, v) in [("ours", &ours), ("rg", &theirs)] {
            if let Some((at, text)) = v.get(i) {
                let text = String::from_utf8_lossy(&text[..text.len().min(200)]);
                println!("  {name}: {}:{text}", String::from_utf8_lossy(at));
            }
        }
    }
    good
}

/// The files rg would search, so that differences come from searching.
fn list_by_rg(dir: String) -> Lister {
    Box::new(move |store, _, progress| {
        let out = Command::new("rg").args(["--no-config", "--files", &dir]).output()?;
        let mut paths: Vec<&[u8]> = out.stdout.split(|&b| b == b'\n').collect();
        paths.sort_unstable();
        for some in paths[1..].chunks(4000) {
            let mut b = ChunkBuilder::new();
            some.iter().for_each(|p| b.push(p));
            store.push(b);
            progress();
        }
        Ok(())
    })
}

fn ms(d: Option<Duration>) -> String {
    d.map_or("-".into(), |d| format!("{:.2}", d.as_secs_f64() * 1e3))
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let checking = args.first().is_some_and(|a| a == "--check");
    if checking {
        args.remove(0);
    }
    let mut budget = 4 << 30;
    if args.first().is_some_and(|a| a == "--budget") {
        budget = args[1].parse::<usize>().unwrap() << 20;
        args.drain(..2);
    }
    let dir = args.remove(0);
    let queries: Vec<&str> =
        if args.is_empty() { QUERIES.to_vec() } else { args.iter().map(|s| &**s).collect() };

    let begin = Instant::now();
    let session = if checking {
        GrepSession::with_list(list_by_rg(dir.clone()), false, Pool::new(0), budget)
    } else {
        let walk = WalkOptions {
            roots: vec![dir.clone().into()],
            hidden: false,
            follow: false,
            ignore_files: true,
            skip: Vec::new(),
            ..WalkOptions::default()
        };
        GrepSession::new(walk, Pool::new(0), budget)
    };
    let created = begin.elapsed();
    let (_, stats, t) = search(&session, queries[0], &GrepOptions::default());
    println!(
        "cold: {:?} until the session exists, then {} ms to the first and {} ms to the last of {} \
         matches in {} files",
        created,
        ms(t.first),
        ms(t.shown),
        stats.matches,
        stats.files
    );
    while !session.is_loaded() {
        std::thread::sleep(Duration::from_millis(1));
    }
    println!("all loaded after {:?}, {} MB", begin.elapsed(), session.memory() >> 20);

    let literal = GrepOptions::default();
    let regex = GrepOptions { regex: true, ..GrepOptions::default() };
    if checking {
        session.set_max_items(usize::MAX);
        let mut good = true;
        for q in &queries {
            for case in [Case::Smart, Case::Ignore, Case::Respect] {
                for word in [false, true] {
                    good &=
                        check(&session, &dir, q, &GrepOptions { case, word, ..literal.clone() });
                }
            }
            good &= check(&session, &dir, &regex_escape(q), &regex);
        }
        for q in REGEXES {
            good &= check(&session, &dir, q, &regex);
            good &= check(&session, &dir, q, &GrepOptions { word: true, ..regex.clone() });
        }
        std::process::exit(!good as i32);
    }

    println!(
        "{:26} {:>9} {:>8} {:>8} {:>8} | {:>8}",
        "query", "matches", "first", "all", "checked", "rg"
    );
    let cases = queries.iter().map(|q| (*q, &literal)).chain(REGEXES.iter().map(|q| (*q, &regex)));
    for (q, o) in cases {
        for (end, _) in q.char_indices().skip(1).chain([(q.len(), ' ')]) {
            let typed = &q[..end];
            let probe = GrepOptions { regex: o.regex, ..GrepOptions::default() };
            if o.regex
                && session
                    .search(typed, &probe, &Store::default(), &pre_cancelled(), &|| ())
                    .is_err()
            {
                println!("{typed:26} (not a regex yet)");
                continue;
            }
            let (store, stats, t) = search(&session, typed, o);
            drop(store);
            let begin = Instant::now();
            rg(&dir, typed, o).stdout(Stdio::null()).status().unwrap();
            let theirs = begin.elapsed();
            println!(
                "{typed:26} {:>9} {:>8} {:>8} {:>8} | {:>8}",
                format!("{}{}", stats.matches, if stats.limited { "+" } else { "" }),
                ms(t.first),
                ms(t.shown),
                ms(Some(t.total)),
                ms(Some(theirs))
            );
        }
    }
}

fn pre_cancelled() -> Cancel {
    let c = Cancel::new();
    c.cancel();
    c
}

fn regex_escape(q: &str) -> String {
    q.chars()
        .flat_map(|c| (!c.is_alphanumeric() && c != ' ').then_some('\\').into_iter().chain([c]))
        .collect()
}
