//! Sessions over real files, compared with a plain reading of those files.
use fzr_core::{Attr, Cancel, ChunkBuilder, Color, Pool, Store};
use fzr_grep::{Case, GrepError, GrepOptions, GrepSession, GrepStats};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const PLENTY: usize = 1 << 30;

/// A directory of files that is removed again.
struct Tree {
    dir: PathBuf,
    files: BTreeMap<String, Vec<u8>>,
}

impl Tree {
    fn new() -> Tree {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir =
            Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("grep-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Tree { dir, files: BTreeMap::new() }
    }
    fn with(files: &[(&str, &[u8])]) -> Tree {
        let mut t = Tree::new();
        files.iter().for_each(|(name, text)| t.write(name, text));
        t
    }
    fn write(&mut self, name: &str, text: &[u8]) {
        std::fs::write(self.dir.join(name), text).unwrap();
        self.files.insert(name.into(), text.into());
    }
    fn path(&self, name: &str) -> String {
        self.dir.join(name).to_str().unwrap().into()
    }
    fn session(&self, budget: usize) -> GrepSession {
        let dir = self.dir.clone();
        let list = move |store: &Store, _: &Cancel, progress: &(dyn Fn() + Sync)| {
            let mut paths: Vec<PathBuf> =
                std::fs::read_dir(&dir)?.map(|e| e.unwrap().path()).collect();
            paths.sort_unstable();
            for some in paths.chunks(7) {
                let mut b = ChunkBuilder::new();
                some.iter().for_each(|p| b.push(p.to_str().unwrap().as_bytes()));
                store.push(b);
                progress();
            }
            Ok(())
        };
        GrepSession::with_list(Box::new(list), false, Pool::new(4), budget)
    }
    /// `name:line:column:text` of every line that contains `query`.
    fn expect(&self, query: &str, ignore_case: bool) -> Vec<String> {
        let fold = |s: &str| if ignore_case { s.to_ascii_lowercase() } else { s.to_string() };
        let mut out = Vec::new();
        for (name, text) in &self.files {
            for (i, line) in std::str::from_utf8(text).unwrap().lines().enumerate() {
                if let Some(at) = fold(line).find(&fold(query)) {
                    out.push(format!("{name}:{}:{}:{line}", i + 1, at + 1));
                }
            }
        }
        out
    }
    /// Live items in the order of the store, without the directory.
    fn found(&self, store: &Store) -> Vec<String> {
        let mut out = Vec::new();
        for c in &store.snapshot().chunks {
            for i in (0..c.len()).filter(|&i| !c.is_dead(i)) {
                let s = String::from_utf8_lossy(c.output(i)).into_owned();
                out.push(s.strip_prefix(&self.path("")).expect("items start with the path").into());
            }
        }
        out
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn run(s: &GrepSession, q: &str, o: &GrepOptions) -> (Store, GrepStats) {
    let store = Store::default();
    let stats = s.search(q, o, &store, &Cancel::new(), &|| ()).unwrap();
    (store, stats)
}

fn regex() -> GrepOptions {
    GrepOptions { regex: true, ..GrepOptions::default() }
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }
    /// Lines over a small alphabet, so that short queries match often.
    fn text(&mut self, max_lines: usize) -> Vec<u8> {
        let mut out = String::new();
        for _ in 0..self.below(max_lines + 1) {
            for _ in 0..self.below(12) {
                out.push(['a', 'b', 'A', 'B', ' ', 'ö'][self.below(6)]);
            }
            out.push('\n');
        }
        if self.below(3) == 0 {
            out.pop();
        }
        out.into_bytes()
    }
}

#[test]
fn items_have_rg_colours_and_positions() {
    let t = Tree::with(&[("a.rs", b"none\r\n\tlet foo = Foo;\r\nfoofoo\n")]);
    let (store, stats) = run(&t.session(PLENTY), "foo", &GrepOptions::default());
    assert_eq!(t.found(&store), ["a.rs:2:6:\tlet foo = Foo;", "a.rs:3:1:foofoo"]);
    assert_eq!(stats, GrepStats { matches: 2, files: 1, limited: false, cancelled: false });

    let c = &store.snapshot().chunks[0];
    let styled: Vec<_> = c
        .colors(0)
        .iter()
        .map(|s| {
            (std::str::from_utf8(&c.text(0)[s.start as usize..s.end as usize]).unwrap(), s.style)
        })
        .map(|(text, s)| (text.to_string(), s.fg, s.attr))
        .collect();
    let want = [
        (t.path("a.rs"), Color::Indexed(5), Attr::NONE),
        ("2".into(), Color::Indexed(2), Attr::NONE),
        ("foo".into(), Color::Indexed(1), Attr::BOLD),
        ("Foo".into(), Color::Indexed(1), Attr::BOLD),
    ];
    assert_eq!(styled, want);
    // Matches that touch are one span.
    assert_eq!(c.colors(1).len(), 3);
}

#[test]
fn long_lines_show_the_match() {
    for (before, after) in [(0, 100_000), (100_000, 0), (30_000, 30_000), (0, 600), (50, 500)] {
        // Two-byte characters must not be cut in half.
        let line = format!("{}needle{}", "ä".repeat(before), "ö".repeat(after));
        let t = Tree::with(&[("min.js", format!("first\n{line}\nlast needle").as_bytes())]);
        let (store, _) = run(&t.session(PLENTY), "needle", &GrepOptions::default());
        let c = &store.snapshot().chunks[0];
        let text = std::str::from_utf8(c.text(0)).expect("still UTF-8");
        assert!(text.len() < t.dir.as_os_str().len() + 600, "{before} {after}: {}", text.len());
        assert!(text.contains("needle"));
        assert!(text.starts_with(&format!("{}:2:{}:", t.path("min.js"), before * 2 + 1)));
        let hit = c.colors(0).last().unwrap();
        assert_eq!(&text[hit.start as usize..hit.end as usize], "needle");
        let full = format!("{}:2:{}:{line}", t.path("min.js"), before * 2 + 1);
        let printed = std::str::from_utf8(c.output(0)).unwrap();
        assert_eq!(printed, if line.len() <= 64 << 10 { &*full } else { text });
        // A shortened neighbour changes nothing for other lines.
        assert!(c.output(1) == c.text(1) && c.text(1).ends_with(b":3:6:last needle"));
    }
}

/// A UTF-16 file; `unit` is `u16::to_be_bytes` or its counterpart.
fn utf16(s: &str, unit: fn(u16) -> [u8; 2]) -> Vec<u8> {
    std::iter::once(0xfeff).chain(s.encode_utf16()).flat_map(unit).collect()
}

#[test]
fn encodings_and_binary_files() {
    let late_nul =
        [b"needle early\n".to_vec(), vec![b'x'; 70 << 10], b"\nneedle\0\nneedle\n".to_vec()]
            .concat();
    let image = [b"needle\n".to_vec(), vec![0; 2 << 20]].concat();
    let t = Tree::with(&[
        ("bin", b"needle\0needle\n"),
        ("bin2", &image),
        ("bom", b"\xef\xbb\xbfneedle bom"),
        ("empty", b""),
        ("late", &late_nul),
        ("latin1", b"needle \xe9\xff\n"),
        ("u16be", &utf16("x\nneedle é", u16::to_be_bytes)),
        ("u16le", &utf16("needle ö\r\n", u16::to_le_bytes)),
    ]);
    for budget in [PLENTY, 0] {
        for o in [GrepOptions::default(), regex()] {
            let (store, _) = run(
                &t.session(budget),
                "^needle".trim_start_matches(if o.regex { ' ' } else { '^' }),
                &o,
            );
            let want = [
                "bom:1:1:needle bom",
                "late:1:1:needle early",
                "latin1:1:1:needle \u{fffd}\u{fffd}",
                "u16be:2:1:needle é",
                "u16le:1:1:needle ö",
            ];
            assert_eq!(t.found(&store), want, "budget {budget} {o:?}");
        }
    }
}

/// Text that has to be decoded is no exception to the budget, and comes out
/// the same when it is read again piece by piece.
#[test]
fn utf16_files_keep_to_the_budget() {
    // Characters of one to four bytes, and enough for several pieces.
    let line = |i: usize| format!("{i} ä 日本 😀 {}", if i % 997 == 7 { "needle" } else { "-" });
    let big: String = (1..80_000).map(|i| line(i) + "\n").collect();
    let t = Tree::with(&[
        ("big", &utf16(&big, u16::to_le_bytes)),
        ("small", &utf16(&line(7), u16::to_be_bytes)),
    ]);
    let hits = (1..80_000).filter(|i| i % 997 == 7).map(|i| ("big", i, i));
    let want: Vec<String> = hits
        .chain([("small", 1, 7)])
        .map(|(name, at, i)| format!("{name}:{at}:{}:{}", line(i).find('n').unwrap() + 1, line(i)))
        .collect();
    // Files written just now are read twice. Without their text in memory,
    // their items then move to the end for one search.
    std::thread::sleep(Duration::from_millis(30));
    for budget in [PLENTY, 1 << 20, 0] {
        let s = t.session(budget);
        for q in ["needle", "needl", "needle"] {
            let (store, _) = run(&s, q, &GrepOptions::default());
            assert!(t.found(&store) == want, "{q} with budget {budget}");
        }
        assert!(s.memory() <= budget, "{} bytes with budget {budget}", s.memory());
    }
}

/// Types, deletes and changes files at random; every result must be what
/// reading the files gives.
#[test]
fn typing_while_files_change() {
    let mut rng = Rng(0x5eed);
    for (round, budget) in [PLENTY, 0, 200 << 10, PLENTY, 100 << 10].into_iter().enumerate() {
        let mut t = Tree::new();
        for i in 0..150 {
            t.write(&format!("f{i:03}"), &rng.text(40));
        }
        // One file of several units, among the others.
        let mut big = Vec::new();
        while big.len() < 3 << 19 {
            big.extend(rng.text(2000));
            big.push(b'\n');
        }
        t.write("f075", &big);
        let s = t.session(budget);
        let mut query = String::new();
        for step in 0..60 {
            match rng.below(8) {
                0 => query.clear(),
                1 | 2 => drop(query.pop()),
                _ => query.push(['a', 'b', 'A', ' '][rng.below(4)]),
            }
            if rng.below(4) == 0 {
                // The last few are new to the session.
                let name = format!("f{:03}", rng.below(155));
                match rng.below(6) {
                    0 => {
                        let _ = std::fs::remove_file(t.dir.join(&name));
                        t.files.remove(&name);
                    }
                    1 if t.files.contains_key(&name) => {
                        // Same size, other text.
                        let mut text = t.files[&name].clone();
                        text.iter_mut().filter(|b| **b == b'a').for_each(|b| *b = b'b');
                        t.write(&name, &text);
                    }
                    _ => t.write(&name, &rng.text(60)),
                }
                // Checks may be skipped for a moment after a slow one.
                std::thread::sleep(Duration::from_millis(60));
            }
            let ignore_case = !query.contains('A');
            let mut want =
                if query.is_empty() { Vec::new() } else { t.expect(&query, ignore_case) };
            let start = Instant::now();
            loop {
                let (store, stats) = run(&s, &query, &GrepOptions::default());
                let mut found = t.found(&store);
                assert_eq!(stats.matches, found.len());
                // Corrections come last, so the order is that of the list
                // only while no file has changed.
                found.sort_unstable();
                want.sort_unstable();
                if found == want {
                    break;
                }
                // A loaded machine makes checks slow and so less frequent.
                assert!(start.elapsed() < Duration::from_secs(12), "{round} {step} {query:?}");
                std::thread::sleep(Duration::from_millis(50));
            }
            assert!(s.memory() <= budget);
        }
    }
}

#[test]
fn results_are_in_list_order_on_every_run() {
    let mut rng = Rng(99);
    let mut t = Tree::new();
    (0..900).for_each(|i| t.write(&format!("{i:04}"), &rng.text(30)));
    t.write("0500b", &rng.text(150_000));
    std::thread::sleep(Duration::from_millis(30));
    for budget in [PLENTY, 0] {
        let s = t.session(budget);
        for q in ["a", "ab", "ab", "abb", "b", "bA", " ", "a"] {
            let (store, _) = run(&s, q, &GrepOptions::default());
            let want = t.expect(q, !q.contains('A'));
            assert!(t.found(&store) == want, "{q} with budget {budget}");
        }
    }
}

#[test]
fn rereading_the_same_contents_moves_nothing() {
    let t = Tree::with(&[("a", b"needle\n"), ("b", b"needle\n"), ("c", b"needle\n")]);
    let s = t.session(PLENTY);
    for _ in 0..3 {
        let (store, _) = run(&s, "needle", &GrepOptions::default());
        assert_eq!(t.found(&store), ["a:1:1:needle", "b:1:1:needle", "c:1:1:needle"]);
        assert_eq!(store.total(), 3, "items were killed and added again");
        let a = std::fs::File::options().append(true).open(t.path("a")).unwrap();
        a.set_modified(std::time::SystemTime::UNIX_EPOCH).unwrap();
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Time stamps of files that were written a moment ago prove nothing, so the
/// first searches read them twice.
#[test]
fn files_written_just_now_stay_in_order() {
    for round in 0..60 {
        let mut t = Tree::new();
        (0..40).for_each(|i| t.write(&format!("{i:02}"), format!("needle {round}\n").as_bytes()));
        let s = t.session(PLENTY);
        let want = t.expect("needle", true);
        for search in 0..3 {
            let (store, _) = run(&s, "needle", &GrepOptions::default());
            assert_eq!(t.found(&store), want, "round {round}, search {search}");
        }
    }
}

/// Queries that are not plain ASCII, in a file with the letters that have
/// ASCII as another case.
#[test]
fn unusual_letters_fold() {
    let t = Tree::with(&[(
        "a",
        "\u{17f}ea\nsea\nSEA\n\u{212a}elvin\nkelvin\nSCHÖN\nschön\n".as_bytes(),
    )]);
    let s = t.session(PLENTY);
    let lines = |q: &str, o: &GrepOptions| -> Vec<usize> {
        let (store, _) = run(&s, q, o);
        t.found(&store).iter().map(|l| l.split(':').nth(1).unwrap().parse().unwrap()).collect()
    };
    let smart = GrepOptions::default();
    assert_eq!(lines("se", &smart), [1, 2, 3]);
    assert_eq!(lines("sea", &smart), [1, 2, 3]);
    assert_eq!(lines("kel", &smart), [4, 5]);
    assert_eq!(lines("SE", &smart), [3]);
    assert_eq!(lines("schö", &smart), [6, 7]);
    assert_eq!(lines("schön", &smart), [6, 7]);
    assert_eq!(lines("Schön", &smart), [0usize; 0]);
    assert_eq!(lines("schön", &GrepOptions { case: Case::Respect, ..smart.clone() }), [7]);
    assert_eq!(lines("e", &GrepOptions { word: true, ..smart.clone() }), [0usize; 0]);
    assert_eq!(lines("^s.a$", &regex()), [1, 2, 3]);
}

/// Whichever way a regex is searched for, it finds what it matches in each
/// line by itself.
#[test]
fn regexes_match_line_by_line() {
    let mut rng = Rng(0xacce55);
    let mut t = Tree::new();
    // With and without other letters than ASCII, for which engines differ.
    (0..40).for_each(|i| t.write(&format!("a{i:02}"), &rng.text(400)));
    (0..40).for_each(|i| {
        let text = String::from_utf8(rng.text(400)).unwrap().replace('ö', "b");
        t.write(&format!("b{i:02}"), text.as_bytes());
    });
    std::thread::sleep(Duration::from_millis(30));
    for budget in [PLENTY, 0] {
        let s = t.session(budget);
        for query in [
            r"^\s*a", r"^\s*A\w", "a$", "a +b", r"\ba", r"b\b", r"\bab\b", "b.*ö", "ö?a$", "aa|ö",
            "ba|", r"\Ba\B", "a{2}", r"^$",
        ] {
            for word in [false, true] {
                let whole = if word {
                    format!(r"\b{{start-half}}(?:{query})\b{{end-half}}")
                } else {
                    query.to_string()
                };
                let fold = if query.contains('A') { "" } else { "(?i)" };
                let r = regex_automata::meta::Regex::new(&format!("{fold}{whole}")).unwrap();
                let mut want = Vec::new();
                for (name, text) in &t.files {
                    for (i, line) in std::str::from_utf8(text).unwrap().lines().enumerate() {
                        if let Some(m) = r.find(line) {
                            want.push(format!("{name}:{}:{}:{line}", i + 1, m.start() + 1));
                        }
                    }
                }
                let (store, _) = run(&s, query, &GrepOptions { word, ..regex() });
                assert!(t.found(&store) == want, "{query} word {word} budget {budget}");
            }
        }
    }
}

#[test]
fn per_file_limit_covers_pieces_of_large_files() {
    let line = format!("needle {}\n", "x".repeat(200));
    let big = line.repeat((5 << 20) / line.len());
    let t = Tree::with(&[
        ("a", line.repeat(3).as_bytes()),
        ("b", big.as_bytes()),
        ("c", line.repeat(9).as_bytes()),
    ]);
    for budget in [PLENTY, 0] {
        let s = t.session(budget);
        for max in [0, 1, 5, 8000] {
            let o = GrepOptions { max_per_file: Some(max), ..GrepOptions::default() };
            let (store, _) = run(&s, "needle", &o);
            let mut per_file = BTreeMap::<String, usize>::new();
            t.found(&store).iter().for_each(|l| *per_file.entry(l[..1].into()).or_default() += 1);
            let of = |f: &str| per_file.get(f).copied().unwrap_or(0);
            assert_eq!(
                (of("a"), of("b"), of("c")),
                (max.min(3), max, max.min(9)),
                "budget {budget}"
            );
        }
    }
}

#[test]
fn total_limit_is_reported() {
    let t = Tree::with(&[
        ("a", "x\n".repeat(400_000).as_bytes()),
        ("b", "x\n".repeat(400_000).as_bytes()),
    ]);
    let s = t.session(PLENTY);
    s.set_max_items(1000);
    let (store, stats) = run(&s, "x", &GrepOptions::default());
    assert!(stats.limited && stats.matches >= 1000 && stats.matches < 800_000, "{stats:?}");
    assert_eq!(stats.matches, t.found(&store).len());
    // What the limit cut off must not be missing from a later search.
    s.set_max_items(usize::MAX);
    let (_, stats) = run(&s, "x", &GrepOptions::default());
    assert_eq!((stats.matches, stats.limited), (800_000, false));
}

#[test]
fn bad_queries() {
    let t = Tree::with(&[("a", b"text (\n")]);
    let s = t.session(PLENTY);
    let store = Store::default();
    let search = |q: &str, o: &GrepOptions| s.search(q, o, &store, &Cancel::new(), &|| ());
    assert!(matches!(search("(", &regex()), Err(GrepError::Regex(_))));
    assert_eq!(search("", &regex()), Ok(GrepStats::default()));
    assert_eq!(search("a\nb", &GrepOptions::default()), Ok(GrepStats::default()));
    assert_eq!(store.total(), 0);
    // The session goes on working.
    assert_eq!(search("(", &GrepOptions::default()).unwrap().matches, 1);
}

#[test]
fn a_cancelled_search_stops_and_leaves_no_trace() {
    let mut rng = Rng(3);
    let mut t = Tree::new();
    (0..40).for_each(|i| t.write(&format!("{i:02}"), &rng.text(4_000)));
    let s = t.session(PLENTY);
    let want = t.expect("a", true);
    for round in 0..20u64 {
        let (store, cancel) = (Store::default(), Cancel::new());
        std::thread::scope(|scope| {
            let c = cancel.clone();
            scope.spawn(move || {
                std::thread::sleep(Duration::from_micros(round * 50));
                c.cancel();
            });
            s.search("a", &GrepOptions::default(), &store, &cancel, &|| ()).unwrap();
        });
        // What did arrive is the beginning of the whole result.
        let found = t.found(&store);
        assert!(want.starts_with(&found), "round {round}");
        let (store, stats) = run(&s, "a", &GrepOptions::default());
        assert!(t.found(&store) == want && !stats.cancelled, "round {round}");
    }
}

#[test]
fn results_arrive_while_files_are_still_being_listed() {
    let t = Tree::with(&[("a", b"needle\n"), ("b", b"needle\n")]);
    let (go, wait) = mpsc::channel::<()>();
    let (a, b) = (t.path("a"), t.path("b"));
    let list = move |store: &Store, _: &Cancel, progress: &(dyn Fn() + Sync)| {
        let push = |p: &str| {
            let mut c = ChunkBuilder::new();
            c.push(p.as_bytes());
            store.push(c);
            progress();
        };
        push(&a);
        let _ = wait.recv();
        push(&b);
        Ok(())
    };
    let s = GrepSession::with_list(Box::new(list), false, Pool::new(2), PLENTY);
    let (store, first) = (Store::default(), mpsc::channel::<()>());
    std::thread::scope(|scope| {
        let tell = std::sync::Mutex::new(first.0);
        let (s, store) = (&s, &store);
        let progress = move || tell.lock().unwrap().send(()).unwrap_or(());
        let search = scope.spawn(move || {
            s.search("needle", &GrepOptions::default(), store, &Cancel::new(), &progress)
        });
        first.1.recv_timeout(Duration::from_secs(10)).expect("a result before the list ends");
        assert_eq!(t.found(store), ["a:1:1:needle"]);
        go.send(()).unwrap();
        assert_eq!(search.join().unwrap().unwrap().matches, 2);
    });
    assert!(s.is_loaded());
}

#[test]
fn files_come_from_the_walker() {
    let t = Tree::with(&[(".ignore", b"no*\n"), ("yes", b"a needle\n"), ("no", b"a needle\n")]);
    std::fs::create_dir(t.dir.join("sub")).unwrap();
    std::fs::write(t.dir.join("sub/needle"), "its name counts for nothing\nneedle").unwrap();
    let walk = fzr_walk::WalkOptions {
        roots: vec![t.dir.clone()],
        files: false,
        dirs: true,
        ignore_files: true,
        ..Default::default()
    };
    let (store, stats) = run(&GrepSession::new(walk, Pool::new(2), PLENTY), "needle", &regex());
    let mut found = t.found(&store);
    found.sort_unstable();
    assert_eq!(found, ["sub/needle:2:1:needle", "yes:1:3:a needle"]);
    assert_eq!(stats.files, 3);
}

#[test]
fn new_and_newly_ignored_files_are_noticed() {
    let mut t = Tree::with(&[(".ignore", b"no*\n"), ("b", b"needle\n"), ("no", b"needle\n")]);
    let walk = fzr_walk::WalkOptions {
        roots: vec![t.dir.clone()],
        ignore_files: true,
        ..Default::default()
    };
    let s = GrepSession::new(walk, Pool::new(2), PLENTY);
    let expect = |t: &Tree, want: &[&str]| {
        let start = Instant::now();
        loop {
            let (store, stats) = run(&s, "needle", &GrepOptions::default());
            let found = t.found(&store);
            if found == want {
                return assert_eq!(stats.matches, want.len());
            }
            assert!(start.elapsed() < Duration::from_secs(12), "{found:?}, not {want:?}");
            std::thread::sleep(Duration::from_millis(20));
        }
    };
    expect(&t, &["b:1:1:needle"]);
    t.write("a", b"\na needle\n");
    t.write("nothing", b"needle\n");
    expect(&t, &["b:1:1:needle", "a:2:3:a needle"]);
    t.write(".ignore", b"b\n");
    std::fs::remove_file(t.path("no")).unwrap();
    expect(&t, &["a:2:3:a needle", "nothing:1:1:needle"]);
}

#[test]
fn a_failed_list_is_an_error() {
    let list = |_: &Store, _: &Cancel, _: &(dyn Fn() + Sync)| {
        Err(std::io::Error::other("no such directory"))
    };
    let s = GrepSession::with_list(Box::new(list), false, Pool::new(2), PLENTY);
    let result = s.search("x", &GrepOptions::default(), &Store::default(), &Cancel::new(), &|| ());
    assert_eq!(result, Err(GrepError::List("no such directory".into())));
}

/// Dropping a session must end its threads, which hold all of its memory.
#[test]
fn dropping_a_session_frees_everything() {
    let t = Tree::with(&[("a", b"x\n")]);
    for i in 0..200 {
        let pool = Pool::new(3);
        let path = t.path("a");
        let list = move |store: &Store, cancel: &Cancel, progress: &(dyn Fn() + Sync)| {
            let mut c = ChunkBuilder::new();
            c.push(path.as_bytes());
            store.push(c);
            progress();
            while i % 2 == 0 && !cancel.is_cancelled() {
                std::thread::yield_now();
            }
            Ok(())
        };
        let weak = std::sync::Arc::downgrade(&pool);
        drop(GrepSession::with_list(Box::new(list), false, pool, PLENTY));
        let start = Instant::now();
        while weak.strong_count() > 0 {
            assert!(start.elapsed() < Duration::from_secs(10), "threads left in round {i}");
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

/// Neither pipes nor directories in the list may block or show up.
#[test]
#[cfg(target_os = "linux")]
fn special_files_are_skipped() {
    let t = Tree::with(&[("a", b"needle\n")]);
    let pipe = t.path("pipe");
    let made = std::process::Command::new("mkfifo").arg(&pipe).status().unwrap();
    assert!(made.success());
    std::os::unix::fs::symlink(t.path("a"), t.path("link")).unwrap();
    for follow in [false, true] {
        let paths = [t.path(""), t.path("a"), t.path("link"), t.path("missing"), pipe.clone()];
        let list = move |store: &Store, _: &Cancel, _: &(dyn Fn() + Sync)| {
            let mut c = ChunkBuilder::new();
            paths.iter().for_each(|p| c.push(p.as_bytes()));
            store.push(c);
            Ok(())
        };
        let s = GrepSession::with_list(Box::new(list), follow, Pool::new(2), PLENTY);
        let (store, _) = run(&s, "needle", &GrepOptions::default());
        let want: &[_] =
            if follow { &["a:1:1:needle", "link:1:1:needle"] } else { &["a:1:1:needle"] };
        assert_eq!(t.found(&store), want);
    }
}
