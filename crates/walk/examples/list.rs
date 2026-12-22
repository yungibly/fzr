//! Lists files with the walk crate: `list [OPTIONS] [DIR...]`.
//!
//! Options default to fzf's: `--walker=file,dir,follow,hidden` and
//! `--walker-skip=NAMES` mean the same here. `--git` heeds ignore files,
//! `--cache` keeps the list for the next run, `--threads=N` sets the number of
//! threads, `--print0` ends paths with a zero byte, `--quiet` prints no paths,
//! `--stats` tells what was done and when the first and last items came.
use fzr_core::{Cancel, Store};
use fzr_walk::{WalkOptions, list};
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

fn main() {
    let start = Instant::now();
    let mut opts = WalkOptions { roots: vec![], ..WalkOptions::default() };
    let (mut quiet, mut stats, mut end) = (false, false, b'\n');
    for arg in std::env::args().skip(1) {
        match arg.split_once('=').map_or((&arg[..], ""), |(k, v)| (k, v)) {
            ("--walker", v) => {
                let has = |k| v.split(',').any(|s| s == k);
                (opts.files, opts.dirs) = (has("file"), has("dir"));
                (opts.follow, opts.hidden) = (has("follow"), has("hidden"));
            }
            ("--walker-skip", v) => opts.skip = v.split(',').map(str::to_owned).collect(),
            ("--git", _) => opts.ignore_files = true,
            ("--cache", _) => opts.cache = true,
            ("--threads", v) => opts.threads = v.parse().expect("a number"),
            ("--print0", _) => end = 0,
            ("--quiet", _) => quiet = true,
            ("--stats", _) => stats = true,
            (k, _) if k.starts_with("--") => panic!("unknown option {k}"),
            _ => opts.roots.push(arg.into()),
        }
    }
    if opts.roots.is_empty() {
        opts.roots.push(".".into());
    }

    let store = Store::new();
    let (first, last) = (OnceLock::new(), AtomicU64::new(0));
    let result = list(&opts, &store, &Cancel::new(), &|| {
        let now = start.elapsed();
        first.get_or_init(|| now);
        last.fetch_max(now.as_micros() as u64, Ordering::Relaxed);
    });
    let done = start.elapsed();
    let (snapshot, mut count) = (store.snapshot(), 0);
    let mut out = std::io::stdout().lock();
    let mut buf = Vec::new();
    for c in &snapshot.chunks {
        count += c.len() - c.dead_count();
        if quiet {
            continue;
        }
        buf.clear();
        for i in (0..c.len()).filter(|&i| !c.is_dead(i)) {
            buf.extend_from_slice(c.text(i));
            buf.push(end);
        }
        if out.write_all(&buf).is_err() {
            break;
        }
    }
    if stats {
        let first = first.get().copied().unwrap_or_default();
        let last = Duration::from_micros(last.into_inner());
        eprintln!("first {first:.1?}, last {last:.1?}, done {done:.1?}, {count} items, {result:?}");
    }
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
