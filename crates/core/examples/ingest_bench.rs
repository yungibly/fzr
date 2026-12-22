//! Times ingestion alone. Reads the named file, or standard input:
//!     ingest_bench [--ansi] [--runs N] [--threads N] [FILE]
use fzr_core::ingest::{IngestOptions, read_fd};
use fzr_core::{Cancel, Pool, Store};
use std::os::fd::AsFd;
use std::sync::Mutex;
use std::time::Instant;

fn main() {
    let (mut file, mut runs, mut threads, mut opts) = (None, 10, 0, IngestOptions::default());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut number = || args.next().and_then(|n| n.parse().ok()).expect("a number");
        match a.as_str() {
            "--ansi" => opts.ansi = true,
            "--runs" => runs = number(),
            "--threads" => threads = number(),
            _ => file = Some(a),
        }
    }
    if file.is_none() {
        runs = 1;
    }
    let mut times = Vec::new();
    for run in 0..runs {
        let start = Instant::now();
        let pool = Pool::new(threads);
        let store = Store::new();
        let first = Mutex::new(None);
        let progress = || {
            first.lock().unwrap().get_or_insert_with(|| start.elapsed());
        };
        let read = |fd| read_fd(fd, &store, &opts, &pool, &Cancel::new(), &progress);
        match &file {
            Some(f) => read(std::fs::File::open(f).expect("file").as_fd()),
            None => read(std::io::stdin().as_fd()),
        }
        .expect("read");
        let t = start.elapsed();
        times.push(t);
        if run + 1 == runs {
            let s = store.snapshot();
            let first = first.lock().unwrap().unwrap_or_default();
            let bytes: usize = s.chunks.iter().map(|c| c.raw().len()).sum();
            println!(
                "{} items, {:.1} MB, {} chunks; first after {:.2} ms",
                s.total, bytes as f64 / 1e6, s.chunks.len(), first.as_secs_f64() * 1e3
            );
        }
    }
    times.sort();
    let ms = |i: usize| times[i].as_secs_f64() * 1e3;
    println!("{:.1} ms (best of {runs}), {:.1} ms (median)", ms(0), ms(runs / 2));
}
