//! Time from request to document, and what running a command costs instead:
//! `preview_bench [--bat PATH] [--runs N] FILE...`
//!
//! "cold" drops the file, though not the command, from the page cache first.
use fzr_preview::{Doc, PreviewOptions, Previewer, Request};
use std::fs::File;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

fn previewer() -> (Previewer, Receiver<()>) {
    let (tx, rx) = channel();
    let notify = move || {
        let _ = tx.send(());
    };
    (Previewer::new(PreviewOptions::default(), Box::new(notify)), rx)
}

fn wait(p: &Previewer, notes: &Receiver<()>, r: &Request, done: impl Fn(&Doc) -> bool) {
    while !p.get(r).is_some_and(|doc| done(&doc)) {
        notes.recv().expect("the previewer is alive");
    }
}

fn evict(path: &Path) {
    if let Ok(file) = File::open(path) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let _ = rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::DontNeed);
        drop(file);
    }
}

/// Median and 95th percentile of `runs` calls.
fn measure(runs: usize, mut f: impl FnMut() -> Duration) -> String {
    let mut times: Vec<Duration> = (0..runs).map(|_| f()).collect();
    times.sort();
    let show = |d: Duration| format!("{:.3}", d.as_secs_f64() * 1e3);
    format!("{:>9} {:>9}", show(times[runs / 2]), show(times[(runs * 95 / 100).min(runs - 1)]))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut bat, mut runs, mut files) = (None, 50, Vec::new());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bat" => bat = args.next(),
            "--runs" => runs = args.next().and_then(|n| n.parse().ok()).unwrap_or(runs),
            _ => files.push(arg),
        }
    }
    println!("{:<34} {:>9} {:>9}  (ms)", "", "median", "p95");
    for file in &files {
        let r = Request { path: file.into(), line: None };
        println!("{file}, {} KB", std::fs::metadata(file).map_or(0, |m| m.len() >> 10));
        let row = |name: &str, times: String| println!("  {name:<32} {times}");

        // Threads and language tables exist already, as in any but the first
        // preview of a session.
        let (p, notes) = previewer();
        p.want(&r, &[]);
        wait(&p, &notes, &r, |_| true);
        let first = |cold: bool| {
            let (p, notes) = previewer();
            p.want(&Request { path: "/".into(), line: None }, &[]);
            let _ = notes.recv();
            if cold {
                evict(&r.path);
            }
            let start = Instant::now();
            p.want(&r, &[]);
            wait(&p, &notes, &r, |_| true);
            start.elapsed()
        };
        row("first document, cold", measure(runs, || first(true)));
        row("first document, warm", measure(runs, || first(false)));
        row("cached: want and get", measure(runs, || {
            let start = Instant::now();
            p.want(&r, &[]);
            assert!(p.get(&r).is_some());
            let took = start.elapsed();
            std::thread::sleep(Duration::from_millis(1));
            took
        }));
        row("jump to the end, warm", measure(runs, || {
            let (p, notes) = previewer();
            p.want(&r, &[]);
            wait(&p, &notes, &r, |_| true);
            let start = Instant::now();
            p.scroll(&r, usize::MAX - 50..usize::MAX);
            wait(&p, &notes, &r, |doc| !doc.truncated);
            start.elapsed()
        }));
        if let Some(bat) = &bat {
            // fzf runs the command in a shell and shows output as it comes.
            for (name, range, whole) in [
                ("bat, first output, warm", "", false),
                ("bat, all of 512 lines, warm", "--line-range=:512", true),
                ("bat, all of 512 lines, cold", "--line-range=:512", true),
            ] {
                let cold = name.ends_with("cold");
                row(name, measure(runs.min(20), || {
                    if cold {
                        evict(&r.path);
                    }
                    let start = Instant::now();
                    let script = format!("{bat} --style=numbers --color=always {range} -- \"$0\"");
                    let mut child = Command::new("sh")
                        .args(["-c", &script, file])
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .spawn()
                        .expect("sh runs");
                    let mut out = child.stdout.take().expect("it is piped");
                    let mut buf = vec![0; 64 << 10];
                    while std::io::Read::read(&mut out, &mut buf).is_ok_and(|n| n > 0) && whole {}
                    let took = start.elapsed();
                    drop(out);
                    let _ = child.wait();
                    took
                }));
            }
        }
    }
}
