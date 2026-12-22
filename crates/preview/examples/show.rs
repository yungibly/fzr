//! Prints files as they would be previewed:
//! `show [--line N] [--rows N] FILE...`
use fzr_preview::{Doc, PreviewOptions, Previewer, Request};
use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

fn sgr(style: fzr_core::Style, out: &mut String) {
    use fzr_core::{Attr, Color};
    out.push_str("\x1b[0");
    for (attr, code) in [
        (Attr::BOLD, 1),
        (Attr::DIM, 2),
        (Attr::ITALIC, 3),
        (Attr::UNDERLINE, 4),
        (Attr::REVERSE, 7),
        (Attr::STRIKE, 9),
    ] {
        if style.attr.has(attr) {
            let _ = write!(out, ";{code}");
        }
    }
    for (color, base) in [(style.fg, 38), (style.bg, 48)] {
        let _ = match color {
            Color::Default => Ok(()),
            Color::Indexed(n) => write!(out, ";{base};5;{n}"),
            Color::Rgb(r, g, b) => write!(out, ";{base};2;{r};{g};{b}"),
        };
    }
    out.push('m');
}

fn print(doc: &Doc, rows: usize) -> io::Result<()> {
    let mut out = String::new();
    let skip = doc.focus.map_or(0, |f| f.saturating_sub(rows / 2));
    for (i, line) in doc.lines.iter().enumerate().skip(skip).take(rows) {
        let _ = write!(out, "{:5} ", doc.first + i + 1);
        let mut at = 0;
        for s in &line.spans {
            out.push_str(&line.text[at..s.start as usize]);
            sgr(s.style, &mut out);
            out.push_str(&line.text[s.start as usize..s.end as usize]);
            out.push_str("\x1b[0m");
            at = s.end as usize;
        }
        out.push_str(&line.text[at..]);
        out.push('\n');
    }
    io::stdout().write_all(out.as_bytes())
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut line, mut rows, mut files) = (None, 50, Vec::new());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--line" => line = args.next().and_then(|n| n.parse().ok()),
            "--rows" => rows = args.next().and_then(|n| n.parse().ok()).unwrap_or(rows),
            _ => files.push(arg),
        }
    }
    let (tx, rx) = channel();
    let previewer = Previewer::new(PreviewOptions::default(), Box::new(move || { let _ = tx.send(()); }));
    for file in files {
        let request = Request { path: file.clone().into(), line };
        let start = Instant::now();
        previewer.want(&request, &[]);
        let doc: Option<Arc<Doc>> = loop {
            match previewer.get(&request) {
                Some(doc) => break Some(doc),
                None if rx.recv_timeout(Duration::from_secs(10)).is_err() => break None,
                None => {}
            }
        };
        let took = start.elapsed();
        let Some(doc) = doc else {
            eprintln!("{file}: nothing after {took:?}");
            continue;
        };
        println!(
            "==> {file} ({:?}, {}, {} lines from {}, truncated {}, {took:?})",
            doc.kind,
            doc.language().unwrap_or("-"),
            doc.lines.len(),
            doc.first,
            doc.truncated
        );
        print(&doc, rows)?;
    }
    Ok(())
}
