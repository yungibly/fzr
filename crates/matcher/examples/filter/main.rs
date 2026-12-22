//! Prints what `fzf --filter QUERY` prints, for the options that concern the
//! search. Used to compare the two.
//!
//!     filter [OPTIONS] -f QUERY [FILE]
mod flags;

use fzr_core::{Cancel, ChunkBuilder, Pool, Store};
use fzr_matcher::fields::Template;
use fzr_matcher::{Searcher, to_valid};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStringExt;

fn main() {
    let (mut query, mut file) = (None, None);
    let (mut with_nth, mut accept_nth) = (None, None);
    let mut chunk_bytes = 256 << 10;
    let mut positions = false;
    let args = std::env::args_os().skip(1).map(|a| to_valid(&a.into_vec()).into_owned());
    let opts = flags::parse(args, |name, value| match name {
        "-f" | "--filter" => query = Some(value()),
        "--with-nth" => with_nth = Some(Template::parse(&value()).unwrap()),
        "--accept-nth" => accept_nth = Some(Template::parse(&value()).unwrap()),
        // Not in fzf: how much text goes into one chunk.
        "--chunk" => chunk_bytes = value().parse().unwrap(),
        // Nor is this: print what to highlight, see tests/tools/positions.go.
        "--positions" => positions = true,
        _ => file = Some(name.to_string()),
    });
    let delimiter = opts.delimiter.clone();

    let mut input = Vec::new();
    match file {
        Some(f) => input = std::fs::read(f).expect("cannot read the file"),
        None => _ = std::io::stdin().read_to_end(&mut input).unwrap(),
    }
    let store = Store::new();
    let mut b = ChunkBuilder::new();
    let lines = input.strip_suffix(b"\n").unwrap_or(&input).split(|&b| b == b'\n');
    for (i, line) in lines.filter(|_| !input.is_empty()).enumerate() {
        match &with_nth {
            None => b.push(line),
            Some(t) => {
                let mut text = Vec::new();
                t.display(line, Some(i as u32), &delimiter, &mut text);
                b.push_transformed(&text, line, Box::default());
            }
        }
        if b.text_bytes() >= chunk_bytes {
            store.push(std::mem::take(&mut b));
        }
    }
    store.push(b);

    let items = store.snapshot();
    let mut searcher = Searcher::new(opts, Pool::new(0));
    let results = searcher.search(&items, &query.expect("no query"), &Cancel::new()).unwrap();
    let mut out = Vec::new();
    if positions {
        let ranges = |i| -> Vec<String> {
            let ranges = results.positions(items.text(i));
            ranges.iter().map(|(from, to)| format!("{from}-{to}")).collect()
        };
        (0..items.total).filter(|&i| results.contains(i)).for_each(|i| {
            writeln!(out, "{i} {}", ranges(i).join(",")).unwrap();
        });
        let _ = std::io::stdout().write_all(&out);
        return;
    }
    // What a screen shows is ranked by other code than what is sorted in full.
    let top: Vec<_> = (0..600).map_while(|rank| results.get(rank)).collect();
    let mut rank = 0;
    results.write_sorted(&mut |i| {
        assert!(top.get(rank).is_none_or(|&t| t == i), "rank {rank} differs");
        rank += 1;
        let line = items.output(i);
        match &accept_nth {
            Some(t) if with_nth.is_some() => t.accept(line, Some(i), &delimiter, &mut out),
            Some(t) => t.accept(to_valid(line).as_bytes(), Some(i), &delimiter, &mut out),
            None if with_nth.is_some() => out.extend_from_slice(line),
            None => out.extend_from_slice(to_valid(line).as_bytes()),
        }
        out.push(b'\n');
    });
    let _ = std::io::stdout().write_all(&out);
    std::process::exit(results.is_empty() as i32);
}
