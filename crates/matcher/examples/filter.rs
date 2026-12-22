//! Prints what `fzf --filter QUERY` prints, for the options that concern the
//! search. Used to compare the two.
//!
//!     filter [OPTIONS] -f QUERY [FILE]
use fzr_core::{Cancel, ChunkBuilder, Pool, Store};
use fzr_matcher::fields::{Template, parse_ranges};
use fzr_matcher::{Case, Criterion, Delimiter, Options, Scheme, Searcher, to_valid};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStringExt;

fn main() {
    let mut opts = Options::default();
    let (mut query, mut file) = (None, None);
    let (mut with_nth, mut accept_nth) = (None, None);
    let mut tiebreak = None;
    let mut chunk_bytes = 256 << 10;
    let mut args = std::env::args_os().skip(1).map(|a| to_valid(&a.into_vec()).into_owned());
    while let Some(arg) = args.next() {
        let (name, mut inline) = match arg.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n.to_string(), Some(v.to_string())),
            _ => (arg.clone(), None),
        };
        let mut value = || inline.take().or_else(|| args.next()).expect("missing value");
        match &name[..] {
            "-f" | "--filter" => query = Some(value()),
            "-e" | "--exact" => opts.exact = true,
            "-i" | "--ignore-case" => opts.case = Case::Ignore,
            "+i" | "--no-ignore-case" => opts.case = Case::Respect,
            "+x" | "--no-extended" => opts.extended = false,
            "+s" | "--no-sort" => opts.sort = false,
            "--literal" => opts.literal = true,
            "--tac" => opts.tac = true,
            "--algo" => opts.algo_v1 = value() == "v1",
            "--scheme" => {
                opts.scheme = match &value()[..] {
                    "default" => Scheme::Default,
                    "path" => Scheme::Path,
                    "history" => Scheme::History,
                    s => panic!("unknown scheme {s}"),
                }
            }
            "--tiebreak" => tiebreak = Some(Criterion::parse_list(&value()).unwrap()),
            "-n" | "--nth" => opts.nth = parse_ranges(&value()).unwrap(),
            "-d" | "--delimiter" => opts.delimiter = Delimiter::parse(&value()),
            "--with-nth" => with_nth = Some(Template::parse(&value()).unwrap()),
            "--accept-nth" => accept_nth = Some(Template::parse(&value()).unwrap()),
            // Not in fzf: how much text goes into one chunk.
            "--chunk" => chunk_bytes = value().parse().unwrap(),
            _ => file = Some(arg),
        }
    }
    opts.tiebreak = tiebreak.unwrap_or_else(|| Criterion::defaults(opts.scheme));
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
    results.write_sorted(&mut |i| {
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
