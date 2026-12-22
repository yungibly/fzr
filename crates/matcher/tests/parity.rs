//! Replays searches recorded from fzf with `parity.py --record`.
#[path = "../examples/filter/flags.rs"]
mod flags;

use fzr_core::{Cancel, ChunkBuilder, Pool, Snapshot, Store};
use fzr_matcher::Searcher;
use std::collections::HashMap;

fn items(name: &str, per_chunk: usize) -> Snapshot {
    let text = std::fs::read(format!("{}/tests/data/{name}.txt", env!("CARGO_MANIFEST_DIR")));
    let text = text.unwrap();
    let store = Store::new();
    let lines: Vec<&[u8]> = text.strip_suffix(b"\n").unwrap().split(|&b| b == b'\n').collect();
    for lines in lines.chunks(per_chunk) {
        let mut b = ChunkBuilder::new();
        lines.iter().for_each(|l| b.push(l));
        store.push(b);
    }
    store.snapshot()
}

#[test]
fn same_as_recorded() {
    let cases = include_str!("data/cases.tsv");
    let mut corpora: HashMap<(&str, usize), Snapshot> = HashMap::new();
    let pool = Pool::new(3);
    let mut failures = Vec::new();
    for case in cases.lines() {
        // Corpus, options, matches best first, and highlighted ranges of some.
        let fields: Vec<&str> = case.split('\t').collect();
        let [name, args @ .., order, lit] = &fields[..] else { panic!("bad case") };
        let mut query = String::new();
        let args = args.iter().map(|a| a.to_string());
        let opts = flags::parse(args, |flag, value| match flag {
            "--filter" => query = value(),
            _ => panic!("unknown flag {flag}"),
        });
        for per_chunk in [1 << 20, 23] {
            let items = corpora.entry((name, per_chunk)).or_insert_with(|| items(name, per_chunk));
            let mut searcher = Searcher::new(opts.clone(), pool.clone());
            let results = searcher.search(items, &query, &Cancel::new()).unwrap();
            let mut got = Vec::new();
            results.write_sorted(&mut |i| got.push(i.to_string()));
            let mut matches: Vec<u32> = (0..items.total).filter(|&i| results.contains(i)).collect();
            matches.truncate(5);
            let ranges = |&i: &u32| {
                let ranges = searcher.positions(&query, items.text(i));
                let ranges: Vec<_> = ranges.iter().map(|(a, b)| format!("{a}-{b}")).collect();
                format!("{i}:{}", ranges.join(","))
            };
            let got_lit: Vec<String> = matches.iter().map(ranges).collect();
            if got.join(" ") != *order || got_lit.join(";") != *lit {
                failures.push(format!("{case}\n  got {}\t{}", got.join(" "), got_lit.join(";")));
            }
        }
    }
    assert!(failures.is_empty(), "{} differ:\n{}", failures.len(), failures.join("\n"));
    assert!(cases.lines().count() >= 500);
}
