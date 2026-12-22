//! Every version of the vector code against fzf's own scores and the reference.
use fzr_core::chunk::ItemSpan;
use fzr_core::kernel::*;
use fzr_core::{Chunk, ChunkBuilder, Store, kernel_harness::verify};
use fzr_kern_c::{Forced, Isa, Kernel, Scratch};
use std::collections::BTreeMap;
use std::sync::Arc;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
    fn text(&mut self, len: usize, alphabet: &[u8]) -> Vec<u8> {
        (0..len).map(|_| alphabet[self.below(alphabet.len())]).collect()
    }
}

fn pattern(bytes: &[u8], case_sensitive: bool, scheme: Scheme) -> FuzzyPattern {
    let bytes = if case_sensitive { bytes.to_vec() } else { bytes.to_ascii_lowercase() };
    FuzzyPattern { bytes, case_sensitive, tables: Tables::new(scheme) }
}

/// A chunk of these items with `gap` before each but the first.
fn chunk<T: AsRef<[u8]>>(items: &[T], gap: &[u8]) -> Arc<Chunk> {
    let (mut text, mut spans) = (Vec::new(), Vec::new());
    for (i, item) in items.iter().map(T::as_ref).enumerate() {
        if i > 0 {
            text.extend(gap);
        }
        spans.push(ItemSpan { off: text.len() as u32, len: item.len() as u32 });
        text.extend(item);
    }
    Store::new().push(ChunkBuilder::from_block(text, spans))
}

/// Checks all versions of the kernel on a chunk of ASCII items.
fn check(p: &FuzzyPattern, c: &Chunk, scratch: &mut Scratch) {
    let score = |i| reference_score(p, c.text(i)).map(|score| Hit { item: i as u32, score });
    let want: Vec<Hit> = (0..c.len()).filter_map(score).collect();
    for isa in Isa::available() {
        let mut got = Vec::new();
        Kernel::with_isa(p, isa).run(c, None, scratch, &mut got);
        if let Some(i) = (0..want.len().max(got.len())).find(|&i| got.get(i) != want.get(i)) {
            let (got, want) = (got.get(i), want.get(i));
            let item = want.or(got).unwrap().item as usize;
            let (p, text) = (p.bytes.escape_ascii(), c.text(item).escape_ascii());
            panic!("{isa:?}, pattern {p}, item {item}: {text}\n got {got:?}\nwant {want:?}");
        }
    }
}

/// `FZR_ROUNDS` sets the number of rounds, `FZR_SEED` the first of three seeds.
#[test]
fn random_items() {
    let var = |name, default| std::env::var(name).map_or(default, |v| v.parse().unwrap());
    let (rounds, seed) = (var("FZR_ROUNDS", 300), var("FZR_SEED", 1));
    for seed in seed..seed + 3 {
        for choice in 0..Isa::available().len() {
            match choice {
                0 => verify::<Forced<0>>(seed as u64, rounds),
                1 => verify::<Forced<1>>(seed as u64, rounds),
                _ => verify::<Forced<2>>(seed as u64, rounds),
            }
        }
    }
}

/// Scores that fzf computed. `FZR_GOLDEN` names another file of them.
#[test]
fn scores_of_fzf() {
    let default = concat!(env!("CARGO_MANIFEST_DIR"), "/../core/tests/data/scores.tsv");
    let file = std::env::var("FZR_GOLDEN").unwrap_or_else(|_| default.into());
    let data = std::fs::read(&file).unwrap();
    let mut patterns: BTreeMap<[&[u8]; 3], Vec<[&[u8]; 2]>> = BTreeMap::new();
    for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        // An item may contain tabs itself.
        let mut f = line.splitn(4, |&b| b == b'\t');
        let key = [f.next().unwrap(), f.next().unwrap(), f.next().unwrap()];
        let rest = f.next().unwrap();
        let end = rest.iter().rposition(|&b| b == b'\t').unwrap();
        patterns.entry(key).or_default().push([&rest[..end], &rest[end + 1..]]);
    }
    assert!(!patterns.is_empty());
    let mut scratch = Scratch::default();
    for isa in Isa::available() {
        for (&[scheme, case, bytes], items) in &patterns {
            let scheme = match scheme {
                b"default" => Scheme::Default,
                b"path" => Scheme::Path,
                b"history" => Scheme::History,
                other => panic!("{}", other.escape_ascii()),
            };
            let p = pattern(bytes, case == b"true", scheme);
            // Often enough to fill a batch, so that all ways are taken.
            let texts: Vec<&[u8]> =
                (0..items.len().max(66)).map(|i| items[i % items.len()][0]).collect();
            let c = chunk(&texts, b"\n");
            let (mut hits, mut got) = (Vec::new(), vec![None; texts.len()]);
            Kernel::with_isa(&p, isa).run(&c, None, &mut scratch, &mut hits);
            for h in hits {
                got[h.item as usize] = Some(h.score);
            }
            for (i, got) in got.into_iter().enumerate() {
                let [text, want] = items[i % items.len()];
                let want = std::str::from_utf8(want).unwrap().parse().ok();
                let (p, text) = (bytes.escape_ascii(), text.escape_ascii());
                assert_eq!(got, want, "{isa:?} {scheme:?} {p} in {text}");
            }
        }
    }
}

/// Lengths around those where the code takes another way.
#[test]
fn unusual_lengths() {
    let mut r = Rng(7);
    let mut scratch = Scratch::default();
    let lens = [0, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 2000];
    for m in (1..=20).chain([31, 32, 61, 62, 63, 64, 65, 127, 128, 200]) {
        for alphabet in [&b"ab"[..], b"aB/_ ", b"abcdefghijklmno/."] {
            let sizes = |r: &mut Rng| {
                let n = lens[r.below(lens.len())];
                if r.below(2) == 0 { m + r.below(140) } else { n }
            };
            let items: Vec<Vec<u8>> = (0..200)
                .map(|_| {
                    let (len, few) = (sizes(&mut r), r.below(3) == 0);
                    // Some with most characters not in any pattern.
                    let mut t = r.text(len, if few { b"ab------------" } else { alphabet });
                    if r.below(4) == 0 {
                        t.make_ascii_uppercase();
                    }
                    t
                })
                .collect();
            let p = pattern(&r.text(m, alphabet), r.below(4) == 0, Scheme::Default);
            check(&p, &chunk(&items, b""), &mut scratch);
            check(&p, &chunk(&items, b"\n"), &mut scratch);
        }
    }
}

/// What lies between items must not count, even if the pattern has it.
#[test]
fn bytes_between_items() {
    let mut r = Rng(11);
    let mut scratch = Scratch::default();
    for gap in [&b""[..], b"\n", b"a", b"b", b"/", b"\r\n", b"ab", b"aaaaaaaa"] {
        for bytes in [&b"a"[..], b"ab", b"ba", b"a/b", b"\n", b"a\n", b"abababab", b"aaaaaaaaaaaa"]
        {
            let items: Vec<Vec<u8>> = (0..300)
                .map(|_| {
                    let len = r.below(90);
                    r.text(len, b"abA/-\n")
                })
                .collect();
            check(&pattern(bytes, false, Scheme::Default), &chunk(&items, gap), &mut scratch);
        }
    }
}

/// One item in a hundred is long, or all are.
#[test]
fn long_items() {
    let mut r = Rng(13);
    let mut scratch = Scratch::default();
    for one_in in [1, 5, 100] {
        let items: Vec<Vec<u8>> = (0..if one_in == 1 { 70 } else { 400 })
            .map(|_| {
                let len = if r.below(one_in) == 0 { 200 + r.below(9000) } else { r.below(80) };
                r.text(len, b"abcdefgh/-_ABCDEFGH ")
            })
            .collect();
        for bytes in [&b"a"[..], b"abc", b"hgfedcba", b"a/b/c/d/e/f/g", b"abcdefghabcdefghabcdefgh"]
        {
            check(&pattern(bytes, false, Scheme::Path), &chunk(&items, b"\n"), &mut scratch);
        }
    }
}

/// fzf uses its other algorithm where the matrix would be too large. That one
/// can find a match and give it a score of 0.
#[test]
fn greedy_algorithm() {
    let mut r = Rng(17);
    let mut scratch = Scratch::default();
    let mut items = vec![b"x".repeat(5), b"ab".repeat(600), b"a-b".repeat(400)];
    for len in [51_199, 51_200, 51_201, 60_000, 103_000] {
        items.push(r.text(len, b"ab-----------------"));
        let mut far = b"-".repeat(len);
        far[10] = b'a';
        *far.last_mut().unwrap() = b'b';
        items.push(far);
    }
    items.extend((0..100).map(|_| r.text(50, b"ab-")));
    let c = chunk(&items, b"\n");
    let mut zeros = 0;
    for bytes in [&b"a"[..], b"ab", b"abab", &b"ab".repeat(500), &b"ab".repeat(501)] {
        let p = pattern(bytes, false, Scheme::Default);
        check(&p, &c, &mut scratch);
        zeros += items.iter().filter(|t| reference_score(&p, t) == Some(0)).count();
    }
    assert!(zeros > 0);
}

/// Patterns that the tables of the vector code cannot hold.
#[test]
fn many_different_characters() {
    let mut r = Rng(19);
    let mut scratch = Scratch::default();
    let ascii: Vec<u8> = (0..128).collect();
    for m in 7..40 {
        // The first few contain `m` different characters in a row.
        let mut items: Vec<Vec<u8>> = (0..20).map(|i| ascii[i * 4..][..m].to_vec()).collect();
        items.extend((0..200).map(|_| r.text(100, &ascii)));
        let c = chunk(&items, b"");
        for item in &items[..20] {
            for case_sensitive in [false, true] {
                check(&pattern(item, case_sensitive, Scheme::History), &c, &mut scratch);
            }
        }
    }
}

/// Characters that differ in the bit that tells upper from lower case.
#[test]
fn only_letters_have_case() {
    let mut r = Rng(23);
    let mut scratch = Scratch::default();
    let alphabet = b"aA@`[{\\|]}^~_\x7f0\x10 \x00";
    let items: Vec<Vec<u8>> = (0..300).map(|_| r.text(24, alphabet)).collect();
    let c = chunk(&items, b"\n");
    for _ in 0..300 {
        let m = 1 + r.below(4);
        let p = pattern(&r.text(m, alphabet), r.below(2) == 0, Scheme::Default);
        check(&p, &c, &mut scratch);
    }
}

/// High scores: patterns whose every character gets the highest bonus, and
/// ones that stay just above and below what a byte can tell.
#[test]
fn highest_and_lowest_scores() {
    let mut scratch = Scratch::default();
    for m in 2..=63 {
        let mut items = vec![b" a".repeat(m), b"a".repeat(m), b"-a".repeat(m), b"xa".repeat(m)];
        for gap in [1, 3, 9, 20] {
            let sparse = b"a".iter().chain(&b"x".repeat(gap)).copied().collect::<Vec<_>>();
            items.push(sparse.repeat(m));
            items.push([&sparse.repeat(m / 2)[..], &b" a".repeat(m - m / 2)].concat());
            items.push([&b" a".repeat(m / 2)[..], &sparse.repeat(m - m / 2)].concat());
        }
        let items: Vec<_> = items.iter().cycle().take(130).collect();
        check(&pattern(&b"a".repeat(m), false, Scheme::Default), &chunk(&items, b""), &mut scratch);
    }
}

/// Candidates, dead items and non-ASCII items, with batches in between.
#[test]
fn items_to_skip() {
    let mut r = Rng(29);
    let mut scratch = Scratch::default();
    for density in [1, 2, 10, 60] {
        let items: Vec<Vec<u8>> = (0..500)
            .map(|i| {
                let mut t = r.text(40, b"abc/");
                if i % 7 == 0 {
                    t.extend("ä".as_bytes());
                }
                t
            })
            .collect();
        let c = chunk(&items, b"\n");
        (0..100).for_each(|_| c.kill(r.below(500)));
        let mut candidates = vec![0u64; 8];
        for i in 0..500 {
            candidates[i / 64] |= ((r.below(density) == 0) as u64) << (i % 64);
        }
        let p = pattern(b"abc", false, Scheme::Default);
        let wanted = |i: &usize| {
            candidates[i / 64] >> (i % 64) & 1 == 1 && !c.is_dead(*i) && items[*i].is_ascii()
        };
        let score =
            |i: usize| reference_score(&p, &items[i]).map(|score| Hit { item: i as u32, score });
        let want: Vec<Hit> = (0..500).filter(wanted).filter_map(score).collect();
        assert!(!want.is_empty());
        for isa in Isa::available() {
            // Appends to what is there.
            let mut got = vec![Hit { item: 1, score: 2 }];
            Kernel::with_isa(&p, isa).run(&c, Some(&candidates), &mut scratch, &mut got);
            assert_eq!(got[1..], want, "{isa:?}");
        }
    }
}

#[test]
fn empty_chunk() {
    let c = chunk::<&[u8]>(&[], b"");
    check(&pattern(b"a", false, Scheme::Default), &c, &mut Scratch::default());
}
