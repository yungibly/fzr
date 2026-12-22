//! Every instruction set this CPU has, against the scalar reference.
use crate::kernel::{Counts, Isa, Kernel, Scratch};
use fzr_core::kernel::*;
use fzr_core::kernel_harness::verify;
use fzr_core::{Chunk, ChunkBuilder, ItemSpan, Store};
use std::sync::Arc;

/// Without optimisation, the full set takes minutes.
const THOROUGH: bool = !cfg!(debug_assertions);

macro_rules! isa_tests {
    ($($module:ident $isa:expr;)*) => {$(mod $module {
        use super::*;
        struct Forced(Kernel);
        impl FuzzyKernel for Forced {
            type Scratch = Scratch;
            fn new(p: &FuzzyPattern) -> Self {
                Forced(Kernel::with_isa(p, $isa))
            }
            fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
                self.0.run(c, cand, s, out)
            }
        }
        #[test]
        fn random_items() {
            if $isa.available() {
                // FZR_VERIFY=ROUNDS raises the number of rounds per seed.
                let rounds = if THOROUGH { 400 } else { 40 };
                let rounds = std::env::var("FZR_VERIFY").map_or(rounds, |r| r.parse().unwrap());
                (1..=8).for_each(|seed| verify::<Forced>(seed * 7919, rounds));
            }
        }
        #[test]
        fn every_distance() {
            if $isa.available() {
                check_distances($isa);
            }
        }
        #[test]
        fn every_pattern_length() {
            if $isa.available() {
                check_pattern_lengths($isa);
            }
        }
        #[test]
        fn nothing_but_matches() {
            if $isa.available() {
                check_matches($isa);
            }
        }
        #[test]
        fn mixed_lengths() {
            if $isa.available() {
                (1..=300).for_each(|seed| mixed($isa, seed));
            }
        }
        #[test]
        fn single_characters() {
            if $isa.available() {
                (1..=60).for_each(|seed| check_counts($isa, seed));
            }
        }
        #[test]
        fn scores_from_fzf() {
            if $isa.available() {
                golden($isa);
            }
        }
    })*};
}
isa_tests! {
    avx512vbmi2 Isa::Avx512Vbmi2;
    avx512 Isa::Avx512;
    avx2 Isa::Avx2;
    sse41 Isa::Sse41;
    neon Isa::Neon;
    portable Isa::Portable;
}

fn chunk(items: &[&[u8]]) -> Arc<Chunk> {
    let (store, mut b) = (Store::new(), ChunkBuilder::new());
    items.iter().for_each(|i| b.push(i));
    store.push(b);
    store.snapshot().chunks[0].clone()
}

/// Compares a kernel's hits among `items` with the reference.
fn check(isa: Isa, p: &FuzzyPattern, items: &[Vec<u8>]) {
    let texts: Vec<&[u8]> = items.iter().map(|i| &i[..]).collect();
    let mut out = Vec::new();
    Kernel::with_isa(p, isa).run(&chunk(&texts), None, &mut Scratch::default(), &mut out);
    let mut got = vec![None; items.len()];
    out.iter().for_each(|h| got[h.item as usize] = Some(h.score));
    for (text, got) in items.iter().zip(got) {
        let show = String::from_utf8_lossy;
        assert_eq!(got, reference_score(p, text), "{isa:?} {:?} {:?}", show(&p.bytes), show(text));
    }
}

fn pattern(bytes: &[u8]) -> FuzzyPattern {
    FuzzyPattern {
        bytes: bytes.into(),
        case_sensitive: false,
        tables: Tables::new(Scheme::Default),
    }
}

/// The pattern's characters lie any number of others apart. Short items in
/// between keep the average length low, which decides how items are read.
fn check_distances(isa: Isa) {
    for p in [&b"ab"[..], b"abc", b"a/bc", b"abcde"] {
        for short in [0, 15] {
            let mut items = Vec::new();
            for gap in 0..1100 {
                let (first, rest) = p.split_at(p.len() / 2);
                items.push([first, &vec![b'-'; gap], rest].concat());
                items.extend(vec![p.to_vec(); short]);
            }
            check(isa, &pattern(p), &items);
        }
    }
}

/// Patterns up to and beyond the longest that the vector code takes.
fn check_pattern_lengths(isa: Isa) {
    for m in (1..=140).step_by(if THOROUGH { 1 } else { 9 }) {
        let p: Vec<u8> = (0..m).map(|i| b'a' + (i * i % 23) as u8).collect();
        let spread = |by: &[u8]| p.iter().flat_map(|&c| [&[c], by].concat()).collect::<Vec<u8>>();
        let mut items = vec![
            p.clone(),
            p.repeat(2),
            p[1..].to_vec(),
            p[..m - 1].to_vec(),
            [&p[..m - 1], &p[..]].concat(),
            p.to_ascii_uppercase(),
            spread(b"-"),
            spread(b"/x"),
            spread(b"________"),
        ];
        // On both sides of the size from which fzf uses its greedy algorithm,
        // which takes the first match although the last is better.
        for n in V2_MAX_CELLS / m - 1..V2_MAX_CELLS / m + 2 {
            let mut text = spread(b"-");
            text.resize(n - m, b'-');
            text.extend(&p);
            items.push(text);
        }
        // Each character once more, after a match and in its middle.
        items.extend(p.iter().map(|&c| [&p[..], &[c]].concat()));
        items.extend(p.iter().map(|&c| [&p[..m / 2], &[c], &p[m / 2..]].concat()));
        check(isa, &pattern(&p), &items);
    }
}

/// So many matches in a row that items are no longer tested before they are
/// scored. They are of one length, with scores from the lowest to the highest,
/// so that every group has some that do not fit in 8 bits.
fn check_matches(isa: Isa) {
    for m in [1, 2, 3, 4, 5, 9, 10, 11, 16, 17, 31, 32, 33, 60, 100] {
        let p: Vec<u8> = (0..m).map(|i| b'a' + (i * i % 23) as u8).collect();
        let items: Vec<Vec<u8>> = (0..1200)
            .map(|i| {
                let apart = i * 7 % (m + 1);
                let mut text: Vec<u8> = p[..apart].iter().flat_map(|&c| [c, b'x']).collect();
                text.extend(&p[apart..]);
                text.resize(2 * m, b'-');
                text
            })
            .collect();
        check(isa, &pattern(&p), &items);
    }
}

/// Chunks of items whose lengths range from 0 to beyond every limit that code
/// treats differently, with text between them that belongs to none, and
/// candidates from all to hardly any.
fn mixed(isa: Isa, seed: u64) {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut random = |below| random(&mut state, below);
    const TEXT: &[u8] = b"abABc/_ .xyzZ019-";
    let pattern: &[&[u8]] = &[
        b"a",
        b"/",
        b"ab",
        b"aa",
        b"a/b",
        b"abc",
        b"abca",
        b"abc/",
        b"xyz1",
        b"abcab",
        b"a-b_c/x",
        b"abcabcabcabcabcabc",
        b"xyz/abc/xyz/abc/xyz/abc/xyz/abc/xyz/abc",
    ];
    let p = FuzzyPattern {
        bytes: pattern[random(pattern.len())].into(),
        case_sensitive: random(2) == 0,
        tables: Tables::new([Scheme::Default, Scheme::Path, Scheme::History][random(3)]),
    };
    // Few characters of the pattern among many others, or the reverse.
    let share = [1, 5, 50, 100][random(4)];
    let longest = [40, 300, 1200, 60_000][random(4)];
    let (mut text, mut items) = (Vec::new(), Vec::new());
    for _ in 0..random(if longest > 2000 { 30 } else { 500 }) {
        let filler = if random(4) == 0 { random(200) } else { 0 };
        text.extend((0..filler).map(|_| TEXT[random(TEXT.len())]));
        let len = if random(20) == 0 { random(longest) } else { random(longest.min(100)) };
        items.push(ItemSpan { off: text.len() as u32, len: len as u32 });
        for _ in 0..len {
            let from = if random(100) < share { &p.bytes[..] } else { TEXT };
            text.push(from[random(from.len())]);
        }
    }
    let (n, store) = (items.len(), Store::new());
    store.push(ChunkBuilder::from_block(text, items));
    let Some(c) = store.snapshot().chunks.first().cloned() else { return };
    let few = [1, 2, 64, 200][random(4)];
    let candidates: Vec<u64> = (0..n.div_ceil(64))
        .map(|_| (0..64).fold(0, |b, i| b | u64::from(random(few) == 0) << i))
        .collect();
    let want: Vec<Hit> = (0..n)
        .filter(|i| candidates[i / 64] >> (i % 64) & 1 == 1)
        .filter_map(|i| Some(Hit { item: i as u32, score: reference_score(&p, c.text(i))? }))
        .collect();
    let mut out = Vec::new();
    Kernel::with_isa(&p, isa).run(&c, Some(&candidates), &mut Scratch::default(), &mut out);
    let wrong = out.iter().zip(&want).find(|(a, b)| a != b);
    let pattern = String::from_utf8_lossy(&p.bytes);
    assert_eq!(wrong, None, "{isa:?} seed {seed} pattern {pattern:?}");
    assert_eq!(out.len(), want.len(), "{isa:?} seed {seed} pattern {pattern:?}");
}

fn random(state: &mut u64, below: usize) -> usize {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*state >> 33) as usize % below
}

/// Single characters under each rule for which occurrence counts.
fn check_counts(isa: Isa, seed: u64) {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut random = |below| random(&mut state, below);
    const TEXT: &[u8] = b"abAB/_ .x9";
    let longest = [5, 40, 300, 1500][random(4)];
    let items: Vec<Vec<u8>> = (0..300)
        .map(|_| (0..random(longest)).map(|_| TEXT[random(TEXT.len())]).collect())
        .collect();
    let texts: Vec<&[u8]> = items.iter().map(|i| &i[..]).collect();
    let chunk = chunk(&texts);
    let p = FuzzyPattern {
        bytes: vec![b"ab/_ .9"[random(7)]],
        case_sensitive: random(2) == 0,
        tables: Tables::new([Scheme::Default, Scheme::Path, Scheme::History][random(3)]),
    };
    for counts in [Counts::First, Counts::Last, Counts::Best] {
        let score = |text: &[u8]| {
            let mut prev = p.tables.initial;
            let mut bonuses = Vec::new();
            for &b in text {
                let class = p.tables.class[b as usize];
                let folded = if p.case_sensitive { b } else { b.to_ascii_lowercase() };
                if folded == p.bytes[0] {
                    bonuses.push(p.tables.bonus[prev as usize][class as usize]);
                }
                prev = class;
            }
            let mut at_boundary = bonuses.iter().filter(|b| **b >= BONUS_BOUNDARY);
            let decided = match counts {
                Counts::First => at_boundary.next(),
                Counts::Last => at_boundary.next_back(),
                Counts::Best => None,
            };
            let bonus = decided.or(bonuses.iter().max())?;
            Some((SCORE_MATCH + bonus * FIRST_CHAR_MULTIPLIER) as u16)
        };
        let mut out = Vec::new();
        Kernel::build(&p, counts, isa).run(&chunk, None, &mut Scratch::default(), &mut out);
        let hit = |(i, text): (usize, &Vec<u8>)| Some(Hit { item: i as u32, score: score(text)? });
        let want: Vec<Hit> = items.iter().enumerate().filter_map(hit).collect();
        assert_eq!(out, want, "{isa:?} {counts:?} seed {seed} {:?}", char::from(p.bytes[0]));
    }
}

/// Checks scores that fzf itself gave. FZR_GOLDEN names a file with more.
fn golden(isa: Isa) {
    let file = std::env::var("FZR_GOLDEN").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../core/tests/data/scores.tsv").into()
    });
    let data = std::fs::read_to_string(file).unwrap();
    // Items that share a pattern form one chunk.
    let mut cases = std::collections::HashMap::<_, Vec<(&str, Option<u16>)>>::new();
    for line in data.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let [scheme, cs, pat, text, want] = f[..] else { panic!("bad line {line:?}") };
        cases.entry((scheme, cs, pat)).or_default().push((text, want.parse().ok()));
    }
    let (mut scratch, mut out, mut checked) = (Scratch::default(), Vec::new(), 0);
    for ((scheme, cs, pat), items) in cases {
        let scheme = match scheme {
            "default" => Scheme::Default,
            "path" => Scheme::Path,
            _ => Scheme::History,
        };
        let p = FuzzyPattern {
            bytes: pat.into(),
            case_sensitive: cs == "true",
            tables: Tables::new(scheme),
        };
        let texts: Vec<&[u8]> = items.iter().map(|i| i.0.as_bytes()).collect();
        out.clear();
        Kernel::with_isa(&p, isa).run(&chunk(&texts), None, &mut scratch, &mut out);
        let mut got = vec![None; items.len()];
        out.iter().for_each(|h| got[h.item as usize] = Some(h.score));
        for (&(text, want), got) in items.iter().zip(got) {
            assert_eq!(got, want, "{isa:?} {scheme:?} {cs} {pat:?} {text:?}");
        }
        checked += items.len();
    }
    assert!(checked > 1000, "only {checked} cases");
}
