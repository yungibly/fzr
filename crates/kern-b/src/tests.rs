use super::*;
use fzr_core::kernel_harness::verify;
use fzr_core::{ChunkBuilder, ItemSpan, Store};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Runs a chunk through both ways of finding matches, which must agree.
fn run_twice(k: &Kernel, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch) -> Vec<Hit> {
    let [few, most] = [0, 256].map(|rate| {
        let mut out = Vec::new();
        k.rate.store(rate, Relaxed);
        k.run(c, cand, s, &mut out);
        out
    });
    assert_eq!(few, most, "{:?}", k.isa);
    few
}

/// The kernel with one of `Isa::ALL`.
struct On<const ISA: usize>(Kernel);
impl<const ISA: usize> FuzzyKernel for On<ISA> {
    type Scratch = Scratch;
    fn new(p: &FuzzyPattern) -> Self {
        On(Kernel::with_isa(p, Isa::ALL[ISA]))
    }
    fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        out.extend(run_twice(&self.0, c, cand, s));
    }
}

fn var(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |s| s.parse().unwrap())
}

/// Set FZR_SEED and FZR_ROUNDS to look further.
fn random<const ISA: usize>() {
    if Isa::ALL[ISA].available() {
        verify::<On<ISA>>(var("FZR_SEED", 1) as u64, var("FZR_ROUNDS", 500));
    }
}
#[test]
fn random_avx512() {
    random::<0>();
}
#[test]
fn random_avx2() {
    random::<1>();
}
#[test]
fn random_neon() {
    random::<2>();
}
#[test]
fn random_baseline() {
    random::<3>();
}

fn build(b: ChunkBuilder) -> Arc<Chunk> {
    let store = Store::new();
    store.push(b);
    store.snapshot().chunks[0].clone()
}

/// Compares all kernels' hits in a chunk with the reference.
fn check(p: &FuzzyPattern, c: &Chunk) {
    let mut s = Scratch::default();
    let score = |i| reference_score(p, c.text(i)).map(|score| Hit { item: i as u32, score });
    let want: Vec<Hit> = (0..c.len()).filter_map(score).collect();
    for isa in Isa::ALL.into_iter().filter(|i| i.available()) {
        let got = run_twice(&Kernel::with_isa(p, isa), c, None, &mut s);
        if got != want {
            let k = (0..).find(|&k| got.get(k) != want.get(k)).unwrap();
            let (got, want) = (got.get(k), want.get(k));
            let item = got.or(want).unwrap().item as usize;
            let show = |b: &[u8]| String::from_utf8_lossy(&b[..b.len().min(300)]).into_owned();
            panic!(
                "{isa:?} {:?} in {:?}: {got:?}, not {want:?}",
                show(&p.bytes),
                show(c.text(item))
            );
        }
    }
}

fn pattern(bytes: &[u8], case_sensitive: bool, scheme: Scheme) -> FuzzyPattern {
    FuzzyPattern { bytes: bytes.into(), case_sensitive, tables: Tables::new(scheme) }
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (self.0 >> 33) as usize % n
    }
}

/// Scores that fzf itself gave, from the core's tests or the file FZR_GOLDEN.
#[test]
fn scores_from_fzf() {
    let file = std::env::var("FZR_GOLDEN")
        .unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../core/tests/data/scores.tsv").into());
    let data = std::fs::read(file).unwrap();
    let mut by_pattern = BTreeMap::<_, Vec<_>>::new();
    for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let mut f = line.splitn(4, |&b| b == b'\t');
        let mut next = || f.next().unwrap();
        let (scheme, case_sensitive, p) = (next(), next() == b"true", next());
        // The text may have tabs.
        let rest = next();
        let tab = rest.iter().rposition(|&b| b == b'\t').unwrap();
        let score: Option<u16> = std::str::from_utf8(&rest[tab + 1..]).unwrap().parse().ok();
        by_pattern.entry((scheme, case_sensitive, p)).or_default().push((&rest[..tab], score));
    }
    let mut s = Scratch::default();
    let mut lines = 0;
    for ((scheme, case_sensitive, p), items) in by_pattern {
        let scheme = match scheme {
            b"default" => Scheme::Default,
            b"path" => Scheme::Path,
            b"history" => Scheme::History,
            _ => panic!("unknown scheme"),
        };
        let mut b = ChunkBuilder::new();
        items.iter().for_each(|(text, _)| b.push(text));
        let c = build(b);
        let hit = |(i, (_, score)): (usize, &(_, Option<u16>))| {
            score.map(|score| Hit { item: i as u32, score })
        };
        let want: Vec<Hit> = items.iter().enumerate().filter_map(hit).collect();
        for isa in Isa::ALL.into_iter().filter(|i| i.available()) {
            let k = Kernel::with_isa(&pattern(p, case_sensitive, scheme), isa);
            let got = run_twice(&k, &c, None, &mut s);
            assert_eq!(got, want, "{isa:?} {:?} {scheme:?}", String::from_utf8_lossy(p));
        }
        lines += items.len();
    }
    assert!(lines > 1000);
}

/// Items of lengths around those where the code changes its ways, with other
/// text between them or none, up to the very end of a chunk.
#[test]
fn item_lengths_and_places() {
    const LENGTHS: [usize; 24] = [
        0, 1, 2, 3, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129, 191, 192, 193, 253, 254, 255,
        256, 257, 700,
    ];
    let mut r = Rng(var("FZR_SEED", 7) as u64);
    for round in 0..var("FZR_ROUNDS", 500) {
        let alphabet: &[u8] = [&b"ab"[..], b"abB/ x", b"ab/_-xyzABZ01 "][r.below(3)];
        let mut text = Vec::new();
        let mut items = Vec::new();
        for _ in 0..1 + r.below(300) {
            for _ in 0..[0, 1, 1, 70][r.below(4)] * r.below(2) {
                text.push(b"\nab\xff"[r.below(4)]);
            }
            let len = if round % 2 == 0 { LENGTHS[r.below(24)] } else { r.below(20) };
            items.push(ItemSpan { off: text.len() as u32, len: len as u32 });
            // Some have next to nothing but `x`, for long gaps.
            let rare = r.below(4) == 0;
            for _ in 0..len {
                text.push(if rare && r.below(30) > 0 {
                    b'x'
                } else {
                    alphabet[r.below(alphabet.len())]
                });
            }
        }
        let c = build(ChunkBuilder::from_block(text, items));
        let m =
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130][r.below(20)];
        let case_sensitive = r.below(3) == 0;
        let mut p: Vec<u8> = (0..m).map(|_| alphabet[r.below(alphabet.len())]).collect();
        if !case_sensitive {
            p.make_ascii_lowercase();
        }
        check(
            &pattern(
                &p,
                case_sensitive,
                [Scheme::Default, Scheme::Path, Scheme::History][r.below(3)],
            ),
            &c,
        );
    }
}

/// Where fzf gives up on its better algorithm, or on its score.
#[test]
fn very_long_items_and_patterns() {
    let mut r = Rng(3);
    let alphabet = b"abcdefgh/_AB";
    let mut line = |len: usize| (0..len).map(|_| alphabet[r.below(12)]).collect::<Vec<u8>>();
    let items =
        [V2_MAX_CELLS + 1, 5, V2_MAX_CELLS, V2_MAX_CELLS / 2, V2_MAX_CELLS / 2 + 1, 6000, 70_000]
            .map(&mut line);
    for p in [&b"a"[..], b"B", b"z", b"ab", b"/a", b"aba", b"abcdefghabcdefghab"] {
        let mut b = ChunkBuilder::new();
        items.iter().for_each(|i| b.push(i));
        check(&pattern(p, p == b"B", Scheme::Default), &build(b));
    }
    // One more than fzf's better algorithm takes, and scores that do not fit.
    for m in [V2_MAX_PATTERN, V2_MAX_PATTERN + 1, 3000] {
        let mut b = ChunkBuilder::new();
        b.push(&b"a".repeat(m - 1));
        b.push(&b"a".repeat(m));
        b.push(&b"_a".repeat(m + 10));
        b.push(&[&b"a-".repeat(m)[..], b"b"].concat());
        // Loses more in gaps than the first algorithm's score can hold.
        b.push(&[&b"a".repeat(m / 2)[..], &b"-".repeat(90_000), &b"a".repeat(m)].concat());
        check(&pattern(&b"a".repeat(m), true, Scheme::Path), &build(b));
    }
}

#[test]
fn candidates_and_dead_items() {
    let mut b = ChunkBuilder::new();
    (0..200).for_each(|_| b.push(b"some/item"));
    let c = build(b);
    c.kill(3);
    c.kill(130);
    let cand = [0b1111, !0, 1 << 1 | 1 << 2, 1];
    for isa in Isa::ALL.into_iter().filter(|i| i.available()) {
        for p in ["m", "si", "someitem", "some/itemsome/item"] {
            let k = Kernel::with_isa(&pattern(p.as_bytes(), false, Scheme::Default), isa);
            let hits = run_twice(&k, &c, Some(&cand), &mut Scratch::default());
            let got: Vec<u32> = hits.iter().map(|h| h.item).collect();
            let want = [0, 1, 2].into_iter().chain(64..128).chain([129]).chain([192]);
            assert!(
                if p.len() > 9 { got.is_empty() } else { got.into_iter().eq(want) },
                "{isa:?} {p}"
            );
        }
    }
}
