//! Every instruction set this CPU has, against the scalar reference.
use crate::{Isa, Kernel, Scratch};
use fzr_core::kernel::*;
use fzr_core::kernel_harness::verify;
use fzr_core::{Chunk, ChunkBuilder, Store};
use std::sync::Arc;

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
                let rounds = std::env::var("FZR_VERIFY").map_or(400, |r| r.parse().unwrap());
                (1..=8).for_each(|seed| verify::<Forced>(seed * 7919, rounds));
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
