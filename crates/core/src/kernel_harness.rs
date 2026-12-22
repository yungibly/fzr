//! Checks and times any [`FuzzyKernel`] the same way, so kernels can be compared.
use crate::kernel::*;
use crate::{Chunk, ChunkBuilder, Pool, Store};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const QUERIES: &[&str] = &[
    "a", "e", "/", "sr", "src", "test", "linuxdrvnet", "chrbrowsui", "webkitlayouttest",
    "contentbrowserrenderer", "zzzzqqq", "README", "x86/kvm",
];

fn chunks(lines: &mut dyn Iterator<Item = &[u8]>, bytes: usize) -> Vec<Arc<Chunk>> {
    let store = Store::new();
    let mut b = ChunkBuilder::new();
    for l in lines {
        b.push(l);
        if b.text_bytes() >= bytes {
            store.push(std::mem::take(&mut b));
        }
    }
    store.push(b);
    store.snapshot().chunks
}

fn pattern(q: &str, scheme: Scheme) -> FuzzyPattern {
    FuzzyPattern {
        bytes: q.into(),
        case_sensitive: q.bytes().any(|b| b.is_ascii_uppercase()),
        tables: Tables::new(scheme),
    }
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// Compares a kernel with the reference on random items of many shapes, with
/// and without candidate sets, dead items and non-ASCII items. Panics on the
/// first difference.
pub fn verify<K: FuzzyKernel>(seed: u64, rounds: usize) {
    let mut r = Rng(seed | 1);
    let mut scratch = K::Scratch::default();
    let mut out = Vec::new();
    for round in 0..rounds {
        let alphabet: &[u8] = match r.below(3) {
            0 => b"abAB1/_- .,",
            1 => b"ab",
            _ => b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/._-~@[`{|: \t",
        };
        let max = [3, 20, 70, 140, 300, 5000][r.below(6)];
        let items = if max > 1000 { 1 + r.below(40) } else { r.below(400) };
        let mut lines: Vec<Vec<u8>> = (0..items)
            .map(|_| (0..r.below(max + 1)).map(|_| alphabet[r.below(alphabet.len())]).collect())
            .collect();
        for l in &mut lines {
            if r.below(50) == 0 {
                l.extend("é".as_bytes());
            }
        }
        if round % 97 == 0 {
            lines.push(alphabet.iter().copied().cycle().take(60_000).collect());
        }
        let m = if r.below(10) == 0 { 1 + r.below(200) } else { 1 + r.below(16) };
        let mut pat: Vec<u8> = Vec::new();
        // Half of the patterns are cut from an item, so that they match.
        if r.below(2) == 0 && !lines.is_empty() {
            let l = &lines[r.below(lines.len())];
            let mut at = 0;
            while at < l.len() && pat.len() < m {
                if l[at] < 128 {
                    pat.push(l[at]);
                }
                at += 1 + r.below(4) * r.below(2);
            }
        }
        if pat.is_empty() {
            pat = (0..m).map(|_| alphabet[r.below(alphabet.len())]).collect();
        }
        let case_sensitive = r.below(3) == 0;
        if !case_sensitive {
            pat.make_ascii_lowercase();
        }
        let scheme = [Scheme::Default, Scheme::Path, Scheme::History][r.below(3)];
        let p = FuzzyPattern { bytes: pat, case_sensitive, tables: Tables::new(scheme) };
        let kernel = K::new(&p);
        for c in chunks(&mut lines.iter().map(|l| &l[..]), 1 << 16) {
            for i in 0..c.len() {
                if r.below(40) == 0 {
                    c.kill(i);
                }
            }
            let cand: Option<Vec<u64>> = (r.below(2) == 0)
                .then(|| (0..c.len().div_ceil(64)).map(|_| r.0 ^ { r.below(9); r.0 }).collect());
            let want: Vec<Hit> = (0..c.len())
                .filter(|&i| {
                    !c.is_dead(i)
                        && c.text(i).is_ascii()
                        && cand.as_ref().is_none_or(|b| b[i / 64] >> (i % 64) & 1 == 1)
                })
                .filter_map(|i| {
                    let score = reference_score(&p, c.text(i))?;
                    Some(Hit { item: i as u32, score })
                })
                .collect();
            out.clear();
            kernel.run(&c, cand.as_deref(), &mut scratch, &mut out);
            if out != want {
                let bad = (0..want.len().max(out.len())).find(|&k| out.get(k) != want.get(k)).unwrap();
                let show = |h: Option<&Hit>| {
                    h.map(|h| (h.score, String::from_utf8_lossy(c.text(h.item as usize)).into_owned()))
                };
                panic!(
                    "round {round}: pattern {:?} case_sensitive={case_sensitive} {scheme:?}\n got {:?}\nwant {:?}",
                    String::from_utf8_lossy(&p.bytes), show(out.get(bad)), show(want.get(bad))
                );
            }
        }
    }
}

/// Times each query over a file of lines: best of several runs, on one thread
/// and on the whole pool. `hits` lets two kernels be compared for equality.
pub fn bench<K: FuzzyKernel>(name: &str, corpus: &str) {
    let data = std::fs::read(corpus).expect("corpus");
    let chunks = chunks(&mut data.split(|&b| b == b'\n').filter(|l| !l.is_empty()), 256 << 10);
    let items: usize = chunks.iter().map(|c| c.len()).sum();
    for c in &chunks {
        c.meta();
    }
    let pool = Pool::new(0);
    let state: Vec<_> =
        (0..pool.threads()).map(|_| Mutex::new((K::Scratch::default(), Vec::new()))).collect();
    println!("{name}: {items} items, {} chunks", chunks.len());
    println!("{:<24}{:>9}{:>12}{:>12}{:>10}", "query", "hits", "1 thread", "all threads", "ns/item");
    let (mut sum1, mut sum_n) = (0.0, 0.0);
    for q in QUERIES {
        let p = pattern(q, Scheme::Default);
        let time = |parallel: bool, runs: usize| {
            let (mut best, mut hits) = (f64::MAX, 0);
            for _ in 0..runs {
                state.iter().for_each(|s| s.lock().unwrap().1.clear());
                let t = Instant::now();
                let k = K::new(&p);
                let work = |w: usize, c: usize| {
                    let (scratch, out) = &mut *state[w].lock().unwrap();
                    k.run(&chunks[c], None, scratch, out);
                };
                if parallel {
                    pool.run(chunks.len(), work);
                } else {
                    (0..chunks.len()).for_each(|c| work(0, c));
                }
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
                hits = state.iter().map(|s| s.lock().unwrap().1.len()).sum();
            }
            (best, hits)
        };
        let (one, hits) = time(false, 5);
        let (all, _) = time(true, 12);
        sum1 += one;
        sum_n += all;
        println!("{q:<24}{hits:>9}{one:>10.2}ms{all:>10.2}ms{:>10.1}", one * 1e6 / items as f64);
    }
    println!("{:<33}{sum1:>10.2}ms{sum_n:>10.2}ms", "total");
}

/// The scalar reference as a kernel: a floor to compare against.
pub struct Reference(FuzzyPattern);
impl FuzzyKernel for Reference {
    type Scratch = ();
    fn new(p: &FuzzyPattern) -> Self {
        Reference(p.clone())
    }
    fn run(&self, c: &Chunk, cand: Option<&[u64]>, _: &mut (), out: &mut Vec<Hit>) {
        let meta = c.meta();
        for i in 0..c.len() {
            let has = |b: &[u64]| b[i / 64] >> (i % 64) & 1 == 1;
            if has(&meta.non_ascii) || c.is_dead(i) || cand.is_some_and(|b| !has(b)) {
                continue;
            }
            if let Some(score) = reference_score(&self.0, c.text(i)) {
                out.push(Hit { item: i as u32, score });
            }
        }
    }
}

#[cfg(test)]
#[test]
fn reference_passes_its_own_check() {
    verify::<Reference>(1, 300);
}
