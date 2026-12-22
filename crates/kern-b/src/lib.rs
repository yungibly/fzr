//! A [`FuzzyKernel`] that visits only the positions where pattern characters
//! occur.
mod cell;
mod lanes;
mod layout;
mod long;
#[cfg(target_arch = "aarch64")]
mod neon;
mod plan;
mod simd;
mod single;
mod sparse;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use fzr_core::Chunk;
use fzr_core::kernel::*;
use layout::{Items, Layout};
use plan::Plan;
use simd::Simd;

/// An instruction set the kernel is compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// AVX-512 with VBMI and VBMI2: Intel since Ice Lake, AMD since Zen 4.
    Avx512,
    Avx2,
    Neon,
    /// What every CPU of the architecture has.
    Baseline,
}

impl Isa {
    /// All of them, fastest first.
    pub const ALL: [Isa; 4] = [Isa::Avx512, Isa::Avx2, Isa::Neon, Isa::Baseline];

    pub fn available(self) -> bool {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => {
                Isa::Avx2.available()
                    && is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512dq")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512vbmi")
                    && is_x86_feature_detected!("avx512vbmi2")
            }
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("bmi1")
                    && is_x86_feature_detected!("bmi2")
                    && is_x86_feature_detected!("lzcnt")
                    && is_x86_feature_detected!("popcnt")
            }
            Isa::Neon => cfg!(target_arch = "aarch64"),
            Isa::Baseline => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }
    /// The fastest one this machine has.
    pub fn detect() -> Isa {
        Isa::ALL.into_iter().find(|i| i.available()).unwrap()
    }
}

/// The kernel, compiled for whatever instruction set the machine has.
pub struct Kernel {
    plan: Plan,
    /// For patterns short enough for `lanes`.
    tables: Option<lanes::Tables>,
    isa: Isa,
}

#[derive(Default)]
pub struct Scratch {
    /// The items to look at, as bits.
    wanted: Vec<u64>,
    /// Those that match, among others perhaps, and all items' scores.
    found: Vec<u64>,
    scores: Vec<u16>,
    layout: Layout,
    /// Items of up to 64 bytes, of up to 128, and longer ones.
    short: Vec<u32>,
    medium: Vec<u32>,
    long: Vec<u32>,
    /// What `sparse` has found.
    hits: Vec<(u32, u128)>,
    single: single::Buffers,
    sparse: sparse::Buffers,
    lanes: lanes::Buffers,
    longs: long::Buffers,
}

impl Kernel {
    /// Panics if the machine does not have `isa`.
    pub fn with_isa(pattern: &FuzzyPattern, isa: Isa) -> Kernel {
        assert!(isa.available());
        let plan = Plan::new(pattern);
        Kernel { tables: lanes::Tables::new(&plan), plan, isa }
    }
    pub fn isa(&self) -> Isa {
        self.isa
    }

    /// Fills in `wanted` and returns how many there are.
    #[inline(always)]
    unsafe fn select<S: Simd>(&self, chunk: &Chunk, candidates: Option<&[u64]>, wanted: &mut Vec<u64>) -> usize {
        let meta = chunk.meta();
        let some_dead = chunk.dead_count() > 0;
        let mut count = 0;
        wanted.clear();
        for (w, sigs) in meta.sig.chunks(64).enumerate() {
            // SAFETY: the caller promises that the CPU supports `S`.
            let mut set = unsafe { S::having(sigs, self.plan.sig) } & !meta.non_ascii[w];
            if let Some(c) = candidates {
                set &= c[w];
            }
            if some_dead {
                for i in ones(set) {
                    set &= !((chunk.is_dead(w * 64 + i) as u64) << i);
                }
            }
            count += set.count_ones() as usize;
            wanted.push(set);
        }
        count
    }

    /// # Safety
    /// The CPU must support `S`.
    #[inline(always)]
    unsafe fn run_on<S: Simd>(&self, chunk: &Chunk, candidates: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        let plan = &self.plan;
        let items = Items { text: chunk.raw(), spans: chunk.items() };
        // SAFETY: the caller promises support for `S`, and a chunk's items are
        // laid out as `Items` says. `scores` and `found` get the sizes needed,
        // and the lists contain valid indices.
        unsafe {
            let count = self.select::<S>(chunk, candidates, &mut s.wanted);
            if count == 0 {
                return;
            }
            let words = s.wanted.len();
            s.scores.resize(s.scores.len().max(words * 64), 0);
            s.found.clear();
            s.found.resize(words, 0);
            let (scores, found) = (&mut s.scores[..words * 64], &mut s.found[..]);
            s.long.clear();
            let longer_than = |max: usize, list: &mut Vec<u32>| {
                let long = |i: &u32| items.spans[*i as usize].len as usize > max;
                list.extend(each(&s.wanted).filter(long));
            };
            if plan.rows.len() == 1 {
                s.layout.mark(items, V2_MAX_CELLS);
                single::run::<S>(plan, items, &s.layout, &mut s.single, scores, found);
                if s.layout.partial {
                    longer_than(V2_MAX_CELLS, &mut s.long);
                }
            } else if let Some(t) = &self.tables && plan.rows.len() <= lanes::MAX_ROWS_WHOLE && count > items.spans.len() / 4 {
                s.layout.mark(items, lanes::MAX_LEN);
                lanes::whole::<S>(t, items, &s.layout, &mut s.lanes, scores, found);
                if s.layout.partial {
                    longer_than(lanes::MAX_LEN, &mut s.long);
                }
            } else {
                // One more than there are is written to each list, but not kept.
                for l in [&mut s.short, &mut s.medium, &mut s.long] {
                    l.clear();
                    l.reserve(count + 1);
                }
                let (mut n1, mut n2, mut n3) = (0, 0, 0);
                for i in each(&s.wanted) {
                    let len = items.spans.get_unchecked(i as usize).len;
                    s.short.as_mut_ptr().add(n1).write(i);
                    s.medium.as_mut_ptr().add(n2).write(i);
                    s.long.as_mut_ptr().add(n3).write(i);
                    n1 += (len.wrapping_sub(1) < 64) as usize;
                    n2 += (len.wrapping_sub(65) < 64) as usize;
                    n3 += (len > 128) as usize;
                }
                s.short.set_len(n1);
                s.medium.set_len(n2);
                s.long.set_len(n3);
                s.hits.clear();
                sparse::run::<S, 1>(plan, items, &s.short, &mut s.sparse, &mut s.hits);
                sparse::run::<S, 2>(plan, items, &s.medium, &mut s.sparse, &mut s.hits);
                if let Some(t) = &self.tables {
                    for &(i, band) in &s.hits {
                        let off = items.spans.get_unchecked(i as usize).off as usize;
                        lanes::add::<S>(t, i, items.text.as_ptr().add(off), band, &mut s.lanes);
                    }
                    lanes::finish::<S>(t, &mut s.lanes, |i, score| match score {
                        Some(score) => {
                            scores[i as usize] = score;
                            found[i as usize / 64] |= 1 << (i % 64);
                        }
                        None => s.long.push(i),
                    });
                } else {
                    s.long.extend(s.hits.iter().map(|h| h.0));
                }
            }
            for &i in &s.long {
                let span = items.spans[i as usize];
                let text = &items.text[span.off as usize..];
                if let Some(score) = long::score::<S>(plan, text, span.len as usize, &mut s.longs) {
                    scores[i as usize] = score;
                    found[i as usize / 64] |= 1 << (i % 64);
                }
            }
            out.reserve(count + 64);
            let mut n = out.len();
            for w in 0..words {
                let set = found[w] & s.wanted[w];
                n += S::emit(w as u32 * 64, set, scores.as_ptr().add(w * 64), out.as_mut_ptr().add(n));
            }
            out.set_len(n);
        }
    }
}

/// The positions of the bits in a word.
#[inline(always)]
fn ones(mut set: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let i = set.trailing_zeros() as usize;
        set &= set.wrapping_sub(1);
        (i < 64).then_some(i)
    })
}

/// The same for many words.
#[inline(always)]
fn each(sets: &[u64]) -> impl Iterator<Item = u32> {
    sets.iter().enumerate().flat_map(|(w, &set)| ones(set).map(move |i| (w * 64 + i) as u32))
}

impl FuzzyKernel for Kernel {
    type Scratch = Scratch;
    fn new(pattern: &FuzzyPattern) -> Self {
        Kernel::with_isa(pattern, Isa::detect())
    }
    fn run(&self, chunk: &Chunk, candidates: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        // SAFETY: `with_isa` has checked that the CPU has what is needed.
        unsafe {
            match self.isa {
                #[cfg(target_arch = "x86_64")]
                Isa::Avx512 => run_avx512(self, chunk, candidates, s, out),
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => run_avx2(self, chunk, candidates, s, out),
                #[cfg(target_arch = "aarch64")]
                Isa::Neon => self.run_on::<neon::Neon>(chunk, candidates, s, out),
                _ => self.run_on::<simd::Baseline>(chunk, candidates, s, out),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx2,bmi1,bmi2,lzcnt,popcnt")]
fn run_avx512(k: &Kernel, chunk: &Chunk, candidates: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
    // SAFETY: the features are those `Avx512` needs.
    unsafe { k.run_on::<x86::Avx512>(chunk, candidates, s, out) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
fn run_avx2(k: &Kernel, chunk: &Chunk, candidates: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
    // SAFETY: the features are those `Avx2` needs.
    unsafe { k.run_on::<x86::Avx2>(chunk, candidates, s, out) }
}
