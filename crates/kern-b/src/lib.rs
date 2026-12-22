//! A [`FuzzyKernel`] that does work only where pattern characters occur, and
//! that side by side.
//!
//! - `single` handles patterns of one character.
//! - `filter` finds out which items match, and `lanes` scores these; if most
//!   of a chunk will match, `lanes` alone looks at all of it.
//! - `long` is for the rare items and patterns too long for these.
//!
//! Closures with vector operations must not go to library functions such as
//! `array::map`: these are compiled for the baseline, and then nothing of a
//! better instruction set gets inlined.
#![allow(clippy::needless_range_loop)]
mod baseline;
mod cell;
mod filter;
mod lanes;
mod layout;
mod long;
#[cfg(target_arch = "aarch64")]
mod neon;
mod plan;
mod simd;
mod single;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use baseline::Baseline;
use fzr_core::Chunk;
use fzr_core::kernel::*;
use layout::{Items, Layout};
use plan::Plan;
use simd::Simd;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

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
    engine: Engine,
    isa: Isa,
    /// Of 256 items in the last chunk, how many matched. Chunks of one input
    /// tend to be alike.
    rate: AtomicUsize,
}

// There is one per query.
#[allow(clippy::large_enum_variant)]
enum Engine {
    Single(single::Tables),
    /// The latter for patterns that are not too long.
    Multi(filter::Tables, Option<lanes::Tables>),
}

#[derive(Default)]
pub struct Scratch {
    /// The items to look at, as bits.
    wanted: Vec<u64>,
    /// Those that match, among others perhaps, and all items' scores.
    found: Vec<u64>,
    scores: Vec<u16>,
    hits: Vec<u32>,
    /// Items that `long` has to look at.
    long: Vec<u32>,
    layout: Layout,
    single: single::Buffers,
    filter: filter::Buffers,
    lanes: lanes::Buffers,
    longs: long::Buffers,
}

impl Kernel {
    /// Panics if the machine does not have `isa`.
    pub fn with_isa(pattern: &FuzzyPattern, isa: Isa) -> Kernel {
        assert!(isa.available());
        let plan = Plan::new(pattern);
        let max = match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => x86::Avx512::NTH,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => x86::Avx2::NTH,
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => neon::Neon::NTH,
            _ => Baseline::NTH,
        };
        let engine = match plan.rows.len() {
            1 => Engine::Single(single::Tables::new(&plan)),
            _ => Engine::Multi(filter::Tables::new(&plan, max), lanes::Tables::new(&plan)),
        };
        Kernel { engine, plan, isa, rate: AtomicUsize::new(0) }
    }
    pub fn isa(&self) -> Isa {
        self.isa
    }

    /// Fills in `wanted` and returns how many there are.
    #[inline(always)]
    unsafe fn select<S: Simd>(
        &self,
        chunk: &Chunk,
        candidates: Option<&[u64]>,
        wanted: &mut Vec<u64>,
    ) -> usize {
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

    /// Whether so many items will match that it is best to score all at once,
    /// if `count` of `all` might.
    #[inline(always)]
    fn expect_most(&self, count: usize, all: usize) -> bool {
        let matching = self.rate.load(Relaxed) * all / 256;
        self.plan.rows.len() <= lanes::MAX_ROWS_WHOLE && count + 3 * matching > 2 * all
    }

    /// # Safety
    /// The CPU must support `S`.
    #[inline(always)]
    unsafe fn run_on<S: Simd>(
        &self,
        chunk: &Chunk,
        candidates: Option<&[u64]>,
        s: &mut Scratch,
        out: &mut Vec<Hit>,
    ) {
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
            match &self.engine {
                Engine::Single(t) => {
                    single::run::<S>(t, items, each(&s.wanted), &mut s.single, scores, &mut s.long);
                    for (found, scores) in found.iter_mut().zip(scores.chunks_exact(64)) {
                        *found = S::positive(scores.as_ptr());
                    }
                }
                Engine::Multi(_, Some(t)) if self.expect_most(count, items.spans.len()) => {
                    s.layout.mark(items, lanes::MAX_LEN);
                    lanes::whole::<S>(t, items, &s.layout, &mut s.lanes, scores, found);
                    if s.layout.partial {
                        let long = |&i: &u32| items.spans[i as usize].len as usize > lanes::MAX_LEN;
                        s.long.extend(each(&s.wanted).filter(long));
                    }
                }
                Engine::Multi(f, tables) => {
                    s.hits.clear();
                    filter::run::<S>(
                        f,
                        items,
                        each(&s.wanted),
                        &mut s.filter,
                        &mut s.hits,
                        &mut s.long,
                    );
                    if let Some(t) = tables {
                        for &i in &s.hits {
                            lanes::add::<S>(t, items, i, &mut s.lanes);
                        }
                        lanes::finish::<S>(t, &mut s.lanes, |i, score| match score {
                            Some(score) => {
                                scores[i as usize] = score;
                                found[i as usize / 64] |= 1 << (i % 64);
                            }
                            None => s.long.push(i),
                        });
                    } else {
                        s.long.append(&mut s.hits);
                    }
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
                n += S::emit(
                    w as u32 * 64,
                    set,
                    scores.as_ptr().add(w * 64),
                    out.as_mut_ptr().add(n),
                );
            }
            self.rate.store((n - out.len()) * 256 / items.spans.len(), Relaxed);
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
                _ => self.run_on::<Baseline>(chunk, candidates, s, out),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx2,bmi1,bmi2,lzcnt,popcnt"
)]
fn run_avx512(
    k: &Kernel,
    chunk: &Chunk,
    candidates: Option<&[u64]>,
    s: &mut Scratch,
    out: &mut Vec<Hit>,
) {
    // SAFETY: the features are those `Avx512` needs.
    unsafe { k.run_on::<x86::Avx512>(chunk, candidates, s, out) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
fn run_avx2(
    k: &Kernel,
    chunk: &Chunk,
    candidates: Option<&[u64]>,
    s: &mut Scratch,
    out: &mut Vec<Hit>,
) {
    // SAFETY: the features are those `Avx2` needs.
    unsafe { k.run_on::<x86::Avx2>(chunk, candidates, s, out) }
}
