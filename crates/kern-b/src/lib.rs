//! A [`FuzzyKernel`] that visits only the positions where pattern characters
//! occur.
mod bits;
mod cell;
mod lanes;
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
use lanes::Lanes;
use plan::Plan;
use simd::Simd;

/// An instruction set the kernel is compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// AVX-512 with VBMI and VBMI2: Intel since Ice Lake, AMD since Zen 4.
    Avx512,
    Avx2,
    Sse2,
    Neon,
    Portable,
}

impl Isa {
    /// All of them, fastest first.
    pub const ALL: [Isa; 5] = [Isa::Avx512, Isa::Avx2, Isa::Neon, Isa::Sse2, Isa::Portable];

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
            Isa::Sse2 => cfg!(target_arch = "x86_64"),
            Isa::Neon => cfg!(target_arch = "aarch64"),
            Isa::Portable => true,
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
    /// The candidates; those of up to 64 bytes, of up to 128, and longer ones.
    all: Vec<u32>,
    short: Vec<u32>,
    medium: Vec<u32>,
    long: Vec<u32>,
    /// By item, 0 for no match.
    scores: Vec<u16>,
    single: single::Buffers,
    lanes: lanes::Buffers,
    sparse: sparse::Buffers,
    long_buffers: long::Buffers,
}

impl Kernel {
    /// Panics if the machine does not have `isa`.
    pub fn with_isa(pattern: &FuzzyPattern, isa: Isa) -> Kernel {
        assert!(isa.available());
        let plan = Plan::new(pattern);
        let tables = if std::env::var("NOLANES").is_ok() { None } else { lanes::Tables::new(&plan) };
        Kernel { tables, plan, isa }
    }
    pub fn isa(&self) -> Isa {
        self.isa
    }

    /// Lists the items that may match.
    #[inline(always)]
    fn select(&self, chunk: &Chunk, candidates: Option<&[u64]>, s: &mut Scratch) {
        let (items, meta) = (chunk.items(), chunk.meta());
        for l in [&mut s.all, &mut s.short, &mut s.medium, &mut s.long] {
            l.clear();
            // One more is written to, but not kept.
            l.reserve(items.len() + 1);
        }
        let some_dead = chunk.dead_count() > 0;
        let (mut n, mut n1, mut n2) = (0, 0, 0);
        for (w, sigs) in meta.sig.chunks(64).enumerate() {
            let mut set = 0u64;
            for (i, &sig) in sigs.iter().enumerate() {
                set |= ((self.plan.sig & !sig == 0) as u64) << i;
            }
            set &= !meta.non_ascii[w];
            if let Some(c) = candidates {
                set &= c[w];
            }
            while set != 0 {
                let i = w * 64 + set.trailing_zeros() as usize;
                set &= set - 1;
                if some_dead && chunk.is_dead(i) {
                    continue;
                }
                let len = items[i].len as usize;
                if len > sparse::MAX {
                    s.long.push(i as u32);
                }
                // SAFETY: there is room for all items plus one.
                unsafe {
                    s.all.as_mut_ptr().add(n).write(i as u32);
                    s.short.as_mut_ptr().add(n1).write(i as u32);
                    s.medium.as_mut_ptr().add(n2).write(i as u32);
                }
                n += 1;
                n1 += (len.wrapping_sub(1) < 64) as usize;
                n2 += (len.wrapping_sub(65) < 64) as usize;
            }
        }
        // SAFETY: that many have been written.
        unsafe {
            s.all.set_len(n);
            s.short.set_len(n1);
            s.medium.set_len(n2);
        }
    }

    /// # Safety
    /// The CPU must support `S`.
    #[inline(always)]
    unsafe fn run_on<S: Lanes>(&self, chunk: &Chunk, candidates: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        // SAFETY: passed on.
        unsafe {
            self.run_with::<S>(chunk, candidates, s, out, |t, s| {
                lanes::run::<S>(t, chunk.raw(), chunk.items(), &mut s.lanes, &mut s.scores)
            })
        }
    }

    /// `lanes` scores all items at once, or returns false.
    ///
    /// # Safety
    /// The CPU must support `S`.
    #[inline(always)]
    unsafe fn run_with<S: Simd>(
        &self, chunk: &Chunk, candidates: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>,
        lanes: impl FnOnce(&lanes::Tables, &mut Scratch) -> bool,
    ) {
        let (text, items) = (chunk.raw(), chunk.items());
        self.select(chunk, candidates, s);
        if s.all.is_empty() {
            return;
        }
        s.scores.resize(s.scores.len().max(items.len()), 0);
        // SAFETY: a chunk's items lie in its text in order, with `PAD` more
        // bytes behind them. The caller promises the rest.
        unsafe {
            let most = s.all.len() > items.len() / 4;
            if self.plan.rows.len() == 1 {
                single::run::<S>(&self.plan, text, items, &mut s.single, &mut s.scores);
                s.long.retain(|&i| items[i as usize].len as usize > V2_MAX_CELLS);
            } else if most && self.tables.as_ref().is_some_and(|t| lanes(t, s)) {
                s.long.retain(|&i| items[i as usize].len as usize > lanes::MAX_LEN);
            } else {
                sparse::run::<S, u64>(&self.plan, text, items, &s.short, &mut s.sparse, &mut s.scores);
                sparse::run::<S, u128>(&self.plan, text, items, &s.medium, &mut s.sparse, &mut s.scores);
            }
        }
        for &i in &s.long {
            s.scores[i as usize] = 0;
        }
        let start = out.len();
        out.reserve(s.all.len() + 1);
        let mut n = start;
        for &i in &s.all {
            let score = s.scores[i as usize];
            // SAFETY: there is room for one more than all candidates.
            unsafe { out.as_mut_ptr().add(n).write(Hit { item: i, score }) };
            n += (score != 0) as usize;
        }
        // SAFETY: that many have been written.
        unsafe { out.set_len(n) };
        if !s.long.is_empty() {
            for &i in &s.long {
                let span = items[i as usize];
                // SAFETY: as above.
                let score = unsafe {
                    long::score::<S>(&self.plan, &text[span.off as usize..], span.len as usize, &mut s.long_buffers)
                };
                if let Some(score) = score {
                    out.push(Hit { item: i, score });
                }
            }
            out[start..].sort_by_key(|h| h.item);
        }
    }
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
                #[cfg(target_arch = "x86_64")]
                Isa::Sse2 => self.run_with::<x86::Sse2>(chunk, candidates, s, out, |_, _| false),
                #[cfg(target_arch = "aarch64")]
                Isa::Neon => self.run_on::<neon::Neon>(chunk, candidates, s, out),
                _ => self.run_with::<simd::Portable>(chunk, candidates, s, out, |_, _| false),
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
