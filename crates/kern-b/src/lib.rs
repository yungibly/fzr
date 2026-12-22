//! A [`FuzzyKernel`] that takes items one at a time and visits only the
//! positions where pattern characters occur.
mod bits;
#[cfg(target_arch = "x86_64")]
pub mod lanes512;
mod plan;
mod simd;
mod sparse;
#[cfg(target_arch = "x86_64")]
mod x86;

use fzr_core::Chunk;
use fzr_core::kernel::*;
use plan::Plan;
use simd::Simd;

/// An instruction set the kernel is compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// AVX-512 with VBMI and VBMI2: Intel since Ice Lake, AMD since Zen 4.
    Avx512,
    Portable,
}

impl Isa {
    /// All of them, fastest first.
    pub const ALL: [Isa; 2] = [Isa::Avx512, Isa::Portable];

    pub fn available(self) -> bool {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => {
                is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512dq")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512vbmi")
                    && is_x86_feature_detected!("avx512vbmi2")
                    && is_x86_feature_detected!("bmi1")
                    && is_x86_feature_detected!("bmi2")
                    && is_x86_feature_detected!("lzcnt")
                    && is_x86_feature_detected!("popcnt")
            }
            #[cfg(not(target_arch = "x86_64"))]
            Isa::Avx512 => false,
            Isa::Portable => true,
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
    isa: Isa,
    #[cfg(target_arch = "x86_64")]
    lanes: Option<lanes512::Tables512>,
}

#[derive(Default)]
pub struct Scratch {
    /// Candidates of up to 64 bytes, of up to 128, and longer ones.
    lists: [Vec<u32>; 3],
    scores: Vec<u16>,
    sparse: sparse::Buffers,
    #[cfg(target_arch = "x86_64")]
    lanes: lanes512::Buffers,
}

impl Kernel {
    /// Panics if the machine does not have `isa`.
    pub fn with_isa(pattern: &FuzzyPattern, isa: Isa) -> Kernel {
        assert!(isa.available());
        let plan = Plan::new(pattern);
        #[cfg(target_arch = "x86_64")]
        let lanes = if isa == Isa::Avx512 && std::env::var("NOLANES").is_err() { lanes512::Tables512::new(&plan) } else { None };
        Kernel { plan, isa, lanes }
    }
    pub fn isa(&self) -> Isa {
        self.isa
    }

    #[inline(always)]
    unsafe fn run_on<S: Simd>(&self, chunk: &Chunk, candidates: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        let items = chunk.items();
        let n = items.len();
        let meta = chunk.meta();
        let [short, medium, long] = &mut s.lists;
        for l in [&mut *short, &mut *medium, &mut *long] {
            l.clear();
            l.reserve(n + 1);
        }
        s.scores.resize(s.scores.len().max(n + 1), 0);
        let some_dead = chunk.dead_count() > 0;
        let (mut n1, mut n2) = (0, 0);
        let mut all = Vec::new();
        for (w, sigs) in meta.sig.chunks(64).enumerate() {
            let mut bits = 0u64;
            for (i, &sig) in sigs.iter().enumerate() {
                bits |= ((self.plan.sig & !sig == 0) as u64) << i;
            }
            bits &= !meta.non_ascii[w];
            if let Some(c) = candidates {
                bits &= c[w];
            }
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if some_dead && chunk.is_dead(i) {
                    continue;
                }
                let len = items[i].len as usize;
                if len == 0 { continue }
                all.push(i as u32);
                if len > sparse::MAX {
                    long.push(i as u32);
                } else {
                    unsafe {
                        *short.as_mut_ptr().add(n1) = i as u32;
                        *medium.as_mut_ptr().add(n2) = i as u32;
                    }
                    n1 += (len <= 64) as usize;
                    n2 += (len > 64) as usize;
                }
            }
        }
        unsafe {
            short.set_len(n1);
            medium.set_len(n2);
            let mut done = false;
            #[cfg(target_arch = "x86_64")]
            if let Some(t) = &self.lanes {
                done = n1 + n2 + long.len() > n / 4 && lanes512::run(t, chunk.raw(), items, &mut s.lanes, &mut s.scores);
            }
            if done {
                long.retain(|&i| items[i as usize].len > lanes512::MAX_LEN as u32);
            } else if self.plan.rows.len() > 1 {
            sparse::run::<S, u64>(&self.plan, chunk.raw(), items, short, &mut s.sparse, &mut s.scores);
            sparse::run::<S, u128>(&self.plan, chunk.raw(), items, medium, &mut s.sparse, &mut s.scores);
            } else {
                for &i in short.iter().chain(&*medium) { s.scores[i as usize] = reference_score(&self.plan.pattern, chunk.text(i as usize)).unwrap_or(0); }
            }
        }
        let start = out.len();
        for &i in &*long {
            s.scores[i as usize] = 0;
        }
        out.reserve(all.len());
        for &i in &all {
            let score = s.scores[i as usize];
            if score > 0 {
                out.push(Hit { item: i, score });
            }
        }
        if !long.is_empty() {
            for &i in &*long {
                if let Some(score) = reference_score(&self.plan.pattern, chunk.text(i as usize)) {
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
    fn run(&self, chunk: &Chunk, candidates: Option<&[u64]>, scratch: &mut Scratch, out: &mut Vec<Hit>) {
        match self.isa {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `with_isa` has checked that the CPU has the features.
            Isa::Avx512 => unsafe { run_avx512(self, chunk, candidates, scratch, out) },
            // SAFETY: needs no features.
            _ => unsafe { self.run_on::<simd::Portable>(chunk, candidates, scratch, out) },
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn run_avx512(k: &Kernel, chunk: &Chunk, candidates: Option<&[u64]>, scratch: &mut Scratch, out: &mut Vec<Hit>) {
    unsafe { k.run_on::<x86::Avx512>(chunk, candidates, scratch, out) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fzr_core::kernel_harness::verify;
    struct On<const ISA: usize>(Kernel);
    impl<const ISA: usize> FuzzyKernel for On<ISA> {
        type Scratch = Scratch;
        fn new(p: &FuzzyPattern) -> Self {
            On(Kernel::with_isa(p, Isa::ALL[ISA]))
        }
        fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
            self.0.run(c, cand, s, out)
        }
    }
    #[test]
    fn random() {
        let seed = std::env::var("SEED").map_or(1, |s| s.parse().unwrap());
        let rounds = std::env::var("ROUNDS").map_or(500, |s| s.parse().unwrap());
        if Isa::ALL[0].available() {
            verify::<On<0>>(seed, rounds);
        }
        verify::<On<1>>(seed, rounds);
    }
}
