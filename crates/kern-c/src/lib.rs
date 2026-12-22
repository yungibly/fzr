//! See DESIGN.md.
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
mod engine;
mod front;
mod lanes;
#[cfg(target_arch = "aarch64")]
mod neon;
mod nibble;
mod plan;
mod sparse;

use fzr_core::Chunk;
use fzr_core::kernel::*;
use plan::Plan;
pub use engine::SHORT;

/// The versions of the vector code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// With the VBMI and VBMI2 extensions.
    Avx512,
    Avx2,
    Neon,
    Scalar,
}

impl Isa {
    /// Those this CPU can run, fastest first.
    pub fn available() -> Vec<Isa> {
        let mut v = Vec::new();
        #[cfg(target_arch = "x86_64")]
        {
            let common = is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("popcnt")
                && is_x86_feature_detected!("lzcnt")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2");
            if common
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vbmi")
                && is_x86_feature_detected!("avx512vbmi2")
            {
                v.push(Isa::Avx512);
            }
            if common {
                v.push(Isa::Avx2);
            }
        }
        #[cfg(target_arch = "aarch64")]
        v.push(Isa::Neon);
        v.push(Isa::Scalar);
        v
    }
}

/// A pattern made ready for scoring.
pub struct Kernel {
    plan: Plan,
    engine: Option<Engine>,
}
/// The CPU has what the variant needs; `Kernel::with_isa` made sure.
enum Engine {
    #[cfg(target_arch = "x86_64")]
    Avx512(Box<engine::Avx512>),
    #[cfg(target_arch = "x86_64")]
    Avx2(Box<engine::Avx2>),
    #[cfg(target_arch = "aarch64")]
    Neon(Box<engine::Neon>),
}

/// Buffers for `Kernel::run`.
#[derive(Default)]
pub struct Scratch(front::Scratch);

impl Kernel {
    /// Uses `isa` where a pattern allows it, and scalar code elsewhere.
    ///
    /// # Panics
    /// If the CPU does not have it.
    pub fn with_isa(p: &FuzzyPattern, isa: Isa) -> Kernel {
        assert!(Isa::available().contains(&isa), "{isa:?} is not available");
        let plan = Plan::new(p);
        // SAFETY: the CPU can run it, as checked above.
        let engine = unsafe {
            match isa {
                #[cfg(target_arch = "x86_64")]
                Isa::Avx512 => engine::Avx512::new(&plan).map(|e| Engine::Avx512(Box::new(e))),
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => engine::Avx2::new(&plan).map(|e| Engine::Avx2(Box::new(e))),
                #[cfg(target_arch = "aarch64")]
                Isa::Neon => engine::Neon::new(&plan).map(|e| Engine::Neon(Box::new(e))),
                _ => None,
            }
        };
        Kernel { plan, engine }
    }
}

impl FuzzyKernel for Kernel {
    type Scratch = Scratch;
    fn new(p: &FuzzyPattern) -> Self {
        Kernel::with_isa(p, Isa::available()[0])
    }
    fn run(
        &self,
        chunk: &Chunk,
        candidates: Option<&[u64]>,
        scratch: &mut Scratch,
        out: &mut Vec<Hit>,
    ) {
        let (p, s) = (&self.plan, &mut scratch.0);
        s.rows.prepare(p);
        // SAFETY: the CPU has what the engine needs, see `Engine`.
        unsafe {
            match &self.engine {
                #[cfg(target_arch = "x86_64")]
                Some(Engine::Avx512(e)) => e.run(p, chunk, candidates, s, out),
                #[cfg(target_arch = "x86_64")]
                Some(Engine::Avx2(e)) => e.run(p, chunk, candidates, s, out),
                #[cfg(target_arch = "aarch64")]
                Some(Engine::Neon(e)) => e.run(p, chunk, candidates, s, out),
                None => front::run_scalar(p, chunk, candidates, s, out),
            }
        }
    }
}

/// `Kernel` with a fixed choice from `Isa::available`, for tests and timings.
#[doc(hidden)]
pub struct Forced<const CHOICE: usize>(Kernel);
impl<const CHOICE: usize> FuzzyKernel for Forced<CHOICE> {
    type Scratch = Scratch;
    fn new(p: &FuzzyPattern) -> Self {
        Forced(Kernel::with_isa(p, Isa::available()[CHOICE]))
    }
    fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        self.0.run(c, cand, s, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fzr_core::kernel_harness::verify;
    fn verify_choice(choice: usize, seed: u64, rounds: usize) {
        if choice < Isa::available().len() {
            match choice {
                0 => verify::<Forced<0>>(seed, rounds),
                1 => verify::<Forced<1>>(seed, rounds),
                _ => verify::<Forced<2>>(seed, rounds),
            }
        }
    }
    #[test]
    fn verify_all() {
        let rounds = std::env::var("R").map_or(1000, |r| r.parse().unwrap());
        for s in [4, 1, 6] {
            super::SHORT.store(s, std::sync::atomic::Ordering::Relaxed);
            for c in 0..3 {
                for seed in 1..4 {
                    println!("{s} {c} {seed}");
                    verify_choice(c, seed, rounds);
                }
            }
        }
    }
}
