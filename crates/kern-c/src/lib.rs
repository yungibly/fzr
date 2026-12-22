//! fzf's fuzzy scores for all items of a chunk, with vector code that scores
//! 16 to 64 items at once.
//!
//! Only characters that occur in the pattern can change a score in a way that
//! is not known beforehand; all others just add to a distance. So the text is
//! reduced to these characters and their positions, and the work done per item
//! depends on how many it has, not on how long it is. One call goes like this:
//!
//! 1. Signatures rule out items that lack a character of the pattern.
//! 2. For longer patterns `lanes::sift` finds the items that match in the text
//!    as it is, since few do. Only those are reduced. For shorter ones, whose
//!    characters are everywhere, whole groups of 64 items are reduced at once
//!    (`nibble` and `avx512` have the code for that).
//! 3. `front` collects the items in batches with one lane each: by width, so
//!    that lanes end at about the same column, or for the shortest patterns in
//!    order, which saves sorting the hits.
//! 4. `lanes` scores the batches in bytes. Where a byte may be too small it
//!    knows, and the item is scored again by `sparse`.
//!
//! Two kinds of work take other ways. Patterns of one character need no matrix
//! and are handled by `single`. Items or patterns too long for batches, and
//! those for which fzf changes to its V1 algorithm, go to `sparse`. It is exact
//! for everything and serves CPUs without vector code, too.
//!
//! Ported from fzf (MIT, Copyright (c) 2013-2026 Junegunn Choi) are the
//! scoring rules in `sparse` and, in another form, `lanes` and `single`.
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
mod single;
mod sparse;

use fzr_core::Chunk;
use fzr_core::kernel::*;
use plan::Plan;

/// The versions of the vector code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// With the VBMI, VBMI2 and VPOPCNTDQ extensions.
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
                && is_x86_feature_detected!("avx512vpopcntdq")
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
