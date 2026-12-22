//! A [`FuzzyKernel`] that scores 16 to 64 items at once.
//!
//! `engine` has the algorithm, written against the operations in `simd`,
//! which `x86`, `neon` and `portable` implement.
mod engine;
#[cfg(target_arch = "aarch64")]
mod neon;
mod plan;
mod portable;
mod simd;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use engine::{Buffers, Engine, Row, SHORT};
use fzr_core::kernel::*;
use fzr_core::{Chunk, ItemSpan, chunk::signature_bit};
use plan::Plan;
use simd::{Simd, Task};
use std::marker::PhantomData;
use std::ops::Range;

/// An instruction set the engine is compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Avx512,
    Avx2,
    Sse41,
    Neon,
    Portable,
}

impl Isa {
    /// All of them, fastest first.
    pub const ALL: [Isa; 5] = [Isa::Avx512, Isa::Avx2, Isa::Sse41, Isa::Neon, Isa::Portable];

    #[cfg(target_arch = "x86_64")]
    pub fn available(self) -> bool {
        match self {
            Isa::Avx512 => {
                is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512dq")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("bmi1")
                    && is_x86_feature_detected!("bmi2")
                    && is_x86_feature_detected!("popcnt")
            }
            Isa::Avx2 => {
                is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("bmi1")
                    && is_x86_feature_detected!("bmi2")
                    && is_x86_feature_detected!("popcnt")
            }
            Isa::Sse41 => is_x86_feature_detected!("sse4.1"),
            Isa::Neon => false,
            Isa::Portable => true,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    pub fn available(self) -> bool {
        self == Isa::Portable || self == Isa::Neon && cfg!(target_arch = "aarch64")
    }

    fn best() -> Isa {
        Isa::ALL.into_iter().find(|i| i.available()).unwrap_or(Isa::Portable)
    }
}

pub struct Kernel {
    pattern: FuzzyPattern,
    signature: u64,
    plan: Option<Plan>,
    isa: Isa,
}

/// Buffers for [`Kernel`]; they grow with the longest items seen.
#[derive(Default)]
pub struct Scratch(Buffers);

impl Kernel {
    /// Uses `isa` even if there is a faster one. Panics if the CPU lacks it.
    pub fn with_isa(pattern: &FuzzyPattern, isa: Isa) -> Kernel {
        assert!(isa.available(), "{isa:?} is not available");
        Kernel {
            pattern: pattern.clone(),
            signature: pattern.bytes.iter().fold(0, |a, &b| a | signature_bit(b)),
            plan: Plan::new(pattern),
            isa,
        }
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }
}

impl FuzzyKernel for Kernel {
    type Scratch = Scratch;

    fn new(pattern: &FuzzyPattern) -> Kernel {
        Kernel::with_isa(pattern, Isa::best())
    }

    fn run(
        &self,
        chunk: &Chunk,
        candidates: Option<&[u64]>,
        scratch: &mut Scratch,
        out: &mut Vec<Hit>,
    ) {
        // SAFETY: `with_isa` made sure that the CPU has the instruction set.
        unsafe {
            match self.isa {
                #[cfg(target_arch = "x86_64")]
                Isa::Avx512 => run::<x86::Avx512>(self, chunk, candidates, scratch, out),
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => run::<x86::Avx2>(self, chunk, candidates, scratch, out),
                #[cfg(target_arch = "x86_64")]
                Isa::Sse41 => run::<x86::Sse41>(self, chunk, candidates, scratch, out),
                #[cfg(target_arch = "aarch64")]
                Isa::Neon => run::<neon::Neon>(self, chunk, candidates, scratch, out),
                _ => run::<portable::Portable>(self, chunk, candidates, scratch, out),
            }
        }
    }
}

unsafe fn run<S: Simd>(
    kernel: &Kernel,
    chunk: &Chunk,
    candidates: Option<&[u64]>,
    scratch: &mut Scratch,
    out: &mut Vec<Hit>,
) {
    let Some(plan) = &kernel.plan else {
        return run_scalar(kernel, chunk, candidates, out);
    };
    let task = Run { kernel, plan, chunk, candidates, scratch, out, s: PhantomData::<S> };
    // SAFETY: the caller vouches for S.
    unsafe { S::enter(task) }
}

struct Run<'a, S> {
    kernel: &'a Kernel,
    plan: &'a Plan,
    chunk: &'a Chunk,
    candidates: Option<&'a [u64]>,
    scratch: &'a mut Scratch,
    out: &'a mut Vec<Hit>,
    s: PhantomData<S>,
}

impl<S: Simd> Task for Run<'_, S> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Run { kernel, plan, chunk, candidates, scratch, out, .. } = self;
        let (items, meta) = (chunk.items(), chunk.meta());
        let any_dead = chunk.dead_count() > 0;
        let mut engine = Engine::<S>::new(plan, chunk.raw(), items.len(), &mut scratch.0);
        for (w, sigs) in meta.sig.chunks(64).enumerate() {
            let mut bits = match sigs.try_into() {
                // SAFETY: the caller vouches for S.
                Ok(sigs) => unsafe { S::supersets(sigs, kernel.signature) },
                Err(_) => {
                    let has = |s: &u64| u64::from(kernel.signature & !s == 0);
                    sigs.iter().rev().fold(0, |r, s| r << 1 | has(s))
                }
            };
            bits &= !meta.non_ascii[w] & candidates.map_or(!0, |c| c[w]);
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let ItemSpan { off, len } = items[i];
                if (len as usize) < plan.pattern.len() || any_dead && chunk.is_dead(i) {
                    continue;
                }
                if len as usize <= SHORT {
                    // SAFETY: the caller vouches for S.
                    unsafe { engine.add(off, len, i as u32) };
                    continue;
                }
                match long_item(kernel, plan, chunk.text(i)) {
                    None => {}
                    Some(Long::Score(s)) => engine.put(i, s),
                    Some(Long::Window { from, len, before }) => {
                        engine.add_long(Row { off: off + from, len, item: i as u32, before });
                    }
                }
            }
        }
        // SAFETY: the caller vouches for S.
        unsafe { engine.finish(out) };
    }
}

/// For patterns that [`Plan`] does not support.
fn run_scalar(k: &Kernel, chunk: &Chunk, candidates: Option<&[u64]>, out: &mut Vec<Hit>) {
    let meta = chunk.meta();
    for (i, &sig) in meta.sig.iter().enumerate() {
        let has = |b: &[u64]| b[i / 64] >> (i % 64) & 1 == 1;
        if k.signature & !sig != 0 || has(&meta.non_ascii) || !candidates.is_none_or(has) {
            continue;
        }
        let text = chunk.text(i);
        if chunk.is_dead(i) || k.pattern.first_match(text).is_none() {
            continue;
        }
        if let Some(score) = reference_score(&k.pattern, text) {
            out.push(Hit { item: i as u32, score });
        }
    }
}

/// How an item longer than [`SHORT`] matches.
enum Long {
    Score(u16),
    /// The match lies in these bytes, which `before` precedes.
    Window { from: u32, len: u32, before: u8 },
}

#[cold]
fn long_item(k: &Kernel, plan: &Plan, text: &[u8]) -> Option<Long> {
    let p = &k.pattern;
    let first = p.first_match(text)?;
    let m = p.bytes.len();
    if text.len() * m > V2_MAX_CELLS || m > V2_MAX_PATTERN {
        // The greedy algorithm takes the shortest match that ends first.
        let start = p.bytes.iter().rev().try_fold(first.end, |end, &c| p.rfind(c, &text[..end]))?;
        return Some(Long::Score(score_greedy(p, text, start, first.end)));
    }
    let from = first.start;
    let end = p.rfind(p.bytes[m - 1], text)? + 1;
    let class = if from == 0 { p.tables.initial } else { p.tables.class[text[from - 1] as usize] };
    let before = plan.before_class[class as usize];
    Some(Long::Window { from: from as u32, len: (end - from) as u32, before })
}

/// Fast searches for single characters of a pattern.
trait Find {
    fn find(&self, c: u8, text: &[u8]) -> Option<usize>;
    fn rfind(&self, c: u8, text: &[u8]) -> Option<usize>;
    /// From the first pattern character's first occurrence to the end of the
    /// first match.
    fn first_match(&self, text: &[u8]) -> Option<Range<usize>>;
}
impl Find for FuzzyPattern {
    fn find(&self, c: u8, text: &[u8]) -> Option<usize> {
        if !self.case_sensitive && c.is_ascii_lowercase() {
            memchr::memchr2(c, c.to_ascii_uppercase(), text)
        } else {
            memchr::memchr(c, text)
        }
    }
    fn rfind(&self, c: u8, text: &[u8]) -> Option<usize> {
        if !self.case_sensitive && c.is_ascii_lowercase() {
            memchr::memrchr2(c, c.to_ascii_uppercase(), text)
        } else {
            memchr::memrchr(c, text)
        }
    }
    fn first_match(&self, text: &[u8]) -> Option<Range<usize>> {
        let start = self.find(self.bytes[0], text)?;
        let rest = |at, &c| Some(at + self.find(c, &text[at..])? + 1);
        Some(start..self.bytes[1..].iter().try_fold(start + 1, rest)?)
    }
}

/// fzf's FuzzyMatchV1 score for a match within `start..end`.
fn score_greedy(p: &FuzzyPattern, text: &[u8], start: usize, end: usize) -> u16 {
    let t = &p.tables;
    let mut prev = if start == 0 { t.initial } else { t.class[text[start - 1] as usize] };
    let (mut score, mut in_gap, mut run, mut first_bonus) = (0i64, false, false, 0);
    let mut rest = &p.bytes[..];
    for &b in &text[start..end] {
        let class = t.class[b as usize];
        let folded = if p.case_sensitive { b } else { b.to_ascii_lowercase() };
        if rest.first() == Some(&folded) {
            let mut bonus = t.bonus[prev as usize][class as usize];
            if !run {
                first_bonus = bonus;
            } else {
                if bonus >= BONUS_BOUNDARY && bonus > first_bonus {
                    first_bonus = bonus;
                }
                bonus = bonus.max(first_bonus).max(BONUS_CONSECUTIVE);
            }
            if rest.len() == p.bytes.len() {
                bonus *= FIRST_CHAR_MULTIPLIER;
            }
            score += i64::from(SCORE_MATCH + bonus);
            (in_gap, run, rest) = (false, true, &rest[1..]);
        } else {
            score += i64::from(if in_gap { GAP_EXTENSION } else { GAP_START });
            (in_gap, run, first_bonus) = (true, false, 0);
        }
        prev = class;
    }
    score.clamp(0, 65535) as u16
}
