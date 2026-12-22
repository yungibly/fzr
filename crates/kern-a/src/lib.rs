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

use engine::{Buffers, MAX_COLUMNS, Row};
use fzr_core::kernel::*;
use fzr_core::{Chunk, ItemSpan, chunk::signature_bit};
use plan::Plan;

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
pub struct Scratch {
    rows: Vec<Row>,
    sorted: Vec<Row>,
    buffers: Buffers,
}

/// Items up to this length are matched whole.
const SHORT: usize = 1024;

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
        // SAFETY: `with_isa` made sure that the CPU has the features which the
        // functions called here are compiled for.
        unsafe {
            match self.isa {
                #[cfg(target_arch = "x86_64")]
                Isa::Avx512 => run_avx512(self, chunk, candidates, scratch, out),
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => run_avx2(self, chunk, candidates, scratch, out),
                #[cfg(target_arch = "x86_64")]
                Isa::Sse41 => run_sse41(self, chunk, candidates, scratch, out),
                #[cfg(target_arch = "aarch64")]
                Isa::Neon => run::<neon::Neon>(self, chunk, candidates, scratch, out),
                _ => run::<portable::Portable>(self, chunk, candidates, scratch, out),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,popcnt")]
fn run_avx512(k: &Kernel, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
    // SAFETY: this function's features are what the type needs.
    unsafe { run::<x86::Avx512>(k, c, cand, s, out) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
fn run_avx2(k: &Kernel, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
    // SAFETY: as above.
    unsafe { run::<x86::Avx2>(k, c, cand, s, out) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
fn run_sse41(k: &Kernel, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
    // SAFETY: as above.
    unsafe { run::<x86::Sse41>(k, c, cand, s, out) }
}

#[inline(always)]
unsafe fn run<S: simd::Simd>(
    k: &Kernel,
    chunk: &Chunk,
    candidates: Option<&[u64]>,
    scratch: &mut Scratch,
    out: &mut Vec<Hit>,
) {
    let Scratch { rows, sorted, buffers } = scratch;
    let (items, meta, m) = (chunk.items(), chunk.meta(), k.pattern.bytes.len());
    let any_dead = chunk.dead_count() > 0;
    let start = k.plan.as_ref().map_or(0, |p| p.before_class[k.pattern.tables.initial as usize]);
    buffers.start(items.len());
    rows.clear();
    // How many rows have each length.
    let mut count = [0u32; SHORT + 1];
    let (mut longest, mut long) = (0, 0);
    for (w, sigs) in meta.sig.chunks(64).enumerate() {
        let mut bits = match sigs.try_into() {
            // SAFETY: the caller vouches for S.
            Ok(sigs) => unsafe { S::supersets(sigs, k.signature) },
            Err(_) => {
                let has = |s: &u64| u64::from(k.signature & !s == 0);
                sigs.iter().rev().fold(0, |r, s| r << 1 | has(s))
            }
        };
        bits &= !meta.non_ascii[w] & candidates.map_or(!0, |c| c[w]);
        while bits != 0 {
            let i = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let ItemSpan { off, len } = items[i];
            if (len as usize) < m || any_dead && chunk.is_dead(i) {
                continue;
            }
            let mut row = Row { off, len, item: i as u32, before: start.into() };
            if len as usize > SHORT || k.plan.is_none() {
                match long_item(k, chunk.text(i)) {
                    Long::Miss => continue,
                    Long::Score(s) => {
                        buffers.scores[i] = s;
                        buffers.found[i / 64] |= 1 << (i % 64);
                        continue;
                    }
                    Long::Window { from, len, before } => {
                        row.off += from;
                        row.len = len;
                        if let Some(b) = before {
                            row.before = b.into();
                        }
                        long += usize::from(len as usize > SHORT);
                    }
                }
            }
            if row.len as usize <= SHORT {
                count[row.len as usize] += 1;
                longest = longest.max(row.len as usize);
            }
            rows.push(row);
        }
    }
    let Some(plan) = &k.plan else {
        buffers.hits(out);
        return;
    };
    // Counting sort by length; the long ones follow at the end.
    let mut at = 0;
    for c in &mut count[..=longest] {
        at += std::mem::replace(c, at);
    }
    if sorted.len() < rows.len() {
        sorted.resize(rows.len(), Row::default());
    }
    let short = at as usize;
    for r in rows.iter() {
        let slot = if r.len as usize <= SHORT { &mut count[r.len as usize] } else { &mut at };
        sorted[*slot as usize] = *r;
        *slot += 1;
    }
    if long > 0 {
        sorted[short..rows.len()].sort_unstable_by_key(|r| r.len);
    }
    // SAFETY: the caller vouches for S.
    unsafe { engine::score::<S>(plan, chunk.raw(), &sorted[..rows.len()], buffers) };
    buffers.hits(out);
}

enum Long {
    Miss,
    Score(u16),
    /// The match lies in these bytes. `before` stands for the character ahead
    /// of them, if there is one.
    Window { from: u32, len: u32, before: Option<u8> },
}

/// Deals with an item that is too long to be matched whole, or for which
/// there is no plan.
#[cold]
fn long_item(k: &Kernel, text: &[u8]) -> Long {
    let p = &k.pattern;
    let find = |c: u8, t: &[u8]| {
        if !p.case_sensitive && c.is_ascii_lowercase() {
            memchr::memchr2(c, c.to_ascii_uppercase(), t)
        } else {
            memchr::memchr(c, t)
        }
    };
    let rfind = |c: u8, t: &[u8]| {
        if !p.case_sensitive && c.is_ascii_lowercase() {
            memchr::memrchr2(c, c.to_ascii_uppercase(), t)
        } else {
            memchr::memrchr(c, t)
        }
    };
    let (mut first, mut at) = (None, 0);
    for &c in &p.bytes {
        let Some(i) = find(c, &text[at..]) else { return Long::Miss };
        first.get_or_insert(at + i);
        at += i + 1;
    }
    let from = first.unwrap_or(0);
    let m = p.bytes.len();
    if text.len() * m > V2_MAX_CELLS || m > V2_MAX_PATTERN {
        // The greedy algorithm: the shortest match that ends first.
        let mut start = at;
        for &c in p.bytes.iter().rev() {
            start = rfind(c, &text[..start]).expect("found above");
        }
        return Long::Score(score_greedy(p, text, start, at));
    }
    let end = rfind(p.bytes[m - 1], text).expect("found above") + 1;
    match &k.plan {
        Some(plan) if end - from <= MAX_COLUMNS => Long::Window {
            from: from as u32,
            len: (end - from) as u32,
            before: (from > 0).then(|| {
                plan.before_class[p.tables.class[text[from - 1] as usize] as usize]
            }),
        },
        _ => Long::Score(reference_score(p, text).expect("found above")),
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
