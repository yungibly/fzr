//! Exact, prefix, suffix and single-character terms over the ASCII items of a
//! chunk. Agrees with `algo`, which defines the results.
use crate::algo::{Algo, Kind};
use crate::chars::is_ascii_space;
use fzr_core::chunk::signature_bit;
use fzr_core::kernel::*;
use fzr_core::{Chunk, PAD};

/// Vector operations on bytes. A mask has one bit per lane, `1 << SHIFT` bits
/// apart, lowest lane first.
trait Simd: Copy {
    const LANES: usize;
    const SHIFT: u32;
    type V: Copy;
    /// SAFETY (all): the CPU has the instructions the type stands for, and
    /// `load` may read `LANES` bytes.
    unsafe fn splat(b: u8) -> Self::V;
    unsafe fn load(p: *const u8) -> Self::V;
    unsafe fn or(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn and(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mask(v: Self::V) -> u64;
}

#[cfg(target_arch = "x86_64")]
mod arch {
    use super::Simd;
    use std::arch::x86_64::*;

    /// Part of every x86-64 CPU.
    #[derive(Clone, Copy)]
    pub struct Baseline;
    impl Simd for Baseline {
        const LANES: usize = 16;
        const SHIFT: u32 = 0;
        type V = __m128i;
        // SAFETY: see the trait.
        #[inline(always)]
        unsafe fn splat(b: u8) -> __m128i {
            unsafe { _mm_set1_epi8(b as i8) }
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> __m128i {
            unsafe { _mm_loadu_si128(p.cast()) }
        }
        #[inline(always)]
        unsafe fn or(a: __m128i, b: __m128i) -> __m128i {
            unsafe { _mm_or_si128(a, b) }
        }
        #[inline(always)]
        unsafe fn and(a: __m128i, b: __m128i) -> __m128i {
            unsafe { _mm_and_si128(a, b) }
        }
        #[inline(always)]
        unsafe fn eq(a: __m128i, b: __m128i) -> __m128i {
            unsafe { _mm_cmpeq_epi8(a, b) }
        }
        #[inline(always)]
        unsafe fn mask(v: __m128i) -> u64 {
            unsafe { _mm_movemask_epi8(v) as u32 as u64 }
        }
    }

    /// The features of `Avx2` and of the functions that use it.
    pub fn has_avx2() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
    }

    #[derive(Clone, Copy)]
    pub struct Avx2;
    impl Simd for Avx2 {
        const LANES: usize = 32;
        const SHIFT: u32 = 0;
        type V = __m256i;
        // SAFETY: see the trait.
        #[inline(always)]
        unsafe fn splat(b: u8) -> __m256i {
            unsafe { _mm256_set1_epi8(b as i8) }
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> __m256i {
            unsafe { _mm256_loadu_si256(p.cast()) }
        }
        #[inline(always)]
        unsafe fn or(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_or_si256(a, b) }
        }
        #[inline(always)]
        unsafe fn and(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_and_si256(a, b) }
        }
        #[inline(always)]
        unsafe fn eq(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_cmpeq_epi8(a, b) }
        }
        #[inline(always)]
        unsafe fn mask(v: __m256i) -> u64 {
            unsafe { _mm256_movemask_epi8(v) as u32 as u64 }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::Simd;
    use std::arch::aarch64::*;

    /// NEON is part of every aarch64 CPU this runs on.
    #[derive(Clone, Copy)]
    pub struct Baseline;
    impl Simd for Baseline {
        const LANES: usize = 16;
        const SHIFT: u32 = 2;
        type V = uint8x16_t;
        // SAFETY: see the trait.
        #[inline(always)]
        unsafe fn splat(b: u8) -> uint8x16_t {
            unsafe { vdupq_n_u8(b) }
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> uint8x16_t {
            unsafe { vld1q_u8(p) }
        }
        #[inline(always)]
        unsafe fn or(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
            unsafe { vorrq_u8(a, b) }
        }
        #[inline(always)]
        unsafe fn and(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
            unsafe { vandq_u8(a, b) }
        }
        #[inline(always)]
        unsafe fn eq(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
            unsafe { vceqq_u8(a, b) }
        }
        #[inline(always)]
        unsafe fn mask(v: uint8x16_t) -> u64 {
            let nibbles = unsafe { vshrn_n_u16::<4>(vreinterpretq_u16_u8(v)) };
            (unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles)) }) & 0x1111_1111_1111_1111
        }
    }
}

#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod portable {
    /// Plain Rust, for any other CPU.
    #[derive(Clone, Copy)]
    pub struct Portable;
    impl super::Simd for Portable {
        const LANES: usize = 8;
        const SHIFT: u32 = 3;
        type V = [u8; 8];
        // SAFETY: see the trait.
        #[inline(always)]
        unsafe fn splat(b: u8) -> [u8; 8] {
            [b; 8]
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> [u8; 8] {
            unsafe { p.cast::<[u8; 8]>().read_unaligned() }
        }
        #[inline(always)]
        unsafe fn or(a: [u8; 8], b: [u8; 8]) -> [u8; 8] {
            std::array::from_fn(|i| a[i] | b[i])
        }
        #[inline(always)]
        unsafe fn and(a: [u8; 8], b: [u8; 8]) -> [u8; 8] {
            std::array::from_fn(|i| a[i] & b[i])
        }
        #[inline(always)]
        unsafe fn eq(a: [u8; 8], b: [u8; 8]) -> [u8; 8] {
            std::array::from_fn(|i| (a[i] == b[i]) as u8)
        }
        #[inline(always)]
        unsafe fn mask(v: [u8; 8]) -> u64 {
            u64::from_le_bytes(v) & 0x0101_0101_0101_0101
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use arch::Baseline;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
use portable::Portable as Baseline;

/// Rough frequency of bytes in paths, source code and prose. The search looks
/// for the two rarest bytes of the needle first.
fn frequency(b: u8) -> usize {
    const RARE_TO_COMMON: &[u8] = b"~`@#%^&!?|\\<>{}$+[];'\"*=ZQXJKYVWqzjUHGOBxFWNDRkPLM98764,()IECTAS35:wv0y21bfhgdupmc_-lnirsoat. e/";
    RARE_TO_COMMON.iter().position(|&x| x == b).map_or(0, |i| i + 1)
}

/// One term of a query as bytes.
pub struct AsciiTerm {
    kind: Kind,
    len: usize,
    /// The needle and the bits to set in the text before comparing, eight
    /// bytes at a time. Bits past the needle are set in the last pair.
    words: Vec<(u64, u64)>,
    /// Two rare bytes: offset, value, and the bit to set in the text.
    rare: [(usize, u8, u8); 2],
    /// Characters an item must contain, as in `Meta::sig`.
    pub sig: u64,
    starts_blank: bool,
    ends_blank: bool,
}

impl AsciiTerm {
    /// `needle` is not empty, and lowercase unless `case_sensitive`.
    pub fn new(kind: Kind, needle: &[u8], case_sensitive: bool) -> AsciiTerm {
        let bit = |b: u8| if !case_sensitive && b.is_ascii_lowercase() { 0x20 } else { 0 };
        let words = needle
            .chunks(8)
            .map(|c| {
                let (mut want, mut set) = ([0xFF; 8], [0xFF; 8]);
                for (i, &b) in c.iter().enumerate() {
                    (want[i], set[i]) = (b, bit(b));
                }
                (u64::from_le_bytes(want), u64::from_le_bytes(set))
            })
            .collect();
        let mut order: Vec<usize> = (0..needle.len()).collect();
        order.sort_by_key(|&i| frequency(needle[i]));
        let rare = [order[0], order[order.len().min(2) - 1]].map(|i| (i, needle[i], bit(needle[i])));
        AsciiTerm {
            kind,
            len: needle.len(),
            words,
            rare,
            sig: needle.iter().fold(0, |s, &b| s | signature_bit(b)),
            starts_blank: is_ascii_space(needle[0]),
            ends_blank: is_ascii_space(needle[needle.len() - 1]),
        }
    }

    /// Whether the needle is at `p`.
    /// SAFETY: seven bytes past the needle's end must be readable.
    #[inline(always)]
    unsafe fn is_at(&self, p: *const u8) -> bool {
        self.words.iter().enumerate().all(|(i, &(want, set))| {
            // SAFETY: word `i` starts inside the needle.
            let text = unsafe { p.add(i * 8).cast::<u64>().read_unaligned() };
            u64::from_le(text) | set == want
        })
    }

    /// Calls `f` with each occurrence, left to right if `forward`, until it
    /// returns true.
    /// SAFETY: [`PAD`] bytes past `text` must be readable; see also [`Simd`].
    #[inline(always)]
    unsafe fn occurrences<S: Simd>(&self, text: &[u8], forward: bool, mut f: impl FnMut(usize) -> bool) {
        let Some(last) = text.len().checked_sub(self.len) else { return };
        let base = text.as_ptr();
        let [(o1, b1, c1), (o2, b2, c2)] = self.rare;
        // SAFETY: a block starts at `at <= last`, so its loads start within
        // the text and are no longer than PAD.
        let block = |at: usize| unsafe {
            let test = |o: usize, b: u8, c: u8| {
                S::eq(S::or(S::load(base.add(at + o)), S::splat(c)), S::splat(b))
            };
            let mut mask = S::mask(S::and(test(o1, b1, c1), test(o2, b2, c2)));
            if last - at + 1 < S::LANES {
                mask &= (1 << ((last - at + 1) << S::SHIFT)) - 1;
            }
            mask
        };
        if forward {
            for at in (0..=last).step_by(S::LANES) {
                let mut mask = block(at);
                while mask != 0 {
                    let p = at + (mask.trailing_zeros() >> S::SHIFT) as usize;
                    // SAFETY: `p <= last`.
                    if unsafe { self.is_at(base.add(p)) } && f(p) {
                        return;
                    }
                    mask &= mask - 1;
                }
            }
        } else {
            let mut at = last / S::LANES * S::LANES;
            loop {
                let mut mask = block(at);
                while mask != 0 {
                    let bit = 63 - mask.leading_zeros();
                    let p = at + (bit >> S::SHIFT) as usize;
                    // SAFETY: `p <= last`.
                    if unsafe { self.is_at(base.add(p)) } && f(p) {
                        return;
                    }
                    mask ^= 1 << bit;
                }
                if at == 0 {
                    return;
                }
                at -= S::LANES;
            }
        }
    }

    /// Score of a match at `at`.
    #[inline(always)]
    fn score(&self, algo: &Algo, text: &[u8], at: usize) -> i64 {
        let class = |i: usize| algo.tables.class[text[i] as usize];
        let mut prev = if at == 0 { algo.tables.initial } else { class(at - 1) };
        let mut first = algo.bonus(prev, class(at));
        prev = class(at);
        let mut score = (first * FIRST_CHAR_MULTIPLIER) as i64;
        for i in at + 1..at + self.len {
            let bonus = algo.bonus(prev, class(i));
            if bonus >= BONUS_BOUNDARY && bonus > first {
                first = bonus;
            }
            score += bonus.max(first).max(BONUS_CONSECUTIVE) as i64;
            prev = class(i);
        }
        score + SCORE_MATCH as i64 * self.len as i64
    }

    /// The score of an item, or `None` if it does not match.
    /// SAFETY: [`PAD`] bytes past `text` must be readable; see also [`Simd`].
    #[inline(always)]
    unsafe fn find<S: Simd>(&self, algo: &Algo, text: &[u8], scored: bool) -> Option<i64> {
        let class = |i: usize| algo.tables.class[text[i] as usize];
        let bonus_at =
            |i: usize| if i == 0 { algo.white } else { algo.bonus(class(i - 1), class(i)) };
        let m = self.len;
        let start = || if self.starts_blank { 0 } else { leading(text) };
        let end = || if self.ends_blank { text.len() } else { text.len() - trailing(text) };
        // SAFETY: only called where the needle fits into the text.
        let is_at = |p: usize| unsafe { self.is_at(text.as_ptr().add(p)) };
        let at = match self.kind {
            Kind::Fuzzy => {
                // A single character, wherever its score is best.
                let most = algo.tables.bonus.iter().flatten().max().unwrap();
                let mut best = None;
                // SAFETY: passed on to the caller.
                unsafe {
                    self.occurrences::<S>(text, algo.forward, |p| {
                        let prev = if p == 0 { algo.tables.initial } else { class(p - 1) };
                        let bonus = algo.bonus(prev, class(p));
                        best = best.max(Some(bonus));
                        !scored || bonus == *most || algo.forward && bonus >= BONUS_BOUNDARY
                    })
                };
                return best.map(|b| (SCORE_MATCH + b * FIRST_CHAR_MULTIPLIER) as i64);
            }
            Kind::Exact => {
                let mut best: Option<(i16, usize)> = None;
                // SAFETY: passed on to the caller.
                unsafe {
                    self.occurrences::<S>(text, algo.forward, |p| {
                        let bonus = bonus_at(p);
                        if best.is_none_or(|b| bonus > b.0) {
                            best = Some((bonus, p));
                        }
                        !scored || bonus >= BONUS_BOUNDARY
                    })
                };
                best?.1
            }
            Kind::Boundary => {
                let mut found = None;
                // SAFETY: passed on to the caller.
                unsafe {
                    self.occurrences::<S>(text, algo.forward, |p| {
                        let whole = (p == 0 || class(p - 1) <= DELIMITER)
                            && (p + m == text.len() || class(p + m) <= DELIMITER);
                        found = whole.then_some(p);
                        whole
                    })
                };
                let at = found?;
                let before = at > 0 && text[at - 1] == b'_';
                let after = at + m < text.len() && text[at + m] == b'_';
                return Some(algo.word_score(m, bonus_at(at), before, after));
            }
            Kind::Prefix => Some(start()).filter(|&s| s + m <= text.len() && is_at(s))?,
            Kind::Suffix => end().checked_sub(m).filter(|&s| is_at(s))?,
            Kind::Equal => {
                let s = start();
                return (end() == s + m && is_at(s)).then(|| algo.equal_score(m));
            }
        };
        Some(if scored { self.score(algo, text, at) } else { 0 })
    }

    /// SAFETY: see [`Simd`].
    #[inline(always)]
    unsafe fn scan_with<S: Simd>(
        &self,
        algo: &Algo,
        chunk: &Chunk,
        candidates: &[u64],
        scored: bool,
        hit: &mut impl FnMut(usize, i64),
    ) {
        let (raw, items, sigs) = (chunk.raw(), chunk.items(), &chunk.meta().sig);
        for (w, &word) in candidates.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let i = w * 64 + word.trailing_zeros() as usize;
                word &= word - 1;
                if self.sig & !sigs[i] != 0 {
                    continue;
                }
                let (from, to) = (items[i].off as usize, (items[i].off + items[i].len) as usize);
                assert!(to + PAD <= raw.len());
                // SAFETY: the assertion above.
                if let Some(score) = unsafe { self.find::<S>(algo, &raw[from..to], scored) } {
                    hit(i, score);
                }
            }
        }
    }

    /// Calls `hit` for each matching candidate, with its score if `scored`.
    /// Candidates must be ASCII. A fuzzy term must be a single character.
    pub fn scan(
        &self,
        algo: &Algo,
        chunk: &Chunk,
        candidates: &[u64],
        scored: bool,
        hit: &mut impl FnMut(usize, i64),
    ) {
        debug_assert!(self.kind != Kind::Fuzzy || self.len == 1);
        #[cfg(target_arch = "x86_64")]
        if arch::has_avx2() {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            fn avx2(
                term: &AsciiTerm,
                algo: &Algo,
                chunk: &Chunk,
                candidates: &[u64],
                scored: bool,
                hit: &mut impl FnMut(usize, i64),
            ) {
                // SAFETY: this function has the features of `Avx2`.
                unsafe { term.scan_with::<arch::Avx2>(algo, chunk, candidates, scored, hit) }
            }
            // SAFETY: the features have been detected.
            return unsafe { avx2(self, algo, chunk, candidates, scored, hit) };
        }
        // SAFETY: `Baseline` needs nothing the target does not guarantee.
        unsafe { self.scan_with::<Baseline>(algo, chunk, candidates, scored, hit) }
    }
}

fn leading(text: &[u8]) -> usize {
    text.iter().take_while(|&&b| is_ascii_space(b)).count()
}
fn trailing(text: &[u8]) -> usize {
    text.iter().rev().take_while(|&&b| is_ascii_space(b)).count()
}
