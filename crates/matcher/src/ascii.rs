//! Exact, prefix, suffix and single-character terms over the ASCII items of a
//! chunk. Agrees with `algo`, which defines the results.
use crate::algo::{Algo, Kind};
use crate::chars::is_ascii_space;
use crate::chunk::for_each_bit;
use fzr_core::chunk::signature_bit;
use fzr_core::kernel::*;
use fzr_core::{Chunk, PAD};
use std::ops::Range;

/// A byte to look for, and the bits to set in the text before comparing.
#[derive(Clone, Copy)]
struct Byte {
    value: u8,
    set: u8,
}

/// Finds two bytes that are a fixed distance apart, 64 positions at a time.
trait Simd {
    type Pair: Copy;
    /// SAFETY: the CPU must have the instructions that the type stands for.
    unsafe fn pair(a: Byte, b: Byte) -> Self::Pair;
    /// Bit `i` is set if the bytes are at `a + i` and `b + i`.
    /// SAFETY: as for `pair`, and 64 bytes must be readable at `a` and `b`.
    unsafe fn find(pair: Self::Pair, a: *const u8, b: *const u8) -> u64;
}

#[cfg(target_arch = "x86_64")]
mod arch {
    use super::{Byte, Simd};
    use std::arch::x86_64::*;

    /// Part of every x86-64 CPU.
    pub struct Baseline;
    impl Simd for Baseline {
        type Pair = [__m128i; 4];
        #[inline(always)]
        unsafe fn pair(a: Byte, b: Byte) -> [__m128i; 4] {
            // SAFETY: SSE2 is part of the target.
            [a.value, a.set, b.value, b.set].map(|x| unsafe { _mm_set1_epi8(x as i8) })
        }
        #[inline(always)]
        unsafe fn find(p: [__m128i; 4], a: *const u8, b: *const u8) -> u64 {
            let mut mask = 0;
            for i in 0..4 {
                // SAFETY: reads 64 bytes at `a` and `b`, as the caller allows.
                unsafe {
                    let a = _mm_or_si128(_mm_loadu_si128(a.add(i * 16).cast()), p[1]);
                    let b = _mm_or_si128(_mm_loadu_si128(b.add(i * 16).cast()), p[3]);
                    let both = _mm_and_si128(_mm_cmpeq_epi8(a, p[0]), _mm_cmpeq_epi8(b, p[2]));
                    mask |= (_mm_movemask_epi8(both) as u32 as u64) << (i * 16);
                }
            }
            mask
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

    pub struct Avx2;
    impl Simd for Avx2 {
        type Pair = [__m256i; 4];
        #[inline(always)]
        unsafe fn pair(a: Byte, b: Byte) -> [__m256i; 4] {
            // SAFETY: the caller has made sure that there is AVX2.
            unsafe {
                [
                    _mm256_set1_epi8(a.value as i8),
                    _mm256_set1_epi8(a.set as i8),
                    _mm256_set1_epi8(b.value as i8),
                    _mm256_set1_epi8(b.set as i8),
                ]
            }
        }
        #[inline(always)]
        unsafe fn find(p: [__m256i; 4], a: *const u8, b: *const u8) -> u64 {
            let mut mask = 0;
            for i in 0..2 {
                // SAFETY: reads 64 bytes at `a` and `b`, as the caller allows.
                unsafe {
                    let a = _mm256_or_si256(_mm256_loadu_si256(a.add(i * 32).cast()), p[1]);
                    let b = _mm256_or_si256(_mm256_loadu_si256(b.add(i * 32).cast()), p[3]);
                    let both =
                        _mm256_and_si256(_mm256_cmpeq_epi8(a, p[0]), _mm256_cmpeq_epi8(b, p[2]));
                    mask |= (_mm256_movemask_epi8(both) as u32 as u64) << (i * 32);
                }
            }
            mask
        }
    }

    /// The features of `Avx512` and of the functions that use it.
    pub fn has_avx512() -> bool {
        has_avx2() && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
    }

    pub struct Avx512;
    impl Simd for Avx512 {
        type Pair = [__m512i; 4];
        #[inline(always)]
        unsafe fn pair(a: Byte, b: Byte) -> [__m512i; 4] {
            // SAFETY: the caller has made sure that there is AVX-512.
            unsafe {
                [
                    _mm512_set1_epi8(a.value as i8),
                    _mm512_set1_epi8(a.set as i8),
                    _mm512_set1_epi8(b.value as i8),
                    _mm512_set1_epi8(b.set as i8),
                ]
            }
        }
        #[inline(always)]
        unsafe fn find(p: [__m512i; 4], a: *const u8, b: *const u8) -> u64 {
            // SAFETY: reads 64 bytes at `a` and `b`, as the caller allows.
            unsafe {
                let a = _mm512_or_si512(_mm512_loadu_si512(a.cast()), p[1]);
                let b = _mm512_or_si512(_mm512_loadu_si512(b.cast()), p[3]);
                _mm512_mask_cmpeq_epi8_mask(_mm512_cmpeq_epi8_mask(a, p[0]), b, p[2])
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::{Byte, Simd};
    use std::arch::aarch64::*;

    /// NEON is part of the target.
    pub struct Baseline;
    impl Simd for Baseline {
        type Pair = [uint8x16_t; 4];
        #[inline(always)]
        unsafe fn pair(a: Byte, b: Byte) -> [uint8x16_t; 4] {
            // SAFETY: NEON is part of the target.
            [a.value, a.set, b.value, b.set].map(|x| unsafe { vdupq_n_u8(x) })
        }
        #[inline(always)]
        unsafe fn find(p: [uint8x16_t; 4], a: *const u8, b: *const u8) -> u64 {
            // SAFETY: reads 64 bytes at `a` and `b`, as the caller allows.
            unsafe {
                let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
                let quarter = |i: usize| {
                    let a = vorrq_u8(vld1q_u8(a.add(i * 16)), p[1]);
                    let b = vorrq_u8(vld1q_u8(b.add(i * 16)), p[3]);
                    vandq_u8(vandq_u8(vceqq_u8(a, p[0]), vceqq_u8(b, p[2])), bits)
                };
                let low = vpaddq_u8(quarter(0), quarter(1));
                let high = vpaddq_u8(quarter(2), quarter(3));
                let all = vpaddq_u8(vpaddq_u8(low, high), low);
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(all))
            }
        }
    }
}

#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod portable {
    use super::{Byte, Simd};

    /// Plain Rust, for any other CPU.
    pub struct Portable;
    impl Simd for Portable {
        type Pair = (Byte, Byte);
        #[inline(always)]
        unsafe fn pair(a: Byte, b: Byte) -> (Byte, Byte) {
            (a, b)
        }
        #[inline(always)]
        unsafe fn find((x, y): (Byte, Byte), a: *const u8, b: *const u8) -> u64 {
            // SAFETY: the caller allows to read 64 bytes at `a` and `b`.
            let (a, b) = unsafe { (&*a.cast::<[u8; 64]>(), &*b.cast::<[u8; 64]>()) };
            (0..64).fold(0, |mask, i| {
                let both = (a[i] | x.set == x.value) & (b[i] | y.set == y.value);
                mask | (both as u64) << i
            })
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use arch::Baseline;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
use portable::Portable as Baseline;

/// Rough rank by frequency in paths, source code and prose. The search looks
/// for the two rarest bytes of the needle first.
fn frequency(b: u8) -> usize {
    const RARE_TO_COMMON: &[u8] =
        b"~`@#%^&!?|\\<>{}$+[];'\"*=ZQXJKYVWqzjUHGOBxFWNDRkPLM98764,()IECTAS35:wv0y21bfhgdupmc_-lnirsoat. e/";
    RARE_TO_COMMON.iter().position(|&x| x == b).map_or(0, |i| i + 1)
}

/// One term of a query as bytes.
pub struct AsciiTerm {
    kind: Kind,
    len: usize,
    /// The needle and the bits to set in the text before comparing, eight
    /// bytes at a time. Bits past the needle are set in the last pair.
    words: Vec<(u64, u64)>,
    /// Two rare bytes and where in the needle they are.
    rare: [(usize, Byte); 2],
    /// Characters an item must contain, as in `Meta::sig`.
    sig: u64,
    /// The needle's first character in all the cases it is searched for.
    first: [u8; 2],
    starts_blank: bool,
    ends_blank: bool,
}

/// What a scan has in common for all items.
#[derive(Clone, Copy)]
struct Scan<'a> {
    algo: &'a Algo,
    chunk: &'a Chunk,
    /// Only whether an item matches is of interest.
    unscored: bool,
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
        let rare = [order[0], order[order.len().min(2) - 1]];
        AsciiTerm {
            kind,
            len: needle.len(),
            words,
            rare: rare.map(|i| (i, Byte { value: needle[i], set: bit(needle[i]) })),
            sig: needle.iter().fold(0, |s, &b| s | signature_bit(b)),
            first: [needle[0], if case_sensitive { needle[0] } else { needle[0].to_ascii_uppercase() }],
            starts_blank: is_ascii_space(needle[0]),
            ends_blank: is_ascii_space(needle[needle.len() - 1]),
        }
    }

    /// The highest bonus the needle's first character can get.
    pub fn top_bonus(&self, algo: &Algo) -> i16 {
        let bonus = |b: u8| (0..7).map(move |prev| algo.bonus(prev, algo.tables.class[b as usize]));
        self.first.into_iter().flat_map(bonus).fold(0, i16::max)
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

    /// Score of a match at `at` in the text of an item.
    #[inline(always)]
    fn score(&self, algo: &Algo, text: &[u8], at: usize) -> i64 {
        let mut prev =
            if at == 0 { algo.tables.initial } else { algo.tables.class[text[at - 1] as usize] };
        let mut first = 0;
        let mut score = SCORE_MATCH as i64 * self.len as i64;
        for (i, &b) in text[at..at + self.len].iter().enumerate() {
            let class = algo.tables.class[b as usize];
            let bonus = algo.bonus(prev, class);
            prev = class;
            if i == 0 {
                first = bonus;
                score += (bonus * FIRST_CHAR_MULTIPLIER) as i64;
                continue;
            }
            if bonus >= BONUS_BOUNDARY && bonus > first {
                first = bonus;
            }
            score += bonus.max(first).max(BONUS_CONSECUTIVE) as i64;
        }
        score
    }

    /// Searches a run of items for a term that can match anywhere, reading
    /// their text in one go. Only `wanted` items are reported.
    /// SAFETY: the CPU must support `S`.
    #[inline(always)]
    unsafe fn stream<S: Simd>(
        &self,
        scan: Scan,
        wanted: &[u64],
        items: Range<usize>,
        hit: &mut impl FnMut(usize, i64),
    ) {
        const NONE: usize = usize::MAX;
        let Scan { algo, chunk, unscored } = scan;
        let (raw, spans, m) = (chunk.raw(), &chunk.items()[..items.end], self.len);
        let class = |at: usize| algo.tables.class[raw[at] as usize];
        // Nothing after an occurrence with this bonus can change the score.
        let enough = match self.kind {
            _ if unscored => i16::MIN,
            _ if algo.forward => BONUS_BOUNDARY,
            Kind::Fuzzy => self.top_bonus(algo),
            _ => i16::MAX,
        };
        let is_wanted = |i: usize| wanted[i / 64] >> (i % 64) & 1 == 1;
        let end_of = |i: usize| (spans[i].off + spans[i].len) as usize;
        let text_end = end_of(items.end - 1);
        assert!(text_end + PAD <= raw.len());
        // SAFETY: passed on to the caller.
        let pair = unsafe { S::pair(self.rare[0].1, self.rare[1].1) };

        // The current item, its end, and its best match so far.
        let mut i = items.start;
        let mut end = end_of(i);
        let (mut best, mut best_at) = (-1, NONE);
        // Nothing before this position is of interest.
        let mut skip = if is_wanted(i) { spans[i].off as usize } else { end };
        let mut finish = |i: usize, at: usize| {
            if at != NONE {
                let score = match self.kind {
                    _ if unscored => 0,
                    Kind::Boundary => {
                        let before = at > spans[i].off as usize && raw[at - 1] == b'_';
                        let after = at + m < end_of(i) && raw[at + m] == b'_';
                        let start = at == spans[i].off as usize;
                        let bonus =
                            if start { algo.white } else { algo.bonus(class(at - 1), class(at)) };
                        algo.word_score(m, bonus, before, after)
                    }
                    _ => {
                        let off = spans[i].off as usize;
                        self.score(algo, &raw[off..end_of(i)], at - off)
                    }
                };
                hit(i, score);
            }
        };
        let mut block = skip;
        while block + m <= text_end {
            let at = |k: usize| raw.as_ptr().wrapping_add(block + self.rare[k].0);
            // SAFETY: a rare byte's offset is below `m`, so both reads start
            // before `text_end` and end before PAD.
            let mut mask = unsafe { S::find(pair, at(0), at(1)) };
            while mask != 0 {
                let at = block + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if at < skip {
                    continue;
                }
                if at >= end {
                    finish(i, best_at);
                    (best, best_at) = (-1, NONE);
                    while at >= end {
                        i += 1;
                        if i == items.end {
                            return;
                        }
                        end = end_of(i);
                    }
                    if !is_wanted(i) {
                        skip = end;
                        continue;
                    }
                }
                let start = spans[i].off as usize;
                // SAFETY: the needle ends before `text_end`.
                if at < start || at + m > end || !unsafe { self.is_at(raw.as_ptr().add(at)) } {
                    continue;
                }
                let mut bonus = match self.kind {
                    Kind::Boundary => {
                        if at > start && class(at - 1) > DELIMITER
                            || at + m < end && class(at + m) > DELIMITER
                        {
                            continue;
                        }
                        BONUS_BOUNDARY
                    }
                    Kind::Fuzzy if at == start => algo.bonus(algo.tables.initial, class(at)),
                    _ if at == start => algo.white,
                    _ => algo.bonus(class(at - 1), class(at)),
                };
                // Forwards, the first occurrence at a boundary wins, or else the
                // first of the best. Backwards, the last of the same; but of
                // single fuzzy characters it is always the best.
                if algo.forward || self.kind != Kind::Fuzzy {
                    bonus = bonus.min(BONUS_BOUNDARY);
                }
                if bonus > best || !algo.forward && bonus == best {
                    (best, best_at) = (bonus, at);
                    if bonus >= enough {
                        skip = end;
                    }
                }
            }
            block = (block + 64).max(skip);
        }
        finish(i, best_at);
    }

    /// The score of an item for a term that can match in one place only.
    /// SAFETY: [`PAD`] bytes past `text` must be readable.
    #[inline(always)]
    unsafe fn find_fixed(&self, scan: Scan, text: &[u8]) -> Option<i64> {
        let m = self.len;
        let at = match self.kind {
            Kind::Suffix => (text.len() - self.trailing(text)).checked_sub(m)?,
            _ => self.leading(text),
        };
        let fits = match self.kind {
            Kind::Equal => at + m + self.trailing(text) == text.len(),
            _ => at + m <= text.len(),
        };
        // SAFETY: the needle ends inside the text.
        if !fits || !unsafe { self.is_at(text.as_ptr().add(at)) } {
            return None;
        }
        Some(match self.kind {
            _ if scan.unscored => 0,
            Kind::Equal => scan.algo.equal_score(m),
            _ => self.score(scan.algo, text, at),
        })
    }

    /// Whitespace at the start of `text` that the term ignores.
    #[inline(always)]
    fn leading(&self, text: &[u8]) -> usize {
        match text {
            [b, ..] if is_ascii_space(*b) && !self.starts_blank => {
                text.iter().take_while(|b| is_ascii_space(**b)).count()
            }
            _ => 0,
        }
    }

    #[inline(always)]
    fn trailing(&self, text: &[u8]) -> usize {
        match text {
            [.., b] if is_ascii_space(*b) && !self.ends_blank => {
                text.iter().rev().take_while(|b| is_ascii_space(**b)).count()
            }
            _ => 0,
        }
    }

    /// SAFETY: the CPU must support `S`.
    #[inline(always)]
    unsafe fn scan_with<S: Simd>(
        &self,
        scan: Scan,
        candidates: &mut [u64],
        hit: &mut impl FnMut(usize, i64),
    ) {
        let (raw, spans) = (scan.chunk.raw(), scan.chunk.items());
        let sigs = &scan.chunk.meta().sig;
        let count = keep(candidates, |w, word| word & containing(self.sig, sigs, w));
        if count == 0 {
            return;
        }
        if !matches!(self.kind, Kind::Fuzzy | Kind::Exact | Kind::Boundary) {
            for_each_bit(candidates, |i| {
                let text = spans[i].off as usize..(spans[i].off + spans[i].len) as usize;
                assert!(text.end + PAD <= raw.len());
                // SAFETY: the assertion above.
                if let Some(score) = unsafe { self.find_fixed(scan, &raw[text]) } {
                    hit(i, score);
                }
            });
        } else if count * 8 > spans.len() {
            // SAFETY: passed on to the caller.
            unsafe { self.stream::<S>(scan, candidates, 0..spans.len(), hit) }
        } else {
            for (w, &word) in candidates.iter().enumerate() {
                let mut word = word;
                while word != 0 {
                    let i = w * 64 + word.trailing_zeros() as usize;
                    word &= word - 1;
                    // SAFETY: passed on to the caller.
                    unsafe { self.stream::<S>(scan, candidates, i..i + 1, hit) }
                }
            }
        }
    }

    /// Calls `hit` for each matching candidate, with its score if `scored`.
    /// Candidates must be ASCII; those that cannot match are removed. A fuzzy
    /// term must be a single character.
    pub fn scan(
        &self,
        algo: &Algo,
        chunk: &Chunk,
        candidates: &mut [u64],
        scored: bool,
        hit: &mut impl FnMut(usize, i64),
    ) {
        debug_assert!(self.kind != Kind::Fuzzy || self.len == 1);
        let scan = Scan { algo, chunk, unscored: !scored };
        #[cfg(target_arch = "x86_64")]
        if arch::has_avx512() {
            #[target_feature(enable = "avx512f,avx512bw,avx2,bmi1,bmi2,lzcnt,popcnt")]
            fn avx512(
                term: &AsciiTerm,
                scan: Scan,
                candidates: &mut [u64],
                hit: &mut impl FnMut(usize, i64),
            ) {
                // SAFETY: this function has the features of `Avx512`.
                unsafe { term.scan_with::<arch::Avx512>(scan, candidates, hit) }
            }
            // SAFETY: the features have been detected.
            return unsafe { avx512(self, scan, candidates, hit) };
        }
        #[cfg(target_arch = "x86_64")]
        if arch::has_avx2() {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            fn avx2(
                term: &AsciiTerm,
                scan: Scan,
                candidates: &mut [u64],
                hit: &mut impl FnMut(usize, i64),
            ) {
                // SAFETY: this function has the features of `Avx2`.
                unsafe { term.scan_with::<arch::Avx2>(scan, candidates, hit) }
            }
            // SAFETY: the features have been detected.
            return unsafe { avx2(self, scan, candidates, hit) };
        }
        // SAFETY: `Baseline` needs nothing the target does not guarantee.
        unsafe { self.scan_with::<Baseline>(scan, candidates, hit) }
    }
}

#[cfg(test)]
type ScanFn = fn(&AsciiTerm, &Algo, &Chunk, &mut [u64], bool, &mut dyn FnMut(usize, i64));

#[cfg(test)]
impl AsciiTerm {
    /// `scan`, and each of the implementations it can choose from.
    pub fn scans() -> Vec<(&'static str, ScanFn)> {
        vec![
            ("best", |term, algo, chunk, candidates, scored, hit| {
                term.scan(algo, chunk, candidates, scored, &mut |i, s| hit(i, s))
            }),
            ("baseline", |term, algo, chunk, candidates, scored, hit| {
                let scan = Scan { algo, chunk, unscored: !scored };
                // SAFETY: the target guarantees what `Baseline` needs.
                unsafe { term.scan_with::<Baseline>(scan, candidates, &mut |i, s| hit(i, s)) }
            }),
            ("portable", |term, algo, chunk, candidates, scored, hit| {
                let scan = Scan { algo, chunk, unscored: !scored };
                // SAFETY: `Portable` needs nothing.
                unsafe {
                    term.scan_with::<portable::Portable>(scan, candidates, &mut |i, s| hit(i, s))
                }
            }),
        ]
    }
}

/// Which of the 64 items of word `w` have all characters of `sig`.
#[inline(always)]
fn containing(sig: u64, sigs: &[u64], w: usize) -> u64 {
    let sigs = &sigs[w * 64..sigs.len().min(w * 64 + 64)];
    let mut mask = 0;
    for (i, s) in sigs.iter().enumerate() {
        mask |= ((sig & !s == 0) as u64) << i;
    }
    mask
}

/// Replaces each word that is not zero, and counts the bits that stay.
#[inline(always)]
fn keep(bits: &mut [u64], f: impl Fn(usize, u64) -> u64) -> usize {
    let mut count = 0;
    for (w, word) in bits.iter_mut().enumerate() {
        if *word != 0 {
            *word = f(w, *word);
            count += word.count_ones() as usize;
        }
    }
    count
}

/// Clears the bits of items that lack one of the characters in `sig`, unless
/// they are not ASCII.
pub fn keep_containing(sig: u64, sigs: &[u64], non_ascii: &[u64], bits: &mut [u64]) {
    #[inline(always)]
    fn any(sig: u64, sigs: &[u64], non_ascii: &[u64], bits: &mut [u64]) {
        keep(bits, |w, word| word & (containing(sig, sigs, w) | non_ascii[w]));
    }
    #[cfg(target_arch = "x86_64")]
    if arch::has_avx2() {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        fn avx2(sig: u64, sigs: &[u64], non_ascii: &[u64], bits: &mut [u64]) {
            any(sig, sigs, non_ascii, bits)
        }
        // SAFETY: the features have been detected.
        return unsafe { avx2(sig, sigs, non_ascii, bits) };
    }
    any(sig, sigs, non_ascii, bits)
}
