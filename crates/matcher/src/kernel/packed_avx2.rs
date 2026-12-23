//! Fast AVX2/SSE4.1 paths for single-character patterns (`M == 1`).
//!
//! Uses branchless SIMD scanning:
//! - For always-decided characters (e.g. `/`, `.`, `-`, `_`, ` `): finds the
//!   first occurrence directly per item without computing bonuses for later bytes.
//! - For alphanumeric characters under standard bonus rules: streams 64 bytes
//!   at a time across each 64-item word to build bitmasks of matches, word
//!   boundaries, and camelCase transitions, then extracts each item's score in
//!   a few bit operations.
use super::x86::{Avx2, Sse41};
use super::{Long, Survivors, long_item};
use core::arch::x86_64::*;
use fzr_core::ItemSpan;
use fzr_core::kernel::{
    BONUS_BOUNDARY, BONUS_CAMEL123, DELIMITER, FIRST_CHAR_MULTIPLIER, FuzzyPattern, Hit, LOWER,
    NON_WORD, NUMBER, SCORE_MATCH, UPPER, V2_MAX_CELLS, WHITE,
};
use super::plan::Counts;

/// Most bytes streamed per surviving item in a 64-item word before falling
/// back to per-item scanning.
const SPARSE: usize = 256;
/// Maximum 64-byte blocks streamed for one 64-item word (`64 * SPARSE / 64 + 4`).
const MAX_BLOCKS: usize = SPARSE + 4;

/// Precomputed lookup tables for single-character patterns (`M == 1`).
pub struct SinglePlan {
    target: u8,
    fold_letter: bool,
    counts: Counts,
    /// Score `SCORE_MATCH + bonus * FIRST_CHAR_MULTIPLIER` by previous byte:
    /// `[0..128]` when the matched byte is `target`, `[128..256]` when it is
    /// uppercase `target - 32` (for case-insensitive ASCII letters).
    scores: [u16; 256],
    /// Score when matching at position 0 (lowercase / uppercase).
    start_lower: u16,
    start_upper: u16,
    /// Score from which `Counts::First` / `Counts::Last` stops immediately.
    decided: u16,
    /// Highest possible score for `Counts::Best` early exit.
    max_score: u16,
    /// Every occurrence has bonus >= BONUS_BOUNDARY (e.g. `/`, `.`, `-`, `_`, ` `).
    always_decided: bool,
    /// Standard boundary/camel rules hold so SIMD can test `bonus >= BONUS_BOUNDARY`
    /// via `!is_alnum(prev)` across whole 64-byte blocks.
    fast_alnum_boundary: bool,
    /// Whether `target` is an ASCII digit (camel123 applies after any ASCII letter).
    is_digit: bool,
    /// Whether `target` can match an uppercase ASCII letter.
    can_be_upper: bool,
    /// Every ASCII byte with the same signature bit matches `target`, so every
    /// item passing `Survivors::word` is guaranteed to contain `target`.
    guaranteed_match: bool,
    base_score: u16,
    camel_score: u16,
}

impl SinglePlan {
    pub fn new(p: &FuzzyPattern, counts: Counts) -> Option<SinglePlan> {
        if p.bytes.len() != 1 {
            return None;
        }
        let c = p.bytes[0];
        if c >= 128 || (!p.case_sensitive && c.is_ascii_uppercase()) {
            return None;
        }
        let fold_letter = !p.case_sensitive && c.is_ascii_lowercase();
        let t = &p.tables;
        let cls_lo = t.class[c as usize] as usize;
        let cls_hi = if fold_letter { t.class[(c - 32) as usize] as usize } else { cls_lo };
        let to_score = |bonus: i16| (SCORE_MATCH + bonus * FIRST_CHAR_MULTIPLIER).max(0) as u16;
        let mut scores = [0u16; 256];
        let mut min_bonus = i16::MAX;
        let mut max_score = 0u16;
        for prev in 0..128usize {
            let pc = t.class[prev] as usize;
            let b_lo = t.bonus[pc][cls_lo];
            let s_lo = to_score(b_lo);
            scores[prev] = s_lo;
            min_bonus = min_bonus.min(b_lo);
            max_score = max_score.max(s_lo);
            let b_hi = t.bonus[pc][cls_hi];
            let s_hi = to_score(b_hi);
            scores[128 + prev] = s_hi;
            if fold_letter {
                min_bonus = min_bonus.min(b_hi);
                max_score = max_score.max(s_hi);
            }
        }
        let init_c = t.initial as usize;
        let b0_lo = t.bonus[init_c][cls_lo];
        let b0_hi = t.bonus[init_c][cls_hi];
        let start_lower = to_score(b0_lo);
        let start_upper = to_score(b0_hi);
        min_bonus = min_bonus.min(b0_lo);
        max_score = max_score.max(start_lower);
        if fold_letter {
            min_bonus = min_bonus.min(b0_hi);
            max_score = max_score.max(start_upper);
        }
        let decided = to_score(BONUS_BOUNDARY);
        let base_score = to_score(0);
        let camel_score = to_score(BONUS_CAMEL123);
        let is_digit = c.is_ascii_digit();
        let can_be_upper = fold_letter || c.is_ascii_uppercase();
        let c_sig = fzr_core::chunk::signature_bit(c);
        let guaranteed_match = (0..128u8).all(|b| {
            fzr_core::chunk::signature_bit(b) != c_sig
                || b == c
                || (fold_letter && b == c - 32)
        });

        let fast_alnum_boundary = c.is_ascii_alphanumeric()
            && matches!(t.initial, WHITE | DELIMITER | NON_WORD)
            && b0_lo >= BONUS_BOUNDARY
            && (!fold_letter || b0_hi >= BONUS_BOUNDARY)
            && (0..128u8).all(|prev| {
                let pc = t.class[prev as usize];
                let alnum = prev.is_ascii_alphanumeric();
                let cls_ok = if prev.is_ascii_lowercase() {
                    pc == LOWER
                } else if prev.is_ascii_uppercase() {
                    pc == UPPER
                } else if prev.is_ascii_digit() {
                    pc == NUMBER
                } else {
                    matches!(pc, WHITE | DELIMITER | NON_WORD)
                };
                if !cls_ok {
                    return false;
                }
                let ok_char = |ch: u8, sc: u16| {
                    if !alnum {
                        sc >= decided
                    } else if ch.is_ascii_digit() {
                        sc == if prev.is_ascii_alphabetic() { camel_score } else { base_score }
                    } else if ch.is_ascii_uppercase() {
                        sc == if prev.is_ascii_lowercase() { camel_score } else { base_score }
                    } else {
                        sc == base_score
                    }
                };
                ok_char(c, scores[prev as usize])
                    && (!fold_letter || ok_char(c - 32, scores[128 + prev as usize]))
            });

        Some(SinglePlan {
            target: c,
            fold_letter,
            counts,
            scores,
            start_lower,
            start_upper,
            decided,
            max_score,
            always_decided: min_bonus >= BONUS_BOUNDARY,
            fast_alnum_boundary,
            is_digit,
            can_be_upper,
            guaranteed_match,
            base_score,
            camel_score,
        })
    }

    #[inline(always)]
    unsafe fn score_at(&self, ptr: *const u8, pos: usize) -> u16 {
        // SAFETY: `pos < len` and all bytes of ASCII items are < 128.
        unsafe {
            if self.fold_letter {
                let upper = ((*ptr.add(pos) & 0x20) == 0) as usize;
                if pos == 0 {
                    if upper != 0 { self.start_upper } else { self.start_lower }
                } else {
                    let prev = (*ptr.add(pos - 1) & 0x7f) as usize;
                    *self.scores.get_unchecked((upper << 7) | prev)
                }
            } else if pos == 0 {
                self.start_lower
            } else {
                let prev = (*ptr.add(pos - 1) & 0x7f) as usize;
                *self.scores.get_unchecked(prev)
            }
        }
    }
}

/// Shifts a 32-byte AVX2 vector left by 1 byte, filling lane 0 with 0.
#[inline(always)]
unsafe fn shift_left_1_zero(v: __m256i) -> __m256i {
    // SAFETY: called from AVX2 functions.
    unsafe {
        let cross = _mm256_permute2x128_si256::<0x08>(v, v);
        _mm256_alignr_epi8::<15>(v, cross)
    }
}

const MODE_FIRST: u8 = 0;
const MODE_LAST: u8 = 1;
const MODE_BEST: u8 = 2;

/// Direct AVX2 scan for single-character patterns.
///
/// # Safety
/// The CPU must support AVX2, BMI1, BMI2, LZCNT and POPCNT.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
pub unsafe fn run_single_avx2(s: &Survivors, sp: &SinglePlan, out: &mut Vec<Hit>) {
    // SAFETY: CPU features guaranteed by caller; `chunk.raw()` has `PAD = 64`
    // trailing readable bytes, so loading 32 bytes at any `at < len` stays
    // strictly inside `chunk.raw()`.
    unsafe {
        match (sp.counts, sp.always_decided, sp.fast_alnum_boundary) {
            (Counts::First, true, _) => single_avx2_first_instant(s, sp, out),
            (Counts::First, false, true) => single_avx2_stream::<MODE_FIRST>(s, sp, out),
            (Counts::Last, _, true) => single_avx2_stream::<MODE_LAST>(s, sp, out),
            (Counts::Best, _, true) => single_avx2_stream::<MODE_BEST>(s, sp, out),
            (Counts::First, false, false) => single_avx2_forward::<true>(s, sp, out),
            (Counts::Best, _, false) => single_avx2_forward::<false>(s, sp, out),
            (Counts::Last, _, false) => single_avx2_last(s, sp, out),
        }
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn single_avx2_first_instant(s: &Survivors, sp: &SinglePlan, out: &mut Vec<Hit>) {
    let (raw, items) = (s.chunk.raw(), s.chunk.items());
    let base = raw.as_ptr();
    out.reserve(items.len());
    // SAFETY: CPU has AVX2+BMI2; `PAD >= 32` allows 32-byte loads from any `at < len`.
    unsafe {
        let target = _mm256_set1_epi8(sp.target as i8);
        let fold = _mm256_set1_epi8(if sp.fold_letter { 0x20 } else { 0 });
        let mut dst = out.as_mut_ptr().add(out.len());
        let dst_start = dst;
        for w in 0..items.len().div_ceil(64) {
            let mut bits = s.word::<Avx2>(w);
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let ItemSpan { off, len } = *items.get_unchecked(i);
                let len = len as usize;
                if len == 0 {
                    continue;
                }
                let ptr = base.add(off as usize);
                let mut at = 0;
                while at < len {
                    let v = _mm256_loadu_si256(ptr.add(at).cast());
                    let v = if sp.fold_letter { _mm256_or_si256(v, fold) } else { v };
                    let raw_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, target)) as u32;
                    let mask = _bzhi_u32(raw_mask, (len - at).min(32) as u32);
                    if mask != 0 {
                        let pos = at + mask.trailing_zeros() as usize;
                        let score = sp.score_at(ptr, pos);
                        dst.write(Hit { item: i as u32, score });
                        dst = dst.add(1);
                        break;
                    }
                    at += 32;
                }
            }
        }
        out.set_len(out.len() + dst.offset_from(dst_start) as usize);
    }
}

/// First set bit index in `masks` within `[start, end)`, or `usize::MAX`.
#[inline(always)]
unsafe fn first_bit(masks: &[u64; MAX_BLOCKS], start: usize, end: usize) -> usize {
    let sb = start >> 6;
    let eb = (end - 1) >> 6;
    let m_first = !0u64 << (start & 63);
    let m_last = !0u64 >> ((64 - (end & 63)) & 63);
    // SAFETY: caller guarantees `eb < MAX_BLOCKS`.
    unsafe {
        if sb == eb {
            let w = *masks.get_unchecked(sb) & m_first & m_last;
            return if w != 0 { (sb << 6) + w.trailing_zeros() as usize } else { usize::MAX };
        }
        let w0 = *masks.get_unchecked(sb) & m_first;
        if w0 != 0 {
            return (sb << 6) + w0.trailing_zeros() as usize;
        }
        for b in sb + 1..eb {
            let w = *masks.get_unchecked(b);
            if w != 0 {
                return (b << 6) + w.trailing_zeros() as usize;
            }
        }
        let wl = *masks.get_unchecked(eb) & m_last;
        if wl != 0 { (eb << 6) + wl.trailing_zeros() as usize } else { usize::MAX }
    }
}

/// Last set bit index in `masks` within `[start, end)`, or `usize::MAX`.
#[inline(always)]
unsafe fn last_bit(masks: &[u64; MAX_BLOCKS], start: usize, end: usize) -> usize {
    let sb = start >> 6;
    let eb = (end - 1) >> 6;
    let m_first = !0u64 << (start & 63);
    let m_last = !0u64 >> ((64 - (end & 63)) & 63);
    // SAFETY: caller guarantees `eb < MAX_BLOCKS`.
    unsafe {
        if sb == eb {
            let w = *masks.get_unchecked(sb) & m_first & m_last;
            return if w != 0 {
                (sb << 6) + (63 - w.leading_zeros() as usize)
            } else {
                usize::MAX
            };
        }
        let wl = *masks.get_unchecked(eb) & m_last;
        if wl != 0 {
            return (eb << 6) + (63 - wl.leading_zeros() as usize);
        }
        for b in (sb + 1..eb).rev() {
            let w = *masks.get_unchecked(b);
            if w != 0 {
                return (b << 6) + (63 - w.leading_zeros() as usize);
            }
        }
        let w0 = *masks.get_unchecked(sb) & m_first;
        if w0 != 0 { (sb << 6) + (63 - w0.leading_zeros() as usize) } else { usize::MAX }
    }
}

/// Whether any bit in `masks` is set within `[start, end)`.
#[inline(always)]
unsafe fn any_bit(masks: &[u64; MAX_BLOCKS], start: usize, end: usize) -> bool {
    let sb = start >> 6;
    let eb = (end - 1) >> 6;
    let m_first = !0u64 << (start & 63);
    let m_last = !0u64 >> ((64 - (end & 63)) & 63);
    // SAFETY: caller guarantees `eb < MAX_BLOCKS`.
    unsafe {
        if sb == eb {
            return (*masks.get_unchecked(sb) & m_first & m_last) != 0;
        }
        if (*masks.get_unchecked(sb) & m_first) != 0 {
            return true;
        }
        for b in sb + 1..eb {
            if *masks.get_unchecked(b) != 0 {
                return true;
            }
        }
        (*masks.get_unchecked(eb) & m_last) != 0
    }
}

/// Linear-streaming AVX2 scan for alphanumeric single-character queries.
/// Scans each 64-item word in contiguous 64-byte blocks (branchless SIMD) to
/// build boundary and camel-case bitmasks, then scores each item via bit ops.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn single_avx2_stream<const MODE: u8>(
    s: &Survivors,
    sp: &SinglePlan,
    out: &mut Vec<Hit>,
) {
    // SAFETY: CPU features guaranteed by caller.
    unsafe {
        if sp.guaranteed_match {
            single_avx2_stream_inner::<MODE, true>(s, sp, out)
        } else {
            single_avx2_stream_inner::<MODE, false>(s, sp, out)
        }
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn single_avx2_stream_inner<const MODE: u8, const GUARANTEED: bool>(
    s: &Survivors,
    sp: &SinglePlan,
    out: &mut Vec<Hit>,
) {
    let (raw, items) = (s.chunk.raw(), s.chunk.items());
    let base = raw.as_ptr();
    out.reserve(items.len());
    // SAFETY: CPU has AVX2+BMI2; `raw` has `PAD = 64` readable trailing bytes,
    // and we never read before `base`.
    unsafe {
        let target = _mm256_set1_epi8(sp.target as i8);
        let fold_byte = if sp.fold_letter { 0x20u8 } else { 0u8 };
        let fold_vec = _mm256_set1_epi8(fold_byte as i8);
        let thirty_two = _mm256_set1_epi8(32);
        let neg_a_bias = _mm256_set1_epi8(31); // (-128i8).wrapping_sub(b'a' as i8)
        let width_26_bias = _mm256_set1_epi8(-102); // (-128i8) + 26
        let neg_0_bias = _mm256_set1_epi8(80); // (-128i8).wrapping_sub(b'0' as i8)
        let width_10_bias = _mm256_set1_epi8(-118); // (-128i8) + 10
        let target_byte = sp.target;
        let is_digit = sp.is_digit;
        let can_be_upper = sp.can_be_upper;
        let base_score = sp.base_score;
        let camel_score = sp.camel_score;

        let mut eq_masks = [0u64; MAX_BLOCKS];
        let mut b_masks = [0u64; MAX_BLOCKS];
        let mut c_masks = [0u64; MAX_BLOCKS];

        let mut dst = out.as_mut_ptr().add(out.len());
        let mut dst_start = dst;

        for w in 0..items.len().div_ceil(64) {
            let mut bits = s.word::<Avx2>(w);
            if bits == 0 {
                continue;
            }
            let first_i = w * 64 + bits.trailing_zeros() as usize;
            let last_i = w * 64 + (63 - bits.leading_zeros() as usize);
            let from_raw = items.get_unchecked(first_i).off as usize;
            let last_span = *items.get_unchecked(last_i);
            let to = (last_span.off + last_span.len) as usize;
            let count_w = bits.count_ones() as usize;
            if to <= from_raw {
                continue;
            }
            if to - from_raw > SPARSE * count_w {
                out.set_len(out.len() + dst.offset_from(dst_start) as usize);
                while bits != 0 {
                    let i = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    single_avx2_item::<MODE>(s, sp, i, target, fold_vec, out);
                }
                dst = out.as_mut_ptr().add(out.len());
                dst_start = dst;
                continue;
            }
            let skew = (base as usize + from_raw) & 63;
            let from = from_raw.saturating_sub(skew);
            let blocks = (to - from).div_ceil(64);
            debug_assert!(blocks < MAX_BLOCKS);

            let mut any_camel = false;
            macro_rules! scan_half {
                ($v:expr, $prev:expr) => {{
                    let vf = _mm256_or_si256($v, fold_vec);
                    let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(vf, target)) as u32;
                    let p_lo = _mm256_or_si256($prev, thirty_two);
                    let is_alpha =
                        _mm256_cmpgt_epi8(width_26_bias, _mm256_add_epi8(p_lo, neg_a_bias));
                    let is_dig =
                        _mm256_cmpgt_epi8(width_10_bias, _mm256_add_epi8($prev, neg_0_bias));
                    let alnum = _mm256_movemask_epi8(_mm256_or_si256(is_alpha, is_dig)) as u32;
                    let bm = eq & !alnum;
                    let cm = if is_digit {
                        eq & (_mm256_movemask_epi8(is_alpha) as u32)
                    } else if can_be_upper {
                        let bit5 = _mm256_movemask_epi8(_mm256_slli_epi16::<2>($v)) as u32;
                        let up_eq = eq & !bit5;
                        if up_eq != 0 {
                            let is_lower = _mm256_cmpgt_epi8(
                                width_26_bias,
                                _mm256_add_epi8($prev, neg_a_bias),
                            );
                            up_eq & (_mm256_movemask_epi8(is_lower) as u32)
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    (eq, bm, cm)
                }};
            }

            // Block 0: avoid reading before `base` when `from == 0`.
            {
                let p = base.add(from);
                let v0 = _mm256_loadu_si256(p.cast());
                let prev0 = if from == 0 {
                    shift_left_1_zero(v0)
                } else {
                    _mm256_loadu_si256(p.sub(1).cast())
                };
                let (eq0, bm0, cm0) = scan_half!(v0, prev0);
                let p1 = p.add(32);
                let v1 = _mm256_loadu_si256(p1.cast());
                let prev1 = _mm256_loadu_si256(p1.sub(1).cast());
                let (eq1, bm1, cm1) = scan_half!(v1, prev1);
                if !GUARANTEED {
                    *eq_masks.get_unchecked_mut(0) = u64::from(eq0) | (u64::from(eq1) << 32);
                }
                *b_masks.get_unchecked_mut(0) = u64::from(bm0) | (u64::from(bm1) << 32);
                let cm = u64::from(cm0) | (u64::from(cm1) << 32);
                if cm != 0 {
                    any_camel = true;
                    *c_masks.get_unchecked_mut(0) = cm;
                }
            }

            for blk in 1..blocks {
                let p = base.add(from + blk * 64);
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(4096).cast());
                let v0 = _mm256_loadu_si256(p.cast());
                let prev0 = _mm256_loadu_si256(p.sub(1).cast());
                let (eq0, bm0, cm0) = scan_half!(v0, prev0);

                let p1 = p.add(32);
                let v1 = _mm256_loadu_si256(p1.cast());
                let prev1 = _mm256_loadu_si256(p1.sub(1).cast());
                let (eq1, bm1, cm1) = scan_half!(v1, prev1);

                if !GUARANTEED {
                    *eq_masks.get_unchecked_mut(blk) = u64::from(eq0) | (u64::from(eq1) << 32);
                }
                *b_masks.get_unchecked_mut(blk) = u64::from(bm0) | (u64::from(bm1) << 32);
                let cm = u64::from(cm0) | (u64::from(cm1) << 32);
                if cm != 0 && !any_camel {
                    c_masks[..blk].fill(0);
                    any_camel = true;
                }
                if any_camel {
                    *c_masks.get_unchecked_mut(blk) = cm;
                }
            }

            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let ItemSpan { off, len } = *items.get_unchecked(i);
                let len = len as usize;
                if len == 0 {
                    continue;
                }
                if len > V2_MAX_CELLS {
                    if let Some(Long::Score(score)) =
                        long_item(s.kernel, s.kernel.plan.as_ref().unwrap(), s.chunk.text(i))
                    {
                        dst.write(Hit { item: i as u32, score });
                        dst = dst.add(1);
                    }
                    continue;
                }
                let ptr = base.add(off as usize);
                let rel_off = off as usize - from;
                let rel_end = rel_off + len;
                let at0 = if GUARANTEED {
                    (*ptr | fold_byte) == target_byte
                } else {
                    (*eq_masks.get_unchecked(rel_off >> 6) >> (rel_off & 63)) & 1 != 0
                };

                let score = if MODE == MODE_FIRST {
                    if at0 {
                        sp.score_at(ptr, 0)
                    } else if len > 1 {
                        let bpos = first_bit(&b_masks, rel_off + 1, rel_end);
                        if bpos != usize::MAX {
                            sp.score_at(ptr, bpos - rel_off)
                        } else if any_camel && any_bit(&c_masks, rel_off + 1, rel_end) {
                            camel_score
                        } else if GUARANTEED || any_bit(&eq_masks, rel_off + 1, rel_end) {
                            base_score
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                } else if MODE == MODE_LAST {
                    let bpos = if len > 1 {
                        last_bit(&b_masks, rel_off + 1, rel_end)
                    } else {
                        usize::MAX
                    };
                    if bpos != usize::MAX {
                        sp.score_at(ptr, bpos - rel_off)
                    } else if at0 {
                        sp.score_at(ptr, 0)
                    } else if any_camel && len > 1 && any_bit(&c_masks, rel_off + 1, rel_end) {
                        camel_score
                    } else if len > 1 && (GUARANTEED || any_bit(&eq_masks, rel_off + 1, rel_end)) {
                        base_score
                    } else {
                        0
                    }
                } else {
                    let mut best = if at0 { sp.score_at(ptr, 0) } else { 0 };
                    if len > 1 && best < sp.max_score {
                        let start = rel_off + 1;
                        let sb = start >> 6;
                        let eb = (rel_end - 1) >> 6;
                        let m_first = !0u64 << (start & 63);
                        let m_last = !0u64 >> ((64 - (rel_end & 63)) & 63);
                        'best: for b in sb..=eb {
                            let mut bm = *b_masks.get_unchecked(b);
                            if b == sb {
                                bm &= m_first;
                            }
                            if b == eb {
                                bm &= m_last;
                            }
                            while bm != 0 {
                                let abs_pos = (b << 6) + bm.trailing_zeros() as usize;
                                bm &= bm - 1;
                                let sc = sp.score_at(ptr, abs_pos - rel_off);
                                if sc > best {
                                    best = sc;
                                    if best == sp.max_score {
                                        break 'best;
                                    }
                                }
                            }
                        }
                    }
                    if best == 0 && len > 1 {
                        if any_camel && any_bit(&c_masks, rel_off + 1, rel_end) {
                            best = camel_score;
                        } else if GUARANTEED || any_bit(&eq_masks, rel_off + 1, rel_end) {
                            best = base_score;
                        }
                    }
                    best
                };

                if GUARANTEED || score > 0 {
                    dst.write(Hit { item: i as u32, score });
                    dst = dst.add(1);
                }
            }
        }
        out.set_len(out.len() + dst.offset_from(dst_start) as usize);
    }
}

#[inline(always)]
unsafe fn single_avx2_item<const MODE: u8>(
    s: &Survivors,
    sp: &SinglePlan,
    i: usize,
    target: __m256i,
    fold: __m256i,
    out: &mut Vec<Hit>,
) {
    // SAFETY: called from AVX2 functions; `PAD >= 32`.
    unsafe {
        let ItemSpan { off, len } = *s.chunk.items().get_unchecked(i);
        let len = len as usize;
        if len == 0 {
            return;
        }
        if len > V2_MAX_CELLS {
            if let Some(Long::Score(score)) =
                long_item(s.kernel, s.kernel.plan.as_ref().unwrap(), s.chunk.text(i))
            {
                out.push(Hit { item: i as u32, score });
            }
            return;
        }
        let ptr = s.chunk.raw().as_ptr().add(off as usize);
        let mut best = 0u16;
        if MODE == MODE_LAST {
            let stop = sp.decided;
            let mut rem = len;
            'rev: while rem > 0 {
                let (at, valid) = if rem >= 32 { (rem - 32, 32u32) } else { (0, rem as u32) };
                rem = at;
                let v = _mm256_loadu_si256(ptr.add(at).cast());
                let v = if sp.fold_letter { _mm256_or_si256(v, fold) } else { v };
                let raw_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, target)) as u32;
                let mut mask = _bzhi_u32(raw_mask, valid);
                while mask != 0 {
                    let k = 31 - mask.leading_zeros() as usize;
                    mask &= !(1u32 << k);
                    let sc = sp.score_at(ptr, at + k);
                    if sc >= stop {
                        best = sc;
                        break 'rev;
                    }
                    if sc > best {
                        best = sc;
                    }
                }
            }
        } else {
            let stop = if MODE == MODE_FIRST { sp.decided } else { sp.max_score };
            let mut at = 0;
            'fwd: while at < len {
                let v = _mm256_loadu_si256(ptr.add(at).cast());
                let v = if sp.fold_letter { _mm256_or_si256(v, fold) } else { v };
                let raw_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, target)) as u32;
                let mut mask = _bzhi_u32(raw_mask, (len - at).min(32) as u32);
                while mask != 0 {
                    let k = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let sc = sp.score_at(ptr, at + k);
                    if sc >= stop {
                        best = sc;
                        break 'fwd;
                    }
                    if sc > best {
                        best = sc;
                    }
                }
                at += 32;
            }
        }
        if best > 0 {
            out.push(Hit { item: i as u32, score: best });
        }
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn single_avx2_forward<const FIRST: bool>(
    s: &Survivors,
    sp: &SinglePlan,
    out: &mut Vec<Hit>,
) {
    let items = s.chunk.items();
    out.reserve(items.len());
    // SAFETY: CPU has AVX2+BMI2; `PAD >= 32`.
    unsafe {
        let target = _mm256_set1_epi8(sp.target as i8);
        let fold = _mm256_set1_epi8(if sp.fold_letter { 0x20 } else { 0 });
        for w in 0..items.len().div_ceil(64) {
            let mut bits = s.word::<Avx2>(w);
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if FIRST {
                    single_avx2_item::<MODE_FIRST>(s, sp, i, target, fold, out);
                } else {
                    single_avx2_item::<MODE_BEST>(s, sp, i, target, fold, out);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn single_avx2_last(s: &Survivors, sp: &SinglePlan, out: &mut Vec<Hit>) {
    let items = s.chunk.items();
    out.reserve(items.len());
    // SAFETY: CPU has AVX2+BMI2; `PAD >= 32`.
    unsafe {
        let target = _mm256_set1_epi8(sp.target as i8);
        let fold = _mm256_set1_epi8(if sp.fold_letter { 0x20 } else { 0 });
        for w in 0..items.len().div_ceil(64) {
            let mut bits = s.word::<Avx2>(w);
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                single_avx2_item::<MODE_LAST>(s, sp, i, target, fold, out);
            }
        }
    }
}

/// Direct SSE4.1 scan for single-character patterns.
///
/// # Safety
/// The CPU must support SSE4.1.
#[target_feature(enable = "sse4.1")]
pub unsafe fn run_single_sse41(s: &Survivors, sp: &SinglePlan, out: &mut Vec<Hit>) {
    let (raw, items) = (s.chunk.raw(), s.chunk.items());
    let base = raw.as_ptr();
    out.reserve(items.len());
    // SAFETY: CPU has SSE4.1; `PAD >= 16` allows 16-byte loads from any `at < len`.
    unsafe {
        let target = _mm_set1_epi8(sp.target as i8);
        let fold = _mm_set1_epi8(if sp.fold_letter { 0x20 } else { 0 });
        let stop = match sp.counts {
            Counts::First | Counts::Last => sp.decided,
            Counts::Best => sp.max_score,
        };
        let is_last = sp.counts == Counts::Last;
        for w in 0..items.len().div_ceil(64) {
            let mut bits = s.word::<Sse41>(w);
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let ItemSpan { off, len } = *items.get_unchecked(i);
                let len = len as usize;
                if len == 0 {
                    continue;
                }
                if len > V2_MAX_CELLS {
                    if let Some(Long::Score(score)) =
                        long_item(s.kernel, s.kernel.plan.as_ref().unwrap(), s.chunk.text(i))
                    {
                        out.push(Hit { item: i as u32, score });
                    }
                    continue;
                }
                let ptr = base.add(off as usize);
                let mut best = 0u16;
                if !is_last {
                    let mut at = 0;
                    'fwd: while at < len {
                        let v = _mm_loadu_si128(ptr.add(at).cast());
                        let v = if sp.fold_letter { _mm_or_si128(v, fold) } else { v };
                        let mut mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, target)) as u32;
                        if at + 16 > len {
                            mask &= (1u32 << (len - at)) - 1;
                        }
                        while mask != 0 {
                            let k = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let sc = sp.score_at(ptr, at + k);
                            if sc >= stop {
                                best = sc;
                                break 'fwd;
                            }
                            if sc > best {
                                best = sc;
                            }
                        }
                        at += 16;
                    }
                } else {
                    let mut rem = len;
                    'rev: while rem > 0 {
                        let (at, valid) =
                            if rem >= 16 { (rem - 16, 16u32) } else { (0, rem as u32) };
                        rem = at;
                        let v = _mm_loadu_si128(ptr.add(at).cast());
                        let v = if sp.fold_letter { _mm_or_si128(v, fold) } else { v };
                        let mut mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, target)) as u32;
                        if valid < 16 {
                            mask &= (1u32 << valid) - 1;
                        }
                        while mask != 0 {
                            let k = 31 - mask.leading_zeros() as usize;
                            mask &= !(1u32 << k);
                            let sc = sp.score_at(ptr, at + k);
                            if sc >= stop {
                                best = sc;
                                break 'rev;
                            }
                            if sc > best {
                                best = sc;
                            }
                        }
                    }
                }
                if best > 0 {
                    out.push(Hit { item: i as u32, score: best });
                }
            }
        }
    }
}
