//! Patterns of one character, item by item.
//!
//! fzf takes the first occurrence with a bonus of at least 8, or if there is
//! none, the best one. Which ones have such a bonus is told by the characters
//! before them.
use crate::layout::Items;
use crate::plan::Plan;
use crate::simd::{Sets, Simd};
use fzr_core::kernel::*;
use std::hint::select_unpredictable as pick;

pub struct Tables {
    /// The character, and whether it also matches its upper case form.
    char: u8,
    folds: bool,
    /// Its bonus may be less than 8.
    weak: bool,
    /// Characters after which its bonus is at least 8, and after which it is 7
    /// for the upper case form, or itself if there is none. A lower case
    /// letter never has a bonus of 7.
    after: Sets<2>,
    /// The upper case form, or the character itself.
    upper: u8,
    /// Its score after each byte, and at the start of an item.
    score: [u16; 256],
    initial: u16,
}

/// The lowest score with a bonus of 8, and the scores for 7 and 0.
const STRONG: u16 = (SCORE_MATCH + BONUS_BOUNDARY * FIRST_CHAR_MULTIPLIER) as u16;
const CAMEL: u16 = (SCORE_MATCH + BONUS_CAMEL123 * FIRST_CHAR_MULTIPLIER) as u16;
const PLAIN: u16 = SCORE_MATCH as u16;

impl Tables {
    pub fn new(plan: &Plan) -> Tables {
        let char = plan.pattern.bytes[0];
        let folds = plan.folds(char);
        let upper = if folds { char.to_ascii_uppercase() } else { char };
        let score = |before: u8, c: u8| {
            let bonus = plan.pair[(before + plan.class8[c as usize] / 8) as usize];
            (SCORE_MATCH + bonus as i16 * FIRST_CHAR_MULTIPLIER) as u16
        };
        Tables {
            char,
            folds,
            upper,
            weak: char.is_ascii_alphanumeric(),
            after: Sets::new(|k, b| match k {
                0 => score(plan.class8[b as usize], char) >= STRONG,
                _ => score(plan.class8[b as usize], upper) == CAMEL,
            }),
            score: plan.class8.map(|before| score(before, char)),
            initial: score(plan.initial8, char),
        }
    }
}

/// Scores the items in `wanted` into `scores`, 0 for no match. Those longer
/// than `V2_MAX_CELLS` get 0 and go to `long`.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, `wanted` yield
/// valid indices, and `scores` have an element for each item.
#[inline(always)]
pub unsafe fn run<S: Simd>(
    t: &Tables, items: Items, wanted: impl Iterator<Item = u32>, scores: &mut [u16], long: &mut Vec<u32>,
) {
    // SAFETY: passed on.
    unsafe {
        if t.weak {
            each::<S, true>(t, items, wanted, scores, long);
        } else {
            each::<S, false>(t, items, wanted, scores, long);
        }
    }
}

/// `WEAK` is `t.weak`.
#[inline(always)]
unsafe fn each<S: Simd, const WEAK: bool>(
    t: &Tables, items: Items, wanted: impl Iterator<Item = u32>, scores: &mut [u16], long: &mut Vec<u32>,
) {
    let text = items.text.as_ptr();
    // Two blocks are readable up to here, and one byte before from 1 on.
    let last = items.text.len().saturating_sub(128);
    if last == 0 {
        for i in wanted {
            scores[i as usize] = 0;
            long.push(i);
        }
    } else {
        long.reserve(items.spans.len());
        let mut n = 0;
        for i in wanted {
            // SAFETY: the index is valid, `last` is as said above, and `long`
            // has room for all items.
            unsafe {
                let span = *items.spans.get_unchecked(i as usize);
                let (off, len) = (span.off as usize, span.len as usize);
                let easy = (off.wrapping_sub(1) < last) & (len <= 128);
                long.as_mut_ptr().add(n).write(i);
                n += !easy as usize;
                let p = text.add(pick(easy, off, 1));
                S::prefetch(p.wrapping_add(1024));
                let in0 = S::below(len);
                let in1 = S::below(len.saturating_sub(64));
                let all0 = S::find(p, t.char, t.folds) & in0;
                let all1 = S::find(p.add(64), t.char, t.folds) & in1;
                let (mut strong0, mut strong1, mut weak) = (all0, all1, 0);
                if WEAK {
                    let [after0, camel0] = S::within(p.sub(1), &t.after);
                    let [after1, camel1] = S::within(p.add(63), &t.after);
                    strong0 &= after0 & !1 | (t.initial >= STRONG) as u64;
                    strong1 &= after1;
                    let camel = camel0 & !1 & S::find(p, t.upper, false) & in0
                        | camel1 & S::find(p.add(64), t.upper, false) & in1;
                    weak = pick(all0 | all1 != 0, PLAIN, 0);
                    weak = pick(camel != 0, CAMEL, weak);
                }
                let at = pick(strong0 != 0, strong0.trailing_zeros(), strong1.trailing_zeros() + 64);
                // One byte more is still in the pad.
                let score = t.score[*p.add(at as usize).sub(1) as usize];
                let score = pick(at == 0, t.initial, score);
                *scores.get_unchecked_mut(i as usize) = pick(strong0 | strong1 != 0, score, weak);
            }
        }
        // SAFETY: that many have been written.
        unsafe { long.set_len(n) };
    }
    long.retain(|&i| {
        let span = items.spans[i as usize];
        let len = span.len as usize;
        scores[i as usize] = if len <= V2_MAX_CELLS {
            // SAFETY: passed on; the item's last byte is before the pad.
            unsafe { any::<S>(t, &items.text[span.off as usize..], len) }
        } else {
            0
        };
        len > V2_MAX_CELLS
    });
}

/// The score of an item of any length. `text` starts with it.
#[inline(always)]
unsafe fn any<S: Simd>(t: &Tables, text: &[u8], len: usize) -> u16 {
    let mut head = [0; 65];
    head[1..].copy_from_slice(&text[..64]);
    let mut score = 0;
    for b in 0..len.div_ceil(64) {
        // SAFETY: every block starts within the item.
        unsafe {
            let p = text.as_ptr().add(b * 64);
            let all = S::find(p, t.char, t.folds) & S::below((len - b * 64).min(64));
            let start = (b == 0) as u64;
            let [after, camel] = S::within(if b == 0 { head.as_ptr() } else { p.sub(1) }, &t.after);
            let initial = if t.initial >= STRONG { start } else { 0 };
            let strong = all & (after & !start | initial);
            if strong != 0 {
                let at = b * 64 + strong.trailing_zeros() as usize;
                return if at == 0 { t.initial } else { t.score[text[at - 1] as usize] };
            }
            let camel = all & camel & !start & S::find(p, t.upper, false);
            score = score.max(if camel != 0 { CAMEL } else if all != 0 { PLAIN } else { 0 });
        }
    }
    score
}
