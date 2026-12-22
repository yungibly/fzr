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

#[derive(Clone, Copy)]
pub struct Tables {
    /// The character, and whether it also matches its upper case form.
    char: u8,
    folds: bool,
    /// Its bonus may be less than 8.
    weak: bool,
    /// Characters after which its bonus is at least 8, and after which it is 7
    /// for the upper case form, or itself if there is none. A lower case
    /// letter never has a bonus of 7.
    before: Sets<2>,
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
            before: Sets::new(|k, b| match k {
                0 => score(plan.class8[b as usize], char) >= STRONG,
                _ => score(plan.class8[b as usize], upper) == CAMEL,
            }),
            score: plan.class8.map(|before| score(before, char)),
            initial: score(plan.initial8, char),
        }
    }
}

#[derive(Default)]
pub struct Buffers {
    /// Items that need another look.
    more: Vec<u32>,
}

/// Scores the items in `wanted` into `scores`, 0 for no match. Those longer
/// than `V2_MAX_CELLS` get 0 and go to `long`.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, `wanted` yield
/// valid indices, no more than there are items, and `scores` have an element
/// for each item.
#[inline(always)]
pub unsafe fn run<S: Simd>(
    t: &Tables,
    items: Items,
    wanted: impl Iterator<Item = u32>,
    buf: &mut Buffers,
    scores: &mut [u16],
    long: &mut Vec<u32>,
) {
    // SAFETY: passed on.
    unsafe {
        if t.weak {
            each::<S, true>(t, items, wanted, buf, scores, long);
        } else {
            each::<S, false>(t, items, wanted, buf, scores, long);
        }
    }
}

/// `WEAK` is `t.weak`.
///
/// Whether an item's first 64 bytes settle its score is hard to predict, so
/// this takes no branch on it, but lists those that need the next 64 bytes.
#[inline(always)]
unsafe fn each<S: Simd, const WEAK: bool>(
    t: &Tables,
    items: Items,
    wanted: impl Iterator<Item = u32>,
    buf: &mut Buffers,
    scores: &mut [u16],
    long: &mut Vec<u32>,
) {
    // A copy that nothing else can point to stays in registers.
    let t = *t;
    let text = items.text.as_ptr();
    let scores = scores.as_mut_ptr();
    buf.more.clear();
    buf.more.reserve(items.spans.len());
    let more = buf.more.as_mut_ptr();
    let mut n = 0;
    // SAFETY (of all below): the indices are valid, and `more` has room for
    // all items. Blocks start in the item or, if it is empty, where the pad
    // does at most.
    for i in wanted {
        unsafe {
            let span = *items.spans.get_unchecked(i as usize);
            let len = span.len as usize;
            let p = text.add(span.off as usize);
            S::prefetch(p.wrapping_add(1024));
            if len > V2_MAX_CELLS {
                *scores.add(i as usize) = 0;
                long.push(i);
                continue;
            }
            let all = S::find(p, t.char, t.folds) & S::below(len.min(64));
            let (mut strong, mut weak) = (all, 0);
            if WEAK {
                let [before, before_camel] = S::within(p, &t.before);
                strong = all & (before << 1 | (t.initial >= STRONG) as u64);
                weak = t.weak::<S>(p, all, before_camel << 1);
            }
            let at = strong.trailing_zeros() as usize;
            let score = t.score[*p.add(at - (at > 0) as usize) as usize];
            let score = pick(at > 0, score, t.initial);
            *scores.add(i as usize) = pick(strong != 0, score, weak);
            more.add(n).write(i);
            n += (strong == 0 && len > 64) as usize;
        }
    }
    let mut from = 64;
    while n > 0 {
        let count = std::mem::take(&mut n);
        for k in 0..count {
            unsafe {
                let i = *more.add(k);
                let span = *items.spans.get_unchecked(i as usize);
                let left = span.len as usize - from;
                let p = text.add(span.off as usize + from);
                let all = S::find(p, t.char, t.folds) & S::below(left.min(64));
                let (mut strong, mut weak) = (all, 0);
                if WEAK {
                    let [before, before_camel] = S::within(p.sub(1), &t.before);
                    strong = all & before;
                    weak = t.weak::<S>(p, all, before_camel).max(*scores.add(i as usize));
                }
                let score = t.score[*p.add(strong.trailing_zeros() as usize).sub(1) as usize];
                *scores.add(i as usize) = pick(strong != 0, score, weak);
                more.add(n).write(i);
                n += (strong == 0 && left > 64) as usize;
            }
        }
        from += 64;
    }
}

impl Tables {
    /// The best score in a block if there is no strong one, given where the
    /// character is and where the ones before are such that it can be camel
    /// case.
    #[inline(always)]
    unsafe fn weak<S: Simd>(&self, p: *const u8, all: u64, before: u64) -> u16 {
        // SAFETY: passed on.
        let camel = all & before & unsafe { S::find(p, self.upper, false) };
        pick(camel != 0, CAMEL, pick(all != 0, PLAIN, 0))
    }
}
