//! Patterns of one character: bit sets over the text of a whole chunk.
use crate::layout::{Items, Layout};
use crate::plan::Plan;
use crate::simd::Simd;
use fzr_core::kernel::*;

#[derive(Default)]
pub struct Buffers {
    /// By block, where the character occurs, and with a bonus of at least 7,
    /// 8, 9 and 10. Later by item, whether it has an occurrence, one with 7 or
    /// more, one with 8 or more, and whether the first of these has 9 or more,
    /// and 10. (With 8 or more fzf stops looking for a better one.)
    sets: [Vec<u64>; 5],
}

/// What the score is made of. Each set is a subset of the one before.
const WEIGHTS: [u16; 5] = [
    SCORE_MATCH as u16,
    (FIRST_CHAR_MULTIPLIER * BONUS_CAMEL123) as u16,
    (FIRST_CHAR_MULTIPLIER * (BONUS_BOUNDARY - BONUS_CAMEL123)) as u16,
    FIRST_CHAR_MULTIPLIER as u16,
    FIRST_CHAR_MULTIPLIER as u16,
];

/// Scores all items in the layout into `scores`, and marks matches in
/// `found`; there must be 64 scores for every element of it.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `layout`
/// made of them, for `V2_MAX_CELLS`.
#[inline(always)]
pub unsafe fn run<S: Simd>(
    plan: &Plan, items: Items, layout: &Layout, buf: &mut Buffers, scores: &mut [u16], found: &mut [u64],
) {
    let blocks = items.blocks();
    for set in &mut buf.sets {
        // The items take less room later, but one word more.
        set.resize(set.len().max(blocks.max(found.len()) + 1), 0);
    }
    let [any, camel, strong, nine, ten] = &mut buf.sets;
    let (starts, ends) = (&layout.starts[..blocks], &layout.ends[..blocks]);
    let class = plan.pattern.tables.class[plan.pattern.bytes[0] as usize];
    let initial = plan.pair[(plan.initial8 + class) as usize] as usize;
    // At the start of an item, the byte before it means nothing.
    let at_start = |k: usize| if initial >= 7 + k { !0 } else { 0 };
    for b in 0..blocks {
        // SAFETY: the text has `PAD` bytes behind the last block's start, and
        // the first block has nothing before it. There is room for all blocks.
        unsafe {
            let p = items.text.as_ptr().add(b * 64);
            S::prefetch(p.wrapping_add(1024));
            let mut all = 0;
            S::find(p, &plan.chars, plan.letters, &mut all, 1);
            let l = S::levels(p, plan, b == 0).at_least;
            let start = starts[b];
            let least = |k: usize| all & (l[k] & !start | start & at_start(k));
            *any.get_unchecked_mut(b) = all;
            *camel.get_unchecked_mut(b) = least(0);
            *strong.get_unchecked_mut(b) = least(1);
            *nine.get_unchecked_mut(b) = least(2);
            *ten.get_unchecked_mut(b) = least(3);
        }
    }
    // Keep only the levels of the first strong one.
    let mut borrow = false;
    for b in 0..blocks {
        let set = strong[b] | ends[b];
        let first = set & !subtract(set, starts[b], &mut borrow);
        nine[b] &= first;
        ten[b] &= first;
    }
    for set in &mut buf.sets {
        // SAFETY: the CPU supports `S`.
        unsafe { by_item::<S>(set, starts, ends) };
        if layout.partial {
            spread(set, items);
        }
    }
    for (w, (found, scores)) in found.iter_mut().zip(scores.chunks_exact_mut(64)).enumerate() {
        let mut sets = [0; 5];
        for (to, set) in sets.iter_mut().zip(&buf.sets) {
            *to = set[w];
        }
        *found = sets[0];
        // SAFETY: `scores` has 64 elements.
        unsafe { S::weigh(&sets, &WEIGHTS, scores.as_mut_ptr()) };
    }
}

/// One word of a subtraction of long numbers.
///
/// With `from` the starts of items and at least one bit of `set` in each item,
/// this borrows from the first one, so that bit is what differs in `set`.
#[inline(always)]
fn subtract(set: u64, from: u64, borrow: &mut bool) -> u64 {
    let (d, b1) = set.overflowing_sub(from);
    let (d, b2) = d.overflowing_sub(*borrow as u64);
    *borrow = b1 | b2;
    d
}

/// Replaces a set of positions by the set of items that have any.
#[inline(always)]
unsafe fn by_item<S: Simd>(set: &mut [u64], starts: &[u64], ends: &[u64]) {
    let (mut borrow, mut last, mut n) = (false, 0, 0);
    for (b, (&start, &end)) in starts.iter().zip(ends).enumerate() {
        // Unless an item has one before its last position, this borrows from
        // there.
        let x = set[b];
        let some = subtract(x | end, start, &mut borrow) | x;
        // SAFETY: the caller promises support for `S`. There are at most `b`
        // blocks full of items yet.
        let bits = unsafe {
            let bits = S::extract(some, end);
            last |= bits << (n % 64);
            *set.get_unchecked_mut(n / 64) = last;
            bits
        };
        let next = n + end.count_ones() as usize;
        if next / 64 > n / 64 {
            last = bits >> 1 >> (63 - n % 64);
        }
        n = next;
    }
    set[n / 64] = last;
}

/// Makes room for the items that were left out of the layout.
#[cold]
fn spread(bits: &mut [u64], items: Items) {
    let from = bits.to_vec();
    bits.fill(0);
    let mut n = 0;
    for (i, s) in items.spans.iter().enumerate() {
        if (s.len.wrapping_sub(1) as usize) < V2_MAX_CELLS {
            bits[i / 64] |= (from[n / 64] >> (n % 64) & 1) << (i % 64);
            n += 1;
        }
    }
}
