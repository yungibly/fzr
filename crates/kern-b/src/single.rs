//! Patterns of one character: bit sets over the text of a whole chunk.
use crate::layout::{Items, Layout};
use crate::plan::Plan;
use crate::simd::Simd;
use fzr_core::kernel::*;

/// Bits for one item after the other.
#[derive(Default)]
struct Queue {
    words: Vec<u64>,
    last: u64,
}

impl Queue {
    /// Puts `n` bits, up to 64, behind the first `at` ones.
    #[inline(always)]
    fn push(&mut self, at: usize, bits: u64, n: usize) {
        self.last |= bits << (at % 64);
        if at % 64 + n >= 64 {
            self.words.push(self.last);
            self.last = bits >> 1 >> (63 - at % 64);
        }
    }
}

#[derive(Default)]
pub struct Buffers {
    /// For each item, whether it has an occurrence at all, one with a bonus of
    /// 7 or more, one of 8 or more, and whether the first of those has 9 or
    /// more, and 10. fzf stops looking at the first with 8 or more.
    queues: [Queue; 5],
}

/// Lowest bit of `set` from each bit of `from` on, where `borrow` carries on
/// from one word to the next. There must be one before the next bit of `from`.
#[inline(always)]
fn first_after(set: u64, from: u64, borrow: &mut bool) -> u64 {
    let (d, b1) = set.overflowing_sub(from);
    let (d, b2) = d.overflowing_sub(*borrow as u64);
    *borrow = b1 | b2;
    set & !d
}

/// Scores all items in the layout into `scores`, and marks matches in
/// `found`; there must be 64 scores for every element of it.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `layout`
/// made of them.
#[inline(always)]
pub unsafe fn run<S: Simd>(
    plan: &Plan, items: Items, layout: &Layout, buf: &mut Buffers, scores: &mut [u16], found: &mut [u64],
) {
    for q in &mut buf.queues {
        q.words.clear();
        q.last = 0;
    }
    let class = plan.pattern.tables.class[plan.pattern.bytes[0] as usize];
    let initial = plan.pair[(plan.initial8 + class) as usize];
    let [any, camel, strong, nine, ten] = &mut buf.queues;
    let (mut n0, mut n1, mut n2) = (0, 0, 0);
    let (mut b0, mut b1, mut b2) = (false, false, false);
    for (b, (&start, &end)) in layout.starts.iter().zip(&layout.ends).enumerate().take(items.blocks()) {
        // SAFETY: the text has `PAD` bytes behind the last block's start, and
        // the first block has nothing before it.
        unsafe {
            let p = items.text.as_ptr().add(b * 64);
            S::prefetch(p.wrapping_add(1024));
            let mut all = 0;
            S::find(p, &plan.chars, plan.letters, &mut all, 1);
            let l = S::levels(p, plan, b == 0).at_least;
            // To the start of an item, the byte before it means nothing.
            let least = |k: usize| all & (l[k] & !start | if initial as usize >= 7 + k { start } else { 0 });
            let (l7, l8, l9, l10) = (least(0), least(1), least(2), least(3));

            // One bit for each item: its first occurrence, or else its end.
            let at = first_after(all | end, start, &mut b0);
            let n = at.count_ones() as usize;
            any.push(n0, S::extract(all, at), n);
            n0 += n;
            let at = first_after(l7 | end, start, &mut b1);
            let n = at.count_ones() as usize;
            camel.push(n1, S::extract(l7, at), n);
            n1 += n;
            let at = first_after(l8 | end, start, &mut b2);
            let n = at.count_ones() as usize;
            strong.push(n2, S::extract(l8, at), n);
            nine.push(n2, S::extract(l9, at), n);
            ten.push(n2, S::extract(l10, at), n);
            n2 += n;
        }
    }
    for q in &mut buf.queues {
        q.words.push(q.last);
        if layout.partial {
            spread(&mut q.words, items);
        }
        q.words.resize(found.len(), 0);
    }
    // Each set is a subset of the one before.
    const WEIGHTS: [u16; 5] = [16, 14, 2, 2, 2];
    for (w, (found, scores)) in found.iter_mut().zip(scores.chunks_exact_mut(64)).enumerate() {
        let sets = [0, 1, 2, 3, 4].map(|k: usize| buf.queues[k].words[w]);
        *found = sets[0];
        // SAFETY: `scores` has 64 elements.
        unsafe { S::weigh(&sets, &WEIGHTS, scores.as_mut_ptr()) };
    }
}

/// Makes room for the items that were left out of the layout.
#[cold]
fn spread(bits: &mut Vec<u64>, items: Items) {
    let mut to = vec![0; items.spans.len().div_ceil(64) + 1];
    let mut n = 0;
    for (i, s) in items.spans.iter().enumerate() {
        if (s.len.wrapping_sub(1) as usize) < V2_MAX_CELLS {
            to[i / 64] |= (bits[n / 64] >> (n % 64) & 1) << (i % 64);
            n += 1;
        }
    }
    *bits = to;
}
