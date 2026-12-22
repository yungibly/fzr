//! Patterns of one character: bit sets over the text of a whole chunk.
use crate::layout::{Items, Layout};
use crate::plan::Plan;
use crate::simd::{Aligned, Sets, Simd, Tile, repeat};
use fzr_core::kernel::*;

pub struct Tables {
    /// The character, and if that matches both cases, its upper case form.
    char: u8,
    folds: bool,
    upper: u8,
    /// Its bonus may be less than 8.
    weak: bool,
    /// Characters after which its bonus is at least 9, 10 and 8, and after
    /// which it is at least 7 for `upper`. (It never is for a lower case
    /// letter, which makes that the only difference between the cases.)
    after: Sets<4>,
    /// All bits are set if that is so at the start of an item.
    initial: [u64; 4],
    /// The score by how many of these an item has: an occurrence at all, one
    /// with a bonus of 7 or more, one of 8 or more; and whether the first of
    /// the latter, where fzf stops looking, has 9 or more, and 10.
    score: Aligned<64>,
}

impl Tables {
    pub fn new(plan: &Plan) -> Tables {
        let char = plan.pattern.bytes[0];
        let folds = plan.folds(char);
        let upper = if folds { char.to_ascii_uppercase() } else { char };
        let bonus = |before: u8, c: u8| plan.pair[(before + plan.class8[c as usize] / 8) as usize];
        let least = |k: usize, before: u8| match k {
            3 => bonus(before, upper) >= 7,
            _ => bonus(before, char) >= [9, 10, 8][k],
        };
        const BONUS: [i16; 5] = [0, 7, 8, 9, 10];
        let score = |n: usize| match n {
            1..=5 => SCORE_MATCH + FIRST_CHAR_MULTIPLIER * BONUS[n - 1],
            _ => 0,
        };
        Tables {
            char,
            folds,
            upper,
            after: Sets::new(|k, b| least(k, plan.class8[b as usize])),
            initial: std::array::from_fn(|k| if least(k, plan.initial8) { !0 } else { 0 }),
            weak: char.is_ascii_alphanumeric(),
            score: repeat(|n| score(n) as u8),
        }
    }
}

#[derive(Default)]
pub struct Buffers {
    /// By item, the three digits of the number that `Tables::score` is for.
    digits: Vec<[u64; 3]>,
    /// Scores of the items.
    result: Vec<u8>,
}

/// Scores all items in the layout into `scores`, and marks matches in
/// `found`; there must be 64 scores for every element of it.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `layout`
/// made of them, for `V2_MAX_CELLS`.
#[inline(always)]
pub unsafe fn run<S: Simd>(
    t: &Tables, items: Items, layout: &Layout, buf: &mut Buffers, scores: &mut [u16], found: &mut [u64],
) {
    // SAFETY: passed on.
    unsafe {
        if t.weak {
            count::<S, true>(t, items, layout, &mut buf.digits);
        } else {
            count::<S, false>(t, items, layout, &mut buf.digits);
        }
    }
    if layout.partial {
        spread(&mut buf.digits, items);
    }
    buf.result.resize(64, 0);
    for (w, (found, scores)) in found.iter_mut().zip(scores.chunks_exact_mut(64)).enumerate() {
        // SAFETY: `result` and `scores` have 64 elements.
        unsafe {
            S::decode(buf.digits[w], &t.score, buf.result.as_mut_ptr());
            *found = S::widen(buf.result.as_ptr(), scores.as_mut_ptr());
        }
    }
}

/// Fills in the digits of the items in the layout. `WEAK` is `t.weak`.
#[inline(always)]
unsafe fn count<S: Simd, const WEAK: bool>(
    t: &Tables, items: Items, layout: &Layout, digits: &mut Vec<[u64; 3]>,
) {
    let blocks = items.blocks();
    digits.clear();
    digits.reserve(items.spans.len() / 64 + 1);
    let mut borrows = [false; 5];
    let mut last = [0; 3];
    let mut n = 0;
    // The first block again, with a byte before it.
    let mut head = [0; 65];
    head[1..].copy_from_slice(&items.text[..64]);
    for (tile, (starts, ends)) in layout.starts.iter().zip(&layout.ends).enumerate() {
        let from = tile * 64;
        let some = blocks.saturating_sub(from).min(64);
        // SAFETY: the blocks lie in the text or its pad.
        let d = unsafe {
            let p = items.text.as_ptr().add(from * 64);
            let before = if tile == 0 { &head } else { &*p.sub(1).cast() };
            ranks::<S, WEAK>(t, p, before, some, starts, ends, &mut borrows)
        };
        for k in 0..64 {
            let end = ends.0[k];
            // SAFETY: the CPU supports `S`, and there are as many bits in all
            // of `ends` as there are items, at most.
            unsafe {
                let bits = S::extract([d[0].0[k], d[1].0[k], d[2].0[k]], end);
                for i in 0..3 {
                    last[i] |= bits[i] << (n % 64);
                }
                digits.as_mut_ptr().add(n / 64).write(last);
                let next = n + end.count_ones() as usize;
                if next / 64 > n / 64 {
                    for i in 0..3 {
                        last[i] = bits[i] >> 1 >> (63 - n % 64);
                    }
                }
                n = next;
            }
        }
    }
    // SAFETY: that many have been written, but for the last one.
    unsafe {
        digits.as_mut_ptr().add(n / 64).write(last);
        digits.set_len(n / 64 + 1);
    }
}

/// Finds the digits of the items that end in a tile, and tells them at the end
/// of each. `p` is the tile's text, of which only the first `blocks` count.
/// `before` starts one byte before that, and is only read there for the first
/// block.
///
/// Subtracting the start of an item from a set that has its end borrows from
/// the first position in the set. The end is left alone unless it is the only
/// one; so with the set itself added again, it tells whether the item had any.
#[inline(always)]
unsafe fn ranks<S: Simd, const WEAK: bool>(
    t: &Tables, p: *const u8, before: &[u8; 65], blocks: usize, starts: &Tile, ends: &Tile, borrows: &mut [bool; 5],
) -> [Tile; 3] {
    // Where the character is; and is its upper case form; and where the byte
    // before is in each set.
    let (mut all, mut upper, mut after) = (Tile::ZERO, Tile::ZERO, [Tile::ZERO; 4]);
    for k in 0..blocks {
        // SAFETY: the caller promises that the blocks are readable.
        unsafe {
            let p = p.add(k * 64);
            S::prefetch(p.wrapping_add(1024));
            all.0[k] = S::find(p, t.char, t.folds);
            if WEAK {
                upper.0[k] = if t.folds { S::find(p, t.upper, false) } else { !0 };
            }
            let sets = S::within(if k == 0 { before.as_ptr() } else { p.sub(1) }, &t.after);
            for i in 0..if WEAK { 4 } else { 2 } {
                after[i].0[k] = sets[i];
            }
        }
    }
    let [mut nine, mut ten, mut strong, mut camel] = after;
    let (mut any_end, mut camel_end, mut strong_end) = (all, all, all);
    for k in 0..64 {
        let (start, end, all) = (starts.0[k], ends.0[k], all.0[k]);
        let least = |set: u64, i: usize| all & (set & !start | t.initial[i] & start);
        nine.0[k] = least(nine.0[k], 0);
        ten.0[k] = least(ten.0[k], 1);
        strong.0[k] = if WEAK { least(strong.0[k], 2) } else { all };
        camel.0[k] = strong.0[k] | least(camel.0[k], 3) & upper.0[k];
        any_end.0[k] = all | end;
        camel_end.0[k] = camel.0[k] | end;
        strong_end.0[k] = strong.0[k] | end;
    }
    // SAFETY (below): the CPU supports `S`.
    let mut strong_left = unsafe { S::subtract(&strong_end, starts, &mut borrows[0]) };
    let (mut nine_end, mut ten_end) = (nine, ten);
    for k in 0..64 {
        // What the borrow took is each item's first.
        let first = strong_end.0[k] & !strong_left.0[k];
        nine.0[k] &= first;
        ten.0[k] &= first;
        nine_end.0[k] = nine.0[k] | ends.0[k];
        ten_end.0[k] = ten.0[k] | ends.0[k];
        strong_left.0[k] |= strong.0[k];
    }
    let nine_left = unsafe { S::subtract(&nine_end, starts, &mut borrows[1]) };
    let ten_left = unsafe { S::subtract(&ten_end, starts, &mut borrows[2]) };
    let (mut any_left, mut camel_left) = (Tile::ZERO, strong_left);
    if WEAK {
        any_left = unsafe { S::subtract(&any_end, starts, &mut borrows[3]) };
        camel_left = unsafe { S::subtract(&camel_end, starts, &mut borrows[4]) };
    }
    let mut d = [Tile::ZERO; 3];
    for k in 0..64 {
        let any = any_left.0[k] | all.0[k];
        let camel = camel_left.0[k] | camel.0[k];
        let strong = strong_left.0[k];
        let nine = nine_left.0[k] | nine.0[k];
        let ten = ten_left.0[k] | ten.0[k];
        // Each is a subset of the one before, so this counts them.
        d[0].0[k] = if WEAK { any & !camel } else { 0 } | strong & !nine | ten;
        d[1].0[k] = camel & !nine;
        d[2].0[k] = nine;
    }
    d
}

/// Makes room for the items that were left out of the layout.
#[cold]
fn spread(digits: &mut Vec<[u64; 3]>, items: Items) {
    let mut to = vec![[0; 3]; items.spans.len() / 64 + 1];
    let mut n = 0;
    for (i, s) in items.spans.iter().enumerate() {
        if (s.len.wrapping_sub(1) as usize) < V2_MAX_CELLS {
            for d in 0..3 {
                to[i / 64][d] |= (digits[n / 64][d] >> (n % 64) & 1) << (i % 64);
            }
            n += 1;
        }
    }
    *digits = to;
}
